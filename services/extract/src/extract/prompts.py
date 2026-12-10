import base64
import re
from itertools import pairwise
from pathlib import Path

from core_verify import ParsedDocument, ParsedPage, format_page_tokens
from extract.doc_types.base import DocTypeSpec, FieldSpec
from extract.errors import ExtractionBudgetError
from llm_adapter.models import MediaPart, Message

_MAX_TABLE_ROWS = 40
_MAX_TABLE_COLS = 12
MAX_PAGE_IMAGE_BYTES = 10 * 1024 * 1024
MAX_PAGE_IMAGE_COUNT = 10
MAX_BATCH_REQUESTS = 128
MAX_BATCH_TEXT_CHARS = 2_400_000


def _format_field_spec(field_spec: FieldSpec) -> str:
    req = "required" if field_spec.required else "optional"
    scale_note = (
        "; supports table scale_factor + scale_citation" if field_spec.supports_scale else ""
    )
    example_note = f" (example: {field_spec.example})" if field_spec.example else ""
    return (
        f"- `{field_spec.field_path}` [{field_spec.value_type}, {req}{scale_note}]: "
        f"{field_spec.description}{example_note}"
    )


def _format_system_prompt(doc_type: DocTypeSpec) -> str:
    field_lines = "\n".join(_format_field_spec(field_spec) for field_spec in doc_type.fields)
    return (
        f"{doc_type.system_prompt}\n\n"
        "Output contract:\n"
        f"- Return JSON matching the {doc_type.response_schema.__name__} schema.\n"
        "- Input pages are rendered with inline token IDs formatted as `[p{page}_t{idx}]word`.\n"
        "- For each extracted field, return `citation: {page_num, token_ids, source_quote}` "
        "listing the exact `token_ids` from the page where the value appears.\n"
        "- Set `source_quote` to the exact cited span from those tokens.\n"
        "- Never invent token IDs or ungrounded values. If a field cannot be verified from the "
        'document, set `status="refused"`, explain why in `refusal_reason`, and leave '
        "`citation=null`.\n\n"
        f"Target schema `{doc_type.name}` (v{doc_type.schema_version}):\n"
        f"{field_lines}"
    )


def _format_page_tables(page: ParsedPage) -> str:
    if not page.tables:
        return ""
    blocks: list[str] = []
    for table_idx, table in enumerate(page.tables, start=1):
        row_lines = [
            " | ".join(cell for cell in row[:_MAX_TABLE_COLS]) for row in table[:_MAX_TABLE_ROWS]
        ]
        blocks.append(f"[Table {table_idx}]\n" + "\n".join(row_lines))
    return "\n\nTables on page:\n" + "\n\n".join(blocks)


def _load_page_attachment(
    page: ParsedPage,
    *,
    remaining_bytes: int,
) -> tuple[MediaPart | None, int]:
    if not page.image_path or remaining_bytes <= 0:
        return None, 0
    img_path = Path(page.image_path)
    if not img_path.is_file():
        return None, 0
    size = img_path.stat().st_size
    if size <= 0 or size > remaining_bytes:
        return None, 0
    with img_path.open("rb") as image_file:
        raw = image_file.read(remaining_bytes + 1)
    if len(raw) != size or len(raw) > remaining_bytes:
        raise ExtractionBudgetError("Page image changed or exceeds extraction image budget")
    encoded = base64.b64encode(raw).decode("ascii")
    return MediaPart(mime_type="image/png", data_b64=encoded), len(raw)


def build_extraction_messages(
    parsed_doc: ParsedDocument,
    doc_type: DocTypeSpec,
    *,
    locale_hint: str | None = None,
    max_page_chars: int = 120_000,
    include_page_images: bool = False,
) -> list[Message]:
    """Assemble system and user messages with token-ID indexed page text for extraction."""
    system_message = Message(role="system", content=_format_system_prompt(doc_type))

    header = (
        f"Document metadata:\n"
        f"- doc_id: {parsed_doc.doc_id}\n"
        f"- doc_type: {doc_type.name}\n"
        f"- page_count: {parsed_doc.page_count}\n"
        f"- locale_hint: {locale_hint or 'unspecified'}\n"
    )
    sections: list[str] = [header]
    used_chars = len(header)
    attachments: list[MediaPart] = []
    used_image_bytes = 0

    for page in parsed_doc.pages:
        token_text = format_page_tokens(page)
        table_text = _format_page_tables(page)
        page_block = (
            f"\n--- Page {page.page_num} "
            f"(ocr_used={page.ocr_used}, ocr_confidence={page.ocr_confidence}) ---\n"
            f"{token_text}{table_text}\n"
        )
        remaining = max_page_chars - used_chars
        if remaining <= 0:
            sections.append(
                "\n[TRUNCATED: remaining pages omitted due to prompt character budget]\n"
            )
            break

        truncated = len(page_block) > remaining
        if truncated:
            marker = "\n[TRUNCATED: page content exceeded prompt character budget]\n"
            slice_len = max(0, remaining - len(marker))
            sections.append(page_block[:slice_len] + marker)
            used_chars = max_page_chars
        else:
            sections.append(page_block)
            used_chars += len(page_block)

        if include_page_images and len(attachments) < MAX_PAGE_IMAGE_COUNT:
            part, part_bytes = _load_page_attachment(
                page,
                remaining_bytes=MAX_PAGE_IMAGE_BYTES - used_image_bytes,
            )
            if part is not None:
                attachments.append(part)
                used_image_bytes += part_bytes

        if truncated:
            break

    user_message = Message(
        role="user",
        content="".join(sections),
        attachments=attachments,
    )
    return [system_message, user_message]


def build_extraction_batches(
    parsed_doc: ParsedDocument,
    doc_type: DocTypeSpec,
    *,
    locale_hint: str | None = None,
    max_page_chars: int = 120_000,
    include_page_images: bool = False,
) -> list[list[Message]]:
    """Split token evidence into bounded requests without dropping or splitting tokens."""
    if include_page_images:
        sizes = [
            path.stat().st_size
            for page in parsed_doc.pages
            if page.image_path
            for path in [Path(page.image_path)]
            if path.is_file() and path.stat().st_size > 0
        ]
        if len(sizes) > MAX_PAGE_IMAGE_COUNT or sum(sizes) > MAX_PAGE_IMAGE_BYTES:
            raise ExtractionBudgetError("Document exceeds extraction image budget")
    single = build_extraction_messages(
        parsed_doc,
        doc_type,
        locale_hint=locale_hint,
        max_page_chars=max_page_chars,
        include_page_images=include_page_images,
    )
    if "[TRUNCATED:" not in single[1].content:
        if sum(len(message.content) for message in single) > MAX_BATCH_TEXT_CHARS:
            raise ExtractionBudgetError("Document exceeds extraction request budget")
        return [single]
    header = (
        f"Document metadata:\n- doc_id: {parsed_doc.doc_id}\n- doc_type: {doc_type.name}\n"
        f"- page_count: {parsed_doc.page_count}\n- locale_hint: {locale_hint or 'unspecified'}\n"
        "This is one part of the document. Extract fields supported by this part.\n"
    )
    system = Message(role="system", content=_format_system_prompt(doc_type))
    batches: list[list[Message]] = []
    total_chars = 0
    total_image_bytes = 0
    total_images = 0
    for page in parsed_doc.pages:
        page_header = (
            f"\n--- Page {page.page_num} (ocr_used={page.ocr_used}, "
            f"ocr_confidence={page.ocr_confidence}) ---\n"
        )
        markers = [f"[{token.token_id}]{token.text}" for token in page.tokens]
        context = applicable_scale_context(parsed_doc, page.page_num)
        prefix = header + page_header
        if context:
            prefix += "Scale context on this page (verify relevance): " + context + "\n"
        available = max_page_chars - len(prefix)
        if available < 1:
            raise ExtractionBudgetError(
                "Prompt budget is too small for document metadata and scale context"
            )
        start = 0
        while start < len(markers) or (not markers and start == 0):
            end = start
            used = 0
            while end < len(markers) and used + len(markers[end]) + (end > start) <= available:
                used += len(markers[end]) + (end > start)
                end += 1
            if end == start and markers:
                raise ExtractionBudgetError("Prompt budget is too small for a document token")
            batch_content = prefix + " ".join(markers[start:end])
            total_chars += len(system.content) + len(batch_content)
            if len(batches) >= MAX_BATCH_REQUESTS or total_chars > MAX_BATCH_TEXT_CHARS:
                raise ExtractionBudgetError("Document exceeds extraction request budget")
            attachments: list[MediaPart] = []
            if include_page_images and page.image_path and Path(page.image_path).is_file():
                size = Path(page.image_path).stat().st_size
                if size > 0:
                    if (
                        total_images >= MAX_PAGE_IMAGE_COUNT
                        or total_image_bytes + size > MAX_PAGE_IMAGE_BYTES
                    ):
                        raise ExtractionBudgetError("Document exceeds extraction image budget")
                    part, used_bytes = _load_page_attachment(
                        page, remaining_bytes=MAX_PAGE_IMAGE_BYTES - total_image_bytes
                    )
                    if part is not None:
                        attachments.append(part)
                        total_images += 1
                        total_image_bytes += used_bytes
            batches.append(
                [system, Message(role="user", content=batch_content, attachments=attachments)]
            )
            if end >= len(markers):
                break
            # Repeat a bounded tail while always making progress, retaining local table context.
            start = end - min(20, (end - start) // 4)
    return batches


def page_scale_context(page: ParsedPage) -> str:
    """Return token-ID evidence for explicit scale declarations, not isolated words."""
    tokens = page.tokens
    selected: set[int] = set()
    for index, token in enumerate(tokens):
        word = token.text.strip("()[],:;$").casefold()
        previous_index = index - 1
        while previous_index >= 0 and tokens[previous_index].text.strip("()[],:;").casefold() in {
            "$",
            "£",
            "€",
            "usd",
            "eur",
            "gbp",
            "us$",
        }:
            previous_index -= 1
        previous = (
            tokens[previous_index].text.strip("()[],:;$").casefold() if previous_index >= 0 else ""
        )
        following = (
            tokens[index + 1].text.strip("()[],:;$").casefold() if index + 1 < len(tokens) else ""
        )
        after_following = (
            tokens[index + 2].text.strip("()[],:;$").casefold() if index + 2 < len(tokens) else ""
        )
        scale = word in {"thousand", "thousands", "million", "millions", "billion", "billions"}
        if (
            scale
            and previous == "in"
            and (following != "of" or after_following in {"dollars", "euros", "pounds"})
        ):
            selected.update(range(max(0, index - 3), min(len(tokens), index + 3)))
        elif re.fullmatch(r"['\u2019$]000s?", token.text.strip("()[],:;"), re.IGNORECASE):
            selected.update(range(max(0, index - 2), min(len(tokens), index + 2)))
    return " ".join(f"[{tokens[i].token_id}]{tokens[i].text}" for i in sorted(selected))


def applicable_scale_context(parsed_doc: ParsedDocument, page_num: int) -> str:
    """Find declarations on this page or the prior page for a marked continuation."""
    pages = {page.page_num: page for page in parsed_doc.pages}
    page = pages[page_num]
    local = page_scale_context(page)
    if local:
        return local
    leading = " ".join(token.text for token in page.tokens[:50]).casefold()
    previous = pages.get(page_num - 1)
    if previous is not None and re.search(r"\bcontinued\b", leading):
        return page_scale_context(previous)
    return ""


def _table_token_ranges(page: ParsedPage) -> list[tuple[int, int]] | None:
    """Resolve tables to distinct token ranges using unambiguous cell text anchors."""
    positions: dict[str, list[int]] = {}
    for index, token in enumerate(page.tokens):
        positions.setdefault(token.text.casefold(), []).append(index)
    ranges: list[tuple[int, int]] = []
    for table in page.tables:
        anchors: list[int] = []
        for row in table:
            for cell in row:
                words = cell.casefold().split()
                if not words:
                    continue
                matches = [
                    start
                    for start in positions.get(words[0], [])
                    if [t.text.casefold() for t in page.tokens[start : start + len(words)]] == words
                ]
                if len(matches) != 1:
                    return None
                anchors.extend((matches[0], matches[0] + len(words) - 1))
        if not anchors:
            return None
        ranges.append((min(anchors), max(anchors)))
    ranges.sort()
    if any(left[1] >= right[0] for left, right in pairwise(ranges)):
        return None
    return ranges


def scale_context_for_citation(
    parsed_doc: ParsedDocument, page_num: int, token_ids: list[str]
) -> tuple[str, bool]:
    """Return applicable declarations and whether table scope is ambiguous for cited tokens."""
    pages = {page.page_num: page for page in parsed_doc.pages}
    page = pages[page_num]
    local = page_scale_context(page)
    if not page.tables:
        return applicable_scale_context(parsed_doc, page_num), False

    ranges = _table_token_ranges(page)
    indexes = {token.token_id: index for index, token in enumerate(page.tokens)}
    cited = [indexes[token_id] for token_id in token_ids if token_id in indexes]
    if ranges is None or len(cited) != len(token_ids) or not cited:
        return "", bool(local or applicable_scale_context(parsed_doc, page_num))
    matched = [
        i for i, (start, end) in enumerate(ranges) if all(start <= index <= end for index in cited)
    ]
    if len(matched) != 1:
        return "", bool(local or applicable_scale_context(parsed_doc, page_num))

    index = matched[0]
    start = ranges[index - 1][1] + 1 if index else 0
    end = ranges[index][1] + 1
    context = page_scale_context(page.model_copy(update={"tokens": page.tokens[start:end]}))
    if context:
        nearby_start = max(start, ranges[index][0] - 30)
        nearby = page_scale_context(
            page.model_copy(update={"tokens": page.tokens[nearby_start:end]})
        )
        if not nearby:
            return "", True
        return nearby, False
    if index == 0:
        previous = pages.get(page_num - 1)
        leading = " ".join(token.text for token in page.tokens[:50]).casefold()
        if previous is not None and re.search(r"\bcontinued\b", leading):
            if len(ranges) > 1:
                return "", bool(page_scale_context(previous))
            previous_ranges = _table_token_ranges(previous) if previous.tables else []
            if previous_ranges is None or len(previous_ranges) > 1:
                return "", True
            if previous.tables:
                current_cells = {
                    cell.casefold().strip()
                    for row in page.tables[0]
                    for cell in row
                    if re.search(r"[a-zA-Z]", cell)
                }
                previous_cells = {
                    cell.casefold().strip()
                    for row in previous.tables[0]
                    for cell in row
                    if re.search(r"[a-zA-Z]", cell)
                }
                if not current_cells.intersection(previous_cells):
                    return "", True
            return page_scale_context(previous), False
    return "", False
