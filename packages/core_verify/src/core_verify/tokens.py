import gzip
import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from core_verify.models import (
    BBoxNorm,
    DocumentParseError,
    PageToken,
    ParsedDocument,
    ParsedPage,
    validate_doc_id,
)

DEFAULT_PADDED_BOX_EPS = 0.015
DEFAULT_MAX_CACHE_BYTES = 100 * 1024 * 1024
_MIN_BOX_SPAN = 1e-6


def make_token_id(page_num: int, idx: int) -> str:
    """Build a deterministic page token identifier."""
    return f"p{page_num}_t{idx:04d}"


def resolve_safe_output_path(base_dir: Path, filename: str) -> Path:
    """Resolve a relative output filename strictly inside base_dir."""
    resolved_base = base_dir.resolve()
    target = (resolved_base / filename).resolve()
    if target == resolved_base or not target.is_relative_to(resolved_base):
        raise DocumentParseError(f"Output path escapes base directory: {filename!r}")
    return target


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write bytes to target atomically via a sibling temporary file and os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def clamp_bbox(x0: float, y0: float, x1: float, y1: float) -> BBoxNorm | None:
    """Clamp coordinates into [0.0, 1.0] and verify positive width and height."""
    rx0 = round(max(0.0, min(1.0, min(x0, x1))), 6)
    ry0 = round(max(0.0, min(1.0, min(y0, y1))), 6)
    rx1 = round(max(0.0, min(1.0, max(x0, x1))), 6)
    ry1 = round(max(0.0, min(1.0, max(y0, y1))), 6)

    if rx1 - rx0 < _MIN_BOX_SPAN or ry1 - ry0 < _MIN_BOX_SPAN:
        return None
    return (rx0, ry0, rx1, ry1)


def union_bbox(bboxes: Sequence[BBoxNorm]) -> BBoxNorm:
    """Compute the tight enclosing upright bounding box for one or more boxes."""
    if not bboxes:
        raise ValueError("Cannot compute union_bbox of an empty sequence")
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )


def tokens_in_padded_box(
    page: ParsedPage,
    box: BBoxNorm,
    eps: float = DEFAULT_PADDED_BOX_EPS,
) -> list[PageToken]:
    """Return page tokens whose center point falls within box expanded by eps."""
    px0 = max(0.0, box[0] - eps)
    py0 = max(0.0, box[1] - eps)
    px1 = min(1.0, box[2] + eps)
    py1 = min(1.0, box[3] + eps)

    matched: list[PageToken] = []
    for token in page.tokens:
        tx0, ty0, tx1, ty1 = token.bbox_norm
        cx = (tx0 + tx1) * 0.5
        cy = (ty0 + ty1) * 0.5
        if px0 <= cx <= px1 and py0 <= cy <= py1:
            matched.append(token)
    return matched


def compute_tokens_sha256(tokens: Sequence[PageToken]) -> str:
    """Compute a deterministic SHA-256 hex digest over page tokens."""
    payload = [
        [
            t.token_id,
            t.text,
            [
                round(t.bbox_norm[0], 6),
                round(t.bbox_norm[1], 6),
                round(t.bbox_norm[2], 6),
                round(t.bbox_norm[3], 6),
            ],
        ]
        for t in tokens
    ]
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def format_page_tokens(page: ParsedPage) -> str:
    """Render page tokens with inline token ID markers grouped by visual lines."""
    if not page.tokens:
        return ""

    lines: list[list[str]] = []
    current_line: list[str] = []
    prev_cy: float | None = None
    prev_h: float = 0.0

    for token in page.tokens:
        _, y0, _, y1 = token.bbox_norm
        cy = (y0 + y1) * 0.5
        h = y1 - y0
        marker = f"[{token.token_id}]{token.text}"

        if prev_cy is not None and abs(cy - prev_cy) > max(prev_h, h) * 0.6:
            lines.append(current_line)
            current_line = [marker]
        else:
            current_line.append(marker)

        prev_cy = cy
        prev_h = h

    if current_line:
        lines.append(current_line)

    return "\n".join(" ".join(line) for line in lines)


class _CacheSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: str = "./data"


def default_cache_dir() -> Path:
    """Return the default compressed page-token cache directory under DATA_DIR.

    core_verify stays free of the platform package, so this mirrors
    ``sourcetrace_platform.paths.pages_cache_dir``; a platform test keeps them equal.
    """
    env_dir = os.getenv("DATA_DIR")
    if env_dir:
        return Path(env_dir) / "extract" / "pages"
    configured = _CacheSettings().data_dir
    return Path(configured or "./data") / "extract" / "pages"


def write_cached_document(doc: ParsedDocument, cache_dir: Path) -> Path:
    """Atomically serialize ParsedDocument to gzipped JSON under cache_dir/{doc_id}.json.gz."""
    validate_doc_id(doc.doc_id)
    cache_file = resolve_safe_output_path(cache_dir, f"{doc.doc_id}.json.gz")
    stored_doc = doc.model_copy(update={"cache_path": str(cache_file)})
    compressed = gzip.compress(stored_doc.model_dump_json().encode("utf-8"))
    atomic_write_bytes(cache_file, compressed)
    return cache_file


def read_cached_document(
    cache_path: Path,
    max_bytes: int = DEFAULT_MAX_CACHE_BYTES,
) -> ParsedDocument:
    """Load a ParsedDocument from a gzipped JSON cache file with an uncompressed size cap."""
    with gzip.open(cache_path, "rb") as fh:
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise DocumentParseError(
            f"Cached document exceeds max uncompressed size ({max_bytes} bytes): {cache_path}"
        )
    return ParsedDocument.model_validate_json(raw.decode("utf-8"))
