from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from core_verify import FieldLabels
from core_verify.models import (
    FieldCandidate,
    ReasonCode,
    RejectedField,
    TokenCitation,
    ValueType,
)
from extract.models import CitationOutput, ExtractionOutput


class UnknownDocTypeError(ValueError):
    """Raised when an unregistered document type name is requested."""


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """Schema specification for a single extractable field of a document type."""

    field_path: str
    value_type: ValueType
    description: str
    required: bool = True
    supports_scale: bool = False
    example: str | None = None
    keywords: tuple[str, ...] = ()
    latest_period_only: bool = False
    consolidated_total: bool = False
    metadata_key: str | None = None
    # Row labels (lower case, whole label) and sentence phrases that name this field in a
    # document. Handed to the verifier as data; empty means the field is not label-checked.
    row_label_patterns: tuple[str, ...] = ()
    phrase_patterns: tuple[str, ...] = ()
    deny_patterns: tuple[str, ...] = ()
    deny_unless_sole_column: tuple[str, ...] = ()
    whole_measure_patterns: tuple[str, ...] = ()
    total_caption_deny: tuple[str, ...] = ()
    neutral_headings: tuple[str, ...] = ()
    prose_neutral_words: tuple[str, ...] = ()
    prose_after_deny: tuple[str, ...] = ()
    prose_tail_deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.metadata_key is not None and self.value_type not in ("string", "date"):
            raise ValueError(
                f"Field {self.field_path!r}: only string and date fields can come from metadata"
            )


CandidateConverter = Callable[
    [BaseModel, "DocTypeSpec"],
    tuple[list[FieldCandidate], list[RejectedField]],
]


@dataclass(frozen=True, slots=True)
class DocTypeSpec:
    """Plugin definition for a document type, combining schema, fields, and prompt."""

    name: str
    schema_version: str
    description: str
    fields: tuple[FieldSpec, ...]
    system_prompt: str
    response_schema: type[BaseModel] = ExtractionOutput
    to_candidates: CandidateConverter | None = None
    page_keywords: tuple[str, ...] = ()

    def field_labels(self) -> dict[str, FieldLabels]:
        """Row-label rules of the fields that declare them, keyed by field path."""
        return {
            f.field_path: FieldLabels(
                f.row_label_patterns,
                f.phrase_patterns,
                deny_patterns=f.deny_patterns,
                deny_unless_sole_column=f.deny_unless_sole_column,
                whole_measure_patterns=f.whole_measure_patterns,
                total_caption_deny=f.total_caption_deny,
                neutral_headings=f.neutral_headings,
                prose_neutral_words=f.prose_neutral_words,
                prose_after_deny=f.prose_after_deny,
                prose_tail_deny=f.prose_tail_deny,
            )
            for f in self.fields
            if f.row_label_patterns
        }


DOC_TYPE_REGISTRY: dict[str, DocTypeSpec] = {}


def load_prompt_file(prompt_path: Path) -> str:
    """Load and validate a non-empty prompt template file."""
    text = prompt_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Prompt file is empty: {prompt_path}")
    return text


def register_doc_type(spec: DocTypeSpec) -> DocTypeSpec:
    """Register a document type plugin by its canonical name."""
    if not spec.name or not spec.name.strip():
        raise ValueError("DocTypeSpec.name must be non-empty")
    if not spec.schema_version or not spec.schema_version.strip():
        raise ValueError("DocTypeSpec.schema_version must be non-empty")
    if not spec.fields:
        raise ValueError(f"DocTypeSpec {spec.name!r} must define at least one FieldSpec")
    seen_paths: set[str] = set()
    for field_spec in spec.fields:
        if not field_spec.field_path or field_spec.field_path in seen_paths:
            raise ValueError(
                f"Duplicate or empty field_path {field_spec.field_path!r} in {spec.name!r}"
            )
        seen_paths.add(field_spec.field_path)
    DOC_TYPE_REGISTRY[spec.name] = spec
    return spec


def get_doc_type(name: str) -> DocTypeSpec:
    """Look up a registered document type plugin by name."""
    spec = DOC_TYPE_REGISTRY.get(name)
    if spec is None:
        available = ", ".join(sorted(DOC_TYPE_REGISTRY))
        raise UnknownDocTypeError(
            f"Unknown document type {name!r}; registered types: {available or '(none)'}"
        )
    return spec


def list_doc_types() -> tuple[str, ...]:
    """Return sorted names of all registered document types."""
    return tuple(sorted(DOC_TYPE_REGISTRY))


def _to_token_citation(citation: CitationOutput | None) -> TokenCitation | None:
    if citation is None:
        return None
    return TokenCitation(
        page_num=citation.page_num,
        token_ids=list(citation.token_ids),
        source_quote=citation.source_quote,
    )


def default_output_to_candidates(
    parsed: BaseModel,
    spec: DocTypeSpec,
) -> tuple[list[FieldCandidate], list[RejectedField]]:
    """Convert an ExtractionOutput payload into core_verify FieldCandidates and schema rejects."""
    if spec.to_candidates is not None:
        return spec.to_candidates(parsed, spec)
    if not isinstance(parsed, ExtractionOutput):
        raise TypeError(
            f"Expected ExtractionOutput for doc_type {spec.name!r}, got {type(parsed).__name__}"
        )

    fields_by_path = {field_spec.field_path: field_spec for field_spec in spec.fields}
    path_counts = Counter(item.field_path for item in parsed.fields)
    candidates: list[FieldCandidate] = []
    schema_rejected: list[RejectedField] = []
    handled_paths: set[str] = set()

    for item in parsed.fields:
        if item.field_path in handled_paths:
            continue
        handled_paths.add(item.field_path)
        field_spec = fields_by_path.get(item.field_path)
        citation = _to_token_citation(item.citation)
        if field_spec is None:
            schema_rejected.append(
                RejectedField(
                    field_path=item.field_path,
                    proposed_value=item.value,
                    proposed_citation=citation,
                    reason_code=ReasonCode.SCHEMA_INVALID,
                    reason_detail=(
                        f"Unexpected field_path {item.field_path!r} for doc_type {spec.name!r}"
                    ),
                )
            )
            continue
        if path_counts[item.field_path] > 1:
            schema_rejected.append(
                RejectedField(
                    field_path=item.field_path,
                    proposed_value=None,
                    proposed_citation=None,
                    reason_code=ReasonCode.SCHEMA_INVALID,
                    reason_detail=(
                        f"Duplicate field_path {item.field_path!r} appeared "
                        f"{path_counts[item.field_path]} times in model response"
                    ),
                )
            )
            continue
        candidates.append(
            FieldCandidate(
                field_path=item.field_path,
                value=item.value,
                value_type=field_spec.value_type,
                currency=item.currency,
                scale_factor=item.scale_factor,
                scale_citation=_to_token_citation(item.scale_citation),
                status=item.status,
                refusal_reason=item.refusal_reason,
                citation=citation,
            )
        )

    for field_spec in spec.fields:
        if field_spec.required and field_spec.field_path not in handled_paths:
            schema_rejected.append(
                RejectedField(
                    field_path=field_spec.field_path,
                    proposed_value=None,
                    proposed_citation=None,
                    reason_code=ReasonCode.SCHEMA_INVALID,
                    reason_detail=(
                        f"Missing required field {field_spec.field_path!r} in model response"
                    ),
                )
            )

    return candidates, schema_rejected
