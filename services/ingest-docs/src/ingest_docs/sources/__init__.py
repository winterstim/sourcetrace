from collections.abc import Callable

import structlog

from ingest_docs.config import IngestDocsSettings
from ingest_docs.models import DocSource, SourceBatch, SourceRequest
from ingest_docs.sources.edgar import fetch_edgar_batch
from ingest_docs.sources.synthetic import fetch_synthetic_batch

SourceFetcher = Callable[
    [SourceRequest, IngestDocsSettings, structlog.typing.FilteringBoundLogger],
    SourceBatch,
]

SOURCE_REGISTRY: dict[str, SourceFetcher] = {
    "edgar": fetch_edgar_batch,
    "synthetic_invoice": fetch_synthetic_batch,
}

_SOURCE_ALIASES: dict[str, str] = {
    "synthetic": "synthetic_invoice",
}


def normalize_source_name(name: str) -> str:
    """Normalize CLI source aliases to canonical source registry keys."""
    return _SOURCE_ALIASES.get(name, name)


def get_source_fetcher(name: str) -> SourceFetcher:
    """Look up a registered source fetcher by name."""
    canonical = normalize_source_name(name)
    fetcher = SOURCE_REGISTRY.get(canonical)
    if fetcher is None:
        available = ", ".join(sorted(SOURCE_REGISTRY))
        raise ValueError(f"Unknown source {name!r}; registered sources: {available}")
    return fetcher


def list_sources() -> tuple[str, ...]:
    """Return all registered source names."""
    return tuple(sorted(SOURCE_REGISTRY))


def cli_source_choices() -> tuple[str, ...]:
    """Return valid CLI --source choices derived from the source registry and aliases."""
    return ("all", *list_sources(), *sorted(_SOURCE_ALIASES))


def resolve_source_targets(raw_source: str) -> tuple[DocSource, tuple[str, ...]]:
    """Resolve a source selector into (canonical_doc_source, registered_source_names)."""
    canonical = normalize_source_name(raw_source)
    if canonical == "all":
        return "all", tuple(SOURCE_REGISTRY)
    if canonical in SOURCE_REGISTRY:
        return canonical, (canonical,)  # type: ignore[return-value]
    available = ", ".join(("all", *sorted(SOURCE_REGISTRY)))
    raise ValueError(f"Unknown source {raw_source!r}; registered sources: {available}")
