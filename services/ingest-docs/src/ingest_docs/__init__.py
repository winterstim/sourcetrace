"""Document ingestion service for SEC EDGAR filings and synthetic invoices."""

from ingest_docs.config import IngestDocsSettings, require_sec_user_agent
from ingest_docs.models import (
    BBoxNorm,
    DegradationProfile,
    DocSource,
    DocType,
    DocumentOutcome,
    DocumentTruth,
    ExpectedFieldTruth,
    IngestManifest,
    IngestRunResult,
    ManifestDocument,
    MimeType,
    QuarantineRecord,
    RotationDeg,
    RunStatus,
    SourceBatch,
    SourceItem,
    SourceRequest,
    ValueType,
)
from ingest_docs.runner import run_ingest
from ingest_docs.sources import SOURCE_REGISTRY, get_source_fetcher, list_sources

__all__ = [
    "SOURCE_REGISTRY",
    "BBoxNorm",
    "DegradationProfile",
    "DocSource",
    "DocType",
    "DocumentOutcome",
    "DocumentTruth",
    "ExpectedFieldTruth",
    "IngestDocsSettings",
    "IngestManifest",
    "IngestRunResult",
    "ManifestDocument",
    "MimeType",
    "QuarantineRecord",
    "RotationDeg",
    "RunStatus",
    "SourceBatch",
    "SourceItem",
    "SourceRequest",
    "ValueType",
    "get_source_fetcher",
    "list_sources",
    "require_sec_user_agent",
    "run_ingest",
]
