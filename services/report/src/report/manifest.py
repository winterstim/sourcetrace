"""Which documents are in scope for the current build."""

import json
from pathlib import Path

import structlog

_logger = structlog.get_logger("report.manifest")


def latest_manifest_doc_ids(path: Path) -> frozenset[str] | None:
    """Document ids named by the latest ingest manifest, or None when there is no usable one.

    A document superseded by a newer filing drops out of the manifest, so its old facts must
    not be published (its rendered pages may no longer exist on an ephemeral runner).
    """
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = payload["documents"]
        return frozenset(str(entry["doc_id"]).strip() for entry in entries)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _logger.warning("manifest_unreadable", path=str(path), error=type(exc).__name__)
        return None
