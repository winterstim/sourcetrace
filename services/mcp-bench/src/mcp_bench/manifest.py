import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from mcp_bench.files import FileSizeLimitError, read_bounded_text
from mcp_bench.models import BenchmarkManifest, ManifestDocument, TruthSidecar

MAX_MANIFEST_DOCUMENTS = 100
MAX_MANIFEST_SOURCE_BYTES = 100 * 1024 * 1024
MAX_SOURCE_BYTES = 50 * 1024 * 1024


class ManifestError(ValueError):
    """Raised when a benchmark manifest or referenced document path is invalid."""


@dataclass(slots=True)
class LoadedManifest:
    """Validated benchmark manifest with resolved safe document paths."""

    manifest: BenchmarkManifest
    manifest_path: Path
    docs_by_id: dict[str, ManifestDocument]
    doc_paths: dict[str, Path]
    doc_bytes: dict[str, bytes]


def _find_workspace_root(start: Path) -> Path:
    for parent in (start, *start.parents):
        if (parent / ".git").exists():
            return parent
    return start


def resolve_safe_manifest_path(raw_path: str, base_roots: tuple[Path, ...]) -> Path:
    """Resolve a relative manifest asset path strictly inside one of base_roots."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        raise ManifestError(f"Absolute path is not allowed in manifest: {raw_path!r}")
    if ".." in candidate.parts:
        raise ManifestError(f"Path traversal is not allowed in manifest: {raw_path!r}")

    for root in base_roots:
        resolved_root = root.resolve()
        resolved = (resolved_root / candidate).resolve()
        if resolved == resolved_root or not resolved.is_relative_to(resolved_root):
            continue
        if resolved.is_file():
            return resolved

    resolved_first = (base_roots[0].resolve() / candidate).resolve()
    if not resolved_first.is_relative_to(base_roots[0].resolve()):
        raise ManifestError(f"Manifest path escapes base directory: {raw_path!r}")
    raise ManifestError(f"Referenced manifest file does not exist: {raw_path!r}")


def _read_source_safely(raw_path: str, base_roots: tuple[Path, ...], *, max_bytes: int) -> bytes:
    path = Path(raw_path)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ManifestError(f"Unsafe document path: {raw_path!r}")
    limit = min(MAX_SOURCE_BYTES, max_bytes)
    for root in base_roots:
        fds: list[int] = []
        try:
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            fds.append(fd)
            for part in path.parts[:-1]:
                fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                fds.append(fd)
            fd = os.open(path.parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            fds.append(fd)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ManifestError("Document source must be a regular file")
            if info.st_size > limit:
                raise ManifestError("Document source exceeds size limit")
            with os.fdopen(os.dup(fd), "rb") as source:
                data = source.read(limit + 1)
            if len(data) > limit:
                raise ManifestError("Document source exceeds size limit")
            return data
        except OSError:
            continue
        finally:
            for descriptor in reversed(fds):
                os.close(descriptor)
    raise ManifestError(f"Cannot safely open document source: {raw_path!r}")


def _read_manifest_text(path: Path) -> str:
    try:
        return read_bounded_text(path)
    except (FileSizeLimitError, UnicodeDecodeError) as exc:
        raise ManifestError(str(exc)) from exc


def load_manifest(manifest_path: Path) -> LoadedManifest:
    """Load and validate a benchmark manifest and any referenced ground-truth sidecars."""
    resolved_manifest = manifest_path.resolve()
    if not resolved_manifest.is_file():
        raise ManifestError(f"Manifest file not found: {resolved_manifest}")

    raw_data = json.loads(_read_manifest_text(resolved_manifest))
    if isinstance(raw_data, dict) and "documents" not in raw_data and "docs" in raw_data:
        raw_data = {**raw_data, "documents": raw_data["docs"]}

    manifest = BenchmarkManifest.model_validate(raw_data)
    if len(manifest.documents) > MAX_MANIFEST_DOCUMENTS:
        raise ManifestError("Manifest document count exceeds limit")
    manifest_dir = resolved_manifest.parent
    workspace_root = _find_workspace_root(manifest_dir)
    base_roots = (
        (manifest_dir, workspace_root) if workspace_root != manifest_dir else (manifest_dir,)
    )

    docs_by_id: dict[str, ManifestDocument] = {}
    doc_paths: dict[str, Path] = {}
    doc_bytes: dict[str, bytes] = {}
    enriched_docs: list[ManifestDocument] = []
    retained_bytes = 0

    for doc in manifest.documents:
        if doc.doc_id in docs_by_id:
            raise ManifestError(f"Duplicate doc_id in manifest: {doc.doc_id}")

        resolved_doc_path = resolve_safe_manifest_path(doc.file_path, base_roots)
        source_bytes = _read_source_safely(
            doc.file_path, base_roots, max_bytes=MAX_MANIFEST_SOURCE_BYTES - retained_bytes
        )
        retained_bytes += len(source_bytes)
        actual_digest = hashlib.sha256(source_bytes).hexdigest()
        if actual_digest != doc.doc_id:
            raise ManifestError(f"Document SHA-256 does not match doc_id: {doc.doc_id}")
        resolved_doc = doc
        if not doc.expected_fields and doc.ground_truth_path:
            truth_path = resolve_safe_manifest_path(doc.ground_truth_path, base_roots)
            sidecar = TruthSidecar.model_validate_json(_read_manifest_text(truth_path))
            if sidecar.doc_id != doc.doc_id:
                raise ManifestError(
                    f"Truth sidecar doc_id {sidecar.doc_id} != manifest doc_id {doc.doc_id}"
                )
            resolved_doc = doc.model_copy(update={"expected_fields": sidecar.expected_fields})

        docs_by_id[resolved_doc.doc_id] = resolved_doc
        doc_paths[resolved_doc.doc_id] = resolved_doc_path
        doc_bytes[resolved_doc.doc_id] = source_bytes
        enriched_docs.append(resolved_doc)

    return LoadedManifest(
        manifest=manifest.model_copy(update={"documents": enriched_docs}),
        manifest_path=resolved_manifest,
        docs_by_id=docs_by_id,
        doc_paths=doc_paths,
        doc_bytes=doc_bytes,
    )
