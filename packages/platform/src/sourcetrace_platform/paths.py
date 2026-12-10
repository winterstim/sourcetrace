"""The DATA_DIR layout in one place: where pages, artifacts, ingest output and staging live."""

from pathlib import Path


def ingest_root(data_dir: Path) -> Path:
    """Return the base directory for ingested documents and manifests."""
    return data_dir / "ingest_docs"


def pages_cache_dir(data_dir: Path) -> Path:
    """Return the compressed page-token cache directory."""
    return data_dir / "extract" / "pages"


def artifacts_dir(data_dir: Path) -> Path:
    """Return the base directory for generated artifacts."""
    return data_dir / "artifacts"


def artifacts_pages_dir(data_dir: Path) -> Path:
    """Return the rendered upright page image directory."""
    return artifacts_dir(data_dir) / "pages"


def page_image_name(doc_id: str, page_num: int) -> str:
    """Return the file name of a rendered page image."""
    return f"{doc_id}_p{page_num}.png"


def page_image_path(data_dir: Path, doc_id: str, page_num: int) -> Path:
    """Return the rendered page image path for one page of a document."""
    return artifacts_pages_dir(data_dir) / page_image_name(doc_id, page_num)


def staging_dir(data_dir: Path, service: str) -> Path:
    """Return the working directory a service uses for staging files."""
    return data_dir / "staging" / service
