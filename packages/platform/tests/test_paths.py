from pathlib import Path

import pytest

from sourcetrace_platform import paths
from sourcetrace_platform.config import BasePlatformSettings


def test_data_dir_layout_helpers() -> None:
    root = Path("/data")
    doc = "a" * 64
    assert paths.ingest_root(root) == root / "ingest_docs"
    assert paths.pages_cache_dir(root) == root / "extract" / "pages"
    assert paths.artifacts_pages_dir(root) == root / "artifacts" / "pages"
    assert paths.page_image_path(root, doc, 3) == root / "artifacts" / "pages" / f"{doc}_p3.png"
    assert paths.staging_dir(root, "svc") == root / "staging" / "svc"


def test_settings_methods_follow_data_dir() -> None:
    settings = BasePlatformSettings(database_url="postgres://x/y", data_dir=Path("/d"))  # type: ignore[arg-type]
    assert settings.ingest_root() == Path("/d/ingest_docs")
    assert settings.artifacts_root() == Path("/d/artifacts")
    assert settings.page_image_path("id", 2) == Path("/d/artifacts/pages/id_p2.png")


def test_core_verify_default_cache_dir_matches_platform_layout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core_verify import default_cache_dir

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert default_cache_dir() == paths.pages_cache_dir(tmp_path)
