"""Content fingerprints of published files, used to tell whether a build changed anything."""

import hashlib
from collections.abc import Iterable
from pathlib import Path


def fingerprint_files(base: Path, files: Iterable[Path]) -> list[tuple[str, str]]:
    """Return ``(path relative to base, sha256)`` for each file, sorted by path."""
    return [
        (path.relative_to(base).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(files)
        if path.is_file()
    ]


def no_fingerprint(ctx: object) -> list[tuple[str, str]]:
    """Fingerprint of a target that publishes no local file."""
    del ctx
    return []
