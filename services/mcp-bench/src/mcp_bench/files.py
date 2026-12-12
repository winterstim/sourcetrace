import os
from pathlib import Path

from core_verify.tokens import atomic_write_bytes

DEFAULT_MAX_JSON_BYTES = 16 * 1024 * 1024


class FileSizeLimitError(ValueError):
    """Raised when a JSON or text artifact exceeds the configured byte limit."""


def atomic_write_text(target: Path, text: str) -> None:
    """Atomically write UTF-8 text to target using a temp file in the same directory."""
    atomic_write_bytes(target, text.encode("utf-8"))


def read_bounded_text(path: Path, *, max_bytes: int = DEFAULT_MAX_JSON_BYTES) -> str:
    """Read a UTF-8 text file while rejecting payloads larger than max_bytes."""
    with path.open("rb") as fh:
        file_size = os.fstat(fh.fileno()).st_size
        if file_size > max_bytes:
            raise FileSizeLimitError(
                f"File {path.name} ({file_size} bytes) exceeds limit of {max_bytes} bytes"
            )
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise FileSizeLimitError(f"File {path.name} exceeds limit of {max_bytes} bytes")
    return raw.decode("utf-8")
