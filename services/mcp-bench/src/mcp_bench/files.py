import os
import tempfile
from pathlib import Path

DEFAULT_MAX_JSON_BYTES = 16 * 1024 * 1024


class FileSizeLimitError(ValueError):
    """Raised when a JSON or text artifact exceeds the configured byte limit."""


def atomic_write_text(target: Path, text: str) -> None:
    """Atomically write UTF-8 text to target using a temp file in the same directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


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
