from pathlib import Path

from PIL import Image

from report.models import BBox

MAX_WIDTH = 1200
WEBP_QUALITY = 78


class BBoxError(ValueError):
    """Raised when a bounding box is not a valid normalized rectangle."""


def validate_bbox(raw: tuple[float, ...] | list[float] | None) -> BBox:
    """Return a checked normalized box with 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1."""
    if raw is None or len(raw) != 4:
        raise BBoxError(f"bbox_norm must have four numbers, got {raw!r}")
    x0, y0, x1, y1 = (float(v) for v in raw)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise BBoxError(f"bbox_norm outside the unit square or empty: {raw!r}")
    return (x0, y0, x1, y1)


def bbox_to_rect(bbox: BBox) -> tuple[float, float, float, float]:
    """Map [x0, y0, x1, y1] to an SVG rect (x, y, width, height) in a 0..1 viewBox."""
    x0, y0, x1, y1 = validate_bbox(bbox)
    return (round(x0, 6), round(y0, 6), round(x1 - x0, 6), round(y1 - y0, 6))


def page_asset_name(doc_id: str, page_num: int) -> str:
    """File name of a published page image."""
    return f"{doc_id}_p{page_num}.webp"


def convert_page_to_webp(source: Path, dest: Path) -> tuple[int, int]:
    """Write a width-limited WebP without metadata and return its (width, height)."""
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    if image.width > MAX_WIDTH:
        height = max(1, round(image.height * MAX_WIDTH / image.width))
        image = image.resize((MAX_WIDTH, height), Image.Resampling.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    image.save(dest, format="WEBP", quality=WEBP_QUALITY, exif=b"")
    return image.width, image.height
