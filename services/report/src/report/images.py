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


HERO_WINDOW = (0.34, 0.12)  # crop width and height as fractions of the page
HERO_MIN_WIDTH = 816  # the crop is written at least this wide, and at least twice its native size
HERO_SCALE = 2.0
HERO_MAX_WIDTH = 1600  # a crop of a large raster is not enlarged past this width
MIN_BOX_PX = (10.0, 8.0)  # smallest highlight drawn, in page-image pixels


def crop_around(
    source: Path, dest: Path, bbox: BBox
) -> tuple[int, int, tuple[float, float, float, float]]:
    """Write a zoomed crop of ``source`` centred on ``bbox``.

    Returns the crop size in pixels and the box as (x, y, width, height) fractions of the
    crop, so the highlight keeps pointing at the same words.
    """
    x0, y0, x1, y1 = validate_bbox(bbox)
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    full_w, full_h = image.size
    win_w = max(HERO_WINDOW[0], x1 - x0 + 0.08)
    win_h = max(HERO_WINDOW[1], y1 - y0 + 0.06)
    win_w, win_h = min(win_w, 1.0), min(win_h, 1.0)
    left = min(max((x0 + x1) / 2 - win_w / 2, 0.0), 1.0 - win_w)
    top = min(max((y0 + y1) / 2 - win_h / 2, 0.0), 1.0 - win_h)
    box = (
        round(left * full_w),
        round(top * full_h),
        round((left + win_w) * full_w),
        round((top + win_h) * full_h),
    )
    crop = image.crop(box)
    cw, ch = crop.size
    # The crop is shown larger than the page itself, so it is resampled once here rather than
    # stretched by the browser.
    scale = max(HERO_SCALE, HERO_MIN_WIDTH / max(1, crop.width))
    scale = min(scale, max(HERO_MAX_WIDTH, HERO_MIN_WIDTH) / max(1, crop.width))
    scale = max(scale, HERO_MIN_WIDTH / max(1, crop.width))
    crop = crop.resize(
        (round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dest, format="WEBP", quality=WEBP_QUALITY, exif=b"")
    rect = (
        (x0 * full_w - box[0]) / cw,
        (y0 * full_h - box[1]) / ch,
        (x1 - x0) * full_w / cw,
        (y1 - y0) * full_h / ch,
    )
    return crop.width, crop.height, rect


def pad_box(bbox: BBox, width_px: int, height_px: int) -> BBox:
    """Grow a box that would be too small to see to the minimum size, around its centre."""
    x0, y0, x1, y1 = bbox
    out = [x0, y0, x1, y1]
    for axis, (lo, hi, size_px, minimum) in enumerate(
        ((x0, x1, width_px, MIN_BOX_PX[0]), (y0, y1, height_px, MIN_BOX_PX[1]))
    ):
        need = minimum / size_px if size_px > 0 else 0.0
        if hi - lo < need:
            centre = (lo + hi) / 2
            new_lo = min(max(centre - need / 2, 0.0), 1.0 - need)
            out[axis], out[axis + 2] = new_lo, new_lo + need
    return (out[0], out[1], out[2], out[3])
