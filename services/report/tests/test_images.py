from pathlib import Path

import pytest
from conftest import make_png
from PIL import Image

from report.images import (
    BBoxError,
    bbox_to_rect,
    convert_page_to_webp,
    page_asset_name,
    validate_bbox,
)


def test_bbox_maps_to_exact_svg_rect() -> None:
    assert bbox_to_rect((0.25, 0.5, 0.75, 0.625)) == (0.25, 0.5, 0.5, 0.125)


def test_bbox_rect_rounds_to_six_places() -> None:
    x, y, w, h = bbox_to_rect((0.1, 0.2, 0.3333333, 0.4))
    assert (x, y, w, h) == (0.1, 0.2, 0.233333, 0.2)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        (0.1, 0.1, 0.2),
        (0.5, 0.1, 0.4, 0.2),
        (0.1, 0.5, 0.2, 0.5),
        (-0.1, 0.1, 0.2, 0.2),
        (0.1, 0.1, 1.2, 0.2),
    ],
)
def test_invalid_bbox_is_rejected(bad: tuple[float, ...] | None) -> None:
    with pytest.raises(BBoxError):
        validate_bbox(bad)


def test_webp_is_width_limited_and_smaller_than_png(tmp_path: Path) -> None:
    source = tmp_path / "page.png"
    make_png(source, (1700, 2200))
    dest = tmp_path / "out" / "page.webp"
    width, height = convert_page_to_webp(source, dest)
    assert width == 1200
    assert height == round(2200 * 1200 / 1700)
    with Image.open(dest) as image:
        assert image.format == "WEBP"
        assert image.size == (width, height)
        assert not image.info.get("exif")
    assert dest.stat().st_size < source.stat().st_size


def test_small_pages_are_not_upscaled(tmp_path: Path) -> None:
    source = tmp_path / "small.png"
    make_png(source, (600, 800))
    assert convert_page_to_webp(source, tmp_path / "small.webp") == (600, 800)


def test_asset_name_contract() -> None:
    assert page_asset_name("ab" * 32, 3) == f"{'ab' * 32}_p3.webp"


def test_hero_crop_is_rendered_large_enough_to_stay_sharp(tmp_path: Path) -> None:
    from report.images import HERO_MIN_WIDTH, crop_around

    source = tmp_path / "page.png"
    make_png(source, (816, 1056))
    crop_w, crop_h, rect = crop_around(source, tmp_path / "hero.webp", (0.40, 0.40, 0.55, 0.43))
    assert crop_w >= HERO_MIN_WIDTH == 816
    with Image.open(tmp_path / "hero.webp") as image:
        assert image.size == (crop_w, crop_h)
    x, y, w, h = rect
    assert 0 <= x < x + w <= 1 and 0 <= y < y + h <= 1
    # the box still marks the same words: 15% of the page width out of a 34% window
    assert abs(w - 0.15 / 0.34) < 0.01


def test_hero_crop_of_a_large_page_is_at_least_twice_its_native_size(tmp_path: Path) -> None:
    from report.images import crop_around

    source = tmp_path / "big.png"
    make_png(source, (1700, 2200))
    crop_w, _h, _rect = crop_around(source, tmp_path / "hero.webp", (0.40, 0.40, 0.55, 0.43))
    assert crop_w >= 2 * round(0.34 * 1700) - 2
