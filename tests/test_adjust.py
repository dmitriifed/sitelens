import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageStat

from sitelens.adjust import adjust_image, contrast_pivot


def legacy_adjust(rgb):
    """The adjustment as pipeline/fetch_gsi_tiles.py applied it (lines 186-190)."""
    image = Image.fromarray(rgb)
    image = ImageEnhance.Brightness(image).enhance(1 + 30 / 255)
    image = ImageEnhance.Contrast(image).enhance(1.5)
    arr = np.array(image).astype(np.float32) / 255.0
    arr = np.clip(arr**0.7, 0, 1)
    return (arr * 255).astype(np.uint8)


def legacy_pivot(rgb):
    """The mean grey level PIL's Contrast pivots on, after brightening."""
    bright = ImageEnhance.Brightness(Image.fromarray(rgb)).enhance(1 + 30 / 255)
    return int(ImageStat.Stat(bright.convert("L")).mean[0] + 0.5)


@pytest.mark.parametrize("fill", range(0, 256, 15))
def test_every_grey_level_matches_legacy(fill):
    # All 256 levels in each channel, beside a block whose value moves the pivot.
    levels = np.arange(256, dtype=np.uint8)
    ramp = np.stack([levels, levels[::-1], np.roll(levels, 85)], axis=-1)[None, :, :]
    block = np.full((1, 512, 3), fill, dtype=np.uint8)
    rgb = np.concatenate([ramp, block], axis=1)

    adjusted, pivot = adjust_image(rgb)

    assert pivot == legacy_pivot(rgb)
    np.testing.assert_array_equal(adjusted, legacy_adjust(rgb))


@pytest.mark.parametrize("seed", range(10))
def test_random_images_match_legacy(seed):
    rng = np.random.default_rng(seed)
    low, high = sorted(rng.integers(0, 256, size=2))
    shape = (int(rng.integers(5, 60)), int(rng.integers(5, 60)), 3)
    rgb = rng.integers(low, high + 1, size=shape, dtype=np.uint8)

    adjusted, pivot = adjust_image(rgb)

    assert pivot == legacy_pivot(rgb) == contrast_pivot(rgb)
    np.testing.assert_array_equal(adjusted, legacy_adjust(rgb))


def test_part_adjusted_with_the_whole_pivot_equals_that_part_of_the_whole():
    rng = np.random.default_rng(7)
    whole = rng.integers(0, 256, size=(40, 50, 3), dtype=np.uint8)
    whole[:20] //= 3  # a dark half, so the part's own pivot differs from the whole's

    adjusted_whole, pivot = adjust_image(whole)
    part = whole[5:25, 10:30]
    adjusted_part, used = adjust_image(part, pivot=pivot)

    assert used == pivot
    assert contrast_pivot(part) != pivot
    np.testing.assert_array_equal(adjusted_part, adjusted_whole[5:25, 10:30])


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((4, 4, 3), dtype=np.float32),
        np.zeros((4, 4), dtype=np.uint8),
        np.zeros((4, 4, 4), dtype=np.uint8),
    ],
    ids=["float", "grey", "rgba"],
)
def test_wrong_dtype_or_shape_raises(bad):
    with pytest.raises(ValueError, match="H x W x 3 uint8"):
        adjust_image(bad)
