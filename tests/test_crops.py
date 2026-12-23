from pathlib import Path

import geopandas as gpd
import mercantile
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from rasterio.transform import from_bounds
from shapely import wkt

from sitelens.adjust import adjust_image
from sitelens.crops import crop_window, extract_crops
from sitelens.tiles import Mosaic

FIXTURES = Path(__file__).parent / "fixtures"
LABELS_CSV = Path(__file__).parents[1] / "data" / "noto_crops" / "labels.csv"
PUBLISHED_PIVOT = 86  # contrast pivot of the published mosaic, from the regeneration of 21 Dec
TILE = mercantile.Tile(230758, 101671, 18)


@pytest.fixture
def tile_mosaic():
    """The fixture tile, adjusted as the published mosaic was, in its own Web Mercator grid."""
    raw = np.asarray(Image.open(FIXTURES / "tile_18_230758_101671.png").convert("RGBA"))[..., :3]
    adjusted, _ = adjust_image(np.ascontiguousarray(raw), pivot=PUBLISHED_PIVOT)
    b = mercantile.xy_bounds(TILE)
    return Mosaic(adjusted, from_bounds(b.left, b.bottom, b.right, b.top, 256, 256), "EPSG:3857", [TILE], [])


@pytest.fixture
def footprints():
    frame = gpd.read_file(FIXTURES / "footprints_18_230758_101671.geojson").set_index("fid")
    return frame.sort_values("read_index")


def test_published_windows_legacy_exact_web_mercator_within_002_px():
    labels = pd.read_csv(LABELS_CSV)
    upper_left = mercantile.bounds(230755, 101669, 18)
    lower_right = mercantile.bounds(230761, 101674, 18)
    legacy = from_bounds(upper_left.west, lower_right.south, lower_right.east, upper_left.north, 1792, 1536)
    xy_ul = mercantile.xy_bounds(230755, 101669, 18)
    xy_lr = mercantile.xy_bounds(230761, 101674, 18)
    mercator = from_bounds(xy_ul.left, xy_lr.bottom, xy_lr.right, xy_ul.top, 1792, 1536)

    recorded = labels[["window_col_off", "window_row_off", "window_width", "window_height"]].to_numpy()
    bounds = [wkt.loads(polygon).bounds for polygon in labels["polygon_wkt"]]
    as_legacy = np.array([_window(crop_window(b, legacy, "EPSG:4326")) for b in bounds])
    as_mercator = np.array([_window(crop_window(b, mercator, "EPSG:3857")) for b in bounds])

    assert len(labels) == 1994
    assert np.abs(as_legacy - recorded).max() < 1e-9
    assert np.abs(as_mercator - recorded).max() < 0.02


def test_fixture_tile_gives_the_published_crops(tile_mosaic, footprints):
    images, kept, skipped = extract_crops(tile_mosaic, footprints)

    assert list(kept["name"]) == ["bldg_000985.png", "bldg_000986.png", "bldg_000988.png"]
    assert list(kept.index) == [15179, 29428, 9907]
    assert list(kept["label"]) == ["survived", "destroyed", "survived"]
    assert images.shape == (3, 64, 64, 3) and images.dtype == np.uint8
    # The two footprints on the tile's edge read mostly black here: skipped.
    assert dict(skipped["reason"]) == {60797: "edge_fill", 12488: "edge_fill"}
    # bldg_000985 reaches 3 px past the tile's west edge: black here, the
    # neighbouring tile in the published mosaic.
    assert list(kept["empty_fraction"] > 0) == [True, False, False]
    # The two inside the tile are near the published crops, not equal: those
    # were cut with the legacy EPSG:4326 georeferencing of the whole mosaic.
    for image, name in zip(images[1:], kept["name"].iloc[1:]):
        published = np.asarray(Image.open(FIXTURES / name).convert("RGB")).astype(int)
        assert np.abs(image.astype(int) - published).mean() < 2


def test_only_labels_0_and_1_are_cut_and_no_footprint_vanishes(tile_mosaic, footprints):
    footprints.loc[9907, "damage_val"] = 99
    footprints.loc[15179, "damage_val"] = 9
    footprints.loc[29428, "geometry"] = None
    images, kept, skipped = extract_crops(tile_mosaic, footprints)

    assert list(kept.index) == [] and images.shape == (0, 64, 64, 3)
    assert sorted(skipped.index) == sorted(footprints.index)
    assert skipped.loc[[15179, 9907, 29428], "reason"].tolist() == ["obstructed", "inconsistent_footprint", "no_geometry"]
    assert list(skipped.index) == list(footprints.index)  # read order


def test_an_unexpected_damage_value_raises(tile_mosaic, footprints):
    footprints.loc[9907, "damage_val"] = 2
    with pytest.raises(ValueError, match="unexpected damage values"):
        extract_crops(tile_mosaic, footprints)


def test_flat_image_is_skipped_as_low_variance(tile_mosaic, footprints):
    flat = Mosaic(np.full_like(tile_mosaic.image, 128), tile_mosaic.transform, tile_mosaic.crs, [], [])
    images, kept, skipped = extract_crops(flat, footprints)

    # The black border of bldg_000985 counts towards its variation, as in the legacy filter.
    assert list(kept.index) == [15179] and images.shape == (1, 64, 64, 3)
    assert skipped.loc[[29428, 9907], "reason"].eq("low_variance").all()


def test_footprints_in_another_crs_raise(tile_mosaic, footprints):
    with pytest.raises(ValueError, match="EPSG:4326"):
        extract_crops(tile_mosaic, footprints.to_crs("EPSG:3857"))


def _window(window):
    return window.col_off, window.row_off, window.width, window.height
