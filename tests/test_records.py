import json
from pathlib import Path

import geopandas as gpd
import mercantile
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from rasterio.transform import from_bounds

from sitelens.adjust import adjust_image
from sitelens.classify import WEIGHTS_SHA256
from sitelens.crops import extract_crops
from sitelens.records import build_records
from sitelens.tiles import Mosaic

FIXTURES = Path(__file__).parent / "fixtures"
LABELS_CSV = Path(__file__).parents[1] / "data" / "noto_crops" / "labels.csv"
PUBLISHED_PIVOT = 86
SOURCE = {"layer": "20240102noto_wazimanaka_0111do", "zoom": 18}


@pytest.fixture
def scene():
    """The fixture tile cut into crops, as run_inference will cut a mosaic."""
    raw = np.asarray(Image.open(FIXTURES / "tile_18_230758_101671.png").convert("RGBA"))[..., :3]
    adjusted, _ = adjust_image(np.ascontiguousarray(raw), pivot=PUBLISHED_PIVOT)
    b = mercantile.xy_bounds(mercantile.Tile(230758, 101671, 18))
    mosaic = Mosaic(adjusted, from_bounds(b.left, b.bottom, b.right, b.top, 256, 256), "EPSG:3857", [], [])
    footprints = gpd.read_file(FIXTURES / "footprints_18_230758_101671.geojson").set_index("fid")
    footprints = footprints.sort_values("read_index")
    _, kept, _ = extract_crops(mosaic, footprints)
    return kept, footprints


def build(kept, footprints, probs, **kwargs):
    args = {"source": SOURCE, "raster_crs": "EPSG:3857", "pivot": PUBLISHED_PIVOT} | kwargs
    return build_records(kept, probs, footprints, **args)


def test_one_json_record_per_kept_crop_in_order(scene):
    kept, footprints = scene
    records = build(kept, footprints, [0.1, 0.6, 0.3])
    assert [r["name"] for r in records] == ["bldg_000985.png", "bldg_000986.png", "bldg_000988.png"]
    assert [r["fid"] for r in records] == [15179, 29428, 9907]
    assert [r["s_fid"] for r in records] == list(footprints.loc[kept.index, "s_fid"])
    assert json.loads(json.dumps(records)) == records


def test_prediction_follows_the_threshold_and_is_kept_apart_from_the_reference(scene):
    kept, footprints = scene
    records = build(kept, footprints, [0.4999, 0.5, 1.0])
    assert [r["predicted"] for r in records] == ["survived", "destroyed", "destroyed"]
    assert [r["p_destroyed"] for r in records] == [0.4999, 0.5, 1.0]
    for r, damage in zip(records, kept["damage_val"]):
        assert r["reference_damage_val"] == damage
        assert r["reference_label"] == {0: "survived", 1: "destroyed"}[damage]
        assert "damage_val" not in r and "label" not in r


def test_every_record_says_where_it_came_from(scene):
    kept, footprints = scene
    records = build(kept, footprints, [0.1, 0.6, 0.3])
    for r, (_, crop) in zip(records, kept.iterrows()):
        p = r["provenance"]
        assert p["source"] == SOURCE
        assert p["raster_crs"] == "EPSG:3857"
        assert p["preprocessing"]["adjust"]["pivot"] == PUBLISHED_PIVOT
        assert p["preprocessing"]["gdal"] and p["preprocessing"]["rasterio"]
        assert p["weights_sha256"] == WEIGHTS_SHA256
        assert p["threshold"] == 0.5 and p["precision"] == "ieee"
        assert r["window"] == {k: crop[f"window_{k}"] for k in ("col_off", "row_off", "width", "height")}
    records[0]["provenance"]["source"]["zoom"] = 0
    assert records[1]["provenance"]["source"]["zoom"] == 18


def test_centroids_are_those_of_labels_csv(scene):
    kept, footprints = scene
    labels = pd.read_csv(LABELS_CSV)
    labels["name"] = labels.filepath.str.extract(r"(bldg_\d+\.png)")[0]
    labels = labels.set_index("name")
    for r in build(kept, footprints, [0.1, 0.6, 0.3]):
        # the fixture's GeoJSON keeps 9 decimals of the GeoPackage coordinates
        assert r["centroid_lon"] == pytest.approx(labels.loc[r["name"], "centroid_lon"], abs=1e-8)
        assert r["centroid_lat"] == pytest.approx(labels.loc[r["name"], "centroid_lat"], abs=1e-8)


def test_footprint_attributes_are_copied_when_present(scene):
    kept, footprints = scene
    assert all(r["usgs_mmi"] is None and r["gsi_fire"] is None for r in build(kept, footprints, [0.1, 0.6, 0.3]))
    footprints = footprints.assign(
        municipality="Wajima", conf="high", GSI_fire=np.int64(1), GSI_tsunami=0, GSI_slope_failure=0,
        USGS_MMI=np.float64(6.8),
    )
    r = build(kept, footprints, [0.1, 0.6, 0.3])[0]
    assert (r["municipality"], r["conf"], r["gsi_fire"], r["usgs_mmi"]) == ("Wajima", "high", 1, 6.8)
    assert type(r["gsi_fire"]) is int and type(r["usgs_mmi"]) is float


def test_no_crops_give_no_records(scene):
    kept, footprints = scene
    assert build(kept.iloc[:0], footprints, []) == []


@pytest.mark.parametrize(
    "change, message",
    [
        ({"probs": [0.1, 0.6]}, "expected 3 probabilities"),
        ({"probs": [0.1, 0.6, 1.2]}, r"\[0, 1\]"),
        ({"probs": [0.1, 0.6, float("nan")]}, r"\[0, 1\]"),
        ({"source": {}}, "where the raster came from"),
        ({"drop": True}, "not in footprints"),
    ],
)
def test_bad_input_raises(scene, change, message):
    kept, footprints = scene
    probs = change.pop("probs", [0.1, 0.6, 0.3])
    if change.pop("drop", False):
        footprints = footprints.drop(index=kept.index[0])
    with pytest.raises(ValueError, match=message):
        build(kept, footprints, probs, **change)
