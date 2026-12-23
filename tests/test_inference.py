import json
from pathlib import Path

import geopandas as gpd
import mercantile
import numpy as np
import pytest
import rasterio
import torch
from PIL import Image
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject

from sitelens import tiles as tiles_module
from sitelens.adjust import adjust_image, contrast_pivot
from sitelens.classify import TRAINING_PIVOT, build_model
from sitelens.inference import LAYER, read_geotiff, run_inference

FIXTURES = Path(__file__).parent / "fixtures"
TILE = mercantile.Tile(230758, 101671, 18)
TILE_PNG = (FIXTURES / "tile_18_230758_101671.png").read_bytes()
KEPT = {15179, 29428, 9907}
EDGE_FILL = {60797, 12488}


class Response:
    def __init__(self, status_code, content):
        self.status_code, self.content = status_code, content


class FakeSession:
    """Serves the fixture tile and nothing else."""

    def __init__(self, covered=True):
        self.covered = covered

    def get(self, url, timeout, headers):
        z, x, y = (int(p) for p in url.removesuffix(".png").split("/")[-3:])
        if self.covered and (x, y) == (TILE.x, TILE.y):
            return Response(200, TILE_PNG)
        return Response(404, b"")


@pytest.fixture(autouse=True)
def no_delay(monkeypatch):
    monkeypatch.setattr(tiles_module.time, "sleep", lambda s: None)


@pytest.fixture
def gpkg(tmp_path):
    """The five fixture footprints in a GeoPackage shaped like the Vescovo layer, with their own fids."""
    frame = gpd.read_file(FIXTURES / "footprints_18_230758_101671.geojson").sort_values("read_index")
    frame = frame.drop(columns="read_index")
    path = tmp_path / "noto.gpkg"
    frame.to_file(path, layer="v2.5", driver="GPKG")
    return path


@pytest.fixture
def model():
    torch.manual_seed(0)
    return build_model().eval()


@pytest.fixture
def raw_tile():
    return np.ascontiguousarray(np.asarray(Image.open(FIXTURES / "tile_18_230758_101671.png").convert("RGBA"))[..., :3])


def inner_bbox():
    b = mercantile.bounds(TILE)
    dx, dy = (b.east - b.west) / 4, (b.north - b.south) / 4
    return (b.west + dx, b.south + dy, b.east - dx, b.north - dy)


def write_tiff(path, image, crs="EPSG:3857", transform=None):
    if transform is None:
        b = mercantile.xy_bounds(TILE)
        transform = from_bounds(b.left, b.bottom, b.right, b.top, 256, 256)
    with rasterio.open(path, "w", driver="GTiff", height=image.shape[0], width=image.shape[1], count=3,
                       dtype="uint8", crs=crs, transform=transform) as out:
        out.write(np.moveaxis(image, -1, 0))
    return path


def by_fid(result):
    return {r["fid"]: r for r in result["records"]}


def test_a_bbox_gives_the_buildings_of_the_tiles_that_cover_it(gpkg, model, raw_tile):
    result = run_inference(inner_bbox(), footprints=gpkg, weights=model, session=FakeSession())
    assert set(by_fid(result)) == KEPT
    assert {r["fid"]: r["reason"] for r in result["skipped"]} == {fid: "edge_fill" for fid in EDGE_FILL}
    b = mercantile.bounds(TILE)
    assert result["bounds"] == pytest.approx([b.west, b.south, b.east, b.north], abs=1e-9)
    assert result["crs"] == "EPSG:3857"
    assert result["pivot"] == {"used": TRAINING_PIVOT, "own": contrast_pivot(raw_tile)}
    assert result["source"] | {"bbox": None} == {"layer": LAYER, "zoom": 18, "bbox": None, "tiles": 1, "empty_tiles": 0}
    assert all(r["provenance"]["preprocessing"]["adjust"]["pivot"] == 86 for r in result["records"])
    assert json.loads(json.dumps(result, ensure_ascii=False)) == result


def test_a_bbox_the_layer_does_not_cover_is_an_error(gpkg, model):
    with pytest.raises(ValueError, match="does not cover"):
        run_inference(inner_bbox(), footprints=gpkg, weights=model, session=FakeSession(covered=False))


def test_a_raw_geotiff_in_the_tile_grid_scores_as_the_bbox_does(gpkg, model, raw_tile, tmp_path):
    from_bbox = by_fid(run_inference(inner_bbox(), footprints=gpkg, weights=model, session=FakeSession()))
    result = run_inference(geotiff=write_tiff(tmp_path / "raw.tif", raw_tile), footprints=gpkg, weights=model)
    assert {f: r["p_destroyed"] for f, r in by_fid(result).items()} == {f: r["p_destroyed"] for f, r in from_bbox.items()}
    assert result["source"]["geotiff"] == "raw.tif" and len(result["source"]["sha256"]) == 64
    assert result["pivot"]["used"] == TRAINING_PIVOT


def test_an_adjusted_geotiff_is_not_adjusted_again(gpkg, model, raw_tile, tmp_path):
    from_bbox = by_fid(run_inference(inner_bbox(), footprints=gpkg, weights=model, session=FakeSession()))
    adjusted, _ = adjust_image(raw_tile, pivot=TRAINING_PIVOT)
    result = run_inference(geotiff=write_tiff(tmp_path / "adjusted.tif", adjusted), adjusted=True,
                           footprints=gpkg, weights=model)
    assert {f: r["p_destroyed"] for f, r in by_fid(result).items()} == {f: r["p_destroyed"] for f, r in from_bbox.items()}
    assert result["pivot"] == {"used": None, "own": None}
    assert result["records"][0]["provenance"]["preprocessing"]["adjust"] == {"by": "the caller, before input"}


def test_a_geotiff_in_a_metric_crs_keeps_its_grid_and_the_same_buildings(gpkg, model, raw_tile, tmp_path):
    b = mercantile.xy_bounds(TILE)
    src_transform = from_bounds(b.left, b.bottom, b.right, b.top, 256, 256)
    transform, width, height = calculate_default_transform("EPSG:3857", "EPSG:6675", 256, 256, b.left, b.bottom, b.right, b.top)
    image = np.zeros((height, width, 3), np.uint8)
    for band in range(3):
        reproject(raw_tile[..., band], image[..., band], src_transform=src_transform, src_crs="EPSG:3857",
                  dst_transform=transform, dst_crs="EPSG:6675", resampling=Resampling.bilinear)
    path = write_tiff(tmp_path / "jgd2011.tif", image, crs="EPSG:6675", transform=transform)

    result = run_inference(geotiff=path, footprints=gpkg, weights=model)
    assert result["crs"] == "EPSG:6675"
    assert set(by_fid(result)) == KEPT
    assert {r["fid"] for r in result["skipped"]} == EDGE_FILL
    assert all(r["provenance"]["raster_crs"] == "EPSG:6675" for r in result["records"])


def test_bad_calls_raise(gpkg, model, raw_tile, tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        run_inference(footprints=gpkg, weights=model)
    with pytest.raises(ValueError, match="exactly one"):
        run_inference(inner_bbox(), geotiff=tmp_path / "x.tif", footprints=gpkg, weights=model)
    with pytest.raises(ValueError, match="weights are required"):
        run_inference(inner_bbox(), footprints=gpkg, session=FakeSession())
    with pytest.raises(ValueError, match="belongs to a GeoTIFF"):
        run_inference(inner_bbox(), adjusted=True, footprints=gpkg, weights=model, session=FakeSession())


def test_a_model_not_from_load_weights_names_no_weights(gpkg, model):
    result = run_inference(inner_bbox(), footprints=gpkg, weights=model, session=FakeSession())
    assert all(r["provenance"]["weights_sha256"] is None for r in result["records"])
    model.weights_sha256 = "ab" * 32
    result = run_inference(inner_bbox(), footprints=gpkg, weights=model, session=FakeSession())
    assert all(r["provenance"]["weights_sha256"] == "ab" * 32 for r in result["records"])


def test_a_geotiff_without_crs_or_with_one_band_is_refused(tmp_path, raw_tile):
    with rasterio.open(tmp_path / "nocrs.tif", "w", driver="GTiff", height=256, width=256, count=3, dtype="uint8",
                       transform=from_bounds(0, 0, 1, 1, 256, 256)) as out:
        out.write(np.moveaxis(raw_tile, -1, 0))
    with pytest.raises(ValueError, match="no CRS"):
        read_geotiff(tmp_path / "nocrs.tif")
    with rasterio.open(tmp_path / "grey.tif", "w", driver="GTiff", height=256, width=256, count=1, dtype="uint8",
                       crs="EPSG:3857", transform=from_bounds(0, 0, 1, 1, 256, 256)) as out:
        out.write(raw_tile[..., 0], 1)
    with pytest.raises(ValueError, match="3 uint8 bands"):
        read_geotiff(tmp_path / "grey.tif")
