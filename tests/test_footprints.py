import geopandas as gpd
import pytest
from shapely.geometry import box

from sitelens.footprints import load_footprints

BBOX = (136.895, 37.394, 136.903, 37.399)


def square(lon, lat, size=0.0001):
    return box(lon, lat, lon + size, lat + size)


@pytest.fixture
def gpkg(tmp_path):
    """A small GeoPackage shaped like the Vescovo layer: two buildings share s_fid "manual"."""
    rows = [
        ("20230303-1", 0, square(136.896, 37.395)),
        ("manual", 1, square(136.897, 37.396)),
        ("20230303-2", 0, square(137.2, 37.4)),  # 30 km east: outside the bbox
        ("manual", 0, square(136.898, 37.397)),
        ("20230303-3", 9, square(136.899, 37.398)),
        ("20230303-4", 99, square(136.9029, 37.3989)),  # straddles the north-east corner
    ]
    frame = gpd.GeoDataFrame(
        {"s_fid": [r[0] for r in rows], "damage_val": [r[1] for r in rows]},
        geometry=[r[2] for r in rows],
        crs="EPSG:4326",
    )
    path = tmp_path / "noto.gpkg"
    frame.to_file(path, layer="v2.5", driver="GPKG")
    return path


def test_reads_the_footprints_in_the_bbox_with_a_unique_key(gpkg):
    footprints = load_footprints(BBOX, gpkg)

    assert list(footprints.index) == [1, 2, 4, 5, 6]  # the GeoPackage's feature ids
    assert footprints.index.name == "fid" and footprints.index.is_unique
    assert list(footprints["s_fid"]) == ["20230303-1", "manual", "manual", "20230303-3", "20230303-4"]
    assert list(footprints["read_index"]) == [0, 1, 2, 3, 4]


def test_every_damage_value_is_kept(gpkg):
    footprints = load_footprints(BBOX, gpkg)
    assert sorted(footprints["damage_val"]) == [0, 0, 1, 9, 99]


def test_wrong_crs_raises(tmp_path):
    frame = gpd.GeoDataFrame({"s_fid": ["a"]}, geometry=[square(500000, 4140000, 10)], crs="EPSG:32653")
    path = tmp_path / "utm.gpkg"
    frame.to_file(path, layer="v2.5", driver="GPKG")
    with pytest.raises(ValueError, match="EPSG:4326"):
        load_footprints((0, 0, 1e7, 1e7), path)


def test_swapped_bbox_raises(gpkg):
    with pytest.raises(ValueError, match="west, south, east, north"):
        load_footprints((136.903, 37.394, 136.895, 37.399), gpkg)
