"""Read building footprints and their damage labels from the Vescovo et al. GeoPackage.

Vescovo, R. et al. (2025). 2024 Noto Peninsula Earthquake Building Damage Visual
Assesment, version 2.5. Zenodo. https://doi.org/10.5281/zenodo.11055711. CC-BY 4.0.
"""

from pathlib import Path

import geopandas as gpd

LAYER = "v2.5"
CRS = "EPSG:4326"


def check_footprints(path: Path | str, layer: str = LAYER) -> None:
    """Raise unless `path` is a readable file with the footprint layer: for a
    server to check once at start rather than fail on every request."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"no footprints file at {path}")
    layers = set(gpd.list_layers(path)["name"])
    if layer not in layers:
        raise ValueError(f"{path} has no layer {layer!r}; it has {sorted(layers)}")


def load_footprints(
    bbox: tuple[float, float, float, float], path: Path | str, layer: str = LAYER
) -> gpd.GeoDataFrame:
    """The footprints whose bounding boxes meet `bbox` (west, south, east, north
    in degrees), with every damage value; filtering by label is left to the caller.

    The index is the GeoPackage's own feature id, which is unique; `s_fid` stays
    as a column and is not (many buildings share the value "manual"). Rows keep
    the order of the read, and `read_index` numbers them in that order: the
    published crop names (bldg_000000.png, ...) follow it.
    """
    west, south, east, north = bbox
    if not (west < east and south < north):
        raise ValueError(f"bbox must be (west, south, east, north); got {bbox}")

    footprints = gpd.read_file(path, layer=layer, bbox=bbox, fid_as_index=True)
    if footprints.crs != CRS:
        raise ValueError(f"expected footprints in {CRS}, got {footprints.crs}")
    if not footprints.index.is_unique:
        raise ValueError("feature ids are not unique")
    footprints.index.name = "fid"
    footprints.insert(0, "read_index", range(len(footprints)))
    return footprints
