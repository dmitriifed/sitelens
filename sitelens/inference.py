"""run_inference: from a bounding box or a GeoTIFF to one record per building.

The chain is fetch_tiles (or a GeoTIFF read), adjust_image with the training
pivot, load_footprints, extract_crops, classify and build_records. No language
model is called here: a report is asked for one building at a time.
"""

import hashlib
import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import array_bounds
from rasterio.warp import transform_bounds

from sitelens.adjust import adjust_image, contrast_pivot
from sitelens.classify import TRAINING_PIVOT, classify, load_weights
from sitelens.crops import FOOTPRINT_CRS, extract_crops
from sitelens.footprints import load_footprints
from sitelens.records import build_records
from sitelens.tiles import MAX_TILES, Mosaic, NotCovered, fetch_tiles

LAYER = "20240102noto_wazimanaka_0111do"  # GSI post-event orthophoto, Wajima centre, 11 Jan 2024
ZOOM = 18


def run_inference(
    bbox: tuple[float, float, float, float] | None = None,
    *,
    geotiff: Path | str | None = None,
    adjusted: bool = False,
    footprints: Path | str,
    weights=None,
    layer: str = LAYER,
    zoom: int = ZOOM,
    session=None,
    cache_dir: Path | None = None,
    max_tiles: int = MAX_TILES,
    device=None,
) -> dict:
    """Score every building on a GSI mosaic or a GeoTIFF. Give exactly one of
    `bbox` (west, south, east, north in degrees) and `geotiff`.

    For a bbox, the mosaic is made of the whole tiles that cover it, as the
    published mosaic was, so the result covers the tiles, not just the bbox;
    their bounds are returned. A bbox the layer does not cover is an error.

    A GeoTIFF keeps its own CRS and transform. It is taken as raw imagery and
    adjusted with the training pivot, unless `adjusted=True` says it was
    adjusted already; then it is not adjusted again.

    `footprints` is the Vescovo GeoPackage. `weights` is a path to the
    published weights (checked by sha256) or a loaded model. Each record names
    the sha256 that load_weights checked, or none for a model built otherwise.

    Returns a JSON-ready dict: records (one per scored building, from
    build_records), skipped (one row per footprint not scored, with its
    reason), bounds (west, south, east, north in degrees), crs, source and
    pivot (used, and the raster's own).
    """
    if (bbox is None) == (geotiff is None):
        raise ValueError("give exactly one of bbox and geotiff")
    if weights is None:
        raise ValueError("weights are required: a path to the published weights or a loaded model")
    if adjusted and bbox is not None:
        raise ValueError("adjusted=True belongs to a GeoTIFF; GSI tiles are always raw")

    if bbox is not None:
        try:
            raster = fetch_tiles(bbox, layer, zoom=zoom, session=session, cache_dir=cache_dir, max_tiles=max_tiles)
        except NotCovered:
            raise NotCovered(f"layer {layer} does not cover the bbox {bbox}") from None
        source = {"layer": layer, "zoom": zoom, "bbox": list(bbox),
                  "tiles": len(raster.tiles), "empty_tiles": len(raster.empty)}
    else:
        raster = read_geotiff(geotiff)
        source = {"geotiff": Path(geotiff).name, "sha256": _sha256(geotiff), "adjusted_before_input": adjusted}

    if adjusted:
        image, used, own = raster.image, None, None
    else:
        own = contrast_pivot(raster.image)
        image, used = adjust_image(raster.image, pivot=TRAINING_PIVOT)
    height, width = raster.image.shape[:2]
    bounds = transform_bounds(raster.crs, FOOTPRINT_CRS, *array_bounds(height, width, raster.transform), densify_pts=21)

    found = load_footprints(bounds, footprints)
    images, kept, skipped = extract_crops(Mosaic(image, raster.transform, raster.crs, raster.tiles, raster.empty), found)
    model = load_weights(weights) if isinstance(weights, (str, Path)) else weights
    probs = classify(images, model, device=device)
    # The sha256 load_weights checked; None for a model that did not come from it.
    sha256 = getattr(model, "weights_sha256", None)
    records = build_records(kept, probs, found, source=source, raster_crs=raster.crs, pivot=used,
                            weights_sha256=sha256)
    return {
        "records": records,
        "skipped": [_row(fid, row) for fid, row in skipped.iterrows()],
        "bounds": list(bounds),
        "crs": str(raster.crs),
        "source": source,
        "pivot": {"used": used, "own": own},
    }


def read_geotiff(path: Path | str) -> Mosaic:
    """The first three bands of a georeferenced GeoTIFF, H x W x 3 uint8, with
    its own CRS and transform, unchanged."""
    with rasterio.open(path) as dataset:
        if dataset.crs is None:
            raise ValueError(f"{path} has no CRS")
        if dataset.count < 3 or dataset.dtypes[0] != "uint8":
            raise ValueError(f"{path}: expected at least 3 uint8 bands, got {dataset.count} {dataset.dtypes[0]}")
        image = np.ascontiguousarray(np.moveaxis(dataset.read([1, 2, 3]), 0, -1))
        return Mosaic(image, dataset.transform, dataset.crs.to_string(), [], [])


def _row(fid, row) -> dict:
    out = {"fid": int(fid)}
    for key, value in row.items():
        if isinstance(value, float) and math.isnan(value):
            value = None
        out[key] = value.item() if isinstance(value, np.generic) else value
    return out


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
