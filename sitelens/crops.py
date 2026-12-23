"""Cut one square crop per building out of an adjusted mosaic."""

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

CROP_SIZE = 64  # pixels per side
CONTEXT_PAD = 0.25  # background around the footprint, as a fraction of its larger side
MAX_EMPTY_FRACTION = 0.20  # more empty (black) pixels than this: skipped as edge_fill
MIN_STD = 10  # less variation than this: skipped as low_variance
LABELS = {0: "survived", 1: "destroyed"}
# Damage values that are not scored. 9: the dataset's assessors could not read
# the building through an obstructed view. 99: the footprint is inconsistent
# with the imagery, so its crop could be cut in the wrong place.
UNSCORED = {9: "obstructed", 99: "inconsistent_footprint"}
FOOTPRINT_CRS = "EPSG:4326"


def crop_window(bounds, transform, crs) -> Window:
    """The square pixel window for a footprint with `bounds` (west, south, east,
    north in degrees), as pipeline/extract_crops.py drew it: pad by 25% of the
    larger side in degrees, convert to the raster's CRS, take the window, then
    square it in pixel space around its centre."""
    west, south, east, north = bounds
    pad = CONTEXT_PAD * max(east - west, north - south)
    padded = (west - pad, south - pad, east + pad, north + pad)
    if CRS.from_user_input(crs) != CRS.from_user_input(FOOTPRINT_CRS):
        padded = transform_bounds(FOOTPRINT_CRS, crs, *padded, densify_pts=0)
    raw = from_bounds(*padded, transform=transform)
    size = max(raw.width, raw.height)
    return Window(
        raw.col_off - (size - raw.width) / 2, raw.row_off - (size - raw.height) / 2, size, size
    )


def extract_crops(raster, footprints: gpd.GeoDataFrame) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Crops of the footprints labelled 0 (survived) or 1 (destroyed).

    `raster` has `image` (H x W x 3 uint8, already adjusted), `transform` and
    `crs`, as a Mosaic from fetch_tiles does. `footprints` is what
    load_footprints returns. Each window is read boundless (black outside the
    raster) and resized bilinearly to 64 x 64 in the read. A crop with over 20%
    black pixels or a standard deviation under 10 is skipped.

    Every footprint ends up in `kept` or in `skipped`, none is dropped. Skip
    reasons: edge_fill and low_variance for a crop that fails a filter;
    obstructed (damage value 9) and inconsistent_footprint (99), which are not
    cut or scored; no_geometry. Any other damage value raises.

    Returns (images, kept, skipped): images is N x 64 x 64 x 3 uint8 in the
    order of `kept`; both tables are indexed by fid, in read order, and `kept`
    carries the published file name bldg_<read_index>.png.
    """
    if footprints.crs != FOOTPRINT_CRS:
        raise ValueError(f"expected footprints in {FOOTPRINT_CRS}, got {footprints.crs}")
    unknown = set(footprints["damage_val"]) - set(LABELS) - set(UNSCORED)
    if unknown:
        raise ValueError(f"unexpected damage values: {sorted(unknown, key=str)}")
    height, width, bands = raster.image.shape

    images, kept, skipped = [], [], []
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff", height=height, width=width, count=bands, dtype="uint8",
            crs=raster.crs, transform=raster.transform,
        ) as dataset:
            dataset.write(np.moveaxis(raster.image, -1, 0))
            for fid, row in footprints.iterrows():
                damage = int(row["damage_val"])
                if damage in UNSCORED or row.geometry is None or row.geometry.is_empty:
                    reason = UNSCORED.get(damage, "no_geometry")
                    skipped.append({"fid": fid, "read_index": int(row["read_index"]), "s_fid": row["s_fid"],
                                    "damage_val": damage, "reason": reason})
                    continue
                window = crop_window(row.geometry.bounds, raster.transform, raster.crs)
                bands_first = dataset.read(
                    window=window, boundless=True, fill_value=0,
                    out_shape=(bands, CROP_SIZE, CROP_SIZE), resampling=Resampling.bilinear,
                )
                empty_fraction = float((bands_first.sum(axis=0) == 0).mean())
                std = float(bands_first.std())
                record = {
                    "fid": fid,
                    "read_index": int(row["read_index"]),
                    "s_fid": row["s_fid"],
                    "damage_val": int(row["damage_val"]),
                    "label": LABELS[int(row["damage_val"])],
                    "window_col_off": window.col_off,
                    "window_row_off": window.row_off,
                    "window_width": window.width,
                    "window_height": window.height,
                    "empty_fraction": empty_fraction,
                    "std": std,
                }
                if empty_fraction > MAX_EMPTY_FRACTION or std < MIN_STD:
                    record["reason"] = "edge_fill" if empty_fraction > MAX_EMPTY_FRACTION else "low_variance"
                    skipped.append(record)
                    continue
                record["name"] = f"bldg_{record['read_index']:06d}.png"
                kept.append(record)
                images.append(np.moveaxis(bands_first, 0, -1))

    images = np.stack(images) if images else np.zeros((0, CROP_SIZE, CROP_SIZE, 3), np.uint8)
    return images, _table(kept), _table(skipped)


def _table(records):
    return pd.DataFrame.from_records(records, index="fid") if records else pd.DataFrame(
        index=pd.Index([], name="fid")
    )
