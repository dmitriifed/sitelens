"""One record per scored building: the model's answer, the reference label, and
where both came from."""

import copy
import math
from collections.abc import Mapping

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS

from sitelens.adjust import BRIGHTNESS, CONTRAST, GAMMA
from sitelens.classify import IMG_SIZE, PRECISION, THRESHOLD, WEIGHTS_SHA256
from sitelens.crops import CONTEXT_PAD, CROP_SIZE, LABELS, MAX_EMPTY_FRACTION, MIN_STD

# Footprint attributes copied into each record, renamed as labels.csv names them.
ATTRIBUTES = {
    "municipality": "municipality",
    "conf": "conf",
    "GSI_fire": "gsi_fire",
    "GSI_tsunami": "gsi_tsunami",
    "GSI_slope_failure": "gsi_slope_failure",
    "USGS_MMI": "usgs_mmi",
}


def preprocessing(pivot: int | None) -> dict:
    """How the crops were made. The reader and its version are included because
    a window moved by under 0.02 px changes the crop, and that can change a score.
    pivot=None means the raster was adjusted before it was given."""
    adjust = (
        {"brightness": BRIGHTNESS, "contrast": CONTRAST, "gamma": GAMMA, "pivot": int(pivot)}
        if pivot is not None else {"by": "the caller, before input"}
    )
    return {
        "adjust": adjust,
        "pad": f"{CONTEXT_PAD} of the footprint's larger side in degrees, then squared in pixels",
        "reader": "rasterio windowed read, boundless with fill 0, bilinear",
        "crop_size": CROP_SIZE,
        "skip_if": {"empty_fraction_over": MAX_EMPTY_FRACTION, "std_under": MIN_STD},
        "model_input": IMG_SIZE,
        "rasterio": rasterio.__version__,
        "gdal": rasterio.__gdal_version__,
    }


def build_records(
    kept: pd.DataFrame,
    probs: np.ndarray,
    footprints: gpd.GeoDataFrame,
    *,
    source: Mapping,
    raster_crs,
    pivot: int | None,
    weights_sha256: str = WEIGHTS_SHA256,
    threshold: float = THRESHOLD,
) -> list[dict]:
    """One JSON-ready dict per row of `kept`, in its order.

    `kept` is the table extract_crops returns and `probs` what classify returned
    for its images; `footprints` is what load_footprints returned. `source` says
    where the raster came from, for example {"layer": ..., "zoom": 18} for a GSI
    mosaic, and is copied as given. `raster_crs` and `pivot` are those the crops
    were cut and adjusted with; pivot=None for a raster adjusted before input.

    The model's answer is `p_destroyed` and `predicted`. The label from the
    footprint file is kept apart, as `reference_label` and `reference_damage_val`,
    so that nothing downstream reads a reference label as a prediction.
    """
    probs = np.asarray(probs, dtype=float)
    if probs.shape != (len(kept),):
        raise ValueError(f"expected {len(kept)} probabilities, got shape {probs.shape}")
    if not np.all((probs >= 0) & (probs <= 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    missing = kept.index.difference(footprints.index)
    if len(missing):
        raise ValueError(f"fids not in footprints: {list(missing[:5])}")
    if not isinstance(source, Mapping) or not source:
        raise ValueError("source must say where the raster came from")

    provenance = {
        "source": dict(source),
        "raster_crs": CRS.from_user_input(raster_crs).to_string(),
        "preprocessing": preprocessing(pivot),
        "weights_sha256": weights_sha256,
        "threshold": threshold,
        "precision": PRECISION,
    }
    records = []
    for (fid, crop), p in zip(kept.iterrows(), probs):
        footprint = footprints.loc[fid]
        centroid = footprint.geometry.centroid  # in degrees, as labels.csv has it
        record = {
            "fid": int(fid),
            "s_fid": footprint["s_fid"],
            "name": crop["name"],
            "centroid_lon": float(centroid.x),
            "centroid_lat": float(centroid.y),
            "p_destroyed": float(p),
            "predicted": LABELS[int(p >= threshold)],
            "reference_label": LABELS[int(crop["damage_val"])],
            "reference_damage_val": int(crop["damage_val"]),
        }
        for column, name in ATTRIBUTES.items():
            record[name] = _plain(footprint[column]) if column in footprints.columns else None
        record["window"] = {
            key: float(crop[f"window_{key}"]) for key in ("col_off", "row_off", "width", "height")
        }
        record["provenance"] = copy.deepcopy(provenance)
        records.append(record)
    return records


def _plain(value):
    """A numpy or pandas scalar as a plain Python value; missing values as None."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA:
        return None
    return value.item() if isinstance(value, np.generic) else value
