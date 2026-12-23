"""Checks for leakage between data splits: by building, and by pixels.

A split is only clean by building if its key names one building. s_fid does
not: in the Vescovo data many buildings share "manual". Use the GeoPackage
feature id (fid), as load_footprints and the records do.

A split by building can still share pixels: each crop is padded by a quarter of
the footprint's larger side, so neighbouring buildings' crops overlap, and a
random split puts neighbours on both sides.
"""

from collections import Counter
from collections.abc import Iterable, Mapping

import numpy as np


def keys_in_several(splits: Mapping[str, Iterable]) -> dict:
    """Every key that occurs more than once across the splits, or twice in one,
    with the names of the splits it occurs in. Empty when the splits are clean."""
    seen = Counter()
    where: dict = {}
    for name, keys in splits.items():
        for key in keys:
            seen[key] += 1
            where.setdefault(key, []).append(name)
    return {key: where[key] for key, count in seen.items() if count > 1}


def window_overlap(windows: np.ndarray, others: np.ndarray) -> np.ndarray:
    """For each window, the largest share of its area that lies inside any one
    of `others`: 0 when it shares no pixel with them, 1 when one contains it.

    Both are N x 4 arrays of (col_off, row_off, width, height) in the same pixel grid.
    """
    a, b = np.asarray(windows, float), np.asarray(others, float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != 4 or b.shape[1] != 4:
        raise ValueError("expected N x 4 arrays of (col_off, row_off, width, height)")
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(a))
    a0, a1 = a[:, None, :2], a[:, None, :2] + a[:, None, 2:]
    b0, b1 = b[None, :, :2], b[None, :, :2] + b[None, :, 2:]
    sides = np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None)
    shared = sides[..., 0] * sides[..., 1]
    return shared.max(axis=1) / (a[:, 2] * a[:, 3])
