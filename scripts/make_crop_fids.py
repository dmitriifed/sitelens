"""Write data/noto_crops/crop_fids.csv: the GeoPackage feature id of every published crop.

The published crops are named bldg_<read_index>.png, after the row order of
the footprint read over the published mosaic, and labels.csv keys them by
s_fid, which is not unique (28 buildings share "manual"). This file gives each
crop the building's unique key, the Vescovo GeoPackage's own feature id, so
that the splits can be checked by building.

  uv run --locked --extra cpu python scripts/make_crop_fids.py --gpkg PATH
"""

import argparse
from pathlib import Path

import mercantile
import pandas as pd

from sitelens.footprints import load_footprints

ROOT = Path(__file__).resolve().parents[1]
TILES = ((230755, 101669), (230761, 101674))  # upper-left and lower-right tiles of the published mosaic, zoom 18


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpkg", required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "data/noto_crops/crop_fids.csv")
    args = parser.parse_args()

    upper_left, lower_right = (mercantile.bounds(x, y, 18) for x, y in TILES)
    footprints = load_footprints((upper_left.west, lower_right.south, lower_right.east, upper_left.north), args.gpkg)
    labels = pd.read_csv(ROOT / "data/noto_crops/labels.csv")
    labels["name"] = labels["filepath"].str.extract(r"(bldg_\d+\.png)")[0]
    labels["read_index"] = labels["name"].str.extract(r"bldg_(\d+)\.png")[0].astype(int)

    by_read = footprints.reset_index().set_index("read_index")
    match = by_read.loc[labels["read_index"]]
    if not (match["s_fid"].to_numpy() == labels["s_fid"].to_numpy()).all():
        raise SystemExit("a crop's s_fid differs from its footprint's; the read order has changed")
    out = pd.DataFrame({"name": labels["name"], "fid": match["fid"].to_numpy(), "s_fid": labels["s_fid"]})
    if not out["fid"].is_unique:
        raise SystemExit("two crops share a feature id")
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(out)} crops, {out['fid'].nunique()} feature ids, "
          f"{int((out['s_fid'] == 'manual').sum())} with s_fid 'manual'")


if __name__ == "__main__":
    main()
