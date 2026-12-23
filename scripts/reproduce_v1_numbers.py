"""Reproduce the v1.0-path numbers through run_inference.

Runs the published request (the bbox of the published mosaic, GSI layer
20240102noto_wazimanaka_0111do, zoom 18) through sitelens.inference.run_inference
with the published weights, then compares with data/noto_crops/predictions.csv
on the 1,967 buildings of the working set and scores the held-out test split
(model/weights/test_split.csv).

Expected, from the build log (sections 17 and 18): on the test split TP 45,
FP 5, FN 20, destroyed-class F1 0.783, ROC-AUC 0.912; 12 of 1,967 labels
differ from predictions.csv. The script exits with status 1 if any differs.

With --geotiff and --adjusted it runs a legacy mosaic GeoTIFF instead, which
keeps its own EPSG:4326 label; then the expectation is predictions.csv itself:
TP 45, FP 4, FN 20, F1 0.789, AUC 0.918, no label different.

Needs the network (GSI tiles, unless cached), the Vescovo GeoPackage and the
weights:

  uv run --locked --extra cpu python scripts/reproduce_v1_numbers.py \
      --gpkg PATH --weights PATH [--cache DIR] [--geotiff PATH --adjusted]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sitelens.classify import THRESHOLD
from sitelens.inference import run_inference

ROOT = Path(__file__).resolve().parents[1]
BBOX = (136.895, 37.394, 136.903, 37.399)  # the published mosaic's request
EXPECTED = {
    "bbox": {"tp": 45, "fp": 5, "fn": 20, "f1": 0.783, "auc": 0.912, "changed": 12},
    "legacy": {"tp": 45, "fp": 4, "fn": 20, "f1": 0.789, "auc": 0.918, "changed": 0},
}


def auc(y, score):
    """ROC-AUC as the rank-sum statistic, ties sharing their mean rank."""
    ranks = pd.Series(score).rank().to_numpy()
    positive = y == 1
    n_pos, n_neg = positive.sum(), (~positive).sum()
    return (ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpkg", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--geotiff", type=Path)
    parser.add_argument("--adjusted", action="store_true")
    args = parser.parse_args()

    if args.geotiff:
        result = run_inference(geotiff=args.geotiff, adjusted=args.adjusted, footprints=args.gpkg,
                               weights=args.weights, device="cpu")
        expected = EXPECTED["legacy"]
    else:
        result = run_inference(BBOX, footprints=args.gpkg, weights=args.weights, cache_dir=args.cache, device="cpu")
        expected = EXPECTED["bbox"]

    scored = pd.DataFrame(result["records"])
    # predictions.csv holds one row per s_fid (model/train.py drops repeated IDs, keeping the first).
    scored = scored.drop_duplicates("s_fid").set_index("s_fid")
    published = pd.read_csv(ROOT / "data/noto_crops/predictions.csv").set_index("s_fid")
    missing = published.index.difference(scored.index)
    if len(missing):
        sys.exit(f"{len(missing)} buildings of predictions.csv were not scored, e.g. {list(missing[:3])}")
    p = scored.loc[published.index, "p_destroyed"].to_numpy()
    label = (p >= THRESHOLD).astype(int)
    changed = int((label != published["pred_label"].to_numpy()).sum())

    test = pd.read_csv(ROOT / "model/weights/test_split.csv")["s_fid"]
    in_test = published.index.isin(test)
    y, predicted = published["true_label"].to_numpy()[in_test], label[in_test]
    tp = int(((y == 1) & (predicted == 1)).sum())
    fp = int(((y == 0) & (predicted == 1)).sum())
    fn = int(((y == 1) & (predicted == 0)).sum())
    got = {"tp": tp, "fp": fp, "fn": fn, "f1": round(2 * tp / (2 * tp + fp + fn), 3),
           "auc": round(float(auc(y, p[in_test])), 3), "changed": changed}

    print(f"source {result['source']} | crs {result['crs']} | pivot {result['pivot']}")
    print(f"scored {len(result['records'])}, skipped {len(result['skipped'])}; working set {len(published)}, "
          f"test split {int(in_test.sum())}; largest |p - published| {np.abs(p - published['pred_prob'].to_numpy()).max():.4f}")
    print(f"test split: TP {tp} FP {fp} FN {fn}, F1 {got['f1']:.3f}, AUC {got['auc']:.3f}; "
          f"{changed} of {len(published)} labels differ from predictions.csv")
    differ = {k: (got[k], v) for k, v in expected.items() if got[k] != v}
    if differ:
        sys.exit(f"DIFFERS from the build log (got, expected): {differ}")
    print("as in the build log")


if __name__ == "__main__":
    main()
