"""Write tests/fixtures/report_cases.json: four buildings for the report recordings.

One building per cell of prediction x reference label, each the first row of
the held-out test split (model/weights/test_split.csv) that fits, scored on the
v1.0 path (GSI tiles in EPSG:3857, the published weights):

  both_destroyed_fire      predicted destroyed, reference destroyed, in the GSI fire zone
  missed_outside_fire      predicted survived, reference destroyed, outside the fire zone
  false_alarm              predicted destroyed, reference survived
  both_survived            predicted survived, reference survived

For each building and audience the file holds the exact text report() sends
and the settings, so that scripts/record_reports.py sends what is committed.

Needs the network (GSI tiles), the Vescovo GeoPackage and the weights:

  uv run --locked --extra cpu python scripts/make_report_cases.py \
      --gpkg PATH --weights PATH --cache DIR
"""

import argparse
import json
from pathlib import Path

import mercantile
import pandas as pd

from sitelens.adjust import adjust_image
from sitelens.classify import classify, load_weights
from sitelens.crops import extract_crops
from sitelens.footprints import load_footprints
from sitelens.llm import MODEL, REASONING_EFFORT
from sitelens.records import build_records
from sitelens.report import AUDIENCES, MAX_TOKENS, case_text, prompt_sha256
from sitelens.tiles import fetch_tiles

ROOT = Path(__file__).resolve().parents[1]
LAYER = "20240102noto_wazimanaka_0111do"
ZOOM = 18
BBOX = (136.895, 37.394, 136.903, 37.399)  # the published mosaic's request
CELLS = {
    "both_destroyed_fire": lambda r: r["predicted"] == "destroyed" and r["reference_label"] == "destroyed" and r["gsi_fire"] == 1,
    "missed_outside_fire": lambda r: r["predicted"] == "survived" and r["reference_label"] == "destroyed" and r["gsi_fire"] == 0,
    "false_alarm": lambda r: r["predicted"] == "destroyed" and r["reference_label"] == "survived",
    "both_survived": lambda r: r["predicted"] == "survived" and r["reference_label"] == "survived",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpkg", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "tests/fixtures/report_cases.json")
    args = parser.parse_args()

    mosaic = fetch_tiles(BBOX, LAYER, zoom=ZOOM, cache_dir=args.cache)
    image, pivot = adjust_image(mosaic.image)
    tiles = sorted(mosaic.tiles, key=lambda t: (t.x, t.y))
    west, north = mercantile.bounds(tiles[0]).west, mercantile.bounds(tiles[0]).north
    east, south = mercantile.bounds(tiles[-1]).east, mercantile.bounds(tiles[-1]).south
    footprints = load_footprints((west, south, east, north), args.gpkg)
    images, kept, _ = extract_crops(type(mosaic)(image, mosaic.transform, mosaic.crs, mosaic.tiles, mosaic.empty), footprints)
    probs = classify(images, load_weights(args.weights), device="cpu")
    records = build_records(
        kept, probs, footprints, source={"layer": LAYER, "zoom": ZOOM}, raster_crs=mosaic.crs, pivot=pivot
    )

    by_s_fid = {}
    for r in records:
        by_s_fid.setdefault(r["s_fid"], []).append(r)
    chosen = {}
    for s_fid in pd.read_csv(ROOT / "model/weights/test_split.csv")["s_fid"]:
        matches = by_s_fid.get(s_fid, [])
        if len(matches) != 1:
            continue  # not scored, or an s_fid shared by several buildings
        for cell, fits in CELLS.items():
            if cell not in chosen and fits(matches[0]):
                chosen[cell] = matches[0]
    missing = set(CELLS) - set(chosen)
    if missing:
        raise SystemExit(f"no test building for {sorted(missing)}")

    cases = [{"case": cell, "record": chosen[cell]} for cell in CELLS]
    requests = [
        {
            "file": f"{case['case']}__{audience}.json",
            "case": case["case"],
            "audience": audience,
            "prompt_sha256": prompt_sha256(audience),
            "temperature": cfg["temperature"],
            "max_tokens": MAX_TOKENS,
            "user": case_text(case["record"]),
        }
        for case in cases
        for audience, cfg in AUDIENCES.items()
    ]
    out = {
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "pivot": pivot,
        "cases": cases,
        "requests": requests,
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for case in cases:
        r = case["record"]
        print(f"{case['case']:22} fid {r['fid']:>6}  {r['s_fid']}  p {r['p_destroyed']:.4f}  "
              f"ref {r['reference_label']}  fire {r['gsi_fire']}")
    print(f"wrote {args.out} with {len(requests)} requests; pivot {pivot}")


if __name__ == "__main__":
    main()
