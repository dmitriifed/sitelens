#!/usr/bin/env python3
"""Contact sheet for the sample review — val misses vs caught vs survived.
Run: uv run -p 3.12 --with pandas --with pillow analysis/review/contact_sheet.py
Writes analysis/review/contact_sheet.html
Left image: stored 64x64, pixel-honest. Right: bilinear 224 (model input).
"""
import base64, io, html
from pathlib import Path
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]   # repo root: this file is in analysis/review/
OUT  = ROOT / "analysis" / "review" / "contact_sheet.html"

lab  = pd.read_csv(ROOT / "data/noto_crops/labels.csv").drop_duplicates("s_fid")
pred = pd.read_csv(ROOT / "data/noto_crops/predictions.csv")
val_ids  = set(pd.read_csv(ROOT / "analysis/splits/val_ids.csv").s_fid)
miss_ids = list(pd.read_csv(ROOT / "analysis/splits/val_misses.csv")
                .sort_values("pred_prob").s_fid)

df = pred.merge(lab, on="s_fid", how="left")
val = df[df.s_fid.isin(val_ids)].copy()
val["win"] = val[["window_width", "window_height"]].max(axis=1)

miss   = val.set_index("s_fid").loc[miss_ids].reset_index()
caught = val[(val.true_label == 1) & (val.pred_prob >= 0.5)] \
            .sort_values("pred_prob", ascending=False).head(12)
surv   = val[(val.true_label == 0) & (val.pred_prob < 0.5)] \
            .sample(12, random_state=42).sort_values("win")

def crop_path(fp):
    # labels.csv stores absolute WINDOWS paths (C:\...\all\bldg_NNNNNN.png).
    # Backslashes are not separators on Linux — take the bare filename only.
    name = str(fp).replace("\\", "/").split("/")[-1]
    cand = ROOT / "data/noto_crops/all" / name
    if cand.exists():
        return cand
    raise FileNotFoundError(f"{name} not found via {cand} (source: {fp})")

def b64(img):
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def tile(r):
    im   = Image.open(crop_path(r.filepath)).convert("RGB")
    raw  = b64(im)
    mdl  = b64(im.resize((224, 224), Image.BILINEAR))
    fire = "FIRE" if r.gsi_fire == 1 else "non-fire"
    muni = html.escape(str(r.municipality).replace("石川県、輪島市、", ""))
    return f"""<div class="t"><div class="imgs">
      <img class="px" src="data:image/png;base64,{raw}" title="stored 64x64, pixel-honest">
      <img src="data:image/png;base64,{mdl}" title="bilinear 224 — model input">
      </div><div class="cap"><b>p={r.pred_prob:.3f}</b> · win {r.win:.0f}px · {fire}<br>
      <span class="mut">{muni} · {html.escape(str(r.s_fid)[-12:])}</span></div></div>"""

def section(title, sub, rows, cls=""):
    tiles = "\n".join(tile(r) for r in rows.itertuples())
    return f"""<h2 class="{cls}">{title} <span class="n">({len(rows)})</span></h2>
    <p class="sub">{sub}</p><div class="grid">{tiles}</div>"""

body = "\n".join([
    section("MISSED — destroyed, predicted survived",
            "The val eyeball list. All non-fire, sorted by probability. For each: "
            "is there anything a human sees at this size that says destroyed?",
            miss, "bad"),
    section("CAUGHT — destroyed, predicted destroyed",
            "Highest-confidence catches, for eye calibration.",
            caught, "good"),
    section("SURVIVED — intact, correctly passed",
            "Random survivors sorted by size — what normal looks like.",
            surv, ""),
])

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(f"""<!doctype html><meta charset="utf-8">
<title>Val sample review — 4 Sep 2026</title>
<style>
 body{{background:#141311;color:#ddd8cf;font:14px/1.5 system-ui;margin:0;padding:32px 4vw 80px}}
 h1{{font-size:22px;color:#f5f2ea}} h2{{margin:44px 0 4px;font-size:17px;color:#f5f2ea}}
 h2.bad{{color:#e06055}} h2.good{{color:#7fb98a}} .n{{color:#8a857a;font-weight:400}}
 .sub{{margin:0 0 14px;color:#8a857a;max-width:70ch}}
 .grid{{display:flex;flex-wrap:wrap;gap:14px}}
 .t{{background:#1d1b18;padding:8px;border-radius:4px}}
 .imgs{{display:flex;gap:4px}}
 .imgs img{{height:160px;width:160px;display:block}}
 .imgs img.px{{image-rendering:pixelated}}
 .cap{{font:12px/1.45 ui-monospace,monospace;margin-top:6px;color:#c9c4b9}}
 .mut{{color:#7a7568}}
</style>
<h1>Val sample review — left: stored 64px (honest) · right: 224 bilinear (model input)</h1>
{body}""", encoding="utf-8")
print(f"wrote {OUT}")
