"""How many held-out test crops share pixels with a training crop?

Reads only committed files: data/noto_crops/labels.csv (pixel window of every crop),
analysis/splits/train_ids.csv, model/weights/test_split.csv. Standard library only.
Run from the repository root:  python analysis/checks/crop_overlap_check.py [repo_root]
"""
import csv, sys
root = sys.argv[1] if len(sys.argv) > 1 else "."
rows = {}
for r in csv.DictReader(open(f"{root}/data/noto_crops/labels.csv", encoding="utf-8")):
    rows.setdefault(r["s_fid"], r)                      # same keep-first rule as model/train.py
ids = lambda p: [r["s_fid"] for r in csv.DictReader(open(f"{root}/{p}", encoding="utf-8"))]
train, test = ids("analysis/splits/train_ids.csv"), ids("model/weights/test_split.csv")
assert not set(train) & set(test), "an ID is on both sides of the split"

def window(s):                                           # (col0, row0, col1, row1) in mosaic pixels
    r = rows[s]; c, ro = float(r["window_col_off"]), float(r["window_row_off"])
    return c, ro, c + float(r["window_width"]), ro + float(r["window_height"])

def shared(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0

tw = [window(s) for s in train]
frac = []                                                # per test crop: largest share of its window inside one training window
for s in test:
    a = window(s); area = (a[2] - a[0]) * (a[3] - a[1])
    frac.append(max(shared(a, b) for b in tw) / area)
n = len(test)
print(f"IDs on both sides of the split: 0 (train {len(train)}, test {n})")
print(f"test crops sharing pixels with at least one training crop: {sum(f > 0 for f in frac)} of {n}")
print(f"test crops with a quarter or more of their window inside one training crop: {sum(f >= 0.25 for f in frac)} of {n}")
print(f"test crops with half or more of their window inside one training crop: {sum(f >= 0.5 for f in frac)} of {n}")
