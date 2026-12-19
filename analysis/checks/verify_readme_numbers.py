"""Recompute every figure quoted in the README's error-analysis section from the committed CSVs.
Pure standard library, run from the repository root. Independent of the repo's own
analysis scripts, so it checks them rather than repeating them."""
import csv, collections, sys
root = sys.argv[1] if len(sys.argv) > 1 else "."
rd = lambda p: list(csv.DictReader(open(f"{root}/{p}", encoding="utf-8")))
labels_all = rd("data/noto_crops/labels.csv")
lab = {}
for r in labels_all:                       # train.py: drop_duplicates(subset="s_fid") keeps the first row
    lab.setdefault(r["s_fid"], r)
pred = {r["s_fid"]: r for r in rd("data/noto_crops/predictions.csv")}
test = [r["s_fid"] for r in rd("model/weights/test_split.csv")]
skipped = rd("data/noto_crops/extraction_skipped.csv")

def prf(rows, yhat):
    tp = sum(1 for s in rows if y[s] == 1 and yhat[s] == 1); fp = sum(1 for s in rows if y[s] == 0 and yhat[s] == 1)
    fn = sum(1 for s in rows if y[s] == 1 and yhat[s] == 0)
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return tp, fp, fn, p, r, (2 * p * r / (p + r) if p + r else 0.0)

y = {s: int(lab[s]["label"] == "destroyed") for s in lab}
fire = {s: int(lab[s]["gsi_fire"]) for s in lab}
prob = {s: float(pred[s]["pred_prob"]) for s in pred}
model = {s: int(prob[s] >= 0.5) for s in prob}

print("working set:", len(lab), "| predictions:", len(pred), "| test:", len(test), "| test destroyed:", sum(y[s] for s in test))
f_d = [s for s in test if y[s] and fire[s]]; n_d = [s for s in test if y[s] and not fire[s]]
print(f"fire-zone destroyed (test): found {sum(model[s] for s in f_d)} of {len(f_d)} -> recall {sum(model[s] for s in f_d)/len(f_d):.3f}")
print(f"non-fire destroyed (test):  found {sum(model[s] for s in n_d)} of {len(n_d)} -> recall {sum(model[s] for s in n_d)/len(n_d):.3f}")
print("rule 'destroyed iff fire flag' (test): tp %d fp %d fn %d prec %.3f rec %.3f F1 %.3f" % prf(test, fire))
print("model @0.5 (test):                    tp %d fp %d fn %d prec %.3f rec %.3f F1 %.3f" % prf(test, model))
print(f"model == fire flag on {100*sum(model[s]==fire[s] for s in test)/len(test):.1f}% of test rows")
best = max(((prf(test, {s: int(prob[s] >= t/100) for s in test})[5], t/100) for t in range(5, 96)), key=lambda x: (x[0], -x[1]))
print(f"threshold sweep: best destroyed-F1 {best[0]:.3f} at {best[1]:.2f}")
for t in range(95, 4, -1):
    tp, fp, fn, p, r, f = prf(test, {s: int(prob[s] >= t/100) for s in test})
    if r >= 0.85:
        print(f"recall >= 0.85 first reached at threshold {t/100:.2f}: precision {p:.3f}, recall {r:.3f}"); break
# size quartiles on the test split, by native window width
w = {s: float(lab[s]["window_width"]) for s in lab}
ws = sorted(w[s] for s in test); q = [ws[int(len(ws)*k/4)-1] for k in (1, 2, 3)]
quart = lambda s: sum(w[s] > c for c in q)
for name, grp in (("fire", f_d), ("non-fire", n_d)):
    out = []
    for k in range(4):
        g = [s for s in grp if quart(s) == k]
        out.append(f"Q{k+1} {sum(model[s] for s in g)}/{len(g)}={sum(model[s] for s in g)/len(g):.2f}" if g else f"Q{k+1} -")
    print(f"recall by size quartile, {name} destroyed:", "  ".join(out))
c = collections.Counter((y[s], fire[s]) for s in lab)
print(f"crop set: destroyed {c[(1,1)]+c[(1,0)]} (fire {c[(1,1)]}, non-fire {c[(1,0)]}) | survivors {c[(0,0)]+c[(0,1)]} (with fire flag: {c[(0,1)]})")
pre = collections.Counter(r["label"] for r in labels_all); sk = collections.Counter(r["label"] for r in skipped)
print(f"destroyed: crops written {pre['destroyed']} + skipped at extraction {sk['destroyed']} = {pre['destroyed']+sk['destroyed']} in the mosaic; skip reasons {dict(collections.Counter(r['reason'] for r in skipped))}")
man = [r for r in labels_all if r["s_fid"] == "manual"]
print(f"rows with s_fid 'manual': {len(man)} | distinct polygons: {len({r['polygon_wkt'] for r in man})} | labels {dict(collections.Counter(r['label'] for r in man))} | other repeated ids: {[k for k,v in collections.Counter(r['s_fid'] for r in labels_all).items() if v>1 and k!='manual']}")
