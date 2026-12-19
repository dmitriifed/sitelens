# Error analysis — 1 Sep 2026

A read-only audit of the shipped Layer-1 classifier, run 1 September 2026 against
the tracked evaluation artefacts only: `data/noto_crops/predictions.csv`,
`data/noto_crops/labels.csv`, and the committed `model/weights/test_split.csv`. The
six scripts (`repro.py`, `sweep.py`, `errors.py`, `interact.py`, `baseline.py`,
`mechanism.py`) reproduce the published test metrics, sweep the decision
threshold, slice destroyed-class recall by building size / hazard class /
municipality / label confidence, and probe how far the model's output tracks the
GSI fire flag; `OUTPUT.txt` is the captured console run and `sweep_results.csv`
the threshold table. Nothing here trains or writes model state and no input is
read that is not already committed, so the audit is reproducible from tracked
files alone. Run each script from the repository root; they need pandas and
scikit-learn.

`OUTPUT.txt` was recaptured on 19 Dec 2026 after two fixes: `errors.py` stopped
with a KeyError before sections F and G, and `sweep.py` wrote its table to a
path outside the repository. Every number in the 1 Sep capture is unchanged,
and `sweep_results.csv` is byte-identical.

The findings are reported in the Error analysis section of the repository
README and in section 13 of `sitelens_build_log.md`.
