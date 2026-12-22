"""05_evaluate_lgbm_derived.py - evaluate the frozen split B LightGBM model on the TEST rows, ONCE.

Run from the repo root:   python src/scripts/05_evaluate_lgbm_derived.py
Plan: PLAN_MODELS_DERIVED.md (option (c); metrics of PLAN_MODELS.md section 9).

Uses the model and cut-off saved by 04_train_lgbm_derived.py. Nothing is tuned here.
REFUSES to run if results/lgbm_derived_test.json already exists, so the test set is used once.

Writes:
  results/lgbm_derived_test.json        all metrics (all test rows, and without MITM)
  results/lgbm_derived_test_proba.npy   attack probability per test row (order of test_split_derived.npy)
"""
import json
from datetime import datetime, timezone

import joblib
import numpy as np

import common_derived as cd

CV_FILE = "results/lgbm_derived_cv.json"
MODEL_FILE = "results/models/lgbm_derived_full.joblib"
OUT = "results/lgbm_derived_test.json"
OUT_PROBA = "results/lgbm_derived_test_proba.npy"

# ---- 0. Refuse a second look at the test set ----
cd.refuse_if_exists(OUT)

# ---- 1. Load the frozen model, its cut-off and the test rows ----
cv = json.load(open(CV_FILE))
model = joblib.load(MODEL_FILE)
cut = cv["cut"]
df, Xall, tr, te, cols = cd.load()
assert cols == cv["features"] == list(model.feature_name_), "feature list mismatch"
X, y, types = cd.rows(df, Xall, te)
assert len(y) == cd.N_TEST and int((y == 0).sum()) == cd.N_TEST_NORMAL, "unexpected test rows"
print(f"Test rows: {len(y)}  (normal {int((y == 0).sum())}, attack {int((y == 1).sum())})")
print(f"Model: {cv['chosen']}   cut-off {cut:.6f} (rule: {cv['cut_rule']})")

proba = model.predict_proba(X)[:, 1]
every = np.ones(len(y), dtype=bool)
no_mitm = types != "MITM"
result = {
    "model": "LightGBM", "split": "derived", "model_file": MODEL_FILE, "chosen": cv["chosen"],
    "cut_rule": cv["cut_rule"], "cut": cut,
    "opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "all_rows": {"at_cut": cd.test_metrics(proba, y, types, every, cut),
                 "at_0.5": cd.test_metrics(proba, y, types, every, 0.5)},
    "without_mitm": {"at_cut": cd.test_metrics(proba, y, types, no_mitm, cut),
                     "at_0.5": cd.test_metrics(proba, y, types, no_mitm, 0.5)},
}

# ---- 2. Save first, then print ----
np.save(OUT_PROBA, proba)
with open(OUT, "w") as f:
    json.dump(result, f, indent=2)

for subset in ("all_rows", "without_mitm"):
    for which in ("at_cut", "at_0.5"):
        r = result[subset][which]
        cd.print_test(f"{subset} {which}", r)
        print(f"  precision at prevalence 10% / 1% / 0.1%: {list(r['precision_at_prevalence'].values())}")
print(f"\nSaved {OUT} and {OUT_PROBA}")
