"""05_evaluate_xgb_numeric.py - Step 7 for XGBoost: evaluate the frozen model on the TEST rows, ONCE.

Run from the repo root:   python src/scripts/05_evaluate_xgb_numeric.py
Same metrics as 05_evaluate_lgbm_numeric.py (PLAN_MODELS.md sections 7 to 9).
REFUSES to run if results/xgb_numeric_test.json already exists.

Writes:
  results/xgb_numeric_test.json        all metrics (all test rows, and without MITM)
  results/xgb_numeric_test_proba.npy   attack probability per test row (order of test_split_numeric.npy)
"""
import json
from datetime import datetime, timezone

import joblib
import numpy as np

import common_numeric as cn

CV_FILE = "results/xgb_numeric_cv.json"
MODEL_FILE = "results/models/xgb_numeric_full.joblib"
OUT = "results/xgb_numeric_test.json"
OUT_PROBA = "results/xgb_numeric_test_proba.npy"

cn.refuse_if_exists(OUT)
cv = json.load(open(CV_FILE))
model = joblib.load(MODEL_FILE)
cut = cv["cut"]
df, tr, te, cols = cn.load()
assert cols == cv["features"] == list(model.get_booster().feature_names), "feature list mismatch"
X, y, types = cn.rows(df, te, cols)
assert int((y == 0).sum()) == 1213, "unexpected test rows"
print(f"Test rows: {len(y)}  (normal {int((y == 0).sum())}, attack {int((y == 1).sum())})")
print(f"Model: {cv['chosen']}   cut-off {cut:.6f} (rule: {cv['cut_rule']})")

proba = model.predict_proba(X)[:, 1]
every = np.ones(len(y), dtype=bool)
no_mitm = types != "MITM"
result = {
    "model": "XGBoost", "model_file": MODEL_FILE, "chosen": cv["chosen"],
    "cut_rule": cv["cut_rule"], "cut": cut,
    "opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "all_rows": {"at_cut": cn.test_metrics(proba, y, types, every, cut),
                 "at_0.5": cn.test_metrics(proba, y, types, every, 0.5)},
    "without_mitm": {"at_cut": cn.test_metrics(proba, y, types, no_mitm, cut),
                     "at_0.5": cn.test_metrics(proba, y, types, no_mitm, 0.5)},
}
np.save(OUT_PROBA, proba)
with open(OUT, "w") as f:
    json.dump(result, f, indent=2)

for subset in ("all_rows", "without_mitm"):
    for which in ("at_cut", "at_0.5"):
        cn.print_test(subset, result[subset][which])
print(f"\nSaved {OUT} and {OUT_PROBA}")
