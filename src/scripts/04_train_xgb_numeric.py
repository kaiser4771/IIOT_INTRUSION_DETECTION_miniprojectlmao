"""04_train_xgb_numeric.py - Step 6 for XGBoost: tune on the TRAINING rows only.

Run from the repo root:   python src/scripts/04_train_xgb_numeric.py
Same rules as 04_train_lgbm_numeric.py (PLAN_MODELS.md sections 2 to 6), through
common_numeric.py; the model settings are in xgb_model.py. The test rows are NOT touched.

Writes:
  results/xgb_numeric_cv.json              every setting's scores, the choice, the cut-off
  results/xgb_numeric_oof.npy              out-of-fold attack probabilities (training rows)
  results/models/xgb_numeric_full.joblib   the final model (a plain XGBClassifier)
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

import common_numeric as cn
import xgb_model as xm

OUT_CV = "results/xgb_numeric_cv.json"
OUT_OOF = "results/xgb_numeric_oof.npy"
OUT_MODEL = "results/models/xgb_numeric_full.joblib"

t0 = time.time()
df, tr, te, cols = cn.load()
X, y, _ = cn.rows(df, tr, cols)
print(f"Training rows: {len(X)}  (normal {int((y == 0).sum())}, attack {int((y == 1).sum())})")

folds = cn.make_folds(X, y)
sel, oof = cn.search(xm.make_model, xm.GRID, X, y, folds)
cut, rule = cn.choose_cut(oof, y)
at_cut, at_half = cn.oof_metrics(oof, y, cut), cn.oof_metrics(oof, y, 0.5)
print(f"\nCut-off rule: {rule}")
print(f"Out-of-fold at cut {cut:.4f}: {at_cut}")
print(f"Out-of-fold at cut 0.5:    {at_half}")

t1 = time.time()
final = xm.make_model(sel["chosen"]).fit(X, y)
fit_s = time.time() - t1
os.makedirs("results/models", exist_ok=True)
joblib.dump(final.model, OUT_MODEL)
np.save(OUT_OOF, oof)
out = {
    "model": "XGBoost", "features": cols, "n_train": len(y), "seed": cn.SEED,
    "fixed_params": xm.FIXED, "grid": xm.GRID,
    "folds": "StratifiedKFold(5, shuffle=True, random_state=42)",
    **sel, "cut_rule": rule, "cut": cut, "oof_at_cut": at_cut, "oof_at_0.5": at_half,
    "final_fit_seconds": round(fit_s, 2), "final_model_bytes": os.path.getsize(OUT_MODEL),
    "versions": {"xgboost": xgboost.__version__, "sklearn": sklearn.__version__,
                 "pandas": pd.__version__, "numpy": np.__version__},
}
with open(OUT_CV, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved {OUT_CV}, {OUT_OOF}, {OUT_MODEL} ({out['final_model_bytes']} bytes)")
print(f"Total time {time.time() - t0:.0f} s")
