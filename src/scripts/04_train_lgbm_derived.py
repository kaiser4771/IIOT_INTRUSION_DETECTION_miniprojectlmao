"""04_train_lgbm_derived.py - tune LightGBM on the TRAINING rows of split B (32 features) only.

Run from the repo root:   python src/scripts/04_train_lgbm_derived.py
Plan: PLAN_MODELS_DERIVED.md (rules of PLAN_MODELS.md sections 2 to 6). The test rows are NOT touched.

What it does:
  1. Loads the frozen split B training rows and the 32 columns (common_derived.load).
  2. 5-fold cross-validation (seed 42) for the same 36 LightGBM settings as split A.
  3. Picks the best mean balanced accuracy (ties within 0.001: smaller model file, then fewer trees).
  4. Picks the cut-off from the out-of-fold probabilities: highest attack recall with FPR <= 0.05.
  5. Refits the chosen setting on all training rows and saves it.

Writes:
  results/lgbm_derived_cv.json              every setting's scores, the choice, the cut-off
  results/lgbm_derived_oof.npy              out-of-fold attack probabilities (training rows)
  results/models/lgbm_derived_full.joblib   the final model
"""
import json
import os
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

import common_derived as cd

OUT_CV = "results/lgbm_derived_cv.json"
OUT_OOF = "results/lgbm_derived_oof.npy"
OUT_MODEL = "results/models/lgbm_derived_full.joblib"

# same fixed settings and grid as 04_train_lgbm_numeric.py
FIXED = dict(random_state=cd.SEED, n_jobs=1, deterministic=True, force_row_wise=True,
             verbose=-1, min_child_samples=20, max_bin=255, max_depth=-1)
GRID = dict(num_leaves=[7, 15, 31], n_estimators=[100, 200, 400],
            learning_rate=[0.05, 0.1], class_weight=[None, "balanced"])


def make_model(p):
    return lgb.LGBMClassifier(**FIXED, **p)


# ---- 0. Do not overwrite an earlier run ----
if os.path.exists(OUT_CV):
    raise SystemExit(f"STOP: {OUT_CV} already exists. Training on split B has been run.")

# ---- 1. Load the frozen training rows (test rows are not used below) ----
df, Xall, tr, te, cols = cd.load()
X, y, _ = cd.rows(df, Xall, tr)
print(f"Training rows: {len(y)}  (normal {int((y == 0).sum())}, attack {int((y == 1).sum())})  "
      f"features: {X.shape[1]}")

# ---- 2 and 3. Cross-validation for every setting, then the selection rule ----
t0 = time.time()
folds = cd.make_folds(X, y)
sel, oof = cd.search(make_model, GRID, X, y, folds)

# ---- 4. Cut-off from the out-of-fold probabilities ----
cut, rule = cd.choose_cut(oof, y)
at_cut, at_half = cd.oof_metrics(oof, y, cut), cd.oof_metrics(oof, y, 0.5)
print(f"\nCut-off rule: {rule}")
print(f"Out-of-fold at cut {cut:.6f}: {at_cut}")
print(f"Out-of-fold at cut 0.5:      {at_half}")

# ---- 5. Refit on all training rows and save ----
t1 = time.time()
final = make_model(sel["chosen"]).fit(X, y)
fit_s = time.time() - t1
os.makedirs("results/models", exist_ok=True)
joblib.dump(final, OUT_MODEL)
np.save(OUT_OOF, oof)
out = {
    "model": "LightGBM", "split": "derived", "features": cols, "n_train": len(y), "seed": cd.SEED,
    "fixed_params": FIXED, "grid": GRID, "folds": "StratifiedKFold(5, shuffle=True, random_state=42)",
    **sel, "cut_rule": rule, "cut": cut, "oof_at_cut": at_cut, "oof_at_0.5": at_half,
    "final_fit_seconds": round(fit_s, 2), "final_model_bytes": os.path.getsize(OUT_MODEL),
    "versions": {"lightgbm": lgb.__version__, "sklearn": sklearn.__version__,
                 "pandas": pd.__version__, "numpy": np.__version__},
}
with open(OUT_CV, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved {OUT_CV}, {OUT_OOF}, {OUT_MODEL} ({out['final_model_bytes']} bytes)")
print(f"Total time {time.time() - t0:.0f} s")
