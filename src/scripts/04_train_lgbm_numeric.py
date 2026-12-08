"""04_train_lgbm_numeric.py - Step 6: tune LightGBM on the TRAINING rows only.

Run from the repo root:   python src/scripts/04_train_lgbm_numeric.py
Follows PLAN_MODELS.md sections 2 to 6. The test rows are NOT touched here.

What it does:
  1. Loads the frozen training rows and the 25 kept columns.
  2. 5-fold cross-validation (same folds as the controls) for 36 LightGBM settings.
  3. Picks the setting with the best mean balanced accuracy (ties within 0.001:
     smaller model file, then fewer trees).
  4. Picks the decision cut-off from the out-of-fold probabilities:
     highest attack recall with FPR <= 0.05 (ties: highest cut-off).
  5. Refits the chosen setting on all training rows and saves it.

Writes:
  results/lgbm_numeric_cv.json              every setting's scores, the choice, the cut-off
  results/lgbm_numeric_oof.npy              out-of-fold attack probabilities (training rows)
  results/models/lgbm_numeric_full.joblib   the final model
"""
import io
import itertools
import json
import os
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

PATH = "data/raw/ML-EdgeIIoT-dataset.csv"
SEED = 42
LABEL = "Attack_label"
TARGET_FPR = 0.05      # plan section 6 and 7
FALLBACK_RECALL = 0.99  # used only if no cut-off reaches TARGET_FPR
TIE = 0.001            # plan section 5
OUT_CV = "results/lgbm_numeric_cv.json"
OUT_OOF = "results/lgbm_numeric_oof.npy"
OUT_MODEL = "results/models/lgbm_numeric_full.joblib"

FIXED = dict(random_state=SEED, n_jobs=1, deterministic=True, force_row_wise=True,
             verbose=-1, min_child_samples=20, max_bin=255, max_depth=-1)
GRID = dict(num_leaves=[7, 15, 31], n_estimators=[100, 200, 400],
            learning_rate=[0.05, 0.1], class_weight=[None, "balanced"])

# ---- 1. Load the frozen training rows ----
df = pd.read_csv(PATH, low_memory=False)
tr = np.load("results/train_split_numeric.npy")
cols = json.load(open("results/kept_columns_numeric.json"))["kept"]
X = df.iloc[tr][cols].astype("float64").reset_index(drop=True)
y = df.iloc[tr][LABEL].to_numpy()
assert len(cols) == 25 and len(X) == 23463, "unexpected columns or row count"
assert "Attack_type" not in cols and LABEL not in cols
print(f"Training rows: {len(X)}  (normal {int((y == 0).sum())}, attack {int((y == 1).sum())})")

# ---- 2. Cross-validation for every setting ----
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y))
settings = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]


def make_model(p):
    return lgb.LGBMClassifier(**FIXED, **p)


def model_bytes(m):
    buf = io.BytesIO()
    joblib.dump(m, buf)
    return buf.getbuffer().nbytes


runs, oofs = [], []
t0 = time.time()
for i, p in enumerate(settings, 1):
    oof = np.zeros(len(y))
    fold_bacc = []
    for a, b in folds:
        m = make_model(p).fit(X.iloc[a], y[a])
        oof[b] = m.predict_proba(X.iloc[b])[:, 1]
        fold_bacc.append(balanced_accuracy_score(y[b], (oof[b] >= 0.5).astype(int)))
    runs.append({"setting": p, "fold_bal_acc": [round(v, 5) for v in fold_bacc],
                 "mean_bal_acc": round(float(np.mean(fold_bacc)), 5),
                 "std_bal_acc": round(float(np.std(fold_bacc)), 5)})
    oofs.append(oof)
    print(f"[{i:2d}/{len(settings)}] {p}  mean bal acc {np.mean(fold_bacc):.4f}  "
          f"({time.time() - t0:.0f} s so far)")

# ---- 3. Select the setting ----
best = max(r["mean_bal_acc"] for r in runs)
tied = [i for i, r in enumerate(runs) if r["mean_bal_acc"] >= best - TIE]
for i in tied:  # size of a model fitted on all training rows, for the tie-break
    runs[i]["model_bytes"] = model_bytes(make_model(settings[i]).fit(X, y))
pick = min(tied, key=lambda i: (runs[i]["model_bytes"], settings[i]["n_estimators"]))
chosen, oof = settings[pick], oofs[pick]
print(f"\nBest mean bal acc {best:.4f}; {len(tied)} setting(s) within {TIE}.")
print(f"Chosen: {chosen}  (mean {runs[pick]['mean_bal_acc']:.4f}, "
      f"{runs[pick]['model_bytes']} bytes)")

# ---- 4. Choose the cut-off from out-of-fold probabilities ----
neg = np.sort(oof[y == 0])
pos = np.sort(oof[y == 1])
cuts = np.unique(oof)
# predict "attack" when probability >= cut; count rows at or above each cut
fpr = (len(neg) - np.searchsorted(neg, cuts, side="left")) / len(neg)
rec = (len(pos) - np.searchsorted(pos, cuts, side="left")) / len(pos)
ok = fpr <= TARGET_FPR
if ok.any():
    rule = f"highest recall with FPR <= {TARGET_FPR}"
    best_rec = rec[ok].max()
    j = np.flatnonzero(ok & (rec == best_rec))[-1]  # highest cut among ties
else:
    rule = f"TARGET NOT REACHED: lowest FPR with recall >= {FALLBACK_RECALL}"
    ok2 = rec >= FALLBACK_RECALL
    low = fpr[ok2].min()
    j = np.flatnonzero(ok2 & (fpr == low))[-1]
cut = float(cuts[j])


def oof_metrics(t):
    p = (oof >= t).astype(int)
    tn = int(((p == 0) & (y == 0)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tp = int(((p == 1) & (y == 1)).sum())
    return {"cut": round(t, 6), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "fpr": round(fp / (fp + tn), 5), "attack_recall": round(tp / (tp + fn), 5),
            "bal_acc": round(balanced_accuracy_score(y, p), 5)}


at_cut, at_half = oof_metrics(cut), oof_metrics(0.5)
print(f"\nCut-off rule: {rule}")
print(f"Out-of-fold at cut {cut:.4f}: {at_cut}")
print(f"Out-of-fold at cut 0.5:    {at_half}")

# ---- 5. Refit on all training rows and save ----
t1 = time.time()
final = make_model(chosen).fit(X, y)
fit_s = time.time() - t1
os.makedirs("results/models", exist_ok=True)
joblib.dump(final, OUT_MODEL)
np.save(OUT_OOF, oof)
out = {
    "model": "LightGBM", "features": cols, "n_train": len(y), "seed": SEED,
    "fixed_params": FIXED, "grid": GRID, "folds": "StratifiedKFold(5, shuffle=True, random_state=42)",
    "runs": runs, "best_mean_bal_acc": best, "n_tied": len(tied), "chosen": chosen,
    "chosen_index": pick, "cut_rule": rule, "cut": cut,
    "oof_at_cut": at_cut, "oof_at_0.5": at_half,
    "final_fit_seconds": round(fit_s, 2), "final_model_bytes": os.path.getsize(OUT_MODEL),
    "versions": {"lightgbm": lgb.__version__, "sklearn": sklearn.__version__,
                 "pandas": pd.__version__, "numpy": np.__version__},
}
with open(OUT_CV, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved {OUT_CV}, {OUT_OOF}, {OUT_MODEL} ({out['final_model_bytes']} bytes)")
print(f"Total time {time.time() - t0:.0f} s")
