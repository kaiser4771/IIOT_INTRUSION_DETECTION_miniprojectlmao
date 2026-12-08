"""05_evaluate_lgbm_numeric.py - Step 7: evaluate the frozen LightGBM model on the TEST rows, ONCE.

Run from the repo root:   python src/scripts/05_evaluate_lgbm_numeric.py
Follows PLAN_MODELS.md sections 7 to 9.

Uses the model and cut-off saved by 04_train_lgbm_numeric.py. Nothing is tuned here.
The script REFUSES to run if results/lgbm_numeric_test.json already exists, so the test
set is used once. Delete that file only on purpose, and record why in the change log.

Writes:
  results/lgbm_numeric_test.json        all metrics (all test rows, and without MITM)
  results/lgbm_numeric_test_proba.npy   attack probability for each test row (same order
                                        as results/test_split_numeric.npy); for McNemar and C
"""
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

PATH = "data/raw/ML-EdgeIIoT-dataset.csv"
LABEL, TYPE = "Attack_label", "Attack_type"
CV_FILE = "results/lgbm_numeric_cv.json"
MODEL_FILE = "results/models/lgbm_numeric_full.joblib"
OUT = "results/lgbm_numeric_test.json"
OUT_PROBA = "results/lgbm_numeric_test_proba.npy"
RELIABLE = ["Normal", "Backdoor", "DDoS_HTTP", "DDoS_TCP", "DDoS_UDP", "Port_Scanning",
            "Ransomware", "SQL_injection", "Vulnerability_scanner"]  # >= 100 test rows
PREVALENCES = [0.10, 0.01, 0.001]
Z = 1.96  # 95% confidence

# ---- 0. Refuse a second look at the test set ----
if os.path.exists(OUT):
    sys.exit(f"STOP: {OUT} already exists. The test set has been used for this model.")

# ---- 1. Load the frozen model, its cut-off and the test rows ----
cv = json.load(open(CV_FILE))
model = joblib.load(MODEL_FILE)
cut = cv["cut"]
cols = json.load(open("results/kept_columns_numeric.json"))["kept"]
assert cols == cv["features"] == list(model.feature_name_), "feature list mismatch"
df = pd.read_csv(PATH, low_memory=False)
te = np.load("results/test_split_numeric.npy")
X = df.iloc[te][cols].astype("float64").reset_index(drop=True)
y = df.iloc[te][LABEL].to_numpy()
types = df.iloc[te][TYPE].to_numpy()
assert len(X) == 10056 and int((y == 0).sum()) == 1213, "unexpected test rows"
print(f"Test rows: {len(y)}  (normal {int((y == 0).sum())}, attack {int((y == 1).sum())})")
print(f"Model: {cv['chosen']}   cut-off {cut:.6f} (rule: {cv['cut_rule']})")

proba = model.predict_proba(X)[:, 1]


def wilson(k, n):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [round(float(max(0.0, c - h)), 5), round(float(min(1.0, c + h)), 5)]


def metrics(mask, t):
    yy, pp = y[mask], (proba[mask] >= t).astype(int)
    tn = int(((pp == 0) & (yy == 0)).sum()); fp = int(((pp == 1) & (yy == 0)).sum())
    fn = int(((pp == 0) & (yy == 1)).sum()); tp = int(((pp == 1) & (yy == 1)).sum())
    neg, pos = tn + fp, tp + fn
    fpr = fp / neg
    rec = tp / pos
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = {
        "cut": round(t, 6), "n": int(mask.sum()), "normal": neg, "attack": pos,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "fpr": round(fpr, 5), "fpr_95ci": wilson(fp, neg),
        "normal_recall": round(tn / neg, 5),
        "attack_recall": round(rec, 5), "attack_recall_95ci": wilson(tp, pos),
        "precision": round(prec, 5), "f1": round(f1, 5),
        "bal_acc": round((rec + tn / neg) / 2, 5),
        "accuracy": round((tp + tn) / (neg + pos), 5),
        "accuracy_always_attack": round(pos / (neg + pos), 5),
        "precision_at_prevalence": {
            str(p): (round(rec * p / (rec * p + fpr * (1 - p)), 5) if rec * p + fpr * (1 - p) else None)
            for p in PREVALENCES},
    }
    per_type = {}
    for name in sorted(set(types[mask])):
        m = mask & (types == name)
        correct = (proba[m] >= t) == (y[m] == 1)  # attack types: caught; Normal: not flagged
        per_type[name] = {"n": int(m.sum()), "recall": round(float(correct.mean()), 5),
                          "reliable": name in RELIABLE}
    out["per_type"] = per_type
    return out


every = np.ones(len(y), dtype=bool)
no_mitm = types != "MITM"
result = {
    "model": "LightGBM", "model_file": MODEL_FILE, "chosen": cv["chosen"],
    "cut_rule": cv["cut_rule"], "cut": cut,
    "opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "all_rows": {"at_cut": metrics(every, cut), "at_0.5": metrics(every, 0.5)},
    "without_mitm": {"at_cut": metrics(no_mitm, cut), "at_0.5": metrics(no_mitm, 0.5)},
}

# ---- 2. Save, then print a summary ----
np.save(OUT_PROBA, proba)
with open(OUT, "w") as f:
    json.dump(result, f, indent=2)

for subset in ("all_rows", "without_mitm"):
    for which in ("at_cut", "at_0.5"):
        r = result[subset][which]
        print(f"\n{subset}, cut {r['cut']}: n={r['n']}  TN {r['tn']}  FP {r['fp']}  FN {r['fn']}  TP {r['tp']}")
        print(f"  FPR {r['fpr']} (95% CI {r['fpr_95ci']})   attack recall {r['attack_recall']} "
              f"(95% CI {r['attack_recall_95ci']})")
        print(f"  bal acc {r['bal_acc']}   precision {r['precision']}   F1 {r['f1']}   "
              f"accuracy {r['accuracy']} (always 'attack': {r['accuracy_always_attack']})")
        print(f"  precision at prevalence 10% / 1% / 0.1%: "
              f"{list(r['precision_at_prevalence'].values())}")

print("\nPer-type recall (all rows, chosen cut; reliable types only):")
for name, v in result["all_rows"]["at_cut"]["per_type"].items():
    if v["reliable"]:
        print(f"  {name:22s} n={v['n']:5d}  recall {v['recall']}")
print(f"\nSaved {OUT} and {OUT_PROBA}")
