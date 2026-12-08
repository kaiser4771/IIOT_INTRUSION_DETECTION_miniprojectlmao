"""common_numeric.py - shared helpers for steps 06 onwards (LightGBM and XGBoost).

Not run directly. Scripts in src/scripts/ import it:   import common_numeric as cn
The logic is the same as 04_train_lgbm_numeric.py and 05_evaluate_lgbm_numeric.py
(PLAN_MODELS.md sections 3 to 9), written once so every later step uses identical rules.
"""
import io
import itertools
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

PATH = "data/raw/ML-EdgeIIoT-dataset.csv"
SEED = 42
LABEL, TYPE = "Attack_label", "Attack_type"
TARGET_FPR = 0.05
FALLBACK_RECALL = 0.99
TIE = 0.001
Z = 1.96
PREVALENCES = [0.10, 0.01, 0.001]
RELIABLE = ["Normal", "Backdoor", "DDoS_HTTP", "DDoS_TCP", "DDoS_UDP", "Port_Scanning",
            "Ransomware", "SQL_injection", "Vulnerability_scanner"]


def refuse_if_exists(path):
    """Stop if a test result already exists, so the test set is used once per model."""
    if os.path.exists(path):
        sys.exit(f"STOP: {path} already exists. The test set has been used for this model.")


def load():
    """Return the full table, the train and test row numbers, and the 25 kept columns."""
    df = pd.read_csv(PATH, low_memory=False)
    tr = np.load("results/train_split_numeric.npy")
    te = np.load("results/test_split_numeric.npy")
    cols = json.load(open("results/kept_columns_numeric.json"))["kept"]
    assert len(cols) == 25 and len(tr) == 23463 and len(te) == 10056
    assert TYPE not in cols and LABEL not in cols
    return df, tr, te, cols


def rows(df, idx, cols):
    """Inputs X, labels y and attack types for the given row numbers."""
    X = df.iloc[idx][cols].astype("float64").reset_index(drop=True)
    return X, df.iloc[idx][LABEL].to_numpy(), df.iloc[idx][TYPE].to_numpy()


def make_folds(X, y):
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y))


def settings_from(grid):
    return [dict(zip(grid, v)) for v in itertools.product(*grid.values())]


def model_bytes(m):
    buf = io.BytesIO()
    joblib.dump(m, buf)
    return buf.getbuffer().nbytes


def cross_validate(make_model, p, X, y, folds):
    """Out-of-fold attack probabilities and per-fold balanced accuracy at cut 0.5."""
    oof = np.zeros(len(y))
    bacc = []
    for a, b in folds:
        m = make_model(p).fit(X.iloc[a], y[a])
        oof[b] = m.predict_proba(X.iloc[b])[:, 1]
        bacc.append(balanced_accuracy_score(y[b], (oof[b] >= 0.5).astype(int)))
    return oof, bacc


def search(make_model, grid, X, y, folds, label=""):
    """Plan sections 4 and 5: try every setting, keep the best (ties: smaller, fewer trees)."""
    settings = settings_from(grid)
    runs, oofs = [], []
    t0 = time.time()
    for i, p in enumerate(settings, 1):
        oof, bacc = cross_validate(make_model, p, X, y, folds)
        runs.append({"setting": p, "fold_bal_acc": [round(v, 5) for v in bacc],
                     "mean_bal_acc": round(float(np.mean(bacc)), 5),
                     "std_bal_acc": round(float(np.std(bacc)), 5)})
        oofs.append(oof)
        print(f"{label}[{i:2d}/{len(settings)}] {p}  mean bal acc {np.mean(bacc):.4f}  "
              f"({time.time() - t0:.0f} s)")
    best = max(r["mean_bal_acc"] for r in runs)
    tied = [i for i, r in enumerate(runs) if r["mean_bal_acc"] >= best - TIE]
    for i in tied:
        runs[i]["model_bytes"] = model_bytes(make_model(settings[i]).fit(X, y))
    pick = min(tied, key=lambda i: (runs[i]["model_bytes"], settings[i]["n_estimators"]))
    print(f"{label}best {best:.4f}; {len(tied)} tied; chosen {settings[pick]} "
          f"(mean {runs[pick]['mean_bal_acc']:.4f}, {runs[pick]['model_bytes']} bytes)")
    return {"runs": runs, "best_mean_bal_acc": best, "n_tied": len(tied),
            "chosen": settings[pick], "chosen_index": pick}, oofs[pick]


def choose_cut(oof, y):
    """Plan section 6: highest recall with FPR <= 0.05 (ties: highest cut); else fallback."""
    neg, pos = np.sort(oof[y == 0]), np.sort(oof[y == 1])
    cuts = np.unique(oof)
    fpr = (len(neg) - np.searchsorted(neg, cuts, side="left")) / len(neg)
    rec = (len(pos) - np.searchsorted(pos, cuts, side="left")) / len(pos)
    ok = fpr <= TARGET_FPR
    if ok.any():
        rule = f"highest recall with FPR <= {TARGET_FPR}"
        j = np.flatnonzero(ok & (rec == rec[ok].max()))[-1]
    else:
        rule = f"TARGET NOT REACHED: lowest FPR with recall >= {FALLBACK_RECALL}"
        ok2 = rec >= FALLBACK_RECALL
        j = np.flatnonzero(ok2 & (fpr == fpr[ok2].min()))[-1]
    return float(cuts[j]), rule


def oof_metrics(oof, y, t):
    p = (oof >= t).astype(int)
    tn = int(((p == 0) & (y == 0)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tp = int(((p == 1) & (y == 1)).sum())
    return {"cut": round(t, 6), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "fpr": round(fp / (fp + tn), 5), "attack_recall": round(tp / (tp + fn), 5),
            "bal_acc": round(balanced_accuracy_score(y, p), 5)}


def wilson(k, n):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [round(float(max(0.0, c - h)), 5), round(float(min(1.0, c + h)), 5)]


def test_metrics(proba, y, types, mask, t):
    """Plan section 9 metrics on the test rows selected by mask, at cut t."""
    yy, pp = y[mask], (proba[mask] >= t).astype(int)
    tn = int(((pp == 0) & (yy == 0)).sum()); fp = int(((pp == 1) & (yy == 0)).sum())
    fn = int(((pp == 0) & (yy == 1)).sum()); tp = int(((pp == 1) & (yy == 1)).sum())
    neg, pos = tn + fp, tp + fn
    fpr, rec = fp / neg, tp / pos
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
            str(p): (round(rec * p / (rec * p + fpr * (1 - p)), 5)
                     if rec * p + fpr * (1 - p) else None) for p in PREVALENCES},
    }
    per_type = {}
    for name in sorted(set(types[mask])):
        m = mask & (types == name)
        correct = (proba[m] >= t) == (y[m] == 1)
        per_type[name] = {"n": int(m.sum()), "recall": round(float(correct.mean()), 5),
                          "reliable": name in RELIABLE}
    out["per_type"] = per_type
    return out


def print_test(name, r):
    print(f"\n{name}, cut {r['cut']}: n={r['n']}  TN {r['tn']}  FP {r['fp']}  "
          f"FN {r['fn']}  TP {r['tp']}")
    print(f"  FPR {r['fpr']} (95% CI {r['fpr_95ci']})   attack recall {r['attack_recall']} "
          f"(95% CI {r['attack_recall_95ci']})")
    print(f"  bal acc {r['bal_acc']}   precision {r['precision']}   F1 {r['f1']}   "
          f"accuracy {r['accuracy']} (always 'attack': {r['accuracy_always_attack']})")
    rel = {k: v["recall"] for k, v in r["per_type"].items() if v["reliable"]}
    print(f"  per-type recall (reliable types): {rel}")
