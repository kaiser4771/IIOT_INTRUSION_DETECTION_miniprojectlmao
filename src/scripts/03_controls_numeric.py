"""03_controls_numeric.py - Step 5: controls that try to prove our own results wrong.

Run from the repo root:   python src/scripts/03_controls_numeric.py

It reads the CSV and the saved split, and uses ONLY the training rows for modelling
(cross-validation inside the training rows). The test rows are used for one thing only:
control 4 checks that train and test do not overlap. No model ever sees them.

Writes results/controls_numeric.json and results/controls_summary_numeric.txt.

Fix (v2): text columns are turned into integer codes with sort=True. Without it, codes follow the
order in which values first appear, and because the CSV is sorted by attack type that order leaks
the type (and so the label). Tested: meaningless text columns lifted balanced accuracy from 0.749
to 1.0 that way, and to 0.747 with sorted codes.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

PATH = "data/raw/ML-EdgeIIoT-dataset.csv"
SET_NAME = "numeric"
SEED = 42
LABEL, TYPE = "Attack_label", "Attack_type"

DEPTH = 6            # depth of the throwaway tree used in every control
FOLDS = 5            # cross-validation folds
N_SHUFFLES = 5       # how many times control 1 shuffles the labels
SHUFFLE_TOL = 0.05   # control 1 passes if balanced accuracy is within 0.5 +/- this
ADD_BA = 0.02        # control 2 flags a group if balanced accuracy rises by more than this
ADD_MITM = 0.10      # ...or if MITM recall rises by more than this
SINGLE_BA = 0.70     # control 3 flags a single feature above this balanced accuracy

lines = []


def say(text=""):
    print(text)
    lines.append(str(text))


# ---- Load data, split and kept columns ----
df = pd.read_csv(PATH, low_memory=False)
tr = np.load(f"results/train_split_{SET_NAME}.npy")
te = np.load(f"results/test_split_{SET_NAME}.npy")
info = json.load(open(f"results/kept_columns_{SET_NAME}.json"))
kept, dropped = info["kept"], info["dropped"]

train = df.iloc[tr]
y = train[LABEL].to_numpy()
types = train[TYPE].to_numpy()
X_base = train[kept].astype("float64")
say(f"Training rows: {len(train)}   Kept columns: {len(kept)}")
say(f"Attack share in training rows: {y.mean():.3f}")
say(f"MITM rows in training rows: {int((types == 'MITM').sum())}")

# ---- Helpers: the same cross-validation folds and throwaway model for every run ----
folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)


def predict_cv(X, labels, depth=DEPTH):
    model = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
    return cross_val_predict(model, X, labels, cv=folds)


def scores(X, labels=None, depth=DEPTH):
    labels = y if labels is None else labels
    pred = predict_cv(X, labels, depth)
    return {
        "bal_acc": balanced_accuracy_score(labels, pred),
        "fpr": (pred[labels == 0] == 1).mean(),
        "mitm_recall": pred[types == "MITM"].mean(),
    }


# ---- Baseline ----
base = scores(X_base)
say("\n== BASELINE (kept columns, real labels, cross-validation on training rows) ==")
say(str({k: round(float(v), 3) for k, v in base.items()}))

# ---- Control 1: shuffled labels ----
say("\n== CONTROL 1: SHUFFLED LABELS ==")
shuffled = []
for i in range(N_SHUFFLES):
    y_shuf = np.random.default_rng(SEED + i).permutation(y)
    pred = predict_cv(X_base, y_shuf)
    shuffled.append(balanced_accuracy_score(y_shuf, pred))
say("Balanced accuracy with shuffled labels: " + str([round(b, 3) for b in shuffled]))
c1_pass = all(abs(b - 0.5) <= SHUFFLE_TOL for b in shuffled)
say("Control 1: " + ("PASS" if c1_pass else "FAIL"))


# ---- Control 2: add back each group of dropped columns ----
def encode(cols):
    out = {}
    for c in cols:
        s = train[c]
        if pd.api.types.is_numeric_dtype(s):
            out[c] = s.astype("float64").fillna(-1).to_numpy()
        else:
            out[c + "__isnum"] = pd.to_numeric(s, errors="coerce").notna().astype("float64").to_numpy()
            out[c + "__code"] = pd.factorize(s.astype(str), sort=True)[0].astype("float64")
    return pd.DataFrame(out, index=train.index)


groups = {}
for col, why in dropped.items():
    if why != "constant":
        groups.setdefault(why, []).append(col)

say("\n== CONTROL 2: ADD BACK DROPPED GROUPS ==")
for why, cols in groups.items():
    say(f"{why} -> {len(cols)} columns: {cols}")

rows = []
for why, cols in list(groups.items()) + [("ALL dropped groups", sum(groups.values(), []))]:
    X = pd.concat([X_base, encode(cols)], axis=1)
    s = scores(X)
    rows.append({
        "group": why,
        "new_cols": X.shape[1] - X_base.shape[1],
        "bal_acc": s["bal_acc"],
        "d_bal_acc": s["bal_acc"] - base["bal_acc"],
        "fpr": s["fpr"],
        "mitm_recall": s["mitm_recall"],
        "d_mitm": s["mitm_recall"] - base["mitm_recall"],
    })
addback = pd.DataFrame(rows)
addback["jump"] = (addback["d_bal_acc"] > ADD_BA) | (addback["d_mitm"] > ADD_MITM)
say(addback.round(3).to_string(index=False))

# ---- Control 3: one feature at a time ----
say("\n== CONTROL 3: SINGLE-FEATURE SCAN ==")
single = []
for c in kept:
    s = scores(train[[c]].astype("float64"), depth=3)
    single.append((c, s["bal_acc"]))
single = pd.DataFrame(single, columns=["feature", "bal_acc"]).sort_values("bal_acc", ascending=False)
single["review"] = single["bal_acc"] > SINGLE_BA
say(single.head(10).round(3).to_string(index=False))
say(f"Features above {SINGLE_BA}: {single.loc[single['review'], 'feature'].tolist()}")

# ---- Control 4: integrity of the saved split ----
say("\n== CONTROL 4: INTEGRITY CHECKS ==")
key = pd.util.hash_pandas_object(df[kept + [LABEL]], index=False).to_numpy()
fkey = pd.util.hash_pandas_object(df[kept], index=False).to_numpy()
forbidden = set(dropped) | {LABEL, TYPE}
checks = {
    "row numbers valid": bool(min(tr.min(), te.min()) >= 0 and max(tr.max(), te.max()) < len(df)),
    "no repeats inside a set": bool(len(set(tr)) == len(tr) and len(set(te)) == len(te)),
    "train and test do not overlap": bool(not (set(tr) & set(te))),
    "no identical vector + label in both sets": bool(not (set(key[tr]) & set(key[te]))),
    "no repeated vector + label in train + test": bool(len(set(key[np.r_[tr, te]])) == len(tr) + len(te)),
    "no forbidden column is a feature": bool(not (forbidden & set(kept))),
    "kept columns numeric and finite": bool(np.isfinite(df[kept].astype("float64").to_numpy()).all()),
    "attack share within 1 point": bool(abs(df.iloc[tr][LABEL].mean() - df.iloc[te][LABEL].mean()) < 0.01),
}
for name, ok in checks.items():
    say(("PASS" if ok else "FAIL") + " - " + name)
both = len(set(fkey[tr]) & set(fkey[te]))
say(f"Info: identical feature vectors in both sets (conflicting labels only): {both}")
c4_pass = all(checks.values())

# ---- Verdict and save ----
c2_flagged = addback.loc[addback["jump"], "group"].tolist()
c3_flagged = single.loc[single["review"], "feature"].tolist()
say("\n== VERDICT ==")
say("Control 1 (shuffled labels): " + ("PASS" if c1_pass else "FAIL"))
say(f"Control 2 (add-back), groups with a jump: {c2_flagged or 'none'}")
say(f"Control 3 (single feature), features to review: {c3_flagged or 'none'}")
say("Control 4 (integrity): " + ("PASS" if c4_pass else "FAIL"))

results = {
    "baseline": base,
    "shuffled_bal_acc": shuffled,
    "control1_pass": bool(c1_pass),
    "addback": addback.round(4).to_dict("records"),
    "single_feature": single.round(4).to_dict("records"),
    "integrity": checks,
    "control4_pass": bool(c4_pass),
}
os.makedirs("results", exist_ok=True)
with open(f"results/controls_{SET_NAME}.json", "w") as f:
    json.dump(results, f, indent=2, default=float)
with open(f"results/controls_summary_{SET_NAME}.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
say(f"\nSaved results/controls_{SET_NAME}.json and results/controls_summary_{SET_NAME}.txt")
