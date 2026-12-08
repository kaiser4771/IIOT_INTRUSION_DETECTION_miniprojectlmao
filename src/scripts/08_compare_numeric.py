"""08_compare_numeric.py - Step 10: LightGBM versus XGBoost (PLAN_MODELS.md section 11).

Run from the repo root:   python src/scripts/08_compare_numeric.py
Uses ONLY saved results and saved test probabilities; no model is trained or re-evaluated,
so it can be rerun safely and always gives the same output.

1. Side-by-side test metrics for the four finished models of each library.
2. The five per-fold balanced accuracies of the two chosen settings (same folds).
3. McNemar's exact test on the test predictions of the two full models, at each model's
   own plan cut-off and at 0.5: do they make significantly different mistakes?
4. How far each test result moved from its cross-validation estimate (cut-off stability).
5. Model size and final training time.

Writes: results/compare_numeric.json
"""
import json

import numpy as np
from scipy.stats import binomtest

import common_numeric as cn

OUT = "results/compare_numeric.json"
LIBS = {"lgbm": "LightGBM", "xgb": "XGBoost"}


def load(name):
    return json.load(open(f"results/{name}.json"))


cv = {k: load(f"{k}_numeric_cv") for k in LIBS}
test = {k: load(f"{k}_numeric_test") for k in LIBS}
sens = {k: load(f"{k}_numeric_sensitivity") for k in LIBS}
red = {k: load(f"{k}_numeric_reduction") for k in LIBS}
proba = {k: np.load(f"results/{k}_numeric_test_proba.npy") for k in LIBS}

df, tr, te, cols = cn.load()
_, y, types = cn.rows(df, te, cols)
assert all(len(p) == len(y) == 10056 for p in proba.values())


def pick(r):
    return {k: r[k] for k in ("fp", "fn", "fpr", "attack_recall", "bal_acc", "precision", "f1")}


# ---- 1. Side-by-side test metrics ----
table = {}
for k, name in LIBS.items():
    rows = {"full_25": test[k]["all_rows"],
            "no_tcplen": sens[k]["no_tcplen"]["test"],
            "no_mitm": sens[k]["no_mitm"]["test"]["all_rows"]}
    if "test" in red[k]:
        rows[f"top{red[k]['k']}"] = {"at_cut": red[k]["test"]["at_cut"],
                                     "at_0.5": red[k]["test"]["at_0.5"]}
    table[name] = {m: {"at_cut": pick(v["at_cut"]), "at_0.5": pick(v["at_0.5"])}
                   for m, v in rows.items()}

print("Test results (FP = false alarms of 1,213 normal; FN = missed of 8,843 attacks)")
print(f"{'model':10s} {'variant':10s} | {'plan cut-off: FP  FN   FPR    recall bal_acc':45s} | "
      f"cut 0.5: FP  FN   FPR    recall bal_acc")
for name, rows in table.items():
    for m, v in rows.items():
        a, b = v["at_cut"], v["at_0.5"]
        print(f"{name:10s} {m:10s} | {a['fp']:4d} {a['fn']:5d}  {a['fpr']:.4f} {a['attack_recall']:.4f} "
              f"{a['bal_acc']:.4f}{'':9s} | {b['fp']:4d} {b['fn']:5d}  {b['fpr']:.4f} "
              f"{b['attack_recall']:.4f} {b['bal_acc']:.4f}")

# ---- 2. Per-fold balanced accuracy of the chosen settings ----
folds = {LIBS[k]: cv[k]["runs"][cv[k]["chosen_index"]]["fold_bal_acc"] for k in LIBS}
diff = [round(a - b, 5) for a, b in zip(folds["LightGBM"], folds["XGBoost"])]
print("\nPer-fold CV balanced accuracy (same 5 folds):")
for name, f in folds.items():
    print(f"  {name:9s} {f}  mean {np.mean(f):.4f}")
print(f"  LightGBM minus XGBoost per fold: {diff}")


# ---- 3. McNemar's exact test (full models) ----
def mcnemar(t_l, t_x):
    ok_l = (proba["lgbm"] >= t_l) == (y == 1)
    ok_x = (proba["xgb"] >= t_x) == (y == 1)
    b = int((ok_l & ~ok_x).sum())   # LightGBM right, XGBoost wrong
    c = int((~ok_l & ok_x).sum())   # XGBoost right, LightGBM wrong
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    by_class = {}
    for cls, lab in ((0, "normal"), (1, "attack")):
        m = y == cls
        by_class[lab] = {"lgbm_right_xgb_wrong": int((ok_l & ~ok_x & m).sum()),
                         "xgb_right_lgbm_wrong": int((~ok_l & ok_x & m).sum())}
    return {"cut_lgbm": t_l, "cut_xgb": t_x, "both_right": int((ok_l & ok_x).sum()),
            "both_wrong": int((~ok_l & ~ok_x).sum()), "lgbm_right_xgb_wrong": b,
            "xgb_right_lgbm_wrong": c, "p_value": float(p), "by_class": by_class}


mc = {"plan_cutoffs": mcnemar(cv["lgbm"]["cut"], cv["xgb"]["cut"]), "cut_0.5": mcnemar(0.5, 0.5)}
print("\nMcNemar exact test, full models on the 10,056 test rows:")
for which, r in mc.items():
    print(f"  {which:13s}: both right {r['both_right']}, both wrong {r['both_wrong']}, "
          f"only LightGBM right {r['lgbm_right_xgb_wrong']}, only XGBoost right "
          f"{r['xgb_right_lgbm_wrong']}  -> p = {r['p_value']:.4g}")
    print(f"  {'':13s}  by class: {r['by_class']}")

# ---- 4. Cut-off stability: cross-validation estimate versus test ----
drift = {}
for k, name in LIBS.items():
    o, t = cv[k]["oof_at_cut"], test[k]["all_rows"]["at_cut"]
    drift[name] = {"cut": cv[k]["cut"], "cv_fpr": o["fpr"], "test_fpr": t["fpr"],
                   "cv_recall": o["attack_recall"], "test_recall": t["attack_recall"]}
print("\nCross-validation estimate versus test, at each model's plan cut-off:")
for name, d in drift.items():
    print(f"  {name:9s} cut {d['cut']:.4f}: FPR {d['cv_fpr']:.4f} -> {d['test_fpr']:.4f}   "
          f"recall {d['cv_recall']:.4f} -> {d['test_recall']:.4f}")

# ---- 5. Size and training time ----
size = {LIBS[k]: {"full_bytes": cv[k]["final_model_bytes"],
                  "reduced_bytes": red[k].get("model_bytes"),
                  "reduced_k": red[k].get("k"),
                  "final_fit_seconds": cv[k]["final_fit_seconds"]} for k in LIBS}
print("\nModel size and final training time (formal speed and memory tests: teammate C):")
for name, s in size.items():
    print(f"  {name:9s} full {s['full_bytes']} bytes, top {s['reduced_k']} {s['reduced_bytes']} bytes, "
          f"final fit {s['final_fit_seconds']} s")

with open(OUT, "w") as f:
    json.dump({"test_table": table, "cv_folds": folds, "cv_fold_diff": diff,
               "mcnemar": mc, "cv_vs_test": drift, "size": size}, f, indent=2)
print(f"\nSaved {OUT}")
