"""06_sensitivity_xgb_numeric.py - Step 8 for XGBoost: sensitivity runs (PLAN_MODELS.md section 8).

Run from the repo root:   python src/scripts/06_sensitivity_xgb_numeric.py
Same as 06_sensitivity_lgbm_numeric.py:
(a) no_tcplen: whole pipeline on 24 columns, one test evaluation.
(b) no_mitm:   step-04 XGBoost setting trained without the 78 MITM training rows, cut-off rule
    rerun, one test evaluation (all test rows, and without the 37 MITM test rows).
Both models are trained before the test rows are opened.
REFUSES to run if results/xgb_numeric_sensitivity.json already exists.
"""
import json
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np

import common_numeric as cn
import xgb_model as xm

OUT = "results/xgb_numeric_sensitivity.json"
cn.refuse_if_exists(OUT)
main = json.load(open("results/xgb_numeric_cv.json"))
df, tr, te, cols = cn.load()
os.makedirs("results/models", exist_ok=True)
result = {"model": "XGBoost", "fixed_params": xm.FIXED, "grid": xm.GRID}
t0 = time.time()

# ---- (a) without tcp.len ----
cols_a = [c for c in cols if c != "tcp.len"]
assert len(cols_a) == 24
Xa, ya, _ = cn.rows(df, tr, cols_a)
sel_a, oof_a = cn.search(xm.make_model, xm.GRID, Xa, ya, cn.make_folds(Xa, ya), label="(a) ")
cut_a, rule_a = cn.choose_cut(oof_a, ya)
model_a = xm.make_model(sel_a["chosen"]).fit(Xa, ya)
fa = "results/models/xgb_numeric_no_tcplen.joblib"
joblib.dump(model_a.model, fa)
result["no_tcplen"] = {"features": cols_a, **sel_a, "cut": cut_a, "cut_rule": rule_a,
                       "oof_at_cut": cn.oof_metrics(oof_a, ya, cut_a),
                       "oof_at_0.5": cn.oof_metrics(oof_a, ya, 0.5),
                       "model_file": fa, "model_bytes": os.path.getsize(fa)}
print(f"(a) cut {cut_a:.6f} ({rule_a}); out-of-fold: {result['no_tcplen']['oof_at_cut']}")

# ---- (b) without the MITM training rows ----
Xall, yall, tall = cn.rows(df, tr, cols)
keep = tall != "MITM"
print(f"\n(b) training rows without MITM: {int(keep.sum())} (removed {int((~keep).sum())})")
Xb, yb = Xall[keep].reset_index(drop=True), yall[keep]
oof_b, bacc_b = cn.cross_validate(xm.make_model, main["chosen"], Xb, yb, cn.make_folds(Xb, yb))
cut_b, rule_b = cn.choose_cut(oof_b, yb)
model_b = xm.make_model(main["chosen"]).fit(Xb, yb)
fb = "results/models/xgb_numeric_no_mitm.joblib"
joblib.dump(model_b.model, fb)
result["no_mitm"] = {"features": cols, "setting": main["chosen"], "n_train": int(keep.sum()),
                     "fold_bal_acc": [round(v, 5) for v in bacc_b],
                     "mean_bal_acc": round(float(np.mean(bacc_b)), 5),
                     "cut": cut_b, "cut_rule": rule_b,
                     "oof_at_cut": cn.oof_metrics(oof_b, yb, cut_b),
                     "oof_at_0.5": cn.oof_metrics(oof_b, yb, 0.5), "model_file": fb}
print(f"(b) mean bal acc {np.mean(bacc_b):.4f}; cut {cut_b:.6f} ({rule_b}); "
      f"out-of-fold: {result['no_mitm']['oof_at_cut']}")

# ---- Test rows, once ----
result["opened_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
Xt_a, yt, types = cn.rows(df, te, cols_a)
Xt, _, _ = cn.rows(df, te, cols)
assert int((yt == 0).sum()) == 1213
every = np.ones(len(yt), dtype=bool)
p_a = model_a.predict_proba(Xt_a)[:, 1]
p_b = model_b.predict_proba(Xt)[:, 1]
result["no_tcplen"]["test"] = {"at_cut": cn.test_metrics(p_a, yt, types, every, cut_a),
                               "at_0.5": cn.test_metrics(p_a, yt, types, every, 0.5)}
result["no_mitm"]["test"] = {
    "all_rows": {"at_cut": cn.test_metrics(p_b, yt, types, every, cut_b),
                 "at_0.5": cn.test_metrics(p_b, yt, types, every, 0.5)},
    "without_mitm": {"at_cut": cn.test_metrics(p_b, yt, types, types != "MITM", cut_b),
                     "at_0.5": cn.test_metrics(p_b, yt, types, types != "MITM", 0.5)}}
result["total_seconds"] = round(time.time() - t0, 1)
with open(OUT, "w") as f:
    json.dump(result, f, indent=2)

print("\n================ TEST RESULTS ================")
cn.print_test("(a) no tcp.len, all rows", result["no_tcplen"]["test"]["at_cut"])
cn.print_test("(a) no tcp.len, all rows", result["no_tcplen"]["test"]["at_0.5"])
cn.print_test("(b) trained without MITM, all rows", result["no_mitm"]["test"]["all_rows"]["at_cut"])
cn.print_test("(b) trained without MITM, all rows", result["no_mitm"]["test"]["all_rows"]["at_0.5"])
cn.print_test("(b) trained without MITM, test without MITM",
              result["no_mitm"]["test"]["without_mitm"]["at_cut"])
print(f"\nSaved {OUT} and two models. Total {result['total_seconds']} s")
