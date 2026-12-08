"""07_feature_reduction_xgb_numeric.py - Step 9 for XGBoost: smaller model (PLAN_MODELS.md section 10).

Run from the repo root:   python src/scripts/07_feature_reduction_xgb_numeric.py
Same rule as 07_feature_reduction_lgbm_numeric.py. Importance is XGBoost's "total_gain"
(the sum of gains over all splits on a column), which is what LightGBM calls "gain".
XGBoost's own "gain" is an average per split and would rank rarely used columns too high.
REFUSES to run if results/xgb_numeric_reduction.json already exists.
"""
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np

import common_numeric as cn
import xgb_model as xm

OUT = "results/xgb_numeric_reduction.json"
SIZES = [10, 15, 20]
MARGIN = 0.01

cn.refuse_if_exists(OUT)
main = json.load(open("results/xgb_numeric_cv.json"))
setting = main["chosen"]
full_cv = main["runs"][main["chosen_index"]]["mean_bal_acc"]
df, tr, te, cols = cn.load()
X, y, _ = cn.rows(df, tr, cols)

# ---- 1. Rank columns by total gain (step-04 model, training rows only) ----
full_model = joblib.load("results/models/xgb_numeric_full.joblib")
assert list(full_model.get_booster().feature_names) == cols
score = full_model.get_booster().get_score(importance_type="total_gain")
gain = np.array([score.get(c, 0.0) for c in cols])  # unused columns are missing: gain 0
order = sorted(range(len(cols)), key=lambda i: (-gain[i], i))
ranking = [{"rank": r + 1, "feature": cols[i], "gain": round(float(gain[i]), 3),
            "gain_share": round(float(gain[i] / gain.sum()), 5)} for r, i in enumerate(order)]
print("Total-gain ranking (step-04 XGBoost model, training rows):")
for r in ranking:
    print(f"  {r['rank']:2d}. {r['feature']:24s} gain share {r['gain_share']:.4f}")

# ---- 2. Cross-validate the top 10, 15 and 20 ----
folds = cn.make_folds(X, y)
trials = []
for k in SIZES:
    top = [cols[i] for i in order[:k]]
    oof, bacc = cn.cross_validate(xm.make_model, setting, X[top], y, folds)
    trials.append({"k": k, "features": top, "fold_bal_acc": [round(v, 5) for v in bacc],
                   "mean_bal_acc": round(float(np.mean(bacc)), 5),
                   "within_margin": bool(np.mean(bacc) >= full_cv - MARGIN)})
    print(f"top {k:2d}: mean CV bal acc {np.mean(bacc):.4f}  (full 25: {full_cv:.4f}, "
          f"needs >= {full_cv - MARGIN:.4f})  -> {'OK' if trials[-1]['within_margin'] else 'too low'}")

ok = [t for t in trials if t["within_margin"]]
result = {"model": "XGBoost", "setting": setting, "full_cv_mean_bal_acc": full_cv,
          "margin": MARGIN, "importance": "total_gain", "ranking": ranking, "trials": trials}
if not ok:
    result["decision"] = "no smaller set within margin; keep all 25 (step-04 model is final)"
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n{result['decision']}. Test set NOT opened. Saved {OUT}")
    raise SystemExit

# ---- 3. Smallest qualifying set ----
k = min(t["k"] for t in ok)
top = [cols[i] for i in order[:k]]
oof, _ = cn.cross_validate(xm.make_model, setting, X[top], y, folds)
cut, rule = cn.choose_cut(oof, y)
model = xm.make_model(setting).fit(X[top], y)
mfile = f"results/models/xgb_numeric_top{k}.joblib"
ffile = f"results/xgb_numeric_features_{k}.json"
joblib.dump(model.model, mfile)
with open(ffile, "w") as f:
    json.dump({"model": "XGBoost", "k": k, "features": top, "cut": cut}, f, indent=2)
result.update({"decision": f"top {k} kept", "k": k, "features": top, "cut": cut,
               "cut_rule": rule, "oof_at_cut": cn.oof_metrics(oof, y, cut),
               "oof_at_0.5": cn.oof_metrics(oof, y, 0.5), "model_file": mfile,
               "model_bytes": os.path.getsize(mfile), "features_file": ffile})
print(f"\nKept top {k}. Cut {cut:.6f} ({rule}). Model {result['model_bytes']} bytes "
      f"(full 25: {main['final_model_bytes']} bytes)")
print(f"Out-of-fold at cut: {result['oof_at_cut']}")

# ---- 4. Test rows, once ----
result["opened_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
Xt, yt, types = cn.rows(df, te, top)
assert int((yt == 0).sum()) == 1213
proba = model.predict_proba(Xt)[:, 1]
every = np.ones(len(yt), dtype=bool)
result["test"] = {"at_cut": cn.test_metrics(proba, yt, types, every, cut),
                  "at_0.5": cn.test_metrics(proba, yt, types, every, 0.5),
                  "without_mitm_at_cut": cn.test_metrics(proba, yt, types, types != "MITM", cut)}
np.save(f"results/xgb_numeric_top{k}_test_proba.npy", proba)
with open(OUT, "w") as f:
    json.dump(result, f, indent=2)

print("\n================ TEST RESULTS ================")
cn.print_test(f"top {k}, all rows", result["test"]["at_cut"])
cn.print_test(f"top {k}, all rows", result["test"]["at_0.5"])
print(f"\nSaved {OUT}, {ffile}, {mfile}")
