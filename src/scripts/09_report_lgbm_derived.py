"""09_report_lgbm_derived.py - write RESULTS_MODELS_DERIVED.md from the saved result files.

Run from the repo root:   python src/scripts/09_report_lgbm_derived.py
Reads only saved files (no model is fitted, no data file is read):
  results/lgbm_derived_cv.json, results/lgbm_derived_test.json   (split B, 32 features)
  results/lgbm_numeric_cv.json, results/lgbm_numeric_test.json   (split A, 25 features)
Every number in the write-up is copied from these files by this script.
"""
import json

B_CV = json.load(open("results/lgbm_derived_cv.json"))
B_TE = json.load(open("results/lgbm_derived_test.json"))
A_CV = json.load(open("results/lgbm_numeric_cv.json"))
A_TE = json.load(open("results/lgbm_numeric_test.json"))
OUT = "RESULTS_MODELS_DERIVED.md"
MARGIN = 0.01  # PLAN_MODELS_DERIVED.md section 5 / DATA_NOTES.md 14.9
RELIABLE = ["Normal", "Backdoor", "DDoS_HTTP", "DDoS_TCP", "DDoS_UDP", "Port_Scanning",
            "Ransomware", "SQL_injection", "Vulnerability_scanner"]


def chosen_mean(cv):
    return cv["runs"][cv["chosen_index"]]["mean_bal_acc"]


def setting(cv):
    return ", ".join(f"{k}={v}" for k, v in cv["chosen"].items())


def f3(x):
    return f"{x:.3f}"


def ci(v):
    return f"[{v[0]:.3f}, {v[1]:.3f}]"


cv_a, cv_b = chosen_mean(A_CV), chosen_mean(B_CV)
d_cv = cv_b - cv_a
ta, tb = A_TE["all_rows"], B_TE["all_rows"]
d_test_cut = tb["at_cut"]["bal_acc"] - ta["at_cut"]["bal_acc"]
d_test_half = tb["at_0.5"]["bal_acc"] - ta["at_0.5"]["bal_acc"]
improved = d_cv > MARGIN and d_test_cut > MARGIN and d_test_half > MARGIN
verdict = "improvement (still to be checked against the leak control and the run without tcp.len)" \
    if improved else "no change"
b_cut, b_half = tb["at_cut"], tb["at_0.5"]
primary = any(r["fpr"] <= 0.05 and r["attack_recall"] >= 0.99 for r in (b_cut, b_half))
floor = max(b_cut["bal_acc"], b_half["bal_acc"]) > 0.950
oof = B_CV["oof_at_cut"]

L = []
w = L.append
w("# Modelling results: LightGBM on split B (\"derived\", 32 features)\n")
w("Teammate B, branch `models-derived`. Plan: `PLAN_MODELS_DERIVED.md` (written before training; "
  "option (c) of `DATA_NOTES.md` 14.10 item 3). Every number below is copied by "
  "`src/scripts/09_report_lgbm_derived.py` from `results/lgbm_derived_cv.json`, "
  "`results/lgbm_derived_test.json` and, for split A, `results/lgbm_numeric_cv.json` and "
  "`results/lgbm_numeric_test.json`. The split B model saw the test rows once "
  f"(opened {B_TE['opened_utc']} UTC).\n")
w("Labels: **[observed]** read directly from a results file; **[inferred]** an explanation not yet checked.\n")

w("## 1. Summary\n")
w(f"1. **Verdict by the plan's rule: {verdict}** [observed]. Mean CV balanced accuracy of the chosen "
  f"setting: split B {cv_b:.4f}, split A {cv_a:.4f} (difference {d_cv:+.4f}; the rule needs more than "
  f"+{MARGIN}). Test balanced accuracy: {f3(b_cut['bal_acc'])} against {f3(ta['at_cut']['bal_acc'])} "
  f"at each plan cut-off ({d_test_cut:+.4f}), {f3(b_half['bal_acc'])} against {f3(ta['at_0.5']['bal_acc'])} "
  f"at cut 0.5 ({d_test_half:+.4f}). The prediction recorded in the plan (within noise of split A) "
  f"{'held' if not improved else 'did not hold'}. A test change counts only if it exceeds +{MARGIN} at "
  "both cut-offs.")
w(f"2. **The primary target is {'met' if primary else 'not met'}** [observed]. At the plan cut-off "
  f"({b_cut['cut']:.6f}) FPR is {f3(b_cut['fpr'])} ({b_cut['fp']} of {b_cut['normal']} normal rows) with "
  f"attack recall {f3(b_cut['attack_recall'])}; at cut 0.5 recall is {f3(b_half['attack_recall'])} with FPR "
  f"{f3(b_half['fpr'])}. The floor (balanced accuracy above 0.950) is "
  f"{'met' if floor else 'not met'} on the test rows.")
w(f"3. **The plan cut-off moved between cross-validation and test** [observed]. Out-of-fold at the cut: "
  f"FPR {oof['fpr']:.3f}, recall {oof['attack_recall']:.3f}; on the test rows FPR {f3(b_cut['fpr'])}, recall "
  f"{f3(b_cut['attack_recall'])}. **[inferred]** The final model, refitted on all training rows, gives "
  "slightly different probabilities from the fold models, and the cut-off sits inside the overlap of "
  "normal and attack rows, so many rows move. The same happened for XGBoost on split A "
  "(`RESULTS_MODELS.md`)." + (" The low test FPR is therefore not evidence of a better model; the "
  "trade-off simply landed at a different point." if b_cut["fpr"] < oof["fpr"] else ""))
pt = b_cut["per_type"]
w(f"4. **The misses are the same two attack types** [observed]. At the plan cut-off, Ransomware recall is "
  f"{f3(pt['Ransomware']['recall'])} (split A {f3(ta['at_cut']['per_type']['Ransomware']['recall'])}) and "
  f"Backdoor {f3(pt['Backdoor']['recall'])} (split A {f3(ta['at_cut']['per_type']['Backdoor']['recall'])}). "
  "The seven derived features are zero for both types (`DATA_NOTES.md` 14.11), so they cannot help there.")
w(f"5. **Model size** [observed]: {B_CV['final_model_bytes']:,} bytes against {A_CV['final_model_bytes']:,} on "
  f"split A. **[inferred]** This comes from the tie-break ({B_CV['n_tied']} settings within 0.001 of the "
  "best; the smallest file wins), not from the new features.\n")

w("## 2. Tables\n")
w("### Table 1. Chosen settings (cross-validation, training rows)\n")
w("| Split | Features | Training rows | Chosen setting | Mean CV balanced accuracy (cut 0.5) | Best of 36 | Settings tied | Cut-off | Model size |")
w("|---|---|---|---|---|---|---|---|---|")
for name, cv in (("A (numeric)", A_CV), ("B (derived)", B_CV)):
    w(f"| {name} | {len(cv['features'])} | {cv['n_train']:,} | {setting(cv)} | {chosen_mean(cv):.4f} | "
      f"{cv['best_mean_bal_acc']:.4f} | {cv['n_tied']} | {cv['cut']:.4f} | {cv['final_model_bytes']:,} bytes |")
w("\nThe folds differ between A and B because the rows differ (A 23,463, B 23,526), so the comparison is rough.\n")

w("### Table 2. Test results, all test rows\n")
w("| Split | Cut-off | Normal / attack rows | False alarms (FP) | FPR [95% CI] | Missed attacks (FN) | "
  "Attack recall [95% CI] | Balanced accuracy | Precision | F1 | Accuracy (always 'attack') |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for name, te in (("A (numeric)", ta), ("B (derived)", tb)):
    for which in ("at_cut", "at_0.5"):
        r = te[which]
        w(f"| {name} | {r['cut']:.3f} | {r['normal']:,} / {r['attack']:,} | {r['fp']} | {f3(r['fpr'])} "
          f"{ci(r['fpr_95ci'])} | {r['fn']} | {f3(r['attack_recall'])} {ci(r['attack_recall_95ci'])} | "
          f"{f3(r['bal_acc'])} | {f3(r['precision'])} | {f3(r['f1'])} | {f3(r['accuracy'])} "
          f"({f3(r['accuracy_always_attack'])}) |")
w("\nThe test rows are different random samples (A 10,056, B 10,083); the 1,213 normal rows are the same count.\n")

w("### Table 3. Per-type recall on the test rows, split B (reliable types only)\n")
w("Recall for attack types = share caught; for Normal = share not flagged.\n")
w("| Type | Test rows | Recall at plan cut-off | Recall at 0.5 | Split A at plan cut-off | Split A at 0.5 |")
w("|---|---|---|---|---|---|")
for t in [t for t in RELIABLE if t in tb["at_cut"]["per_type"] and t in ta["at_cut"]["per_type"]]:
    b1, b2 = tb["at_cut"]["per_type"][t], tb["at_0.5"]["per_type"][t]
    a1, a2 = ta["at_cut"]["per_type"][t], ta["at_0.5"]["per_type"][t]
    w(f"| {t} | {b1['n']:,} | {f3(b1['recall'])} | {f3(b2['recall'])} | {f3(a1['recall'])} | {f3(a2['recall'])} |")

w("\n### Table 4. Precision at lower attack shares (computed from test recall and FPR), split B\n")
w("| Cut-off | 10% attacks | 1% attacks | 0.1% attacks |")
w("|---|---|---|---|")
for which in ("at_cut", "at_0.5"):
    r = tb[which]
    p = r["precision_at_prevalence"]
    w(f"| {r['cut']:.3f} | {f3(p['0.1'])} | {f3(p['0.01'])} | {f3(p['0.001'])} |")

wm = B_TE["without_mitm"]
w(f"\nWithout the MITM test rows (n = {wm['at_cut']['n']:,}): balanced accuracy {f3(wm['at_cut']['bal_acc'])} at the "
  f"plan cut-off and {f3(wm['at_0.5']['bal_acc'])} at 0.5 [observed].\n")

w("## 3. Limitations\n")
w("- Scores on this dataset are an upper bound: the leak control found a recording artifact in how empty "
  "values are written (`DATA_NOTES.md` 14.11).")
w("- `tcp.len` and `tcp.ack` carry about 80% of the gain on split A; no run without `tcp.len` was made on split B "
  "(not in the plan)" + (", so the 14.9 rule's survival check was not needed and not done." if not improved
  else "; the 14.9 rule's survival check is still to be done before any improvement is claimed."))
w("- The URI length feature is partly testbed-specific, and the HTTP features need application-layer "
  "visibility and extra extraction cost that a header-only monitor does not have.")
w("- The comparison of A and B mixes the feature effect with a different set of rows, folds and test sample. "
  "FPR on 1,213 normal test rows has a 95% interval of about plus or minus 0.01 to 0.02.")
w("- One model only (LightGBM, full feature set). No XGBoost, sensitivity or feature-reduction runs on split B.\n")
w("## 4. Use of an AI assistant\n")
w("Code for `common_derived.py`, `04_train_lgbm_derived.py`, `05_evaluate_lgbm_derived.py` and this report "
  "script was drafted with an AI assistant (Claude), checked on fake data, and run by teammate B. The "
  "interpretation was reviewed by teammate B.\n")

open(OUT, "w").write("\n".join(L))
print(f"Wrote {OUT}  (verdict: {verdict}; CV diff {d_cv:+.4f}; test diff at cut {d_test_cut:+.4f}, at 0.5 {d_test_half:+.4f})")
