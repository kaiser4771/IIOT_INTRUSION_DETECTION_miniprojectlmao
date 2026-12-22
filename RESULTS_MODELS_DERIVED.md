# Modelling results: LightGBM on split B ("derived", 32 features)

Teammate B, branch `models-derived`. Plan: `PLAN_MODELS_DERIVED.md` (written before training; option (c) of `DATA_NOTES.md` 14.10 item 3). Every number below is copied by `src/scripts/09_report_lgbm_derived.py` from `results/lgbm_derived_cv.json`, `results/lgbm_derived_test.json` and, for split A, `results/lgbm_numeric_cv.json` and `results/lgbm_numeric_test.json`. The split B model saw the test rows once (opened 2026-12-22T04:35:29+00:00 UTC).

Labels: **[observed]** read directly from a results file; **[inferred]** an explanation not yet checked.

## 1. Summary

1. **Verdict by the plan's rule: no change** [observed]. Mean CV balanced accuracy of the chosen setting: split B 0.9518, split A 0.9505 (difference +0.0012; the rule needs more than +0.01). Test balanced accuracy: 0.914 against 0.922 at each plan cut-off (-0.0084), 0.944 against 0.944 at cut 0.5 (-0.0003). The prediction recorded in the plan (within noise of split A) held. A test change counts only if it exceeds +0.01 at both cut-offs.
2. **The primary target is not met** [observed]. At the plan cut-off (0.662270) FPR is 0.014 (17 of 1213 normal rows) with attack recall 0.842; at cut 0.5 recall is 0.996 with FPR 0.108. The floor (balanced accuracy above 0.950) is not met on the test rows.
3. **The plan cut-off moved between cross-validation and test** [observed]. Out-of-fold at the cut: FPR 0.048, recall 0.895; on the test rows FPR 0.014, recall 0.842. **[inferred]** The final model, refitted on all training rows, gives slightly different probabilities from the fold models, and the cut-off sits inside the overlap of normal and attack rows, so many rows move. The same happened for XGBoost on split A (`RESULTS_MODELS.md`). The low test FPR is therefore not evidence of a better model; the trade-off simply landed at a different point.
4. **The misses are the same two attack types** [observed]. At the plan cut-off, Ransomware recall is 0.305 (split A 0.525) and Backdoor 0.671 (split A 0.762). The seven derived features are zero for both types (`DATA_NOTES.md` 14.11), so they cannot help there.
5. **Model size** [observed]: 95,748 bytes against 179,956 on split A. **[inferred]** This comes from the tie-break (3 settings within 0.001 of the best; the smallest file wins), not from the new features.

## 2. Tables

### Table 1. Chosen settings (cross-validation, training rows)

| Split | Features | Training rows | Chosen setting | Mean CV balanced accuracy (cut 0.5) | Best of 36 | Settings tied | Cut-off | Model size |
|---|---|---|---|---|---|---|---|---|
| A (numeric) | 25 | 23,463 | num_leaves=15, n_estimators=100, learning_rate=0.05, class_weight=balanced | 0.9505 | 0.9513 | 3 | 0.6530 | 179,956 bytes |
| B (derived) | 32 | 23,526 | num_leaves=7, n_estimators=100, learning_rate=0.1, class_weight=balanced | 0.9518 | 0.9519 | 3 | 0.6623 | 95,748 bytes |

The folds differ between A and B because the rows differ (A 23,463, B 23,526), so the comparison is rough.

### Table 2. Test results, all test rows

| Split | Cut-off | Normal / attack rows | False alarms (FP) | FPR [95% CI] | Missed attacks (FN) | Attack recall [95% CI] | Balanced accuracy | Precision | F1 | Accuracy (always 'attack') |
|---|---|---|---|---|---|---|---|---|---|---|
| A (numeric) | 0.653 | 1,213 / 8,843 | 54 | 0.045 [0.034, 0.058] | 980 | 0.889 [0.882, 0.896] | 0.922 | 0.993 | 0.938 | 0.897 (0.879) |
| A (numeric) | 0.500 | 1,213 / 8,843 | 131 | 0.108 [0.092, 0.127] | 27 | 0.997 [0.996, 0.998] | 0.944 | 0.985 | 0.991 | 0.984 (0.879) |
| B (derived) | 0.662 | 1,213 / 8,870 | 17 | 0.014 [0.009, 0.022] | 1403 | 0.842 [0.834, 0.849] | 0.914 | 0.998 | 0.913 | 0.859 (0.880) |
| B (derived) | 0.500 | 1,213 / 8,870 | 131 | 0.108 [0.092, 0.127] | 33 | 0.996 [0.995, 0.997] | 0.944 | 0.985 | 0.991 | 0.984 (0.880) |

The test rows are different random samples (A 10,056, B 10,083); the 1,213 normal rows are the same count.

### Table 3. Per-type recall on the test rows, split B (reliable types only)

Recall for attack types = share caught; for Normal = share not flagged.

| Type | Test rows | Recall at plan cut-off | Recall at 0.5 | Split A at plan cut-off | Split A at 0.5 |
|---|---|---|---|---|---|
| Normal | 1,213 | 0.986 | 0.892 | 0.955 | 0.892 |
| Backdoor | 1,344 | 0.671 | 0.983 | 0.762 | 0.986 |
| DDoS_HTTP | 364 | 0.901 | 0.992 | 0.905 | 0.997 |
| DDoS_TCP | 1,759 | 1.000 | 1.000 | 1.000 | 1.000 |
| DDoS_UDP | 408 | 1.000 | 1.000 | 1.000 | 1.000 |
| Port_Scanning | 1,329 | 0.999 | 0.999 | 1.000 | 1.000 |
| Ransomware | 1,247 | 0.305 | 1.000 | 0.525 | 1.000 |
| SQL_injection | 189 | 1.000 | 1.000 | 1.000 | 1.000 |
| Vulnerability_scanner | 2,108 | 0.989 | 1.000 | 0.990 | 0.999 |

### Table 4. Precision at lower attack shares (computed from test recall and FPR), split B

| Cut-off | 10% attacks | 1% attacks | 0.1% attacks |
|---|---|---|---|
| 0.662 | 0.870 | 0.378 | 0.057 |
| 0.500 | 0.506 | 0.085 | 0.009 |

Without the MITM test rows (n = 10,046): balanced accuracy 0.914 at the plan cut-off and 0.944 at 0.5 [observed].

## 3. Limitations

- Scores on this dataset are an upper bound: the leak control found a recording artifact in how empty values are written (`DATA_NOTES.md` 14.11).
- `tcp.len` and `tcp.ack` carry about 80% of the gain on split A; no run without `tcp.len` was made on split B (not in the plan), so the 14.9 rule's survival check was not needed and not done.
- The URI length feature is partly testbed-specific, and the HTTP features need application-layer visibility and extra extraction cost that a header-only monitor does not have.
- The comparison of A and B mixes the feature effect with a different set of rows, folds and test sample. FPR on 1,213 normal test rows has a 95% interval of about plus or minus 0.01 to 0.02.
- One model only (LightGBM, full feature set). No XGBoost, sensitivity or feature-reduction runs on split B.

## 4. Use of an AI assistant

Code for `common_derived.py`, `04_train_lgbm_derived.py`, `05_evaluate_lgbm_derived.py` and this report script was drafted with an AI assistant (Claude), checked on fake data, and run by teammate B. The interpretation was reviewed by teammate B.
