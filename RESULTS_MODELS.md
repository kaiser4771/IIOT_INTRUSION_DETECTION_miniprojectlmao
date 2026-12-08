# Modelling results: LightGBM and XGBoost on split A (numeric only)

Teammate B, branch `models`. Plan: `PLAN_MODELS.md` (written and approved before any test result). Every number below is copied by script from the saved files in `results/` (`*_numeric_cv.json`, `*_numeric_test.json`, `*_numeric_sensitivity.json`, `*_numeric_reduction.json`, `compare_numeric.json`). Each finished model saw the test rows once.

Labels: **[observed]** read directly from a results file; **[inferred]** an explanation not yet checked.

## 1. Summary

1. **The primary target is not met by either model** [observed]. No cut-off gives FPR at or below 0.05 together with attack recall at least 0.99. At the plan cut-off, LightGBM has FPR 0.045 with recall 0.889; at cut 0.5 it has recall 0.997 with FPR 0.108. The floor (balanced accuracy above 0.950) is not met on the test rows either (best 0.947, XGBoost at cut 0.5).
2. **Both boosted models are level with the decision-tree control** [observed]. Mean CV balanced accuracy 0.9505 (LightGBM) and 0.9516 (XGBoost) against 0.950 for the depth-6 tree. The ceiling expected in `DATA_NOTES.md` holds.
3. **The misses are two attack types** [observed]. At the plan cut-off, Ransomware recall is 0.525 (LightGBM) and 0.358 (XGBoost), Backdoor 0.762 and 0.694. DDoS_TCP, DDoS_UDP, Port_Scanning and SQL_injection are 1.000. At cut 0.5 both types are caught (Ransomware 1.000, Backdoor 0.986 to 0.996), so these rows get medium probabilities, in the same range as some normal rows: between 0.5 and the plan cut-off lie 77 of 1,213 normal test rows for LightGBM (131 minus 54) and 100 for XGBoost (124 minus 24). **[inferred]** Ransomware and Backdoor carry real payloads, so in the numeric columns (mainly `tcp.len`) they look like normal traffic.
4. **The plan cut-off is fragile** [observed]. LightGBM's cross-validation estimate held on the test rows (FPR 0.049 to 0.045); XGBoost's did not (0.049 to 0.020, recall 0.901 to 0.857). The XGBoost top-10 model gives exactly the same test results as the full model at cut 0.5 but 35 against 24 false alarms at its plan cut-off (0.656 against 0.655). **[inferred]** The cut-off sits inside the overlap, where small changes in probability move many rows.
5. **LightGBM and XGBoost do not differ as classifiers** [observed]. At cut 0.5 they disagree on 45 of 10,056 test rows (22 against 23; McNemar p = 1). At the plan cut-offs McNemar gives p = 2.4e-40, but only because the models sit at different operating points: LightGBM catches 287 more attacks, XGBoost raises 30 fewer false alarms. XGBoost models are about 24% smaller (138 KB against 180 KB).
6. **Without `tcp.len`, class weighting decides the result** [observed]. Every unweighted setting scores 0.758 to 0.774 (the unweighted tree: 0.763); every class-weighted setting 0.902 to 0.908. With all 25 columns, weighting barely matters. **[inferred]** Weighting acts much like moving the cut-off, so a tuned cut-off might also help unweighted models.
7. **The MITM rows do not distort the models** [observed]. Training without the 78 MITM rows changes test false alarms by at most 5 and missed attacks by at most 44 (out of 8,843), at either cut-off; 36 of 37 (LightGBM) and 37 of 37 (XGBoost) MITM test rows are caught.
8. **Only 10 columns are used** [observed]. LightGBM gives 15 columns zero gain, XGBoost 14 (all eight MQTT columns among them). The top-10 models score the same in cross-validation as the full ones; the LightGBM top-10 model gives identical test results. The benefit is fewer inputs per packet, not a smaller file. `tcp.len` and `tcp.ack` carry about 80% of the gain in both models. **[inferred]** `tcp.flags.ack` (used by LightGBM) and `tcp.flags` (used by XGBoost) carry the same information.

## 2. Tables

### Table 1. Chosen settings (cross-validation, training rows)

| Model | Chosen setting | Mean CV balanced accuracy (cut 0.5) | Best of 36 | Settings tied | Cut-off | Model size |
|---|---|---|---|---|---|---|
| LightGBM | num_leaves=15, n_estimators=100, learning_rate=0.05, class_weight=balanced | 0.9505 | 0.9513 | 3 | 0.6530 | 179,956 bytes |
| XGBoost | max_depth=4, n_estimators=100, learning_rate=0.1, balanced=True | 0.9516 | 0.9523 | 6 | 0.6555 | 137,643 bytes |

### Table 2. Test results, all 10,056 test rows (1,213 normal, 8,843 attack)

| Model | Variant | Cut-off | False alarms (FP) | FPR [95% CI] | Missed attacks (FN) | Attack recall [95% CI] | Balanced accuracy | Precision | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM | Full (25 columns) | 0.653 | 54 | 0.045 [0.034, 0.058] | 980 | 0.889 [0.882, 0.896] | 0.922 | 0.993 | 0.938 | 0.897 |
| LightGBM | Full (25 columns) | 0.500 | 131 | 0.108 [0.092, 0.127] | 27 | 0.997 [0.996, 0.998] | 0.944 | 0.985 | 0.991 | 0.984 |
| LightGBM | Without tcp.len (24) | 0.370 | 47 | 0.039 [0.029, 0.051] | 1409 | 0.841 [0.833, 0.848] | 0.901 | 0.994 | 0.911 | 0.855 |
| LightGBM | Without tcp.len (24) | 0.500 | 29 | 0.024 [0.017, 0.034] | 1494 | 0.831 [0.823, 0.839] | 0.904 | 0.996 | 0.906 | 0.849 |
| LightGBM | Trained without MITM (25) | 0.652 | 53 | 0.044 [0.034, 0.057] | 1024 | 0.884 [0.877, 0.891] | 0.920 | 0.993 | 0.936 | 0.893 |
| LightGBM | Trained without MITM (25) | 0.500 | 131 | 0.108 [0.092, 0.127] | 30 | 0.997 [0.995, 0.998] | 0.944 | 0.985 | 0.991 | 0.984 |
| LightGBM | Top 10 columns | 0.653 | 54 | 0.045 [0.034, 0.058] | 980 | 0.889 [0.882, 0.896] | 0.922 | 0.993 | 0.938 | 0.897 |
| LightGBM | Top 10 columns | 0.500 | 131 | 0.108 [0.092, 0.127] | 27 | 0.997 [0.996, 0.998] | 0.944 | 0.985 | 0.991 | 0.984 |
| XGBoost | Full (25 columns) | 0.655 | 24 | 0.020 [0.013, 0.029] | 1267 | 0.857 [0.849, 0.864] | 0.918 | 0.997 | 0.921 | 0.872 |
| XGBoost | Full (25 columns) | 0.500 | 124 | 0.102 [0.086, 0.121] | 33 | 0.996 [0.995, 0.997] | 0.947 | 0.986 | 0.991 | 0.984 |
| XGBoost | Without tcp.len (24) | 0.397 | 60 | 0.049 [0.039, 0.063] | 1385 | 0.843 [0.836, 0.851] | 0.897 | 0.992 | 0.912 | 0.856 |
| XGBoost | Without tcp.len (24) | 0.500 | 31 | 0.026 [0.018, 0.036] | 1464 | 0.834 [0.827, 0.842] | 0.904 | 0.996 | 0.908 | 0.851 |
| XGBoost | Trained without MITM (25) | 0.657 | 24 | 0.020 [0.013, 0.029] | 1224 | 0.862 [0.854, 0.869] | 0.921 | 0.997 | 0.924 | 0.876 |
| XGBoost | Trained without MITM (25) | 0.500 | 129 | 0.106 [0.090, 0.125] | 27 | 0.997 [0.996, 0.998] | 0.945 | 0.986 | 0.991 | 0.984 |
| XGBoost | Top 10 columns | 0.656 | 35 | 0.029 [0.021, 0.040] | 1217 | 0.862 [0.855, 0.869] | 0.917 | 0.995 | 0.924 | 0.875 |
| XGBoost | Top 10 columns | 0.500 | 124 | 0.102 [0.086, 0.121] | 33 | 0.996 [0.995, 0.997] | 0.947 | 0.986 | 0.991 | 0.984 |

Always answering "attack" scores accuracy 0.879, FPR 1.000, balanced accuracy 0.500.

### Table 3. Full models without the 37 MITM test rows (same predictions)

| Model | Cut-off | FP | FPR | FN | Attack recall | Balanced accuracy |
|---|---|---|---|---|---|---|
| LightGBM | 0.653 | 54 | 0.045 | 979 | 0.889 | 0.922 |
| LightGBM | 0.500 | 131 | 0.108 | 26 | 0.997 | 0.945 |
| XGBoost | 0.655 | 24 | 0.020 | 1267 | 0.856 | 0.918 |
| XGBoost | 0.500 | 124 | 0.102 | 33 | 0.996 | 0.947 |

### Table 4. Recall per type, full models, test rows (nine reliable types only)

| Type | Test rows | LightGBM plan cut | LightGBM cut 0.5 | XGBoost plan cut | XGBoost cut 0.5 |
|---|---|---|---|---|---|
| Backdoor | 1332 | 0.762 | 0.986 | 0.694 | 0.996 |
| DDoS_HTTP | 359 | 0.905 | 0.997 | 0.947 | 0.950 |
| DDoS_TCP | 1757 | 1.000 | 1.000 | 1.000 | 1.000 |
| DDoS_UDP | 405 | 1.000 | 1.000 | 1.000 | 1.000 |
| Normal | 1213 | 0.955 | 0.892 | 0.980 | 0.898 |
| Port_Scanning | 1324 | 1.000 | 1.000 | 1.000 | 1.000 |
| Ransomware | 1247 | 0.525 | 1.000 | 0.358 | 1.000 |
| SQL_injection | 183 | 1.000 | 1.000 | 1.000 | 1.000 |
| Vulnerability_scanner | 2104 | 0.990 | 0.999 | 0.987 | 0.999 |

(For Normal, the value is the share of normal rows NOT flagged, i.e. 1 - FPR.)

### Table 5. Share of alarms that would be real at lower attack rates (from test recall and FPR)

| Model | Cut-off | 10% attacks | 1% attacks | 0.1% attacks |
|---|---|---|---|---|
| LightGBM | 0.653 | 0.689 | 0.168 | 0.020 |
| LightGBM | 0.500 | 0.506 | 0.085 | 0.009 |
| XGBoost | 0.655 | 0.828 | 0.304 | 0.042 |
| XGBoost | 0.500 | 0.520 | 0.090 | 0.010 |

### Table 6. Without tcp.len: effect of class weighting (mean CV balanced accuracy at cut 0.5, range over the 18 settings in each group)

| Model | Columns | Unweighted | Class-weighted |
|---|---|---|---|
| LightGBM | All 25 | 0.946 to 0.949 | 0.945 to 0.951 |
| LightGBM | Without tcp.len | 0.758 to 0.774 | 0.902 to 0.906 |
| XGBoost | All 25 | 0.942 to 0.949 | 0.947 to 0.952 |
| XGBoost | Without tcp.len | 0.760 to 0.773 | 0.905 to 0.908 |

Decision-tree control (teammate A, depth 6, unweighted): 0.950 with all 25 columns, 0.763 without tcp.len.

### Table 7. Importance (share of total gain) of the top 10 columns, full models

| Rank | LightGBM | Share | XGBoost | Share |
|---|---|---|---|---|
| 1 | tcp.len | 0.446 | tcp.len | 0.427 |
| 2 | tcp.ack | 0.366 | tcp.ack | 0.367 |
| 3 | tcp.flags.ack | 0.077 | tcp.flags | 0.120 |
| 4 | tcp.connection.syn | 0.037 | http.content_length | 0.036 |
| 5 | http.content_length | 0.036 | tcp.connection.syn | 0.022 |
| 6 | udp.time_delta | 0.019 | udp.time_delta | 0.021 |
| 7 | tcp.flags | 0.016 | dns.qry.name | 0.004 |
| 8 | dns.qry.name | 0.003 | arp.opcode | 0.001 |
| 9 | http.response | 0.000 | http.response | 0.001 |
| 10 | tcp.connection.fin | 0.000 | tcp.connection.fin | 0.000 |

Columns never used (gain 0): LightGBM 15, XGBoost 14.

LightGBM reduction: top 10: 0.9505; top 15: 0.9505; top 20: 0.9505 (full 25: 0.9505); kept top 10.

XGBoost reduction: top 10: 0.9516; top 15: 0.9516; top 20: 0.9516 (full 25: 0.9516); kept top 10.

### Table 8. LightGBM versus XGBoost (full models, test rows)

| Comparison | Both right | Both wrong | Only LightGBM right | Only XGBoost right | McNemar exact p |
|---|---|---|---|---|---|
| Each at its plan cut-off | 8693 | 962 | 329 | 72 | 2.42e-40 |
| Both at cut 0.5 | 9876 | 135 | 22 | 23 | 1 |

Cross-validation estimate versus test at the plan cut-off:

| Model | Cut-off | CV FPR | Test FPR | CV recall | Test recall |
|---|---|---|---|---|---|
| LightGBM | 0.6530 | 0.049 | 0.045 | 0.902 | 0.889 |
| XGBoost | 0.6555 | 0.049 | 0.020 | 0.901 | 0.857 |

Per-fold CV balanced accuracy, LightGBM minus XGBoost: -0.0015, -0.0012, -0.0002, +0.0008, -0.0034

## 3. Limitations

- Scores are an upper bound: normal rows appear to have been recorded differently from attack rows (`DATA_NOTES.md`), and `tcp.len` may partly reflect the testbed.
- **[open question for A]** `tcp.ack` (relative acknowledgement number, about 37% of the gain) may also be partly a recording artifact; `tcp.ack_raw` was dropped as ID-like.
- FPR is measured on 1,213 normal test rows; its 95% intervals are about plus or minus 0.01, which covers the 0.05 target line for LightGBM.
- Per-type results are given only for the nine types with at least 100 test rows. MITM (37 test rows) is unreliable by itself.
- The decision-tree control was capped at depth 6 and unweighted, so the comparison with it in item 6 is between different settings.
- Formal speed and memory measurements are teammate C's work; training times here are single wall-clock readings.

## 4. For teammate C

| Use | LightGBM | XGBoost |
|---|---|---|
| Reduced model (recommended) | `results/models/lgbm_numeric_top10.joblib` | `results/models/xgb_numeric_top10.joblib` |
| Its 10 columns and cut-off | `results/lgbm_numeric_features_10.json` | `results/xgb_numeric_features_10.json` |
| Full 25-column model | `results/models/lgbm_numeric_full.joblib` (cut-off in `lgbm_numeric_cv.json`) | `results/models/xgb_numeric_full.joblib` (cut-off in `xgb_numeric_cv.json`) |
| Test probabilities | `results/lgbm_numeric_test_proba.npy` | `results/xgb_numeric_test_proba.npy` |

Load with `joblib.load(...)`; both are plain scikit-learn-style classifiers (`LGBMClassifier`, `XGBClassifier`). Pass the columns in the order listed in the features file; predict "attack" when `predict_proba(X)[:, 1] >= cut`. Worth checking with SHAP: why Ransomware and Backdoor rows get medium probabilities, and how much `tcp.ack` contributes.

## 5. How this was produced

Scripts `src/scripts/04` to `08` (`*_lgbm_numeric.py`, `*_xgb_numeric.py`, `08_compare_numeric.py`), shared rules in `common_numeric.py` and `xgb_model.py`. Python 3.14.10 on Kali Linux with the pinned packages; the split reproduced byte for byte. An AI assistant (Claude) helped write and test the code on synthetic data and drafted this summary; all numbers come from the scripts run on the real data. This needs to be disclosed in the report, and an AI's review is not a substitute for peer or supervisor review.
