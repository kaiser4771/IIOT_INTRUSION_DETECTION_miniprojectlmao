# Modelling plan: LightGBM and XGBoost on split A (numeric only)

Owner: teammate B (branch `models`). Written 2026-12-08, **before any model was trained**. Changes after this date go in the change log at the bottom, with the reason, and are never made silently.

Status labels: **[decided]** agreed in the team; **[proposed]** waiting for teammate A.

## 1. Data and rules [decided]

- Frozen split only: `results/train_split_numeric.npy` (23,463 rows), `results/test_split_numeric.npy` (10,056 rows), the 25 columns in `results/kept_columns_numeric.json`. Never regenerated.
- `Attack_type` is never a feature. It is used only for per-type reporting.
- Tuning, threshold choice and feature ranking use the **training rows only**, through cross-validation.
- The test rows are opened **once per finished model** (list in section 8). The evaluation scripts refuse to overwrite an existing test result.
- Seed 42 everywhere. Every reported number comes from a saved file in `results/`.

## 2. Models [decided]

LightGBM first, then XGBoost, compared on equal terms (same folds, same search size, same rules).

Fixed settings for repeatable runs and fair resource tests later:

- LightGBM 4.7.0: `random_state=42, n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1, min_child_samples=20, max_bin=255`.
- XGBoost (`xgboost-cpu` 3.4.1, **[proposed]**, to be added to `requirements.txt` by A): `random_state=42, n_jobs=1, tree_method="hist", max_bin=255, min_child_weight=1, eval_metric="logloss"`.

No early stopping (it would need a separate validation set and adds a choice that can leak).

## 3. Cross-validation [decided]

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training rows, by `Attack_label`. These are the same folds as the controls, so results are directly comparable with the decision-tree baseline (balanced accuracy 0.950, FPR 0.100).

## 4. Search space: 36 settings per model [decided]

| LightGBM | XGBoost | Meaning |
|---|---|---|
| `num_leaves` 7, 15, 31 (`max_depth=-1`) | `max_depth` 3, 4, 5 | Tree size; depth 3/4/5 allows at most 8/16/32 leaves, matching 7/15/31 |
| `n_estimators` 100, 200, 400 | `n_estimators` 100, 200, 400 | Number of trees |
| `learning_rate` 0.05, 0.1 | `learning_rate` 0.05, 0.1 | Step size |
| `class_weight` None, `"balanced"` | sample weights None, balanced | Extra weight on the rarer normal class |

3 × 3 × 2 × 2 = 36 settings × 5 folds = 180 fits per model.

## 5. Selection rule [decided]

1. For each setting, compute mean cross-validated balanced accuracy at the default threshold 0.5.
2. Choose the highest. Settings within 0.001 of the best count as tied. Among tied settings, choose the smallest saved model file, then the fewest trees.

## 6. Threshold rule [decided]

1. For the chosen setting, collect the out-of-fold attack probabilities for all 23,463 training rows (each row scored by the fold model that did not see it).
2. Among all cut-offs whose FPR on the training normal rows (2,829) is **at or below 0.05**, take the one with the highest attack recall. If several are tied, take the highest cut-off.
3. **If no cut-off reaches FPR 0.05**, say so plainly. Report the lowest FPR achievable with attack recall at least 0.99, and use that cut-off.
4. Freeze the cut-off, refit the chosen setting on all training rows, save the model, then evaluate on the test rows once.

Results at the default cut-off 0.5 are reported too.

## 7. Success criteria [decided, from DATA_NOTES.md section 9, row 8]

- Floor: balanced accuracy above 0.950 (the decision-tree baseline).
- Primary: test FPR at or below 0.05 (at most 60 false alarms among 1,213 normal test rows) with attack recall at least 0.99.
- Stretch: FPR at or below 0.02 (at most 24 false alarms).

## 8. Finished models (each opens the test set once)

For each of LightGBM and XGBoost:

| # | Model | Purpose |
|---|---|---|
| 1 | Full: all 25 columns | Main result |
| 2 | Without `tcp.len`: whole pipeline rerun (search, selection, threshold) | Sensitivity: how much rests on one column |
| 3 | Trained without the 78 MITM training rows (setting from model 1, threshold rule rerun) | Sensitivity: MITM rows are recorded differently |
| 4 | Reduced feature set (section 10) | Lightweight model for teammate C |

Model 1 is also reported **with and without the 37 MITM test rows** (same predictions, two subsets; no extra test use).

## 9. Metrics reported [decided]

For every test evaluation, with counts as well as rates:

- Confusion matrix (true/false positives and negatives).
- FPR and normal-class recall, attack recall, precision, F1, balanced accuracy, accuracy **with the 0.879 baseline beside it**.
- 95% Wilson confidence intervals for FPR and attack recall.
- Precision at 10%, 1% and 0.1% attack prevalence, computed from recall and FPR.
- Per-type recall for the nine reliable types only: Normal, Backdoor, DDoS_HTTP, DDoS_TCP, DDoS_UDP, Port_Scanning, Ransomware, SQL_injection, Vulnerability_scanner.

## 10. Feature-reduction rule [decided]

1. Fit the chosen setting on all training rows and rank the columns by **gain** importance.
2. With the same setting (no new search), cross-validate the top 10, 15 and 20 columns.
3. Keep the **smallest set whose mean CV balanced accuracy is within 0.01 of the full 25**. If none qualifies, keep all 25.
4. Rerun the threshold rule on that set, refit, save, evaluate once.

Each model ranks its own columns. Teammate C receives each final model, its column list and its cut-off.

## 11. Comparing LightGBM and XGBoost

- Side-by-side table of every metric in section 9, for models 1 to 4.
- The five per-fold balanced accuracies of each chosen setting, shown in pairs (same folds).
- **[proposed]** McNemar's exact test on the test predictions of the two full models, to check whether their differences are more than chance. With balanced accuracy near the 0.95 ceiling, a large difference is not expected. "No meaningful difference" is a valid finding.
- Training time and model size are recorded; formal speed and memory tests are teammate C's job.

## 12. Files [decided]

- Scripts (notebooks with the same names in `src/notebooks/`):
  - `04_train_lgbm_numeric.py`, `05_evaluate_lgbm_numeric.py`, `06_sensitivity_lgbm_numeric.py`, `07_feature_reduction_lgbm_numeric.py`
  - The same four with `xgb` in place of `lgbm`
  - `08_compare_numeric.py`
- Results: `results/lgbm_numeric_cv.json`, `_test.json`, `_sensitivity.json`, `_reduction.json`; the same for `xgb`; `results/compare_numeric.json`.
- Models: `results/models/<lgbm|xgb>_numeric_<full|no_tcplen|no_mitm|top<k>>.joblib`, plus `results/<lgbm|xgb>_numeric_features_<k>.json` and the chosen cut-offs in the results files.

## Change log

- 2026-12-08: Plan written before any training. XGBoost added as a second model at B's request; LightGBM done first.
- 2026-12-08: Teammate A approved this plan before the test set was opened.
- 2026-12-08: LightGBM full model evaluated on the test rows once (results/lgbm_numeric_test.json). No rule was changed after seeing results.
- 2026-12-08: LightGBM sensitivity runs evaluated on the test rows once (results/lgbm_numeric_sensitivity.json). Shared helpers moved to src/scripts/common_numeric.py; checked to reproduce steps 04 and 05 exactly.
- 2026-12-08: LightGBM feature reduction: top 10 kept (CV 0.9505, equal to full 25); evaluated on the test rows once (results/lgbm_numeric_reduction.json).
- 2026-12-08: XGBoost steps 04-07 run with the same rules (src/scripts/xgb_model.py); each test evaluation opened once (results/xgb_numeric_*.json).
- 2026-12-08: Comparison done (results/compare_numeric.json): no meaningful difference between LightGBM and XGBoost at cut 0.5 (McNemar p = 1); at the plan cut-offs they sit at different operating points.
