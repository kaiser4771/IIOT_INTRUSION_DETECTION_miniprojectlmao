# Modelling plan: LightGBM on split B ("derived", 32 features)

Owner: teammate B (branch `models-derived`). Written 2026-12-21, **before any model was trained on split B**. Changes after this date go in the change log at the bottom, with the reason, and are never made silently.

Status labels: **[decided]** agreed in the team; **[pending]** waiting for teammate A.

## 0. Why this run, and the decision [decided]

- Option **(c)** of `DATA_NOTES.md` section 14.10 item 3, decided by A and recorded on 2026-12-20: LightGBM only, the same 36-setting cross-validation search and rules as `PLAN_MODELS.md`, then **one** test use for the full 32-feature model.
- With option (c) the test rows are opened once **whatever the cross-validation result is**.
- No XGBoost, sensitivity or feature-reduction runs on split B unless A and B add them to this plan first.
- This is a change of plan made **after seeing the controls on split B** (`DATA_NOTES.md` 14.11), and is recorded as such.

## 1. Data and rules [decided]

- Frozen split B only: `results/train_split_derived.npy` (23,526 rows: 2,829 normal, 20,697 attack), `results/test_split_derived.npy` (10,083 rows: 1,213 normal, 8,870 attack), the 32 columns in `results/kept_columns_derived.json`, built by `src/scripts/derived_features.py` (`load_derived()`). Never regenerated.
- `Attack_label` and `Attack_type` are never features (assert kept in the loader).
- Tuning and the cut-off use the **training rows only**, through cross-validation.
- The test rows are opened **once**; the evaluation script refuses to overwrite `results/lgbm_derived_test.json`.
- Seed 42 everywhere. Every reported number comes from a saved file in `results/`.

## 2. Model, folds, search, selection and cut-off [decided, unchanged from PLAN_MODELS.md sections 2 to 6]

- LightGBM 4.7.0 with the same fixed settings (`random_state=42, n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1, min_child_samples=20, max_bin=255`).
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 23,526 training rows, by `Attack_label`. These folds differ from split A's because the rows differ.
- The same 36 settings: `num_leaves` 7/15/31, `n_estimators` 100/200/400, `learning_rate` 0.05/0.1, `class_weight` None/"balanced".
- Selection: highest mean CV balanced accuracy at cut 0.5; settings within 0.001 of the best are tied; among ties, smallest saved model file, then fewest trees.
- Cut-off: from the out-of-fold probabilities, the highest attack recall with training FPR at or below 0.05 (ties: highest cut-off); if no cut-off reaches 0.05, say so and use the lowest FPR with attack recall at least 0.99. Freeze it, refit on all training rows, save, evaluate once.
- Shared code: `src/scripts/common_derived.py` imports the generic helpers from `common_numeric.py` (which is not edited) and only replaces the loading.

## 3. Metrics [decided, PLAN_MODELS.md section 9]

At the plan cut-off and at 0.5, with counts: confusion matrix, FPR and normal recall, attack recall, precision, F1, balanced accuracy, accuracy **with the 0.880 always-attack baseline beside it**, 95% Wilson intervals for FPR and recall, precision at 10%, 1% and 0.1% attack prevalence, and per-type recall for the nine reliable types.

## 4. Targets [decided, DATA_NOTES.md section 9]

- Floor: balanced accuracy above 0.950.
- Primary: test FPR at or below 0.05 (at most 60 false alarms among 1,213 normal test rows) with attack recall at least 0.99.
- Stretch: FPR at or below 0.02 (at most 24 false alarms).

## 5. Comparison rule with split A [decided, DATA_NOTES.md 14.9]

- Split B counts as an improvement over split A only if balanced accuracy is higher by **more than 0.01** in cross-validation (split A LightGBM: 0.9505) **and** on the test rows, and the gain survives the leak control and the run without `tcp.len`. Anything smaller is reported as **"no change"**.
- The comparison is rough: split A and B differ in rows, folds and test sample. FPR on 1,213 normal test rows has a 95% interval of about plus or minus 0.01 to 0.02.

## 6. Prediction, recorded before the run [decided]

LightGBM on split B scores within noise of split A (mean CV balanced accuracy about 0.9505), and the primary target stays unmet. Reason: the seven derived features are zero for every normal row and for Backdoor and Ransomware, the two types behind the misses on split A, and the depth-6 tree control showed no change (0.951 with 25 and with 32 features).

## 7. Files

- Scripts: `src/scripts/common_derived.py`, `src/scripts/04_train_lgbm_derived.py`, `src/scripts/05_evaluate_lgbm_derived.py`.
- Results: `results/lgbm_derived_cv.json`, `results/lgbm_derived_oof.npy`, `results/lgbm_derived_test.json`, `results/lgbm_derived_test_proba.npy`.
- Model: `results/models/lgbm_derived_full.joblib`.
- Write-up: `RESULTS_MODELS_DERIVED.md`.

## Change log

- 2026-12-21: Plan written before any training on split B. Option (c) decided by A on 2026-12-20. Loader check passed on B's machine (`python src/scripts/derived_features.py` ended with PASS).
- 2026-12-22: Teammate A approved this plan before training.
- 2026-12-22: Step 04 run on the training rows (results/lgbm_derived_cv.json): chosen setting num_leaves=7, n_estimators=100, learning_rate=0.1, class_weight=balanced; cut 0.662270 frozen and committed before the test rows were opened. No rule was changed.
- 2026-12-22: Step 05 run once on the test rows (results/lgbm_derived_test.json). Verdict by section 5: no change. Write-up in RESULTS_MODELS_DERIVED.md, generated by src/scripts/09_report_lgbm_derived.py.
