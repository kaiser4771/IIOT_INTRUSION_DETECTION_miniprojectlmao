"""common_derived.py - shared helpers for the split B ("derived", 32 features) model scripts.

Not run directly. Scripts in src/scripts/ import it:   import common_derived as cd
Plan: PLAN_MODELS_DERIVED.md. The rules are those of PLAN_MODELS.md sections 2 to 9.

Only the loading is new. Every other helper is taken unchanged from common_numeric.py
(which is not edited), so split A and split B use identical search, cut-off and metric code.
"""
import numpy as np

import common_numeric as cn
import derived_features as dfeat

# ---- generic helpers and constants, re-used unchanged from common_numeric.py ----
SEED, LABEL, TYPE = cn.SEED, cn.LABEL, cn.TYPE
refuse_if_exists = cn.refuse_if_exists
make_folds = cn.make_folds
model_bytes = cn.model_bytes
cross_validate = cn.cross_validate
search = cn.search
choose_cut = cn.choose_cut
oof_metrics = cn.oof_metrics
wilson = cn.wilson
test_metrics = cn.test_metrics
print_test = cn.print_test

# ---- split B sizes (results/split_derived.json, results/split_summary_derived.txt) ----
N_FEATURES = 32
N_TRAIN, N_TEST = 23526, 10083
N_TRAIN_NORMAL, N_TEST_NORMAL = 2829, 1213


def load():
    """Return the raw table, the 32-column feature table, train and test row numbers, column names.

    Replaces cn.load(): the features come from derived_features.load_derived(), which already
    checks the columns against kept_columns_derived.json and the sizes against split_derived.json.
    """
    df, X, tr, te, cols = dfeat.load_derived()
    assert len(cols) == N_FEATURES, f"expected {N_FEATURES} features, got {len(cols)}"
    assert len(tr) == N_TRAIN and len(te) == N_TEST, "split B sizes differ"
    assert TYPE not in cols and LABEL not in cols, "label or type is a feature"
    assert int((df[LABEL].iloc[tr] == 0).sum()) == N_TRAIN_NORMAL, "train normal count differs"
    return df, X, tr, te, cols


def rows(df, X, idx):
    """Inputs, labels and attack types for the given row numbers (replaces cn.rows).

    X is the 32-column table from load(); df holds the label and the type, which are never inputs.
    """
    Xi = X.iloc[idx].reset_index(drop=True)
    assert LABEL not in Xi.columns and TYPE not in Xi.columns
    return Xi, df.iloc[idx][LABEL].to_numpy(), df.iloc[idx][TYPE].to_numpy()
