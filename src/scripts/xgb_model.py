"""xgb_model.py - how every XGBoost model in steps 04-07 (xgb) is built (PLAN_MODELS.md section 2).

Not run directly. Imported by the *_xgb_numeric.py scripts.

XGBoost has no class_weight option, so "balanced" is given as sample weights, computed the
same way scikit-learn's class_weight="balanced" does for LightGBM (each class gets total
weight n / 2). The scripts save the plain XGBClassifier (.model), so loading a saved model
needs only xgboost and joblib, not this file.
"""
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SEED = 42
FIXED = dict(random_state=SEED, n_jobs=1, tree_method="hist", max_bin=255,
             min_child_weight=1, eval_metric="logloss")
GRID = dict(max_depth=[3, 4, 5], n_estimators=[100, 200, 400],
            learning_rate=[0.05, 0.1], balanced=[False, True])


class XGBModel:
    """XGBClassifier plus the plan's balanced-weight switch."""

    def __init__(self, max_depth, n_estimators, learning_rate, balanced):
        self.balanced = balanced
        self.model = XGBClassifier(**FIXED, max_depth=max_depth,
                                   n_estimators=n_estimators, learning_rate=learning_rate)

    def fit(self, X, y):
        w = compute_sample_weight("balanced", y) if self.balanced else None
        self.model.fit(X, y, sample_weight=w)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def make_model(p):
    return XGBModel(**p)
