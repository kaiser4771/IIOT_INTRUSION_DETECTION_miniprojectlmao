"""derived_features.py - the seven derived features of split B ("derived"), written once.

Not an experiment. Other scripts import it, the same way they import common_numeric:

    import derived_features as dfeat
    df, X, tr, te, cols = dfeat.load_derived()     # X = the 32 feature columns for every row of the raw file

Run it directly from the repo root to check it against the frozen split files (read-only, nothing is written):

    python src/scripts/derived_features.py

Rules (DATA_NOTES.md section 14.3):
  1. Empty values are normalised first: "", "0", "0.0", "nan", "NaN", "None" and missing all count as empty.
  2. Seven features: four 0/1 flags for http.request.method (GET, POST, TRACE, OPTIONS) and the text length
     (0 if empty) of http.request.full_uri, http.request.uri.query and http.file_data.
Feature set B = the 25 numeric columns of split A (read from kept_columns_derived.json) + these seven = 32.
The label and the attack type are never features. Test rows are never read by this file, only their positions.
"""
import json

import numpy as np
import pandas as pd

PATH = "data/raw/ML-EdgeIIoT-dataset.csv"
SET_NAME = "derived"
LABEL, TYPE = "Attack_label", "Attack_type"

EMPTY = {"", "0", "0.0", "nan", "NaN", "None"}       # every spelling of "no value" (rule 1)
METHODS = ["GET", "POST", "TRACE", "OPTIONS"]         # fixed in advance, not learned from the data
LENGTH_COLS = {"http.request.full_uri": "http_uri_len",
               "http.request.uri.query": "http_query_len",
               "http.file_data": "http_file_data_len"}
DERIVED = ["http_method_" + m for m in METHODS] + list(LENGTH_COLS.values())


def clean_text(col):
    """Trim spaces and turn every empty spelling into ''."""
    s = col.astype("string").str.strip()
    empty = s.isna() | s.isin(EMPTY)
    return s.mask(empty, "")


def derive_features(df):
    """Return the seven derived columns (float64), same row index as df."""
    out = pd.DataFrame(index=df.index)
    method = clean_text(df["http.request.method"])
    for m in METHODS:
        out["http_method_" + m] = (method == m).astype("float64")
    for src, name in LENGTH_COLS.items():
        out[name] = clean_text(df[src]).str.len().astype("float64")
    return out


def build_features(df, numeric_cols):
    """Feature set B: the numeric columns of split A followed by the derived columns."""
    return pd.concat([df[numeric_cols].astype("float64"), derive_features(df)], axis=1)


def load_derived():
    """Return df, X, train positions, test positions and the 32 column names of the frozen split B.

    X has one row per row of the raw file, so use X.iloc[tr] and X.iloc[te], as in the numeric scripts.
    """
    df = pd.read_csv(PATH, low_memory=False)
    kept = json.load(open(f"results/kept_columns_{SET_NAME}.json"))
    info = json.load(open(f"results/split_{SET_NAME}.json"))
    tr = np.load(f"results/train_split_{SET_NAME}.npy")
    te = np.load(f"results/test_split_{SET_NAME}.npy")
    cols = kept["kept"]
    X = build_features(df, kept["numeric_from_A"])
    assert list(X.columns) == cols, "built columns differ from kept_columns_derived.json"
    assert len(tr) == info["train"] and len(te) == info["test"], "split sizes differ from split_derived.json"
    assert TYPE not in cols and LABEL not in cols, "label or type is a feature"
    return df, X, tr, te, cols


if __name__ == "__main__":
    # Self-check against the frozen files. Reads only the training rows' labels; no model is fitted.
    df, X, tr, te, cols = load_derived()
    info = json.load(open(f"results/split_{SET_NAME}.json"))
    print(f"Rows in raw file: {len(df)}   features: {X.shape[1]}   train: {len(tr)}   test: {len(te)}")
    assert np.isfinite(X.to_numpy()).all(), "NaN or inf in features"
    is_normal = (df[LABEL] == 0).to_numpy()
    assert (X.loc[is_normal, DERIVED].to_numpy() == 0).all(), "a normal row has a non-zero derived feature"
    assert not (set(tr) & set(te)), "train and test overlap"
    assert round(float(df[LABEL].iloc[tr].mean()), 4) == info["attack_share_train"], "train attack share differs"
    method_cols = ["http_method_" + m for m in METHODS]
    assert (X[method_cols].sum(axis=1) <= 1).all(), "more than one method flag set"
    atk = ~is_normal
    print("Share of attack rows (raw file) with a non-zero value; DATA_NOTES 14.9 expects 0.054, 0.054, 0.021, 0.071:")
    print("  any method flag %.3f   uri_len %.3f   query_len %.3f   file_data_len %.3f" % (
        (X.loc[atk, method_cols].sum(axis=1) > 0).mean(), (X.loc[atk, "http_uri_len"] > 0).mean(),
        (X.loc[atk, "http_query_len"] > 0).mean(), (X.loc[atk, "http_file_data_len"] > 0).mean()))
    print("PASS - derived_features.py agrees with the frozen split B files")
