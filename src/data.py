"""Wine Quality data: red and white wines combined, read from files in this repo.

The original lab downloaded only the red wines from a URL at run time. Here both
files are part of the repository, so runs work offline and every run sees the
exact same data (its digest is recorded in MLflow).
"""
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TARGET = "quality"
RANDOM_STATE = 42


def load_data(data_dir=DATA_DIR):
    """Return one DataFrame of 6497 wines with an `is_red` column added."""
    data_dir = Path(data_dir)
    red = pd.read_csv(data_dir / "winequality-red.csv", sep=None, engine="python")
    white = pd.read_csv(data_dir / "winequality-white.csv", sep=None, engine="python")
    red["is_red"] = 1
    white["is_red"] = 0
    df = pd.concat([red, white], ignore_index=True)
    features = [c for c in df.columns if c != TARGET]
    # All features as floats: some columns hold only whole numbers and would be read
    # as integers, which MLflow warns cannot represent missing values at serving time.
    df[features] = df[features].astype("float64")
    # put the target last so feature columns keep a stable order
    return df[features + [TARGET]]


def feature_columns(df):
    return [c for c in df.columns if c != TARGET]


def dataset_digest(df):
    """Short fingerprint of the exact data used, logged with every run."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()[:12]


def split_data(df):
    """Train 60%, validation 20%, test 20%.

    Candidates are compared on validation. The chosen configuration is refit on
    train + validation and scored once on test, so the test set never influences
    which model is picked.
    """
    train_val, test = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
    train, val = train_test_split(train_val, test_size=0.25, random_state=RANDOM_STATE)
    cols = feature_columns(df)
    return (
        (train[cols], train[TARGET]),
        (val[cols], val[TARGET]),
        (test[cols], test[TARGET]),
    )
