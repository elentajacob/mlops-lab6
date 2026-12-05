import numpy as np

from src.data import dataset_digest, feature_columns, load_data, split_data
from src.gate import decide_promotion
from src.models import SEARCH_SPACE, build_model, regression_metrics


# ---------- data ----------
def test_red_and_white_combined():
    df = load_data()
    assert len(df) == 1599 + 4898
    assert df["is_red"].sum() == 1599
    assert df.isnull().sum().sum() == 0
    assert feature_columns(df)[-1] == "is_red" and "quality" not in feature_columns(df)


def test_split_sizes_no_overlap():
    (X_train, _), (X_val, _), (X_test, _) = split_data(load_data())
    assert len(X_train) + len(X_val) + len(X_test) == 6497
    assert not set(X_train.index) & set(X_test.index)
    assert not set(X_val.index) & set(X_test.index)


def test_digest_is_stable_and_sensitive():
    df = load_data()
    assert dataset_digest(df) == dataset_digest(load_data())
    changed = df.copy()
    changed.loc[0, "alcohol"] += 0.1
    assert dataset_digest(changed) != dataset_digest(df)


# ---------- models ----------
def test_every_family_trains():
    (X_train, y_train), (X_val, y_val), _ = split_data(load_data())
    for family, configs in SEARCH_SPACE.items():
        params = dict(configs[0])
        if "n_estimators" in params:
            params["n_estimators"] = 20  # keep the test fast
        if "max_iter" in params:
            params["max_iter"] = 50
        model = build_model(family, params).fit(X_train, y_train)
        assert regression_metrics(y_val, model.predict(X_val))["r2"] > 0.2, family


def test_metrics_perfect_prediction():
    y = np.array([5, 6, 7])
    m = regression_metrics(y, y.astype(float))
    assert m["rmse"] == 0 and m["r2"] == 1 and m["rounded_accuracy"] == 1


# ---------- promotion gate ----------
CHAMP = {"rmse": 0.60, "mae": 0.45, "r2": 0.50}


def test_first_model_needs_only_the_floor():
    assert decide_promotion({"rmse": 0.7, "mae": 0.5, "r2": 0.3}, None)["promote"]
    assert not decide_promotion({"rmse": 0.9, "mae": 0.7, "r2": 0.1}, None)["promote"]


def test_better_on_everything_promotes():
    assert decide_promotion({"rmse": 0.58, "mae": 0.44, "r2": 0.53}, CHAMP)["promote"]


def test_better_r2_but_worse_mae_is_rejected():
    """The Lab 4 lesson: winning on one metric must not hide losing on another."""
    decision = decide_promotion({"rmse": 0.59, "mae": 0.50, "r2": 0.52}, CHAMP)
    assert not decision["promote"]
    assert any(r.startswith("FAIL: MAE") for r in decision["reasons"])


def test_small_differences_within_tolerance_pass():
    assert decide_promotion({"rmse": 0.605, "mae": 0.454, "r2": 0.495}, CHAMP)["promote"]
