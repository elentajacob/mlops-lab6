"""Model families, the search space, and metrics. No MLflow code here."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# Every entry becomes one nested MLflow run in the sweep
SEARCH_SPACE = {
    "elasticnet": [
        {"alpha": alpha, "l1_ratio": l1}
        for alpha in (0.01, 0.1)
        for l1 in (0.2, 0.8)
    ],
    "random_forest": [
        {"n_estimators": 200, "max_depth": depth, "min_samples_leaf": 2}
        for depth in (12, None)
    ],
    "hist_gb": [
        {"learning_rate": 0.05, "max_depth": 6, "max_iter": 400},
        {"learning_rate": 0.1, "max_depth": None, "max_iter": 300},
    ],
}


def build_model(family, params):
    if family == "elasticnet":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", ElasticNet(max_iter=10000, random_state=RANDOM_STATE, **params)),
        ])
    if family == "random_forest":
        return RandomForestRegressor(n_jobs=-1, random_state=RANDOM_STATE, **params)
    if family == "hist_gb":
        return HistGradientBoostingRegressor(random_state=RANDOM_STATE, **params)
    raise ValueError(f"Unknown model family: {family}")


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        # quality is a whole number: how often does the rounded prediction hit it exactly?
        "rounded_accuracy": float(np.mean(np.rint(y_pred) == y_true)),
    }


def cv_rmse(family, params, X, y, folds=3):
    """Cross-validated RMSE on the training set: mean and spread across folds."""
    cv = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scores = -cross_val_score(build_model(family, params), X, y, cv=cv,
                              scoring="neg_root_mean_squared_error")
    return float(scores.mean()), float(scores.std())
