import pytest

# A small search space so the end-to-end tests run in seconds
TINY_SPACE = {
    "elasticnet": [{"alpha": 0.01, "l1_ratio": 0.5}],
    "hist_gb": [{"learning_rate": 0.1, "max_depth": 4, "max_iter": 60}],
}
# A deliberately bad model: heavy regularization flattens predictions toward the mean
WEAK_SPACE = {"elasticnet": [{"alpha": 1.0, "l1_ratio": 1.0}]}


@pytest.fixture(autouse=True)
def no_github_summary(monkeypatch):
    """Keep the tests' small sweeps out of the CI run summary; only real runs belong there."""
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


@pytest.fixture
def tracking(tmp_path):
    """Isolated MLflow backend (SQLite) and artifact folder for one test."""
    db = (tmp_path / "mlflow.db").as_posix()
    return {
        "tracking_uri": f"sqlite:///{db}",
        "artifact_root": (tmp_path / "artifacts").as_uri(),
        "experiment": "test-experiment",
        "model_name": "test-model",
    }
