"""End-to-end: the sweep, MLflow queries, the registry and aliases, on a temp backend."""
import mlflow
from mlflow.tracking import MlflowClient

from src.pipeline import run_pipeline
from src.predict import load_champion
from tests.conftest import TINY_SPACE, WEAK_SPACE


def test_sweep_registry_and_promotion(tracking):
    # ---- first run: becomes the champion ----
    first = run_pipeline(search_space=TINY_SPACE, cv_folds=2, **tracking)
    assert first["alias"] == "champion"
    assert first["registered_version"] == 1
    assert first["n_candidates"] == 2

    client = MlflowClient()
    exp = mlflow.get_experiment_by_name(tracking["experiment"])

    # every candidate is a nested child of the sweep run
    children = mlflow.search_runs(
        [exp.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{first['parent_run_id']}' and tags.stage = 'candidate'")
    assert len(children) == 2
    assert {"metrics.val_rmse", "metrics.cv_rmse_mean", "params.alpha"} <= set(children.columns)

    # the selected model really is the lowest validation RMSE
    best = children.sort_values("metrics.val_rmse").iloc[0]
    assert first["best_family"] == best["tags.family"]

    # the final run logged test metrics, the model and the plot
    final = client.get_run(first["final_run_id"])
    assert "test_rmse" in final.data.metrics
    artifacts = {a.path for a in client.list_artifacts(first["final_run_id"])}
    assert {"model", "plots", "reports"} <= artifacts

    # the parent recorded the data fingerprint and the dataset input
    parent = client.get_run(first["parent_run_id"])
    assert len(parent.data.tags["dataset_digest"]) == 12
    assert parent.inputs.dataset_inputs

    # ---- second run with a deliberately weak model: becomes the challenger ----
    second = run_pipeline(search_space=WEAK_SPACE, cv_folds=2, **tracking)
    assert second["alias"] == "challenger"
    assert second["registered_version"] == 2
    assert second["champion_before"] == 1

    champion = client.get_model_version_by_alias(tracking["model_name"], "champion")
    challenger = client.get_model_version_by_alias(tracking["model_name"], "challenger")
    # MLflow may return version numbers as int or str, so compare as strings
    assert str(champion.version) == "1" and str(challenger.version) == "2"
    assert challenger.tags["gate_decision"] == "challenger"
    assert "FAIL" in challenger.tags["gate_reasons"]

    # ---- loading by alias returns version 1 and predicts ----
    version, model = load_champion(tracking["model_name"], tracking["tracking_uri"])
    assert str(version.version) == "1"
    from src.data import load_data, split_data
    _, _, (X_test, _) = split_data(load_data())
    assert model.predict(X_test.head(4)).shape == (4,)
