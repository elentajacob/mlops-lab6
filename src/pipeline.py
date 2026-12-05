"""Sweep, select, register and promote, all tracked in MLflow.

Run from the repository root:
    python -m src.pipeline                       full sweep (all model families)
    python -m src.pipeline --families elasticnet  only the linear models

Then browse the results:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import argparse
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.data  # noqa: E402
import mlflow.pyfunc  # noqa: E402
import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from src.data import dataset_digest, load_data, split_data  # noqa: E402
from src.gate import DEFAULT_TOLERANCES, decide_promotion  # noqa: E402
from src.models import SEARCH_SPACE, build_model, cv_rmse, regression_metrics  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}")
ARTIFACT_ROOT = os.getenv("MLFLOW_ARTIFACT_ROOT", (REPO_ROOT / "mlartifacts").as_uri())
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "wine-quality")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "wine-quality-regressor")


def setup_tracking(tracking_uri=TRACKING_URI, experiment=EXPERIMENT, artifact_root=ARTIFACT_ROOT):
    """A SQLite backend is what makes the model registry work locally.

    The original lab used the default file store, where the registry is not
    available, so its registration code never ran.
    """
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=artifact_root)
    return mlflow.set_experiment(experiment)


def git_commit():
    sha = os.getenv("GITHUB_SHA")
    if sha:
        return sha[:7]
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, cwd=REPO_ROOT, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def residual_plot(y_true, y_pred, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(y_true, y_pred, alpha=0.3, s=10)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lims, lims, "k--", linewidth=1)
    axes[0].set(xlabel="Actual quality", ylabel="Predicted quality", title="Predicted vs actual (test)")
    axes[1].hist(y_true - y_pred, bins=40)
    axes[1].set(xlabel="Residual (actual - predicted)", ylabel="Count", title="Residuals (test)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def champion_metrics(client, model_name, X_test, y_test):
    """Re-score the current champion on today's test set, or None if there is none.

    Re-scoring (instead of trusting metrics stored when it was trained) means the
    comparison is always on exactly the same data as the candidate.
    """
    try:
        version = client.get_model_version_by_alias(model_name, "champion")
    except MlflowException:
        return None, None
    model = mlflow.pyfunc.load_model(f"models:/{model_name}@champion")
    return version, regression_metrics(y_test, model.predict(X_test))


def run_pipeline(families=None, search_space=None, model_name=MODEL_NAME,
                 tracking_uri=TRACKING_URI, experiment=EXPERIMENT,
                 artifact_root=ARTIFACT_ROOT, tolerances=None, cv_folds=3):
    exp = setup_tracking(tracking_uri, experiment, artifact_root)
    client = MlflowClient()
    space = search_space or SEARCH_SPACE
    if families:
        space = {f: space[f] for f in families}

    df = load_data()
    digest = dataset_digest(df)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(df)
    started = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    with mlflow.start_run(run_name=f"sweep-{started}") as parent:
        parent_id = parent.info.run_id
        mlflow.set_tags({"stage": "sweep", "git_commit": git_commit(), "dataset_digest": digest,
                         "trigger": os.getenv("GITHUB_EVENT_NAME", "local")})
        mlflow.log_input(mlflow.data.from_pandas(df.astype({'quality': 'float64'}), name="wine-quality-red-white", targets="quality"),
                         context="training")
        mlflow.log_params({"families": ",".join(space), "n_candidates": sum(len(v) for v in space.values()),
                           "n_train": len(X_train), "n_val": len(X_val), "n_test": len(X_test),
                           "cv_folds": cv_folds})

        # ---- 1. sweep: one nested run per candidate, scored on validation ----
        for family, configs in space.items():
            for i, params in enumerate(configs, start=1):
                with mlflow.start_run(run_name=f"{family}-{i}", nested=True):
                    mlflow.set_tags({"stage": "candidate", "family": family,
                                     "params_json": json.dumps(params)})
                    mlflow.log_params(params)
                    model = build_model(family, params).fit(X_train, y_train)
                    val = regression_metrics(y_val, model.predict(X_val))
                    mlflow.log_metrics({f"val_{k}": v for k, v in val.items()})
                    cv_mean, cv_std = cv_rmse(family, params, X_train, y_train, folds=cv_folds)
                    mlflow.log_metrics({"cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std})

        # ---- 2. select: ask MLflow for the candidate with the lowest validation RMSE ----
        leaderboard = mlflow.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{parent_id}' and tags.stage = 'candidate'",
            order_by=["metrics.val_rmse ASC"],
        )
        best = leaderboard.iloc[0]
        best_family = best["tags.family"]
        best_params = json.loads(best["tags.params_json"])

        # ---- 3. final model: refit on train + validation, score once on test ----
        X_fit = pd.concat([X_train, X_val])
        y_fit = pd.concat([y_train, y_val])
        with mlflow.start_run(run_name=f"final-{best_family}", nested=True) as final:
            final_id = final.info.run_id
            mlflow.set_tags({"stage": "final", "family": best_family,
                             "selected_from_run": best["run_id"], "params_json": json.dumps(best_params)})
            mlflow.log_params(best_params)
            model = build_model(best_family, best_params).fit(X_fit, y_fit)
            test_pred = model.predict(X_test)
            test = regression_metrics(y_test, test_pred)
            mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
            with tempfile.TemporaryDirectory() as tmp:
                plot_path = Path(tmp) / "residuals.png"
                residual_plot(y_test.to_numpy(), test_pred, plot_path)
                mlflow.log_artifact(str(plot_path), artifact_path="plots")
                leaderboard_path = Path(tmp) / "leaderboard.csv"
                leaderboard[["tags.mlflow.runName", "tags.family", "metrics.val_rmse",
                             "metrics.val_mae", "metrics.val_r2", "metrics.cv_rmse_mean"]].to_csv(
                    leaderboard_path, index=False)
                mlflow.log_artifact(str(leaderboard_path), artifact_path="reports")
            mlflow.sklearn.log_model(model, artifact_path="model",
                                     signature=infer_signature(X_test, test_pred),
                                     input_example=X_test.head(3))

        # ---- 4. register and decide: champion or challenger ----
        old_version, old = champion_metrics(client, model_name, X_test, y_test)
        new_version = mlflow.register_model(f"runs:/{final_id}/model", model_name)
        decision = decide_promotion(test, old, tolerances)
        alias = "champion" if decision["promote"] else "challenger"
        client.set_registered_model_alias(model_name, alias, new_version.version)
        client.set_model_version_tag(model_name, new_version.version, "gate_decision", alias)
        client.set_model_version_tag(model_name, new_version.version, "gate_reasons",
                                     " | ".join(decision["reasons"]))
        client.set_model_version_tag(model_name, new_version.version, "dataset_digest", digest)
        mlflow.set_tags({"registered_version": new_version.version, "gate_decision": alias})
        mlflow.log_metrics({f"best_test_{k}": v for k, v in test.items()})

    summary = {
        "parent_run_id": parent_id,
        "final_run_id": final_id,
        "n_candidates": len(leaderboard),
        "best_family": best_family,
        "best_params": best_params,
        "test_metrics": test,
        "champion_before": int(old_version.version) if old_version else None,
        "champion_before_metrics": old,
        "registered_version": int(new_version.version),
        "alias": alias,
        "decision": decision,
        "leaderboard": leaderboard,
    }
    write_github_summary(summary, model_name)
    return summary


def print_summary(s, model_name=MODEL_NAME):
    lb = s["leaderboard"]
    print(f"\nSweep: {s['n_candidates']} candidates (parent run {s['parent_run_id'][:8]})")
    print(f"{'run':<18}{'val RMSE':>10}{'val MAE':>10}{'val R2':>9}{'CV RMSE':>10}")
    for _, r in lb.iterrows():
        print(f"{r['tags.mlflow.runName']:<18}{r['metrics.val_rmse']:>10.4f}{r['metrics.val_mae']:>10.4f}"
              f"{r['metrics.val_r2']:>9.4f}{r['metrics.cv_rmse_mean']:>10.4f}")
    t = s["test_metrics"]
    print(f"\nSelected: {s['best_family']} {s['best_params']}")
    print(f"Test (refit on train+val): RMSE {t['rmse']:.4f}  MAE {t['mae']:.4f}  "
          f"R2 {t['r2']:.4f}  rounded accuracy {t['rounded_accuracy']:.1%}")
    print(f"\nRegistered {model_name} version {s['registered_version']} as '{s['alias']}'")
    for reason in s["decision"]["reasons"]:
        print(f"  {reason}")
    if s["alias"] == "challenger":
        print(f"  Champion stays at version {s['champion_before']}")


def write_github_summary(s, model_name):
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if not path:
        return
    t = s["test_metrics"]
    rows = [f"| {r['tags.mlflow.runName']} | {r['metrics.val_rmse']:.4f} | {r['metrics.val_r2']:.4f} |"
            f" {r['metrics.cv_rmse_mean']:.4f} |" for _, r in s["leaderboard"].iterrows()]
    lines = [
        f"## MLflow sweep: {s['n_candidates']} candidates",
        "| Run | Val RMSE | Val R2 | CV RMSE |", "|---|---|---|---|", *rows, "",
        f"**Selected:** {s['best_family']} `{json.dumps(s['best_params'])}`  ",
        f"**Test:** RMSE {t['rmse']:.4f}, MAE {t['mae']:.4f}, R2 {t['r2']:.4f}, "
        f"rounded accuracy {t['rounded_accuracy']:.1%}  ",
        f"**Registry:** {model_name} v{s['registered_version']} -> `{s['alias']}`", "",
        *[f"- {r}" for r in s["decision"]["reasons"]], "",
    ]
    with open(path, "a") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run the tracked sweep and update the registry.")
    parser.add_argument("--families", help="comma-separated subset of: " + ", ".join(SEARCH_SPACE))
    args = parser.parse_args()
    families = args.families.split(",") if args.families else None
    summary = run_pipeline(families=families)
    print_summary(summary)
    print(f"\nTolerances: {DEFAULT_TOLERANCES}")
    print("Browse it: mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
