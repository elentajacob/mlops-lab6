"""Load the current champion from the registry by alias and predict.

Run from the repository root after the pipeline:
    python -m src.predict
"""
import mlflow
import mlflow.pyfunc
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.data import load_data, split_data
from src.pipeline import MODEL_NAME, TRACKING_URI


def load_champion(model_name=MODEL_NAME, tracking_uri=TRACKING_URI):
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    try:
        version = client.get_model_version_by_alias(model_name, "champion")
    except MlflowException as err:
        raise SystemExit(f"No champion for {model_name} yet. Run: python -m src.pipeline") from err
    return version, mlflow.pyfunc.load_model(f"models:/{model_name}@champion")


def main():
    version, model = load_champion()
    _, _, (X_test, y_test) = split_data(load_data())
    sample = X_test.head(5)
    preds = model.predict(sample)
    print(f"Champion: {MODEL_NAME} version {version.version} (run {version.run_id[:8]})")
    print(f"{'wine':<8}{'type':<7}{'actual':>8}{'predicted':>11}")
    for idx, actual, pred in zip(sample.index, y_test.head(5), preds):
        kind = "red" if sample.loc[idx, "is_red"] == 1 else "white"
        print(f"{idx:<8}{kind:<7}{actual:>8}{pred:>11.2f}")


if __name__ == "__main__":
    main()
