# MLflow Experiment Tracking: Nested Sweeps, Model Registry and a Multi-Metric Promotion Gate

Lab: `Labs/Experiment_Tracking_Labs/Mlflow_Labs/Lab1` from [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Experiment_Tracking_Labs/Mlflow_Labs/Lab1)

The original lab trains one ElasticNet model on red wine data, logs its parameters and metrics to MLflow, and tries to register it. This version keeps the core idea (track experiments and manage models with MLflow) and rebuilds how tracking is used: a hyperparameter sweep logged as nested runs, model selection done by querying MLflow, full lineage on every run, a working model registry with `champion` and `challenger` aliases, and a promotion gate that compares a new model with the current champion on several metrics at once.

## Table of contents

1. [What I changed](#1-what-i-changed)
2. [How the pipeline works](#2-how-the-pipeline-works)
3. [Repository layout](#3-repository-layout)
4. [What you need installed](#4-what-you-need-installed)
5. [Setup and run, step by step](#5-setup-and-run-step-by-step)
6. [What a successful run looks like](#6-what-a-successful-run-looks-like)
7. [Results](#7-results)
8. [Continuous integration](#8-continuous-integration)
9. [Problems found and fixed](#9-problems-found-and-fixed)
10. [Notes and limitations](#10-notes-and-limitations)
11. [Troubleshooting](#11-troubleshooting)
12. [Screenshots](#12-screenshots)

---

## 1. What I changed

### Core concept: experiment tracking and the model registry

| Area | Original lab | This version |
|---|---|---|
| Tracking backend | Default file store (`mlruns/`) | **SQLite** (`mlflow.db`) plus an artifact folder. This is what makes the model registry available locally. |
| Model registry | Registration code sits behind `if tracking store != "file"`. With the default file store that branch never runs, so **no model is ever registered**. | Every final model is registered as a new version of `wine-quality-regressor` |
| Experiment | Everything goes into the default experiment | Named experiment `wine-quality` |
| Runs | One run, one model, fixed hyperparameters | One parent **sweep** run with a **nested child run per candidate**: 8 candidates across ElasticNet, Random Forest and Gradient Boosting, plus a nested **final** run |
| Logged per candidate | Two params, three metrics | Params, validation RMSE / MAE / R2 / rounded accuracy, cross-validated RMSE (mean and spread) and tags for the model family and exact params |
| Model selection | None | Done by **querying MLflow** (`mlflow.search_runs` filtered to this sweep's children, ordered by validation RMSE) |
| Evaluation protocol | Single train/test split with no seed | Train / validation / test with a fixed seed. Candidates compete on validation, the winner is refit on train + validation and scored **once** on test. |
| Lineage | None | Dataset logged as an MLflow input with a digest, our own data fingerprint, git commit and trigger tags, model signature and input example |
| Artifacts | Model only | Model package, residual plot, leaderboard CSV |
| Promotion | None | New version gets the alias **`champion`** if it passes the gate, otherwise **`challenger`**. The decision and reasons are stored as model version tags. |
| Promotion gate | None | **Multi-metric**: the candidate must match the champion on RMSE, MAE **and** R2 (each within a tolerance) and clear an R2 floor. The champion is **re-scored on the same test set** rather than compared through stored numbers. |
| Loading a model | Hard-coded run path (`mlruns/0/a7edd.../artifacts/model/`) | By alias: `models:/wine-quality-regressor@champion` |
| `serving.py` | Unrelated XGBoost-on-Iris demo of pip requirement options | Removed. `src/predict.py` loads the registered champion. |
| Testing | None | 10 tests, including an end-to-end test that runs two sweeps against a temporary MLflow backend and checks nested runs, selection, artifacts, registry versions and aliases |
| CI | None | GitHub Actions runs the tests, a full sweep, a linear-only sweep that should become the challenger, and loads the champion |

### Data, models and statistics

| | Original lab | This version |
|---|---|---|
| Data | Red wine only (1,599), downloaded from a URL at run time | **Red and white wine** (6,497) with an `is_red` feature, stored in the repo so runs work offline and see identical data |
| Models | ElasticNet (alpha 0.5, l1_ratio 0.5) | ElasticNet (4 settings), Random Forest (2), HistGradientBoosting (2) |
| Metrics | RMSE, MAE, R2 on test | Validation RMSE, MAE, R2 and rounded accuracy; 3-fold CV RMSE with spread; test metrics for the final model only |

### The Lab 4 lesson

My previous lab's gate checked two metrics and promoted a model whose log loss was worse. This gate checks every metric. The linear-only demo run shows why that matters: its R2 of 0.268 **passes** the floor of 0.25, so a single-threshold gate would have accepted it, but it **fails** all three comparisons with the champion and is kept as the challenger.

### Engineering

| | Original lab | This version |
|---|---|---|
| Versions | `mlflow`, `scikit-learn`, `numpy`, `ipykernel`, `xgboost`, none pinned | 10 exact pins, including the indirect dependencies `sqlalchemy`, `pyparsing`, `scipy` and `joblib` |
| Commits | | First commit is the original lab, unchanged. Every later commit makes one change. |

---

## 2. How the pipeline works

```mermaid
flowchart LR
    D[Load red + white wine<br/>fixed train/val/test split] --> S[Parent run: sweep]
    S --> C[8 nested candidate runs<br/>scored on validation]
    C --> Q[search_runs: lowest val RMSE]
    Q --> F[Nested final run:<br/>refit on train+val, score on test]
    F --> R[Register new version]
    R --> G{Gate vs re-scored champion}
    G -- passes --> A1[alias: champion]
    G -- fails --> A2[alias: challenger]
```

**The promotion gate.** With no champion yet, a model only needs R2 of at least 0.25. Once a champion exists, the champion is loaded by alias, re-scored on the current test set, and the candidate must satisfy all of:

| Metric | Rule |
|---|---|
| RMSE | at most 2% higher than the champion's |
| MAE | at most 2% higher than the champion's |
| R2 | at most 0.01 lower than the champion's |
| R2 floor | at least 0.25 |

Every check is written into the model version's `gate_reasons` tag as PASS or FAIL, so the registry shows why each version got its alias.

---

## 3. Repository layout

```
data/winequality-red.csv           1,599 red wines (UCI Wine Quality, comma separated)
data/winequality-white.csv         4,898 white wines
data/winequality.names             dataset description
src/__init__.py                    sets joblib's CPU count (avoids a Windows warning)
src/data.py                        loads and combines the data, split, data fingerprint
src/models.py                      search space, model builders, metrics, cross-validation
src/gate.py                        multi-metric promotion rules
src/pipeline.py                    the tracked sweep, selection, registration and aliases
src/predict.py                     loads the champion by alias and predicts
tests/conftest.py                  temporary MLflow backend for tests, small search spaces
tests/test_data_and_gate.py        data, model and gate tests
tests/test_tracking.py             end-to-end MLflow and registry test
.github/workflows/mlflow-ci.yml    CI
requirements.txt                   pinned versions
screenshots/                       evidence from real runs
mlflow.db, mlartifacts/            created when you run the pipeline, not committed
```

---

## 4. What you need installed

| Tool | Version | Get it |
|---|---|---|
| Git | 2.x | https://git-scm.com/downloads |
| Python | 3.10, 3.11 or 3.12 (tested locally on 3.11.6, CI uses 3.12) | https://www.python.org/downloads/ (on Windows, tick "Add python.exe to PATH" during install) |
| A web browser | Any | For the MLflow UI |

No cloud account, Docker or database server is needed. MLflow stores everything in a local SQLite file.

| Package | Version | Why it is pinned |
|---|---|---|
| mlflow | 2.19.0 | Tracking, registry, UI |
| scikit-learn | 1.5.2 | Models and metrics |
| numpy | 2.1.3 | Arrays |
| scipy | 1.14.1 | Used by scikit-learn |
| pandas | 2.2.3 | Data handling |
| matplotlib | 3.9.3 | Residual plot |
| sqlalchemy | 2.0.36 | Used by MLflow's database backend. Unpinned, pip installed 2.1.10, which removed a class MLflow 2.19 imports, and the registry test failed with an ImportError. |
| pyparsing | 3.2.0 | Used by matplotlib. Unpinned, pip installed 3.3.x, which deprecates functions matplotlib 3.9.3 calls (14 warnings). |
| joblib | 1.4.2 | Used by scikit-learn, pinned so it cannot drift |
| pytest | 8.3.3 | Tests |

---

## 5. Setup and run, step by step

Commands are for **Windows Command Prompt**. macOS and Linux differences are noted.

**1. Clone the repository**
```
git clone https://github.com/elentajacob/mlops-lab6.git
cd mlops-lab6
```

**2. Create and activate a virtual environment**
```
python -m venv venv
venv\Scripts\activate
```
macOS or Linux: `python3 -m venv venv` then `source venv/bin/activate`. Your prompt should now start with `(venv)`.

**3. Install the pinned packages** (MLflow is large, allow 2 to 4 minutes)
```
pip install -r requirements.txt
```

**4. Run the tests**
```
python -m pytest tests/ -v
```
Expected: `10 passed`. The tests use their own temporary MLflow backend and do not touch `mlflow.db`.

**5. Run the full sweep**
```
python -m src.pipeline
```
The first run prints some `INFO [alembic...]` lines while MLflow creates its database. Then:
```
Sweep: 8 candidates (parent run ...)
run                 val RMSE   val MAE   val R2   CV RMSE
random_forest-2       0.6621    0.4840   0.4660    0.6457
...
Selected: random_forest {'n_estimators': 200, 'max_depth': None, 'min_samples_leaf': 2}
Test (refit on train+val): RMSE 0.6142  MAE 0.4481  R2 0.4892  rounded accuracy 66.4%

Registered wine-quality-regressor version 1 as 'champion'
  PASS: R2 0.4892 vs floor 0.25
  no champion yet, so only the floor applies
```

**6. Run a linear-only sweep, which should lose to the champion**
```
python -m src.pipeline --families elasticnet
```
Expected ending:
```
Registered wine-quality-regressor version 2 as 'challenger'
  PASS: R2 0.2683 vs floor 0.25
  FAIL: RMSE 0.7351 vs champion 0.6142 (limit 0.6265)
  FAIL: MAE 0.5649 vs champion 0.4481 (limit 0.4571)
  FAIL: R2 0.2683 vs champion 0.4892 (limit 0.4792)
  Champion stays at version 1
```

**7. Load the champion by alias and predict**
```
python -m src.predict
```
Expected: `Champion: wine-quality-regressor version 1 (run ...)` followed by five wines with actual and predicted quality.

**8. Open the MLflow UI**
```
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open http://127.0.0.1:5000. In **Experiments > wine-quality**, click the **+** beside a sweep to see its nested runs. Select candidates and click **Compare** for charts. Open the **final** run's **Artifacts** tab for the model, plot and leaderboard. The **Models** tab shows `wine-quality-regressor` with its `@champion` and `@challenger` versions. Stop the UI with `Ctrl+C`.

**To start over**, delete `mlflow.db` and the `mlartifacts` folder.

---

## 6. What a successful run looks like

- **Tests**: `10 passed`, no warnings.
- **Full sweep**: an 8-row leaderboard, a selected model with test metrics, and version 1 registered as `champion` (screenshot 01).
- **Linear-only sweep**: version 2 registered as `challenger`, with three FAIL lines, and the champion unchanged (screenshot 02).
- **Predict**: loads version 1 by alias and prints predictions (screenshot 03).
- **MLflow UI**: the experiment shows each sweep with its nested runs and the final run linked to the registered version (screenshot 04). Comparing candidates shows their parameters against validation RMSE (screenshot 05). The final run's artifacts contain the model package, residual plot and leaderboard (screenshot 06). The registry shows both versions with their aliases and gate tags (screenshot 07).
- **GitHub Actions**: a green run whose summary shows the 8-candidate sweep promoted to champion and the 4-candidate sweep kept as challenger (screenshots 08 and 09).

---

## 7. Results

**Sweep leaderboard** (validation set, 1,300 wines):

| Candidate | Val RMSE | Val MAE | Val R2 | CV RMSE |
|---|---|---|---|---|
| random_forest-2 (no depth limit) | 0.6621 | 0.4840 | 0.4660 | 0.6457 |
| random_forest-1 (depth 12) | 0.6743 | 0.5033 | 0.4461 | 0.6532 |
| hist_gb-2 | 0.6755 | 0.4937 | 0.4443 | 0.6594 |
| hist_gb-1 | 0.6843 | 0.5125 | 0.4297 | 0.6637 |
| elasticnet-1 | 0.7517 | 0.5797 | 0.3118 | 0.7289 |
| elasticnet-2 | 0.7568 | 0.5837 | 0.3025 | 0.7310 |
| elasticnet-3 | 0.7669 | 0.5938 | 0.2837 | 0.7374 |
| elasticnet-4 | 0.7869 | 0.6127 | 0.2459 | 0.7556 |

**Test set** (1,300 wines never used for selection):

| Model | RMSE | MAE | R2 | Rounded accuracy | Registry |
|---|---|---|---|---|---|
| Random Forest (version 1) | 0.6142 | 0.4481 | 0.4892 | 66.4% | `champion` |
| ElasticNet (version 2) | 0.7351 | 0.5649 | 0.2683 | 53.9% | `challenger` |

The validation ranking agrees with cross-validation: the same order appears in both columns. The results were identical on Windows (local) and Linux (GitHub Actions), because the data is in the repo, the split is seeded and the packages are pinned.

---

## 8. Continuous integration

`.github/workflows/mlflow-ci.yml` runs on pushes to `main` (except changes to Markdown or screenshots), on pull requests and manually. On a fresh `ubuntu-24.04` runner with Python 3.12 it:
1. Installs the pinned packages
2. Runs the 10 tests
3. Runs the full sweep, which registers version 1 as `champion`
4. Runs the linear-only sweep, which registers version 2 as `challenger`
5. Loads the champion by alias and predicts

Each sweep writes its leaderboard, selected model, test metrics and gate decision to the run summary.

---

## 9. Problems found and fixed

| Problem | Where | Fix |
|---|---|---|
| Model registration never runs: guarded by `if store != "file"` while the default store is a file store | Original `linear_regression.py` | SQLite backend; registration always runs |
| Loading uses a hard-coded run folder that exists only on the author's machine | Original `starter.ipynb` | Load by registry alias |
| Data downloaded from a URL at run time; no split seed | Original code | Data in the repo; seeded split |
| Data files in the Lab2 folder use commas, while the Lab1 code read semicolons, so each row became one text value | Found by the first test run | Separator detected automatically (`sep=None`) |
| `ImportError: FallbackAsyncAdaptedQueuePool`: SQLAlchemy 2.1.10 removed a class MLflow 2.19 imports | First test run | Pinned `sqlalchemy==2.0.36` |
| 14 pyparsing deprecation warnings from matplotlib | First test run | Pinned `pyparsing==3.2.0` |
| MLflow warning that integer columns cannot represent missing values | Some feature columns hold only whole numbers; the logged dataset's target is an integer | All features loaded as floats; the dataset record logs the target as float |
| Test compared a registry version number with the text `"1"` while MLflow returned the number `1` (my mistake in the test) | `tests/test_tracking.py` | Compare both as text |
| The tests' small practice sweeps also wrote to the CI run summary | First CI run | Tests clear `GITHUB_STEP_SUMMARY` |

---

## 10. Notes and limitations

- **Predictions are pulled toward the middle.** Quality 3, 4, 8 and 9 wines are rare, so the model rarely learns to predict them. The residual plot shows quality 3 wines predicted around 5 to 6 and the single quality 9 wine around 6.6. Most errors are within one quality point and the residuals are centred on zero.
- **Modest accuracy.** R2 of 0.49 means the measurements explain about half of the variation in a subjective taste score, which is typical for this dataset.
- **Two different dataset IDs.** The runs list shows MLflow's own dataset digest; the `dataset_digest` tag is this project's fingerprint. They are computed differently but both identify the same data.
- **Small search space.** Eight candidates keep the sweep to about a minute. A real project would search more widely, for example with Optuna, while keeping the same tracking structure.
- **Fixed tolerances.** The gate's tolerances are hand-set. With more data, a statistical test on the paired test errors would be a stronger promotion rule.
- **Local backend.** SQLite suits one user. A team would point `MLFLOW_TRACKING_URI` at a shared tracking server; the code does not change.

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the repository root and use `python -m src.pipeline`, `python -m src.predict`, `python -m pytest` |
| `No champion for wine-quality-regressor yet` | Run `python -m src.pipeline` first |
| MLflow UI is empty | Start it from the repository root with `--backend-store-uri sqlite:///mlflow.db`, the same database the pipeline writes |
| Port 5000 is busy | `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001` and open http://127.0.0.1:5001 |
| `ImportError ... FallbackAsyncAdaptedQueuePool` | A newer SQLAlchemy was installed. Run `pip install -r requirements.txt` in a fresh virtual environment. |
| Want a clean slate | Delete `mlflow.db` and `mlartifacts/`, then run the pipeline again |
| `'python' is not recognized` | Reinstall Python with "Add python.exe to PATH" ticked, or use `py` instead of `python` |

---

## 12. Screenshots

| | |
|---|---|
| Full sweep: leaderboard, selection, champion | ![Full sweep](screenshots/01-full-sweep.png) |
| Linear-only sweep kept as challenger | ![Challenger](screenshots/02-challenger.png) |
| Champion loaded by alias | ![Predict](screenshots/03-predict.png) |
| MLflow UI: sweep with nested runs, final run linked to the registry | ![Runs](screenshots/04-ui-runs.png) |
| Comparing the 8 candidates | ![Compare](screenshots/05-ui-compare.png) |
| Final run artifacts: model package and residual plot | ![Artifacts](screenshots/06-ui-artifacts.png) |
| Model registry with champion and challenger aliases | ![Registry](screenshots/07-ui-registry.png) |
| GitHub Actions run | ![CI run](screenshots/08-ci-run.png) |
| CI summary: both sweeps and the gate decision | ![CI summary](screenshots/09-ci-summary.png) |
