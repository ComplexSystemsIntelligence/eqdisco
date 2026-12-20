> Log parameters, metrics and equations of search runs. Runs are appended to <directory>/runs.jsonl. With mlflow=True and MLflow installed, the same information is also logged to the active MLflow tracking server.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.mlops.RunTracker.html

# eqdisco.mlops.RunTracker

classeqdisco.mlops.RunTracker(*directory='eqdisco_runs'*, *mlflow=False*, *experiment=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/mlops.html#RunTracker)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Log parameters, metrics and equations of search runs.

Runs are appended to `<directory>/runs.jsonl`. With `mlflow=True` and MLflow installed, the same information is also logged to the active MLflow tracking server.

log(*estimator*, *X*, *y*, *X_test=None*, *y_test=None*, *tags=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/mlops.html#RunTracker.log)

Record a fitted estimator: parameters, equation, train/test metrics, history length.

runs()[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/mlops.html#RunTracker.runs)

All logged runs as a table.
