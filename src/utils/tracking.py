"""
Thin wrapper around MLflow so the rest of the code stays clean.

LEARN: MLflow records every training run (parameters, metrics, files) so you
can compare experiments later in a web UI:  `mlflow ui`  -> http://127.0.0.1:5000
`contextlib.contextmanager` turns a generator function into a `with` block.
If MLflow isn't installed, everything here silently does nothing.
"""
from contextlib import contextmanager

from src.config import MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI

try:
    import mlflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    HAS_MLFLOW = True
except Exception:  # pragma: no cover
    mlflow = None
    HAS_MLFLOW = False


@contextmanager
def run(name: str):
    if HAS_MLFLOW:
        with mlflow.start_run(run_name=name) as r:
            yield r
    else:
        yield None


def log_params(params: dict) -> None:
    if HAS_MLFLOW:
        mlflow.log_params({k: v for k, v in params.items() if v is not None})


def log_metrics(metrics: dict) -> None:
    if HAS_MLFLOW:
        mlflow.log_metrics(metrics)


def log_artifact(path) -> None:
    if HAS_MLFLOW:
        mlflow.log_artifact(str(path))
