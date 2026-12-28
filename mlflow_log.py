"""Writes each training run to MLflow: which model, which data, which settings, which result."""
import hashlib
import os

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"      # send no usage data, must come before the import
import mlflow

from config import MLFLOW_DATABASE, PROJECT

mlflow.set_tracking_uri(MLFLOW_DATABASE)


def data_version(file_name):
    """A short code made from the file content. Other data = other code."""
    with open(file_name, "rb") as file:
        return hashlib.md5(file.read()).hexdigest()[:10]


def log_run(run_name, settings, details, scores, experiment=PROJECT):
    """Saves one run and returns its id."""
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({**settings, **details})
        mlflow.log_metrics({name: float(value) for name, value in scores.items()})
    return run.info.run_id


def add_to_run(run_id, files, scores=None, tags=None):
    """Adds files and results to a run that exists already."""
    with mlflow.start_run(run_id=run_id):
        for file_name in files:
            mlflow.log_artifact(file_name)
        mlflow.log_metrics({name: float(value) for name, value in (scores or {}).items()})
        mlflow.set_tags(tags or {})
