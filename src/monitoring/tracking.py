"""Thin MLflow wrapper. Tracking store: sqlite file mlflow.db in the repo root
(artifacts in mlruns/). Disable with DPT_MLFLOW=0 (e.g. in CI).

Browse:  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
from __future__ import annotations

import os
import warnings

from src.utils import ROOT

ENABLED = os.environ.get("DPT_MLFLOW", "1") != "0"


def _mlflow():
    import mlflow

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    return mlflow


def log_run(experiment: str, run_name: str, params: dict, metrics: dict, artifacts: list | None = None,
            tags: dict | None = None):
    if not ENABLED:
        return None
    try:
        mlflow = _mlflow()
        exp = mlflow.get_experiment_by_name(experiment)
        if exp is None:
            mlflow.create_experiment(experiment, artifact_location=(ROOT / "mlruns" / experiment).as_uri())
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
            for k, v in (tags or {}).items():
                mlflow.set_tag(k, v)
            for a in artifacts or []:
                mlflow.log_artifact(str(a))
            return run.info.run_id
    except Exception as e:  # tracking must never break an experiment
        warnings.warn(f"MLflow logging skipped: {e}")
        return None
