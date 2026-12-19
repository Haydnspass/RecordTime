"""Optional experiment tracking for ``transcribe train``: MLflow or Weights & Biases.

Neither library is a dependency: install the one you use (``uv pip install mlflow`` or
``wandb``). Both read their server and credentials from the usual environment
variables (``MLFLOW_TRACKING_URI``, ``WANDB_API_KEY``), never from the command line.
"""

from __future__ import annotations

import importlib
from typing import Any, Protocol


class Tracker(Protocol):
    """Where training metrics go."""

    def log(self, metrics: dict[str, float], step: int) -> None:
        """Record ``metrics`` at ``step``."""
        ...

    def close(self) -> None:
        """Finish the run."""
        ...


class _MLflow:
    def __init__(self, run_name: str, params: dict[str, Any]) -> None:
        self.mlflow = importlib.import_module("mlflow")
        self.mlflow.set_experiment("recordtime-transcriber")
        self.mlflow.start_run(run_name=run_name)
        self.mlflow.log_params(params)

    def log(self, metrics: dict[str, float], step: int) -> None:
        self.mlflow.log_metrics(metrics, step=step)

    def close(self) -> None:
        self.mlflow.end_run()


class _Wandb:
    def __init__(self, run_name: str, params: dict[str, Any]) -> None:
        wandb = importlib.import_module("wandb")
        # the run name doubles as id, so a resumed run continues the same W&B run
        self.run = wandb.init(
            project="recordtime-transcriber",
            name=run_name,
            id=run_name,
            resume="allow",
            config=params,
        )

    def log(self, metrics: dict[str, float], step: int) -> None:
        self.run.log(metrics, step=step)

    def close(self) -> None:
        self.run.finish()


def make_tracker(kind: str, run_name: str, params: dict[str, Any]) -> Tracker | None:
    """``none``, ``mlflow`` or ``wandb``."""
    if kind == "none":
        return None
    if kind == "mlflow":
        return _MLflow(run_name, params)
    if kind == "wandb":
        return _Wandb(run_name, params)
    msg = f"unknown tracker {kind!r}: use none, mlflow or wandb"
    raise ValueError(msg)
