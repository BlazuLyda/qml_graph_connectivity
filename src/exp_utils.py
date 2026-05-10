"""
Library for orchestrating training experiments. Designed for use from a Jupyter notebook.

A typical workflow:
    from data import load_dataset_split
    from experiments import run_experiment, save_result, load_result

    train_data, test_data, _ = load_dataset_split("datasets/n4_dense")
    config = TrainingConfig(...)
    result = run_experiment(config, train_data, test_data, save_to="results/")
    plot_training_curves(result)
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
import hashlib
import json
from typing import TypedDict
import numpy as np

from data_types import Dataset
from training import TrainingConfig, TrainingResult, train
from data import _graph_to_dict, _dict_to_graph
from circuit import AnsatzType, ReuploadingType


@dataclass
class ExperimentResult:
    """A single training run, fully self-describing for reproducibility."""
    experiment_id: str
    timestamp: str                  # ISO 8601
    config: TrainingConfig
    train_data: Dataset             # echoed back for traceability
    test_data: Dataset | None
    training_result: TrainingResult


def _config_hash(config: TrainingConfig) -> str:
    """Short hash of the config — used for unique IDs."""
    config_dict = _config_to_dict(config)
    h = hashlib.sha256(json.dumps(config_dict, sort_keys=True).encode())
    return h.hexdigest()[:8]


def _make_experiment_id(config: TrainingConfig, dataset_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{timestamp}_{dataset_name}_{_config_hash(config)}"


def run_experiment(
    config: TrainingConfig,
    train_data: Dataset,
    test_data: Dataset | None = None,
    save_dir: str | Path | None = None,
    show_progress: bool = True,
    verbose: bool = True,
) -> ExperimentResult:
    """Train a model with the given config on the given data.

    If save_dir is provided, the result is written to
    save_dir/{experiment_id}.json. Returns the result either way.
    """
    experiment_id = _make_experiment_id(config, train_data.name)
    timestamp = datetime.now().isoformat(timespec="seconds")

    if verbose:
        print(f"[{experiment_id}] Training on {train_data.name} "
              f"({len(train_data.graphs)} graphs), {config.n_epochs} epochs...")

    training_result = train(config, train_data, test_data, show_progress=show_progress)

    result = ExperimentResult(
        experiment_id=experiment_id,
        timestamp=timestamp,
        config=config,
        train_data=train_data,
        test_data=test_data,
        training_result=training_result,
    )

    if verbose:
        final_train_acc = training_result.train_accuracy_history[-1]
        final_test_acc = (training_result.test_accuracy_history[-1] if test_data is not None else None)
        msg = f"[{experiment_id}] Done. Final loss = {training_result.loss_history[-1]:.4f}, "
        msg += f"train acc = {final_train_acc:.3f}"
        if final_test_acc is not None:
            msg += f", test acc = {final_test_acc:.3f}"
        print(msg)

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_result(result, save_dir / f"{experiment_id}.json")
        if verbose:
            print(f"[{experiment_id}] Saved to {save_dir / f'{experiment_id}.json'}")

    return result


# --- Serialization ---

def _config_to_dict(config: TrainingConfig) -> dict:
    d = asdict(config)
    d["ansatz"] = config.ansatz.value
    d["reuploading"] = config.reuploading.value
    return d


def _dict_to_config(d: dict) -> TrainingConfig:
    d = dict(d)  # copy
    d["ansatz"] = AnsatzType(d["ansatz"])
    d["reuploading"] = ReuploadingType(d["reuploading"])
    return TrainingConfig(**d)


def _dataset_to_dict(dataset: Dataset) -> dict:
    return {
        "name": dataset.name,
        "graphs": [_graph_to_dict(g) for g in dataset.graphs],
        "metadata": dataset.metadata,
    }


def _dict_to_dataset(d: dict) -> Dataset:
    return Dataset(
        name=d["name"],
        graphs=[_dict_to_graph(g) for g in d["graphs"]],
        metadata=d["metadata"],
    )


class Result(TypedDict):
    experiment_id: str
    timestamp: str
    config: dict
    train_data: dict
    test_data: dict | None
    training_result: dict


def save_result(result: ExperimentResult, path: str | Path) -> None:
    output = {
        "experiment_id": result.experiment_id,
        "timestamp": result.timestamp,
        "config": _config_to_dict(result.config),
        "train_data": _dataset_to_dict(result.train_data),
        "test_data": (_dataset_to_dict(result.test_data) if result.test_data is not None else None),
        "training_result": {
            "final_params": {k: v.tolist() for k, v in result.training_result.final_params.items()},
            "loss_history": result.training_result.loss_history.tolist(),
            "train_accuracy_history": result.training_result.train_accuracy_history.tolist(),
            "test_accuracy_history": result.training_result.test_accuracy_history.tolist(),
        },
    }
    Path(path).write_text(json.dumps(output, indent=2))


def load_result(path: str | Path) -> ExperimentResult:
    d = json.loads(Path(path).read_text())

    config = _dict_to_config(d["config"])
    train_data = _dict_to_dataset(d["train_data"])
    test_data = _dict_to_dataset(d["test_data"]) if d["test_data"] is not None else None

    tr = d["training_result"]
    training_result = TrainingResult(
        config=config,
        final_params={k: np.array(v) for k, v in tr["final_params"].items()},
        loss_history=np.array(tr["loss_history"]),
        train_accuracy_history=np.array(tr["train_accuracy_history"]),
        test_accuracy_history=np.array(tr["test_accuracy_history"]),
    )

    return ExperimentResult(
        experiment_id=d["experiment_id"],
        timestamp=d["timestamp"],
        config=config,
        train_data=train_data,
        test_data=test_data,
        training_result=training_result,
    )
