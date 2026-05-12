"""
Library for orchestrating training experiments. Designed for use from a Jupyter notebook.

A typical workflow:
    from exp_utils import ExperimentConfig, TrainingRunConfig, TestRunConfig
    from exp_utils import run_experiment, load_experiment

    exp_config = ExperimentConfig(
        name="depth_sweep",
        description="TWO_AXIS VARIED, L in {2, 3, 4}",
        train_runs=[TrainingRunConfig("L3", TrainingConfig(...), "n4_dense")],
        test_runs=[TestRunConfig("L3", train_run_id="L3", dataset_name="n4_dense")],
    )
    summary = run_experiment(exp_config, datasets_dir="../datasets", results_dir="../results")
    _, _, train_results, test_results = load_experiment(f"../results/{summary.experiment_id}")
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, TypeAlias
import json
import time
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor, as_completed

from data_types import Dataset
from training import TrainingConfig, TrainingResult, train
from circuit import AnsatzType, ReuploadingType, ConnectivityCircuit
from data import load_dataset_split


# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

# Accepts any callable returning TrainingResult, including the optional
# epoch_callback keyword argument added in training.train.
TrainFn = Callable[..., TrainingResult]


# ---------------------------------------------------------------------------
# Config types  (frozen=True: treat as static specification, do not mutate)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainingRunConfig:
    run_id: str               # unique within the experiment; referenced by TestRunConfig
    training_config: TrainingConfig
    dataset_name: str         # key under datasets/ directory (e.g. "n4_dense")

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "training_config": _config_to_dict(self.training_config),
            "dataset_name": self.dataset_name,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TrainingRunConfig:
        return cls(
            run_id=d["run_id"],
            training_config=_dict_to_config(d["training_config"]),
            dataset_name=d["dataset_name"],
        )


@dataclass(frozen=True)
class TestRunConfig:
    run_id: str               # unique within the experiment
    train_run_id: str         # references TrainingRunConfig.run_id
    dataset_name: str         # dataset to evaluate on (test split)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "train_run_id": self.train_run_id,
            "dataset_name": self.dataset_name,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TestRunConfig:
        return cls(
            run_id=d["run_id"],
            train_run_id=d["train_run_id"],
            dataset_name=d["dataset_name"],
        )


@dataclass(frozen=True)
class ExperimentConfig:
    name: str                          # short identifier, used in directory name
    description: str                   # what is being varied and why
    train_runs: list[TrainingRunConfig]
    test_runs: list[TestRunConfig]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "train_runs": [r.to_dict() for r in self.train_runs],
            "test_runs": [r.to_dict() for r in self.test_runs],
        }

    @classmethod
    def from_dict(cls, d: dict) -> ExperimentConfig:
        return cls(
            name=d["name"],
            description=d["description"],
            train_runs=[TrainingRunConfig.from_dict(r) for r in d["train_runs"]],
            test_runs=[TestRunConfig.from_dict(r) for r in d["test_runs"]],
        )


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class TrainingRunResult:
    run_id: str
    experiment_id: str
    timestamp: str                       # ISO 8601, start of this training run
    duration_seconds: float
    config: TrainingRunConfig
    final_params: dict[str, np.ndarray]  # empty dict on error
    loss_history: np.ndarray             # shape (n_epochs,); empty on error
    train_accuracy_history: np.ndarray   # shape (n_epochs,); empty on error
    error: str | None                    # None on success; exception message on failure

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "experiment_id": self.experiment_id,
            "timestamp": self.timestamp,
            "duration_seconds": self.duration_seconds,
            "config": self.config.to_dict(),
            "final_params": {k: v.tolist() for k, v in self.final_params.items()},
            "loss_history": self.loss_history.tolist(),
            "train_accuracy_history": self.train_accuracy_history.tolist(),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TrainingRunResult:
        return cls(
            run_id=d["run_id"],
            experiment_id=d["experiment_id"],
            timestamp=d["timestamp"],
            duration_seconds=d["duration_seconds"],
            config=TrainingRunConfig.from_dict(d["config"]),
            final_params={k: np.array(v) for k, v in d["final_params"].items()},
            loss_history=np.array(d["loss_history"]),
            train_accuracy_history=np.array(d["train_accuracy_history"]),
            error=d["error"],
        )


@dataclass
class TestRunResult:
    run_id: str
    experiment_id: str
    timestamp: str
    duration_seconds: float
    config: TestRunConfig
    n_correct: int    # 0 on error
    n_total: int      # 0 on error
    accuracy: float   # 0.0 on error
    error: str | None

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "experiment_id": self.experiment_id,
            "timestamp": self.timestamp,
            "duration_seconds": self.duration_seconds,
            "config": self.config.to_dict(),
            "n_correct": self.n_correct,
            "n_total": self.n_total,
            "accuracy": self.accuracy,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TestRunResult:
        return cls(
            run_id=d["run_id"],
            experiment_id=d["experiment_id"],
            timestamp=d["timestamp"],
            duration_seconds=d["duration_seconds"],
            config=TestRunConfig.from_dict(d["config"]),
            n_correct=d["n_correct"],
            n_total=d["n_total"],
            accuracy=d["accuracy"],
            error=d["error"],
        )


@dataclass
class ExperimentSummary:
    experiment_id: str        # "{name}_{YYYYMMDD_HHMMSS}"
    experiment_name: str
    scheduled_time: str       # ISO 8601, start of run_experiment call
    duration_seconds: float   # wall time for the full experiment
    n_train_runs: int
    n_test_runs: int
    n_train_errors: int
    n_test_errors: int
    failed_train_run_ids: list[str]
    failed_test_run_ids: list[str]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ExperimentSummary:
        return cls(**d)


# ---------------------------------------------------------------------------
# Serializable union type + utility
# ---------------------------------------------------------------------------

# All dataclasses in this module that implement to_dict() / from_dict().
DictSerializable: TypeAlias = (
    TrainingRunConfig
    | TestRunConfig
    | ExperimentConfig
    | TrainingRunResult
    | TestRunResult
    | ExperimentSummary
)


def write_json(obj: DictSerializable, path: Path | str) -> None:
    """Serialize obj.to_dict() to a JSON file with 2-space indentation."""
    Path(path).write_text(json.dumps(obj.to_dict(), indent=2))


# ---------------------------------------------------------------------------
# Internal: TrainingConfig serialization
# TrainingConfig lives in training.py (unchanged), so its serialization
# helpers live here as private module-level functions.
# ---------------------------------------------------------------------------

def _config_to_dict(config: TrainingConfig) -> dict:
    d = asdict(config)
    d["ansatz"] = config.ansatz.value
    d["reuploading"] = config.reuploading.value
    return d


def _dict_to_config(d: dict) -> TrainingConfig:
    d = dict(d)
    d["ansatz"] = AnsatzType(d["ansatz"])
    d["reuploading"] = ReuploadingType(d["reuploading"])
    return TrainingConfig(**d)


def _make_experiment_id(name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{name}_{timestamp}"


# ---------------------------------------------------------------------------
# Worker functions
#
# These are defined at module level (not as closures or lambdas) so that they
# are picklable by Python's multiprocessing machinery. This is the key
# structural requirement for process-level parallelism: when max_workers > 1
# is implemented, run_experiment will submit these functions directly to
# concurrent.futures.ProcessPoolExecutor without any changes to their bodies.
#
# Each function is self-contained: it receives everything it needs as plain
# arguments, does its work, absorbs any exception into the result's error
# field, and returns a fully-populated result object. The caller
# (run_experiment) is responsible only for logging, file I/O, and bookkeeping.
# Keeping computation and orchestration separate makes both easier to test and
# extend.
# ---------------------------------------------------------------------------

def _execute_training_run(
    run_cfg: TrainingRunConfig,
    experiment_id: str,
    datasets_dir: Path,
    train_fn: TrainFn,
    show_progress: bool,
) -> TrainingRunResult:
    # train_fn is injected rather than calling training.train directly so that
    # tests can substitute a fast mock without touching PennyLane or PyTorch.
    timestamp = datetime.now().isoformat(timespec="seconds")
    t_start = time.monotonic()
    try:
        train_data, _, _ = load_dataset_split(datasets_dir / run_cfg.dataset_name)
        result = train_fn(run_cfg.training_config, train_data, None, show_progress)
        return TrainingRunResult(
            run_id=run_cfg.run_id,
            experiment_id=experiment_id,
            timestamp=timestamp,
            duration_seconds=time.monotonic() - t_start,
            config=run_cfg,
            final_params=result.final_params,
            loss_history=result.loss_history,
            train_accuracy_history=result.train_accuracy_history,
            error=None,
        )
    except Exception as e:
        return TrainingRunResult(
            run_id=run_cfg.run_id,
            experiment_id=experiment_id,
            timestamp=timestamp,
            duration_seconds=time.monotonic() - t_start,
            config=run_cfg,
            final_params={},
            loss_history=np.array([]),
            train_accuracy_history=np.array([]),
            error=f"{type(e).__name__}: {e}",
        )


def _execute_test_run(
    run_cfg: TestRunConfig,
    experiment_id: str,
    datasets_dir: Path,
    trained_params: dict[str, dict[str, np.ndarray]],
    train_errors: dict[str, str],
    train_cfg_by_id: dict[str, TrainingRunConfig],
) -> TestRunResult:
    # trained_params and train_errors are produced by the training phase and
    # passed in explicitly. This makes the data-flow visible and keeps the
    # function free of shared mutable state — a prerequisite for safe
    # parallelism. The function is responsible for detecting whether its
    # upstream training run failed and turning that into a graceful error
    # result rather than propagating an exception to the orchestrator.
    timestamp = datetime.now().isoformat(timespec="seconds")
    t_start = time.monotonic()
    try:
        train_run_id = run_cfg.train_run_id
        if train_run_id in train_errors:
            raise RuntimeError(f"referenced training run '{train_run_id}' failed: {train_errors[train_run_id]}")
        _, test_data, _ = load_dataset_split(datasets_dir / run_cfg.dataset_name)
        circuit = ConnectivityCircuit(
            spec=train_cfg_by_id[train_run_id].training_config.into_circuit_spec()
        )
        # final_params are stored as numpy arrays; convert back to torch tensors
        # for predict_value. No grad needed: predict_value runs under no_grad.
        params = {k: torch.as_tensor(v) for k, v in trained_params[train_run_id].items()}
        n_correct = sum(
            1 for g in test_data.graphs if circuit.predict_label(params, g.edges) == g.label
        )
        n_total = len(test_data.graphs)
        return TestRunResult(
            run_id=run_cfg.run_id,
            experiment_id=experiment_id,
            timestamp=timestamp,
            duration_seconds=time.monotonic() - t_start,
            config=run_cfg,
            n_correct=n_correct,
            n_total=n_total,
            accuracy=n_correct / n_total,
            error=None,
        )
    except Exception as e:
        return TestRunResult(
            run_id=run_cfg.run_id,
            experiment_id=experiment_id,
            timestamp=timestamp,
            duration_seconds=time.monotonic() - t_start,
            config=run_cfg,
            n_correct=0,
            n_total=0,
            accuracy=0.0,
            error=f"{type(e).__name__}: {e}",
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate(config: ExperimentConfig, datasets_dir: Path) -> None:
    train_ids = [r.run_id for r in config.train_runs]
    assert len(train_ids) == len(set(train_ids)), \
        f"duplicate train run_ids: {[x for x in train_ids if train_ids.count(x) > 1]}"

    test_ids = [r.run_id for r in config.test_runs]
    assert len(test_ids) == len(set(test_ids)), \
        f"duplicate test run_ids: {[x for x in test_ids if test_ids.count(x) > 1]}"

    train_id_set = set(train_ids)
    for t in config.test_runs:
        assert t.train_run_id in train_id_set, \
            f"test run '{t.run_id}' references unknown train run '{t.train_run_id}'"

    for r in config.train_runs:
        path = datasets_dir / r.dataset_name
        assert path.exists(), f"train run '{r.run_id}': dataset not found at {path}"

    for r in config.test_runs:
        path = datasets_dir / r.dataset_name
        assert path.exists(), f"test run '{r.run_id}': dataset not found at {path}"


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_experiment(
    config: ExperimentConfig,
    datasets_dir: str | Path,
    results_dir: str | Path,
    train_fn: TrainFn = train,
    max_workers: int | None = None,
    show_progress: bool = True,
    verbose: bool = True,
) -> ExperimentSummary:
    """Run all training and test runs defined in config.

    Structure
    ---------
    The experiment is split into two sequential phases:

      Training phase — all TrainingRunConfigs are executed (via
      _execute_training_run). Runs within this phase are independent of each
      other and will be parallelised via ProcessPoolExecutor when max_workers
      > 1 is implemented.

      Test phase — all TestRunConfigs are executed (via _execute_test_run)
      after the training phase completes. Test runs depend on trained model
      parameters from the training phase, so the two phases must stay
      sequential relative to each other. Test runs within the phase are
      mutually independent and will be parallelised alongside training runs.

    Each run result is written to disk immediately after it completes so that
    partial results are recoverable if the process is interrupted. The
    experiment_summary.json is written last, once all runs have finished.

    Individual run failures are caught inside the worker functions and stored
    in the result's error field. They are never re-raised here, so one bad
    run never aborts the rest of the experiment.

    train_fn is injected rather than hard-coded so tests can substitute a
    fast mock; pass training.train (the default) for real experiments.
    """
    datasets_dir = Path(datasets_dir)
    results_dir  = Path(results_dir)

    _validate(config, datasets_dir)

    experiment_id  = _make_experiment_id(config.name)
    scheduled_time = datetime.now().isoformat(timespec="seconds")
    wall_start     = time.monotonic()

    exp_dir = results_dir / experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    write_json(config, exp_dir / "experiment_config.json")

    use_parallel = max_workers is not None and max_workers > 1
    n_train = len(config.train_runs)
    n_test  = len(config.test_runs)

    if verbose:
        mode = f"parallel (max_workers={max_workers})" if use_parallel else "sequential"
        print(f"[{experiment_id}] Starting '{config.name}' — {n_train} train run(s), {n_test} test run(s), {mode}.")

    # Mutable state collected by the result handlers below (main process only)
    trained_params: dict[str, dict[str, np.ndarray]] = {}
    train_errors:   dict[str, str] = {}
    test_errors:    list[str] = []

    # Closures called in the main process after each result arrives.
    # They are NOT sent to worker processes, so they can safely be closures.
    def _handle_train(result: TrainingRunResult, idx: int) -> None:
        if result.error:
            train_errors[result.run_id] = result.error
            if verbose:
                print(f"[{experiment_id}] ✗ train '{result.run_id}' ({idx}/{n_train}) — {result.error}")
        else:
            trained_params[result.run_id] = result.final_params
            if verbose:
                last_acc = (result.train_accuracy_history[-1] if len(result.train_accuracy_history) > 0 else float("nan"))
                print(f"[{experiment_id}] ✓ train '{result.run_id}' ({idx}/{n_train}) — {result.duration_seconds:.1f}s, acc {last_acc:.3f}")
        write_json(result, exp_dir / f"train_{result.run_id}.json")

    def _handle_test(result: TestRunResult, idx: int) -> None:
        if result.error:
            test_errors.append(result.run_id)
            if verbose:
                print(f"[{experiment_id}] ✗ test '{result.run_id}' ({idx}/{n_test}) — {result.error}")
        elif verbose:
            print(f"[{experiment_id}] ✓ test '{result.run_id}' ({idx}/{n_test}) — acc {result.accuracy:.3f} ({result.n_correct}/{result.n_total})")
        write_json(result, exp_dir / f"test_{result.run_id}.json")

    # ------------------------------------------------------------------
    # Training phase — runs are independent; parallelize when max_workers > 1
    # ------------------------------------------------------------------

    if use_parallel:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _execute_training_run, run_cfg, experiment_id, datasets_dir, train_fn, False,
                ): run_cfg
                for run_cfg in config.train_runs
            }
            for idx, future in enumerate(as_completed(futures), 1):
                _handle_train(future.result(), idx)
    else:
        for idx, run_cfg in enumerate(config.train_runs, 1):
            if verbose:
                print(f"[{experiment_id}] ▶ train '{run_cfg.run_id}' ({idx}/{n_train})...")
            _handle_train(
                _execute_training_run(run_cfg, experiment_id, datasets_dir, train_fn, show_progress),
                idx,
            )

    # ------------------------------------------------------------------
    # Test phase — must start only after ALL training runs complete, because
    # _execute_test_run needs trained_params from the training phase.
    # Runs within this phase are independent and can be parallelised.
    # ------------------------------------------------------------------

    train_cfg_by_id = {r.run_id: r for r in config.train_runs}

    if use_parallel:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _execute_test_run, run_cfg, experiment_id, datasets_dir, trained_params, train_errors, train_cfg_by_id,
                ): run_cfg
                for run_cfg in config.test_runs
            }
            for idx, future in enumerate(as_completed(futures), 1):
                _handle_test(future.result(), idx)
    else:
        for idx, run_cfg in enumerate(config.test_runs, 1):
            _handle_test(
                _execute_test_run(run_cfg, experiment_id, datasets_dir, trained_params, train_errors, train_cfg_by_id),
                idx,
            )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    summary = ExperimentSummary(
        experiment_id=experiment_id,
        experiment_name=config.name,
        scheduled_time=scheduled_time,
        duration_seconds=time.monotonic() - wall_start,
        n_train_runs=n_train,
        n_test_runs=n_test,
        n_train_errors=len(train_errors),
        n_test_errors=len(test_errors),
        failed_train_run_ids=list(train_errors.keys()),
        failed_test_run_ids=test_errors,
    )
    write_json(summary, exp_dir / "experiment_summary.json")

    if verbose:
        print(f"[{experiment_id}] Done in {summary.duration_seconds:.1f}s. "
              f"Errors: {summary.n_train_errors} train, {summary.n_test_errors} test. "
              f"Results in {exp_dir}")

    return summary


def load_experiment(
    experiment_dir: str | Path,
) -> tuple[ExperimentConfig, ExperimentSummary, list[TrainingRunResult], list[TestRunResult]]:
    """Load all results from a completed experiment directory.

    Returns (config, summary, train_results, test_results) in the order
    declared in ExperimentConfig. Asserts that all expected files are present.
    """
    experiment_dir = Path(experiment_dir)

    config  = ExperimentConfig.from_dict(
        json.loads((experiment_dir / "experiment_config.json").read_text())
    )
    summary = ExperimentSummary.from_dict(
        json.loads((experiment_dir / "experiment_summary.json").read_text())
    )

    train_results = []
    for run_cfg in config.train_runs:
        path = experiment_dir / f"train_{run_cfg.run_id}.json"
        assert path.exists(), f"missing train result file: {path}"
        train_results.append(TrainingRunResult.from_dict(json.loads(path.read_text())))

    test_results = []
    for run_cfg in config.test_runs:
        path = experiment_dir / f"test_{run_cfg.run_id}.json"
        assert path.exists(), f"missing test result file: {path}"
        test_results.append(TestRunResult.from_dict(json.loads(path.read_text())))

    return config, summary, train_results, test_results
