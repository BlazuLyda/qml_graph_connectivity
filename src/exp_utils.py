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
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Callable, TypeAlias
import json
import time
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from data_types import Dataset
from training import TrainingConfig, TrainingResult, train
from circuit import AnsatzType, ReuploadingType, ConnectivityCircuit
from classical import ClassicalTrainingConfig, MultivariatePolynomial, train_classical
from data import load_dataset_split


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

# Accepts any callable returning TrainingResult, including the optional
# epoch_callback keyword argument added in training.train.
TrainFn = Callable[..., TrainingResult]

# Either backend's training config. Discriminated at runtime by isinstance,
# at serialization time by the "_backend" JSON field added by _config_to_dict.
AnyTrainingConfig: TypeAlias = TrainingConfig | ClassicalTrainingConfig


# ---------------------------------------------------------------------------
# Self-resolving train function
#
# Single callable that dispatches by config type. Used as the default train_fn
# for run_experiment so the same ExperimentConfig can carry both quantum and
# classical TrainingRunConfigs without the caller selecting a backend.
#
# Module-level (not a closure) so it is picklable by ProcessPoolExecutor, which
# is the same constraint the orchestration code already places on _execute_*_run.
# ---------------------------------------------------------------------------

def dispatching_train_fn(
    config: AnyTrainingConfig,
    train_data: Dataset,
    test_data: Dataset | None,
    show_progress: bool,
) -> TrainingResult:
    if isinstance(config, TrainingConfig):
        return train(config, train_data, test_data, show_progress)
    if isinstance(config, ClassicalTrainingConfig):
        return train_classical(config, train_data, test_data, show_progress)
    raise AssertionError(f"unsupported training config type: {type(config).__name__}")


# ---------------------------------------------------------------------------
# Config types  (frozen=True: treat as static specification, do not mutate)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainingRunConfig:
    run_id: str               # unique within the experiment; referenced by TestRunConfig
    training_config: AnyTrainingConfig  # quantum or classical; dispatched by isinstance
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
    skip_run_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "train_runs": [r.to_dict() for r in self.train_runs],
            "test_runs": [r.to_dict() for r in self.test_runs],
            "skipped_runs": self.skip_run_ids,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ExperimentConfig:
        return cls(
            name=d["name"],
            description=d["description"],
            train_runs=[TrainingRunConfig.from_dict(r) for r in d["train_runs"]],
            test_runs=[TestRunConfig.from_dict(r) for r in d["test_runs"]],
            skip_run_ids=d.get("skipped_runs", []),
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
    scheduled_time: str       # ISO 8601, start of this run_experiment call
    duration_seconds: float   # wall time for this run_experiment call only
    n_train_runs: int         # total train runs in the (merged) experiment config
    n_test_runs: int          # total test runs in the (merged) experiment config
    n_train_errors: int       # total train errors across all sessions
    n_test_errors: int        # total test errors across all sessions
    failed_train_run_ids: list[str]
    failed_test_run_ids: list[str]
    n_train_runs_added: int = 0  # train runs actually executed in this call
    n_test_runs_added: int = 0  # test runs actually executed in this call
    n_skipped_runs: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ExperimentSummary:
        # Backwards-compatible with summaries written before n_*_added existed.
        d = dict(d)
        d.setdefault("n_train_runs_added", 0)
        d.setdefault("n_test_runs_added", 0)
        d.setdefault("n_skipped_runs", 0)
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
# Internal: AnyTrainingConfig serialization
#
# The serialized dict carries a "_backend" discriminator so future readers can
# pick the right deserialization branch without inspecting field names. Legacy
# JSON written before this discriminator existed lacks the field; the reader
# defaults to "quantum" so the entire results/ tree continues to load.
# ---------------------------------------------------------------------------

_BACKEND_QUANTUM = "quantum"
_BACKEND_CLASSICAL = "classical"


def _config_to_dict(config: AnyTrainingConfig) -> dict:
    if isinstance(config, TrainingConfig):
        d = asdict(config)
        d["ansatz"] = config.ansatz.value
        d["reuploading"] = config.reuploading.value
        d["_backend"] = _BACKEND_QUANTUM
        return d
    if isinstance(config, ClassicalTrainingConfig):
        d = asdict(config)
        d["_backend"] = _BACKEND_CLASSICAL
        return d
    raise AssertionError(f"unsupported training config type: {type(config).__name__}")


def _dict_to_config(d: dict) -> AnyTrainingConfig:
    # Default to quantum to preserve the readability of legacy JSON files that
    # predate the discriminator (no _backend field at all).
    backend = d.get("_backend", _BACKEND_QUANTUM)
    d = {k: v for k, v in d.items() if k != "_backend"}
    if backend == _BACKEND_QUANTUM:
        d["ansatz"] = AnsatzType(d["ansatz"])
        d["reuploading"] = ReuploadingType(d["reuploading"])
        return TrainingConfig(**d)
    if backend == _BACKEND_CLASSICAL:
        return ClassicalTrainingConfig(**d)
    raise AssertionError(f"unsupported _backend tag: {backend!r}")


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


def _make_model(config: AnyTrainingConfig) -> ConnectivityCircuit | MultivariatePolynomial:
    """Build the runtime model that owns the predict_label contract for a
    given training config. The returned objects share an implicit Model
    protocol: both expose predict_label(params, edges) -> int. The test
    phase relies on that single method; nothing else needs to be unified.
    """
    if isinstance(config, TrainingConfig):
        return ConnectivityCircuit(spec=config.into_circuit_spec())
    if isinstance(config, ClassicalTrainingConfig):
        return MultivariatePolynomial(spec=config.into_polynomial_spec())
    raise AssertionError(f"unsupported training config type: {type(config).__name__}")


def _params_to_runtime(
    config: AnyTrainingConfig,
    params: dict[str, np.ndarray],
) -> dict:
    """Convert on-disk numpy params into the dtype the model expects.

    Quantum models need torch tensors (the QNode interface is torch); the
    classical model is pure numpy. predict_label runs under no_grad in the
    quantum case, so the tensors don't need requires_grad.
    """
    if isinstance(config, TrainingConfig):
        return {k: torch.as_tensor(v) for k, v in params.items()}
    if isinstance(config, ClassicalTrainingConfig):
        return params
    raise AssertionError(f"unsupported training config type: {type(config).__name__}")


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
        assert isinstance(test_data, Dataset), f"_execute_test_run expects a non empty testset from dataset {run_cfg.dataset_name}"
        training_config = train_cfg_by_id[train_run_id].training_config
        model = _make_model(training_config)
        params = _params_to_runtime(training_config, trained_params[train_run_id])
        n_correct = sum(
            1 for g in test_data.graphs if model.predict_label(params, g.edges) == g.label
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

def _merge_configs(existing: ExperimentConfig, new: ExperimentConfig) -> ExperimentConfig:
    """Combine existing + new configs for a resumed experiment.

    Run IDs already in the existing config win on overlap: the existing
    TrainingRunConfig / TestRunConfig instance is kept and the new config's
    same-id entry is dropped silently. This matches the documented contract
    (the existing on-disk result file is consistent with the existing config,
    so we must not redefine it). Net effect: the merged config is the
    existing config + any genuinely-new entries from the new config.
    """
    existing_train_ids = {r.run_id for r in existing.train_runs}
    new_train_runs     = [r for r in new.train_runs if r.run_id not in existing_train_ids]

    existing_test_ids = {r.run_id for r in existing.test_runs}
    new_test_runs     = [r for r in new.test_runs if r.run_id not in existing_test_ids]

    return ExperimentConfig(
        name=existing.name,
        description=existing.description,
        train_runs=existing.train_runs + new_train_runs,
        test_runs=existing.test_runs + new_test_runs,
        skip_run_ids=new.skip_run_ids,
    )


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
    train_fn: TrainFn = dispatching_train_fn,
    max_workers: int | None = None,
    show_progress: bool = True,
    verbose: bool = True,
    resume_run: str | None = None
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

    If resume_run is provided, the experiment will work on a directory specified
    by the resume_run string. First, the existing config and result files will
    be loaded to determine the previous state of the experiment. Then, the previous
    config will be expanded with any new runs defined in the provided config. All
    runs for which a result file already exists will be skipped, and only runs
    without result files will be executed. This allows for safely adding new runs.
    Lastly, the experiment summary with a suffix "_resumed_{timestamp}" will be
    written to the experiment directory, preserving the existing summary file(s).

    Individual run failures are caught inside the worker functions and stored
    in the result's error field. They are never re-raised here, so one bad
    run never aborts the rest of the experiment.

    train_fn is injected rather than hard-coded so tests can substitute a
    fast mock; pass training.train (the default) for real experiments.
    """
    datasets_dir = Path(datasets_dir)
    results_dir  = Path(results_dir)

    # Mutable state collected by the result handlers below (main process only).
    # In resume mode, trained_params / train_errors are pre-populated from
    # already-completed runs on disk so the test phase can use them.
    trained_params:    dict[str, dict[str, np.ndarray]] = {}
    train_errors:      dict[str, str] = {}
    test_errors:       list[str] = []   # this session only
    prior_test_errors: list[str] = []   # from already-completed test runs

    # Resolve if resuming an existing experiment or starting a new one.
    if resume_run is not None:
        experiment_id = resume_run
        exp_dir = results_dir / experiment_id
        config_path = exp_dir / "experiment_config.json"
        assert exp_dir.is_dir(), f"resume_run directory not found: {exp_dir}"
        assert config_path.exists(), f"resume_run directory missing experiment_config.json: {config_path}"

        existing_config = ExperimentConfig.from_dict(json.loads(config_path.read_text()))
        assert existing_config.name == config.name, "resume_run config name must match resumed config orignal name"

        full_config = _merge_configs(existing_config, config)
        write_json(full_config, config_path)
        _validate(full_config, datasets_dir)  # validate after merge to allow cross-config refs

        n_added_train_cfg = len(full_config.train_runs) - len(existing_config.train_runs)
        n_added_test_cfg  = len(full_config.test_runs)  - len(existing_config.test_runs)
        if verbose:
            print(f"[{experiment_id}] Resuming experiment. experiment_config.json updated "
                  f"(+{n_added_train_cfg} train, +{n_added_test_cfg} test run(s) appended).")

        # Determine completed runs from on-disk result files.
        _, _, prior_train_results, prior_test_results = load_partial_experiment(exp_dir)
        completed_train_ids = {r.run_id for r in prior_train_results}
        completed_test_ids  = {r.run_id for r in prior_test_results}

        # Replay prior state so the test phase can use training output that
        # finished in earlier sessions.
        for r in prior_train_results:
            if r.error is not None:
                train_errors[r.run_id] = r.error
            else:
                trained_params[r.run_id] = r.final_params
        prior_test_errors = [r.run_id for r in prior_test_results if r.error is not None]

        exec_train_runs = [r for r in full_config.train_runs if r.run_id not in completed_train_ids]
        exec_test_runs  = [r for r in full_config.test_runs  if r.run_id not in completed_test_ids]

        if verbose:
            print(f"[{experiment_id}] Already completed: "
                  f"{len(completed_train_ids)} train, {len(completed_test_ids)} test.")
            print(f"[{experiment_id}] Will execute: "
                  f"{len(exec_train_runs)} train {[r.run_id for r in exec_train_runs]}, "
                  f"{len(exec_test_runs)} test {[r.run_id for r in exec_test_runs]}.")
    else:
        _validate(config, datasets_dir)
        experiment_id  = _make_experiment_id(config.name)
        exp_dir = results_dir / experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        write_json(config, exp_dir / "experiment_config.json")
        full_config = config
        exec_train_runs = config.train_runs
        exec_test_runs  = config.test_runs

    # Time stamps
    scheduled_time = datetime.now().isoformat(timespec="seconds")
    wall_start     = time.monotonic()

    # Filter out skipped runs by train run id
    train_runs_not_skipped = [
        r for r in exec_train_runs if r.run_id not in full_config.skip_run_ids
    ]
    test_runs_not_skipped = [
        r for r in exec_test_runs if r.train_run_id not in full_config.skip_run_ids
    ]
    num_skipped_runs = (
        len(exec_train_runs)
        - len(train_runs_not_skipped)
        + len(exec_test_runs)
        - len(test_runs_not_skipped)
    )
    exec_train_runs = train_runs_not_skipped
    exec_test_runs = test_runs_not_skipped

    use_parallel = max_workers is not None and max_workers > 1
    n_train = len(exec_train_runs)   # number to execute *in this call*
    n_test  = len(exec_test_runs)

    if verbose:
        mode = f"parallel (max_workers={max_workers})" if use_parallel else "sequential"
        if num_skipped_runs > 0:
            print(
                f"[{experiment_id}] Note: {num_skipped_runs} run(s) with run_id in skip_run_ids will be skipped."
            )
        print(f"[{experiment_id}] Starting '{full_config.name}' — "
              f"{n_train} train run(s), {n_test} test run(s) to execute, {mode}.")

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
                for run_cfg in exec_train_runs
            }
            for idx, future in enumerate(as_completed(futures), 1):
                _handle_train(future.result(), idx)
    else:
        for idx, run_cfg in enumerate(exec_train_runs, 1):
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

    # full_config lookup so test runs can reference train configs that were
    # completed in earlier sessions (and aren't in exec_train_runs).
    train_cfg_by_id = {r.run_id: r for r in full_config.train_runs}

    if use_parallel:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _execute_test_run, run_cfg, experiment_id, datasets_dir, trained_params, train_errors, train_cfg_by_id,
                ): run_cfg
                for run_cfg in exec_test_runs
            }
            for idx, future in enumerate(as_completed(futures), 1):
                _handle_test(future.result(), idx)
    else:
        for idx, run_cfg in enumerate(exec_test_runs, 1):
            _handle_test(
                _execute_test_run(run_cfg, experiment_id, datasets_dir, trained_params, train_errors, train_cfg_by_id),
                idx,
            )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    # train_errors / test_errors accumulate failures from this session.
    # In resume mode, train_errors was pre-seeded with prior failures, so it
    # already covers the whole experiment. prior_test_errors covers failed
    # test runs from earlier sessions; combine with this session's test_errors.
    all_failed_test_run_ids = prior_test_errors + test_errors

    summary = ExperimentSummary(
        experiment_id=experiment_id,
        experiment_name=full_config.name,
        scheduled_time=scheduled_time,
        duration_seconds=time.monotonic() - wall_start,
        n_train_runs=len(full_config.train_runs),
        n_test_runs=len(full_config.test_runs),
        n_train_errors=len(train_errors),
        n_test_errors=len(all_failed_test_run_ids),
        failed_train_run_ids=list(train_errors.keys()),
        failed_test_run_ids=all_failed_test_run_ids,
        n_train_runs_added=n_train,
        n_test_runs_added=n_test,
        n_skipped_runs=num_skipped_runs,
    )

    if resume_run is not None:
        # Preserve any existing summary file(s); write a timestamped resume summary.
        summary_filename = f"experiment_summary_resumed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    else:
        summary_filename = "experiment_summary.json"
    write_json(summary, exp_dir / summary_filename)

    if verbose:
        added = (f"; added: +{summary.n_train_runs_added} train, +{summary.n_test_runs_added} test"
                 if resume_run is not None else "")
        print(f"[{experiment_id}] Done in {summary.duration_seconds:.1f}s. "
              f"Errors: {summary.n_train_errors} train, {summary.n_test_errors} test"
              f"{added}. Summary: {summary_filename}. Results in {exp_dir}.")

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


def load_partial_experiment(
    experiment_dir: str | Path,
) -> tuple[ExperimentConfig, ExperimentSummary | None, list[TrainingRunResult], list[TestRunResult]]:
    """Load a possibly-incomplete experiment directory.

    Same shape as load_experiment but tolerant of missing files: runs without
    a result JSON are treated as not-yet-completed and omitted from the
    returned lists, and a missing experiment_summary.json returns None instead
    of raising. The experiment_config.json is still required — without it
    there's no way to enumerate the expected runs.

    Used by run_experiment(resume_run=...) to figure out which runs are
    already done, but is also useful for introspecting an interrupted run.
    """
    experiment_dir = Path(experiment_dir)

    config = ExperimentConfig.from_dict(
        json.loads((experiment_dir / "experiment_config.json").read_text())
    )

    summary_path = experiment_dir / "experiment_summary.json"
    if not summary_path.exists():
        print(
            f"Warning: load_partial_experiment did not find summary file at {summary_path}; trying to find resumed summary."
        )
        resumed_summaries = list(
            experiment_dir.glob("experiment_summary_resumed_*.json")
        )
        if resumed_summaries:
            f"Found resumed summary file: {resumed_summaries[0]}. Loading it instead of missing experiment_summary.json."
            summary_path = resumed_summaries[0]
        else:
            print(
                f"No resumed summary file found in {experiment_dir}. Returning None for summary."
            )
    summary: ExperimentSummary | None = (
        ExperimentSummary.from_dict(json.loads(summary_path.read_text()))
        if summary_path.exists() else None
    )

    train_results: list[TrainingRunResult] = []
    for run_cfg in config.train_runs:
        path = experiment_dir / f"train_{run_cfg.run_id}.json"
        if path.exists():
            train_results.append(TrainingRunResult.from_dict(json.loads(path.read_text())))

    test_results: list[TestRunResult] = []
    for run_cfg in config.test_runs:
        path = experiment_dir / f"test_{run_cfg.run_id}.json"
        if path.exists():
            test_results.append(TestRunResult.from_dict(json.loads(path.read_text())))

    return config, summary, train_results, test_results


def _row_for_training_config(tc: AnyTrainingConfig) -> dict:
    """Per-backend columns for the experiment DataFrame.

    Shared columns (seed, n_nodes) carry a value for every row. Backend-
    specific columns (e.g. n_layers, ansatz for quantum; degree, ridge
    for classical) are None on the other backend; pandas will surface
    them as NaN/None and downstream analysis can filter via the
    `backend` column. n_nodes is filled from n_qubits for quantum so
    that "graph size" can be queried uniformly across backends.
    """
    if isinstance(tc, TrainingConfig):
        return {
            "backend":     _BACKEND_QUANTUM,
            "n_nodes":     tc.n_qubits,
            "seed":        tc.seed,
            "n_qubits":    tc.n_qubits,
            "n_layers":    tc.n_layers,
            "ansatz":      tc.ansatz.value,
            "reuploading": tc.reuploading.value,
            "n_epochs":    tc.n_epochs,
            "degree":      None,
            "ridge":       None,
        }
    if isinstance(tc, ClassicalTrainingConfig):
        return {
            "backend":     _BACKEND_CLASSICAL,
            "n_nodes":     tc.n_nodes,
            "seed":        tc.seed,
            "n_qubits":    None,
            "n_layers":    None,
            "ansatz":      None,
            "reuploading": None,
            "n_epochs":    None,
            "degree":      tc.degree,
            "ridge":       tc.ridge,
        }
    raise AssertionError(f"unsupported training config type: {type(tc).__name__}")


def load_exp_results_as_df(
    experiment_dir: str | Path, loader=load_experiment
) -> pd.DataFrame:
    """Flatten an experiment into a one-row-per-training-run DataFrame.

    Shared columns (filled for both backends):
      run_id, backend, n_nodes, seed, trainset_name, train_acc, final_loss,
      testset_name, test_acc

    Quantum-only columns (None on classical rows):
      n_qubits, n_layers, ansatz, reuploading, n_epochs

    Classical-only columns (None on quantum rows):
      degree, ridge

    Mixed-backend experiments produce one DataFrame; filter via the
    `backend` column to isolate either side.

    testset_name and test_acc are parallel tuples (one entry per test run
    that referenced this training run). They preserve the test_runs
    declaration order from the experiment config; tuples align positionally
    so `dict(zip(row.testset_name, row.test_acc))` reconstructs the mapping.

    Failed training runs are dropped; failed test runs are omitted from the
    tuples of their parent training run.
    """
    _, _, train_results, test_results = loader(experiment_dir)

    tests_by_train: dict[str, list[TestRunResult]] = {}
    for t in test_results:
        if t.error is not None:
            continue
        tests_by_train.setdefault(t.config.train_run_id, []).append(t)

    rows: list[dict] = []
    for tr in train_results:
        if tr.error is not None:
            continue
        related = tests_by_train.get(tr.run_id, [])
        row: dict = {"run_id": tr.run_id}
        row.update(_row_for_training_config(tr.config.training_config))
        row.update({
            "trainset_name": tr.config.dataset_name,
            "train_acc":     float(tr.train_accuracy_history[-1]),
            "final_loss":    float(tr.loss_history[-1]),
            "testset_name":  tuple(t.config.dataset_name for t in related),
            "test_acc":      tuple(t.accuracy for t in related),
        })
        rows.append(row)

    return pd.DataFrame(rows)
