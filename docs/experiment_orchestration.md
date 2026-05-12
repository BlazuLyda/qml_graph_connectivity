# Experiment Orchestration — Design Spec

## Goal

Replace the current flat `run_experiment()` approach (one call → one JSON file) with a
structured experiment layer that groups multiple training and test runs under a single named
experiment. This supports multi-seed ablations, depth sweeps, and cross-dataset evaluation
without manual file management in the notebook.

---

## Concepts

### Training run vs. test run

A **training run** trains one model with a specific `TrainingConfig` on a specific training
set. It produces a model (final parameters) and a training history (loss, train accuracy per
epoch).

A **test run** evaluates an already-trained model on a test set. It references a training run
by ID and a dataset. One trained model can feed multiple test runs (e.g., different test sets,
or comparison across datasets).

This separation is explicit: `collect_training_stats` is a training-run concern; test accuracy
on held-out data is a test-run concern. The two are decoupled.

### Experiment

An **experiment** is a named collection of training runs and test runs, run together, with a
shared output directory. It produces:
- one directory per experiment (named by `{name}_{YYYYMMDD_HHMMSS}`)
- one file per training run
- one file per test run
- a descriptor (the config, written first) and a summary (timing, counts, errors, written last)

---

## Data structures

### `TrainingRunConfig`

Wraps `TrainingConfig` with a dataset reference. `TrainingConfig` in `training.py` stays
unchanged — it knows nothing about datasets or file paths.

```python
@dataclass(frozen=True)
class TrainingRunConfig:
    run_id: str                  # unique within the experiment; used by TestRunConfig
    training_config: TrainingConfig
    dataset_name: str            # key in datasets/ directory (e.g. "n4_dense")
```

### `TestRunConfig`

```python
@dataclass(frozen=True)
class TestRunConfig:
    run_id: str                  # unique within the experiment
    train_run_id: str            # references a TrainingRunConfig.run_id
    dataset_name: str            # dataset to evaluate on (test split)
```

### `ExperimentConfig`

```python
@dataclass(frozen=True)
class ExperimentConfig:
    name: str                           # short identifier, used in directory name
    description: str                    # free-text: what is being varied and why
    train_runs: list[TrainingRunConfig]
    test_runs: list[TestRunConfig]
    collect_training_stats: bool = True # if False, history arrays are empty (saves disk space)
```

Constraints (asserted at the start of `run_experiment`, not validated with exceptions):
- `run_id` values are unique across all `train_runs`
- `run_id` values are unique across all `test_runs`
- every `train_run_id` referenced by `test_runs` appears in `train_runs`
- every `dataset_name` in `train_runs` and `test_runs` exists on disk

### `TrainingRunResult`

Written to `train_{run_id}.json` immediately after each training run completes or fails.

```python
@dataclass
class TrainingRunResult:
    run_id: str
    experiment_id: str
    timestamp: str               # ISO 8601, start of this training run
    duration_seconds: float
    config: TrainingRunConfig    # echoed for traceability; dataset embedded by name only
    final_params: dict[str, np.ndarray]    # empty dict on error
    loss_history: np.ndarray               # shape (n_epochs,); empty if collect_training_stats=False or error
    train_accuracy_history: np.ndarray     # same condition
    error: str | None            # None on success; exception message on failure
```

Datasets are **not** embedded in result files. Results reference datasets by name only.
Reproducing predictions from a result file requires the `datasets/` directory to be present.

### `TestRunResult`

Written to `test_{run_id}.json` immediately after each test run completes or fails.

```python
@dataclass
class TestRunResult:
    run_id: str
    experiment_id: str
    timestamp: str
    duration_seconds: float
    config: TestRunConfig
    n_correct: int               # 0 on error
    n_total: int                 # 0 on error
    accuracy: float              # 0.0 on error
    error: str | None
```

### `ExperimentSummary`

Written to `experiment_summary.json` after all runs complete (even if some failed).

```python
@dataclass
class ExperimentSummary:
    experiment_id: str           # "{name}_{YYYYMMDD_HHMMSS}"
    experiment_name: str
    scheduled_time: str          # ISO 8601, start of run_experiment call
    duration_seconds: float      # wall time for the full experiment
    n_train_runs: int
    n_test_runs: int
    n_train_errors: int
    n_test_errors: int
    failed_train_run_ids: list[str]
    failed_test_run_ids: list[str]
```

---

## Directory layout

```
results/
└── {name}_{YYYYMMDD_HHMMSS}/
    ├── experiment_config.json       # ExperimentConfig (written before any run starts)
    ├── experiment_summary.json      # ExperimentSummary (written after all runs finish)
    ├── train_{run_id}.json          # one TrainingRunResult per training run
    └── test_{run_id}.json           # one TestRunResult per test run
```

The directory name is also the `experiment_id`. The timestamp is captured before any training
begins, so the directory name is stable even if runs fail partway through.

---

## Public interface for `exp_utils.py`

### Type alias

```python
TrainFn = Callable[[TrainingConfig, Dataset, Dataset | None, bool], TrainingResult]
```

The four parameters match `train()` in `training.py` exactly:
`(config, train_data, test_data, show_progress)`. Passing `training.train` is the default;
any callable with this signature is accepted — enabling mocks in tests.

### `run_experiment`

```python
def run_experiment(
    config: ExperimentConfig,
    datasets_dir: str | Path,
    results_dir: str | Path,
    train_fn: TrainFn = train,       # injectable for testing
    max_workers: int | None = None,  # None = sequential; N > 1 = parallel (future)
    show_progress: bool = True,
    verbose: bool = True,
) -> ExperimentSummary:
```

**Execution order:**

0. **Validate** (assert-based):
   - train `run_id` values are unique
   - test `run_id` values are unique
   - all `train_run_id` references resolve
   - all `dataset_name` paths exist under `datasets_dir`

1. Create the experiment output directory (`results_dir / experiment_id`).

2. Write `experiment_config.json`.

3. **Training phase** — runs in declaration order (sequential in initial implementation;
   parallel with `ProcessPoolExecutor` when `max_workers > 1` in a later iteration). For each
   training run:
   - Load train dataset via `load_dataset_split(datasets_dir / dataset_name)`.
   - Log: `"[{experiment_id}] ▶ train run '{run_id}' ({i}/{n})..."` if `verbose`.
   - Call `train_fn(training_config, train_data, None, show_progress)`.
     Note: test-set evaluation is deferred to explicit `TestRunConfig` entries; `train_fn`
     always receives `test_data=None` to keep training fast.
   - Catch exceptions; record them in the result.
   - Write `train_{run_id}.json` immediately.
   - Log: `"[{experiment_id}] {'✓' if ok else '✗'} train run '{run_id}' done in {t:.1f}s"` if `verbose`.

4. **Test phase** — runs in declaration order (parallelizable independently of training phase).
   For each test run:
   - Skip with error if the referenced training run failed.
   - Load test dataset via `load_dataset_split(datasets_dir / dataset_name)`.
   - Reconstruct `ConnectivityCircuit` from `TrainingRunConfig.training_config`.
   - Evaluate accuracy on the test set (using `circuit.predict_value`, no autograd).
   - Write `test_{run_id}.json` immediately.

5. Write `experiment_summary.json`.

6. Return the `ExperimentSummary`.

Errors in individual runs are caught, recorded per-file, and reflected in the summary.
They never abort the experiment.

### Progress reporting

When `show_progress=True`, each `train_fn` call receives `show_progress=True`, producing the
standard tqdm bar for that run. Since training runs execute sequentially in the initial
implementation, bars appear one after another — this is readable without any changes.

When parallelism is enabled (`max_workers > 1`), pass `show_progress=False` to `train_fn` to
avoid interleaved tqdm output. Instead, experiment-level progress is shown via the `verbose`
flag messages (start/end of each run). This keeps parallel output readable.

Summary: `show_progress` controls within-run epoch progress; `verbose` controls
experiment-level start/end logging. Both default to `True`.

### `load_experiment`

```python
def load_experiment(
    experiment_dir: str | Path,
) -> tuple[ExperimentConfig, ExperimentSummary, list[TrainingRunResult], list[TestRunResult]]:
```

Reads all files in the experiment directory, reconstructs all objects. Order of
`TrainingRunResult` and `TestRunResult` lists matches the order in `ExperimentConfig`.
Missing per-run files are caught by assert.

### Removed items

The old `ExperimentResult` dataclass and the old single-argument `run_experiment` / `save_result` /
`load_result` functions are **removed**. The new per-run result types replace them.

---

## Parallelism design

Parallelism is a first-class design concern even though the initial implementation is
sequential. The structure must not require refactoring when parallel execution is added.

**Requirements:**
- Training runs are independent of each other — they are parallelizable.
- Test runs depend on the training phase completing — the two phases are sequential.
- Test runs are independent of each other — they are parallelizable within the test phase.
- `default.qubit` creates one statevector per device instance. Each training run constructs
  its own `ConnectivityCircuit`, so **process-level parallelism is safe**. Thread-level
  parallelism is not safe (PennyLane device state is not thread-safe).

**Interface design:**
- `max_workers: int | None` in `run_experiment`. `None` (or `1`) = sequential.
- Internally, training and test phases are structured as: build a list of tasks →
  dispatch → collect results. In the sequential path, dispatch is a simple loop. In the
  parallel path, dispatch uses `concurrent.futures.ProcessPoolExecutor(max_workers)`.
- The `train_fn` parameter must be picklable when `max_workers > 1`. The default `train`
  function is a module-level name and is picklable; lambdas and local closures are not.

**Initial implementation:** implement the sequential path only. The `max_workers` parameter
is accepted but values `> 1` raise `NotImplementedError` with a clear message. This lets
notebook code already use the correct call signature before the parallel path is implemented.

---

## What does NOT change

- `training.py` — `TrainingConfig`, `TrainingResult`, `train()` are unchanged.
- `circuit.py` — unchanged.
- `data.py` — `load_dataset_split` is called internally; its interface is unchanged.
- `data_types.py` — unchanged.

---

## Migration from the current single-run API

Old:
```python
result = run_experiment(config, train_data, test_data, save_dir="../results/")
```

New:
```python
from exp_utils import ExperimentConfig, TrainingRunConfig, TestRunConfig, run_experiment, load_experiment

exp_config = ExperimentConfig(
    name="n4_dense_depth_sweep",
    description="TWO_AXIS VARIED, L in {2,3,4}, 3 seeds each",
    train_runs=[
        TrainingRunConfig("L2_s0", TrainingConfig(n_qubits=4, n_layers=2, ..., seed=0), "n4_dense"),
        TrainingRunConfig("L3_s0", TrainingConfig(n_qubits=4, n_layers=3, ..., seed=0), "n4_dense"),
    ],
    test_runs=[
        TestRunConfig("test_L2_s0", train_run_id="L2_s0", dataset_name="n4_dense"),
        TestRunConfig("test_L3_s0", train_run_id="L3_s0", dataset_name="n4_dense"),
    ],
)
summary = run_experiment(exp_config, datasets_dir="../datasets", results_dir="../results")
_, _, train_results, test_results = load_experiment(f"../results/{summary.experiment_id}")
```

---

## Future work (explicitly out of scope for this refactor)

- **Resume / partial re-run.** Completed run files (`train_{run_id}.json`,
  `test_{run_id}.json`) act as a completion marker. A `resume=True` flag can skip runs whose
  output files already exist. Not implemented now.
- **Parallel execution.** Interface is designed for it (see above); implementation deferred.
- **Single-run convenience wrapper.** A `run_single(...)` shorthand for the common case of
  one training + one test run can be added later.

---

## Refactor guide

This section specifies the exact steps for the implementation. Each step has a clear
deliverable and a test that acts as the acceptance criterion. Steps are ordered by dependency.

---

### Step 1 — Define new data types

**File:** `src/exp_utils.py`

Replace `ExperimentResult` with the five new dataclasses: `TrainingRunConfig`,
`TestRunConfig`, `ExperimentConfig`, `TrainingRunResult`, `TestRunResult`,
`ExperimentSummary`. Add the `TrainFn` type alias.

Remove: `ExperimentResult`, old `run_experiment`, `save_result`, `load_result`.
Keep: `_config_to_dict`, `_dict_to_config`, `_config_hash`, `_make_experiment_id`, and the
dataset serialization helpers (`_dataset_to_dict`, `_dict_to_dataset`).

- [ ] Add `TrainingRunConfig` frozen dataclass
- [ ] Add `TestRunConfig` frozen dataclass
- [ ] Add `ExperimentConfig` frozen dataclass
- [ ] Add `TrainingRunResult` dataclass
- [ ] Add `TestRunResult` dataclass
- [ ] Add `ExperimentSummary` dataclass
- [ ] Add `TrainFn = Callable[...]` type alias
- [ ] Remove `ExperimentResult`, old public functions

---

### Step 2 — Implement serialization

**File:** `src/exp_utils.py`

Write private `_to_dict` / `_from_dict` functions for each new type. The existing
`_config_to_dict` / `_dict_to_config` helpers cover `TrainingConfig`; build on top of them.
Numpy arrays serialize as lists; floats and ints as scalars.

- [ ] `_training_run_config_to_dict` / `_dict_to_training_run_config`
- [ ] `_test_run_config_to_dict` / `_dict_to_test_run_config`
- [ ] `_experiment_config_to_dict` / `_dict_to_experiment_config`
- [ ] `_training_run_result_to_dict` / `_dict_to_training_run_result`
- [ ] `_test_run_result_to_dict` / `_dict_to_test_run_result`
- [ ] `_experiment_summary_to_dict` / `_dict_to_experiment_summary`

**Test:** `src/tests/test_exp_serialization.py`

Round-trip each type: construct an instance with known values, serialize to dict, deserialize,
assert equality. Use `np.testing.assert_array_equal` for numpy fields.

- [ ] Round-trip test for `TrainingRunConfig`
- [ ] Round-trip test for `TestRunConfig`
- [ ] Round-trip test for `ExperimentConfig` (includes nested `TrainingRunConfig` / `TestRunConfig`)
- [ ] Round-trip test for `TrainingRunResult` (success case: `error=None` and non-empty arrays)
- [ ] Round-trip test for `TrainingRunResult` (error case: `error="something"`, empty arrays)
- [ ] Round-trip test for `TestRunResult` (both success and error cases)
- [ ] Round-trip test for `ExperimentSummary`

**Acceptance:** `python src/tests/test_exp_serialization.py` exits 0 with no assertion errors.

---

### Step 3 — Implement `run_experiment` (sequential)

**File:** `src/exp_utils.py`

Implement `run_experiment` as specified. Sequential path only (`max_workers > 1` raises
`NotImplementedError`). Inject `train_fn` to enable mocking. Internal structure:

```
validate(config, datasets_dir)
create directory, write experiment_config.json
for each TrainingRunConfig:
    load dataset
    call train_fn(...)
    build TrainingRunResult
    write train_{run_id}.json
for each TestRunConfig:
    check if train run succeeded (skip with error if not)
    load dataset
    evaluate with circuit.predict_value
    build TestRunResult
    write test_{run_id}.json
write experiment_summary.json
return summary
```

- [ ] Validation function (asserts, not exceptions)
- [ ] Directory creation and `experiment_config.json` write
- [ ] Training phase loop
- [ ] Test phase loop
- [ ] `experiment_summary.json` write
- [ ] `verbose` log messages at start/end of each run
- [ ] `max_workers > 1` raises `NotImplementedError`

---

### Step 4 — Implement `load_experiment`

**File:** `src/exp_utils.py`

Read directory, reconstruct in config-declared order.

- [ ] Read and deserialize `experiment_config.json`
- [ ] Read and deserialize `experiment_summary.json`
- [ ] Read and deserialize all `train_{run_id}.json` files in config order
- [ ] Read and deserialize all `test_{run_id}.json` files in config order
- [ ] Assert that all expected files are present

---

### Step 5 — Integration test for `run_experiment` + `load_experiment`

**File:** `src/tests/test_run_experiment.py`

This is the primary acceptance test for the refactor. It uses a mock `train_fn` that returns
a deterministic `TrainingResult` instantly, and fake dataset files written to a temp
directory. It does NOT touch PennyLane or PyTorch.

**Setup (shared across sub-tests):**

```python
import tempfile, json
from pathlib import Path
from data_types import AnsatzType, ReuploadingType
from training import TrainingConfig, TrainingResult
from exp_utils import (
    ExperimentConfig, TrainingRunConfig, TestRunConfig,
    run_experiment, load_experiment,
)

def make_fake_dataset_dir(tmp: Path, name: str, n_graphs: int):
    # write minimal train.json, test.json, spec.json to tmp/name/
    ...

def mock_train_fn(config, train_data, test_data, show_progress):
    # returns a TrainingResult with zeros for histories, ones for params
    ...
```

**Sub-tests:**

- [ ] **Happy path (single train + test run):** one training run, one test run, both succeed.
  Assert: output directory exists; all four file types are present; `load_experiment` returns
  objects that match the input config; `ExperimentSummary.n_train_errors == 0`.

- [ ] **Happy path (multi-run):** two training runs, two test runs. Assert: correct file count,
  correct `run_id` mapping in loaded results.

- [ ] **Training run failure:** mock raises `RuntimeError`. Assert: `train_{run_id}.json`
  is written with `error != None`; the test run that referenced it has `error != None`;
  summary `n_train_errors == 1`, `n_test_errors == 1`.

- [ ] **Shared model, multiple test sets:** one training run referenced by two test runs on
  different datasets. Assert: both `test_{run_id}.json` files are written; accuracies differ
  (because datasets differ).

- [ ] **Validation: duplicate train run_id** triggers assert before any files are written.

- [ ] **Validation: unknown train_run_id in TestRunConfig** triggers assert.

- [ ] **Serialization round-trip:** results loaded by `load_experiment` equal those returned
  by `run_experiment` (compare field by field).

**Acceptance:** `python src/tests/test_run_experiment.py` exits 0. No real quantum circuits
are executed. Total runtime < 2 seconds.

---

### Step 6 — Update `experiments.ipynb`

Replace all uses of the old API (`ExperimentResult`, old `run_experiment` signature) with the
new `ExperimentConfig`-based pattern. Verify existing experiment results can still be loaded
(they won't be — old JSON format is incompatible, so existing results in `results/` remain
readable only by the old code; new results use the new format).

- [ ] Remove imports of `ExperimentResult`
- [ ] Update `run_experiment` calls to new signature
- [ ] Update result loading to use `load_experiment`
- [ ] Smoke-test: run one small experiment (n4_dense, L=3, 5 epochs) end-to-end from the notebook

---

### Definition of done

The refactor is complete when:

1. `python src/tests/test_exp_serialization.py` passes (Step 2 acceptance).
2. `python src/tests/test_run_experiment.py` passes, with no PennyLane calls and runtime
   under 2 seconds (Step 5 acceptance).
3. The notebook smoke-test (Step 6) produces a correctly structured directory under
   `results/` with all expected files.
4. `max_workers > 1` raises `NotImplementedError` with a clear message.
