# Quantum Graph Connectivity Classifier — Project Brief

## 1. Project Overview

This is a coursework/research project on quantum machine learning, specifically
training a variational quantum circuit (VQC) to classify graph connectivity:
given an adjacency matrix of an undirected graph, decide whether the graph is
connected or disconnected.

**Task:** binary classification on graphs.
- Label `-1` → connected
- Label `+1` → disconnected

**Approach:** an equivariant data-reuploading quantum classifier. The graph
adjacency is encoded into the quantum state via an Ising-type Hamiltonian
evolution; a variational ansatz with shared per-layer parameters processes
the encoded state; a permutation-invariant observable yields a prediction.
Permutation equivariance is a built-in inductive bias: relabeling the graph's
nodes does not change the output.

**Implementation:** PennyLane for the quantum circuit, PyTorch as the
autograd/optimizer backend (via `interface="torch"`), NetworkX for graph
generation, NumPy for everything classical, Matplotlib for plots, tqdm for
sequential training progress display.

## 2. Theoretical Background

### Circuit anatomy

The circuit consists of L layers, each a composition of:
1. An **encoding block M** that injects graph information.
2. A **variational block W_j(θ_j)** with trainable parameters.

Initial state: |+⟩^⊗n (Hadamard on each qubit).

### Encoding block

$$ M = e^{i H_G}, \quad H_G = \sum_{(i,j) \in E} \sigma_z^i \sigma_z^j $$

All summands commute (diagonal in computational basis), so:
$$ M = \prod_{(i,j) \in E} e^{i \sigma_z^i \sigma_z^j} $$

**No Trotter error.** Implemented as one `qml.IsingZZ` gate per edge. Note
the PennyLane convention `IsingZZ(φ) = exp(-i φ σ_z σ_z / 2)`, so to get
`exp(+i γ σ_z σ_z)` per edge, pass angle `-2.0 * γ` to `IsingZZ`.

Two encoding variants:
- **FIXED** (`ReuploadingType.FIXED`): same M every layer, γ = 1.0 constant.
- **VARIED** (`ReuploadingType.VARIED`): M_j = exp(i γ_j H_G) with trainable γ_j per layer.

### Variational block

Two ansatz variants, both with **shared parameters across qubits** (this
shared-parameter property is what makes the circuit permutation-equivariant):

- **ONE_AXIS** (`AnsatzType.ONE_AXIS`): `W_j = ⊗_i R_x(θ_j)`, 1 parameter per layer.
- **TWO_AXIS** (`AnsatzType.TWO_AXIS`): `W_j = ⊗_i R_x(θ_j^(1)) R_y(θ_j^(2))`, 2 parameters per layer.

### Observable

Permutation-invariant average magnetization:
$$ \langle O \rangle = \frac{1}{n} \sum_i \langle \sigma_z^i \rangle \in [-1, 1] $$

### Affine readout

The model output is:
$$ \hat{y} = a \cdot \langle O \rangle + b $$

where `a, b` are trainable scalars. This decouples the decision boundary from
scaling, yielding substantially better convergence than raw ⟨O⟩.

### Theoretical framing

The expectation value is a generalized multivariate Fourier series in the
adjacency entries. Increasing depth expands the achievable frequency spectrum
(more expressivity). This motivates comparing different L values and the
FIXED vs VARIED encoding choice.

Permutation equivariance (Theory Question 1d): M and W_j are each equivariant
under qubit permutations — M because H_G depends only on the edge set, W_j
because shared parameters make ⊗_i R_x(θ_j) commute with any permutation.
Combined with the symmetric observable, the full model is permutation-INVARIANT.

## 3. Circuit Implementation

The circuit lives in `circuit.py`, class `ConnectivityCircuit`. Key points:

### Construction

- `qml.device("default.qubit", wires=n_qubits)` — one device per circuit instance.
- `qml.QNode(self.circuit_fn, dev, diff_method=diff_method, interface="torch")`
  — built once, reused across all forward passes. (`diff_method` defaults to `"adjoint"`.)

### Per-layer code structure

```python
for q in range(n_qubits):
    qml.Hadamard(wires=q)

for j in range(n_layers):
    angle = -2.0 * gamma[j]
    for (i, k) in edges:
        qml.IsingZZ(angle, wires=[i, k])
    thetas = self.get_theta_for_layer(j, theta)
    for q in range(n_qubits):
        qml.RX(thetas[0], wires=q)
        if ansatz == AnsatzType.TWO_AXIS:
            qml.RY(thetas[1], wires=q)

return [qml.expval(qml.Z(wires=i)) for i in range(n_qubits)]
```

### Parameter dict

`initialize_parameters(seed)` returns a `dict[str, torch.Tensor]`:

```python
{
    "theta": torch.Tensor of shape (n_layers, thetas_per_layer), requires_grad=True
    "gamma": torch.Tensor of shape (n_layers,), requires_grad=(reuploading == VARIED)
    "a":     torch.Tensor scalar, requires_grad=True
    "b":     torch.Tensor scalar, requires_grad=True
}
```

`gamma` is always present; `requires_grad` is the single source of truth for
what gets optimized. The optimizer is built over
`[p for p in params.values() if p.requires_grad]`.

### Forward and inference helpers

- `circuit.predict(params, edges) -> torch.Tensor` — forward pass with autograd.
- `circuit.predict_value(params, edges) -> float` — wraps `predict` in
  `torch.no_grad()`. Use for accuracy computation, plotting.

### Type annotation suppression

PennyLane gate stubs don't declare `torch.Tensor` support. Encoding and
variational layer methods carry `@typing.no_type_check` decorators.

## 4. Training

The training module is `training.py`.

### Loss

MSE on ±1 labels: $\mathcal{L} = \frac{1}{N} \sum_k (y_k - \hat{y}_k)^2$

Full-batch GD — datasets are small enough that minibatching adds no benefit.

### Optimizer

PyTorch `torch.optim.Adam`. Defaults: `learning_rate=0.05`, `beta_1=0.9`,
`beta_2=0.999`.

### Gradient computation

`diff_method="adjoint"` on the QNode. `loss.backward()` flows gradients
through the quantum/classical boundary automatically.

### Epoch callback

`train()` accepts an optional `epoch_callback: EpochCallback | None` — a
`Callable[[int, float, float], None]` fired as `(epoch_idx, loss, train_acc)`
at the end of each epoch. Used by `exp_utils` for per-epoch reporting hooks.

## 5. Data Generation

Module: `data.py`. Module-level constant `DEFAULT_DATASET_SPECS` defines the
standard matrix of 6 datasets:

| Name | n_nodes | edge prob p | Notes |
|------|---------|-------------|-------|
| n4_sparse | 4 | 0.40 | small graphs near connectivity threshold |
| n4_dense  | 4 | 0.70 | mostly connected, easy classification |
| n6_sparse | 6 | 0.30 | |
| n6_dense  | 6 | 0.55 | |
| n8_sparse | 8 | 0.25 | at the connectivity threshold ln(n)/n ≈ 0.26 |
| n8_dense  | 8 | 0.45 | |

Each dataset is 120 train + 40 test graphs. Class balance is enforced
(50/50) via rejection sampling.

### On-disk format

Each dataset lives in `datasets/<name>/`:
- `spec.json` — the DatasetSpec
- `train.json` — list of `{n_nodes, edges, label}`
- `test.json` — same
- `statistics.json` — `generated_at` (ISO timestamp), class balance,
  `mean_diameter_when_connected`, mean edge count

Run `python data.py` from project root to (re)generate the full matrix.

## 6. Code Style and Conventions

1. **Functional + class hybrid.** Stateful things are classes
   (`ConnectivityCircuit` owns the qnode and device). Stateless things are
   functions (`train`, `generate_dataset`, accuracy computation, plotting).

2. **Asserts over exceptions.** Invalid inputs trigger asserts. No elaborate
   error handling — this is experiment code.

3. **Typed dataclasses for compound data.** Anything that's a 3+ field tuple
   becomes a `@dataclass`. Enums for finite choice sets. `frozen=True` on
   dataclasses that represent static specs.

4. **Dimension assertions on numpy/torch arrays.** Shape is asserted at
   boundaries: `assert theta.shape == (n_layers, thetas_per_layer)`.

5. **One source of truth.** Trainability encoded in `requires_grad`, not a
   separate key set. Parameter shapes derive from `CircuitSpec`.

6. **Logging at the experiment layer.** `circuit.py` and `training.py` don't
   print. `exp_utils` prints per-run completion lines and the final summary.
   The tqdm progress bar in `train()` is opt-in via `show_progress=True` and
   is only used in sequential mode.

## 7. Environment

All Python commands must use the project virtualenv:

```
/home/blaze/.venvs/pennylane/bin/python3
```

In the terminal: prefix scripts with that interpreter or activate the venv first.
In Claude Code bash calls: always use the full path above rather than `python3`.

## 8. Libraries

- **pennylane** — quantum circuit construction and simulation.
- **pytorch** — autograd backend and optimizer.
- **numpy** — classical arrays, RNG, statistics.
- **networkx** — Erdős–Rényi generation, connectivity checks.
- **matplotlib** — plotting via `plots.py`.
- **tqdm** (from `tqdm.auto`) — sequential training progress bars.
- Standard library: `dataclasses`, `enum`, `pathlib`, `json`, `datetime`,
  `concurrent.futures`.

## 9. Module Layout

```
project_root/
|-- CLAUDE.md
|-- aqa_miniprojects_qml_2026.pdf       # Original project brief PDF
|
|-- src/
|   |-- data_types.py       # Enums, Graph, Dataset (no dependencies)
|   |-- circuit.py          # ConnectivityCircuit, CircuitSpec
|   |-- training.py         # train(), TrainingConfig, TrainingResult, EpochCallback
|   |-- data.py             # generate_dataset, save/load_dataset_split
|   |-- exp_utils.py        # run_experiment, load_experiment, result/config types
|   |-- plots.py            # plot_loss_curve, plot_accuracy_curves, plot_predictions,
|   |                       #   plot_summary, plot_variance, save_plot
|   |-- debug_circuit.py    # standalone: renders circuits to PNG + smoke tests
|   |-- experiments.ipynb   # run experiments, load results, call plots.py
|   \-- tests/
|       |-- test_run_experiment.py  # 18 integration tests for exp_utils
|       |-- perm.py                 # manual adjacency permutation check
|       \-- param_growth.py         # expressivity plot (equations vs parameters)
|
|-- datasets/
|   |-- n4_dense/  {spec,statistics,train,test}.json
|   |-- n4_sparse/ ...
|   |-- n6_dense/  ...
|   \-- n6_sparse/ ...
|
|-- results/
|   \-- {experiment_id}/             # e.g. n4_dense_l3_20260512_123456/
|       |-- experiment_config.json
|       |-- experiment_summary.json
|       |-- train_{run_id}.json      # one file per training run
|       |-- test_{run_id}.json       # one file per test run
|       \-- plots/
|           \-- {name}.svg           # saved by save_plot()
|
|-- report/
|   |-- theoretical.typ
|   \-- training.typ
```

**Dependency graph:**
`data_types` → `{circuit, data}` → `training` → `exp_utils` → `experiments.ipynb`
`plots.py` depends on `data_types` and `exp_utils` result types.

## 10. Public Interface

### `data_types.py`

```python
class AnsatzType(Enum):
    ONE_AXIS = "rx"     # W = Rx(theta) on each qubit
    TWO_AXIS = "rx_ry"  # W = Rx(theta_1) Ry(theta_2) on each qubit
    def thetas_per_layer(self) -> int: ...

class ReuploadingType(Enum):
    FIXED = "fixed"
    VARIED = "varied"
    def has_gamma(self) -> bool: ...

EdgeList = tuple[tuple[int, int], ...]

@dataclass(frozen=True)
class Graph:
    n_nodes: int; edges: EdgeList; label: int  # -1=connected, +1=disconnected

@dataclass
class Dataset:
    name: str; graphs: list[Graph]; metadata: dict
```

### `circuit.py`

```python
class ConnectivityCircuit:
    def __init__(self, spec: CircuitSpec, diff_method: str = "adjoint"): ...
    def initialize_parameters(self, seed: int) -> dict[str, torch.Tensor]: ...
    def predict(self, params, edges) -> torch.Tensor: ...       # with autograd
    def predict_value(self, params, edges) -> float: ...        # no_grad, for eval
    def predict_label(self, params, edges) -> int: ...          # no_grad, just the sign, for eval
    def print_circuit(self, params, edges, output_path) -> None: ...
```

### `training.py`

```python
EpochCallback = Callable[[int, float, float], None]  # (epoch_idx, loss, train_acc)

@dataclass
class TrainingConfig:
    n_qubits: int; n_layers: int
    ansatz: AnsatzType; reuploading: ReuploadingType
    n_epochs: int; learning_rate: float; seed: int
    beta_1: float = 0.9; beta_2: float = 0.999

@dataclass
class TrainingResult:
    config: TrainingConfig
    final_params: dict[str, np.ndarray]
    loss_history: np.ndarray            # shape (n_epochs,)
    train_accuracy_history: np.ndarray  # shape (n_epochs,)
    test_accuracy_history: np.ndarray   # shape (n_epochs,) or zeros

def train(
    config: TrainingConfig,
    train_data: Dataset,
    test_data: Dataset | None = None,
    show_progress: bool = True,
    epoch_callback: EpochCallback | None = None,
) -> TrainingResult: ...
```

### `data.py`

```python
def generate_dataset(spec: DatasetSpec) -> tuple[Dataset, Dataset, dict]:
    """Returns (train, test, statistics). statistics includes 'generated_at'."""

def save_dataset_split(train, test, spec, statistics, output_dir) -> None: ...
def load_dataset_split(input_dir) -> tuple[Dataset, Dataset, DatasetSpec]: ...

DEFAULT_DATASET_SPECS: list[DatasetSpec]
```

### `exp_utils.py`

```python
# --- Config types (frozen dataclasses) ---

@dataclass(frozen=True)
class TrainingRunConfig:
    run_id: str               # unique within experiment
    training_config: TrainingConfig
    dataset_name: str         # key under datasets/ (e.g. "n4_dense")

@dataclass(frozen=True)
class TestRunConfig:
    run_id: str
    train_run_id: str         # references TrainingRunConfig.run_id
    dataset_name: str

@dataclass(frozen=True)
class ExperimentConfig:
    name: str; description: str
    train_runs: list[TrainingRunConfig]
    test_runs: list[TestRunConfig]

# --- Result types ---

@dataclass
class TrainingRunResult:
    run_id: str; experiment_id: str; timestamp: str
    duration_seconds: float; config: TrainingRunConfig
    final_params: dict[str, np.ndarray]
    loss_history: np.ndarray; train_accuracy_history: np.ndarray
    error: str | None       # None on success

@dataclass
class TestRunResult:
    run_id: str; experiment_id: str; timestamp: str
    duration_seconds: float; config: TestRunConfig
    n_correct: int; n_total: int; accuracy: float
    error: str | None

@dataclass
class ExperimentSummary:
    experiment_id: str        # "{name}_{YYYYMMDD_HHMMSS}"
    experiment_name: str; scheduled_time: str
    duration_seconds: float
    n_train_runs: int; n_test_runs: int
    n_train_errors: int; n_test_errors: int
    failed_train_run_ids: list[str]; failed_test_run_ids: list[str]

# --- Orchestration ---

def run_experiment(
    config: ExperimentConfig,
    datasets_dir: str | Path,
    results_dir: str | Path,
    train_fn: TrainFn = train,        # inject mock for tests
    max_workers: int | None = None,   # None or 1 → sequential; >1 → parallel
    show_progress: bool = True,       # tqdm bars, sequential mode only
    verbose: bool = True,             # print per-run completion lines + summary
) -> ExperimentSummary: ...

def load_experiment(
    experiment_dir: str | Path,
) -> tuple[ExperimentConfig, ExperimentSummary,
           list[TrainingRunResult], list[TestRunResult]]: ...
```

Parallelism: training runs are independent within the phase; `ProcessPoolExecutor`
is used when `max_workers > 1`. Test runs start only after all training is done
(they depend on trained params). In parallel mode tqdm is suppressed; a line is
printed to stdout as each run completes.

Results are written to `results_dir/{experiment_id}/` with one JSON per run.

### `plots.py`

```python
# Load in notebook with %autoreload 2 so edits take effect without restart.

def plot_loss_curve(train_result: TrainingRunResult, ax=None) -> Axes: ...
def plot_accuracy_curves(train_result, test_result=None, ax=None) -> Axes: ...
def plot_predictions(train_result, test_data: Dataset, ax=None) -> Axes: ...
def plot_summary(train_result, test_result, test_data) -> Figure: ...
    # 3-panel: loss curve, accuracy curve, prediction scatter

def plot_variance(
    train_results: list[TrainingRunResult],
    test_results: list[TestRunResult],
) -> Figure: ...
    # 3-panel: loss curves ± std, train accuracy ± std, final test acc per seed

def save_plot(
    fig: Figure,
    summary: ExperimentSummary,
    name: str,
    results_dir: str | Path = "../results",
) -> Path:
    """Save to <results_dir>/<experiment_id>/plots/<name>.svg. Path fully inferred."""
```

## 11. Current State and Open Work

**Implemented and working:**
- Circuit construction (both ansätze, both reuploading types).
- Training loop with Adam, PyTorch autograd, tqdm (sequential) progress.
- Dataset generation (6 specs, balanced, `generated_at` timestamp in stats).
- Multi-run experiment orchestration with parallel training (`exp_utils.py`).
- `plots.py` module with 5 plot functions + `save_plot` utility.
- `tests/test_run_experiment.py`: 18 integration tests (serial + parallel).
- `debug_circuit.py`: renders circuits to PNG + forward/backward smoke tests.
- Report: theoretical questions 1–3, training setup + gradient formulas.

**Not yet implemented / incomplete:**
- Theoretical question 1 proof cut off mid-sentence in `theoretical.typ`.
- `training.typ` Results section: accuracy definition stated, no numbers/figures.
- BCE loss ablation.
- Parameter-shift gradient comparison (hardware-feasibility run).
- Experiments on n4_sparse, n6_dense, n8_*, ONE_AXIS, FIXED variants.

## 12. Quick Start for Next Conversation

```python
# experiments.ipynb — src/ is the cwd when running the notebook
%load_ext autoreload
%autoreload 2

from data import load_dataset_split
from training import TrainingConfig
from data_types import AnsatzType, ReuploadingType
from exp_utils import ExperimentConfig, TrainingRunConfig, TestRunConfig
from exp_utils import run_experiment, load_experiment
from plots import plot_summary, plot_variance, save_plot

# Single run
exp_config = ExperimentConfig(
    name="n4_dense_l3",
    description="n4_dense, TWO_AXIS VARIED, L=3",
    train_runs=[TrainingRunConfig(
        run_id="L3_s0",
        training_config=TrainingConfig(
            n_qubits=4, n_layers=3,
            ansatz=AnsatzType.TWO_AXIS, reuploading=ReuploadingType.VARIED,
            n_epochs=50, learning_rate=0.05, seed=0,
        ),
        dataset_name="n4_dense",
    )],
    test_runs=[TestRunConfig(run_id="L3_s0", train_run_id="L3_s0", dataset_name="n4_dense")],
)
summary = run_experiment(exp_config, datasets_dir="../datasets", results_dir="../results")

# Load + plot
_, _, train_results, test_results = load_experiment(f"../results/{summary.experiment_id}")
fig = plot_summary(train_results[0], test_results[0], load_dataset_split("../datasets/n4_dense")[1])
save_plot(fig, summary, "summary")

# Multi-seed variance run (parallel)
summary_var = run_experiment(variance_config, "../datasets", "../results", max_workers=10)
_, _, tr, tsr = load_experiment(f"../results/{summary_var.experiment_id}")
fig = plot_variance(sorted(tr, key=lambda r: r.run_id), sorted(tsr, key=lambda r: r.run_id))
save_plot(fig, summary_var, "variance")
```

## 13. Report Content and Experimental Results

### Typst report files

**`report/theoretical.typ`** answers the three theoretical questions:
- **Q1** (polynomial structure): Derivation partially written — conclusion cut off.
- **Q2** (expressivity): Complete. Shows model is far from maximally expressive;
  underdetermination ratio grows as $n^{k-1}/(k \cdot k!)$.
- **Q3** (equivariance): Complete. Defines EQGCs and EDU-QGCs.

**`report/training.typ`**: circuit construction, loss, gradient formulas.
Results section: accuracy definition stated, no numbers filled in yet.

### Completed experiments (in `results/`)

| Experiment                              | Dataset   | Ansatz           | L   | Epochs | Train acc | Test acc                 |
| --------------------------------------- | --------- | ---------------- | --- | ------ | --------- | ------------------------ |
| `n4_dense_l3_*`                         | n4_dense  | TWO_AXIS, VARIED | 3   | 50     | 1.000     | 1.000                    |
| `n6_sparse_variance_l8_20260512_132225` | n6_sparse | TWO_AXIS, VARIED | 8   | 100    | ~0.975    | 0.969 ± 0.013 (10 seeds) |
| `n6_sparse_variance_l8_20260512_151430` | n6_sparse | TWO_AXIS, VARIED | 8   | 200    | ~0.985    | 0.979 ± 0.014 (15 seeds) |

n4_dense is solved perfectly at L=3. n6_sparse with L=8 achieves ~97% mean
test accuracy across 10 seeds (range 0.945–0.990).
