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
training progress display.

## 2. Theoretical Background

### Circuit anatomy

The circuit consists of L layers, each a composition of:
1. An **encoding block M** that injects graph information.
2. A **variational block W_j(θ_j)** with trainable parameters.

Initial state: |+⟩^⊗n (Hadamard on each qubit, breaking the trivial fixed
point of the diagonal encoding).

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

where `a, b` are trainable scalars. This is materially important, not
cosmetic: the average magnetization for shallow circuits has compressed
dynamic range, so without affine rescaling the quantum parameters would
have to do double duty (shaping the decision boundary AND scaling to match
±1 labels). The affine layer decouples these concerns, yielding
substantially better convergence.

### Theoretical framing (from project brief PDF)

The expectation value can be expressed as a generalized multivariate Fourier
series in the graph adjacency entries. Frequencies are set by the encoding,
coefficients by the variational unitary and observable. Increasing depth
expands the achievable frequency spectrum (more "expressivity"). This motivates
the comparison of different L values and the FIXED vs VARIED encoding choice.

Permutation equivariance proof (Theory Question 1d in the brief): M and W_j
are each equivariant under qubit permutations — M because H_G depends only
on the edge set (permuted equivariantly), W_j because the shared parameter
makes ⊗_i R_x(θ_j) commute with any permutation operator. The composition
is therefore equivariant; combined with the symmetric observable, the full
model is permutation-INVARIANT (which is the right property for a
graph-level task).

## 3. Circuit Implementation

The circuit lives in `circuit.py`, class `ConnectivityCircuit`. Key points:

### Construction

- `qml.device("default.qubit", wires=n_qubits)` — one device per circuit instance.
- `qml.QNode(self.circuit_fn, dev, diff_method=diff_method, interface="torch")`
  — built once, reused across all forward passes. (`diff_method` defaults to `"adjoint"`.)
- `interface="torch"` is the bridge: PennyLane registers a `torch.autograd.Function`
  so that `loss.backward()` flows gradients into both quantum and classical params.

### Per-layer code structure

```python
# Inside the QNode:
for q in range(n_qubits):
    qml.Hadamard(wires=q)  # |+⟩^⊗n init

for j in range(n_layers):
    # Encoding: M_j with angle = -2 * gamma[j]
    angle = -2.0 * gamma[j]
    for (i, k) in edges:
        qml.IsingZZ(angle, wires=[i, k])

    # Variational: shared theta across qubits
    thetas = self.get_theta_for_layer(j, theta)  # → list of 0-d tensors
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

`gamma` is always in the dict for code uniformity; `requires_grad` is the
single source of truth for what gets optimized. The optimizer is built over
`[p for p in params.values() if p.requires_grad]`, so non-trainable params
are simply not touched.

### Forward and inference helpers

- `circuit.predict(params, edges) -> torch.Tensor`
  — full forward pass with autograd. Returns ŷ as a scalar tensor.
- `circuit.predict_value(params, edges) -> float`
  — wraps `predict` in `torch.no_grad()` and unwraps with `.item()`.
  Use for accuracy computation, plotting, anything not in the training loop.

### Type annotation suppression

PennyLane's gate type stubs don't declare torch.Tensor support, so type checkers
complain on `qml.RX(tensor, wires=q)`. The encoding and variational layer methods
carry `@typing.no_type_check` decorators (not a file-level pragma) to suppress these
warnings. This is a known PennyLane limitation; the gates do accept tensors at runtime.

## 4. Training

The training module is `training.py`.

### Loss

MSE on ±1 labels:
$$ \mathcal{L} = \frac{1}{N} \sum_k (y_k - \hat{y}_k)^2 $$

Chosen over BCE because:
- Output range is naturally [-1, 1] with ±1 targets (no sigmoid needed).
- No log-saturation issues (well-conditioned gradients everywhere).
- Cleaner interaction with parameter-shift gradients should that be needed.

BCE-with-sigmoid is the planned ablation but not yet implemented.

### Optimizer

PyTorch's `torch.optim.Adam`. Default hyperparameters in `TrainingConfig`:
- `learning_rate = 0.05` (typical for VQCs; quantum gradients are bounded so
  higher LR than classical NNs is fine)
- `beta_1 = 0.9`, `beta_2 = 0.999` (defaults)

### Gradient computation

`diff_method="adjoint"` on the QNode. PyTorch's autograd handles the chain
rule across the quantum/classical boundary automatically — call
`loss.backward()` and gradients populate `.grad` on every leaf tensor with
`requires_grad=True`, including those flowing through the QNode.

For hardware comparison runs, swap to `diff_method="parameter-shift"`. The
two methods give identical gradients in expectation; only the cost model
differs (adjoint: one statevector backward pass; parameter-shift: 2P
circuit evaluations).

### Accuracy

```python
def _accuracy(circuit, params, graphs):
    correct = 0
    for g in graphs:
        pred = +1 if circuit.predict_value(params, g.edges) > 0 else -1
        if pred == g.label:
            correct += 1
    return correct / len(graphs)
```

Computed once per epoch on the full train and test sets. `predict_value`
uses `torch.no_grad()` so this is fast (no autograd graph construction).

### Training loop structure (one epoch)

1. `optimizer.zero_grad()`
2. For each graph, compute `(label - ŷ)²` and stack.
3. `loss = stacked.mean()`
4. `loss.backward()` — PennyLane runs adjoint diff once per QNode call in the graph
5. `optimizer.step()`
6. Record loss, train accuracy, test accuracy.

Full-batch GD (no minibatching) — datasets are small enough that minibatching
adds no benefit. tqdm progress bar shows running loss and accuracies.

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

### Generation procedure

- Erdős–Rényi G(n, p): each edge included independently with probability p.
- Edges are sampled directly from a numpy.random.Generator (NOT via networkx's
  seed argument, for clean reproducibility).
- Connectivity check via `nx.is_connected`.
- Rejection-sample until 50/50 balance is achieved (with safety limit on
  total attempts).

### On-disk format

Each dataset lives in `datasets/<name>/`:
- `spec.json` — the DatasetSpec
- `train.json` — list of `{n_nodes, edges, label}`
- `test.json` — same
- `statistics.json` — class balance, mean diameter (conditional on connectedness), mean edge count

Run `python data.py` from project root to (re)generate the full matrix.

### Caveats

- Diameter is undefined for disconnected graphs. Stats report
  `mean_diameter_when_connected`, conditional on connectedness.
- For very large or very small p, rejection sampling can fail (one class
  becomes nearly impossible). The current p values are tuned to work but
  may need adjustment if dataset specs change.

## 6. Code Style and Conventions

The codebase follows these conventions throughout:

1. **Functional + class hybrid.** Stateful things are classes
   (`ConnectivityCircuit` owns the qnode and device). Stateless things are
   functions (`train`, `generate_dataset`, accuracy computation, plotting).

2. **Asserts over exceptions.** This is experiment code, not application
   code. Invalid inputs trigger asserts with brief messages. No elaborate
   error handling.

3. **Typed dataclasses for compound data.** Anything that's a 3+ field tuple
   becomes a `@dataclass`. Enums for finite choice sets (AnsatzType, etc.).
   `frozen=True` on dataclasses that represent static specs.

4. **Dimension assertions on numpy/torch arrays.** When passing arrays
   between functions, shape is asserted at boundaries. Example:
   `assert theta.shape == (n_layers, thetas_per_layer)` before use.

5. **One source of truth.** No redundant configuration. Trainability is
   encoded in `requires_grad`, not in a separate set of trainable keys.
   Parameter shapes derive from `CircuitSpec` via helper methods on enums.

6. **Logging at the experiment layer.** Lower-level modules (circuit,
   training) don't print or log to disk; that's the experiments module's job.
   The one exception is the tqdm progress bar in `train()`, which is opt-in
   via `show_progress=True`.

## 7. Libraries

- **pennylane** — quantum circuit construction and simulation. Device:
  `default.qubit`. Diff method: `adjoint`.
- **pytorch** — autograd backend (via PennyLane's `interface="torch"`) and
  optimizer (`torch.optim.Adam`).
- **numpy** — everything classical: arrays, RNG (`np.random.default_rng`),
  statistics.
- **networkx** — graph generation reference (Erdős–Rényi) and connectivity
  checks.
- **matplotlib.pyplot** — plotting in the notebook.
- **tqdm** (from `tqdm.auto`) — progress bars; works in both Jupyter and
  terminal.
- Standard library: `dataclasses`, `enum`, `pathlib`, `json`, `hashlib`,
  `datetime`.

## 8. Module Layout

```
project_root/
|
|-- CLAUDE.md                           # This file
|-- aqa_miniprojects_qml_2026.pdf       # Original project brief PDF
|
|-- src/
|   |-- data_types.py       # Enums, Graph, Dataset (no dependencies)
|   |-- circuit.py          # ConnectivityCircuit, CircuitSpec
|   |-- training.py         # train(), TrainingConfig, TrainingResult, _accuracy
|   |-- data.py             # generate_dataset, save/load_dataset_split, DEFAULT_DATASET_SPECS
|   |-- exp_utils.py        # run_experiment, ExperimentResult, save/load_result
|   |-- debug_circuit.py    # standalone script: renders circuits to PNG + smoke tests
|   |-- experiments.ipynb   # Jupyter notebook: run experiments + matplotlib plotting
|   \-- tests/
|       |-- perm.py         # Manual check of adjacency matrix permutation
|       \-- param_growth.py # Plot equations-vs-parameters for expressivity analysis
|
|-- datasets/               # generated dataset files (subset of all datasets listed here)
|   |-- n4_dense/
|   |   |-- spec.json       # DatasetSpec (reproducibility)
|   |   |-- statistics.json # precomputed statistics (class balance, diameters, edge counts)
|   |   |-- test.json       # test set
|   |   \-- train.json      # training set
|   |-- n4_sparse/ ...
|   |-- n6_dense/  ...
|   \-- ... more sets
|
|-- results/               # ExperimentResult JSON files; filename = {timestamp}_{dataset}_{config_hash}.json
|   |-- 20260509_224359_n4_dense_train_cbc46b62.json
|   |-- 20260509_233252_n6_sparse_train_91f9728c.json
|   |-- 20260509_234431_n6_sparse_train_b58efefc.json
|   \-- ... more results
|
|-- report/                 # Typst project report (see Section 12)
|   |-- theoretical.typ     # Answers to theoretical questions 1–3
|   \-- training.typ        # Training setup, circuit construction, gradient formulas
\
```

**Dependency graph:**
`data_types` → `{circuit, data}` → `training` → `exp_utils` → `experiments.ipynb`

Note: `exp_utils` also imports directly from `data` (for graph serialization helpers)
and from `circuit` (for `AnsatzType`/`ReuploadingType` during deserialization).
There is no `plots.py` module — all plotting is done inline in `experiments.ipynb`.


## 9. Public Interface

### `data_types.py`

```python
class AnsatzType(Enum):
    ONE_AXIS = "rx"     # W = Rx(theta) on each qubit
    TWO_AXIS = "rx_ry"  # W = Rx(theta_1) Ry(theta_2) on each qubit
    def thetas_per_layer(self) -> int: ...

class ReuploadingType(Enum):
    FIXED = "fixed"     # M = e^(i H_G), no trainable gamma
    VARIED = "varied"   # M_j = e^(i gamma_j H_G), trainable gamma_j
    def has_gamma(self) -> bool: ...

EdgeList = tuple[tuple[int, int], ...]   # sorted, deduplicated

@dataclass(frozen=True)
class Graph:
    n_nodes: int
    edges: EdgeList
    label: int  # -1 connected, +1 disconnected

    @staticmethod
    def create(n_nodes: int, edges: EdgeList, connected: bool) -> "Graph": ...
    def is_connected(self) -> bool: ...

@dataclass
class Dataset:
    name: str
    graphs: list[Graph]
    metadata: dict
```

### `circuit.py`

```python
@dataclass(frozen=True)
class CircuitSpec:
    n_qubits: int
    n_layers: int
    ansatz: AnsatzType
    reuploading: ReuploadingType

class ConnectivityCircuit:
    def __init__(self, spec: CircuitSpec,
                 diff_method: str = "adjoint"): ...

    def initialize_parameters(self, seed: int) -> dict[str, torch.Tensor]: ...

    def predict(self, params: dict, edges: EdgeList) -> torch.Tensor:
        """Forward pass with autograd. Returns ŷ as scalar tensor."""

    def predict_value(self, params: dict, edges: EdgeList) -> float:
        """Forward pass without autograd. Returns ŷ as Python float.
        Use for accuracy, plotting, anything outside the training loop."""

    def print_circuit(self, params: dict, edges: EdgeList,
                      output_path: str) -> None:
        """Render circuit to PNG via qml.draw_mpl, for debugging."""
```

### `training.py`

```python
@dataclass
class TrainingConfig:
    n_qubits: int
    n_layers: int
    ansatz: AnsatzType
    reuploading: ReuploadingType
    n_epochs: int
    learning_rate: float
    seed: int
    beta_1: float = 0.9
    beta_2: float = 0.999

@dataclass
class TrainingResult:
    config: TrainingConfig
    final_params: dict[str, np.ndarray]
    loss_history: np.ndarray              # shape (n_epochs,)
    train_accuracy_history: np.ndarray    # shape (n_epochs,)
    test_accuracy_history: np.ndarray     # shape (n_epochs,) or zeros if no test set

def train(
    config: TrainingConfig,
    train_data: Dataset,
    test_data: Dataset | None = None,
    show_progress: bool = True,
) -> TrainingResult: ...
```

### `data.py`

```python
class GeneratorType(Enum):

@dataclass(frozen=True)
class DatasetSpec:
    name: str
    n_nodes: int
    n_train: int
    n_test: int
    generator: GeneratorType
    generator_params: dict
    seed: int

def generate_dataset(spec: DatasetSpec) -> tuple[Dataset, Dataset, dict]:
    """Returns (train_dataset, test_dataset, statistics_dict)."""

def save_dataset_split(train: Dataset, test: Dataset, spec: DatasetSpec,
                       statistics: dict, output_dir: str | Path) -> None: ...

def load_dataset_split(input_dir: str | Path) -> tuple[Dataset, Dataset, DatasetSpec]: ...

# Module-level constant
DEFAULT_DATASET_SPECS: list[DatasetSpec]
```

### `exp_utils.py`

```python
@dataclass
class ExperimentResult:
    experiment_id: str          # timestamp + config hash
    timestamp: str              # ISO 8601
    config: TrainingConfig
    train_data: Dataset         # echoed for traceability
    test_data: Dataset | None
    training_result: TrainingResult

def run_experiment(
    config: TrainingConfig,
    train_data: Dataset,
    test_data: Dataset | None = None,
    save_dir: str | Path | None = None,
    show_progress: bool = True,
    verbose: bool = True,
) -> ExperimentResult: ...

def save_result(result: ExperimentResult, path: str | Path) -> None: ...
def load_result(path: str | Path) -> ExperimentResult: ...
```

### Plotting

There is no standalone `plots.py` module. All matplotlib plotting functions
(loss curves, accuracy curves, prediction scatter) are defined and called inline
in `experiments.ipynb`. To reproduce plots, run the relevant notebook cells.

## 10. Current State and Open Work

**Implemented and working:**
- Circuit construction (both ansätze, both reuploading types).
- Training loop with Adam, PyTorch autograd, tqdm progress.
- Dataset generation (6 specs, balanced).
- Single-experiment runner with JSON serialization.
- Basic plotting (loss, accuracy curves, prediction scatter) in the notebook.
- `debug_circuit.py`: renders circuits to PNG + forward/backward smoke tests.
- `tests/perm.py`: manual adjacency permutation check.
- `tests/param_growth.py`: expressivity plot (equations vs parameters).
- Report: theoretical questions 1–3 (see Section 12 for status).
- Report: training setup, gradient formulas (`training.typ`).

**Not yet implemented / incomplete:**
- Theoretical question 1 proof is cut off mid-sentence in `theoretical.typ`
  (derivation of polynomial family is unfinished).
- `training.typ` Results section has the accuracy definition but no actual
  numbers or figures yet.
- BCE loss ablation.
- Parameter-shift gradient comparison (hardware-feasibility run).
- Multi-experiment sweeps (different dataset specs side by side, comparison plots).
- Experiments beyond n4_dense and n6_sparse (see Section 12 for what exists).

**Open design questions:**
- Whether to extend `Dataset` to natively hold train/test splits (currently
  passed as separate Dataset objects).

## 11. Quick Start for Next Conversation

```python
# In experiments.ipynb (src/ is the cwd when running the notebook)
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))  # src/ is already on the path in the notebook

from data import load_dataset_split
from training import TrainingConfig
from data_types import AnsatzType, ReuploadingType
from exp_utils import run_experiment

train_data, test_data, _ = load_dataset_split("../datasets/n4_dense")

config = TrainingConfig(
    n_qubits=4, n_layers=3,
    ansatz=AnsatzType.TWO_AXIS,
    reuploading=ReuploadingType.VARIED,
    n_epochs=200, learning_rate=0.05, seed=0,
)

result = run_experiment(config, train_data, test_data, save_dir="../results/")
# Plotting is done inline in the notebook cells
```

The existing result `20260509_224359_n4_dense_train_cbc46b62.json`
(n4_dense, TWO_AXIS, VARIED, L=3, 50 epochs) already achieves 100% train and
test accuracy — this is the reference "it works" baseline.

## 12. Report Content and Experimental Results

### Typst report files

**`report/theoretical.typ`** answers the three theoretical questions from the
project brief:

- **Question 1** (polynomial structure): Shows that $h_k(M)$ is a degree-$k$
  multivariate polynomial in the entries of $M$ by inserting resolutions of
  identity. The derivation in the file is partially written — the conclusion
  is cut off mid-sentence.
- **Question 2** (expressivity): Complete. Compares the number of trainable
  parameters ($n \cdot k$, where $n = 4^q$) against the dimension of the
  degree-$k$ polynomial target space $\binom{n+k-1}{k}$. Shows that for
  large $n$ and small $k$ (the relevant regime), the model is far from
  maximally expressive — the underdetermination ratio grows as $n^{k-1}/(k \cdot k!)$.
  The companion script `src/tests/param_growth.py` generates the
  `eqs_vs_params.png` plot (equations vs. parameters on a log scale, $q=5$,
  $k = 1\ldots10$).
- **Question 3** (equivariance): Complete. Defines equivariant quantum graph
  circuits (EQGCs) and equivariantly diagonalizable unitary QGCs (EDU-QGCs).
  An EDU-QGC is a composition of node layers ($V^{\otimes |\mathcal{V}|}$) and
  edge layers ($\prod_{(j,k)\in\mathcal{E}} U_{j,k}$), where each $U_{j,k}$
  is an equivariantly diagonalizable unitary (EDU) of the form
  $(W \otimes W) D (W^\dagger \otimes W^\dagger)$.

**`report/training.typ`** covers the training setup:
- Circuit construction: initial state $|+\rangle^{\otimes n}$, encoding block
  $M(A) = \prod_{A_{ij}=1} e^{i\sigma_z^i\sigma_z^j}$, variational block
  (single-axis and two-axis ansätze), observable.
- Loss function: MSE with affine readout $\hat{y} = a\langle O\rangle + b$.
- Gradient formulas: chain-rule expressions for $\partial\mathcal{L}/\partial\theta$,
  $\partial\mathcal{L}/\partial a$, $\partial\mathcal{L}/\partial b$ (for
  documentation; actual gradients computed by PyTorch autograd).
- Results section: accuracy definition stated, but no actual numbers or
  figures filled in yet.

### Completed experiments (in `results/`)

| File | Dataset | Ansatz | L | Epochs | Final loss | Train acc | Test acc |
|------|---------|--------|---|--------|------------|-----------|----------|
| `20260509_224359_n4_dense_train_cbc46b62.json` | n4_dense | TWO_AXIS, VARIED | 3 | 50 | 0.0242 | 1.000 | 1.000 |
| `20260509_233252_n6_sparse_train_91f9728c.json` | n6_sparse | TWO_AXIS, VARIED | 6 | 50 | 0.2906 | 0.925 | 0.925 |
| `20260509_234431_n6_sparse_train_b58efefc.json` | n6_sparse | TWO_AXIS, VARIED | 8 | 50 | 0.2919 | 0.950 | 0.950 |
| `20260510_000721_n6_sparse_train_e1e25795.json` | n6_sparse | TWO_AXIS, VARIED | 8 | 100 | 0.2083 | 0.958 | 0.950 |

n4_dense is solved perfectly at L=3. n6_sparse is harder — still converging
at 95% with L=8 and 100 epochs. No results yet for n4_sparse, n6_dense, n8_*,
or any ONE_AXIS / FIXED runs.
