# Quantum Graph Connectivity Classifier — Project Brief

## 0. Directives for Claude

- **Never modify `results/` or `datasets/` directly.** These are the canonical
  experiment outputs. Don't ever run `data.py` main function on your own.
- **Prefer LaTeX / code blocks over Unicode symbols** in this document and in
  generated files. Greek letters and math operators inside prose are fine
  rendered as `$...$`; raw `θ`, `γ`, `⟨...⟩` etc. should be avoided.
- **Keep this document concise.** It is an entry point, not a textbook.
  Defer to source code (`src/*.py`), report sources (`report/*.typ`), and
  the docs index in §13 for detail.
- Avoid using line breaks at all inside paragraphs to split long lines. Long lines are split automatically by the editor by using word wrap. Don't split lines in any .md and .typ file. Only split line in source code files.
- **Source-of-truth precedence when something disagrees:**
  source code > `results/` and `datasets/` > recent analysis docs
  (`rq1_hard_test_analysis.md`, `rq4_analysis.md`, `rq3_specification.md`)
  > this `CLAUDE.md` > older docs (`experiment_plan.md`,
  `research_questions.md`, `data_gen_refactor.md`,
  `experiment_orchestration.md`).
- **Python interpreter:** always invoke
  `/home/blaze/.venvs/pennylane/bin/python3` (the project virtualenv).

## 1. Table of Contents

1. Project Overview                        — §2
2. Theoretical background and circuit      — §3
3. Training                                — §4
4. Data generation                         — §5
5. Code style and conventions              — §6
6. Module layout                           — §7
7. Public interface                        — §8
8. Experiments and research questions      — §9
9. State of research questions             — §10
10. Open work                               — §11
11. Notebook (`experiments.ipynb`) layout   — §12
12. Index of docs (and what is outdated)    — §13

## 2. Project Overview

A coursework / research project on quantum machine learning. We train a
permutation-equivariant variational quantum circuit (VQC) to classify
graph connectivity: given the edge set of an undirected graph on $n$
nodes, decide whether the graph is connected or disconnected.

**Task:** binary classification on graphs.
- Label `-1` -> connected
- Label `+1` -> disconnected

**Approach:** an equivariant data-reuploading classifier. The adjacency is
encoded into the quantum state via an Ising-type Hamiltonian evolution; a
variational ansatz with shared per-layer parameters processes the encoded
state; a permutation-invariant observable yields the prediction.
Permutation equivariance is a built-in inductive bias: relabelling nodes
does not change the output.

**Stack:** PennyLane (circuits), PyTorch as the autograd/optimizer backend
(via `interface="torch"`), NetworkX (graph generation, connectivity,
diameter), NumPy, Matplotlib, tqdm.

## 3. Theoretical Background and Circuit

### 3.1 Anatomy

The circuit has $L$ layers; each layer applies an **encoding block $M$**
followed by a **variational block $W_j(\theta_j)$**. Initial state is
$\ket{+}^{\otimes n}$ (Hadamard on each qubit) because the encoding is
diagonal in the computational basis and would leave $\ket{0}^{\otimes n}$
invariant.

### 3.2 Encoding block

$$ M = e^{i \gamma H_G}, \quad H_G = \sum_{(i,j) \in E} \sigma_z^i \sigma_z^j $$

All summands commute (diagonal), so

$$ M = \prod_{(i,j) \in E} e^{i \gamma\, \sigma_z^i \sigma_z^j}. $$

No Trotter error. Implemented as one `qml.IsingZZ` per edge.
PennyLane convention is `IsingZZ(phi) = exp(-i phi sigma_z sigma_z / 2)`,
so each edge is invoked with angle `-2.0 * gamma` to realize
`exp(+i gamma sigma_z sigma_z)`.

Two encoding variants (`ReuploadingType`):

- `FIXED`: $\gamma = 1$ every layer, not trained (`requires_grad=False`).
- `VARIED`: $\gamma_j$ trainable per layer.

### 3.3 Variational block

`AnsatzType` — three options, all with **shared parameters across qubits**
within a layer (this is what makes the layer permutation-equivariant):

- `ONE_AXIS`:   $W_j = \bigotimes_i R_x(\theta_j)$ — 1 parameter/layer.
- `TWO_AXIS`:   $W_j = \bigotimes_i R_x(\theta_j^{(1)}) R_y(\theta_j^{(2)})$ — 2 params/layer.
- `THREE_AXIS`: $W_j = \bigotimes_i R_x R_y R_z$ — 3 params/layer.

`AnsatzType.thetas_per_layer()` returns the per-layer count.

**Two empirical structural results (see `rq4_analysis.md`):**

- `ONE_AXIS` is degenerate. Because $R_x$ acting on $\ket{+}$ produces
  only phase changes for the IsingZZ encoding to act on, and the
  measurement $\langle \sigma_z \rangle$ depends on magnitudes only,
  the model output is identically zero (to machine precision) for every
  input graph. Loss is exactly $1.0$ and never decreases. Treat
  `ONE_AXIS` as a known-bad baseline, not a viable ansatz.
- Adding $R_z$ to $R_x R_y$ does not enlarge the function family because
  $R_z$ commutes with the diagonal encoding. `THREE_AXIS` and `TWO_AXIS`
  agree on hard-test accuracy at the clean cell (L=12 VARIED) within seed
  noise.

### 3.4 Observable

Permutation-invariant mean-Z:

$$ \langle O \rangle = \frac{1}{n} \sum_i \langle \sigma_z^i \rangle \in [-1, 1]. $$

### 3.5 Affine readout

$$ \hat{y} = a \, \langle O \rangle + b $$

with `a`, `b` trainable scalars. This decouples the decision boundary
from scaling and significantly speeds convergence vs. raw `<O>`.

### 3.6 Theoretical framing

The expectation value is a generalized multivariate Fourier series in
the adjacency entries; increasing depth expands the reachable frequency
spectrum. Permutation equivariance follows because $M$ depends only on
the edge set, $W_j$ uses shared parameters, and the observable is
symmetric in the qubit index. See `report/theoretical.typ` for the full
write-up.

## 4. Training

Module: `training.py`.

- **Loss**: MSE on $\pm 1$ labels — $\mathcal{L} = \frac{1}{N} \sum_k (y_k - \hat{y}_k)^2$.
- **Batching**: full-batch (datasets are small).
- **Optimizer**: PyTorch `Adam` over `[p for p in params.values() if p.requires_grad]`.
- **Defaults**: `learning_rate=0.05`, `beta_1=0.9`, `beta_2=0.999`.
- **Optional LR schedule**: `LRScheduleConfig(milestones=(...), gamma=0.1)`
  drives `torch.optim.lr_scheduler.MultiStepLR` (step decay; used in RQ4
  with a 10x drop at epoch 300).
- **Gradient**: `diff_method="adjoint"` on the QNode; `loss.backward()`
  flows gradients through the quantum/classical boundary.

`train()` accepts an optional `test_data` — when supplied, test accuracy
is recorded per epoch. In the experiment orchestration we pass
`test_data=None` and run test evaluation in a separate phase
(`run_experiment` test phase).

## 5. Data Generation

Module: `data.py`. Module-level constants `UNIFORM_DATASET_SPECS`,
`SPLIT_DATASET`, `HARD_TEST_SPECS` define the three batches of datasets
generated to date.

| Name           | n_nodes | Notes                                             |
| -------------- | ------- | ------------------------------------------------- |
| `n4_complete`  | 4       | All 64 labeled graphs enumerated; train == test   |
| `n6_uniform`   | 6       | $p \sim U(0,1)$ per graph (mixture ER), balanced  |
| `n8_uniform`   | 8       | Same as n6_uniform                                |
| `n6_samples`   | 6       | Pool of 400; subsets sized 20/40/80/160/320/400   |
| `n6_hard_test` | 6       | Test-only; stratified to up-weight high diameters |

Balance: 50/50 connected/disconnected enforced on every split that has
both classes (`n4_complete` is the exception — full enumeration, 38/26).

### 5.1 Generators (the `GeneratorType` enum)

- **`ENUMERATE_ALL`** — generate every labelled graph on $n$ nodes via
  bitmask over the $\binom{n}{2}$ potential edges. Used for `n4_complete`.
- **`ERDOS_RENYI`** — `G(n, p)` with fixed $p$ in `generator_params`.
  Each potential edge sampled iid; rejection sampling enforces balance.
- **`UNIFORM_P`** — for each graph, draw $p \sim U(0, 1)$ once, then
  sample $G(n, p)$. Produces a broad distribution across edge densities
  rather than concentrating at one $p$. Train/test disjointness is
  enforced by passing the train edge set as `exclude` to the test pass.
- **`POOL_PREFIX`** — generate one large balanced pool with `UNIFORM_P`,
  then expose strict prefixes of the pool as multiple datasets of
  varying training-set size. Use `generate_pool_family(spec)` instead of
  `generate_dataset(spec)`. All prefixes share the same test set.
- **`HARD_TEST`** — test-only generator. Builds a target distribution
  $q$ over the full universe of labelled graphs on $n$ nodes such that:
  (i) $q(\text{connected}) = q(\text{disconnected}) = 0.5$ (exact);
  (ii) within the connected class, diameter $d$ receives mass
  proportional to `target_diameter_weights[d]` (exact); and (iii)
  cross-class edge-count marginals are matched (approximate, since some
  diameter bins cannot reach all edge counts). The construction
  partitions the universe by (bin, edge_count) cells and spreads mass
  uniformly within each cell. See `construct_hard_test_distribution()`
  for the algorithm. The purpose is to defeat the edge-count shortcut
  that low-$L$ models exploit on `n6_uniform` — see
  `rq1_hard_test_analysis.md`.

### 5.2 On-disk format

Each dataset lives in `datasets/<name>/`:
- `spec.json` — the `DatasetSpec` (frozen dataclass)
- `train.json` — list of `{n_nodes, edges, label}` (omitted for HARD_TEST)
- `test.json` — same shape
- `statistics.json` — `generated_at` (ISO timestamp), class balance,
  `mean_diameter_when_connected`, `max_diameter_when_connected`,
  mean edges

## 6. Code Style and Conventions

1. **Functional + class hybrid.** Stateful things are classes
   (`ConnectivityCircuit` owns the device and QNode). Stateless things
   are functions (`train`, `generate_dataset`, plotting).
2. **Asserts over exceptions.** Invalid inputs trigger asserts; this is
   experiment code, not a library.
3. **Typed dataclasses for compound data.** 3+ field tuples become
   `@dataclass`. Enums for finite choice sets. `frozen=True` on static
   specs (`CircuitSpec`, `DatasetSpec`, `*RunConfig`, `ExperimentConfig`).
4. **Shape assertions on arrays.** Asserted at boundaries.
5. **One source of truth.** Trainability is encoded in `requires_grad`,
   not in a side-channel set. Parameter shapes derive from `CircuitSpec`.
6. **No prints in `circuit.py` / `training.py`.** `exp_utils.run_experiment`
   handles per-run progress and summary lines. The tqdm progress bar in
   `train()` is opt-in via `show_progress=True`.

## 7. Module Layout

```
project_root/
|-- CLAUDE.md
|-- aqa_miniprojects_qml_2026.pdf            # original brief
|
|-- src/
|   |-- data_types.py     # enums, Graph, Dataset (no quantum deps)
|   |-- circuit.py        # ConnectivityCircuit, CircuitSpec
|   |-- training.py       # train(), TrainingConfig, TrainingResult,
|   |                     #   LRScheduleConfig
|   |-- data.py           # DatasetSpec, GeneratorType,
|   |                     #   generate_dataset / generate_pool_family,
|   |                     #   construct_hard_test_distribution,
|   |                     #   save/load_dataset_split, UNIFORM/SPLIT/HARD specs
|   |-- exp_utils.py      # ExperimentConfig / TrainingRunConfig /
|   |                     #   TestRunConfig, run_experiment (with
|   |                     #   resume_run), load_experiment,
|   |                     #   load_partial_experiment,
|   |                     #   load_exp_results_as_df
|   |-- plots.py          # diagnostic + summary plotting
|   |-- debug_circuit.py  # standalone: render circuits to PNG
|   |-- experiments.ipynb # all RQ runs and analysis live here
|   `-- tests/
|       |-- test_run_experiment.py    # orchestration integration tests
|       |-- test_exp_serialization.py # config / result round-trip
|       |-- test_data_gen.py          # generator correctness
|       |-- test_hard_distribution.py # HARD_TEST construction checks
|       |-- perm.py                   # manual equivariance check
|       `-- param_growth.py           # eqs-vs-params expressivity plot
|
|-- datasets/    # n4_complete, n6_uniform, n8_uniform, n6_samples*,
|                # n6_hard_test  (each as spec/train/test/statistics .json)
|
|-- results/     # {experiment_id}/
|                #   experiment_config.json
|                #   experiment_summary.json[, _resumed_<ts>.json]
|                #   train_<run_id>.json
|                #   test_<run_id>.json
|                #   plots/<name>.svg
|
|-- report/
|   |-- theoretical.typ
|   `-- training.typ
|
`-- docs/        # see §13 for the index and outdated-flag
```

Dependency graph:

```
data_types -> {circuit, data} -> training -> exp_utils -> experiments.ipynb
                                                    ^
plots.py -----------------------------------------> '
```

## 8. Public Interface

Signatures only; refer to the source for parameter docstrings and
internal behavior.

### 8.1 `circuit.py`

```python
@dataclass(frozen=True)
class CircuitSpec:
    n_qubits: int
    n_layers: int
    ansatz: AnsatzType
    reuploading: ReuploadingType

class ConnectivityCircuit:
    def __init__(self, spec: CircuitSpec, diff_method: str = "adjoint")
    def initialize_parameters(self, seed: int) -> dict[str, torch.Tensor]
    def predict(self, params, edges: EdgeList) -> torch.Tensor   # autograd
    def predict_value(self, params, edges) -> float              # no autograd
    def predict_label(self, params, edges) -> int                # +/-1
    def print_circuit(self, params, edges, output_path) -> None  # PNG dump
```

`initialize_parameters` returns

```python
{
    "theta": Tensor shape (n_layers, thetas_per_layer), requires_grad=True
    "gamma": Tensor shape (n_layers,),
              requires_grad = (reuploading == VARIED); else ones, frozen
    "a":     scalar Tensor, requires_grad=True
    "b":     scalar Tensor, requires_grad=True
}
```

### 8.2 `training.py`

```python
@dataclass(frozen=True)
class LRScheduleConfig:
    milestones: tuple[int, ...]
    gamma: float = 0.1

@dataclass(frozen=True)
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
    lr_schedule: LRScheduleConfig | None = None
    def into_circuit_spec(self) -> CircuitSpec

@dataclass(frozen=True)
class TrainingResult:
    config: TrainingConfig
    final_params: dict[str, np.ndarray]
    loss_history: np.ndarray              # (n_epochs,)
    train_accuracy_history: np.ndarray    # (n_epochs,)
    test_accuracy_history: np.ndarray     # (n_epochs,) or zeros

def train(
    config: TrainingConfig,
    train_data: Dataset,
    test_data: Dataset | None = None,
    show_progress: bool = True,
) -> TrainingResult
```

### 8.3 `data.py`

```python
class GeneratorType(Enum):
    ERDOS_RENYI; UNIFORM_P; ENUMERATE_ALL; POOL_PREFIX; HARD_TEST

@dataclass(frozen=True)
class DatasetSpec:
    name: str
    n_nodes: int
    n_train: int      # 0 marks test-only
    n_test: int
    generator: GeneratorType
    generator_params: dict
    seed: int

def generate_dataset(spec) -> tuple[Dataset | None, Dataset | None, dict]
def generate_pool_family(spec) -> list[tuple[str, Dataset, Dataset, DatasetSpec, dict]]
def construct_hard_test_distribution(
    n_nodes: int, target_diameter_weights: dict[int, float]
) -> tuple[dict[Graph, float], dict[Graph, float]]
def sample_hard_test_set(n_nodes, n_samples, target_diameter_weights, rng) -> list[Graph]

def save_dataset_split(train, test, spec, statistics, output_dir) -> None
def load_dataset_split(input_dir) -> tuple[Dataset | None, Dataset | None, DatasetSpec]

UNIFORM_DATASET_SPECS: list[DatasetSpec]
SPLIT_DATASET:        list[DatasetSpec]   # n6_samples (POOL_PREFIX)
HARD_TEST_SPECS:      list[DatasetSpec]   # n6_hard_test
```

### 8.4 `exp_utils.py`

```python
@dataclass(frozen=True)
class TrainingRunConfig:
    run_id: str; training_config: TrainingConfig; dataset_name: str

@dataclass(frozen=True)
class TestRunConfig:
    run_id: str; train_run_id: str; dataset_name: str

@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str
    train_runs: list[TrainingRunConfig]
    test_runs:  list[TestRunConfig]

# Per-run results contain {run_id, experiment_id, timestamp,
# duration_seconds, config, ..., error}. See source for full fields.
@dataclass class TrainingRunResult: ...
@dataclass class TestRunResult: ...
@dataclass class ExperimentSummary: ...

def run_experiment(
    config: ExperimentConfig,
    datasets_dir: str | Path,
    results_dir: str | Path,
    train_fn: TrainFn = train,
    max_workers: int | None = None,     # > 1 uses ProcessPoolExecutor
    show_progress: bool = True,
    verbose: bool = True,
    resume_run: str | None = None,      # experiment_id to resume
) -> ExperimentSummary

def load_experiment(experiment_dir) ->
    tuple[ExperimentConfig, ExperimentSummary, list[TrainingRunResult], list[TestRunResult]]

def load_partial_experiment(experiment_dir) ->
    tuple[ExperimentConfig, ExperimentSummary | None, list[TrainingRunResult], list[TestRunResult]]

def load_exp_results_as_df(experiment_dir) -> pandas.DataFrame
```

Notes on orchestration:
- Two-phase: all training runs complete, then all test runs. Test phase
  is sequential w.r.t. the training phase but parallelizable internally.
- `resume_run="<experiment_id>"` skips already-completed runs (detected
  via `train_*.json` / `test_*.json` presence) and appends any new
  configs to the merged config. Existing on-disk `run_id`s win on
  collision; a new summary is written with a `_resumed_<timestamp>`
  suffix to preserve history.
- Individual run failures are caught inside the worker functions and
  recorded in the result's `error` field — they never abort the
  experiment.
- `load_exp_results_as_df` flattens an experiment into one row per
  training run, with parallel `(testset_name, test_acc)` tuples. Failed
  training runs are dropped; failed test runs are omitted from the
  tuples.

### 8.5 `plots.py`

```python
plot_loss_curve(train_result, ax=None)
plot_accuracy_curves(train_result, test_result=None, ax=None)
plot_predictions(train_result, test_data, ax=None)
plot_summary(train_result, test_result, test_data) -> Figure
plot_variance(train_results, test_results) -> Figure
plot_rq1_accuracy_vs_L(df, trainset, plot_train_acc, testset, ax=None)
find_outlier_predictions(train_result, test_data, n_outliers=5, mode="extreme") -> list[dict]
visualize_graph(graph, ax=None, title=None, layout="spring")
save_plot(fig, summary, name, results_dir="../results") -> Path
```

### 8.6 `experiments.ipynb`

The notebook is the experiment driver. Each section corresponds to a
research question and follows the same pattern:

1. Build an `ExperimentConfig` declaratively (one `TrainingRunConfig`
   per (depth, ansatz, encoding, seed) cell, plus the `TestRunConfig`s
   that evaluate each trained model on the relevant test sets).
2. Call `run_experiment(...)` — this writes to `results/<exp_id>/`.
3. Call `load_experiment(...)` or `load_exp_results_as_df(...)` to pull
   results back and feed them to `plots.py`.

Current section headings in the notebook (in order):

- "Analysing model output at low dimensionality"
- "RQ7. Extended Convergence Check"
- "RQ1. Depth Sweep"
- "RQ1 (run 2). Depth Sweep — Extended Training on n=6"
- "RQ1. Depth Sweep - additional test runs on n6_hard_test"
- "RQ3. Sample Efficiency"
- "RQ4. Ansatz Width and the Role of Rz"

## 9. Experiments and Research Questions

Research questions were first defined in `docs/research_questions.md`.
That doc still gives the original framings but its dataset names and
specific configurations are stale; the analysis docs below are the
current source of truth.

### 9.1 RQ7 — Initialization variance / smoke test

Repeated runs of one fixed config across many seeds to measure
seed-to-seed standard deviation of final test accuracy. Used to set the
seed count for subsequent RQs and to validate that single-seed claims
are not misleading. Variance is small enough (~0.013 SD on n6_sparse, 10
seeds) that 3-5 seeds suffices elsewhere.

### 9.2 RQ1 — Circuit depth vs accuracy (with hard-test reframing)

Sweep $L \in \{1, 2, 3, 4, 6, 8, 12\}$ on `n6_uniform` (and
historically `n4_complete`, `n8_uniform`), evaluating both on the
uniform held-out set and on `n6_hard_test`. The headline result, from
`rq1_hard_test_analysis.md`:

- All depths achieve >=0.90 on the uniform test set, which is misleading.
- On the hard set, $L \le 3$ scores **below random** (~0.40-0.43): the
  model has learned the edge-count shortcut, which anti-correlates with
  the true label on the edge-count-matched hard distribution.
- $L = 4$-$8$ is a transition regime with large seed variance.
- $L = 12$ reaches ~0.94 on the hard set with tight seed clustering,
  indicating the model has learned something closer to actual
  connectivity rather than a coarse heuristic.

This matches the theoretical depth-threshold prediction: the empirical
$L^\star$ for genuine connectivity learning is between 4 and 12 on
$n = 6$, while uniform-test accuracy alone cannot resolve the threshold.

### 9.3 RQ4 — Ansatz width and the role of $R_z$

Compares `ONE_AXIS`, `TWO_AXIS`, `THREE_AXIS` across $L \in \{8, 12\}$
and both encoding types on `n6_uniform`, evaluated on `n6_uniform` and
`n6_hard_test`. Two findings (see `rq4_analysis.md`):

- **$R_z$ is redundant.** At the cleanest cell ($L = 12$, VARIED),
  `THREE_AXIS` and `TWO_AXIS` reach 0.92 +/- 0.04 vs 0.91 +/- 0.04 on the
  hard set across 10 seeds — well below seed noise, supporting the
  commutation argument ($R_z$ commutes with the diagonal IsingZZ
  encoding).
- **`ONE_AXIS` fails structurally.** The model output is identically
  zero (to machine epsilon) for every input graph at any depth or
  encoding. Loss is exactly 1.0 throughout training. With only $R_x$ and
  IsingZZ in the circuit, the encoding is invisible to the measurement.
  The minimal sufficient ansatz contains both $R_x$ and $R_y$; $R_z$
  adds nothing.

### 9.4 RQ3 — Classical baseline comparison (planned)

Compare the quantum model against a degree-$k$ multivariate polynomial
regression model with free coefficients (as specified by the brief; see
`rq3_specification.md` for the current plan). Datasets: `n4_complete`
and `n6_uniform`. Two hypotheses to test: (i) the classical model
overfits / fails to generalize on `n6_uniform` due to its lack of
permutation and edge-symmetry invariants; (ii) it requires more epochs
to converge on `n4_complete` where the train/test split coincides.
Implementation has not started.

Out of scope (decided): RQ2 (parameter-count sweep — superseded by RQ1
+ RQ4), RQ5 (theoretical ratio plot — superseded), RQ6 (stratified
error analysis — deferred).

## 10. State of Research Questions

Pipeline: `planned -> experiments completed -> analysis performed -> report section ready`.

| RQ  | Status             |
| --- | ------------------ |
| RQ7 | analysis performed |
| RQ1 | analysis performed |
| RQ4 | analysis performed |
| RQ3 | planned            |

No RQ has reached "report section ready" yet.

## 11. Current State and Open Work

- **Quantum implementation:** finalized.
- **Data generation:** finalized.
- **Experiment orchestration:** finalized (`run_experiment` supports
  resume, soft-fail per run, optional process-pool parallelism).
- **Report:** only the theoretical questions and the
  circuit-construction/loss/gradient parts of the training setup are
  drafted (`report/theoretical.typ`, `report/training.typ`). The
  experimental sections (RQ1, RQ4, RQ3, RQ7) are not yet written.
- **Open work:**
  - Build the classical polynomial-regression baseline for RQ3.
  - Write the experimental sections of the report, drawing on the
    analysis docs (§13).

## 12. Notebook (`experiments.ipynb`) layout

See §8.6. The notebook is the only place that constructs
`ExperimentConfig` objects; the modules under `src/` are deliberately
unaware of which RQ they are serving.

## 13. Index of `docs/`

Marked **current** if the content reflects the present codebase / state
of work, **partial** if mostly current but with stale specifics, and
**outdated** if it documents an earlier design or plan.

| Doc                            | Status   | What it covers                                                            |
| ------------------------------ | -------- | ------------------------------------------------------------------------- |
| `rq1_hard_test_analysis.md`    | current  | RQ1 reframing around the hard test set; the "edge-count shortcut" story.  |
| `rq4_analysis.md`              | current  | RQ4 findings: $R_z$ redundancy and `ONE_AXIS` structural failure.         |
| `rq3_specification.md`         | current  | Plan for the classical-baseline comparison (RQ3). Not yet implemented.    |
| `theory_experiment_framing.md` | current  | Editorial guidance on connecting theory to experiments. Style-only.       |
| `research_questions.md`        | current  | Refactored to match the current RQ's framing. Only theory, no technicals. |
| `experiment_plan.md`           | outdated | Schedule + parameter budgets. Datasets and runtime targets superseded.    |
| `data_gen_refactor.md`         | outdated | Historical refactor spec; the refactor it specifies has been completed.   |
| `experiment_orchestration.md`  | outdated | Historical design spec for `exp_utils`; the design has been implemented.  |

When updating any "outdated" doc, prefer to:

1. Either delete it (if the information now lives in source / this
   CLAUDE.md / the current analysis docs), or
2. Reduce it to a short historical-context note pointing at the current
   source of truth.

Do not silently rewrite an outdated doc in place: if it is being
preserved for historical context, leave it; if it is being replaced,
remove the contents and link to the replacement.
