# Data Generation Refactor: Uniform-p Mixture and Full Enumeration

## Goal

Extend `src/data.py` to support two new generator types needed by the
experiment plan (§3):

1. **`UNIFORM_P`** — for each graph, sample `p ~ Uniform(0, 1)`, then
   sample `G(n, p)`. Apply accept-reject to enforce 50/50 label balance.
2. **`ENUMERATE_ALL`** — exhaustively enumerate every labeled graph on
   `n` nodes. Used only for `n4_complete` where the universe is 2^6 = 64
   graphs. Train and test sets are the same full enumeration (no split).

New dataset specs to generate:

| Name | n | N_train | N_test | Generator | Seed |
|---|---|---|---|---|---|
| `n4_complete` | 4 | 64 | 64 | `ENUMERATE_ALL` | — |
| `n6_uniform` | 6 | 200 | 1000 | `UNIFORM_P` | 2346 |
| `n8_uniform` | 8 | 200 | 1000 | `UNIFORM_P` | 2347 |
| `n6_samples` | 6 | 400 | 1000 | `UNIFORM_P` | 2348 |

No changes to `circuit.py`, `training.py`, `exp_utils.py`, or `plots.py`.
Serialization (`load_dataset_split`) requires no changes — `GeneratorType`
is already reconstructed via `GeneratorType(value)`.

---

## Step 1 — Add new `GeneratorType` values

```python
class GeneratorType(Enum):
    ERDOS_RENYI   = "erdos_renyi"
    UNIFORM_P     = "uniform_p"     # new: p ~ U(0,1) per graph
    ENUMERATE_ALL = "enumerate_all" # new: full graph universe
```

---

## Step 2 — Relax the balance assertion in `DatasetSpec.__post_init__`

The existing assertion `n_train % 2 == 0` must not fire for `ENUMERATE_ALL`,
whose universe is imbalanced (n=4 has 38 connected and 26 disconnected graphs).
Since `generator` is a field, the condition is available at assertion time:

```python
def __post_init__(self):
    assert self.n_train > 0 and self.n_test > 0
    if self.generator != GeneratorType.ENUMERATE_ALL:
        assert self.n_train % 2 == 0, "n_train must be even for 50/50 balance"
        assert self.n_test  % 2 == 0, "n_test must be even for 50/50 balance"
```

---

## Step 3 — Add `_generate_one_graph_uniform_p`

New private function with the same `(n_nodes, rng) -> Graph` signature as
the callable that will be passed into `_generate_balanced` (see Step 4).
Samples `p` fresh from `rng` before sampling edges:

```python
def _generate_one_graph_uniform_p(
    n_nodes: int,
    rng: np.random.Generator,
) -> Graph:
    p = rng.random()  # U(0, 1) — one draw per graph
    edges = _sample_erdos_renyi_edges(n_nodes, p, rng)
    connected = _is_connected(n_nodes, edges)
    return Graph.create(n_nodes=n_nodes, edges=edges, connected=connected)
```

The existing `_generate_one_graph(n_nodes, p, rng)` is unchanged.

---

## Step 4 — Refactor `_generate_balanced` to accept a graph generator callable

Instead of duplicating the rejection-sampling loop for each generator type,
`_generate_balanced` gains a `graph_generator` parameter. Callers bind the
graph-type-specific arguments (e.g., `n_nodes`, `p`) before passing in.

**4a. Add `_wl_hash` helper**

Used inside `_generate_balanced` to deduplicate graphs up to isomorphism
(permutation-invariant). NetworkX's Weisfeiler–Lehman hash is the right tool:
it is identical for isomorphic graphs and has no known collisions for n ≤ 8.

```python
def _wl_hash(n_nodes: int, edges: EdgeList) -> str:
    g = nx.Graph()
    g.add_nodes_from(range(n_nodes))
    g.add_edges_from(edges)
    return nx.weisfeiler_lehman_graph_hash(g)
```

**4b. Refactor `_generate_balanced`**

Replace the `p: float` parameter with `graph_generator: Callable[[np.random.Generator], Graph]`.
Add a `seen` set of WL hashes that spans both buckets — any newly generated
graph whose hash is already in `seen` is discarded immediately, preventing
isomorphic duplicates from appearing anywhere in the dataset.

```python
GraphGenerator = Callable[[np.random.Generator], Graph]

def _generate_balanced(
    n_nodes: int,
    n_per_class: int,
    graph_generator: GraphGenerator,
    rng: np.random.Generator,
    max_attempts_per_sample: int = 10_000,
) -> list[Graph]:
    """Rejection-sample until n_per_class of each label are collected.

    Isomorphic duplicates (up to node permutation) are discarded via
    Weisfeiler-Lehman graph hashing. The seen-set spans both buckets so a
    graph cannot appear in both the connected and disconnected lists either.
    """
    connected: list[Graph] = []
    disconnected: list[Graph] = []
    seen: set[str] = set()

    max_total_attempts = 2 * n_per_class * max_attempts_per_sample
    attempts = 0

    while len(connected) < n_per_class or len(disconnected) < n_per_class:
        attempts += 1
        assert attempts < max_total_attempts, (
            f"Rejection sampling failed: {len(connected)} connected, "
            f"{len(disconnected)} disconnected after {attempts} attempts."
        )

        graph = graph_generator(rng)
        h = _wl_hash(graph.n_nodes, graph.edges)
        if h in seen:
            continue
        seen.add(h)

        if graph.is_connected() and len(connected) < n_per_class:
            connected.append(graph)
        elif not graph.is_connected() and len(disconnected) < n_per_class:
            disconnected.append(graph)

    combined = connected + disconnected
    indices = rng.permutation(len(combined))
    return [combined[i] for i in indices]
```

The `max_attempts_per_sample` default is raised to 10 000 (from the old
1 000) because the uniform-p case can have streaks of the same graph
when n is small and the graph space is nearly exhausted.

---

## Step 5 — Add `_enumerate_all_graphs`

Iterates all 2^C(n,2) bitmasks over the canonical ordered edge list:

```python
def _enumerate_all_graphs(n_nodes: int) -> list[Graph]:
    potential_edges = [
        (i, j) for i in range(n_nodes) for j in range(i + 1, n_nodes)
    ]
    n_potential = len(potential_edges)  # C(n, 2)
    graphs = []
    for mask in range(2 ** n_potential):
        edges = tuple(
            e for k, e in enumerate(potential_edges) if (mask >> k) & 1
        )
        connected = _is_connected(n_nodes, edges)
        graphs.append(Graph.create(n_nodes=n_nodes, edges=edges, connected=connected))
    return graphs
```

For n=4: 64 graphs, 38 connected, 26 disconnected. The dataset is
**intentionally imbalanced** — statistics.json will record the raw counts.
No deduplication is applied here: every labeled graph on n nodes appears
exactly once by construction.

---

## Step 6 — Update `generate_dataset` to dispatch on generator type

For `ERDOS_RENYI`, bind `n_nodes` and `p` into a lambda before passing to
`_generate_balanced`. For `UNIFORM_P`, bind only `n_nodes`. This keeps a
single balanced-sampling implementation:

```python
def generate_dataset(spec: DatasetSpec) -> tuple[Dataset, Dataset, dict]:
    rng = np.random.default_rng(spec.seed)

    if spec.generator == GeneratorType.ERDOS_RENYI:
        p = spec.generator_params["p"]
        assert 0.0 < p < 1.0
        gen = lambda rng: _generate_one_graph(spec.n_nodes, p, rng)
        train_graphs = _generate_balanced(spec.n_nodes, spec.n_train // 2, gen, rng)
        test_graphs  = _generate_balanced(spec.n_nodes, spec.n_test  // 2, gen, rng)

    elif spec.generator == GeneratorType.UNIFORM_P:
        gen = lambda rng: _generate_one_graph_uniform_p(spec.n_nodes, rng)
        train_graphs = _generate_balanced(spec.n_nodes, spec.n_train // 2, gen, rng)
        test_graphs  = _generate_balanced(spec.n_nodes, spec.n_test  // 2, gen, rng)
        _assert_no_overlap(train_graphs, test_graphs)

    elif spec.generator == GeneratorType.ENUMERATE_ALL:
        all_graphs = _enumerate_all_graphs(spec.n_nodes)
        assert len(all_graphs) == spec.n_train == spec.n_test, (
            f"ENUMERATE_ALL: universe has {len(all_graphs)} graphs, "
            f"but spec has n_train={spec.n_train}, n_test={spec.n_test}"
        )
        train_graphs = all_graphs
        test_graphs  = all_graphs  # deliberate: train == test for n4

    else:
        raise ValueError(f"Unknown generator: {spec.generator}")

    # ... build Dataset objects and statistics dict (unchanged)
```

---

## Step 7 — Update `_assert_no_overlap` to use WL hash

The original plan keyed on `(edges, label)` — a labeled-graph equality check
that is **not** permutation-invariant. Replace with WL hashes so that two
isomorphic graphs drawn under different node orderings are correctly flagged:

```python
def _assert_no_overlap(train: list[Graph], test: list[Graph]) -> None:
    train_hashes = {_wl_hash(g.n_nodes, g.edges) for g in train}
    test_hashes  = {_wl_hash(g.n_nodes, g.edges) for g in test}
    overlap = train_hashes & test_hashes
    assert not overlap, (
        f"Train/test overlap: {len(overlap)} isomorphism classes appear in both splits"
    )
```

Applied only to `UNIFORM_P` (for `ENUMERATE_ALL`, overlap is deliberate).

---

## Step 8 — Add new dataset specs

Append a new list to `data.py` (keep `DEFAULT_DATASET_SPECS` unchanged
for backward compatibility with existing results):

```python
UNIFORM_DATASET_SPECS = [
    DatasetSpec(
        name="n4_complete", n_nodes=4, n_train=64, n_test=64,
        generator=GeneratorType.ENUMERATE_ALL,
        generator_params={}, seed=0,  # seed unused for ENUMERATE_ALL
    ),
    DatasetSpec(
        name="n6_uniform", n_nodes=6, n_train=200, n_test=1000,
        generator=GeneratorType.UNIFORM_P,
        generator_params={}, seed=2346,
    ),
    DatasetSpec(
        name="n8_uniform", n_nodes=8, n_train=200, n_test=1000,
        generator=GeneratorType.UNIFORM_P,
        generator_params={}, seed=2347,
    ),
    DatasetSpec(
        name="n6_samples", n_nodes=6, n_train=400, n_test=1000,
        generator=GeneratorType.UNIFORM_P,
        generator_params={}, seed=2348,
    ),
]
```

---

## Step 9 — Update `main()`

Switch `main()` to generate `UNIFORM_DATASET_SPECS`:

```python
def main(output_root: str | Path = "../datasets") -> None:
    output_root = Path(output_root)
    for spec in UNIFORM_DATASET_SPECS:
        print(f"Generating {spec.name}... ", end="", flush=True)
        train, test, stats = generate_dataset(spec)
        save_dataset_split(train, test, spec, stats, output_root / spec.name)
        # ... print summary line (unchanged)
```

Run from `src/` with:
```
/home/blaze/.venvs/pennylane/bin/python3 data.py
```

---

## Step 10 — Verify after generation

Spot-checks to run in the notebook before launching experiments:

1. **Label balance** — `n6_uniform` and `n8_uniform` train and test must
   each be exactly 50/50. `n4_complete` will be 38/26 (connected/disconnected).
2. **No overlap** — for `n6_uniform`, `n8_uniform`, `n6_samples`: the
   `_assert_no_overlap` call in `generate_dataset` already fires at generation
   time; re-confirm by reloading from disk and calling it again.
3. **Intentional overlap** — for `n4_complete`: confirm
   `len(train.graphs) == len(test.graphs) == 64`.
4. **Sizes** — `len(train.graphs)` and `len(test.graphs)` match spec for all
   four datasets.
5. **Smoke-test** — one RQ7 config at 5 epochs on `n6_uniform` to confirm
   the circuit accepts the new edge distribution without error.

---

## Summary of changes to `data.py`

| Change | Where |
|---|---|
| Add `UNIFORM_P`, `ENUMERATE_ALL` to `GeneratorType` | enum definition |
| Conditionalize balance assertion on generator type | `DatasetSpec.__post_init__` |
| Add `_wl_hash` | new helper |
| Add `_generate_one_graph_uniform_p` | new function |
| Refactor `_generate_balanced`: replace `p` with `graph_generator` callable + add WL deduplication | existing function |
| Add `_enumerate_all_graphs` | new function |
| Add `_assert_no_overlap` (WL-hash-based) | new helper |
| Dispatch on generator type; bind args into lambdas | `generate_dataset` |
| Add `UNIFORM_DATASET_SPECS` | module-level constant |
| Update `main()` | `main` |

No changes to `DatasetSpec.as_dict()`, `load_dataset_split`, or any
downstream module.
