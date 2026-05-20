# data.py
"""Random graph dataset generation for connectivity classification."""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, asdict
from enum import Enum
from datetime import datetime
from pathlib import Path
from typing import Callable
import json
import networkx as nx
import numpy as np

from data_types import Graph, EdgeList, Dataset

GraphGenerator = Callable[["np.random.Generator"], Graph]


class GeneratorType(Enum):
    ERDOS_RENYI   = "erdos_renyi"   # p fixed per dataset
    UNIFORM_P     = "uniform_p"     # p ~ U(0,1) per graph
    ENUMERATE_ALL = "enumerate_all" # full labeled-graph universe
    POOL_PREFIX   = "pool_prefix"   # generate pool of pool_size, use first n_train as train
    HARD_TEST     = "hard_test"     # test-only; samples from construct_hard_test_distribution
                                    # generator_params: {"target_diameter_weights": dict[int, float]}


@dataclass(frozen=True)
class DatasetSpec:
    """Static specification — fully determines the dataset given the seed."""
    name: str
    n_nodes: int
    n_train: int
    n_test: int
    generator: GeneratorType
    generator_params: dict
    seed: int

    def __post_init__(self):
        # n_train == 0 marks a test-only spec (e.g. HARD_TEST).
        assert self.n_train >= 0 and self.n_test > 0
        if self.generator != GeneratorType.ENUMERATE_ALL:
            assert self.n_test % 2 == 0, "n_test must be even for 50/50 balance"
            if self.n_train > 0:
                assert self.n_train % 2 == 0, "n_train must be even for 50/50 balance"

    def as_dict(self) -> dict:
        spec_dict = asdict(self)
        spec_dict["generator"] = self.generator.value
        return spec_dict


def _sample_erdos_renyi_edges(
    n_nodes: int,
    p: float,
    rng: np.random.Generator,
) -> EdgeList:
    """Sample edges of an Erdős-Rényi graph G(n, p) directly from rng.

    Each potential edge (i, j) with i < j is included independently with
    probability p. Drawing from rng directly (rather than passing a seed
    to networkx) gives clean reproducibility — the rng's state is the
    only source of randomness.
    """
    # Upper-triangular mask: True where edge (i, j), i < j, is included
    n_potential_edges = n_nodes * (n_nodes - 1) // 2
    edge_present = rng.random(n_potential_edges) < p

    edges: list[tuple[int, int]] = []
    idx = 0
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if edge_present[idx]:
                edges.append((i, j))
            idx += 1
    return tuple(edges)


def _is_connected(n_nodes: int, edges: EdgeList) -> bool:
    """Connectivity check via networkx."""
    g = nx.Graph()
    g.add_nodes_from(range(n_nodes))
    g.add_edges_from(edges)
    return nx.is_connected(g)



def _generate_one_graph(
    n_nodes: int,
    p: float,
    rng: np.random.Generator,
) -> Graph:
    edges = _sample_erdos_renyi_edges(n_nodes, p, rng)
    connected = _is_connected(n_nodes, edges)
    return Graph.create(n_nodes=n_nodes, edges=edges, connected=connected)


def _generate_one_graph_uniform_p(
    n_nodes: int,
    rng: np.random.Generator,
) -> Graph:
    """Sample a graph with p ~ U(0, 1) drawn fresh per call."""
    p = rng.random()
    return _generate_one_graph(n_nodes, p, rng)


def _generate_balanced(
    n_per_class: int,
    graph_generator: GraphGenerator,
    rng: np.random.Generator,
    max_attempts_per_sample: int = 10_000,
    exclude: "set[EdgeList] | None" = None,
) -> list[Graph]:
    """Rejection-sample until n_per_class of each label are collected.

    Graphs already in `exclude` are skipped — pass the train edge set when
    generating test to guarantee train/test disjointness.
    """
    connected: list[Graph] = []
    disconnected: list[Graph] = []
    seen: set[EdgeList] = set(exclude) if exclude is not None else set()

    max_total_attempts = 2 * n_per_class * max_attempts_per_sample
    attempts = 0

    while len(connected) < n_per_class or len(disconnected) < n_per_class:
        attempts += 1
        assert attempts < max_total_attempts, (
            f"Rejection sampling failed: {len(connected)} connected, "
            f"{len(disconnected)} disconnected after {attempts} attempts."
        )

        graph = graph_generator(rng)
        if graph.edges in seen:
            continue
        seen.add(graph.edges)

        if graph.is_connected() and len(connected) < n_per_class:
            connected.append(graph)
        elif not graph.is_connected() and len(disconnected) < n_per_class:
            disconnected.append(graph)

    combined = connected + disconnected
    indices = rng.permutation(len(combined))
    return [combined[i] for i in indices]


def _enumerate_all_graphs(n_nodes: int) -> list[Graph]:
    """Return every labeled graph on n_nodes nodes in canonical edge-mask order."""
    potential_edges = [
        (i, j) for i in range(n_nodes) for j in range(i + 1, n_nodes)
    ]
    n_potential = len(potential_edges)
    graphs = []
    for mask in range(2 ** n_potential):
        edges = tuple(e for k, e in enumerate(potential_edges) if (mask >> k) & 1)
        connected = _is_connected(n_nodes, edges)
        graphs.append(Graph.create(n_nodes=n_nodes, edges=edges, connected=connected))
    return graphs


# --- Graph statistics ---

def _diameter(graph: Graph) -> int:
    """Compute diameter via networkx. Assumes graph is connected."""
    g = nx.Graph()
    g.add_nodes_from(range(graph.n_nodes))
    g.add_edges_from(graph.edges)
    return nx.diameter(g)

def _edge_count(graph: Graph) -> int:
    return len(graph.edges)


def _compute_statistics(graphs: list[Graph]) -> dict:
    """Summary stats. Diameter is computed only over connected graphs."""
    n_total = len(graphs)
    n_connected = sum(1 for g in graphs if g.is_connected())
    edge_counts = [_edge_count(g) for g in graphs]
    diameters = [_diameter(g) for g in graphs if g.is_connected()]

    return {
        "n_total": n_total,
        "n_connected": n_connected,
        "n_disconnected": n_total - n_connected,
        "mean_edges": float(np.mean(edge_counts)),
        "std_edges": float(np.std(edge_counts)),
        "mean_diameter_when_connected": float(np.mean(diameters)) if diameters else None,
        "max_diameter_when_connected": int(max(diameters)) if diameters else None,
    }


def generate_dataset(spec: DatasetSpec) -> tuple[Dataset | None, Dataset | None, dict]:
    """Generate balanced datasets. Returns (train, test, statistics).

    train or test may be None when the generator is test-only (e.g. HARD_TEST)
    or train-only. Each non-None Dataset has name = spec.name + "_train" /
    "_test" and metadata encoding the spec for traceability.
    """
    rng = np.random.default_rng(spec.seed)
    train_graphs: list[Graph] | None = None
    test_graphs:  list[Graph] | None = None

    if spec.generator == GeneratorType.ERDOS_RENYI:
        p = spec.generator_params["p"]
        assert 0.0 < p < 1.0
        gen: GraphGenerator = lambda r: _generate_one_graph(spec.n_nodes, p, r)
        train_graphs = _generate_balanced(spec.n_train // 2, gen, rng)
        train_edges  = {g.edges for g in train_graphs}
        test_graphs  = _generate_balanced(spec.n_test  // 2, gen, rng, exclude=train_edges)

    elif spec.generator == GeneratorType.UNIFORM_P:
        gen = lambda r: _generate_one_graph_uniform_p(spec.n_nodes, r)
        train_graphs = _generate_balanced(spec.n_train // 2, gen, rng)
        train_edges  = {g.edges for g in train_graphs}
        test_graphs  = _generate_balanced(spec.n_test  // 2, gen, rng, exclude=train_edges)

    elif spec.generator == GeneratorType.POOL_PREFIX:
        raise ValueError(
            "POOL_PREFIX generates a family of datasets — use generate_pool_family(spec) instead."
        )

    elif spec.generator == GeneratorType.ENUMERATE_ALL:
        all_graphs = _enumerate_all_graphs(spec.n_nodes)
        assert len(all_graphs) == spec.n_train == spec.n_test, (
            f"ENUMERATE_ALL: universe has {len(all_graphs)} graphs, "
            f"but spec has n_train={spec.n_train}, n_test={spec.n_test}"
        )
        train_graphs = all_graphs
        test_graphs  = all_graphs

    elif spec.generator == GeneratorType.HARD_TEST:
        assert spec.n_train == 0, "HARD_TEST is test-only; set n_train=0"
        weights = spec.generator_params["target_diameter_weights"]
        q_conn, q_disc = construct_hard_test_distribution(spec.n_nodes, weights)

        n_per_class = spec.n_test // 2
        conn_graphs = list(q_conn.keys())
        disc_graphs = list(q_disc.keys())
        conn_probs  = np.array(list(q_conn.values())) / 0.5  # rescale to sum 1
        disc_probs  = np.array(list(q_disc.values())) / 0.5

        conn_idx = rng.choice(len(conn_graphs), size=n_per_class, replace=False, p=conn_probs)
        disc_idx = rng.choice(len(disc_graphs), size=n_per_class, replace=False, p=disc_probs)
        sampled  = [conn_graphs[i] for i in conn_idx] + [disc_graphs[i] for i in disc_idx]

        perm = rng.permutation(len(sampled))
        test_graphs = [sampled[i] for i in perm]

    else:
        raise ValueError(f"Unknown generator: {spec.generator}")

    metadata = {
        "spec_name": spec.name,
        "n_nodes": spec.n_nodes,
        "generator": spec.generator.value,
        "generator_params": spec.generator_params,
        "seed": spec.seed,
    }

    train = (Dataset(name=f"{spec.name}_train", graphs=train_graphs,
                     metadata={**metadata, "split": "train"})
             if train_graphs is not None else None)
    test  = (Dataset(name=f"{spec.name}_test",  graphs=test_graphs,
                     metadata={**metadata, "split": "test"})
             if test_graphs is not None else None)

    statistics: dict = {"generated_at": datetime.now().isoformat(timespec="seconds")}
    if train_graphs is not None:
        statistics["train"] = _compute_statistics(train_graphs)
    if test_graphs is not None:
        statistics["test"] = _compute_statistics(test_graphs)

    return train, test, statistics


def generate_pool_family(
    spec: DatasetSpec,
) -> "list[tuple[str, Dataset, Dataset, DatasetSpec, dict]]":
    """For POOL_PREFIX specs: generate pool + test exactly once; return one entry per n_train size.

    generator_params must contain:
      "pool_size"     — total pool size (even); all train sets are strict prefixes of it
      "n_train_sizes" — list of ints, each ≤ pool_size and even

    All returned entries share the identical test set (generated after the full pool,
    excluding every pool graph). This guarantees test disjointness for every prefix.

    Returns list of (name, train_dataset, test_dataset, child_spec, statistics).
    """
    assert spec.generator == GeneratorType.POOL_PREFIX
    pool_size     = spec.generator_params["pool_size"]
    n_train_sizes = spec.generator_params["n_train_sizes"]
    assert pool_size % 2 == 0, "pool_size must be even"
    assert all(0 < n <= pool_size and n % 2 == 0 for n in n_train_sizes), (
        "every n_train_sizes entry must be even and ≤ pool_size"
    )

    rng = np.random.default_rng(spec.seed)
    gen: GraphGenerator = lambda r: _generate_one_graph_uniform_p(spec.n_nodes, r)

    # Generate full pool once — all train sets are strict prefixes
    pool_graphs = _generate_balanced(pool_size // 2, gen, rng)
    pool_graphs_connected = [g for g in pool_graphs if g.is_connected()]
    pool_graphs_disconnected = [g for g in pool_graphs if not g.is_connected()]
    pool_edges  = {g.edges for g in pool_graphs}

    # Generate the shared test set once, excluding the entire pool
    test_graphs = _generate_balanced(spec.n_test // 2, gen, rng, exclude=pool_edges)
    test_stats  = _compute_statistics(test_graphs)
    generated_at = datetime.now().isoformat(timespec="seconds")

    metadata_base = {
        "spec_name": spec.name,
        "n_nodes": spec.n_nodes,
        "generator": spec.generator.value,
        "generator_params": spec.generator_params,
        "seed": spec.seed,
    }

    results = []
    for n_train in n_train_sizes:
        name = f"{spec.name}_{n_train}"
        train_graphs = (
            pool_graphs_connected[: n_train // 2]
            + pool_graphs_disconnected[: n_train // 2]
        )

        child_spec = DatasetSpec(
            name=name, n_nodes=spec.n_nodes,
            n_train=n_train, n_test=spec.n_test,
            generator=spec.generator,
            generator_params=spec.generator_params,
            seed=spec.seed,
        )
        train = Dataset(name=f"{name}_train", graphs=train_graphs,
                        metadata={**metadata_base, "split": "train"})
        test  = Dataset(name=f"{name}_test",  graphs=test_graphs,
                        metadata={**metadata_base, "split": "test"})
        stats = {
            "generated_at": generated_at,
            "train": _compute_statistics(train_graphs),
            "test":  test_stats,
        }
        results.append((name, train, test, child_spec, stats))

    return results


# --- High-diameter graph generation ---

def construct_hard_test_distribution(
    n_nodes: int,
    target_diameter_weights: dict[int, float],
) -> tuple[dict[Graph, float], dict[Graph, float]]:
    """Build (q_connected, q_disconnected) over the universe of labeled graphs on n_nodes nodes.

    Each returned dict gives the joint probability q(G) restricted to its
    class; q_connected sums to 0.5 and q_disconnected sums to 0.5, so
    together they form a distribution on the universe.

    The construction targets three properties:

      1. Class balance: q(connected) = q(disconnected) = 0.5.       (exact)
      2. Diameter skew: among connected graphs, diameter d gets mass
         proportional to target_diameter_weights[d]; diameters absent
         from the dict get zero mass.                                (exact)
      3. Class-matched edge marginal: q(e | connected) ≈ q(e | disc).
         A target marginal q_edge is built as the bin-weighted mixture
         of p(e | bin) and used to allocate per-bin mass. When some
         (bin, edge_count) cells are empty (the bin can't achieve that
         edge count), each bin renormalizes over the edge counts it can
         reach, so this property holds only approximately.       (approximate)

    The universe is partitioned into (bin, edge_count) cells, where bin
    is the connected diameter or "disconnected"; within each cell mass
    is split uniformly across graphs.
    """

    # Validate the diameter keys
    for d in target_diameter_weights:
        assert d > 0, "diameter must be positive integer"
        assert d <= n_nodes - 1, f"diameter cannot exceed n_nodes - 1 = {n_nodes - 1}"

    # Local copy normalized to sum to 0.5 (the total mass for the connected class).
    # Never mutate the caller's dict.
    weight_sum = sum(target_diameter_weights.values())
    assert weight_sum > 0, "at least one diameter must have positive weight"
    weights: dict[int, float] = {d: w / weight_sum * 0.5 for d, w in target_diameter_weights.items()}

    # Partition the universe by connected, diameter, edge_count.
    connected_by_diameter: dict[int, dict[int, list[Graph]]] = {}
    disconnected: dict[int, list[Graph]] = {}

    for g in _enumerate_all_graphs(n_nodes):
        if g.is_connected():
            connected_by_diameter.setdefault(_diameter(g), {}).setdefault(_edge_count(g), []).append(g)
        else:
            disconnected.setdefault(_edge_count(g), []).append(g)

    # Target edge marginal q(edge_count) as the bin-weighted mixture of p(edge_count | bin),
    # where p(edge_count | bin) = |cell(bin, edge_count)| / |bin|.
    q_edge: dict[int, float] = {edge_count: 0.0 for edge_count in range(n_nodes * (n_nodes - 1) // 2 + 1)}

    bin_size_disc = sum(len(graphs) for graphs in disconnected.values())
    for edge_count, graphs in disconnected.items():
        q_edge[edge_count] += 0.5 * len(graphs) / bin_size_disc

    for diameter, weight in weights.items():
        cells = connected_by_diameter.get(diameter, {})
        bin_size = sum(len(graphs) for graphs in cells.values())
        if bin_size == 0:
            continue
        for edge_count, graphs in cells.items():
            q_edge[edge_count] += weight * len(graphs) / bin_size

    # Per-graph probabilities. Within each bin, mass is allocated to (bin, ec)
    # cells proportional to q_edge[ec] restricted to ec values achievable in
    # the bin, then spread uniformly across the cell's graphs. Per-bin
    # normalization keeps both class balance and the diameter marginal exact;
    # the cross-class edge marginal is approximate when bin supports differ.
    q_disconnected: dict[Graph, float] = {}
    disc_achievable = sum(q_edge[ec] for ec in disconnected)
    assert disc_achievable > 0, "no disconnected graphs reachable under q_edge support"
    for edge_count, graphs in disconnected.items():
        per_graph = 0.5 * q_edge[edge_count] / disc_achievable / len(graphs)
        for g in graphs:
            q_disconnected[g] = per_graph

    q_connected: dict[Graph, float] = {}
    for diameter, weight in weights.items():
        cells = connected_by_diameter.get(diameter, {})
        achievable = sum(q_edge[ec] for ec in cells)
        if achievable == 0:
            continue
        for edge_count, graphs in cells.items():
            per_graph = weight * q_edge[edge_count] / achievable / len(graphs)
            for g in graphs:
                q_connected[g] = per_graph

    assert np.isclose(sum(q_connected.values()),    0.5)
    assert np.isclose(sum(q_disconnected.values()), 0.5)

    return q_connected, q_disconnected


def sample_hard_test_set(
    n_nodes: int,
    n_samples: int,
    target_diameter_weights: dict[int, float],
    rng: np.random.Generator,
) -> list[Graph]:
    """Sample n_samples graphs with 50/50 class balance, without replacement.

    Draws n_samples // 2 from each of the connected and disconnected
    distributions, then shuffles the combined list.
    """
    assert n_samples % 2 == 0, "n_samples must be even for 50/50 balance"
    q_connected, q_disconnected = construct_hard_test_distribution(n_nodes, target_diameter_weights)

    def sample_from(q: dict[Graph, float]) -> list[Graph]:
        graphs = list(q.keys())
        probs = np.array([q[g] for g in graphs])
        probs = probs / probs.sum()  # q sums to 0.5 over its class; rescale to 1 for np.choice
        indices = rng.choice(len(graphs), size=n_samples // 2, replace=False, p=probs)
        return [graphs[i] for i in indices]

    combined = sample_from(q_connected) + sample_from(q_disconnected)
    perm = rng.permutation(len(combined))
    return [combined[i] for i in perm]


# def diagnose_distribution(
#     samples: list[Graph],
#     q_graph: dict[Graph, float],
# ) -> dict:
#     """Verify the constructed distribution matches its design constraints."""
#     # Marginal class balance
#     p_connected = sum(1 for G in samples if G.is_connected()) / len(samples)
    
#     # Edge distribution per class
#     edges_connected = Counter(num_edges(G) for G in samples if G.is_connected())
#     edges_disconnected = Counter(num_edges(G) for G in samples if not G.is_connected())
#     edges_connected_norm = {ec: c / sum(edges_connected.values()) for ec, c in edges_connected.items()}
#     edges_disconnected_norm = {ec: c / sum(edges_disconnected.values()) for ec, c in edges_disconnected.items()}
#     all_ecs = set(edges_connected_norm) | set(edges_disconnected_norm)
#     tv_edge = 0.5 * sum(
#         abs(edges_connected_norm.get(ec, 0) - edges_disconnected_norm.get(ec, 0))
#         for ec in all_ecs
#     )
    
#     # Diameter distribution among connected
#     diameters = Counter(diameter(G) for G in samples if G.is_connected())
    
#     # Trivial-baseline accuracy: best threshold on edge count
#     # (sweep over thresholds, report the best)
#     best_acc = 0
#     for threshold in range(0, 16):
#         correct = sum(
#             1 for G in samples
#             if (num_edges(G) > threshold) == G.is_connected()
#         )
#         acc = correct / len(samples)
#         best_acc = max(best_acc, acc)
    
#     return {
#         "n_samples": len(samples),
#         "p_connected": p_connected,
#         "tv_edge_distance_between_classes": tv_edge,
#         "diameter_distribution_connected": dict(diameters),
#         "best_edge_threshold_accuracy": best_acc,
#     }


# --- Serialization ---

def _graph_to_dict(g: Graph) -> dict:
    return {
        "n_nodes": g.n_nodes,
        "edges": [list(e) for e in g.edges],
        "label": g.label,
    }


def _dict_to_graph(d: dict) -> Graph:
    return Graph(
        n_nodes=d["n_nodes"],
        edges=tuple((e[0], e[1]) for e in d["edges"]),
        label=d["label"],
    )


def save_dataset_split(
    train: Dataset | None,
    test: Dataset | None,
    spec: DatasetSpec,
    statistics: dict,
    output_dir: str | Path,
) -> None:
    """
    Write the present splits to disk:
       - spec.json        (always, DatasetSpec for reproducibility)
       - statistics.json  (always, computed stats for inspection)
       - train.json       (only when train is not None)
       - test.json        (only when test is not None)
    """
    assert train is not None or test is not None, "at least one of train/test must be provided"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "spec.json").write_text(json.dumps(spec.as_dict(), indent=2))
    (output_dir / "statistics.json").write_text(json.dumps(statistics, indent=2))
    if train is not None:
        (output_dir / "train.json").write_text(json.dumps([_graph_to_dict(g) for g in train.graphs], indent=2))
    if test is not None:
        (output_dir / "test.json").write_text(json.dumps([_graph_to_dict(g) for g in test.graphs], indent=2))


def load_dataset_split(input_dir: str | Path) -> tuple[Dataset | None, Dataset | None, DatasetSpec]:
    """Load a dataset directory. Missing train.json / test.json are returned as None."""
    input_dir = Path(input_dir)

    spec_dict = json.loads((input_dir / "spec.json").read_text())
    spec_dict["generator"] = GeneratorType(spec_dict["generator"])
    spec = DatasetSpec(**spec_dict)

    metadata = {
        "spec_name": spec.name,
        "n_nodes": spec.n_nodes,
        "generator": spec.generator.value,
        "generator_params": spec.generator_params,
        "seed": spec.seed,
    }

    train_path = input_dir / "train.json"
    test_path  = input_dir / "test.json"
    train = (Dataset(name=f"{spec.name}_train",
                     graphs=[_dict_to_graph(d) for d in json.loads(train_path.read_text())],
                     metadata={**metadata, "split": "train"})
             if train_path.exists() else None)
    test  = (Dataset(name=f"{spec.name}_test",
                     graphs=[_dict_to_graph(d) for d in json.loads(test_path.read_text())],
                     metadata={**metadata, "split": "test"})
             if test_path.exists() else None)

    return train, test, spec


# --- The dataset matrix ---

# Generated 12.05.2026
UNIFORM_DATASET_SPECS = [
    DatasetSpec(name="n4_complete", n_nodes=4, n_train=64, n_test=64,
                generator=GeneratorType.ENUMERATE_ALL,
                generator_params={}, seed=0),
    DatasetSpec(name="n6_uniform", n_nodes=6, n_train=200, n_test=1000,
                generator=GeneratorType.UNIFORM_P,
                generator_params={}, seed=2346),
    DatasetSpec(name="n8_uniform", n_nodes=8, n_train=200, n_test=1000,
                generator=GeneratorType.UNIFORM_P,
                generator_params={}, seed=2347),
]

# Generated 15.05.2026
HARD_TEST_SPECS = [
    DatasetSpec(name="n6_hard_test", n_nodes=6, n_train=0, n_test=400,
                generator=GeneratorType.HARD_TEST,
                generator_params={"target_diameter_weights": {2: 0.05, 3: 0.10, 4: 0.15, 5: 20}},
                seed=2349),
]


# Generated 20.05.2026
SPLIT_DATASET = [
    # n6_samples: one spec generates pool + all prefix splits in a single RNG run
    DatasetSpec(
        name="n6_samples",
        n_nodes=6,
        n_train=400,
        n_test=1000,
        generator=GeneratorType.POOL_PREFIX,
        generator_params={
            "pool_size": 400,
            "n_train_sizes": [20, 40, 80, 160, 320, 400],
        },
        seed=2348,
    ),
    # n4_samples: one spec generates pool + all prefix splits in a single RNG run
    DatasetSpec(
        name="n4_samples",
        n_nodes=4,
        n_train=32,
        n_test=16,
        generator=GeneratorType.POOL_PREFIX,
        generator_params={"pool_size": 32, "n_train_sizes": [4, 8, 16, 32]},
        seed=1410,
    ),
]


def main(output_root: str | Path = "datasets") -> None:
    """Generate the datasets listed in SPLIT_DATASET and write to disk.

    Edit SPLIT_DATASET to choose what to (re)generate — e.g. swap in entries
    from HARD_TEST_SPECS or UNIFORM_DATASET_SPECS.
    """
    output_root = Path(output_root)
    print(f"Generating datasets to {output_root}")
    for spec in SPLIT_DATASET:
        if spec.generator == GeneratorType.POOL_PREFIX:
            sizes = spec.generator_params["n_train_sizes"]
            print(f"Generating {spec.name} pool family {sizes}...")
            for name, train, test, child_spec, stats in generate_pool_family(spec):
                save_dataset_split(train, test, child_spec, stats, output_root / name)
                train_stats = stats["train"]
                print(f"  {name}: train={len(train.graphs)}, test={len(test.graphs)}, "
                      f"conn/disc={train_stats['n_connected']}/{train_stats['n_disconnected']}")
        else:
            print(f"Generating {spec.name}... ", end="", flush=True)
            train, test, stats = generate_dataset(spec)
            save_dataset_split(train, test, spec, stats, output_root / spec.name)

            # Summary line uses train stats when present, else test (test-only generators).
            split_label = "train" if "train" in stats else "test"
            split_stats = stats[split_label]
            diam = split_stats["mean_diameter_when_connected"]
            diam_str = f"{diam:.2f}" if diam is not None else "N/A"
            print(
                f"done. {split_label}: "
                f"{split_stats['n_connected']}/{split_stats['n_disconnected']} (conn/disc), "
                f"mean diameter (conn) = {diam_str}, "
                f"mean edges = {split_stats['mean_edges']:.1f}"
            )

if __name__ == "__main__":
    main()
