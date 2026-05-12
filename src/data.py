# data.py
"""Random graph dataset generation for connectivity classification."""

from __future__ import annotations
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
    ERDOS_RENYI   = "erdos_renyi"
    UNIFORM_P     = "uniform_p"     # p ~ U(0,1) per graph
    ENUMERATE_ALL = "enumerate_all" # full labeled-graph universe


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
        assert self.n_train > 0 and self.n_test > 0
        if self.generator != GeneratorType.ENUMERATE_ALL:
            assert self.n_train % 2 == 0, "n_train must be even for 50/50 balance"
            assert self.n_test % 2 == 0, "n_test must be even for 50/50 balance"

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
    edges = _sample_erdos_renyi_edges(n_nodes, p, rng)
    connected = _is_connected(n_nodes, edges)
    return Graph.create(n_nodes=n_nodes, edges=edges, connected=connected)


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



def _compute_statistics(graphs: list[Graph]) -> dict:
    """Summary stats. Diameter is computed only over connected graphs."""
    n_total = len(graphs)
    n_connected = sum(1 for g in graphs if g.is_connected())
    edge_counts = [len(g.edges) for g in graphs]

    diameters = []
    for g in graphs:
        if g.is_connected():
            nx_g = nx.Graph()
            nx_g.add_nodes_from(range(g.n_nodes))
            nx_g.add_edges_from(g.edges)
            diameters.append(nx.diameter(nx_g))

    return {
        "n_total": n_total,
        "n_connected": n_connected,
        "n_disconnected": n_total - n_connected,
        "mean_edges": float(np.mean(edge_counts)),
        "std_edges": float(np.std(edge_counts)),
        "mean_diameter_when_connected": float(np.mean(diameters)) if diameters else None,
        "max_diameter_when_connected": int(max(diameters)) if diameters else None,
    }


def generate_dataset(spec: DatasetSpec) -> tuple[Dataset, Dataset, dict]:
    """Generate balanced train/test datasets. Returns (train, test, statistics).

    Each Dataset has name = spec.name + "_train" or "_test" and metadata
    encoding the spec for traceability.
    """
    rng = np.random.default_rng(spec.seed)

    if spec.generator == GeneratorType.ERDOS_RENYI:
        p = spec.generator_params["p"]
        assert 0.0 < p < 1.0
        gen: GraphGenerator = lambda r: _generate_one_graph(spec.n_nodes, p, r)
        train_graphs = _generate_balanced(spec.n_nodes, gen, rng)
        train_edges  = {g.edges for g in train_graphs}
        test_graphs  = _generate_balanced(spec.n_nodes, gen, rng, exclude=train_edges)

    elif spec.generator == GeneratorType.UNIFORM_P:
        gen = lambda r: _generate_one_graph_uniform_p(spec.n_nodes, r)
        train_graphs = _generate_balanced(spec.n_nodes, gen, rng)
        train_edges  = {g.edges for g in train_graphs}
        test_graphs  = _generate_balanced(spec.n_nodes, gen, rng, exclude=train_edges)

    elif spec.generator == GeneratorType.ENUMERATE_ALL:
        all_graphs = _enumerate_all_graphs(spec.n_nodes)
        assert len(all_graphs) == spec.n_train == spec.n_test, (
            f"ENUMERATE_ALL: universe has {len(all_graphs)} graphs, "
            f"but spec has n_train={spec.n_train}, n_test={spec.n_test}"
        )
        train_graphs = all_graphs
        test_graphs  = all_graphs

    else:
        raise ValueError(f"Unknown generator: {spec.generator}")

    metadata = {
        "spec_name": spec.name,
        "n_nodes": spec.n_nodes,
        "generator": spec.generator.value,
        "generator_params": spec.generator_params,
        "seed": spec.seed,
    }

    train = Dataset(name=f"{spec.name}_train",
                    graphs=train_graphs,
                    metadata={**metadata, "split": "train"})
    test  = Dataset(name=f"{spec.name}_test",
                    graphs=test_graphs,
                    metadata={**metadata, "split": "test"})

    statistics = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "train": _compute_statistics(train_graphs),
        "test":  _compute_statistics(test_graphs),
    }

    return train, test, statistics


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
    train: Dataset,
    test: Dataset,
    spec: DatasetSpec,
    statistics: dict,
    output_dir: str | Path,
) -> None:
    """
    Write a train/test split to disk:
       - spec.json        (DatasetSpec, for reproducibility)
       - train.json       (list of graphs)
       - test.json        (list of graphs)
       - statistics.json  (computed stats for inspection)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "spec.json").write_text(json.dumps(spec.as_dict(), indent=2))
    (output_dir / "train.json").write_text(json.dumps([_graph_to_dict(g) for g in train.graphs], indent=2))
    (output_dir / "test.json").write_text(json.dumps([_graph_to_dict(g) for g in test.graphs], indent=2))
    (output_dir / "statistics.json").write_text(json.dumps(statistics, indent=2))


def load_dataset_split(input_dir: str | Path) -> tuple[Dataset, Dataset, DatasetSpec]:
    input_dir = Path(input_dir)

    spec_dict = json.loads((input_dir / "spec.json").read_text())
    spec_dict["generator"] = GeneratorType(spec_dict["generator"])
    spec = DatasetSpec(**spec_dict)

    train_graphs = [_dict_to_graph(d) for d in json.loads((input_dir / "train.json").read_text())]
    test_graphs = [_dict_to_graph(d) for d in json.loads((input_dir / "test.json").read_text())]

    metadata = {
        "spec_name": spec.name,
        "n_nodes": spec.n_nodes,
        "generator": spec.generator.value,
        "generator_params": spec.generator_params,
        "seed": spec.seed,
    }
    train = Dataset(name=f"{spec.name}_train", graphs=train_graphs, metadata={**metadata, "split": "train"})
    test = Dataset(name=f"{spec.name}_test",  graphs=test_graphs, metadata={**metadata, "split": "test"})

    return train, test, spec


# --- The dataset matrix ---

# Already generated
DEFAULT_DATASET_SPECS = [
    DatasetSpec(name="n4_sparse", n_nodes=4, n_train=120, n_test=40,
                generator=GeneratorType.ERDOS_RENYI,
                generator_params={"p": 0.40}, seed=0),
    DatasetSpec(name="n4_dense",  n_nodes=4, n_train=120, n_test=40,
                generator=GeneratorType.ERDOS_RENYI,
                generator_params={"p": 0.70}, seed=1),
    DatasetSpec(name="n6_sparse", n_nodes=6, n_train=120, n_test=40,
                generator=GeneratorType.ERDOS_RENYI,
                generator_params={"p": 0.30}, seed=2),
    DatasetSpec(name="n6_dense",  n_nodes=6, n_train=120, n_test=40,
                generator=GeneratorType.ERDOS_RENYI,
                generator_params={"p": 0.55}, seed=3),
    DatasetSpec(name="n8_sparse", n_nodes=8, n_train=120, n_test=40,
                generator=GeneratorType.ERDOS_RENYI,
                generator_params={"p": 0.25}, seed=4),
    DatasetSpec(name="n8_dense",  n_nodes=8, n_train=120, n_test=40,
                generator=GeneratorType.ERDOS_RENYI,
                generator_params={"p": 0.45}, seed=5),
]

DATASET_SPECS_1 = [
    DatasetSpec(name="n6_sparse", n_nodes=6, n_train=120, n_test=200,
                generator=GeneratorType.ERDOS_RENYI,
                generator_params={"p": 0.30}, seed=2345),
]

UNIFORM_DATASET_SPECS = [
    DatasetSpec(name="n4_uniform", n_nodes=4, n_train=64, n_test=64,
                generator=GeneratorType.ENUMERATE_ALL,
                generator_params={}, seed=0),
    DatasetSpec(name="n6_uniform", n_nodes=6, n_train=200, n_test=1000,
                generator=GeneratorType.UNIFORM_P,
                generator_params={}, seed=2346),
    DatasetSpec(name="n8_uniform", n_nodes=8, n_train=200, n_test=1000,
                generator=GeneratorType.UNIFORM_P,
                generator_params={}, seed=2347),
    DatasetSpec(name="n6_samples", n_nodes=6, n_train=400, n_test=1000,
                generator=GeneratorType.UNIFORM_P,
                generator_params={}, seed=2348),
]


def main(output_root: str | Path = "datasets") -> None:
    """Generate the uniform-p dataset matrix and write to disk."""
    output_root = Path(output_root)
    print(f"Generating datasets to {output_root}")
    for spec in UNIFORM_DATASET_SPECS:
        print(f"Generating {spec.name}... ", end="", flush=True)
        train, test, stats = generate_dataset(spec)
        save_dataset_split(train, test, spec, stats, output_root / spec.name)

        train_stats = stats["train"]
        diam = train_stats["mean_diameter_when_connected"]
        diam_str = f"{diam:.2f}" if diam is not None else "N/A"
        print(
            f"done. train: "
            f"{train_stats['n_connected']}/{train_stats['n_disconnected']} (conn/disc), "
            f"mean diameter (conn) = {diam_str}, "
            f"mean edges = {train_stats['mean_edges']:.1f}"
        )


if __name__ == "__main__":
    main()
