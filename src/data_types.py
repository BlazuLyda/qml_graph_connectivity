from dataclasses import dataclass
from enum import Enum
from typing import Any

class AnsatzType(Enum):
    ONE_AXIS = "rx"     # W = Rx(theta) on each qubit
    TWO_AXIS = "rx_ry"  # W = Rx(theta_1) Ry(theta_2) on each qubit
    THREE_AXIS = "rx_ry_rz"  # W = Rx(theta_1) Ry(theta_2) Rz(theta_3) on each qubit

    def thetas_per_layer(self) -> int:
        return {AnsatzType.ONE_AXIS: 1, AnsatzType.TWO_AXIS: 2, AnsatzType.THREE_AXIS: 3}[self]


class ReuploadingType(Enum):
    FIXED = "fixed"     # M = e^(i H_G), no trainable gamma
    VARIED = "varied"   # M_j = e^(i gamma_j H_G), trainable gamma_j

    def has_gamma(self) -> bool:
        return self == ReuploadingType.VARIED


EdgeList = tuple[tuple[int, int], ...]   # sorted, deduplicated

@dataclass(frozen=True)
class Graph:
    n_nodes: int
    edges: EdgeList
    label: int  # -1 connected, +1 disconnected

    @staticmethod
    def create(n_nodes: int, edges: EdgeList, connected: bool) -> "Graph":
        label = -1 if connected else +1 # -1 connected, +1 disconnected (assignment convention)
        return Graph(n_nodes=n_nodes, edges=edges, label=label)

    def __post_init__(self):
        assert self.label in (-1, +1)
        for (i, j) in self.edges:
            assert 0 <= i < j < self.n_nodes, "Edges must respect node indexing and be sorted (i < j)"
    
    def is_connected(self) -> bool:
        return self.label == -1


@dataclass
class Dataset:
    name: str
    graphs: list[Graph]
    metadata: dict   # generator name, params, seed, etc.

    def __post_init__(self):
        assert all(g.n_nodes == self.graphs[0].n_nodes for g in self.graphs), \
            "All graphs in a dataset must have the same number of qubits"
