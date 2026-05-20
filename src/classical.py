"""Classical polynomial-regression baseline for RQ3.

A degree-k multivariate polynomial in the binary edge indicators of a
graph on q nodes. On binary inputs the encoding-degree derivation (see
report/rq3_report_excerpts.typ, section 2.2) bounds the degree of the
quantum model's output in A by binom(q, 2), so the natural
matched-expressivity baseline is this polynomial with
degree = binom(q, 2). For q = 4 that gives 64 parameters and spans the
full Boolean function class on the 6 edge bits.

The model is linear in its parameters w. With MSE loss and labels in
plus/minus one this admits a closed-form least-squares solution; no
iterative optimiser, no gradient descent. Training is one linear solve.

Pure numpy. No torch; no autograd path exists for this model so the
torch interface would be misleading. PolynomialSpec mirrors CircuitSpec,
ClassicalTrainingConfig mirrors TrainingConfig, and train_classical
returns the same TrainingResult dataclass as training.train so that
downstream orchestration code can treat both backends symmetrically.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np

from data_types import Dataset, EdgeList
from training import TrainingResult


# ---------------------------------------------------------------------------
# Model spec and parameter accounting
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PolynomialSpec:
    """Static specification for a degree-k polynomial in the
    binom(q, 2) edge indicators of a graph on q nodes.

    Mirrors CircuitSpec: pure data, hashable, holds only the structural
    parameters needed to materialise a model.
    """
    n_nodes: int
    degree: int

    def __post_init__(self):
        n_edges = comb(self.n_nodes, 2)
        assert 0 <= self.degree <= n_edges, (
            f"degree must lie in [0, C(n_nodes, 2)] = [0, {n_edges}], "
            f"got {self.degree}"
        )

    @property
    def n_edges(self) -> int:
        """Number of edge slots, binom(n_nodes, 2)."""
        return comb(self.n_nodes, 2)

    @property
    def n_params(self) -> int:
        """Total parameter count: sum of binom(n_edges, d) for d in 0..degree.

        At degree = n_edges this equals 2 ** n_edges, the dimension of
        the full Boolean function class on the edge bits.
        """
        return sum(comb(self.n_edges, d) for d in range(self.degree + 1))


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class MultivariatePolynomial:
    """Degree-k multivariate polynomial on the binary edge indicators
    of a graph.

    Lifecycle mirrors ConnectivityCircuit exactly:
        m = MultivariatePolynomial(spec)
        params = m.initialize_parameters(seed)        # numpy w
        y_hat  = m.predict_value(params, edges)       # float
        y_pred = m.predict_label(params, edges)       # +/-1

    The model is

        h(A; w) = sum over S of  w_S  *  product over (a, b) in S of A_{a,b}

    where S ranges over edge-pair subsets of size at most degree and A
    in 0/1 to the power n_edges is the edge indicator vector. The
    constant term (empty S) plays the role of the affine bias b in the
    quantum model; there is no separate scale parameter because any
    scalar prefactor is absorbed into w.

    Monomial ordering is canonical: by subset size ascending, then
    lexicographic on the tuple of edge-slot indices. This order is fixed
    at construction and is the index order used by both the per-graph
    predict_* methods and the batch design_matrix.
    """

    def __init__(self, spec: PolynomialSpec):
        self.spec = spec

        # Canonical ordering of edge slots: lexicographic on (a, b) with
        # a < b. This is the order used to convert an EdgeList into the
        # binary indicator vector A.
        self._edge_slots: list[tuple[int, int]] = [
            (a, b)
            for a in range(spec.n_nodes)
            for b in range(a + 1, spec.n_nodes)
        ]
        assert len(self._edge_slots) == spec.n_edges
        self._edge_to_index: dict[tuple[int, int], int] = {
            e: i for i, e in enumerate(self._edge_slots)
        }

        # Monomial list: each monomial is a tuple of edge-slot indices,
        # sorted ascending. Empty tuple is the constant term.
        self._monomials: list[tuple[int, ...]] = []
        for d in range(spec.degree + 1):
            for subset in combinations(range(spec.n_edges), d):
                self._monomials.append(subset)
        assert len(self._monomials) == spec.n_params

    # -- introspection --------------------------------------------------

    @property
    def n_params(self) -> int:
        return self.spec.n_params

    @property
    def monomials(self) -> list[tuple[int, ...]]:
        """Read-only view of the monomial index list.

        Entry i is the tuple of edge-slot indices whose product gives
        the i-th monomial. The constant term (empty tuple) is at index 0.
        """
        return self._monomials

    # -- params ---------------------------------------------------------

    def initialize_parameters(self, seed: int) -> dict[str, np.ndarray]:
        """Initialise weights w from N(0, 1/sqrt(n_params)).

        The closed-form solver overwrites these immediately, so the
        initialisation only matters for downstream code that calls the
        predict methods before fitting. Seeding makes that path
        deterministic.
        """
        rng = np.random.default_rng(seed)
        w = rng.standard_normal(self.n_params) / (self.n_params ** 0.5)
        return {"w": w}

    # -- featurisation --------------------------------------------------

    def edges_to_indicator(self, edges: EdgeList) -> np.ndarray:
        """Convert an edge list to the binary indicator vector A of
        length n_edges, in canonical edge-slot order.
        A is simply flattened upper triangle of the adjacency matrix.
        """
        A = np.zeros(self.spec.n_edges, dtype=np.float64)
        for e in edges:
            idx = self._edge_to_index.get(e)
            assert idx is not None, (
                f"Edge {e} is not a valid edge slot on {self.spec.n_nodes} "
                f"nodes; edges must be sorted tuples (i, j) with "
                f"0 <= i < j < n_nodes"
            )
            A[idx] = 1.0
        return A

    def features(self, edges: EdgeList) -> np.ndarray:
        """Feature vector phi(A) of length n_params: the product of the
        indicators selected by each monomial.
        """
        A = self.edges_to_indicator(edges)
        phi = np.empty(self.n_params, dtype=np.float64)
        for i, monomial in enumerate(self._monomials):
            # phi[i] is the dot product of the indicator with the i-th monomial 
            # (both are binary), so phi[i] = 0 or 1
            phi[i] = 1.0 if len(monomial) == 0 else float(np.prod(A[list(monomial)]))
        assert phi.shape == (self.n_params,)
        return phi

    def design_matrix(self, dataset: Dataset) -> tuple[np.ndarray, np.ndarray]:
        """Build the design matrix Phi of shape (N, P) and the label
        vector y of shape (N,) for a dataset.

        N - number of data points/graphs
        P - number of parameters/edge slots

        The Phi matrix can be understood as which monomial coefficients are
        selected for a given datapoint.

        Phi stacks the per-graph feature vectors and y stacks the labels
        in the same order. Once computed, all training and evaluation
        reduce to matrix algebra on these two arrays.
        """
        assert all(g.n_nodes == self.spec.n_nodes for g in dataset.graphs), (
            f"Dataset n_nodes does not match PolynomialSpec.n_nodes "
            f"({self.spec.n_nodes})"
        )
        N = len(dataset.graphs)
        P = self.n_params
        Phi = np.empty((N, P), dtype=np.float64)
        y = np.empty(N, dtype=np.float64)
        for k, graph in enumerate(dataset.graphs):
            Phi[k] = self.features(graph.edges)
            y[k] = float(graph.label)
        assert Phi.shape == (N, P) and y.shape == (N,)
        return Phi, y

    # -- prediction (per-graph) -----------------------------------------

    def predict_value(self, params: dict[str, np.ndarray], edges: EdgeList) -> float:
        """Scalar model output, the inner product of w and phi(A).

        Returns a Python float. Matches ConnectivityCircuit.predict_value.
        """
        w = params["w"]
        assert w.shape == (self.n_params,), (
            f"w has shape {tuple(w.shape)}, expected ({self.n_params},)"
        )
        phi = self.features(edges)
        return float(np.dot(w, phi))

    def predict_label(self, params: dict[str, np.ndarray], edges: EdgeList) -> int:
        """Sign threshold of predict_value. Returns plus or minus one.

        Convention matches Graph.label: minus one for connected, plus
        one for disconnected. The boundary case (output exactly zero) is
        assigned minus one to break the tie; the closed-form solver
        makes exact zeros extremely unlikely on real data.
        """
        return +1 if self.predict_value(params, edges) > 0.0 else -1

    # -- prediction (batch, on precomputed design matrix) ---------------

    def predict_values_batch(
        self,
        params: dict[str, np.ndarray],
        Phi: np.ndarray,
    ) -> np.ndarray:
        """Vectorised model output on a precomputed design matrix.

        Equivalent to calling predict_value once per row of Phi, but in
        one matrix-vector multiply. Returns an array of shape (N,).
        """
        w = params["w"]
        N, P = Phi.shape
        assert w.shape == (P,), f"w has shape {tuple(w.shape)}, expected ({P},)"
        return Phi @ w

    def predict_labels_batch(
        self,
        params: dict[str, np.ndarray],
        Phi: np.ndarray,
    ) -> np.ndarray:
        """Vectorised label prediction. Returns an int array of shape
        (N,) with entries in {-1, +1}. Tie-break at zero goes to minus
        one, matching predict_label.
        """
        values = self.predict_values_batch(params, Phi)
        return np.where(values > 0.0, 1, -1).astype(np.int64)

    def accuracy_batch(
        self,
        params: dict[str, np.ndarray],
        Phi: np.ndarray,
        y: np.ndarray,
    ) -> float:
        """Classification accuracy of the model on (Phi, y)."""
        assert Phi.shape[0] == y.shape[0]
        pred = self.predict_labels_batch(params, Phi)
        return float(np.mean(pred == y.astype(np.int64)))


# ---------------------------------------------------------------------------
# Closed-form training
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ClassicalTrainingConfig:
    """Mirrors training.TrainingConfig but for the classical baseline.

    Fields flatten the PolynomialSpec the same way TrainingConfig
    flattens CircuitSpec; into_polynomial_spec() reconstructs the spec.
    The seed field is present for interface parity — the closed-form
    solver does not use it, but initialize_parameters() does, and
    keeping it in the config makes the run identity reproducible.
    """
    n_nodes: int
    degree: int
    seed: int
    ridge: float = 0.0  # L2 regularisation strength; zero means
                        # plain least-squares via lstsq.

    def into_polynomial_spec(self) -> PolynomialSpec:
        return PolynomialSpec(n_nodes=self.n_nodes, degree=self.degree)


def train_classical(
    config: ClassicalTrainingConfig,
    train_data: Dataset,
    test_data: Dataset | None = None,
    show_progress: bool = False,
) -> TrainingResult:
    """Closed-form ridge regression of the polynomial model on MSE loss.

    Solves the regularised normal equations
        (Phi^T Phi + ridge * I) w = Phi^T y
    via numpy.linalg.solve. With ridge equal to zero the solve falls
    back to lstsq for numerical stability on under-determined problems
    (N < P); this is the relevant regime for sample-efficiency sweeps.

    Signature mirrors training.train; show_progress is accepted for
    parity with the orchestrator's calling convention but is unused
    (there are no epochs to iterate over). The returned TrainingResult
    is identical in shape to a quantum result, with history arrays of
    length one carrying the post-fit MSE and accuracies.
    """
    assert config.ridge >= 0.0, f"ridge must be nonnegative, got {config.ridge}"
    _ = show_progress  # signature-parity argument; no iterative loop to display

    model = MultivariatePolynomial(config.into_polynomial_spec())
    Phi_train, y_train = model.design_matrix(train_data)
    N, P = Phi_train.shape

    if config.ridge > 0.0:
        gram = Phi_train.T @ Phi_train + config.ridge * np.eye(P)
        rhs = Phi_train.T @ y_train
        w = np.linalg.solve(gram, rhs)
    else:
        # lstsq is the right tool when N < P: it returns the minimum-norm
        # solution and does not crash on a singular Gram matrix.
        w, _, _, _ = np.linalg.lstsq(Phi_train, y_train, rcond=None)
    assert w.shape == (P,)

    params: dict[str, np.ndarray] = {"w": w}

    train_pred = Phi_train @ w
    train_mse = float(np.mean((y_train - train_pred) ** 2))
    train_acc = model.accuracy_batch(params, Phi_train, y_train)

    if test_data is not None:
        Phi_test, y_test = model.design_matrix(test_data)
        test_acc = model.accuracy_batch(params, Phi_test, y_test)
        test_history = np.array([test_acc], dtype=np.float64)
    else:
        test_history = np.zeros(1, dtype=np.float64)

    return TrainingResult(
        config=config,
        final_params=params,
        loss_history=np.array([train_mse], dtype=np.float64),
        train_accuracy_history=np.array([train_acc], dtype=np.float64),
        test_accuracy_history=test_history,
    )
