import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from classical import (
    PolynomialSpec,
    MultivariatePolynomial,
    ClassicalTrainingConfig,
    train_classical,
)
from data_types import Dataset, Graph
from training import TrainingResult

# ---- parameter counts ----
print("Parameter counts:")
print(f"  q=4: {[(k, PolynomialSpec(4, k).n_params) for k in range(7)]}")
assert PolynomialSpec(4, 6).n_params == 64

# ---- monomial ordering ----
spec = PolynomialSpec(4, 6)
m = MultivariatePolynomial(spec)
assert len(m.monomials) == 64
assert m.monomials[0] == ()
sizes = [len(t) for t in m.monomials]
assert sizes == sorted(sizes)
print("monomial ordering OK")

# ---- exact fit at full degree on all 64 labelled graphs of n=4 ----
rng = np.random.default_rng(0)
edge_slots = [(a,b) for a in range(4) for b in range(a+1,4)]
graphs = []
for mask in range(64):
    edges = tuple(e for i, e in enumerate(edge_slots) if (mask >> i) & 1)
    label = int(rng.choice([-1, 1]))
    graphs.append(Graph(n_nodes=4, edges=edges, label=label))
ds = Dataset(name="test", graphs=graphs, metadata={})

config = ClassicalTrainingConfig(n_nodes=4, degree=6, seed=0, ridge=0.0)
result = train_classical(config, ds, test_data=ds)
print(f"q=4, k=6 fit: train_mse={result.loss_history[0]:.2e}, train_acc={result.train_accuracy_history[0]:.4f}")
assert result.loss_history[0] < 1e-20
assert result.train_accuracy_history[0] == 1.0

# Verify result types
assert isinstance(result, TrainingResult)
assert isinstance(result.final_params["w"], np.ndarray)
assert isinstance(result.loss_history, np.ndarray)
assert result.loss_history.shape == (1,)
assert result.train_accuracy_history.shape == (1,)
assert result.test_accuracy_history.shape == (1,)
assert result.config is config
print("result types and shapes OK")

# ---- single-graph prediction with numpy params dict ----
params = {"w": result.final_params["w"]}
g = graphs[42]
v = m.predict_value(params, g.edges)
lbl = m.predict_label(params, g.edges)
print(f"single graph: predict_value={v:.6f}, predict_label={lbl}, true_label={g.label}")
assert lbl == g.label
assert isinstance(v, float)
assert isinstance(lbl, int)

# ---- batch helpers on the model -----------------------------------------
Phi, y = m.design_matrix(ds)
assert Phi.shape == (64, 64) and y.shape == (64,)
batch_values = m.predict_values_batch(params, Phi)
batch_labels = m.predict_labels_batch(params, Phi)
batch_acc = m.accuracy_batch(params, Phi, y)
assert batch_values.shape == (64,)
assert batch_labels.shape == (64,) and set(np.unique(batch_labels).tolist()) <= {-1, 1}
assert batch_acc == 1.0
# Per-row batch values must match the per-graph predict_value.
for i, graph in enumerate(graphs):
    assert abs(batch_values[i] - m.predict_value(params, graph.edges)) < 1e-12
print("batch methods OK")

# ---- low-degree underfits, high-ridge does not error ----
result2 = train_classical(ClassicalTrainingConfig(n_nodes=4, degree=2, seed=0), ds, test_data=ds)
print(f"q=4, k=2 fit: train_mse={result2.loss_history[0]:.4f}, train_acc={result2.train_accuracy_history[0]:.4f}")
assert result2.loss_history[0] > 1e-6

result3 = train_classical(ClassicalTrainingConfig(n_nodes=4, degree=6, seed=0, ridge=0.1), ds, test_data=ds)
print(f"q=4, k=6, ridge=0.1: train_mse={result3.loss_history[0]:.4f}, train_acc={result3.train_accuracy_history[0]:.4f}")

# ---- underdetermined ----
ds_small = Dataset(name="small", graphs=graphs[:10], metadata={})
result4 = train_classical(ClassicalTrainingConfig(n_nodes=4, degree=6, seed=0), ds_small, test_data=ds)
print(f"underdetermined (N=10, P=64): train_mse={result4.loss_history[0]:.2e}, test_acc={result4.test_accuracy_history[0]:.4f}")

# ---- initialize_parameters works without fitting ----
m2 = MultivariatePolynomial(spec)
init_params = m2.initialize_parameters(seed=42)
assert isinstance(init_params["w"], np.ndarray)
assert init_params["w"].shape == (64,)
_ = m2.predict_value(init_params, graphs[0].edges)
_ = m2.predict_label(init_params, graphs[0].edges)
print("initialize_parameters path OK")

# ---- no-test-data path ----
result5 = train_classical(ClassicalTrainingConfig(n_nodes=4, degree=6, seed=0), ds, test_data=None)
assert result5.test_accuracy_history.shape == (1,)
assert result5.test_accuracy_history[0] == 0.0
print("no-test-data path OK")

# ---- ClassicalTrainingConfig.into_polynomial_spec parity ------------------
cfg = ClassicalTrainingConfig(n_nodes=4, degree=3, seed=7, ridge=0.0)
assert cfg.into_polynomial_spec() == PolynomialSpec(n_nodes=4, degree=3)
print("ClassicalTrainingConfig.into_polynomial_spec OK")

print("\nAll smoke checks passed.")
