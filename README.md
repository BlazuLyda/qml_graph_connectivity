# Learning Graph Connectivity with a Permutation-Equivariant Variational Quantum Circuit

A small research project on quantum machine learning, completed as a mini-project for the *Applied Quantum Algorithms* course (2026). The project trains a variational quantum circuit (VQC) to classify whether undirected graphs are connected, and compares the quantum model against a classical polynomial baseline at matched expressive degree.

**The full write-up is in [`report.pdf`](report.pdf)** — it is the canonical reference for the theory, experimental setup, and findings.

## Highlights

- **A depth threshold exists for genuine connectivity learning.** Shallow circuits ($L \leq 3$) reach >90% accuracy on the natural random-graph test distribution but score *below random* on a distribution constructed to defeat the edge-count proxy. The model only learns connectivity reliably at $L = 12$ for $q = 6$ qubits.

- **Adding $R_z$ to the variational layer does not help.** Despite a 50% increase in parameters per layer, the `THREE_AXIS` ansatz performs within seed noise of `TWO_AXIS` — an outcome predicted by the diagonal structure of the IsingZZ encoding.

- **The quantum model beats the classical polynomial baseline at small data.** On 4-node graphs, the permutation-equivariant VQC dominates a degree-6 free-coefficient polynomial regression at every training-set size in the sweep (4 to 32 graphs), with the largest gap in the data-scarce regime.

The report covers four research questions in total: training stability (RQ1), depth threshold (RQ2), ansatz comparison (RQ3), and classical baseline (RQ4).

## Repository layout

```
report.pdf            Compiled report (~17 pages)
src/                  Python source
  circuit.py          ConnectivityCircuit, PennyLane QNode
  training.py         Training loop, MSE loss, gradient computation
  data.py             Graph generation: uniform-p, pool-prefix, hard-test
  classical.py        Polynomial baseline with closed-form least-squares fit
  exp_utils.py        Experiment orchestration (resume, parallel runs)
  plots.py            Plotting helpers
  experiments.ipynb               Driver for RQ1-RQ3
  classical_comparison_exp.ipynb  Driver for RQ4
report/               Typst sources for report.pdf
datasets/             Generated datasets (n4_complete, n6_uniform, n6_hard_test, ...)
results/              Saved experiment outputs (one folder per experiment)
```

## Tech stack

Python 3.11 with [PennyLane](https://pennylane.ai/) for the quantum circuit, PyTorch as the autograd and optimisation backend (via PennyLane's `torch` interface), NetworkX for graph utilities, and NumPy + Matplotlib for everything else. The report is written in [Typst](https://typst.app/).

## Reproducing

The experiments are driven from the two notebooks under `src/`. Each cell builds an `ExperimentConfig` and calls `run_experiment`, which writes per-run JSON outputs to `results/<experiment_id>/`. The longest single experiment (RQ2 deep training on $q = 6$) takes roughly a day on a 20-core machine; see report §6.2 for the full cost picture.

To rebuild the report locally:

```bash
typst compile report/report.typ report.pdf
```
