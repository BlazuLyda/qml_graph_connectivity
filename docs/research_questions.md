# Research Questions: Theoretical Framing

This document gives the theoretical motivation for each research question
in the project. It deliberately omits datasets, configurations, seed
counts, training schedules, and orchestration mechanics — those live in
`experiments.ipynb`, the source code under `src/`, and the per-RQ
analysis docs. For the current status of each RQ and the analysis
narratives, see CLAUDE.md $\S 9$, `rq1_hard_test_analysis.md`,
`rq4_analysis.md`, and `rq3_specification.md`.

## 1. Setting

We train a permutation-equivariant variational quantum classifier on
binary graph connectivity, for undirected graphs on $n$ nodes. The
circuit has $L$ layers, each applying

- an encoding block $M = e^{i \gamma H_G}$ with
  $H_G = \sum_{(i,j) \in E} \sigma_z^i \sigma_z^j$,
- a variational block $W_j(\theta_j)$ that is a tensor product of
  single-qubit Pauli rotations sharing parameters across qubits within
  the layer.

The readout is a permutation-invariant mean-$Z$ observable
$\langle O \rangle = \tfrac{1}{n} \sum_i \langle \sigma_z^i \rangle$
passed through an affine head $\hat{y} = a \langle O \rangle + b$.
See `report/theoretical.typ` for the full construction.

The theoretical writeup establishes that $\langle O \rangle$ is a
multivariate polynomial in the entries of $M$, whose degree grows with
$L$. For arbitrary $W_j$ the parameter-counting argument reads

$$
\text{trainable parameters} = O(n L)
\quad\text{vs.}\quad
\text{ambient polynomial space dimension} = \binom{n + L - 1}{L},
$$

so for fixed $n$ the reachable function family is a strict and rapidly
shrinking subset of the full polynomial space as $L$ grows.

Two caveats apply when transferring theory to experiments:

1. The theory treats $W_j$ as an arbitrary element of the unitary group.
   In the actual circuit $W_j$ is a shared-parameter tensor product of
   single-qubit rotations, so the reachable family is strictly smaller
   than the bound above suggests.
2. Connectivity is permutation-invariant and combinatorial; it is not a
   generic polynomial in the entries of $M$. Claims of the form
   "connectivity has degree $k$, hence $L = k$ suffices" conflate the
   model's hypothesis class with the target function's representation
   and should be avoided.

Theoretical predictions are therefore stated as qualitative shape
claims; experiments are responsible for locating specific values.

## 2. RQ7: Initialization Variance

### Hypothesis

The training landscape of a variational quantum circuit is non-convex.
Different random initializations of $\theta$ and $\gamma$ reach
different final loss values, so single-seed test accuracy is an
unreliable summary statistic.

### Falsification

If the seed-to-seed standard deviation of final test accuracy is small
relative to the smallest effect size of interest elsewhere, single-seed
reporting is defensible.

### Role in the project

RQ7 calibrates the seed budget for every other RQ. It is also a smoke
test for the training pipeline.

## 3. RQ1: Depth and the Empirical Threshold $L^\star$

### Hypothesis

The reachable function family grows with depth $L$ but is constrained
to a vanishing fraction of the ambient polynomial space. Two
qualitative predictions follow:

- There exists an empirical depth $L^\star$ below which the model
  cannot represent connectivity in its full generality.
- $L^\star$ depends on $n$: larger graphs admit longer shortest paths
  and require higher-degree polynomial composition to detect them.

For $L \ll L^\star$ accuracy should be poor; near $L^\star$ it should
rise sharply with $L$; for $L \gg L^\star$ it should saturate.

### Subtlety: $L^\star$ is defined relative to a test distribution

The empirical $L^\star$ depends on what the test distribution
demands of the model. On a uniform-$p$ distribution over graphs, edge
count is strongly correlated with the connectivity label: sparse graphs
are usually disconnected, dense graphs usually connected. A model that
has only learned "low edge count implies disconnected, high edge count
implies connected" already achieves high test accuracy on such a
distribution without representing connectivity itself.

To distinguish shortcut learning from genuine connectivity learning,
the test distribution must make edge count uninformative — that is,
the marginal distribution over edge counts must be matched across the
two classes. On such an edge-count-matched distribution the model
cannot exploit the shortcut, and $L^\star$ marks the depth at which
the model transitions from edge-count features to path-length features.

A model that has learned the edge-count shortcut and is then evaluated
on the matched distribution will score *below* random, because the rule
it has internalized anti-correlates with the true label on inputs where
the shortcut is broken. Below-random performance is therefore a
distinctive signature of shortcut learning at low $L$.

### Falsification

- If test accuracy is essentially flat in $L$ on any test distribution,
  the depth-expressivity prediction fails.
- If $L^\star$ is identical across $n$, the graph-size dependence
  prediction fails.
- If accuracy on the edge-count-matched distribution is at or above
  chance even at $L = 1$, the edge-count-shortcut framing fails.

## 4. RQ4: Ansatz Width and the Role of $R_z$

The variational layer $W_j$ admits up to three single-qubit rotation
axes. The project compares three nested ansatzes: $R_x$, $R_x R_y$,
$R_x R_y R_z$. Each layer contributes 1, 2, or 3 shared parameters
respectively.

### Hypothesis (sharp): $R_z$ commutes with the encoding

The encoding $M = e^{i \gamma H_G}$ is diagonal in the computational
basis. $R_z$ rotations are also diagonal in this basis, so they commute
with $M$. An $R_z$ at the end of $W_j$ can therefore be commuted
through the next $M$ and absorbed into the $R_y$ rotations of $W_{j+1}$
up to a redefinition of parameters. The function family reachable by
$R_x R_y R_z$ at depth $L$ equals the family reachable by $R_x R_y$ at
the same depth, even though the former has $50\%$ more parameters.

### Hypothesis (sharp): $R_x$ alone is insufficient

A complementary structural argument applies at the other end. The
initial state is $\ket{+}^{\otimes n}$. $R_x$ acting on $\ket{+}$
produces only phase changes; the diagonal encoding $M$ likewise
contributes only phases. The observable $\langle \sigma_z^i \rangle$
is determined by basis-state magnitudes alone and is therefore blind
to any phases accumulated by either the rotations or the encoding.

With only $R_x$ and $M$ in the circuit the encoding is invisible to
the measurement: $\langle O \rangle$ is constant in the input graph.
Under MSE on balanced $\pm 1$ labels with an affine head, the
loss-minimizing constant is zero, so the prediction $\hat{y}$ should
be identically zero (up to floating-point precision) regardless of
depth or encoding choice.

### Minimal-sufficient-ansatz claim

Combining the two predictions: $R_x$ alone is insufficient because no
encoding-dependent magnitudes are produced; $R_y$ is the essential axis
because it converts encoded phases into measurable magnitudes through
interference; $R_z$ is redundant because it commutes with the diagonal
encoding. $R_x R_y$ is the minimal sufficient ansatz for this
encoding-task pair.

### Falsification

- If $R_x R_y R_z$ consistently and significantly outperforms
  $R_x R_y$ at matched depth and encoding, the $R_z$-commutation
  argument is refuted.
- If $R_x$-only achieves non-trivial test accuracy at any depth or
  encoding, the phase-only argument is refuted.

## 5. RQ3: Comparison with a Classical Polynomial Baseline

### Hypothesis

The brief specifies a particular classical reference: degree-$k$
multivariate polynomial regression with completely free coefficients,

$$
h_k(M)
= \sum_{i_1, \dots, i_k} m_{i_1} \cdots m_{i_k} w_{i_1 \dots i_k}.
$$

This model has $\binom{n + k - 1}{k}$ free coefficients — exactly the
ambient polynomial space dimension that upper-bounds the quantum
model's expressivity at $L = k$. The classical model is therefore
strictly more expressive than the quantum model at matched degree, and
should outperform it in the large-data limit.

Two symmetries built into the quantum model are absent from the
free-coefficient classical baseline:

- **Permutation invariance** under node relabelling (from the
  shared-parameter ansatz and the symmetric observable).
- **Edge symmetry** (from the symmetric IsingZZ interaction, which
  treats edge $(i, j)$ and edge $(j, i)$ identically).

These inductive biases support three predictions:

- The quantum model's optimization landscape is smoother: many
  spurious minima accessible to the classical model are excluded by
  construction.
- The quantum model is more sample-efficient at small $N_\text{train}$:
  the classical model has more freedom to overfit to non-invariant
  features.
- The quantum model converges in fewer epochs at matched optimizer
  settings.

### Falsification

- If the classical model converges as fast as the quantum model in
  the data-rich regime, the optimization-landscape claim fails.
- If the classical model generalizes equally well at small
  $N_\text{train}$, the sample-efficiency claim fails.
- If the quantum model loses on every regime tested, the brief's
  intended comparison fails to favour the quantum approach at all.

## 6. Out of Scope

These questions appeared in earlier drafts and have been removed:

- **RQ2 (parameter-count sweep)**: superseded by RQ1 and RQ4 in
  combination, which vary depth and ansatz width independently along
  their respective primary axes. Collapsing them onto a single
  "parameter count" axis would conflate distinct effects.
- **RQ5 (theoretical ratio plot)**: superseded by the parameter-counting
  argument in the theory section, which is self-contained.
- **RQ6 (stratified error analysis)**: deferred. The hard-test reframing
  of RQ1 partially absorbs its motivation.
