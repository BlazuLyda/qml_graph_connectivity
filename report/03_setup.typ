#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *
#import "notes.typ": note, side-note

= Experimental Setup <sec:report-setup>

This chapter describes the datasets used for training and evaluation (@sec:report-dataset), the structure of the quantum circuit (@sec:report-circuit), the configurations swept by the experiments (@sec:report-configurations), the loss function and optimiser (@sec:report-training), and the classical polynomial baseline used in RQ4 (@sec:report-classical).

== Dataset and Data Generation <sec:report-dataset>

The input universe is the set of undirected labelled graphs on $q$ vertices. Each graph is represented by a binary adjacency matrix $A in {0, 1}^(q times q)$ with $A_(a b) = 1$ iff edge $(a, b)$ is present, and is labelled $-1$ for connected and $+1$ for disconnected. There are $2^(binom(q, 2))$ labelled graphs on $q$ vertices. For $q = 4$ this universe has exactly 64 members partitioned into 11 isomorphism classes; we use it in RQ4 to obtain a closed exact-enumeration setting.

For $q gt.eq 6$ the universe is too large to enumerate, so we sample from it. The default sampling scheme is the _uniform-$p$_ distribution: for each graph independently, draw $p tilde U(0, 1)$ and then sample $G(q, p)$. This produces a broad mixture of edge densities rather than concentrating at a single Erdős-Rényi parameter. Class balance is enforced by rejection sampling: we draw until 50% of the resulting graphs are connected and 50% are disconnected. The `n6_uniform` and `n8_uniform` datasets use this scheme.

For the sample-efficiency sweep of RQ4 we use a _pool-prefix_ family. One balanced pool of 400 graphs is sampled once via the uniform-$p$ scheme, and nested prefixes of sizes 20, 40, 80, 160, 320, 400 are exposed as separate training sets. All prefixes share the same held-out test set, so the only varying axis across the family is the training-set size. The corresponding datasets are `n6_samples_20` through `n6_samples_400` (and the $q = 4$ analogue `n4_samples_*`).

The uniform-$p$ distribution correlates edge count with connectivity: sparse graphs are usually disconnected, dense graphs are usually connected. A model that has learned only the rule "low edge count means disconnected, high means connected" still scores high on a uniform-$p$ test set. To distinguish a connectivity-learning model from such a shortcut model we construct a _hard test distribution_ over graphs at $q = 6$ that (i) is exactly class-balanced, (ii) increases weights of connected graphs by diameter so that high-diameter graphs are over-represented, and (iii) matches the edge-count marginals across classes. Under this distribution the edge-count shortcut is not informative, so a model relying on it should score close to random. The dataset is `n6_hard_test` and contains 400 test graphs; the construction is implemented in `src/data.py`.

@tab:datasets summarises the datasets actually used in the experiments.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, center, center, center, left, left),
    table.header(
      [*Name*], [$q$], [$n_"train"$], [$n_"test"$], [*Generator*], [*Used in*],
    ),
    [`n4_complete`],    [4], [64],   [64],   [enumerate all], [RQ4],
    [`n4_samples_*`],   [4], [4-32], [16],   [pool prefix],   [RQ4],
    [`n6_uniform`],     [6], [200],  [1000], [uniform $p$],   [RQ1, RQ2, RQ3],
    [`n6_samples_*`],   [6], [20-400], [1000], [pool prefix], [RQ4],
    [`n6_hard_test`],   [6], [--],   [400],  [hard test],     [RQ2, RQ3 (eval), RQ4 (eval)],
    [`n8_uniform`],     [8], [200],  [1000], [uniform $p$],   [RQ2 (probe)],
  ),
  caption: [Datasets used in this report. The `*_samples_*` rows expand into one dataset per training-set size in the family. `n6_hard_test` is a test-only dataset.]
) <tab:datasets>

#note[
  Bonus figure (not in initial draft): grid of the 11 isomorphism classes on $q = 4$, edge count on $x$-axis, connectivity by colour. Editorial guidance in `docs/rq3_theoretical_setup.md` §1. Add later if room and time.
]

== Circuit Architecture <sec:report-circuit>

We use one qubit per graph node: a graph on $q$ nodes is encoded into a $q$-qubit circuit. The initial state is the uniform superposition

$
  ket(psi_0) = H^(times.o q) ket(0)^(times.o q) = ket(+)^(times.o q)
$

This choice is forced by the encoding: the data-encoding gates $exp(i gamma sigma_z^a sigma_z^b)$ are diagonal in the computational basis and would leave $ket(0)^(times.o q)$ invariant.

The circuit consists of $L$ data-reuploading layers. Each layer applies the encoding block $M(A)$ followed by the variational block $W_j (theta_j)$:

$
  U(A, bold(theta)) = product_(j=1)^L W_j (theta_j) M(A)
$

=== Encoding block $M$

The Ising Hamiltonian $H_G = sum_((a, b) in cal(E)) sigma_a^z sigma_b^z$ is a sum of mutually commuting $Z Z$ terms, so $exp(i H_G)$ factorises exactly as a product of two-qubit gates:

$
  M(A) = product_(A_(a, b) = 1) exp(i sigma_a^z sigma_b^z)
$

In PennyLane this is one `qml.IsingZZ` gate per edge. The angle is either fixed at $gamma = 1$ across all layers or trained per layer as $gamma_j$; the two modes are described in @sec:report-configurations.

=== Variational block $W_j$

Each variational block is a tensor product of identical single-qubit rotations sharing parameters across qubits within the layer:

$
  W_j (theta_j) = R^(times.o q) (theta_j)
$

where $R$ is one of three rotation combinations introduced in @sec:report-configurations. Sharing parameters across qubits is what makes the layer permutation-equivariant (@sec:report-theory-q3). @fig:circuit shows two example circuits drawn from `src/debug_circuit.py`.

=== Observable

The readout is the permutation-invariant mean of single-qubit $Z$ expectations:

$
  expval(O) = 1/q sum_(i=1)^q expval(sigma_i^z) in [-1, 1]
$

The qubit-symmetric form preserves equivariance at the measurement stage.

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 0.5em,
    image("figures/circuit_rx_fixed.png", width: 100%),
    image("figures/circuit_rx_ry_varied.png", width: 100%),
  ),
  caption: [Example circuit diagrams. Left: minimal configuration (`ONE_AXIS` ansatz, `FIXED` encoding). Right: full configuration (`TWO_AXIS` ansatz, `VARIED` encoding). Configuration meanings are defined in @sec:report-configurations. Generated by `src/debug_circuit.py`.]
) <fig:circuit>

// Figures live in report/figures/. The originals at the project root
// can be regenerated by src/debug_circuit.py and copied over.

== Configurations <sec:report-configurations>

The experiments sweep over three discrete configuration axes: the choice of variational ansatz, the encoding mode, and the depth $L$.

*Variational ansatz family.* We compare three nested ansatzes, each a tensor product of single-qubit rotations with parameters shared across qubits within a layer:

$
  W_j (theta_j) &= (R_x (theta_j^((1))))^(times.o q) &quad& "(`ONE_AXIS`)"
  \
  W_j (theta_j) &= (R_x (theta_j^((1))) R_y (theta_j^((2))))^(times.o q) &quad& "(`TWO_AXIS`)"
  \
  W_j (theta_j) &= (R_x (theta_j^((1))) R_y (theta_j^((2))) R_z (theta_j^((3))))^(times.o q) &quad& "(`THREE_AXIS`)"
$

The three ansatzes contribute 1, 2, 3 trainable parameters per layer respectively.

*Encoding mode.* The encoding block $M$ from @sec:report-circuit has a parameter $gamma$ multiplying $H_G$. We use two modes:

- `FIXED`: $gamma = 1$ across all layers, not trainable.
- `VARIED`: one trainable scalar $gamma_j in bb(R)$ per layer.

RQ3 sweeps both modes (@sec:report-rq3).

*Affine scaling.* The model prediction is

$
  hat(y) = a expval(O) + b
$

with $a, b in bb(R)$ trainable scalars. The rescaling decouples the decision boundary from the magnitude of $expval(O)$, which is often compressed into a sub-interval of $[-1, 1]$. The scalars $a$ and $b$ also play the role of the constant and scale terms in the classical model (@sec:report-classical).

@tab:param-counts gives the trainable parameter counts for the configurations used in the experiments.

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, center, center, center),
    table.header(
      [*Component*], [`ONE_AXIS`], [`TWO_AXIS`], [`THREE_AXIS`]
    ),
    [Variational $theta$ per layer], [1], [2], [3],
    [Encoding $gamma$ per layer], [0/1], [0/1], [0/1],
    [Affine head ($a, b$)], [2], [2], [2],
    [Total at $L = 8$, `FIXED`],  [10], [18], [26],
    [Total at $L = 12$, `FIXED`], [14], [26], [38],
  ),
  caption: [Trainable parameter counts per configuration. The total rows give the `FIXED`-mode count; for `VARIED` mode add $L$ trainable $gamma_j$ scalars.]
) <tab:param-counts>

// Note: the "72/144/216" figures in docs/rq4_analysis.md count theta
// entries with the per-qubit broadcast unrolled (1*q*L, 2*q*L, 3*q*L
// at q=6, L=12). The implementation shares parameters across qubits,
// so the actual trainable count per ansatz at L=12 is 12/24/36 for
// theta plus 12 gammas in VARIED plus 2 for the head. Table above
// uses the trainable count, which is what gradient descent moves.

== Loss and Training <sec:report-training>

We use mean squared error against the $plus.minus 1$ labels with the affine rescaling of @sec:report-configurations applied to the readout:

$
  cal(L)(Theta, a, b) = 1/N sum_(k=1)^N (y_k - (a expval(O_(Theta, k)) + b))^2
$

where $N$ is the training-set size, $y_k in {-1, +1}$ is the label of the $k$-th training graph, and $expval(O_(Theta, k))$ is the readout on the $k$-th graph at parameters $Theta$. We use full-batch updates since the training sets are small.

=== Gradient Computation

In implementation the gradients are computed by PyTorch automatic differentiation, with the QNode using PennyLane's `adjoint` differentiation method. The closed-form expressions below are for mathematical reference and would also be the route for a hardware run via the parameter-shift rule.

Let $hat(y)_k = a expval(O_(Theta, k)) + b$. The per-graph loss is $cal(L)_k = (y_k - hat(y)_k)^2$. By the chain rule, the gradient with respect to any variational parameter $theta in Theta$ is

$
  dv(cal(L)_k, theta) = -2 (y_k - hat(y)_k) dot a dot dv(expval(O_(Theta, k)), theta)
$

and the gradients with respect to the affine head are

$
  dv(cal(L)_k, a) &= -2 (y_k - hat(y)_k) dot expval(O_(Theta, k))
  \
  dv(cal(L)_k, b) &= -2 (y_k - hat(y)_k)
$

The total gradient is the mean of the per-graph gradients across the training set.

=== Optimiser

We use PyTorch Adam over the trainable subset of parameters with learning rate $eta = 0.05$, $beta_1 = 0.9$, and $beta_2 = 0.99$. Trainability is defined in `requires_grad` on each tensor: in `FIXED` mode the $gamma$ tensor is frozen; in `VARIED` mode it is trainable. Each experiment runs for a fixed number of epochs (typically 400); the deeper-training experiments (RQ2 and RQ3) use a multi-step learning-rate scheduler that multiplies the rate by $0.1$ at epoch 300 to stabilise the final loss.

=== Trained models as binary classifiers

At evaluation time the predicted label is the sign of $hat(y)$: the graph is classified as connected ($-1$) if $hat(y) < 0$ and disconnected ($+1$) otherwise. Accuracy is the fraction of correctly classified graphs in the test set.

== Classical Baseline <sec:report-classical>

For the comparison in RQ4 we use the classical polynomial regression model from the project brief: a multivariate polynomial in the binary adjacency entries with free coefficients. By @sec:report-derivation-binq2 the quantum circuit's output, as a polynomial in $A$, has degree at most $binom(q, 2)$ independent of $L$. We therefore fix the classical polynomial at the matching degree $k = binom(q, 2)$, which spans the entire function family on the $binom(q, 2)$ edge bits.

*Feature map.* We flatten $A$ into a binary edge-indicator vector $bold(a) in {0, 1}^(binom(q, 2))$ in canonical lexicographic order on edge slots. Because $a_e^2 = a_e$ for $a_e in {0, 1}$, every polynomial of degree at most $binom(q, 2)$ in $bold(a)$ reduces to a multilinear polynomial:

$
  f_C (bold(a)) = sum_(S subset.eq E) w_S product_(e in S) a_e
$

where $S$ ranges over all subsets of the $binom(q, 2)$ edge slots. The feature map $phi.alt (bold(a)) in {0, 1}^P$ has one entry per subset, with $P = 2^(binom(q, 2))$ free coefficients in total. The prediction is the linear function $f_C (bold(a)) = bold(w)^T phi.alt (bold(a))$. For $q = 4$ this gives $P = 64$ coefficients, exactly the dimension of the function family on six edge bits.

*Training.* The model is linear in $bold(w)$, so with MSE loss on $plus.minus 1$ labels the optimum satisfies the normal equations

$
  Phi^T Phi bold(w) = Phi^T bold(y)
$

where $Phi in bb(R)^(N times P)$ stacks the per-graph feature vectors $phi.alt (bold(a))$ as rows and $bold(y) in {-1, +1}^N$ stacks the labels in the same order. Training is a single linear solve, with no iterative optimiser. When the system is underdetermined ($N < P$) we use least squares. The implementation lives in `src/classical.py`.
