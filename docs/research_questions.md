# Research Questions: Equivariant Quantum Classifier for Graph Connectivity

This document specifies the research direction for the one-week experimental
phase of the project. It serves both as a contract (committing to a specific
set of questions and protocols) and as a todo list (specifying what each
question requires in terms of code, compute, and analysis).

## 1. Project Overview

The project trains a permutation-equivariant data-reuploading quantum
classifier on the binary task of graph connectivity. The theoretical
component (already written) establishes that the model's expectation value
is a multivariate polynomial of degree $k$ (number of layers) in the entries
of the encoding matrix $M = e^{i H_G}$, with $n \cdot k$ trainable parameters
(in the unrestricted case) constrained to a function space of dimension
$\binom{n+k-1}{k}$, where $n = 4^q$ for $q$ qubits.

The experimental component characterizes this model's behavior on a
controlled dataset matrix, comparing it to a classical baseline and
identifying the regimes in which the theoretical expressivity argument
manifests empirically.

### 1.1 Time budget

Three active sessions of approximately three hours each, plus compute time
between sessions for scheduled experiment batches. Sessions are reserved
for coding, analysis, and decision-making; long-running experiments are
launched at the end of a session and analyzed at the start of the next.

### 1.2 Grade target

The project is graded out of 10. The brief specifies that designing an
additional equivariant ansatz with more trainable parameters qualifies for
grade 8+, which is satisfied by the $R_x R_y R_z$ ansatz included in this
plan. Realistic grade outcomes given completion levels:

- Tier 1 fully complete with clean plots and writeup: solid 8.
- Tier 1 plus Tier 2 (RQ6) with the $R_z$-commutation result clearly
  demonstrated: 8.5 to 9.
- Above plus consistent variance reporting across all configurations
  via RQ7's protocol: 9.

### 1.3 Risk assessment

The single biggest risk is RQ3 (classical comparison) running over budget,
because it requires a new module (polynomial regression with permutation
symmetry) that does not exist in the codebase. If schedule pressure
appears, drop RQ6 before dropping RQ3 — the classical comparison is
explicitly required by the brief, while RQ6 is an extension.

### 1.4 Training set generation as a methodological choice

The way training and test sets are constructed is a methodological choice
with consequences for what each RQ measures. The detailed guidelines for
data generation, including specific dataset specifications per RQ, are
maintained in the companion document `data_generation.md` (intended for
direct inclusion as a section of the final report). The key points
relevant to the RQs are summarized here.

The training distribution is *not* the problem. The problem is graph
connectivity on graphs with exactly $n$ nodes, of which there are
$2^{n(n-1)/2}$ instances. A training set is a sample from this universe,
chosen by the experimenter to support specific kinds of measurement. This
means the choice of training distribution is a hyperparameter of the
experimental protocol, not a property of the problem, and different RQs
benefit from different choices.

Two regimes are distinguished:

- For model-characterization RQs (RQ1, RQ4, RQ7), the goal is to measure
  intrinsic model behavior. The training distribution should be broad and
  representative of the full graph space, so that the depth-accuracy or
  ansatz-accuracy curves reflect the model's expressivity rather than
  artifacts of an impoverished or skewed dataset. The fixed sparse/dense
  pair currently used is reasonable but underrepresents the near-threshold
  density regime where graphs are statistically hardest; broadening the
  distribution to cover edge density more uniformly is recommended.
- For RQ3 (classical comparison), the training set size is itself the
  swept variable. The point is to characterize sample efficiency in the
  small-$N$ regime where inductive bias is expected to matter. The
  training distribution should be fixed and held constant across the
  size sweep so that only $N_{\text{train}}$ varies.

Specific numeric choices (target dataset sizes per $n$, recommended
density distribution, train/test split policy) are in `data_generation.md`.
Where individual RQs above refer to specific datasets (e.g. `n6_dense`,
`n4_dense`), these names are placeholders for the broader-density
successor datasets specified there. The existing `n4_dense`/`n6_dense`
runs from RQ7 remain valid as reference points and are not invalidated by
the dataset broadening; they will simply be supplemented.

## 2. Research Questions

Five questions in execution order: RQ7 (seed variance, smoke test), RQ1
(depth sweep), RQ4 (ansatz comparison), RQ3 (classical baseline), and
RQ6 (error stratification, conditional on time). Skipped from the initial
proposal: RQ2 (overly broad parameter sweep) and RQ5 (theoretical ratio
plot — superseded by RQ1 and RQ4 in combination).

### 2.1 RQ7: Initialization Variance and Baseline Reliability

This question is run first as a smoke test and to establish the statistical
protocol used by all subsequent questions.

#### 2.1.1 Theoretical framing

Variational quantum circuits are known to have non-convex loss landscapes
with multiple local minima. Different random initializations of the
trainable parameters can lead to substantially different final test
accuracies even with otherwise identical training configurations. Reporting
single-seed results in such settings is unreliable: an apparent effect from
varying depth or ansatz may be smaller than the seed-to-seed noise.

The hypothesis is straightforward and almost certain to hold: the quantum
model exhibits non-trivial seed variance, and any claim about the effect of
hyperparameters requires aggregation over multiple seeds with reported
spread.

Falsification criterion: if seed-to-seed standard deviation in final test
accuracy is consistently below $0.02$ across configurations, single-seed
reporting would be defensible. Based on prior literature this is unlikely
at our scale.

Preliminary observation: the full RQ7 protocol was run on `n6_sparse`
($n = 6$, $N_\text{train} = 120$, $N_\text{test} = 200$, balanced
labels, Erdős–Rényi $p = 0.3$) at $L = 8$ with the `TWO_AXIS` ansatz,
`VARIED` reuploading, $50$ epochs, learning rate $0.05$, across 10
seeds. Final test accuracies clustered in $[0.945, 0.990]$, with mean
$\approx 0.969$ and standard deviation $\approx 0.013$ — well below the
$0.02$ threshold in the falsification criterion. No run failed to
converge.

Three qualitative observations from the training curves are worth
recording, because they affect the design of RQ1:

- The training loss was still descending at epoch 50 (clean log-linear
  decay from $\sim 1.5$ to $\sim 0.25$, no plateau). This suggests the
  $50$-epoch budget is not sufficient for full convergence even at
  $L = 8$, where optimization is presumably easier than at lower depths.
- Train accuracy ($\sim 0.97$–$0.98$) and test accuracy ($0.969$) are
  essentially equal: there is no generalization gap. The $\sim 3\%$ of
  test graphs that are misclassified are also misclassified at training
  time, not memorization failures. This sharpens the interpretation of
  RQ6b: if a particular graph is misclassified by all seeds, that is
  evidence about the function class itself, not about optimization noise.
- Seed-to-seed variance is small and similar in shape across the full
  training trajectory, not only at the endpoint. This is consistent
  with non-convex but well-behaved optimization at this configuration.

The seed-variance result is robust enough that 3 seeds will suffice for
RQ1 and RQ4 per the decision rule. The epoch-budget observation is
addressed in RQ1's specification (§2.2.2).

#### 2.1.2 Technical specification

Single dataset: `n4_dense`. This is the simplest dataset and the one most
likely to reach high accuracy, so any observed variance is intrinsic rather
than due to incomplete training.

Single configuration:
- $n = 4$ qubits, $L = 3$ layers
- Ansatz `TWO_AXIS`, encoding `VARIED`
- $200$ epochs, learning rate $0.05$

Vary only the seed: 10 distinct values (e.g. seeds $0$ through $9$).

Metrics:
- Final test accuracy per seed
- Mean and standard deviation across seeds
- Per-seed loss and accuracy curves (visualized as a fan plot)
- Per-graph predictions on the test set, saved per seed (see "Data
  preservation requirement" below)

Data preservation requirement (applies to all RQs, not just RQ7): every
training run saves the per-graph predictions on the test set, indexed by
graph ID. The marginal cost is negligible (one boolean vector per run)
but the analytic value is high: it allows RQ6's stratified analysis to
be performed entirely post-hoc, and enables the cross-seed misclassification
overlap analysis described in RQ6 without rerunning any training. Without
this preservation, the analysis would either require expensive recomputation
from saved `final_params` or be impossible if any parameter format changes.

No new code required for the loop itself. The existing `run_experiment`
function is called repeatedly. Results are saved as 10 separate JSON files
under `results/rq7/`. A one-time addition to `ExperimentResult` is needed
to store the per-graph prediction vector; this same change supports all
downstream analysis.

Expected runtime: approximately 10 minutes total ($n = 4$ qubits is fast).

#### 2.1.3 Organizational

- Priority tier: Tier 1 (core, run first).
- Time budget: 30 minutes of session 1.
- Dependencies: none.
- Definition of done: a fan plot of train and test accuracy curves across
  10 seeds, plus a single-row summary table reporting
  $\text{accuracy} = \mu \pm \sigma$ for the final epoch.
- Decision output: the value of $\sigma$ determines the standard seed count
  for RQ1, RQ4, and RQ3 — $3$ seeds if $\sigma < 0.03$, $5$ seeds otherwise.

### 2.2 RQ1: Effect of Circuit Depth on Test Accuracy

The central research question, directly addressing the brief's task (e).

#### 2.2.1 Theoretical framing

The theoretical section establishes that the model's reachable function
space is a subset of degree-$k$ multivariate polynomials in the entries of
$M$, with $k$ equal to the number of layers $L$. As $L$ increases, the
ratio of trainable parameters to monomial coefficients,
$\frac{n L}{\binom{n + L - 1}{L}}$, decreases rapidly for fixed $n$. The
theoretical prediction is qualitative: there exists a minimum depth $L^*$
below which the model cannot represent connectivity, and above which
additional layers may not help or may even hurt due to the increasing
underdetermination.

Concretely, the depth–accuracy curve should exhibit three regimes:

- $L < L^*$ (underexpressive): test accuracy bounded substantially below
  $1$, even with extensive training data.
- $L \approx L^*$ (optimal): test accuracy reaches its empirical maximum.
- $L > L^*$ (overdeep): test accuracy plateaus or degrades slightly, and
  training becomes harder due to underdetermination of the parameters.

The hypothesis is that $L^*$ exists and increases with the number of
qubits, because larger graphs admit longer-diameter connectivity
relationships and require higher-degree polynomial approximation.

Falsification criterion: if test accuracy is essentially flat in $L$ across
all three graph sizes, the theoretical framework predicts an effect that
empirically does not appear. If $L^*$ is constant across $n$, the
graph-size hypothesis is false.

The theoretical degree $k$ at which connectivity is exactly representable
is not derived here; the question is empirical. The theory supports
qualitative shape claims, not the specific value of $L^*$.

#### 2.2.2 Technical specification

Datasets: `n4_dense`, `n6_dense`, `n8_dense` (three graph sizes, dense
regime to maximize signal-to-noise). The sparse variants are deferred
unless time permits.

Configurations swept:
- Depth $L \in \{1, 2, 3, 4, 6, 8, 12\}$ (7 values)
- Ansatz fixed at `TWO_AXIS`
- Encoding fixed at `VARIED`
- Seeds: 3 (RQ7 provides evidence that variance is small - we look for curve shape, not a presence of null result)

Total runs: $3 \text{ sizes} \times 7 \text{ depths} \times 3 \text{ seeds}
= 63$ runs minimum.

Epoch budget: the RQ7 pilot at $L = 8$ on `n6_sparse` showed the loss
still descending at epoch $50$ with no plateau. Lower depths are
plausibly slower to converge (smaller reachable function space, harder
optimization landscape near the expressivity limit), so a fixed
$50$-epoch budget for RQ1 risks conflating two effects: model
expressivity at depth $L$, and how far the optimizer got within the
budget. The L^* identified would then be biased toward depths that
optimize fastest rather than the smallest depth that can represent
connectivity.

Two specific changes to mitigate this:

- Increase the per-run epoch count to $200$ for $n \in \{4, 6\}$. The
  compute cost is roughly $4 \times$ what it would be at $50$ epochs
  but the n=4 and n=6 runs are fast enough to absorb this.
- For $n = 8$ where compute is the binding constraint, keep $50$
  epochs but record the slope of the loss curve over the last $10$
  epochs. Any run whose loss is still descending at the end of training
  is flagged in the result as "not converged within budget" and
  reported separately. This makes the convergence status visible
  rather than implicit.

Before launching the full sweep, run one calibration test: rerun a
single $L = 8$ seed from RQ7 at $200$ epochs and check whether final
test accuracy rises meaningfully (toward $\sim 0.99$) or plateaus near
$0.97$. If it plateaus, the $50$-epoch budget was adequate and the RQ1
specification above can be revisited. If it rises, the longer budget is
necessary as described.

Metrics:
- Final test accuracy as a function of $L$, with error bars from seeds
- Convergence: epochs to first reach $80\%$ test accuracy (or "did not
  converge" if not reached within $200$ epochs)
- Training loss at the final epoch (low loss with high test error
  indicates overfitting; high loss indicates underexpressivity)
- Parameter count per configuration (computed, not measured)

No new code required. Datasets already generated. Configuration sweep is
a nested loop over the existing `run_experiment` API.

Expected runtime:
- $n = 4$: $\sim 1$ min/run, $\sim 21$ min for $7 \times 3$ runs
- $n = 6$: $\sim 4$ min/run, $\sim 84$ min for $7 \times 3$ runs
- $n = 8$: $\sim 15$ min/run, $\sim 5$ hours for $7 \times 3$ runs

The $n = 8$ runs dominate. Schedule them to run overnight or between
sessions; do not block an active session on them.

#### 2.2.3 Organizational

- Priority tier: Tier 1 (core).
- Time budget: 1.5 hours of session 1 for setup and small-$n$ runs;
  $n = 8$ scheduled to run between sessions 1 and 2.
- Dependencies: depends on RQ7 (seed count determination); shares
  infrastructure with RQ4.
- Definition of done: three plots, one per $n$, showing test accuracy
  vs $L$ with seed error bars. Identification of empirical $L^*(n)$ for
  each size, reported as "smallest $L$ at which mean test accuracy
  exceeds $0.9$." A summary table listing $L^*(n)$ across sizes with the
  scaling trend discussed in prose.

### 2.3 RQ4: Ansatz Width and the Role of $R_z$

Compares the three variational ansatzes $R_x$, $R_x R_y$, and $R_x R_y R_z$
across multiple depths, with a specific theoretical prediction about $R_z$.

#### 2.3.1 Theoretical framing

The variational layer $W_j$ rotates the state on each qubit before the next
encoding application. The number of independent rotation axes determines
how many parameters are available per layer, hence per "polynomial degree."
The theoretical section does not address the choice of axes directly; it
treats $W_j$ as an arbitrary element of $U(N)$ contributing $n$ parameters.
In practice, our ansatzes restrict $W_j$ to a tensor product of single-qubit
rotations, which has at most $3n$ real parameters per layer.

The general hypothesis is monotone improvement: $R_x \to R_x R_y \to R_x R_y R_z$
should weakly improve test accuracy as ansatz width grows, because each
additional axis enlarges the reachable subspace.

The sharp hypothesis is structural and specific to this problem: $R_z$
should provide little or no improvement over $R_x R_y$, because $R_z$
commutes with the diagonal encoding $M = e^{i \sum \sigma_z^i \sigma_z^j}$.
Formally, if $W_j$ ends with a layer of $R_z$ rotations, those rotations
commute through the subsequent $M$ in the next layer, and can be absorbed
into the prior $R_y$ rotations up to a redefinition of parameters. The
addition of $R_z$ therefore expands the parameter count without expanding
the function family.

Falsification criterion: if the $R_x R_y R_z$ configuration consistently
and significantly outperforms $R_x R_y$ across depths and graph sizes, the
commutation argument is empirically rejected. (This would itself be an
interesting finding, since it would imply the commutation argument is
incomplete in some subtle way.)

This is the project's strongest theoretical-experimental connection and is
the centerpiece of the grade-8+ contribution.

#### 2.3.2 Technical specification

Datasets: `n4_dense`, `n6_dense` (two sizes; $n = 8$ deferred unless
time permits).

Configurations swept:
- Ansatz $\in \{$`ONE_AXIS`, `TWO_AXIS`, `THREE_AXIS`$\}$
- Depth $L \in \{2, 4, 6\}$ (three depths covering under-, near-, and
  over-$L^*$ regimes as identified by RQ1)
- Encoding $\in \{$`FIXED`, `VARIED`$\}$
- Seeds: 3 or 5 (matching RQ1's count)

Total runs: $2 \times 3 \times 3 \times 2 \times 3 = 108$ runs minimum.

Metrics:
- Final test accuracy, broken out by all four dimensions
- The specific contrast $\Delta_{R_z} = \text{acc}(R_x R_y R_z) - \text{acc}(R_x R_y)$,
  averaged across seeds and reported with significance assessment (e.g.
  whether $|\Delta_{R_z}| < 2 \sigma$ where $\sigma$ is RQ7's measured
  seed variance)
- Parameter count per configuration

Required new code:
- A `THREE_AXIS` value added to `AnsatzType` in `data_types.py`, with
  `thetas_per_layer() == 3`.
- The variational layer code in `circuit.py` extended to apply $R_z$ when
  `ansatz == AnsatzType.THREE_AXIS`. This is a one-line addition.

Expected runtime:
- $n = 4$: $\sim 1$ min/run, $\sim 54$ min for $54$ runs
- $n = 6$: $\sim 4$ min/run, $\sim 3.5$ hours for $54$ runs

The $n = 6$ runs are the bottleneck; schedule between sessions.

#### 2.3.3 Organizational

- Priority tier: Tier 1 (core, includes grade-8+).
- Time budget: $30$ minutes in session 1 for code changes; runs scheduled
  between sessions 1 and 2.
- Dependencies: shares infrastructure with RQ1, uses RQ1's $L$ values to
  set the "under/near/over $L^*$" regime grid.
- Definition of done: a grouped bar plot of test accuracy with axis
  partitioned by encoding type and ansatz width, for each $(n, L)$ pair.
  An explicit statistical claim about $\Delta_{R_z}$ being consistent
  with zero (or not), with reported variance.

### 2.4 RQ3: Comparison with a Classical Permutation-Invariant Baseline

Required by the brief: "compare its performance to a classical neural
network."

#### 2.4.1 Theoretical framing

The brief specifies a particular classical model: degree-$k$ multivariate
polynomial regression with free coefficients,
$h(A) = \sum_{|\bm{\alpha}| \leq k} w_{\bm{\alpha}} A^{\bm{\alpha}}$, where
the coefficients $w_{\bm{\alpha}}$ are unrestricted. This model is exactly
the function space $\mathcal{P}_{k,n}$ of the theoretical section, and its
parameter count of $\binom{n + k - 1}{k}$ is the theoretical upper bound
on the quantum model's expressivity.

The comparison therefore is not a contest of accuracy at sufficient $N$
(the classical model is strictly more expressive at matched $k$ and will
win in the large-data limit). The meaningful comparisons are:

- Sample efficiency: at small training set sizes, does the equivariance
  inductive bias of the quantum model lead to better generalization?
- Parameter efficiency: how many classical parameters are required to
  match the quantum model's performance?
- Convergence speed: under matched optimizers, does the quantum model
  converge in fewer epochs despite its smaller parameter count?

The hypothesis is that the quantum model is more sample-efficient at small
$N$ (the standard claim for symmetry-aware models in the literature), but
underperforms in the large-$N$ regime due to its restricted hypothesis
space.

A subtlety: comparing the quantum model against a generic, non-equivariant
classical model conflates two effects (expressivity and inductive bias).
The cleanest comparison restricts the classical polynomial regression to
permutation-invariant coefficients, $w_{\bm{\alpha}}$ depending only on the
orbit of $\bm{\alpha}$ under the symmetric group $S_n$. This isolates
expressivity from inductive bias.

Falsification criterion: if the quantum model fails to beat the
permutation-invariant classical baseline at any training set size, its
inductive bias provides no measurable advantage on this task.

#### 2.4.2 Technical specification

Datasets: `n6_dense` (single size to keep scope manageable).

Models compared:
- Q: the quantum model at the best configuration from RQ1 plus RQ4 (best
  $L$, best ansatz, best encoding).
- C-poly: permutation-invariant classical polynomial regression at the
  same degree $k$ as the quantum model's $L$. Coefficients are tied
  within orbits of the adjacency-index multi-indices under $S_n$.
- C-mlp: a small classical multi-layer perceptron with $1$ hidden layer,
  parameter count matched to C-poly.

Training set size sweep: $N_{\text{train}} \in \{20, 40, 80, 120, 200\}$
(test set size held fixed at 40).

Optimizer matched across models: Adam, learning rate $0.05$, same number
of epochs, same termination criterion.

Metrics:
- Final test accuracy as a function of $N_{\text{train}}$, per model
- Epochs to reach $80\%$ test accuracy, per model
- Parameter count per model
- Final test loss

Required new code:
- A new module `classical_baseline.py` implementing:
  - The permutation-invariant polynomial regression model. The
    permutation-orbit grouping of multi-indices is the nontrivial part;
    for small $n$ this can be computed by brute force over $S_n$ orbits.
  - The small MLP, using `torch.nn.Sequential` with one hidden layer.
- An adapter for the experiment runner so the same `run_experiment` flow
  applies to all three models (consider an abstract `Model` protocol with
  `predict` and `parameters` methods).

Expected runtime: the classical models train much faster than the
quantum one. Five training set sizes times three models times three seeds
is $45$ runs; the bottleneck is C-poly at large $k$ where the parameter
count can be large.

#### 2.4.3 Organizational

- Priority tier: Tier 1 (required by brief).
- Time budget: session 2 fully (coding the classical models, running
  the comparison, initial analysis). This is the most code-heavy RQ.
- Dependencies: depends on RQ1 + RQ4 for choosing the "best" quantum
  configuration. Cannot start until those are at least preliminarily
  analyzed.
- Definition of done: a single figure showing test accuracy vs
  $N_{\text{train}}$ on a log-scaled x-axis, with three curves (Q, C-poly,
  C-mlp). A complementary parameter-efficiency plot: test accuracy vs
  parameter count, with each model's curve. Discussion of where the
  quantum model "wins" and where it loses.

### 2.5 RQ6: Stratified Error Analysis and Cross-Seed Misclassification Overlap (Conditional)

This question reuses RQ1's (and optionally RQ4's) training runs and adds
analysis only. It is included in Tier 2 because it adds substantial
structural insight at negligible additional cost, *provided* the data
preservation requirement in Section 2.1.2 is met (per-graph predictions
saved per run).

The question has two distinct parts: a graph-structure correlation analysis
(RQ6a) and a cross-seed misclassification overlap analysis (RQ6b). They
share data and analysis infrastructure, so are bundled here, but they
test different hypotheses and can be reported separately.

#### 2.5.1 Theoretical framing — RQ6a: structural correlates of error

The theory predicts that under-depth models cannot represent connectivity
in its full generality, but does not predict which specific graph
structures the model fails on. The hypothesis is that the failures are
structured rather than random: under-depth models should fail
preferentially on graphs whose connectivity is "hard to detect" with
shallow circuits.

Specifically, three structural properties are expected to correlate with
error rate at low $L$:

- Diameter of the connected component (for connected graphs): longer
  diameters require longer information propagation through reuploading
  layers; intuitively, depth $L$ allows the model to "see" paths of length
  up to $L$.
- Number of disconnected components (for disconnected graphs): graphs with
  one isolated vertex are trivially disconnected and should be easy;
  graphs with two roughly equal components are harder.
- Edge density relative to the connectivity threshold $\ln(n) / n$:
  near-threshold graphs are statistically the hardest case.

Falsification criterion: if errors at low $L$ are uniformly distributed
across graph structures (no correlation with diameter or density), the
"structured failure" hypothesis is rejected. The model would then be
failing for reasons unrelated to graph topology.

The expected contrast is between under-$L^*$ runs (where structure should
be visible) and at-or-above-$L^*$ runs (where errors should be unstructured
or absent). The pilot data from RQ7 supports designing RQ6 around this
contrast: at $L = 8$ on `n6_sparse` the per-run misclassification count
was already low (2–11 out of 200), so the rich signal lives at the
under-depth end of the RQ1 sweep, not the over-depth end.

#### 2.5.2 Theoretical framing — RQ6b: cross-seed misclassification overlap

This is a new sub-question, motivated by the pilot RQ7 result. Independent
training runs (different seeds, same configuration) reach different points
in parameter space due to non-convex optimization. The question is whether
they nonetheless fail on the *same* graphs.

Two opposing hypotheses bracket the expected outcome:

- "Hard-set" hypothesis: failures are determined by the function class.
  There is a subset of graphs that the restricted hypothesis space cannot
  represent well (or that lie close to the model's decision boundary in
  feature space). All seeds will misclassify these graphs, and the
  intersection of error sets across seeds will be large relative to the
  union.
- "Optimization noise" hypothesis: failures are determined by which local
  minimum each seed reaches. Different seeds will misclassify different,
  largely disjoint sets of graphs. The intersection across seeds will be
  small relative to the union.

The realistic expectation is a mixture: some graphs are intrinsically hard
(small core intersection), and each seed additionally misclassifies a
seed-specific tail. Quantifying this mixture is the goal.

Falsification criteria: there are two clean ones.

- Pure optimization noise (extreme of the second hypothesis): the
  intersection of all 10 seeds' misclassified sets is empty or near-empty,
  and the pairwise overlap is no greater than chance under independence.
  This would imply that single-seed error analysis is essentially
  uninformative about the function class.
- Pure hard-set (extreme of the first hypothesis): the symmetric difference
  of misclassified sets across seeds is empty — all seeds fail on exactly
  the same graphs. This would imply that seed variation is purely a
  performance artifact and the "hard graphs" are an objective property of
  the (config, dataset) pair.

The expected result, neither extreme, is informative: it tells us how much
of the error signal is intrinsic to the model versus contingent on
optimization, which in turn calibrates how much weight to put on RQ6a's
correlation analysis (intrinsic errors are more meaningful targets for
structural correlation than seed-specific tails).

This sub-question also serves as a sanity check on the cross-seed analysis
pipeline before RQ6a is run: the overlap structure can be computed without
any graph-structure features, so any bugs in the per-graph prediction
loading and graph-ID indexing surface here first.

#### 2.5.3 Technical specification

Uses the runs already produced by RQ1 (primary source) and RQ7
(supplementary; 10 seeds at a single config provide the cleanest cross-seed
overlap data). No new training.

For RQ6a, analysis steps:

- For each RQ1 run with $L < L^*$, load the per-graph predictions on the
  test set.
- For each test graph, compute its structural properties (diameter or
  $\infty$ if disconnected, number of components, edge count, density
  relative to threshold).
- Group test graphs into bins by each property and compute error rate
  per bin, aggregated across seeds.
- Plot error rate vs structural property for the under-depth runs,
  contrasting with the same plot for $L \geq L^*$ runs (which should show
  no structure if the model is succeeding).

For RQ6b, analysis steps:

- For each (config, depth) pair in RQ1, collect the set of misclassified
  graph IDs per seed.
- Compute: (a) pairwise Jaccard similarity across seed pairs, (b) the
  intersection across all seeds (the "always-failed" set), (c) the union
  across all seeds (the "ever-failed" set), and (d) the per-graph
  misclassification count (how many of the $k$ seeds got each graph
  wrong, plotted as a histogram).
- Compare against a null model of independent random errors with matched
  per-seed error rate: under independence, the expected intersection size
  for $k$ seeds each with error rate $\varepsilon$ on $N$ graphs is
  $N \varepsilon^k$, which is small. Significant intersection above this
  null indicates structured failure.
- Cross-link to RQ6a: take the "always-failed" set and check whether it
  is enriched in the structural properties identified by RQ6a (high
  diameter, near-threshold density, balanced components). If yes, RQ6a
  and RQ6b reinforce each other.

Required new code:

- A new analysis function in `plots.py` or a separate
  `stratified_analysis.py`, taking a list of `ExperimentResult` objects
  and producing both the per-property error breakdown (RQ6a) and the
  cross-seed overlap statistics (RQ6b).
- Networkx is already used for connectivity checks; diameter and component
  counts are also networkx one-liners.
- The per-graph prediction loading utility (defined once, used by both
  sub-analyses).

Expected runtime: negligible (analysis only, no training).

#### 2.5.4 Organizational

- Priority tier: Tier 2 (extension). RQ6b can be reported even if RQ6a
  is not, since the cross-seed overlap analysis requires no graph-feature
  computation and is faster to produce.
- Time budget: $1$ to $1.5$ hours in session 3 if Tier 1 is on schedule.
  RQ6b is roughly $30$ minutes of analysis; RQ6a is the longer piece.
- Dependencies: requires the data preservation requirement in Section
  2.1.2. If per-graph predictions were not saved during RQ1, RQ6 is
  blocked and would require either rerunning or recomputing predictions
  from saved `final_params` (the latter is possible but adds an hour of
  fiddly work).
- Definition of done:
  - RQ6a: a 2x3 panel of plots (3 structural properties times 2 depth
    regimes: under-$L^*$ and at-$L^*$), with the under-depth panels
    showing clear structure and the at-$L^*$ panels showing
    approximately flat error rates.
  - RQ6b: a histogram of per-graph misclassification counts across seeds
    (showing the bimodality, if any, between "ever-failed" and
    "always-failed" graphs); a table of pairwise Jaccard similarities;
    and a statement of whether the observed intersection size exceeds
    the independence null.
  - A short prose interpretation tying RQ6a and RQ6b together in the
    report.

## 3. Execution Plan

### 3.1 Session 1 (3 hours, focused on derisking and infrastructure)

- (0:00–0:15) Set up `results/` directory structure with subdirectories per RQ.
- (0:15–0:45) Code changes for RQ4: add `THREE_AXIS` to `AnsatzType`, extend
  variational layer code, smoke-test with `print_circuit`.
- (0:45–1:15) Run RQ7 (seed variance, 10 seeds on `n4_dense`). Analyze
  immediately; set seed count for subsequent runs.
- (1:15–1:30) Launch RQ1 runs for $n = 4$ and $n = 6$ (the fast ones).
- (1:30–2:30) Launch RQ4 runs for $n = 4$. While running: begin sketching
  the classical baseline module for RQ3 (function signatures, orbit-counting
  algorithm).
- (2:30–3:00) Launch $n = 8$ RQ1 runs and $n = 6$ RQ4 runs to run between
  sessions. Verify they are launched correctly before stepping away.

### 3.2 Session 2 (3 hours, focused on classical baseline)

- (0:00–0:30) Analyze RQ1 and RQ4 results from $n = 4, 6$. Identify $L^*$
  empirically; choose "best" quantum config for RQ3.
- (0:30–2:00) Code the classical baseline module: polynomial regression with
  permutation-invariant coefficients, plus the matched-parameter MLP.
  This is the biggest coding task of the week; treat it carefully.
- (2:00–2:30) Smoke test the classical models on a single config; verify
  they train and achieve reasonable accuracy.
- (2:30–3:00) Launch RQ3 sweep over training set sizes. Verify the runs
  are progressing before stepping away.

### 3.3 Session 3 (3 hours, focused on analysis and writing)

- (0:00–0:45) Analyze RQ3 results. Make the sample-efficiency and
  parameter-efficiency plots.
- (0:45–1:45) If Tier 1 is complete: run RQ6 stratified analysis.
- (1:45–3:00) Write up. Draft the experiments section of the final report
  using the artifacts produced by RQ1, RQ4, RQ3, and (if done) RQ6.

### 3.4 Decision points

At the start of each session, check progress against the plan:

- If RQ7 shows seed variance $> 0.05$: increase to 5 seeds, accept the
  doubled compute cost, and consider whether RQ6 is still feasible.
- If RQ1 results are inconclusive (no clear $L^*$ emerges): extend depth
  range and rerun rather than proceeding to RQ4 with bad input.
- If RQ3 coding overruns session 2: drop RQ6 and use that time for RQ3.
- If multiple training runs fail to converge: see the failure handling
  protocol below.

## 4. Failure Handling Protocol

Training failures (defined as: final training loss $> 0.5$ on a balanced
binary task, or test accuracy below random baseline of $0.5$ in the final
epoch, or any exception raised during training) are handled by the
following protocol, built directly into the experiment orchestration code.

### 4.1 Retry policy

When a run is detected as failed, retry exactly once with a different
random seed (the next available seed not yet used for that configuration).
The retry result is reported in the same way as the original — there is no
distinction made between "first attempt" and "retry" in the final
statistics. If the retry also fails, the configuration is recorded as
having failed.

This single-retry policy is justified by: (a) most training failures are
optimization issues that one different seed will resolve, (b) deeper
retry policies risk artificially boosting average accuracy by selectively
rerunning unlucky seeds, and (c) one retry is cheap.

### 4.2 Soft fail and reporting

Failed configurations are not allowed to halt the overall experiment.
Instead, they are soft-failed:

- The configuration's `ExperimentResult` is still saved, with a
  `failed: bool` flag set to true and an `error_message: str` field
  recording the cause.
- Summary tables in the final report include the failed entries with a
  visible marker (e.g. an asterisk or a "did not converge" cell value).
- A separate "training stability" subsection in the report lists which
  configurations failed and at what frequency.

This is important for honest reporting: a $7 \times 3 \times 3$ sweep
where two specific configurations failed should not be presented as if
all $63$ runs succeeded.

### 4.3 Technical mechanism

The orchestration code supports retrying part of an experiment in
isolation. Specifically:

- `run_experiment` accepts an optional `experiment_id` parameter; if
  provided, the result is saved with that ID and overwrites any prior
  result with the same ID.
- A new function `rerun_failed(results_dir)` scans a results directory,
  identifies failed runs by their `failed` flag, and reruns each one
  exactly once.
- A new function `run_experiment_batch(configs, datasets, seeds, save_dir)`
  iterates over the full Cartesian product of configurations and seeds,
  saves each result individually, and is resumable: if invoked again on
  the same `save_dir`, it skips runs that already have a successful
  saved result.

This means a Jupyter notebook running an experiment batch can be safely
interrupted (e.g. between sessions) and resumed on the next session
without reruns.

### 4.4 Failure classification

The protocol distinguishes two failure types:

- Transient (e.g. optimizer divergence on a bad initialization): retry
  with different seed should resolve. Most failures fall here.
- Persistent (e.g. underexpressive model genuinely cannot fit the task):
  retry will not help. The configuration is reported as having failed,
  and the failure itself is informative — it tells us this configuration
  cannot solve the task. RQ1 with $L = 1$ on $n = 8$ may genuinely fall
  here, and the failure should be reported as a finding rather than
  hidden.

## 5. Mapping to the Final Report

The final report's experimental sections are populated by these RQs:

- Section "Training Setup" (already drafted in Typst form): no new
  content from this document.
- Section "Data Generation": drawn from the companion document
  `data_generation.md`, describing how training and test sets are
  constructed and why specific distributional choices were made.
- Section "Effect of Depth": RQ1's plots and discussion. Connects directly
  to the theoretical section on parameter counting.
- Section "Ansatz Comparison": RQ4's plots and the $R_z$-commutation
  result. Includes the equivariance proof for $R_x R_y R_z$ as the
  grade-8+ contribution.
- Section "Classical Comparison": RQ3's sample-efficiency and
  parameter-efficiency plots, plus discussion of where the quantum
  model's inductive bias does and does not provide an advantage.
- Section "Training Stability" (new): RQ7's seed variance result plus
  the failure log from the experiment runs across all RQs.
- Section "Stratified Error Analysis" (conditional): RQ6's two parts —
  graph-structure correlation (RQ6a) and cross-seed misclassification
  overlap (RQ6b) — if Tier 2 is reached. RQ6b is shorter and can be
  reported independently if RQ6a is dropped for time.
- Introduction and theoretical motivation: drawn from the companion
  document `theory_experiment_framing.md`, which provides editorial
  guidance on connecting theory to experiments.
