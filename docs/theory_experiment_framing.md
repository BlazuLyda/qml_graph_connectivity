# Connecting Theory to Experiments: Editorial Framing

This document is a guide for how to frame the relationship between the
project's theoretical results and its experimental findings, both in the
research questions document and in the final report. It is not a contract
or todo list; it is editorial guidance, intended to ensure consistency in
how claims are made across sections.

## 1. The Core Tension

The theoretical section of the project establishes results about a
*general* class of models: degree-$k$ multivariate polynomials in the
entries of an arbitrary encoded matrix $M$, with arbitrary trainable
unitaries $W_j$. The parameter-counting argument
$n \cdot k < \binom{n + k - 1}{k}$ tells us that this general model is
underdetermined relative to the full degree-$k$ polynomial space.

The experimental section addresses a *specific* task: graph connectivity
classification, where $M = e^{i H_G}$ is a particular encoding, $W_j$ is
restricted to tensor products of one-qubit rotations along one to three
axes, and the target function is a specific polynomial in the entries of
$M$ rather than an arbitrary one.

These two settings are not in one-to-one correspondence. The theoretical
upper bound on expressivity is valid but loose, and the actual experimental
behavior depends on details the theory abstracts away. This is the central
editorial tension to manage in the report: theory predicts the *shape* of
effects; experiments measure the *specific values*. The two must be
discussed in coordination but distinguished carefully.

## 2. Three Principles for Framing

### 2.1 Qualitative, not quantitative

Theoretical predictions in this project should be stated as qualitative
shape claims, not as quantitative predictions of specific values. Compare:

Wrong: "The theoretical section predicts that $L = 3$ layers are sufficient
to learn connectivity on graphs of size $n = 6$."

Right: "The theoretical section predicts that there exists a minimum depth
$L^*$ below which the model cannot represent connectivity; the experiments
measure $L^*(n=6) \approx 3$ empirically."

The first version overclaims: the theory doesn't tell us what $L^*$ is for
connectivity specifically. The second version is honest: the theory tells
us the curve has a threshold, the experiment locates it.

Similarly, the parameter-counting ratio $n \cdot k / \binom{n + k - 1}{k}$
should not be presented as "the model can achieve $X$ fraction of the
polynomial space" — it is an upper bound under the assumption of fully
free $W_j$, which our restricted ansatzes do not satisfy. Frame it as
"the model is constrained to at most this fraction of the function space,
and the actual reachable subset depends on ansatz choice."

### 2.2 Falsification, not confirmation

For each research question, the report should state both the hypothesis
and a clear falsification criterion. This is more important here than in
many empirical contexts because the theoretical predictions are
qualitative: a hypothesis that says "there should be some effect" can be
trivially confirmed by any nonzero measurement. A hypothesis that says
"the effect should appear in this regime but not in that regime" is
falsifiable and therefore informative.

The $R_z$ commutation hypothesis in RQ4 is the cleanest example: the
theoretical argument predicts that $R_z$ adds parameters without
expanding the function family. If the experiments show that $R_x R_y R_z$
significantly outperforms $R_x R_y$ at matched depth, the argument is
refuted. If the experiments show no significant difference, the argument
is supported (though not proven — many other explanations of a null
result exist).

The depth hypothesis in RQ1 is harder to falsify cleanly: any monotone
increase with $L$ "supports" the theory in a weak sense. The falsifier is
the *shape*: does the curve eventually plateau or degrade, as the theory
predicts? Or does it keep climbing, in which case the underdetermination
argument is not visible at the scales we tested?

### 2.3 Theory abstracts; experiments specify

The general flow of an experimental section in the report should be:

1. State the theoretical prediction in its general form, citing the
   relevant section of the theoretical writeup.
2. Specialize the prediction to the specific experimental setup, noting
   any restrictions or assumptions that may weaken the prediction.
3. Present the experimental result.
4. Discuss the agreement (or disagreement) between the specialized
   prediction and the result, including any explanations for gaps.

This four-step flow protects against the two failure modes of
theory-meets-experiment writing: claiming the theory predicts more than
it does, and reporting experimental results as if they stand alone
without theoretical context.

## 3. Specific Editorial Guidance Per Section

### 3.1 Introduction

The introduction should motivate the project by combining the brief's
framing (learning graph invariants with permutation-equivariant ansatzes)
with the theoretical writeup's framing (expressivity as a function of
depth and parameter count). The connection point is: equivariance is one
inductive bias, polynomial-degree restriction is another, and the
experiments characterize how these two interact for the specific task of
connectivity classification.

Avoid two failure modes:
- Treating equivariance as the only theoretical concept; the expressivity
  argument is also yours and is more original to this project.
- Treating the polynomial-degree argument as the only theoretical concept;
  equivariance is what motivates the choice of ansatz family in the first
  place.

### 3.2 Theoretical section

This is already drafted (`theoretical.typ`). No changes needed for the
research direction, but two suggestions for the eventual report:

- The conclusion paragraph on the "$n \gg k$ regime" is the key bridge
  to the experiments. Strengthen its emphasis: this paragraph is what
  motivates the depth sweep, and the experimental section should
  reference it explicitly.
- Add a short paragraph (one or two sentences) noting that the
  experimental setting restricts $W_j$ below the $n \cdot k$ parameter
  count assumed in the theoretical analysis. This is a tightening of the
  theoretical bound: the experimental model is even more restricted than
  the analysis suggests. Acknowledging this prevents the experiments from
  appearing to refute the theory when they are in fact consistent with a
  stricter version of it.

### 3.3 Experimental sections

Each RQ's experimental section in the report should follow the four-step
flow described above. The specific theoretical predictions to cite are:

- RQ1 (depth): the parameter-counting argument and the conclusion on
  expressivity in the $n \gg k$ regime.
- RQ4 (ansatz): the $R_z$-commutation argument (not in the current
  theoretical writeup; should be added as a short subsection in the
  theory section or as a paragraph at the start of the RQ4 experimental
  section, with the equivariance proof for $R_x R_y R_z$ as a stated
  result).
- RQ3 (classical comparison): the framing of $h_k(M)$ as a strict subset
  of $\mathcal{P}_{k,n}$ (the brief's polynomial regression target).
- RQ7 and RQ6: no direct theoretical prediction; these are statistical
  and structural analyses of the experimental data.

### 3.4 Discussion

The discussion section is where the qualitative theory-experiment
correspondence is summarized. The structure should be:

1. Which predictions held empirically and which did not.
2. For predictions that held, the empirical values discovered (e.g.
   $L^*(n)$ as a function of $n$).
3. For predictions that did not hold, candidate explanations: stricter
   ansatz than the theory assumes, finite training set effects,
   optimization issues, or genuine inadequacy of the theoretical
   framework.
4. Limitations: the theory is for general $M$ and free $W_j$; the
   experiments are for a specific $M$ and restricted $W_j$; the
   experimental task is one specific function (connectivity), not an
   arbitrary degree-$k$ polynomial.

## 4. Common Pitfalls to Avoid

### 4.1 Treating connectivity as a generic polynomial

Connectivity is not a typical degree-$k$ polynomial in the entries of $M$.
It has additional structure: it is permutation-invariant, it is a
0/1-valued indicator, and it depends on the adjacency matrix in a
combinatorial rather than arithmetic way. The theoretical framing as a
"degree-$k$ polynomial in $M$" is a useful upper bound on expressivity
required, but it does not determine the actual required depth. Avoid
claims like "connectivity is a degree-$k$ polynomial therefore $L = k$ is
required" — this conflates the model's hypothesis space with the target
function's representation.

### 4.2 Confusing parameter count with expressivity

The parameter count of a model is not the same as its function-space
dimensionality. A model with $1000$ parameters in $\bigotimes_i R_x(\theta)$
(shared parameters) has $1$ effective parameter; a model with $1000$
independent parameters has $1000$. The quantum models in this project
have shared parameters across qubits within a layer, which is what makes
them equivariant — but this also reduces their effective parameter count
below what a naive count suggests. When discussing parameter counts, be
explicit about which count is being used.

### 4.3 Inferring causation from correlated knobs

Several axes in the experiments are correlated: depth and parameter count,
ansatz width and parameter count, encoding type and parameter count. A
plot of accuracy vs total parameter count would be misleading because it
collapses three distinct effects into one. Always report effects along
the *primary* axis of variation (e.g. depth) with other axes held fixed.
This is part of why RQ2 was dropped: a single sweep over "parameter count"
without controlling for which knob is varied gives uninterpretable
results.

### 4.4 Cherry-picking seeds

The variance reported in RQ7 should be used throughout the report. If
RQ1 reports a single representative seed's curve, the reader has no way
to assess whether the effect is larger than seed noise. Always report
mean and either standard deviation or interquartile range across the
chosen seed count. The orchestration code's failure-handling protocol is
designed in part to make this discipline automatic: by saving every seed's
result individually, post-hoc filtering becomes visible rather than
hidden.

## 5. A Suggested Report Outline

Based on the above framing, the final report's structure should be:

1. Introduction (motivation, problem statement, brief overview of results)
2. Theoretical background
   - Multivariate polynomial framework (already drafted)
   - Permutation equivariance and the ansatz family
   - $R_z$ commutation observation (new, for RQ4)
3. Training setup (already drafted in Typst)
4. Data generation (brief; mostly references the dataset matrix)
5. Experiments
   - Training stability (RQ7)
   - Effect of depth (RQ1)
   - Ansatz comparison (RQ4)
   - Classical comparison (RQ3)
   - Stratified error analysis (RQ6, conditional)
6. Discussion
7. Conclusion

The theoretical and experimental sections together should comprise the
bulk of the page count. The introduction and conclusion can be brief.

A reasonable target length is 12 to 15 pages, depending on how many
plots are included. The plots themselves are the most valuable artifacts;
they should be large enough to read clearly and captioned with enough
context that they stand alone.
