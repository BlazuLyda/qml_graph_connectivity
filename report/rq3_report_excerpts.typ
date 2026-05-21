#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *

// Report excerpts: RQ3 reframing analysis
// Sections 2.2 (theoretical) and 5.4 (experimental)
// To be merged into the main report at the appropriate locations.


#inline-note[This documents contains excerpts focused on the previously named RQ3, now named RQ4 in the report outline.]

== 2.2. Encoding Degree in $A$ versus in $M(A)$ <sec:encoding-degree>

=== 2.2.1. Motivation <sec:encoding-degree-motivation>

Theory question 1 `@sec:theory-q1` #margin-note[Replace backticks with proper cross-reference once the theory question 1 section has a stable label.] establishes that the function family of an $L$-layer circuit is a multivariate polynomial of degree $k = L$ in the entries of the data-encoding unitary $M(A)$. A literal classical baseline of the form requested by the project description would be a degree-$k$ polynomial in the entries of $M(A)$ with free coefficients, giving $binom(4^q + k - 1, k)$ parameters. For $q = 4$ this is $256$ at $k = 1$, exceeds $3 dot 10^4$ at $k = 2$, and exceeds $2.7 dot 10^6$ at $k = 3$. The literal comparison is infeasible. Re-expressing the polynomial in terms of $A$ reduces the coefficient count from $4^q = 256$ variables to $binom(q, 2) = 6$, but theory question 1 does not specify what degree the circuit output has as a polynomial in $A$. This section provides that bridge.

=== 2.2.2. Derivation <sec:encoding-degree-derivation>

The graph encoding is $M(A) = exp(i H_G)$ with $H_G = sum_(a < b) A_(a b) sigma^z_a sigma^z_b$. Throughout this project, $A_(a b) in {0, 1}$ marks the presence or absence of an edge `@sec:dataset` #margin-note[Replace backticks with proper cross-reference to the dataset construction subsection.]. Both training and evaluation operate exclusively on binary $A$. The identity $A_(a b)^2 = A_(a b)$ is applied wherever it simplifies expressions in $A$. The derivation proceeds in five steps.

*Step 1.* $M(A)$ is diagonal in the computational basis. Each term $sigma^z_a sigma^z_b$ is diagonal making the sum $H_G$ also diagonal. The exponential of a diagonal matrix is diagonal.

*Step 2.* Since all terms in $H_G$ commute, the exponential factorizes:

$
  M(A) = product_(a < b) exp(i A_(a b) sigma^z_a sigma^z_b)
$

Acting on a computational basis state $ket(z)$ with $z in {+1, -1}^q$, the operator $sigma^z_a sigma^z_b$ has eigenvalue $z_a z_b$. The $(z, z)$ diagonal entry of $M(A)$ is therefore:

$
  M(A)_(z z) = product_(a < b) exp(i A_(a b) z_a z_b)
$

*Step 3.* For binary $A_(a b)$, the following identity holds exactly:

$
  exp(i A_(a b) z_a z_b) = 1 + A_(a b) (exp(i z_a z_b) - 1)
$

Defining $c_(a b)^((z)) = exp(i z_a z_b) - 1$, the diagonal entry becomes:

$
  M(A)_(z z) = product_(a < b) [1 + c_(a b)^((z)) A_(a b)]
$

*Step 4.* Expanding the product gives:

$
  M(A)_(z z) = sum_(S) underbrace((product_((a, b) in S) c_(a b)^((z))), "coefficient") underbrace(product_((a, b) in S) A_(a b), "monomial")
$

where $S$ ranges over all subsets of the $binom(q, 2)$ edge pairs. Each monomial is a product of distinct $A_(a b)$ variables, so $M(A)_(z z)$ is a multivariate polynomial in $A$ of degree at most $binom(q, 2)$.

*Step 5.* The circuit output established in theory question 1 has the form

$
  h_k (M) = sum_(i_1) dots sum_(i_k) w_(i_1 ... i_k) M_(i_1) dots.h.c M_(i_k)
$

which is polynomial of degree $k$ in the entries of $M$. Each non-zero (diagonal) entry $M_(z_j z_j)$ is a multivariate polynomial of degree at most $binom(q, 2)$ in $A$ by Step 4. The product of $k$ such factors expands into terms in which some $A_(a b)$ variables may appear repeatedly; applying $A_(a b)^2 = A_(a b)$ collapses each repeated factor and produces a monomial whose degree equals the number of distinct variables it contains. The degree of $h_k (M(A))$ in $A$ is therefore at most $binom(q, 2)$, independent of $k$.

The result is summarized in @tab:encoding-degree-summary for the case $q = 4$ used throughout the RQ3 `@sec:rq3-pointer` #margin-note[Replace backticks with proper cross-reference to the RQ3 section.] experiments.

#figure(
  table(
    columns: 2,
    align: (left, left),
    table.header([*Quantity*], [*Value for $q = 4$*]),
    [Independent variables in $A$], [$binom(q, 2) = 6$],
    [Diagonal entries of $M(A)$], [$2^q = 16$],
    [Degree of $h_k (M(A))$ in $A$], [$binom(q, 2) = 6$],
  ),
  caption: [Degree and dimensionality summary for the encoding $M(A)$ and the circuit function output $h_k (M(A))$ on binary inputs $A in {0, 1}^(binom(q, 2))$.]
) <tab:encoding-degree-summary>

== 5.4. RQ3: Comparison with the Classical Polynomial Baseline <sec:rq3>

=== 5.4.1. Why Matched Degree is Degenerate <sec:rq3-reframing>

The project description specifies a classical baseline as a degree-$k$ multivariate polynomial in the entries of $M(A)$ with free coefficients, compared against the quantum model with $L = k$ layers. As shown in `@sec:encoding-degree-motivation`, this comparison is infeasible at face value because of the coefficient explosion. After re-expressing both models as polynomials in $A$, the comparison becomes tractable but its interpretation shifts.

On binary inputs, both models inhabit the same function class: multivariate polynomials of degree at most $binom(q, 2)$ on ${0, 1}^(binom(q, 2))$. For $q = 4$, this class has dimension $2^6 = 64$. The classical model at degree $k = binom(q, 2) = 6$ spans the entire class with one free coefficient per monomial. The quantum model at any $L >= 1$ has the same degree ceiling by `@sec:encoding-degree-derivation`, so its function-class ceiling is also the same. Matched-degree comparisons at $k = L < binom(q, 2)$ describe a sub-maximal classical baseline competing against a quantum model already at the ceiling; they do not isolate an expressivity difference between the two models at their respective maxima.

What differs is the parameterization. The classical baseline parameterizes the coefficients of $h_k (A)$ directly. The quantum model is constrained by three structural properties: permutation equivariance under node relabelling, the choice of variational layer ansatz, and the encoding $M(A)_(z z) = exp(i sum_(a < b) A_(a b) z_a z_b)$ #margin-note[Consider citing Schuld et al. 2008.08605 here for the Fourier-series view of data-reuploading encodings.]. RQ3 therefore tests whether these structural inductive biases produce better generalization than an unconstrained baseline at maximal expressivity, not whether one model is more expressive than the other.

=== 5.4.2. Experimental Design <sec:rq3-design>

The meaningful experimental axes given the reframing above are sample efficiency and seed-to-seed variance, not degree.

*Hypothesis H1 (sample efficiency from inductive bias).* The quantum model's structural constraints make it more sample-efficient on small training sets than the free-coefficient classical baseline at maximal expressivity. The classical baseline has more freedom to overfit to non-invariant features when training data is scarce. Falsification: at small training set size $N$, the classical baseline at $k = binom(q, 2)$ matches or exceeds the quantum model in test accuracy.

*Hypothesis H2 (orbit completion).* For a permutation-equivariant model, every training graph implicitly carries label information for its full isomorphism class. The classical baseline has no such mechanism and must encounter representatives of each class through the training-set draw. The test-set variance across choices of training set, with $N$ fixed, should therefore be lower for the quantum model. Falsification: variance across training-set seeds is comparable between the two models at fixed $N$.

*Main experiment.* Fix the classical baseline at $k = binom(q, 2) = 6$. Fix the quantum model at the value of $L$ identified by RQ1 `@sec:rq1` #margin-note[Replace backticks with proper cross-reference to RQ1 once the sufficient $L$ value is determined empirically.] as sufficient for the task, large enough that depth is not the limiting factor on full-data performance. Sweep the training set size $N$ across a range that spans data-scarce and data-rich regimes #margin-note[Choose specific $N$ values once dataset stratification is finalized.]. For each $N$, train across multiple training-set draws and multiple optimization initializations. Report test accuracy mean and standard deviation across seeds. The two hypotheses are tested simultaneously: H1 by the mean accuracy gap as a function of $N$, H2 by the variance across training-set seeds.

*Supplementary sweep.* The project description's literal comparison is degree-$k$ classical against $L$-layer quantum. To honour this framing while documenting the reframed argument, an additional sweep over $k in {1, 2, ..., binom(q, 2)}$ at one fixed $N$ is included. The prediction following `@sec:encoding-degree-derivation` is that classical test accuracy improves with $k$ and saturates at $k = binom(q, 2)$, confirming the degree analysis.
