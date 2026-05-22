#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *
#import "notes.typ": note, side-note

= Research Questions <sec:report-rqs>

This chapter goes through the four research questions we stated. Each is presented as one short paragraph: motivation, hypothesis, and the role of the question in the project. The experimental design, datasets, and numbers are given in @sec:report-experiments.

The report numbers the research questions in narrative order RQ1 to RQ4, which is not the order in which they were planned or implemented. The mapping to the original IDs used in the project notes and source code is given in @tab:rq-renumbering, so the repository code is understandable.

#figure(
  table(
    columns: 3,
    align: (left, left, left),
    table.header([*Final report*], [*Original ID*], [*Topic*]),
    [RQ1], [RQ7], [Training stability and seed variance],
    [RQ2], [RQ1], [Effect of circuit depth],
    [RQ3], [RQ4], [Ansatz and encoding type comparison],
    [RQ4], [RQ3], [Comparison with classical polynomial baseline],
  ),
  caption: [Mapping between the final report's research-question numbering and the original IDs used in the planning notes and source code.]
) <tab:rq-renumbering>

== RQ1: Training Stability and Seed Variance <sec:report-rq1-motivation>

The variational quantum circuit has a tricky training landscape. Different initialisations reach different final loss values, so a single seed test accuracy is not a reliable summary of a configuration. *Hypothesis.* The between seed standard deviation of final test accuracy for a fixed configuration is small enough relative to the effect sizes targeted by the other research questions that 3 to 8 seeds is justified for all other experiments. *Falsifier.* The standard deviation across seeds is comparable to or larger than the smallest gaps RQ2, RQ3, and RQ4 aim to resolve. *Role.* RQ1 motivates the seed number used in the project.

== RQ2: Effect of Circuit Depth <sec:report-rq2-motivation>

The model's representational power grows with number of layers (@sec:report-theory-conclusions). Graph connectivity is a non-trivial structural property, so it is not expected to be representable at very low depth. RQ2 asks at what depth the model genuinely learns connectivity, evaluated on a test distribution that is harder to trick than the training distribution.

*Hypothesis (depth threshold).* There exists a connectivity depth below which the model cannot represent graph connectivity and above which it can. Test accuracy on the hard distribution should therefore be flat-low at small depth, rise sharply across this threshold, and saturate above it. *Falsifier.* Hard-test accuracy is flat in $L$, or shows no transition in the tested range. *Role.* RQ2 produces the empirical evidence for correct circuit depth to be used for RQ3 and RQ4.


== RQ3: Ansatz and Encoding-Strength Comparison <sec:report-rq3-motivation>

The variational layer can be built from one, two, or three rotation axes, giving the `ONE_AXIS`, `TWO_AXIS`, and `THREE_AXIS` ansatzes of @sec:report-configurations. We test two hypotheses: one structural and one naive.

*Hypothesis 1 ($R_z$ redundancy).* The naive parameter count would suggest that $R_x R_y R_z$ is strictly more expressive per layer than $R_x R_y$. The specific structure of our circuit counters this expectation. Two commuting properties remove most of the extra freedom that the additional $R_z$ usually provides. First, $R_z$ commutes with the encoding $M$: both are diagonal in the computational basis. Every $R_z$ rotation can therefore slide past every encoding layer. Second, $R_z$ commutes with the readout operator $sum_i sigma^z_i$, so the $R_z$ rotation closest to the measurement contributes nothing detectable. We expect `THREE_AXIS` to perform within seed noise of `TWO_AXIS`.

#note[
  The commutation argument is partial, not a full reduction. After commuting an $R_z$ through an encoding layer it sits between $R_x$ rotations of adjacent variational layers, where it no longer commutes with the surrounding gates. The claim therefore is "the extra $R_z$ degree of freedom contributes much less than parameter counting suggests", not "$R_x R_y R_z$ is mathematically equivalent to $R_x R_y$". The empirical observation is stronger than what the commutation argument alone can prove.
]

*Falsifier.* `THREE_AXIS` consistently and significantly outperforms `TWO_AXIS` at matched depth and encoding mode.

*Hypothesis 2 (params count).* Ignoring the commutation argument of H1, in general, more rotation axes should give better performance. We test the ordering:

$
  "acc"("ONE_AXIS") lt.eq "acc"("TWO_AXIS") lt.eq "acc"("THREE_AXIS")
$

*Falsifier.* The ordering is violated at matched depth and encoding mode.

A secondary axis sweeps the encoding mode (`FIXED` versus `VARIED`) with no specific hypothesis other than the naive one: `VARIED`, the more expressive mode, should give at least as good performance as `FIXED`.

*Role.* RQ3 explores how much the ansatz size and encoding matters for connectivity learning, and if the structural argument of Hypothesis 1 is supported by experiments.

== RQ4: Comparison with the Classical Polynomial Baseline <sec:report-rq4-motivation>

The project description asks for a comparison against a multivariate polynomial baseline with free coefficients. On binary adjacency inputs both the quantum model and the classical baseline at full degree $k = binom(q, 2)$ live in the same function family (@sec:report-theory-conclusions), so the comparison is not about expressivity. It is about whether the quantum model's structural inductive biases (permutation invariance from the shared-parameter ansatz, edge symmetry from the IsingZZ Hamiltonian, which treats edge $(a, b)$ and edge $(b, a)$ identically) translate into better generalisation than an unconstrained baseline in the same function family.

*Hypothesis (sample efficiency).* At small training-set size $N$, the quantum model's inductive biases prevent it from overfitting to non-invariant features that the free-coefficient classical baseline can exploit. The quantum model should therefore reach higher test accuracy than the classical baseline in the data-scarce regime. *Falsifier.* Classical test accuracy matches or exceeds quantum test accuracy at small $N$.

*Role.* RQ4 closes the report by answering the project description's literal comparison by reinterpreting it as a test of inductive bias rather than expressivity.
