#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *

= Experiments and Results <sec:report-experiments>

#inline-note[
  *Chapter goal.* Carry out the four research questions defined in Section 4. Each subsection follows the four-step flow from `docs/theory_experiment_framing.md` $section 2.3$: state the theoretical prediction, specialise to the experimental setup, present the result, and discuss agreement.

  *Length target.* Approximately 4.5 pages total. RQ2 and RQ4 are headline subsections with roughly 1.5 pages each; RQ3 takes one page; RQ1 takes half a page as calibration.

  *Style.* Technical for the experimental design and results, narrative for the agreement discussion. Every plot must have its caption written in a way that the figure stands alone, per `docs/theory_experiment_framing.md` $section 5$.

  *Cross-cutting conventions.* Mean and standard deviation are reported across seeds, never single-seed point estimates. Hard test accuracy is the headline metric in RQ2 and RQ3; uniform test accuracy is reported alongside for context. Where the hard distribution is essential to the finding, the methodological point is stated explicitly (per `docs/rq4_analysis.md` claim 4).
]

== RQ1: Training Stability <sec:report-rq1>

#inline-note[
  *Subsection goal.* Quantify seed-to-seed standard deviation of final test accuracy under a fixed configuration. Use the result to justify the seed counts used in the remaining RQs.

  *Content summary.* Four short pieces:

  + Theoretical prediction. None sharp; this is a calibration step. State the qualitative expectation that variance is small enough that a moderate seed count (3 to 5) suffices.

  + Experimental specialisation. Fix one configuration ($q = 6$, `n6_uniform`, `TWO_AXIS`, `VARIED`, $L = 8$, 400 epochs, learning rate 0.05 with milestone at epoch 300). Run 10 seeds. Source experiment: `results/rq7_n6_uniform_l8_20260513_003438`.

  + Result. Standard deviation of final test accuracy around 0.013 (from `docs/rq3_specification.md` recap). Report mean and SD across seeds.

  + Discussion. Establish 3 to 5 seeds as adequate for effect sizes greater than approximately 0.03; flag that RQ3's tighter null-effect comparison uses 10 seeds for safety. Forward-reference the seed count actually used in each subsequent RQ.

  *Completion status.* Experimental data exists in `results/rq7_n6_uniform_l8_20260513_003438`. No prose draft yet. Pull headline numbers from `docs/rq3_specification.md` $section "RQ7"$.

  *Visualisations/tables.* One small figure plus one short table. Figure: per-seed final test accuracy as a strip plot or violin plot with the mean and SD overlaid. Table: configuration summary and the resulting (mean, SD). Both can be very compact; this subsection is at most half a page.
]

== RQ2: Depth Sweep <sec:report-rq2>

#inline-note[
  *Subsection goal.* Locate an empirical upper bound on $L^*$ for graph connectivity on $q = 6$ using the depth sweep evaluated on both `n6_uniform` and `n6_hard_test`. The headline result is the depth threshold visible on the hard distribution.

  *Content summary.* Four pieces, expanded into roughly 1.5 pages:

  + Theoretical prediction. Specialise the depth-threshold framing from `@sec:framing-depth-target` and the binq2 bound from $section 2.4$: there exists some $L^* lt.eq binom(q, 2) = 15$ above which $f^*$ lies in the reachable set; below $L^*$ the model can at best fit shortcuts on training-friendly distributions.

  + Experimental specialisation. Depths $L in {1, 2, 3, 4, 6, 8, 12}$ on `n6_uniform`, evaluated on both `n6_uniform` and `n6_hard_test`. Standard ansatz `TWO_AXIS`, `VARIED`. Source experiments: `results/rq1_depth_sweep_20260513_030311` (initial sweep) and `results/rq1_n6_deep_20260515_024705` (extended training of the deep cells). State seed count and training epochs.

  + Result. Two findings, presented together:

    - On `n6_uniform`, all depths reach $gt.eq 0.90$ test accuracy. Uniform-test accuracy does not distinguish shortcut learning from connectivity learning.

    - On `n6_hard_test`, $L lt.eq 3$ scores below random ($tilde 0.40$-$0.43$); $L = 4$-$8$ is a high-variance transition regime; $L = 12$ reaches $tilde 0.94$ with tight seed clustering. Below-random scores are the signature of the edge-count shortcut anti-correlating with the true label on the matched distribution.

  + Discussion. Below-random at low $L$ is the key finding; uniform-test accuracy alone would have hidden this. The empirical $L^*$ for $q = 6$ is between 4 and 12; the transition is gradual and seed-dependent. Discuss the polynomial-degree connection from $section 2.4$: low-$L$ models access edge-count-like features but not path-length-like features.

  *Completion status.* Experimental data complete. Analysis prose drafted in `docs/rq1_hard_test_analysis.md`; this document is the headline analysis source and most of the narrative can be lifted from it. No Typst draft yet.

  *Visualisations/tables.*

  - Headline figure: hard-test accuracy versus $L$ with seed mean and standard-deviation ribbon, with uniform-test accuracy overlaid as a second curve. The currently saved candidate is `rq1_deep_accuracy_hard_test.png` (project root). Move to `report/figures/` and regenerate if a cleaner version is needed.

  - Loss-curve figure: per-$L$ loss curves with one curve per seed. Source: `results/rq1_n6_deep_20260515_024705/plots/rq1_deep_loss_curves_by_L.png` and `loss_curves_per_L_seeds.png` (project root). Choose one of the two for the report.

  - Optional supplementary figure: error rate as a function of graph edge count at $L = 1$ versus $L = 12$, on `n6_uniform`. This is the direct evidence for the shortcut hypothesis suggested in `docs/rq1_hard_test_analysis.md` "What I'd actually do next" $section 1$. Not yet generated.
]

== RQ3: Ansatz and Encoding Strength <sec:report-rq3>

#inline-note[
  *Subsection goal.* Empirically test the $R_z$-commutation null and the $R_x$-only insufficiency claim. Synthesise the two findings into the minimal-sufficient-ansatz statement.

  *Content summary.* Five pieces, organised as recommended in `docs/rq4_analysis.md` $section "Section ordering recommendation"$:

  + Theoretical prediction recap. Pointer back to $section 4.3$ for hypothesis statements; brief restatement here for self-containedness.

  + Experimental specialisation. Ansatzes ${"ONE_AXIS", "TWO_AXIS", "THREE_AXIS"}$ at $L in {8, 12}$ with encoding modes ${"FIXED", "VARIED"}$. Training: 400 epochs, learning rate 0.05 with step decay at epoch 300, $beta_2 = 0.99$, 10 seeds per cell. Source experiment: `results/rq4_ansatz_n6_20260516_021708`.

  + Finding 1: $R_z$ commutation null at the clean cell. At $L = 12$, `VARIED`, `TWO_AXIS` and `THREE_AXIS` reach $0.91 plus.minus 0.04$ and $0.92 plus.minus 0.04$ respectively on the hard test set; $Delta_(R_z) = 0.01$ is well below seed noise. Cross-check at the other three cells; flag the $L = 8$ `VARIED` cell as an optimisation artifact rather than a representational gap.

  + Finding 2: $R_x$-only structural failure. Across all four (L, encoding) cells, `ONE_AXIS` predictions are at machine epsilon ($tilde 10^(-16)$), training loss flat at 1.0, accuracy at chance. Present the structural argument: $R_x$ on $ket(+)$ produces phase changes only, the diagonal encoding produces phase changes only, and $expval(sigma^z)$ depends on magnitudes only. Reference $section 2.4$.

  + Synthesis. State the minimal-sufficient-ansatz claim: $R_y$ is the essential axis, $R_x$ provides the basis mixing $R_y$ leverages, $R_z$ is redundant. Note the 50% parameter increase from `TWO_AXIS` to `THREE_AXIS` with no detectable performance gain. Discuss the encoding-mode (`FIXED` vs `VARIED`) result briefly.

  *Completion status.* Experimental data complete. Analysis prose drafted in `docs/rq4_analysis.md` with explicit "DRAFT" and "NOTE" labels marking liftable text and editorial guidance. No Typst draft yet. Open TODOs from the analysis doc: verify L=8 VARIED bimodality histogram, confirm the affine bias $b$ for `ONE_AXIS` converges exactly to zero, optionally run `ONE_AXIS` at $L = 4$ for depth independence.

  *Visualisations/tables.*

  - Headline figure: 2x2 panel grid of hard-test accuracy by ansatz, faceted by $(L, "encoding")$. Already produced as part of the RQ4 experiment.

  - `ONE_AXIS` smoking-gun figure: single-run training plot with three side-by-side panels (loss flat at 1.0, train accuracy at chance, predictions at $tilde 10^(-16)$). The $1 e^(-16)$ y-axis label is the critical visual evidence (per `docs/rq4_analysis.md`); the caption must flag it.

  - Parameter-count table for $L = 12$: `ONE_AXIS` 72, `TWO_AXIS` 144, `THREE_AXIS` 216. Same table as in $section 3.3$; cross-reference instead of duplicating.

  - Optional small inset: histogram of final loss values for `TWO_AXIS` at $L = 8$ `VARIED` to document the bimodality artifact.
]

== RQ4: Classical Comparison <sec:report-rq4>

#inline-note[
  *Subsection goal.* Compare the quantum model at $L = L^*$ against the classical degree-$binom(q, 2)$ polynomial baseline. Test the two inductive-bias hypotheses (sample efficiency, orbit completion) directly.

  *Content summary.* Six pieces, expanded into roughly 1.5 pages:

  + Why matched degree is degenerate. On binary inputs both models share the same function-class ceiling $cal(A)_q$ (by $section 2.4$). Matched-degree comparison at $k = L < binom(q, 2)$ pits a sub-maximal classical model against a quantum model already at the ceiling. The right comparison fixes the classical model at full degree.

  + Experimental design. Quantum: `TWO_AXIS`, `FIXED`, $L$ at the value identified by RQ2 as sufficient (likely $L = 12$ for $q = 6$). Classical: degree $k = binom(q, 2)$ multilinear polynomial with free coefficients. Datasets: `n4_complete` (overfitting probe with train $=$ test) and `n6_uniform` (sample-efficiency probe with `n6_samples` family). Training: 5 seeds for the quantum side per `docs/rq3_specification.md`; classical training scheme not yet finalised.

  + Hypothesis 1 (sample efficiency). Test accuracy at small $N$: quantum should exceed classical when training data is scarce.

  + Hypothesis 2 (orbit completion). Variance across training-set draws at fixed $N$: quantum should be lower.

  + Supplementary sweep. Classical at $k in {1, ..., binom(q, 2)}$ at one fixed $N$ to verify the prediction from $section 2.4$ that test accuracy improves with $k$ and saturates at $k = binom(q, 2)$.

  + Discussion. Map findings back to inductive biases B1 (permutation invariance), B2 (edge symmetry, shared by both), B3 (restriction inside the symmetric subspace). State which prediction held and which did not.

  *Completion status.* Theoretical framing drafted in `report/rq3_report_excerpts.typ` $section "5.4. RQ3"$. The classical baseline implementation exists per `CLAUDE.md` $section 11$ open work ("Build the classical polynomial-regression baseline for RQ3"); a recent commit (`8077b5d Add classical polynomial baseline...`) indicates code is in place. Experimental results: `results/rq4_classical_vs_quantum_20260521_005746` is the candidate; verify it contains the planned sweeps before writing. Drafted reframing prose is in `report/rq3_report_excerpts.typ` $section 5.4.1$ and $section 5.4.2$; move into this file as $5.4.1$ and $5.4.2$. Decision still open: classical optimiser, epoch budget, seed count; see `docs/rq3_specification.md` "Remaining details".

  *Visualisations/tables.*

  - T1 figure (orbit completion on $n = 4$): categorical bar chart of test accuracy on the held-out graphs, one cluster per depth $L in {1, 2, 3, 4}$, two bars per cluster (quantum vs classical), error bars across seeds. From `docs/rq3_theoretical_setup.md` $section "Editorial note on figures"$.

  - T2 figure (sample efficiency): line plot of test accuracy versus depth, two lines (quantum vs classical), training-set seed mean plus/minus SD across 5 draws.

  - T3 figure (3-edge stratum): per-class error breakdown on the 3-edge stratum ($P_4$, $K_(1, 3)$, triangle plus isolated). The classical edge-count-shortcut model fails only on triangle plus isolated; a true-connectivity model is balanced.

  - Optional: `n4_samples.png` (in `results/rq4_classical_vs_quantum_20260521_005746/plots/`) as a starting visual; inspect and decide whether to keep or regenerate.

  - Table: parameter counts of both models at each $L$ in the comparison.
]
