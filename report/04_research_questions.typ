#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *

= Research Questions and Hypotheses <sec:report-rqs>

#inline-note[
  *Chapter goal.* Inventory the four research questions in narrative order with their motivations, sharp hypotheses, and explicit falsifiers. No experimental design here, no datasets, no numbers. Section 5 is responsible for the operational specification of each RQ.

  *Length target.* Approximately 1 page total, around a quarter page per RQ. One paragraph per RQ, structured uniformly: motivation in one sentence, hypothesis statement, falsifier, and one sentence on its role in the project.

  *Style.* Technical-leaning narrative per `@sec:writing-styles`. Each hypothesis must be falsifiable in the sense of `@sec:framing-depth-target` framing point 8. The renumbering from the original IDs (RQ7, RQ1, RQ4, RQ3) is acknowledged once and never repeated.
]

#inline-note[
  *Renumbering box.* Open the chapter with a short callout that the final report uses RQ1 to RQ4 in narrative order. The mapping table from `report_outline.typ` $section "Research Questions"$ should be included here verbatim. Refer the reader to that table once, then never repeat the renumbering.
]

== RQ1: Training Stability and Seed Variance <sec:report-rq1-motivation>

#inline-note[
  *Subsection goal.* Frame RQ1 as the calibration step that justifies all later seed-count choices. Originally RQ7.

  *Content summary.* One short paragraph. Hypothesis: the seed-to-seed standard deviation of final test accuracy under fixed configuration is small enough relative to the smallest effect size of interest elsewhere that 3 to 5 seeds suffices for the remaining RQs. Falsifier: SD across $n$ seeds is comparable to or larger than the gaps the other RQs intend to resolve. Role: smoke test for the training pipeline plus seed-budget calibration.

  *Completion status.* Not yet written. The hypothesis content is in `docs/research_questions.md` $section 2$.

  *Visualisations/tables.* None in this chapter. The RQ1 result figure lives in Section 5.1.
]

== RQ2: Effect of Circuit Depth <sec:report-rq2-motivation>

#inline-note[
  *Subsection goal.* Frame the depth sweep as locating an empirical upper bound on $L^*$ for graph connectivity, using the hard test distribution to defeat the edge-count shortcut. Originally RQ1.

  *Content summary.* One paragraph with three pieces:

  - Hypothesis 1 (depth threshold). There exists an empirical depth $L^*$ such that for $L < L^*$ the model cannot represent connectivity and resorts to a coarse heuristic, and for $L >= L^*$ the model represents connectivity to within its ansatz constraints.

  - Hypothesis 2 (shortcut detection). On a uniform-$p$ test distribution, edge count is a usable shortcut: low-$L$ models reach high test accuracy without learning connectivity. On the edge-count-matched hard distribution, models that have only learned the shortcut score below random.

  - Falsifier. If accuracy on the hard distribution is at or above chance for every $L$ in the sweep, the shortcut-detection story is wrong. If hard-distribution accuracy is flat in $L$, the depth-threshold story is wrong.

  Role: the depth threshold is one of the two headline experimental findings.

  *Completion status.* Hypotheses drafted in `docs/research_questions.md` $section 3$ and `docs/rq1_hard_test_analysis.md`. Pull the hypothesis statements and condense to a single paragraph.

  *Visualisations/tables.* None in this chapter. RQ2 figures live in Section 5.2.
]

== RQ3: Ansatz and Encoding-Strength Comparison <sec:report-rq3-motivation>

#inline-note[
  *Subsection goal.* Frame the ansatz comparison as testing two sharp structural predictions: the $R_z$-commutation null and the $R_x$-only insufficiency. Originally RQ4.

  *Content summary.* One paragraph with three pieces:

  - Hypothesis 1 ($R_z$ commutation). Adding an $R_z$ rotation axis to the variational layer does not enlarge the reachable function family, because $R_z$ commutes with the diagonal IsingZZ encoding. Falsifier: `THREE_AXIS` consistently and significantly outperforms `TWO_AXIS` at matched depth and encoding mode.

  - Hypothesis 2 ($R_x$ insufficiency). An $R_x$-only variational layer cannot convert encoding phases into measurable magnitudes; the model output is identically zero independent of the input graph. Falsifier: `ONE_AXIS` achieves non-trivial test accuracy at any depth or encoding mode.

  - Encoding-mode sweep. The `FIXED` versus `VARIED` choice is included as a secondary axis. No sharp hypothesis is attached; the comparison documents whether trainable $gamma_j$ helps in practice.

  Role: the two structural hypotheses together yield the "minimal sufficient ansatz" claim $R_x R_y$.

  *Completion status.* Hypotheses drafted in `docs/research_questions.md` $section 4$ and `docs/rq4_analysis.md`. Condense to one paragraph in this chapter; the experimental specifics belong to Section 5.3.

  *Visualisations/tables.* None in this chapter. RQ3 figures live in Section 5.3.
]

== RQ4: Comparison with the Classical Polynomial Baseline <sec:report-rq4-motivation>

#inline-note[
  *Subsection goal.* Frame the classical comparison as a test of inductive-bias benefit rather than expressivity. Originally RQ3.

  *Content summary.* One paragraph with three pieces:

  - Setting. The classical baseline is a degree-$binom(q, 2)$ multivariate polynomial with free coefficients, spanning the entire target space $cal(A)_q$. The quantum model at $L >= L^*$ shares the same function-class ceiling but carries permutation invariance and edge symmetry as built-in inductive biases.

  - Hypothesis 1 (sample efficiency). The quantum model's inductive biases produce better generalisation at small training-set size $N$. Falsifier: at small $N$, classical test accuracy matches or exceeds quantum.

  - Hypothesis 2 (orbit completion / seed variance). For a permutation-equivariant model, every training graph implicitly labels its full isomorphism class. Variance across training-set draws at fixed $N$ should therefore be lower for the quantum model. Falsifier: variance across training-set seeds is comparable between the two models.

  Role: closes the report by addressing the brief's literal comparison while reframing it as an inductive-bias test.

  *Completion status.* Hypotheses drafted in `docs/rq3_specification.md` and `docs/rq3_theoretical_setup.md`. Note that the original RQ3 specification document was written before the renumbering and refers to this RQ as "RQ3"; treat the document content as RQ4 content.

  *Visualisations/tables.* None in this chapter. RQ4 figures live in Section 5.4.
]
