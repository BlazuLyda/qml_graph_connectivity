#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *

= Discussion <sec:report-discussion>

#inline-note[
  *Chapter goal.* Synthesise the experimental findings against the theoretical framing of Section 2 and the nine framing points in `@sec:framing` of `report_outline.typ`. Follow the four-part structure from `docs/theory_experiment_framing.md` $section 3.4$: which predictions held, empirical values for those that did, candidate explanations for those that did not, and limitations of the study.

  *Length target.* Approximately 1.5 to 2 pages. Each subsection below is one short block of prose; none should grow into a sub-mini-report.

  *Style.* Narrative throughout. Cross-reference framing points and RQs by section label, not by paragraph number. Avoid restating numbers already reported in Section 5; report the qualitative pattern and cite the figure or table by reference.
]

#inline-note[
  *Subsections.* The chapter is organised by framing question, not by RQ. This is intentional: the discussion's job is to show that several RQs corroborate the same structural picture, not to re-summarise each RQ in isolation.
]

== Which Predictions Held <sec:report-discussion-held>

#inline-note[
  *Subsection goal.* List the predictions that the experiments empirically supported, with one sentence per prediction and a pointer to the result.

  *Content summary.* Four bulleted observations:

  - Depth threshold for genuine connectivity learning. RQ2 supports the existence of $L^*$ for $q = 6$: $L lt.eq 3$ scores below random on the hard distribution; $L = 12$ scores near $0.94$.

  - Shortcut learning at low depth. RQ2's below-random hard-test accuracy at $L lt.eq 3$ is the predicted signature of edge-count-shortcut learning, given a hard distribution that anti-aligns with that shortcut.

  - $R_z$-commutation null. RQ3 supports the prediction that adding $R_z$ does not enlarge the reachable function family: $Delta_(R_z) = 0.01 plus.minus 0.04$ at the clean cell.

  - $R_x$-only insufficiency. RQ3 supports the prediction that an $R_x$-only ansatz produces zero output independent of the input graph: predictions at $tilde 10^(-16)$, loss flat at 1.0.

  *Completion status.* No prose draft yet. Source material: `docs/rq1_hard_test_analysis.md`, `docs/rq4_analysis.md`, `docs/theory_experiment_framing.md` $section 3.4$.

  *Visualisations/tables.* None planned. The discussion should refer to the figures already presented in Section 5 by cross-reference.
]

== Empirical Values for the Predictions that Held <sec:report-discussion-values>

#inline-note[
  *Subsection goal.* Report the specific empirical values discovered: the bound on $L^*$, the seed-noise floor, the size of the $R_z$ null. State each number with its uncertainty.

  *Content summary.* Three short pieces:

  - $L^*$ for $q = 6$: between 4 and 12 (open at lower bound). Hard-test accuracy reaches $0.94 plus.minus$ tight at $L = 12$.

  - Seed noise floor from RQ1: $tilde 0.013$ SD on a standard configuration. This is the effect-size threshold below which differences between configurations are not statistically meaningful.

  - Size of the $R_z$ null: $Delta_(R_z) = 0.01 plus.minus 0.04$ across 10 seeds at the clean cell. State the parameter-count contrast (`TWO_AXIS` 144 vs `THREE_AXIS` 216 at $L = 12$).

  *Completion status.* No prose draft. Numbers ready in `docs/rq1_hard_test_analysis.md` and `docs/rq4_analysis.md`.

  *Visualisations/tables.* None planned in this subsection.
]

== Candidate Explanations for Predictions that Did Not Cleanly Hold <sec:report-discussion-gaps>

#inline-note[
  *Subsection goal.* Acknowledge the places where experiments did not match the simplest version of the prediction, and offer candidate explanations.

  *Content summary.* Two pieces:

  - High seed variance in the intermediate-$L$ regime (RQ2 at $L = 4$-$8$). The framing-point 8 distinction between representation and optimisation is the natural lens. State that representability rises near $L^*$ but optimisation reliability lags; some seeds find the basin, others stay on the shortcut.

  - $L = 8$ `VARIED` `TWO_AXIS` bimodality in RQ3. This is an optimisation artifact, not a refutation of the $R_z$ commutation argument; the cleanest cell ($L = 12$ `VARIED`) confirms the prediction. Note that the bimodality histogram is a deferred item from `docs/rq4_analysis.md` TODOs.

  *Completion status.* No prose draft. Source material in `docs/rq1_hard_test_analysis.md` "Reinterpreting the uniform-test valley" and `docs/rq4_analysis.md` "Finding 1: Rz commutation supported".

  *Visualisations/tables.* None planned in this subsection. The bimodality histogram, if generated, lives in Section 5.3 as a supporting plot rather than here.
]

== Inductive-Bias Synthesis Across RQs <sec:report-discussion-bias>

#inline-note[
  *Subsection goal.* State the unified inductive-bias story that crosses RQ2, RQ3, and RQ4. This is the most important synthetic claim in the chapter and is the place where the cross-RQ argument from `docs/rq3_theoretical_setup.md` $section 5$ (point 3) lives.

  *Content summary.* One paragraph:

  - When the model lacks a connectivity-aware inductive bias (low $L$ in RQ2, or no permutation symmetry as in RQ4's classical baseline), it defaults to the edge-count shortcut. The hard distribution exposes this in RQ2; the 3-edge stratum exposes it in RQ4 (per T3). The phrase "edge-count shortcut" is the cross-RQ binding term.

  *Completion status.* No prose draft. The "unified claim" sentence is given in `docs/rq3_theoretical_setup.md` $section 5$ point 3 and can be paraphrased.

  *Visualisations/tables.* None planned. The cross-RQ visualisation, if any, would be a small comparison plot showing edge-count error patterns from RQ2 and RQ4 side by side; this is optional and not currently scheduled.
]

== Limitations <sec:report-discussion-limitations>

#inline-note[
  *Subsection goal.* State the scope limits of the study clearly so the reader does not over-extend the conclusions.

  *Content summary.* Three short bullet-style sentences (rendered as a small list):

  - The theory bounds expressivity for general $M$ and free $W_j$. The experiments use a specific $M$ and restricted $W_j$. The experimental reachable set is strictly smaller than the theory's upper bound.

  - The task is one specific function, graph connectivity. Results about $L^*$ do not directly transfer to other graph-invariant tasks.

  - Bounds on $L^*$ are empirical and optimiser-dependent. Failure at depth $L < L^*$ means the optimiser used here did not find the target, not that no parameterisation realises it.

  *Completion status.* No prose draft. Source: framing point 9 in `@sec:framing-depth-target` and `docs/theory_experiment_framing.md` $section 3.4$ point 4.

  *Visualisations/tables.* None planned.
]
