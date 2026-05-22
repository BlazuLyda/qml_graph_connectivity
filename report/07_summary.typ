#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *

= Summary <sec:report-summary>

#inline-note[
  *Chapter goal.* Close the report in half a page. Three paragraphs: theoretical contributions, empirical contributions, open work. No new claims, no new figures. Every statement here should already be supported by a previous chapter.

  *Length target.* 0.5 page. If the chapter grows beyond this, the new content belongs in the discussion (@sec:report-discussion), not here.

  *Style.* Compact narrative. No bullet lists; no equations except for the symbol $L^*$.
]

#inline-note[
  *Subsections.* None planned. Three short paragraphs in plain narrative form, no internal headings.
]

#inline-note[
  *Subsection content summaries.*

  - *Paragraph 1: what was established theoretically.* The polynomial-degree framework of $section 2.1$ to $section 2.4$, with the binq2 bound on the encoding degree in $A$ as the bridge between the brief's $M$-framing and the operationally meaningful $A$-framing. The $R_z$-commutation observation and the $R_x$-only insufficiency observation as new structural results, both flowing from the same Boolean-Fourier reduction.

  - *Paragraph 2: what was found empirically.* RQ1 calibrated the seed budget at $tilde 0.013$ SD. RQ2 located $L^*$ for $q = 6$ between 4 and 12 using the hard test distribution, with low-$L$ models exhibiting the predicted shortcut signature. RQ3 confirmed both the $R_z$ null and the $R_x$-only structural failure to machine precision. RQ4 tested the inductive-bias hypotheses (sample efficiency and orbit completion) against the classical baseline.

  - *Paragraph 3: what remains open.* Larger $q$ to test the predicted dependence of $L^*$ on graph size. Per-diameter accuracy decomposition for the deep models to verify they have learned diameter-sensitive features rather than memorising. A trivial-baseline check on the hard test set to anchor the below-random interpretation.

  *Completion status.* No prose draft. All content already covered in Section 2 and Section 5; this chapter is purely a re-statement and pointer.

  *Visualisations/tables.* None planned.
]
