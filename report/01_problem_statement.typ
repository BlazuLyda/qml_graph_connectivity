#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *

= Problem Statement <sec:report-problem>

#inline-note[
  *Chapter goal.* Set the stage in half a page. Tell the reader what the task is (graph connectivity as a binary classification problem), which class of models we use (a permutation-equivariant variational quantum circuit with data reuploading), and which classical baseline we compare against (a degree-$binom(q, 2)$ multivariate polynomial). End with a forward pointer to the theoretical section. No derivations, no experimental claims, no plots.

  *Length target.* Approximately 0.5 page. One opening paragraph framing the task, one paragraph framing the model, one short paragraph stating the comparison axis and forward-referencing the theory.

  *Style.* Narrative, per `@sec:writing-styles` in `report_outline.typ`. Plain language. Use $q$, $A$, and $f^*$ once they are introduced.
]

#inline-note[
  *Subsections.* None planned. This chapter is a single short block of prose with no internal headings. If it grows beyond half a page, split into "Task" and "Approach" with two unnumbered subheadings, but the current plan is no subdivisions.
]

#inline-note[
  *Subsection content summaries.*

  - *Task.* Binary classification of undirected labelled graphs on $q$ nodes into connected (label $-1$) and disconnected (label $+1$). State that $q$ is the number of graph nodes and the number of qubits in the circuit.

  - *Model.* A variational quantum circuit with an Ising-type data-encoding layer $M(A)$, a shared-parameter variational layer $W_j(theta_j)$, and a permutation-invariant mean-$Z$ readout with an affine head. State permutation equivariance as a built-in inductive bias.

  - *Comparison axis.* The brief asks us to compare against a classical degree-$k$ multivariate polynomial baseline with free coefficients. State that this is done at full degree $k = binom(q, 2)$, where both models share the same function-class ceiling, and forward-reference the theory section for the justification.
]

#inline-note[
  *Completion status.* Not yet written. No existing draft material covers this section.

  Source material to draw on when writing:

  - `CLAUDE.md` $section 2$ (project overview): one-sentence framing of the task, label convention, and stack.

  - `report_outline.typ` $section 1$ and $section 2$: notation and overall framing.

  - `docs/research_questions.md` $section 1$: the problem setting and the connection to the parameter-counting argument.
]

#inline-note[
  *Visualisations and tables.* None planned for this section. The reader gets visual content starting in Section 2.

  Optional candidate (not currently scheduled): a small inline diagram showing the high-level data flow $G arrow.r A arrow.r M(A) arrow.r W_j arrow.r expval(O) arrow.r hat(y)$. Decision deferred until Section 3 is drafted, since Section 3 will contain the full circuit diagram.
]
