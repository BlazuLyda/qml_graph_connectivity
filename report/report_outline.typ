#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *

// Report outline and theoretical guidelines skeleton.
// This document is the spine of the report: notation, framing, RQ
// numbering, and section structure. Every later section should
// reference this document for consistency rather than re-stating
// definitions.

#set heading(numbering: "1.")

= Report Outline and Theoretical Guidelines

#inline-note[
  This document is internal scaffolding, not part of the final report. It fixes notation, framing, and structure so individual sections can be written consistently. Editorial notes throughout flag decisions still to be made.
]

== Quick Guide and Contents

These are the documents that should be used for reference on how to write the report:

+ `docs/TYPST.md` explains technical aspects of Typst as a markup language.

+ `report/report_outline.typ` - this document - explains the theoretical toolbox, common notation and editorial guidelines for writing. Summary is presented below.

+ `CLAUDE.md` explains how Claude was used for this project - mainly concerns theory framing, project structure and coding style.

+ `docs/` - other documents - various useful pieces of reference material. List of the most accurate ones and the outdated ones is in `CLAUDE.md`.

+ `report/` - contains only Typst documents, this is where the report is constructed.

+ `src/` contains the experiment code in python.

+ `data/` contains generated data sets.

+ `results/` has the result experiments. You can find plots under `results/<some-exp>/plots/`.


== Notation <sec:notation>

The following symbols are used throughout the report. Sections that introduce additional notation define it locally; this list is for the symbols that appear in more than one section.

=== Graph and circuit <sec:notation-graph>

$q$ - number of graph nodes, equal to number of qubits

$d &= 2^q$ - dimension of the qubit Hilbert space

$N$ - training set size

$G = (cal(V), cal(E))$ - undirected graph with vertex set $cal(V)$, edge set $cal(E)$

$A$ - adjacency matrix of $G$, size $q times q$, entries $A_(a b) in {0, 1}$

$H_G = sum_(a < b) A_(a b) sigma^z_a sigma^z_b$ - Ising graph Hamiltonian

$M(A) &= exp(i H_G)$ - data-encoding unitary, size $d times d$

=== Degree and depth <sec:notation-degree-depth>

$k$ - polynomial degree (math-heavy contexts)

$L$ - circuit depth, number of reuploading layers (qualitative contexts)

$k = L$ - tie established by Theory Question 1

#inline-note[
  Convention: $k$ in derivations and theorem-like statements; $L$ in narrative and experimental discussion. The two refer to the same quantity in this project.
]

=== Function spaces <sec:notation-function-spaces>

$cal(P)_(k, d)$ - ambient space: multivariate polynomials of degree $k$ in the $d times d$ total or $d$ diagonal non-zero entries of $M$. Used in @sec:report-theory-q2 to bound the parameter-count argument.

$cal(A)_q$ - the space of real-valued functions on ${0, 1}^(binom(q, 2))$, dimension $2^(binom(q, 2))$. Used in @sec:report-derivation-binq2 as the function-class ceiling on binary adjacency inputs.

The report does not maintain a separate symbol for the model's reachable set of functions at depth $L$. Where the discussion needs to refer to the set of functions the model can produce at a given depth, it does so in words ("the set of graph functions reachable by the depth-$L$ model"). Avoiding the formal symbol keeps the experimental discussion qualitative.

=== Connectivity depth <sec:notation-connectivity-depth>

The report refers informally to the _connectivity depth_: the smallest depth at which the model can represent the graph-connectivity function. The connectivity depth depends on the choice of ansatz and has no closed-form expression. The experiments in RQ2 measure upper bounds on it. We do not introduce a single-letter symbol for this quantity, since the experimental claims about it are qualitative throughout.

== Theoretical Framing <sec:framing>

These nine framing points anchor every theoretical claim in the report. Each later section should cite this list rather than re-justify these statements.

=== Established theoretical results <sec:framing-established>

+ The circuit output is a multivariate polynomial of degree $k = L$ in the entries of $M(A)$. *Theory Question 1.*

+ The circuit output is a multivariate polynomial of degree at most $binom(q, 2)$ in the entries of $A$, for all $L$. *Established in* @sec:report-derivation-binq2.

+ The classical baseline at degree $k = binom(q, 2)$ spans the full target space $cal(A)_q$. The quantum model, at any depth, only ever reaches a subset of $cal(A)_q$.

=== Parameter and expressivity hierarchy <sec:framing-hierarchy>

#enum(start: 4)[
  The ambient space $cal(P)_(k, d)$ from @sec:report-theory-q2 grows combinatorially in $k$, while the parameter count of the model grows only linearly in the depth $L$. The experimental ansatz further restricts each variational layer to a small handful of shared parameters, narrowing this gap further. The model is therefore far from filling its ambient space, and the gap widens with depth.
][
  Within these constraints, more layers means more freedom to choose coefficients of the polynomial in $A$. The set of graph functions the model can represent weakly grows with $L$.
][
  This growth has a ceiling. On binary inputs, the set of representable graph functions is bounded by $cal(A)_q$, fixed and independent of $L$. Combinatorial growth in the ambient polynomial space does not propagate to the operationally relevant function class.
]

=== Depth-target structure <sec:framing-depth-target>

#enum(start: 7)[
  There is a smallest depth at which the model can represent the graph-connectivity function (the _connectivity depth_, @sec:notation-connectivity-depth). The function-class ceiling on binary inputs is finite, so this depth exists, but the report does not separately track the depth at which the ceiling itself is reached. The experiments measure upper bounds on the connectivity depth, not full-space coverage.
][
  A function being representable does not mean the optimizer can find it. The report distinguishes "the model can in principle realize a function" from "the optimizer reliably finds parameters realizing it." Empirical accuracy at depth $L$ bounds the connectivity depth from above given the optimizer used; it does not directly measure it as a pure property of the model class.
][
  The classical-quantum comparison is not about expressivity. Both models share the ceiling $cal(A)_q$. The comparison axes are which subset is actually reached, how the parameterization affects optimization, and how generalization scales with training set size.
]

== Research Questions <sec:rqs>

#inline-note[
  Renumbered to RQ1--RQ4 in narrative order. Original IDs (RQ7, RQ1, RQ4, RQ3 in the planning notes) are dropped from the final report. A short paragraph below acknowledges what was deferred.
]

=== RQ1: Training Stability and Seed Variance <sec:rq1-overview>

*Originally RQ7.* Measures seed-to-seed variance in final test accuracy under fixed configuration. Calibrates the seed budget for every other RQ and serves as a pipeline smoke test.

=== RQ2: Effect of Circuit Depth <sec:rq2-overview>

*Originally RQ1.* Sweeps $L$ and measures test accuracy. Locates an upper bound on the connectivity depth for graph connectivity. Hard test distribution removes the edge-count shortcut to isolate the depth threshold.

=== RQ3: Ansatz and Encoding-Strength Comparison <sec:rq3-overview>

*Originally RQ4.* Compares variational layer ansatzes ($R_x$, $R_x R_y$, $R_x R_y R_z$) at matched depth, and tests the effect of $gamma = 1$ versus trainable $gamma$ in the encoding. Tests the $R_z$-commutation argument and the minimal-sufficient-ansatz claim.

=== RQ4: Comparison with the Classical Polynomial Baseline <sec:rq4-overview>

*Originally RQ3.* Compares the quantum model at a depth large enough to represent connectivity against a classical degree-$binom(q, 2)$ multivariate polynomial baseline that spans $cal(A)_q$. Tests whether the quantum model's structural inductive biases produce better generalization than an unconstrained baseline at maximal expressivity.

=== Renumbering and Out-of-Scope Questions <sec:rqs-out-of-scope>

Earlier iterations of this project considered seven research questions, numbered RQ1 through RQ7 in the planning notes and source code. The final report investigates four of them, renumbered to RQ1 through RQ4 in narrative order. The mapping is given in @tab:rq-renumbering. This renumbering is made explicit because the project repository is public and references to the original numbering appear in commit history, code comments, and the planning notes.

#figure(
  table(
    columns: 3,
    align: (left, left, left),
    table.header([*Final report*], [*Original ID*], [*Topic*]),
    [RQ1], [RQ7], [Training stability and seed variance],
    [RQ2], [RQ1], [Effect of circuit depth],
    [RQ3], [RQ4], [Ansatz and encoding-strength comparison],
    [RQ4], [RQ3], [Comparison with classical polynomial baseline],
  ),
  caption: [Mapping between the final report's research-question numbering and the original IDs used in the planning notes and source code.]
) <tab:rq-renumbering>

Three questions from the original planning notes were dropped or deferred. The original RQ2 (parameter-count sweep) was subsumed by RQ2 and RQ3 in combination, which vary depth and ansatz width independently along their respective primary axes. The original RQ5 (theoretical-ratio plot) was subsumed by the parameter-counting argument in @sec:report-theory-q2, which is self-contained. The original RQ6 (stratified error analysis) was deferred, with its motivation partially absorbed by the hard-test framing of RQ2.

== Report Structure <sec:structure>

The report is organized in seven sections plus the front matter. Approximate page allocations are noted; the total target is 10 to 15 pages.


=== Section 1: Problem Statement <sec:report-problem>

*Approximately 0.5 page.* Defines the task: learning graph connectivity for $q$-node undirected graphs using a variational quantum circuit. States the comparison goal versus a classical polynomial baseline. Forward-references the theoretical framing.

=== Section 2: Theory <sec:report-theory>

*Approximately 3 to 4 pages.* Contains all theoretical derivations. Organized so that each subsection answers one well-posed question; the synthesis subsection at the end ties them together.

==== 2.1. Theory Question 1: Polynomial Degree in $M$ <sec:report-theory-q1>

#inline-note[
  Already drafted in #link("file://./theoretical.typ")[theoretical.typ]. No changes needed for content; only ensure notation matches @sec:notation.
]

==== 2.2. Theory Question 2: Parameter Counting <sec:report-theory-q2>

#inline-note[
  Already drafted. Add a forward-pointing sentence at the end of the "Conclusion on expressivity" subsection acknowledging that the bound is computed against $cal(P)_(k, n)$, and forwarding to @sec:report-derivation-binq2 for the refined picture on binary inputs.
]

==== 2.3. Theory Question 3: Permutation Equivariance <sec:report-theory-q3>

#inline-note[
  Already drafted. No changes anticipated.
]

==== 2.4. Encoding Degree in $A$ <sec:report-derivation-binq2>

The six-step derivation establishing that the circuit output has degree at most $binom(q, 2)$ in $A$ for binary inputs.

#inline-note[
  Already drafted in the #link("file://./rq4-excerpts.typ")[RQ4 excerpts document]. Move into Section 2 as 2.4. Renumber from the original §2.2 placement once the parent document is assembled.
]

==== 2.5. Conclusions <sec:report-theory-conclusions>

Ties the four preceding subsections into a single coherent picture.

Key content:

- The ambient space $cal(P)_(k, n)$ from §2.2 overcounts when restricted to binary inputs. The relevant ceiling on binary inputs is $cal(A)_q$, established in §2.4.
- Within that ceiling, the set of graph functions the model can represent grows with depth.
- The connectivity depth (the smallest depth at which the model can represent connectivity) organises the empirical program for RQ2. Ansatz-dependent, with empirical upper bounds from experiments.
- The representational-vs-optimization distinction (Framing Point 8).
- What the experiments will and will not measure (bounded-claims paragraph).

#inline-note[
  This subsection is the most important new writing in Section 2. It is what makes the report a coherent story rather than four separate theoretical results. Allocate roughly one page; do not let it grow.
]

=== Section 3: Setup <sec:report-setup>

*Approximately 2 pages.* All implementation choices and design fixed before experiments are described.

==== 3.1. Dataset and Data Generation <sec:report-dataset>

Enumeration of all $2^(binom(q, 2)) = 64$ labeled graphs on $q = 4$ nodes, partitioned into 11 isomorphism classes. Train/test split schemes. The hard test distribution used in RQ2.

#inline-note[
  Confirm `n4` special tests for RQ4 construction details before writing this section. Required: how the edge-count-matched distribution is generated.
]

==== 3.2. Circuit Architecture <sec:report-circuit>

Initial state $ket(+)^(times.o q)$, IsingZZ encoding layer $M(A)$, variational layer $W_j (theta_j)$, observable $expval(O) = (1/q) sum_i expval(sigma^z_i)$, affine head $hat(y) = a expval(O) + b$.

==== 3.3. Configurations <sec:report-configurations>

The three variational ansatzes ($R_x$, $R_x R_y$, $R_x R_y R_z$), the $gamma = 1$ versus trainable $gamma$ choice, and the affine scaling parameters $a$ and $b$.

==== 3.4. Loss and Training <sec:report-training>

MSE loss with affine rescaling, PyTorch automatic differentiation, gradient computation formulas for $theta_j$, $gamma_j$, $a$, $b$. Optimizer choice and hyperparameters.

#inline-note[
  Mostly already drafted. See #link("file://./training.typ")[training.typ]. Cross-reference the gradient computation subsection from @sec:notation when needed elsewhere in the report.
]

=== Section 4: Research Questions and Hypotheses <sec:report-rqs>

*Approximately 1 page.* Short, structured. Each RQ presented as a brief block: motivation, hypotheses with falsifiers, role in the project. No experimental design here; that belongs to Section 5.

#inline-note[
  Use the four-RQ structure from @sec:rqs. One paragraph per RQ. Falsifiers stated explicitly per the framing doc's §2.2 guideline.
]

=== Section 5: Experiments and Results <sec:report-experiments>

*Approximately 4 to 5 pages.* The bulk of the empirical content. One subsection per RQ, each following the four-step flow from `theory_experiment_framing.md` §2.3: state theoretical prediction, specialize to the experimental setup, present results, discuss agreement.

==== 5.1. RQ1: Training Stability <sec:report-rq1>

#inline-note[
  Allocate roughly 0.5 page. The result is calibration, not headline.
]

==== 5.2. RQ2: Depth Sweep <sec:report-rq2>

#inline-note[
  Allocate roughly 1.5 pages. Hard test distribution and the empirical bound on the connectivity depth are the headline results. Two plots expected: hard-test accuracy versus $L$, and seed variance versus $L$.
]

==== 5.3. RQ3: Ansatz and Encoding Strength <sec:report-rq3>

#inline-note[
  Allocate roughly 1 page. Two clean predictions ($R_z$ redundancy, $R_x$-only insufficiency) make this section tightly structured.
]

==== 5.4. RQ4: Classical Comparison <sec:report-rq4>

#inline-note[
  Already drafted in the #link("file://./rq4-excerpts.typ")[RQ4 excerpts document]. Move sections 5.4.1 through 5.4.3 into Section 5 as 5.4. Renumber and update cross-references.
]

#inline-note[
  Allocate roughly 1.5 pages. Sample efficiency and seed-variance comparison are the headlines.
]

=== Section 6: Discussion <sec:report-discussion>

*Approximately 1.5 to 2 pages.* Synthesizes the experimental findings against the framing in @sec:framing. Follows the four-part structure from `theory_experiment_framing.md` §3.4: which predictions held, empirical values for those that did, candidate explanations for those that did not, limitations.

Specific content:

- Empirical upper bound on the connectivity depth from RQ2.
- Empirical support for or against the $R_z$-commutation and $R_x$-only-insufficiency arguments from RQ3.
- Sample-efficiency and orbit-completion findings from RQ4 against the framing point on parameterization (Framing Point 9).
- Discussion of the representational-vs-optimization distinction (Framing Point 8) where it appears empirically. RQ2's high-variance regime at intermediate $L$ is the natural candidate.

=== Section 7: Summary <sec:report-summary>

*Approximately 0.5 page.* Three-paragraph close: what was established theoretically, what was found empirically, what remains open.

== Page Budget <sec:budget>

#figure(
  table(
    columns: 2,
    align: (left, right),
    table.header([*Section*], [*Pages*]),
    [1. Problem Statement], [0.5],
    [2. Theory], [3.5],
    [3. Setup], [2.0],
    [4. Research Questions], [1.0],
    [5. Experiments and Results], [4.5],
    [6. Discussion], [1.5],
    [7. Summary], [0.5],
    [Total], [13.5],
  ),
  caption: [Approximate page allocation for the report. Total target is 10 to 15 pages; current allocation is within range with margin for figures.]
)

#inline-note[
  Adjust allocations as drafts settle. The plot count in Section 5 will likely be the binding constraint on length; the framing doc §5 notes that large readable plots are higher-value than dense prose.
]

== Editorial Conventions <sec:conventions>

These conventions apply throughout the report. They follow the Typst guide and the framing document, condensed here for quick reference.

+ The basic guidelines of writing in Typst are in #link("file://./../docs/TYPST.md")[TYPST.md]. This file should always be consulted for formatting questions before making ad-hoc decisions.

+ Theoretical predictions are stated as qualitative shape claims, not quantitative predictions. Specific values are located by experiment.

+ There are two general styles of writing: narrative and technical. The narrative style is for framing, motivation, and discussion. The technical style is for formal statements, explaining mathematical content, modeling choices and experimental design. The two are explained in more detail in @sec:writing-styles.

+ Every hypothesis has a stated falsifier. Hypotheses that say only "there should be some effect" are reformulated to be falsifiable.

+ The four-step flow for experimental sections: state theoretical prediction, specialize, present result, discuss agreement.

+ The notation in @sec:notation is fixed for the whole report. Sections that need additional symbols define them locally and do not redefine these.

+ Cross-references are semantic (`@sec:foo`), not hardcoded section numbers. Forward references are acceptable when they make the narrative flow.

+ Editorial/factual uncertainty is marked with margin or inline notes with the `#inline-note[note content]` syntax, never quietly worked around.

+ The word "manifold" is avoided; "reachable set" is used instead. In general basic math terms are preferred over more technical ones when they are sufficient to express the idea.

+ The phrase "matched degree" is reserved for the project description's framing in RQ4 and is qualified each time, since the comparison is degenerate on binary inputs.

#inline-note[
  Add more conventions here as they come up during drafting. Examples: figure caption style, plot color convention for seed-variance ribbons, table style for hypothesis blocks.
]

== Two Writing Styles <sec:writing-styles>

=== Narrative style 

Narrative style is for framing, motivation, and discussion. It should flow well and be simple to read. It might be counterintuitive but we shouldn't try to put many complicated sentences and words in this style. The goal is to make the report as easy to read as possible, so the writing should be as simple as possible. Guidelines:

- Short sentences. One idea per sentence. Avoid conjunctions and clauses when possible.

- Don't make these sections too long. Each paragraph should be focused on a single idea. If a paragraph is getting long, ask yourself the question: "What is the one idea I'm trying to get across in this paragraph?".

- Use math symbols like $A$ together with the explaination of what they mean. For example "the adjacency matrix $A$ ...". Don't just say "the adjacency matrix" without the symbol, and don't just say "$A$" without the explaination. This helps the reader understand what the symbols mean referring to them over and over.

- Connect to the previously analysed ideas using the narrative style. Don't restate all the theory, only bring back the relevant technical parts like equations, definitions, etc. when they are needed to make the point.

=== Technical style

- Technical style is for formal statements, definitions.

- Avoid using terms that muddle up the math. For example, "the function space is a sub-manifold of the ambient space" is less clear than "the reachable set is a subset of the ambient space". Focus on clarity and precision and the very thing you are trying to say, not on using fancy technical terms.

- Similarly to narrative style: every equation, path of reasoning, definition should have one key idea. If you are deriving two things at once reconsider the structure.


=== Synthesis of styles

*Introducing a hard equation*: start by explaining the idea in the narrative style (you can give a small example), follow with the full definition as a full line math equation, and then explain the components of the equation in technical style. Finish with a narrative summary, you can specify the initial example using the formal definition.

*Presenting a result*: start with a brief reference back to the theoretical predictions, motivation. Continue with technically stating the results. Finish with a narrative discussion.


== How to write gradually

Don't write the final, full text at once. No text ever was created in just one sweep. Approach it like a project: first you ask what the project is about, then you plan the structure, then you write the key sections, and lastly you integrate and polish.

The same applies to writing a report. Here is a general algorithm that you *have* to follow:

+ First, write the outline and theoretical framing. Focus on the goal of the report: what was the problem we encountered, how did we solve it, what RQs did we design, and what results and conclusions resulted from them. This is partially done in the `docs/` directory and this document. Express pure ideas, make an inventory/toolbox out of them.

+ This is exactly the first few sections of the report. In @sec:notation we give the common symbolism/language of the report. In @sec:framing we give the toolbox of theoretical facts refered to over and over and derived in the project. In @sec:rqs we inventorize the four research questions - four integrated stories expressed by this report.

+ Then, for each section you create a *separate* Typst document. All of these documents are imported into the main report document, which includes the formatting, bibliography and other shared elements/front matter.

+ Each section document is written gradually. *Not* one section gets finalized at a time, but all of the sections grow together. Most importantly you should slowly build up. 

+ Start with the key sections: theory, research questions and experiments. Write the key ideas, key definitions, key results - each section should have one common goal, each paragraph should have a leading sentence. This is the skeleton and your mind map.

+ All of the editorial content should be includded as Typst comments, `drafting` package `inline-note` for bigger notes, `margin-note` for small notes. Don't be scared to leave this editorial content behind. If you don't want it present in the document - hide the editorial notes or use comments.

