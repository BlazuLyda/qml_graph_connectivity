#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *

// Main report file. Shared formatting and front matter live here.
// Section content is kept in separate files under report/ and is
// pulled in via #include below. The report_outline.typ document is
// the editorial scaffold for this file and is not included in the
// final compiled report.

#set page(
  margin: 2cm,
  footer: context align(center)[
    #text(size: 9pt, fill: luma(120))[
      #counter(page).display()
    ]
  ],
)

#set text(
  font: "Libertinus Serif",
  size: 11pt,
)

#set heading(numbering: "1.1.a.")

#show math.equation: it => {
  if it.has("label") {
    math.equation(block: true, numbering: "(1)", it)
  } else {
    it
  }
}

#show ref: it => {
  let el = it.element
  if el != none and el.func() == math.equation {
    link(el.location(), numbering(
      "(1)",
      counter(math.equation).at(el.location()).at(0) + 1
    ))
  } else {
    it
  }
}

#align(center)[
  #text(size: 18pt, weight: "bold")[Learning Graph Connectivity with a Permutation-Equivariant Variational Quantum Circuit]

  #v(0.4em)

  #text(size: 11pt)[Błażej Łytkowski]

  #v(0.2em)

  #text(size: 10pt, style: "italic")[Applied Quantum Algorithms Mini-Project 2026]

  #v(0.3em)

  #text(size: 10pt)[Source code: #link("https://github.com/BlazuLyda/qml_graph_connectivity")]
]

#v(1em)

// ---------------------------------------------------------------------
// Section 1: Problem Statement
// ---------------------------------------------------------------------
#include "01_problem_statement.typ"


// ---------------------------------------------------------------------
// Section 2: Theory
// ---------------------------------------------------------------------
#include "02_theory.typ"

#pagebreak()

// ---------------------------------------------------------------------
// Section 3: Setup
// ---------------------------------------------------------------------
#include "03_setup.typ"

#pagebreak()

// ---------------------------------------------------------------------
// Section 4: Research Questions and Hypotheses
// ---------------------------------------------------------------------
#include "04_research_questions.typ"

// ---------------------------------------------------------------------
// Section 5: Experiments and Results
// ---------------------------------------------------------------------
#include "05_experiments.typ"

#pagebreak()

// ---------------------------------------------------------------------
// Section 6: Discussion
// ---------------------------------------------------------------------
#include "06_discussion.typ"

// ---------------------------------------------------------------------
// Section 7: Summary
// ---------------------------------------------------------------------
#include "07_summary.typ"


#bibliography("references.bib")
