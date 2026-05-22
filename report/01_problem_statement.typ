#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *
#import "notes.typ": note, side-note

= Problem Statement <sec:report-problem>

This project trains a variational quantum circuit to classify graph connectivity: given the edge set of an undirected graph on $q$ nodes, decide whether the graph is connected or disconnected. Connectivity is invariant under relabelling of the nodes, so any sensible classifier should produce the same answer regardless of node ordering. This makes the task a clean test problem for quantum models with built-in permutation symmetry, and it admits a natural classical baseline — a polynomial in the entries of the adjacency matrix — for direct comparison.

The model is a data-reuploading variational quantum circuit with $L$ alternating layers. Each layer applies an Ising-type encoding $M(A) = exp(i sum_(a < b) A_(a b) sigma^z_a sigma^z_b)$ built from the binary adjacency matrix $A$, followed by a variational block that tensors a single-qubit rotation identically across all qubits. The readout is the permutation-invariant mean of single-qubit $Z$ expectations, scaled by an affine head, and trained against $plus.minus 1$ labels under mean squared error. Sharing the variational parameters across qubits is what makes the prediction permutation-equivariant by construction.

Three findings frame the rest of the report. The model has an empirical depth threshold for genuinely learning connectivity, but the threshold is invisible on the natural uniform-$p$ test distribution and only becomes visible once the model is evaluated on a hard distribution built to defeat the edge-count proxy. Adding a third rotation axis ($R_z$) to the variational layer produces no measurable accuracy gain despite increasing the per-layer parameter count by 50%, an outcome the diagonal structure of the encoding leads us to expect. And in the small-training-set regime at $q = 4$, the quantum model dominates a free-coefficient classical polynomial baseline at full expressive degree. @sec:report-theory through @sec:report-experiments develop these results; @sec:report-discussion reads off what they do and do not tell us.
