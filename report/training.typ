#import "@preview/physica:0.9.8": *

#set page(margin: 2cm)

#set text(
  font: "Libertinus Serif",
  size: 11pt,
)

#set heading(numbering: "1.1.a.")


= Training Setup

== Quantum Circuit Construction

We use one qubit per graph node, so a graph on $n$ vertices is encoded into an $n$-qubit register. The initial state is the uniform superposition

$
  ket(psi_0) = H^(times.o n) ket(0)^(times.o n) = ket(+)^(times.o n)
$

which is necessary because the encoding gates $e^(i theta sigma_z^i sigma_z^j)$ are diagonal in the computational basis and would leave $ket(0)$ unaffected.

The circuit consists of $L$ data-reuploading layers. Each layer applies the
encoding block $M$ followed by the variational block $W_j (theta_j)$:

$ 
  U(A, theta) = product_(j=1)^L W_j (theta_j) M(A).
$

=== Encoding block $M$

The Ising Hamiltonian $H_G = sum_((i,j) in E) sigma_z^i sigma_z^j$ is a sum of mutually commuting $Z Z$ terms, so $e^(i H_G)$ factorizes exactly as a product of two-qubit gates:

$
  M(A) = product_(A_(i,j) = 1) e^(i sigma_z^i sigma_z^j). 
$

In PennyLane this is one `qml.IsingZZ` gate per edge, with a fixed angle in the unparametrized version (Section~XX) or a trainable $gamma_j$ shared across all edges of layer $j$ in the parametrized version (Section~XX).

=== Trainable block $W_j$

Two ansatzes are compared:

$ 
  W_j (theta_j) = times.o.big_(i=1)^n R_x (theta_j) quad "(single-axis)",
$

$ 
  W_j (theta_j^((1)), theta_j^((2))) = times.o.big_(i=1)^n R_x (theta_j^((1))) R_y (theta_j^((2))) quad "(two-axis)".
$

In both cases, the same parameter is shared across all qubits within a layer, which is what makes the circuit permutation-equivariant (cf.~Section~XX).

=== Observable

We measure the permutation-invariant average Z-observable

$ 
  expval(O) = 1/n sum_(i=1)^n expval(sigma_z^i) in [-1, 1]
$

which preserves the symmetry of the ansatz at the readout stage.

== Loss Function

We map the graph connectivity labels to $y in {-1, +1}$ (connected $= -1$, disconnected $= +1$) and use the mean squared error with rescaling:

$
  cal(L)(Theta, a, b) = 1/N sum_(k=1)^N (y_k - (a expval(O_k) + b))^2
$

where $expval(O_k)$ is the model output on the $k$-th training graph, $a, b in RR$ are trainable scalar parameters, and $Theta$ represents all quantum parameters. The scaling is motivated by the fact that raw model outputs are often compressed within a subinterval of $[-1, 1]$.


=== Gradient Computation

This section describes how are the gradients computed for the variational parameters of the circuit ($theta_j$ and $gamma_j$) as well as the scaling parameters of the loss function ($a$ and $b$). These formulas are for mathematical reference only, because in the actual implementation the gradients are handled by PyTorch automatic differentiation. If the optimization was to be performed on real quantum hardware, the gradients for the circuit parameters would be estimated using the parameter-shift rule, while the gradients for $a$ and $b$ would still be computed classically.

For a single training graph let $expval(O_k)$ be the expected value of the readout observable. The formula for the predicted label $hat(y)_k$ is:

$
  hat(y)_k = a expval(O_k) + b
$

and the loss for this graph is:

$
  cal(L)_k = (y_k - hat(y)_k)^2
$

Then the gradient of the $k$-th loss with respect to an arbitrary circuit parameter $theta$ is given by the chain rule:

$
  dv(cal(L)_k, theta) = 2 (hat(y)_k - y_k) dot a dot dv(expval(O_k), theta)
$

For parameters $a$ and $b$ the gradients are:

$
  dv(cal(L)_k, a) &= 2 (hat(y)_k - y_k) dot expval(O_k) \
  dv(cal(L)_k, b) &= 2 (hat(y)_k - y_k)
$

The total loss is the average of the losses across all training graphs, so the total gradient is the average of the gradients across all training graphs.


== Results

The accuracy is defined as the fraction of correctly classified graphs, where the predicted label is determined by the sign of the model output (connected if $hat(y) < 0$, disconnected if $hat(y) > 0$). 
