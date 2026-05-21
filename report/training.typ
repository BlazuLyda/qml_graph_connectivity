#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *


#set text(
  font: "Libertinus Serif",
  size: 11pt,
)

#set heading(numbering: "1.1.a.")


= Training Setup

== Quantum Circuit Construction

We use one qubit per graph node, so a graph with $q$ nodes is encoded into a $q$-qubit circuit. The initial state is the uniform superposition

$
  ket(psi_0) = H^(times.o q) ket(0)^(times.o q) = ket(+)^(times.o q)
$

which is necessary because the encoding gates $e^(i theta sigma_z^i sigma_z^j)$ are diagonal in the computational basis and would leave $ket(0)$ unaffected.

The circuit consists of $L$ data-reuploading layers. Each layer applies the
encoding block $M$ followed by the variational block $W_j (theta_j)$:

$ 
  U(A, bold(theta)) = product_(j=1)^L W_j (bold(theta)_j) M(A).
$

=== Encoding block $M$

The Ising Hamiltonian $H_G = sum_((i,j) in cal(E)) sigma_i^z sigma_j^z$ is a sum of mutually commuting $Z Z$ terms, so $e^(i H_G)$ factorizes exactly as a product of two-qubit gates:

$
  M(A) = product_(A_(i,j) = 1) e^(i sigma_i^z sigma_j^z). 
$

In PennyLane this is one `qml.IsingZZ` gate per edge, with a fixed angle ($gamma = 1$) in the unparametrized version or a trainable $gamma_j$ shared across all edges of layer $j$ in the parametrized version. Research Question 3 #margin-note[add reference] addresses the differences in model performance between these variants.

=== Trainable block $W_j$

Three ansatzes are compared:

$ 
  W_j (bold(theta_j)) & = times.o.big_(i=1)^n R_x (theta_j^((1))) quad "(single-axis)",
  \
  W_j (bold(theta_j)) & = times.o.big_(i=1)^n R_x (theta_j^((1))) R_y (theta_j^((2))) quad "(two-axis)",
  \
  W_j (bold(theta_j)) & = times.o.big_(i=1)^n R_x (theta_j^((1))) R_y (theta_j^((2))) R_z (theta_j^((3))) quad "(three-axis)".
$

In all cases, the same parameter $bold(theta_j)$ is shared across all qubits within a layer $j$, which is what makes the circuit permutation-equivariant #margin-note[add ref] (cf.~Section~XX).

=== Observable

We measure the permutation-invariant average Z-observable

$ 
  expval(O) = 1/n sum_(i=1)^q expval(sigma_i^q) in [-1, 1]
$

which preserves the symmetry of the ansatz at the readout stage.

== Loss Function

We map the graph connectivity labels to $y in {-1, +1}$ (connected $= -1$, disconnected $= +1$) and use the mean squared error with rescaling:

$
  cal(L)(Theta, a, b) = 1/N sum_(k=1)^N (y_k - (a expval(O_(Theta, k)) + b))^2
$

where $expval(O_k)$ is the model output on the $k$-th training graph, $a, b in RR$ are trainable scalar parameters, and $Theta$ represents all circuit parameters. The scaling is motivated by: *(a)* raw model outputs are often compressed within a subinterval of $[-1, 1]$, and *(b)* scaling parameters match the constant term present in the classical model we compare to in Research Question 4 #margin-note[add ref].


=== Gradient Computation

This section describes how to compute gradients for the variational parameters of the circuit ($theta_j$ and $gamma_j$) as well as the scaling parameters of the observable ($a$ and $b$). These formulas are for mathematical reference only, because experimentally the gradients are handled by PyTorch automatic differentiation. If the optimization was to be performed on real quantum hardware, the gradients for the circuit parameters could be estimated using the parameter-shift rule.

For a single training graph let $expval(O_(Theta, k))$ be the expected value of the readout observable. The formula for the predicted label $hat(y)_k$ is:

$
  hat(y)_k = a expval(O_(Theta,k)) + b
$

and the loss for this graph is:

$
  cal(L)_k = (y_k - hat(y)_k)^2
$

Then the gradient of the $k$-th loss with respect to an arbitrary circuit parameter $theta in Theta$ is given by the chain rule:

$
  dv(cal(L)_k, theta) = 2 (hat(y)_k - y_k) dot a dot dv(expval(O_(Theta, k)), theta)
$

For parameters $a$ and $b$ the gradients are:

$
  dv(cal(L)_k, a) &= 2 (hat(y)_k - y_k) dot expval(O_(Theta, k)) \
  dv(cal(L)_k, b) &= 2 (hat(y)_k - y_k)
$

The total loss is the average of the losses across all training graphs, so the total gradient is the average of the gradients across all training graphs.


== Classical Model

We consider a graph connectivity problem with $q$ nodes. We define the classical model as a full degree $k = binom(q, 2)$ multivariate polynomial in the entries of the binary adjacency matrix $A in {0, 1}^(q times q)$. The entries of the polynomial are ...

// TODO: Describe how we model the polynomial in the code: src/classical.py

// Use Phi notation feature map Phi(A) and design matrix to express the polynomial as a linear model in the feature space. This is what we actually implement in code.

// Explain how we solve for the coefficients of the polynomial.



== Trained Models as Binary Classifiers

// I think this is enough to put here.

The accuracy is defined as the fraction of correctly classified graphs, where the predicted label is determined by the sign of the model output (connected if $hat(y) < 0$, disconnected if $hat(y) > 0$).

