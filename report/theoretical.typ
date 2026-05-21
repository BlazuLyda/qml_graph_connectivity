#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *

#set page(margin: 2cm)

#set text(
  font: "Libertinus Serif",
  size: 11pt,
)

#show math.equation:it => {
  if it.has("label") {
    // Don't forget to change your numbering style in `numbering`
    // to the one you actually want to use.
    math.equation(block: true, numbering: "(1)", it)
  } else {
    it
  }
}

#show ref: it => {
  let el = it.element
  if el != none and el.func() == math.equation {
    link(el.location(), numbering(
      // don't forget to change the numbering according to the one
      // you are actually using (e.g. section numbering)
      "(1)",
      counter(math.equation).at(el.location()).at(0) + 1
    ))
  } else {
    it
  }
}

== Theoretical question 1

We write identity matrix for an $N times N$ matrix as:
$
  bb(1) = sum_(i=0)^(N-1) ketbra(i)
$

We will show that $h_k (M)$ is $k$-th degree multivariate polynomial of the elements of $M$. The idea is to write $h_k (M)$ in the form:
$
  sum_(bold(i)) alpha_(bold(i)) m_(i_1) m_(i_2) dots m_(i_k)
$
where $i_j in bb(Z)_N times bb(Z)_N$ are multi-indices selecting entries of $N times N$ matrices, and $bold(i) = vecrow(i_1, i_2, dots, i_k)$ is a vector collecting the multi-indices. Each summation term is at max of degree $k$ in terms of a single entry of $M$. The constants $alpha_(bold(i))$ are coefficients of the polynomial, which are independent of $M$.

*Derivation:*

Let's surround each $M$ in the expression of $h_k (M)$ with identity matrices.

$
  h_k (M) &= braket(0, W_1 M W_2 M dots W_k M ,0)
  \
  &= braket(0, W_1 underbracket(bb(1) M bb(1)) W_2 underbracket(bb(1) M bb(1)) dots  W_k underbracket(bb(1) M bb(1)) ,0)
$

Let's explore what these $bb(1) M bb(1)$ terms expand to. We have:

$
  bb(1) M bb(1) &= (sum_(l=0)^(N-1) ketbra(l)) M (sum_(r=0)^(N-1) ketbra(r))
  \
  &= sum_(l=0)^(N-1) sum_(r=0)^(N-1) M_(l, r) ketbra(l, r)
$

The two indices $l$ and $r$ can be collected into a single multi-index. So we can write:

$
  bb(1) M bb(1) = sum_(i) m_i S(i)
$

where $S(i)$ is a ketbra operator in the computational basis. Crucially this expression has only linear entries of $M$. Now, let's substitute this back into the expression of $h_k (M)$:

$
  h_k (M) &= sum_(i_1) sum_(i_2) dots sum_(i_k) alpha_(bold(i)) med m_(i_1) m_(i_2) dots thin m_(i_k) 
$ <function-family>

where $i_1, dots, i_k$ are multi-indices and $alpha_(bold(i))$ are defined as:

$
  alpha_(bold(i)) = braket(0, W_1 S(i_1) W_2 S(i_2) dots W_k S(i_k), 0)
$

For each fixed $bold(i)$ the term $alpha_(bold(i))$ is either zero or consists of a product of $k$ entries of $W_1, W_2, dots, W_k$. Hence, although not fully correct, because the indices o


#pagebreak()

== Theoretical question 2

The unitary group $U(N)$ has dimension $N^2 = n$, so each $W_j$ contributes $n$ real parameters. With $k$ independent matrices $W_1, dots, W_k$, the model has a total of $n dot k$ trainable real parameters.

Let's now describe the function family composed of multivariate polynomials of total degree exactly $k$ in the $n$ entries of $M$ with arbitrary complex coefficents. Any such polynomial can be written in the form:

$ 
  sum_(abs(bold(a)) = k) c_(bold(a)) m^(bold(a)), quad 
$
  
where $abs(bold(a)) = sum_(i=0)^(n-1) a_i$, $c_bold(a) in bb(C)$, and $m^bold(a) = product_(i = 0)^(n-1) m_i^(a_i)$. We call the set of all such functions the target space $cal(P)_(k,n)$. The learnable function family composed of the $h_k (M)$ polynomials is a subset of this target space, which we denote $cal(F)_Theta subset cal(P)_(k, n)$ with $Theta = (W_1, dots, W_k)$.


The dimension of $cal(P)_(k,n)$ over $bb(C)$ equals the number of distinct monomials, which in turn equals the number of decompositions of $k$ into $n$ non-negative integer parts. By the standard stars-and-bars argument:

$
  dim cal(P)_(k,n) = abs({ bold(a) in bb(N)^n | abs(bold(a)) = k }) = binom(n + k - 1, k)
$

Hence, to fit an arbitrary target function $f^* in cal(P)_(k,n)$, we would need to solve a system of $binom(n + k - 1, k)$ equations, one for each monomial coefficient, using the $n dot k$ parameters of $Theta$.


=== Conclusion on expressivity

For the model to be maximally expressive $cal(F)_Theta = cal(P)_(k, n)$, we would need at least as many parameters as equations:

$
  n dot k >= binom(n + k - 1, k)  
$

However, we will now show that the number of parameters is far smaller than the number of equations in practically relevant regimes, which makes the model far from maximally expressive.

The integer $n$ is the size of matrix $M$, so for $q$ qubits we have $n = 4^q$. $k$ on the other hand is the number of reuploading layers, which scales linearly with the circuit depth determined by the hardware. The relevant regime is therefore large $n$ and small $k$. 

In this regime $binom(n + k - 1, k) approx n^k / k!$ and the ratio of equations to parameters is approximately $n^(k-1) / (k dot k!)$. For a fixed problem size $n$, thir ratio increases by a factor of approximately $n slash k$ for each additional layer. Hence, in the regime $n >> k$, adding reuploading layers makes the underdetermination worse.

This guides us to choose the number of reuploading layers $k$ as small as possible while still capturing the embedded polynomial degree of the target function. The discussion on what this degree is for the problem of learning graph connectivity is in the main text.

#inline-note[add a forward-pointing paragraph at the end of the "Conclusion on expressivity" subsection that acknowledges the bound is computed against an ambient space, and forwards to §2.2 for the refined picture on binary inputs]


#pagebreak()

== Theoretical question 3

The following definition comes from *ref*. A permutation equivariant ansatz is a parameterized family of functions $C_theta (A)$ over adjacency matrices $A$, producing a unitary, which satisfies the following equivariance condition.

Let $A$ be of size $k times k$ and let $P$ be a permutation matrix of the same size. Then $P A P^dagger$ is a permuted image of $A$. Let $tilde(P)$ be another matrix describing the same permutation but in the space of the output of $C_theta$. Then, the equivariance condition says that for any permutation and for all $theta$ we have:

$
  underbrace(tilde(P) C_theta (A) tilde(P)^dagger, "Permuted unitary") = C_theta underbrace((P A P^dagger), "Permuted \n adjacency \n matrix")
$

We call the unitary $C_theta (A)$ an _equivariant quantum graph circuit_ (EQGC) [ref]. It is hard to parameterize the set of all EQGCs, but we perameterize a class called _equivariantly diagonalizable unitary quantum graph circuits_ (EDU-QGCs). An EDU-QGC unitary is a composition of node layers and edge layers which for a graph $(cal(V), cal(E))$ are given by:

$
  L_"node" &= V^(times.o cal(V)) 
  \
  L_"edge" &= product_((j, k) in cal(E)) U_(j, k)
$

where $V$ is a single qubit unitary and $U_(j, k)$ is an _equivariantly diagonalizable unitary_ (EDU) acting on qubits $j$ and $k$. An EDU is a two-qubit unitary which can be written as:

$
  U = (W times.o W) D (W^dagger times.o W^dagger)
$

where $W$ is a change-of-basis single qubit unitary and $D$ is two-qubit diagonal unitary.
