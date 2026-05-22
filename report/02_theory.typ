#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *
#import "notes.typ": note, side-note

= Theory <sec:report-theory>

This chapter develops the theoretical toolbox the rest of the report uses. The first three subsections cover the project description's three theory questions. The fourth subsection refines the polynomial-form result of theory question 1. The chapter closes with a short synthesis that combines all four into the qualitative conclusions used in @sec:report-experiments and @sec:report-discussion.

// Notation used throughout: q for qubits, d = 2^q for Hilbert space dim,
// L for circuit depth, k = L for the degree of the polynomial in M
// (the two are tied by Theory Question 1). We never separate k from L
// in the prose; they refer to the same quantity.

== Theory Question 1: Polynomial Degree in $M$ <sec:report-theory-q1>

The reuploading construction @perez2020data composes $L$ copies of the data-encoding unitary $M$ with $L$ variational unitaries $W_1, dots, W_L$. The circuit output is the expectation of an observable in the state produced by this composition. We show that this output, viewed as a function of $M$, is a multivariate polynomial of degree $k = L$ in the entries of $M$.

We write the identity matrix on the $d$-dimensional Hilbert space as

$
  bb(1) = sum_(i=0)^(d-1) ketbra(i)
$

with $d = 2^q$. Let $h_k (M)$ denote the circuit output as a function of $M$. The strategy is to write it in the form

$
  h_k (M) = sum_(bold(i)) alpha_(bold(i)) m_(i_1) m_(i_2) dots m_(i_k)
$

where each $i_j in {0, dots, d-1} times {0, dots, d-1}$ is a multi-index selecting an entry of $M$, $bold(i) = (i_1, dots, i_k)$ collects these multi-indices, and the coefficients $alpha_(bold(i))$ depend on the $W_j$ but not on $M$. Each summation term is a product of at most $k$ entries of $M$.

*Derivation.* Surround each $M$ in the expression for $h_k (M)$ with identity matrices:

$
  h_k (M) &= braket(0, W_1 M W_2 M dots W_k M, 0)
  \
  &= braket(0, W_1 underbracket(bb(1) M bb(1)) W_2 underbracket(bb(1) M bb(1)) dots W_k underbracket(bb(1) M bb(1)), 0)
$

Expanding one $bb(1) M bb(1)$ factor:

$
  bb(1) M bb(1)
  &= (sum_(l=0)^(d-1) ketbra(l)) M (sum_(r=0)^(d-1) ketbra(r))
  \
  &= sum_(l=0)^(d-1) sum_(r=0)^(d-1) M_(l, r) ketbra(l, r)
$

Collecting $(l, r)$ into a single multi-index $i$ gives $bb(1) M bb(1) = sum_i m_i S(i)$, where $S(i) = ketbra(l, r)$ is a fixed computational-basis operator and $m_i = M_(l, r)$ is a single entry of $M$. Each factor is linear in $M$. Substituting all $k$ factors back into the expression for $h_k$ produces

$
  h_k (M) = sum_(i_1) sum_(i_2) dots sum_(i_k) alpha_(bold(i)) med m_(i_1) m_(i_2) dots m_(i_k)
$ <eq:hk-polynomial>

with the coefficients

$
  alpha_(bold(i)) = braket(0, W_1 S(i_1) W_2 S(i_2) dots W_k S(i_k), 0)
$

independent of $M$. For each fixed $bold(i)$ the coefficient $alpha_(bold(i))$ is a product of $k$ entries from $W_1, dots, W_k$. The expression @eq:hk-polynomial is therefore a multivariate polynomial of degree at most $k$ in the entries of $M$.

== Theory Question 2: Parameter Counting <sec:report-theory-q2>

The previous subsection bounds $h_k (M)$ by a polynomial of degree $k$ in the entries of $M$. The natural follow-up question is how far inside that polynomial space the model can actually reach. We compare two counts: the number of trainable parameters of the model, and the dimension of the ambient polynomial space.

Both $M$ and the variational matrices $W_j$ are unitary, so each lives in the unitary group $U(d)$. $U(d)$ has dimension $d^2$: an arbitrary $d times d$ complex matrix has $2 d^2$ real entries, and the unitarity condition $W^dagger W = bb(1)$ imposes $d^2$ independent real constraints, leaving $d^2$ real degrees of freedom. Each $W_j$ therefore contributes at most $d^2$ real parameters, and with $k$ independent layers the ideal model has $d^2 dot k$ trainable real parameters. The experimental ansatz restricts each $W_j$ to a tensor product of single-qubit rotations with shared parameters across qubits, so its trainable count is far below this bound. The bound on the ideal model is therefore a very loose upper bound on the experimental setting.

For the ambient polynomial space, $M$ as a unitary matrix also has $d^2$ real degrees of freedom. The space $cal(P)_(k, d^2)$ of polynomials of total degree $k$ in $d^2$ real variables has dimension

$
  dim cal(P)_(k, d^2) = binom(d^2 + k - 1, k)
$

by the stars-and-bars argument. Restricting the polynomial domain from $bb(R)^(d^2)$ to the unitary $U(d)$ can only make the function space smaller, so this expression is an upper bound on the dimension of polynomial functions of degree $k$ that the circuit can ever realise.

=== Conclusion on expressivity

For the ideal model to span the full ambient space $cal(P)_(k, d^2)$, the parameter count must match or exceed the monomial count:

$
  d^2 dot k gt.eq binom(d^2 + k - 1, k)
$

In the practically relevant regime $d gt.double k$, the ratio of monomials to parameters approaches $d^(2(k-1)) slash (k dot k!)$ and grows by a factor of approximately $d^2 slash k$ for each additional layer. Adding reuploading layers makes the underdetermination worse, not better. This motivates choosing $k$ as small as possible while still capturing the target's effective degree.

The bound above is computed against the ambient space $cal(P)_(k, d^2)$, which treats $M$ as an arbitrary unitary. On the binary adjacency matrix that actually defines $M$, the relevant function family is much smaller. The next subsection reduces the degree ceiling from $k$ in $M$ to $binom(q, 2)$ in $A$.

== Theory Question 3: Permutation Equivariance <sec:report-theory-q3>

We follow @mernyei2022equivariant for the definition. A permutation-equivariant ansatz is a parameterised family of functions $C_theta (A)$ on adjacency matrices $A$, producing a unitary, satisfying the following condition.

Let $A$ have size $q times q$ and let $P$ be a permutation matrix of the same size. Then $P A P^T$ is the corresponding image of $A$ under that permutation. Let $tilde(P)$ be the permutation acting on the qubit register. The equivariance condition asks that for every permutation and every parameter setting,

$
  underbrace(tilde(P) C_theta (A) tilde(P)^dagger, "Permuted unitary") =
  C_theta underbrace((P A P^T), "Permuted \n adjacency \n matrix")
$

A unitary $C_theta (A)$ satisfying this condition is called an _equivariant quantum graph circuit_ (EQGC). Parameterising the full class of EQGCs is hard; @mernyei2022equivariant introduce a tractable subclass called _equivariantly diagonalisable unitary quantum graph circuits_ (EDU-QGCs), whose elements are compositions of node and edge layers. For a graph with vertex set $cal(V)$ and edge set $cal(E)$,

$
  L_"node" &= V^(times.o cal(V))
  \
  L_"edge" &= product_((j, k) in cal(E)) U_(j, k)
$

where $V$ is a single-qubit unitary applied identically to every qubit, and $U_(j, k)$ is an _equivariantly diagonalisable unitary_ (EDU) acting on qubits $j$ and $k$. An EDU is a two-qubit unitary of the form $U = (W times.o W) D (W^dagger times.o W^dagger)$ for a single-qubit change-of-basis $W$ and a two-qubit diagonal unitary $D$.

=== Equivariance of the ansatzes used in this project <sec:report-theory-q3-ansatz>

The variational layers $W_j (bold(theta)_j)$ in our experiments are tensor products of identical single-qubit rotations with shared parameters across qubits:

$
  W_j (bold(theta)_j) = R^(times.o q) (bold(theta)_j)
$

where $R (bold(theta)_j)$ is one of $R_x (theta_j^((1)))$, $R_x (theta_j^((1))) R_y (theta_j^((2)))$, or $R_x (theta_j^((1))) R_y (theta_j^((2))) R_z (theta_j^((3)))$. Each of these is an instance of the EDU-QGC node-layer construction above with $V = R$ and contributes no edge-dependent term.

The encoding layer $M(A) = exp(i sum_(a < b) A_(a b) sigma^z_a sigma^z_b)$ factorises as $product_((a, b) in cal(E)) exp(i sigma^z_a sigma^z_b)$, a product over edges of identical two-qubit unitaries. Each factor is an EDU with $W = bb(1)$ and $D = exp(i sigma^z_a sigma^z_b)$, so the encoding layer is an EDU-QGC edge layer.

The composition of node and edge layers is again equivariant, so each of the three ansatzes ($R_x$, $R_x R_y$, $R_x R_y R_z$) constructs an equivariant circuit. 

== Encoding Degree in $A$ <sec:report-derivation-binq2>

Theory Question 1 bounds the circuit output by a polynomial of degree $k = L$ in the $d^2$ entries of $M$. A literal classical baseline of this form (free coefficients on every monomial in $M$) has $binom(d^2 + k - 1, k)$ parameters; for $q = 4$ this exceeds $3 dot 10^4$ already at $k = 2$. The literal comparison is infeasible. Re-expressing $h_k$ as a polynomial in the adjacency matrix $A$, rather than in $M$, replaces $d^2 = 16$ variables with $binom(q, 2) = 6$ binary variables and gives the experimentally meaningful expressivity bound used in RQ4.

We work with binary adjacency matrix $A in {0, 1}^(q times q)$. The derivation below uses the identity $A_(a b)^2 = A_(a b)$ wherever it simplifies expressions in $A$.

*Step 1.* The Ising Hamiltonian $H_G = sum_(a < b) A_(a b) sigma^z_a sigma^z_b$ is a sum of diagonal operators, so $H_G$ is diagonal and $M(A) = exp(i H_G)$ is diagonal in the computational basis.

*Step 2.* All summands in $H_G$ commute, so the exponential factorises across edges. Acting on a basis state $ket(z)$ with $z in {+1, -1}^q$, the operator $sigma^z_a sigma^z_b$ has eigenvalue $z_a z_b$. The $(z, z)$ diagonal entry is

$
  M(A)_(z z) = product_(a < b) exp(i A_(a b) z_a z_b)
$

*Step 3.* For $A_(a b) in {0, 1}$ the following identity holds exactly:

$
  exp(i A_(a b) z_a z_b) = 1 + A_(a b) (exp(i z_a z_b) - 1)
$

Writing $c_(a b)^((z)) = exp(i z_a z_b) - 1$ gives

$
  M(A)_(z z) = product_(a < b) [1 + c_(a b)^((z)) A_(a b)]
$

*Step 4.* Expanding the product over all $binom(q, 2)$ edge slots yields

$
  M(A)_(z z) = sum_(S) underbrace((product_((a, b) in S) c_(a b)^((z))), "coefficient") underbrace(product_((a, b) in S) A_(a b), "monomial")
$

where $S$ ranges over subsets of the $binom(q, 2)$ edge pairs. Each monomial is a product of distinct $A_(a b)$ variables, so $M(A)_(z z)$ is a multivariate polynomial in $A$ of degree at most $binom(q, 2)$.

*Step 5.* By Theory Question 1, $h_k (M)$ is a polynomial in the entries of $M$ of degree $k$. Only the diagonal entries of $M$ are nonzero (Step 1), and each such entry is itself a multivariate polynomial in $A$ of degree at most $binom(q, 2)$ (Step 4). The product of $k$ such factors expands into terms in which some $A_(a b)$ may appear repeatedly; applying $A_(a b)^2 = A_(a b)$ collapses each repeated variable, leaving a monomial whose degree equals the number of distinct edge variables it contains. The degree of $h_k (M(A))$ in $A$ is therefore at most $binom(q, 2)$, independent of $k$.

@tab:encoding-degree-summary summarises the relevant dimensions at $q = 4$, the size used in the classical-comparison experiments of RQ4.

#figure(
  table(
    columns: 2,
    align: (left, left),
    table.header([*Quantity*], [*Value at $q = 4$*]),
    [Independent variables in $A$ (binary)], [$binom(q, 2) = 6$],
    [Independent real DOF of $M$ (unitary)], [$d^2 = 4^q = 256$],
    [Polynomial degree of $h_k$ in $A$], [at most $binom(q, 2) = 6$],
    [Polynomial degree of $h_k$ in $M$], [$k = L$],
    [Monomials in $cal(P)_(k, d^2)$ at $k = 2$], [$binom(d^2 + k - 1, k) = 32,896$],
  ),
  caption: [Dimensionality comparison for the circuit output $h_k (M(A))$ viewed as a polynomial in the unitary $M$ versus the binary adjacency matrix $A$, at $q = 4$. Restricting the input from an arbitrary $d times d$ unitary to a binary adjacency matrix collapses the ambient space from tens of thousands of monomials down to a function family on six binary parameters.]
) <tab:encoding-degree-summary>

== Conclusions <sec:report-theory-conclusions>

The four preceding subsections describe the same model from different angles. We pull them together into three qualitative statements that the experimental section relies on.

*A finite ceiling on what the model can compute.* The polynomial expression from @sec:report-theory-q1 has a lot of freedom in parameters. A degree-$L$ polynomial in the entries of $M$ allows for many coefficient choices. On binary adjacency matrix inputs the ceiling gets much smaller. By @sec:report-derivation-binq2 the circuit output depends on only $binom(q, 2)$ independent edge variables and contains no monomial of higher degree than $binom(q, 2)$ in those variables. Every graph function the model can produce, at any depth and any setting of the variational parameters, lives in the same finite family. Adding depth doesn't overcome this ceiling.

*Depth controls how much of that ceiling is actually reached.* Within the binary-input ceiling the set of functions the model can represent grows with depth. Some functions, including graph connectivity, are not in this set at very small depth and only become representable once the depth is large enough. We refer to this informally as the _connectivity depth_: the smallest depth at which graph connectivity becomes representable by the model. The connectivity depth depends on the choice of ansatz and has no closed-form expression. RQ2 (@sec:report-rq2) measures upper bounds on it for $q = 6$.

*Representable is not the same as trainable.* Knowing that a function can in principle be expressed by the model does not guarantee that gradient descent will find the parameters that produce it. High accuracy at depth $L$ tells us only that the function is reachable at that depth in practice. Failure at depth $L$ can mean either that it is not yet representable or that the optimiser missed it. The report keeps these two cases separate, and reports experimental connectivity depths as upper bounds on the true connectivity depth.
