#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *
#import "notes.typ": note, side-note

= Discussion <sec:report-discussion>

This chapter presents the project's two takeaways: what the positive experimental results tell us, and what the negative results and unfinished experiments leave open.

== What the Positive Results Tell Us <sec:report-discussion-positive>

The key result is the connectivity depth upper bound from RQ2 (@sec:report-rq2). At $L = 12$ the model reaches hard-test accuracy near $0.94$ with low seed variance, providing the empirical upper bound on the connectivity depth promised by @sec:report-theory-conclusions. The model is therefore capable of representing graph connectivity for $q = 6$ given enough depth, and the bound is reliable enough across initialisations to serve as the operating depth for RQ3 and RQ4.

The methodological observation alongside this result is that the bound only became visible because of the hard test distribution. Every depth in the sweep scored above $0.90$ on the uniform-$p$ test set. A reader looking only at uniform-test accuracy would conclude that even $L = 1$ models solve the task. The hard distribution, built to match edge-count marginals across classes, is what exposed the depth threshold. This matters as a general lesson about test-distribution design.

RQ3's $R_z$-redundancy hypothesis came out as predicted. At the clean cell ($L = 12$, `VARIED`) `TWO_AXIS` and `THREE_AXIS` are indistinguishable within seed noise, despite the third axis adding 50% more variational parameters per layer (@tab:param-counts). This is consistent with the commutation reading of the diagonal IsingZZ encoding from @sec:report-rq3-motivation. The strict commutation argument is partial — it does not fully reduce $R_x R_y R_z$ to $R_x R_y$ — so the empirical observation is stronger than the argument alone can prove.

RQ4's sample-efficiency hypothesis is supported at $q = 4$. The quantum model dominates the classical baseline at every training-set size in the sweep, with the gap widening at the small-$N$ end. This is consistent with the inductive-bias framing of @sec:report-rq4-motivation: permutation invariance and edge symmetry rule out non-invariant features the classical baseline can overfit to. The conclusion is limited to $q = 4$, the $q = 6$ cell belongs in @sec:report-discussion-negative.

== Negative Results and Limitations <sec:report-discussion-negative>

The naive monotone-width hypothesis of RQ3 was falsified asymmetrically. The empirical ordering is `ONE_AXIS` $lt.double$ `TWO_AXIS` $approx$ `THREE_AXIS`: the gap between `ONE_AXIS` and `TWO_AXIS` is much larger than the parameter count alone would suggest, while the gap between `TWO_AXIS` and `THREE_AXIS` is much smaller. The experiment informed structural analysis we offered for `ONE_AXIS` (phase-only contribution that the $sigma^z$ measurement cannot detect) was not directly tested by an experiment. It is the simplest reading of the empirical asymmetry, not a confirmed mechanism.

RQ2's transition regime ($L in {4, 6, 8}$) showed individual seeds spanning hard-test accuracy from $0.40$ to $0.97$ at the same depth. This is not measurement noise but a real phenomenon: the model is sometimes capable of representing connectivity at these depths, but the optimiser does not reliably find parameters that do so. This is the representation-versus-trainability distinction from @sec:report-theory-conclusions made empirically visible, and means the depth threshold has a width rather than a sharp boundary, at least for the optimiser used here.

RQ4's $q = 6$ cell was not completed. The key classical-versus-quantum comparison the project description asks for therefore sits only on the $q = 4$ result. Two constraints drove this. First, the computational cost: each $L = 12$ quantum run at $q = 6$ took several hours per seed on a single core, and the second-run RQ2 experiment alone took roughly a day on a 20-core machine. Second, the project timeline: 5 to 6 weeks to read the source paper, build the codebase, generate the datasets, and run all experiments.

Other limits the reader should keep in mind. The expressivity bounds in @sec:report-theory-q2 are computed against an arbitrary unitary $M$ and arbitrary $W_j$, while the experimental ansatz uses a specific $M$ and a strongly restricted $W_j$ with shared parameters across qubits, so the bounds are loose relative to what the actual model reaches. The connectivity-depth bound is optimiser-dependent: failure at depth $L$ means the optimiser used here did not reliably find connectivity, not that no parameterisation realises it. The task is one specific function and the conclusions do not directly transfer to other graph invariants. Finally, the report does not include a per-graph error analysis of which graphs the trained models misclassify. This is the most natural next step for understanding what the VQC has actually learned and would clarify whether the $L = 12$ model is solving connectivity exactly or only approximating it well on the hard-test distribution.
