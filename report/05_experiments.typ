#import "@preview/physica:0.9.8": *
#import "@preview/drafting:0.2.2": *
#import "notes.typ": note, side-note

= Experiments and Results <sec:report-experiments>

Each research question from @sec:report-rqs is presented here in the same framework: state the theoretical prediction, specialise it to the experimental configuration, present the result, and discuss agreement with the prediction. Mean and standard deviation across seeds are reported. The directory names referenced under each experiment match the layout of `results/` and can be matched to the notebooks `src/experiments.ipynb` and `src/classical_comparison_exp.ipynb` using the renumbering in @tab:rq-renumbering.

== RQ1: Training Stability <sec:report-rq1>

*Prediction.* RQ1 has no sharp theoretical prediction; it is a calibration step. The qualitative expectation is that seed-to-seed variance under a fixed configuration is small enough that a modest seed budget will suffice for the rest of the project.

*Setup.* One configuration is fixed and 15 initialisation seeds are run on it. The configuration is $q = 6$, dataset `n6_uniform`, ansatz `TWO_AXIS`, encoding mode `VARIED`, depth $L = 8$, 200 epochs, learning rate $0.05$ with $beta_2 = 0.99$. Each model is evaluated on the 1000-graph held-out test split of `n6_uniform`. Source: `results/rq7_n6_uniform_l8_20260513_003438` (originally RQ7 in the notebook).

*Result.* Final test accuracy across the 15 seeds is $0.946 plus.minus 0.018$ (range $0.916$ to $0.978$).

*Discussion.* The between-seed standard deviation of approximately $0.018$ is comfortably below the smallest effect sizes reported/predicted by the other research questions. Moreover, a budget of 5 seeds is reasonable. RQ3 uses 8 seeds for the tighter comparison.

== RQ2: Depth Sweep <sec:report-rq2>

*Prediction.* From @sec:report-theory-conclusions: the connectivity depth exists, the function class the model can represent grows with depth, and below the connectivity depth the model fits whatever low-degree proxy the training distribution offers. The uniform-$p$ training distribution makes edge count strongly informative of the connectivity label, but the hard test distribution (@sec:report-dataset) is constructed to remove that label correlation by matching edge-count marginals across classes. The depth threshold should therefore appear sharply on the hard distribution, with hard-test accuracy low at small depth and high above the threshold.

*Setup.* Two experiments contribute. The initial depth sweep `results/rq1_depth_sweep_20260513_030311` (originally RQ1) trained on `n4_complete`, `n6_uniform`, and `n8_uniform` with 3 seeds, $L in {1, 2, 3, 4, 6, 8, 12}$, 200 epochs. The follow-up `results/rq1_n6_deep_20260515_024705` retrains the $n = 6$ cells with 5 seeds, 400 epochs, and a learning-rate schedule (one $0.1 times$ step at epoch 300, $beta_2 = 0.99$) to stabilise the late-training jaggedness observed in the first run, and adds an evaluation on `n6_hard_test`. The key numbers below come from this second improved experiment.

*Result.* Uniform-test accuracy on `n6_uniform` is high at every depth: $0.945 plus.minus 0.000$ at $L = 1$ up to $0.962 plus.minus 0.014$ at $L = 12$, never dropping below $0.90$. Hard-test accuracy tells a very different story (@tab:rq2-depth, @fig:rq2-hard).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (center, center, center, center, center),
    table.header(
      [$L$], [uniform mean $plus.minus$ SD], [hard mean $plus.minus$ SD], [hard min], [hard max],
    ),
    [1],  [$0.945 plus.minus 0.000$], [$0.432 plus.minus 0.000$], [$0.432$], [$0.432$],
    [2],  [$0.932 plus.minus 0.005$], [$0.424 plus.minus 0.010$], [$0.412$], [$0.432$],
    [3],  [$0.902 plus.minus 0.009$], [$0.388 plus.minus 0.040$], [$0.325$], [$0.435$],
    [4],  [$0.931 plus.minus 0.021$], [$0.619 plus.minus 0.261$], [$0.407$], [$0.920$],
    [6],  [$0.949 plus.minus 0.019$], [$0.552 plus.minus 0.232$], [$0.395$], [$0.963$],
    [8],  [$0.935 plus.minus 0.013$], [$0.729 plus.minus 0.274$], [$0.393$], [$0.970$],
    [12], [$0.962 plus.minus 0.014$], [$0.941 plus.minus 0.018$], [$0.922$], [$0.970$],
  ),
  caption: [Test accuracy versus depth on `n6_uniform` (uniform-$p$ test split) and `n6_hard_test`, across 5 initialisation seeds per depth. Uniform-test accuracy is uniformly high. Hard-test accuracy is below random for $L lt.eq 3$, transitional with high seed variance for $L in {4, 6, 8}$, and tightly clustered near $0.94$ at $L = 12$.]
) <tab:rq2-depth>

#figure(
  image("figures/rq1_deep_accuracy_hard_test.png", width: 80%),
  caption: [Hard-test accuracy on `n6_hard_test` as a function of depth $L$ on $q = 6$. Each point is the mean across 5 initialisation seeds, with a one-standard-deviation band. The low-depth regime ($L lt.eq 3$, below the random-guess line at $0.5$), the high-variance transition regime ($L in {4, 6, 8}$), and the tight high-accuracy regime ($L = 12$) are visible as three qualitatively distinct depth bands.]
) <fig:rq2-hard>

*Discussion.* We can distinguish three regimes.

The low-depth regime ($L in {1, 2, 3}$) sits at $0.39$-$0.43$ on the hard set, below the $0.5$ random-guess line. Seed variance is small and every seed converges to essentially the same outcome. The hard test distribution was constructed to be class-balanced and edge-count-matched, so a below-random score means the model's behaviour at low depth anti-aligns with the true label on this distribution. The model has not learned connectivity itself, only a low-degree proxy, not present in the hard distribution. The report does not directly test which specific proxy the model uses.

The transition regime ($L in {4, 6, 8}$) shows hard-test accuracy averaging $0.55$ to $0.73$ but with large seed dispersion (SD of $0.23$-$0.27$, with individual seeds spanning $0.40$ to $0.97$). The seed dispersion is interesting: some seeds at $L = 4$ already exceed $0.90$ on the hard set, while others remain near the low-depth value. This is the qualitative shape that @sec:report-theory-conclusions allows for, with the optimiser sometimes finding the genuine-connectivity area and sometimes settling on the proxy.

The true-connectivity regime ($L = 12$) reaches $0.941 plus.minus 0.018$ on the hard set, with all five seeds inside a $0.05$ band. The connectivity depth for $q = 6$ under this ansatz is therefore upper-bounded by 12. The lower bound is open in the sense that some seeds at $L = 4$ already reach the high accuracy, but no depth below 12 makes that outcome reliable across seeds.

Uniform-test accuracy alone is insufficient to distinguish these three regimes: every depth scores above $0.90$ on `n6_uniform`. The hard test distribution is what makes the depth threshold visible. This is worth noting down: a model that looks well-trained on the natural test distribution can still be doing something qualitatively different from what the user expects.

// Editorial note: the n4_complete and n8_uniform cells from the first depth sweep
// are not reproduced here because they show uniform-test accuracy ≥0.9 at every
// L for q=4 (where the universe is exhaustive) and qualitatively similar
// non-discriminating behavior at q=8 with no hard-test counterpart. The q=6
// data with the hard test is the only cell that produces an interpretable
// result for the depth question.

== RQ3: Ansatz and Encoding Strength <sec:report-rq3>

*Prediction.* From @sec:report-rq3-motivation: H1 expects `THREE_AXIS` to be within seed noise of `TWO_AXIS`; H2 expects an ordering $"ONE_AXIS" lt.eq "TWO_AXIS" lt.eq "THREE_AXIS"$ in test accuracy.

*Setup.* Source `results/rq4_ansatz_n6_20260516_021708` (originally RQ4 in the notebook). Training on `n6_uniform`, evaluated on both `n6_uniform` and `n6_hard_test`. Configuration grid: $L in {8, 12}$, ansatz $in {"ONE_AXIS", "TWO_AXIS", "THREE_AXIS"}$, encoding $in {"FIXED", "VARIED"}$, 8 initialisation seeds per cell, 400 epochs, learning rate $0.05$ with one $0.1 times$ step at epoch 300, $beta_2 = 0.99$. Total of 96 training runs and 192 test evaluations. The four ($L$, encoding) cells are inspected separately; the cleanest cell is $L = 12$ `VARIED`, where `TWO_AXIS` reliably converges across seeds.

*Result.* Hard-test accuracy by ansatz across the four ($L$, encoding) cells is given in @tab:rq3-hard.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (center, center, center, center, center),
    table.header(
      [$L$], [encoding], [`ONE_AXIS`], [`TWO_AXIS`], [`THREE_AXIS`],
    ),
    [8],  [`FIXED`],  [$0.506 plus.minus 0.016$], [$0.816 plus.minus 0.174$], [$0.787 plus.minus 0.226$],
    [8],  [`VARIED`], [$0.518 plus.minus 0.046$], [$0.475 plus.minus 0.191$], [$0.793 plus.minus 0.221$],
    [12], [`FIXED`],  [$0.516 plus.minus 0.020$], [$0.845 plus.minus 0.164$], [$0.821 plus.minus 0.157$],
    [12], [`VARIED`], [$0.492 plus.minus 0.038$], [$0.909 plus.minus 0.050$], [$0.920 plus.minus 0.057$],
  ),
  caption: [Hard-test accuracy by ansatz across the four ($L$, encoding) cells. Mean $plus.minus$ standard deviation across 8 initialisation seeds.]
) <tab:rq3-hard>

The pattern across cells is the same: `ONE_AXIS` sits at chance, and `TWO_AXIS` and `THREE_AXIS` are indistinguishable within seed noise despite `THREE_AXIS` having 50% more variational parameters per layer (@tab:param-counts). The empirical ordering is `ONE_AXIS` $lt.double$ `TWO_AXIS` $approx$ `THREE_AXIS`.

H1 ($R_z$ commutation) is supported. At the clean cell $L = 12$ `VARIED`, the gap $Delta_(R_z) = "acc"("THREE_AXIS") - "acc"("TWO_AXIS") = 0.011$ is well below the between seed standard deviation of $0.05$-$0.06$. The same null appears at $L = 12$ `FIXED` ($Delta_(R_z) = -0.024$) and $L = 8$ `FIXED` ($-0.029$). The $L = 8$ `VARIED` cell is an apparent exception ($Delta_(R_z) = 0.318$), but inspection of per-seed values shows that `TWO_AXIS` at this specific cell is bimodal: most seeds fall near $0.31$ on the hard set and a few reach $0.93$. The mean of $0.475$ therefore reflects optimisation failure in the lower mode rather than a representational gap. The cleanest cell ($L = 12$ `VARIED`) is the one in which `TWO_AXIS` succeeds reliably, and the null is sharp there.

H2 (ansatz width) is violated. The ordering is not monotone: `TWO_AXIS` is roughly tied with `THREE_AXIS` (consistent with H1), while `ONE_AXIS` is dramatically below both. `ONE_AXIS` hard-test accuracy is at chance in every cell ($0.49$ to $0.52$), and uniform-test accuracy is similarly stuck near $0.48$. The seed standard deviation is tiny ($0.02$-$0.05$): every initialisation produces essentially the same chance-level output. The gap between `ONE_AXIS` and `TWO_AXIS` is therefore much larger than parameter counting would suggest, and the gap between `TWO_AXIS` and `THREE_AXIS` is much smaller. The naive monotone hypothesis underestimates the first gap and overestimates the second.

The `FIXED` versus `VARIED` axis does not change the qualitative pattern. At $L = 12$ `TWO_AXIS` the `VARIED` mode is cleaner than `FIXED` (SD $0.050$ versus $0.164$ on the hard set); on the uniform-test split they are essentially indistinguishable ($0.952 plus.minus 0.012$ versus $0.951 plus.minus 0.016$). The encoding-mode effect appears as a training-stability effect rather than a function-family effect.

*Discussion.* H1 was the predicted finding. H2 was a naive baseline that the experiment falsified in an asymmetric way. The two observations together motivate an experiment-informed structural analysis of `ONE_AXIS`: with $R_x$ as the only rotation axis and a diagonal encoding, the encoding's contribution to the state is only in phase, while the observable $expval(sigma^z)$ depends on computational basis states magnitudes. Adding $R_y$ is what allows encoding phases to become measurable magnitudes.

#note[
  An additional smoking-gun figure for the `ONE_AXIS` failure would show a single training run with three side-by-side panels: training loss flat at 1.0, train accuracy flat at chance, and prediction values clustered around $10^(-16)$. Generated from any `ONE_AXIS` seed in `results/rq4_ansatz_n6_20260516_021708`. Not yet produced.
]

== RQ4: Comparison with the Classical Polynomial Baseline <sec:report-rq4>

*Prediction.* From @sec:report-derivation-binq2: on binary adjacency inputs, the classical baseline at full degree $k = binom(q, 2)$ and the quantum model at any sufficient depth share the same function family. The comparison is therefore not about expressivity. The hypothesis stated in @sec:report-rq4-motivation is that the quantum model is more sample-efficient at small training-set size because permutation invariance and edge symmetry rule out non-invariant features the classical baseline can overfit to.

*Setup.* Source `results/rq4_classical_vs_quantum_20260521_005746` (the section labelled `RQ4 (previously RQ3)` in `src/classical_comparison_exp.ipynb`). Two cells were planned:

- $q = 4$, evaluated on both the prefix's own test set (a balanced 16-graph subset of the universe) and on the full 64-graph universe `n4_complete`. Quantum: `TWO_AXIS`, `VARIED`, $L = 6$, 200 epochs, 5 initialisation seeds. Classical: degree $k = binom(4, 2) = 6$, 64 free coefficients, single closed-form least-squares fit per training-set size. Training-set sizes $N in {4, 8, 16, 32}$.

- $q = 6$, planned identically with $L = 12$ and $N in {20, 40, 80, 160, 320, 400}$.

The $q = 4$ cell completed. The $q = 6$ cell was not completed because the $L = 12$ quantum runs at 400 epochs were not achievable by available compute power. Only the $q = 4$ cell is presented below.

#note[
  The $q = 6$ cell is needed to test H1 and H2 in the regime that the rest of the report works in. The classical baseline is cheap (one linear solve) and the dataset prefixes already exist; only the quantum runs are blocking. Cost estimate: $6 N times 5 "seeds" times 8 "h" approx 240$ core-hours.
]

*Result: $q = 4$ on the full universe `n4_complete`.* @tab:rq4-n4 reports the test accuracy on the full 64-graph universe at each training-set size, for the quantum mean across 5 initialisation seeds and the deterministic classical fit.

#figure(
  table(
    columns: (auto, auto, auto),
    align: (center, center, center),
    table.header([$N$], [classical], [quantum mean $plus.minus$ SD]),
    [4],  [$0.625$], [$0.809 plus.minus 0.111$],
    [8],  [$0.703$], [$0.856 plus.minus 0.113$],
    [16], [$0.672$], [$0.950 plus.minus 0.028$],
    [32], [$0.812$], [$0.991 plus.minus 0.021$],
  ),
  caption: [Test accuracy on `n4_complete` (full 64-graph universe) versus training-set size $N$, at $q = 4$. The quantum model uses `TWO_AXIS` `VARIED` $L = 6$, mean and standard deviation across 5 initialisation seeds. The classical model is the degree-6 polynomial with closed-form least-squares fit. Its result is deterministic given the training set.]
) <tab:rq4-n4>

@fig:rq4-n4 shows the same data in a visual way. The qualitative picture is identical.

#figure(
  image("figures/n4_samples.png", width: 85%),
  caption: [Test accuracy versus training-set size $N$ for the quantum model (mean $plus.minus$ SD across 5 initialisation seeds) and the classical degree-6 polynomial baseline (deterministic). $q = 4$, evaluation on the prefix's own balanced 16-graph test split. The quantum model dominates the classical baseline across the full range of $N$, with the gap largest in the low data density regime.]
) <fig:rq4-n4>

*Discussion.* The quantum model dominates the classical baseline across the entire $N$ range at $q = 4$. On the full universe, the gap is approximately 18 accuracy points at $N = 4$, 15 points at $N = 8$, 28 points at $N = 16$, and 18 points at $N = 32$. The quantum model is essentially perfect on the full universe at $N = 32$ ($0.991 plus.minus 0.021$, half the universe seen during training), while the classical baseline reaches only $0.812$ on the same setting. The sample-efficiency hypothesis is empirically supported at $q = 4$. The standard deviations reported are across initialisation seeds at a fixed pool prefix, not across independent training-set draws; the experiment is therefore silent on how much of the gap is robust to the choice of training set itself.

#note[
  Scope statement to make explicit: the $q = 4$ result is a single cell, not the experiment that the brief and the original specification call for. The headline RQ4 finding (a clean quantum-versus-classical comparison at $q = 6$, where the depth threshold from RQ2 establishes the operating depth) is missing. The conclusions chapter should phrase the RQ4 result accordingly, as a partial result that points in the predicted direction at $q = 4$ but does not close out the question for the size regime the rest of the report studies.
]
