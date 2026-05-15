# Experiment Plan: Data Generation and Run Schedule

This document specifies the datasets to generate and the training runs to
launch for RQ7, RQ1, RQ4, and RQ3. The first part is purely technical
(what to code and run). The second part justifies the choices.

---

## Part I: Technical Specification

### 1. Common training configuration

All training runs use the following unless overridden in a specific RQ:

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.05 |
| $\beta_1$ | 0.9 |
| $\beta_2$ | 0.99 |
| Loss | MSE on signed expectation value |
| Batch size | full-batch |
| Trainable parameters | rotation angles $\theta$ and encoding scaling $\gamma$, shared learning rate |

All datasets use balanced labels (50% connected, 50% disconnected) and
explicit train/test deduplication.

### 2. Two regimes

**(a) Model-characterization regime** — RQ7, RQ1, RQ4.

The training distribution is fixed across the regime; it provides a broad
and representative view of the graph universe so that measured effects
reflect intrinsic model behavior rather than dataset artifacts. The same
datasets are reused across the three RQs to keep cross-RQ comparisons
clean.

**(b) Sample-efficiency regime** — RQ3.

Training set size $N_\text{train}$ is the swept variable. The training
distribution is held fixed and equal to the regime (a) distribution. Each
swept size uses a nested truncation of the same full training pool, so
that smaller sizes are strict subsets of larger sizes.

### 3. Datasets to generate

#### 3.1 Characterization-regime datasets

Generated via mixture-Erdős–Rényi: for each graph, sample
$p \sim \mathrm{Uniform}(0, 1)$, then sample $G(n, p)$. Apply
accept-reject to enforce 50/50 label balance.

| Name | $n$ | $N_\text{train}$ | $N_\text{test}$ | Generator | Dataset seed |
|---|---|---|---|---|---|
| `n4_complete` | 4 | 64 (full enumeration) | 64 (full enumeration) | enumerate all $2^6 = 64$ labeled graphs | n/a |
| `n6_uniform` | 6 | 200 | 1000 | uniform-$p$ mixture, balanced | 2346 |
| `n8_uniform` | 8 | 200 | 1000 | uniform-$p$ mixture, balanced | 2347 |

For `n4_complete` specifically: enumerate all 64 graphs, label each as
connected or disconnected, use the same 64-graph set for both training
and testing (no split). Subsample to 50/50 balance if needed, or leave
imbalanced and report results accordingly.

#### 3.2 Sample-efficiency-regime dataset

| Name | $n$ | $N_\text{train,pool}$ | $N_\text{test}$ | Generator | Dataset seed |
|---|---|---|---|---|---|
| `n6_samples` | 6 | 400 | 1000 | uniform-$p$ mixture, balanced | 2348 |

RQ3 sweeps $N_\text{train} \in \{20, 40, 80, 160, 320\}$ by truncating
the 400-graph pool. Each smaller size is a strict prefix of the next.

### 4. Time estimate formula

For a single training run:

$$
T_\text{run}(n, L, \text{epochs}, N_\text{train}) \approx 0.002 \cdot \text{epochs} \cdot L \cdot N_\text{train} \cdot s(n) \quad \text{[minutes]}
$$

where $s(4) = 0.25$, $s(6) = 1$, $s(8) = 10$.

For a full experiment with $K$ runs on 20 parallel workers:

$$
T_\text{wall} \approx \frac{K}{20} \cdot T_\text{run}
$$

Anchor: $(n=6, L=8, \text{epochs}=100, N_\text{train}=120)$ measured at
24 min/run.

### 5. RQ7: Extended convergence check

**Purpose**: confirm convergence and finalize seed-variance number.

**Dataset**: `n6_uniform` (replaces the prior `n6_sparse`).

**Training config**:

| Parameter | Value |
|---|---|
| $L$ | 8 |
| Ansatz | `TWO_AXIS` |
| Reuploading | `VARIED` |
| Epochs | 200 |
| Seeds | 15 |

**Runs**: 15. **Wall-clock**: ~60 min.

**Deliverables**:
- Three-panel plot (loss, train acc, test acc) across 15 seeds
- Final mean ± SD test accuracy
- Per-seed table of trained $\gamma$ values for optimizer diagnostics
- Per-graph predictions saved per seed

### 6. RQ1: Depth sweep

**Purpose**: identify $L^*(n)$ as the smallest depth at which mean test
accuracy exceeds 0.9.

**Datasets**: `n4_complete`, `n6_uniform`, `n8_uniform`.

**Training config**:

| Parameter | Value |
|---|---|
| $L$ | $\{1, 2, 3, 4, 6, 8, 12\}$ |
| Ansatz | `TWO_AXIS` |
| Reuploading | `VARIED` |
| Epochs | 200 |
| Seeds | 3 |

**Runs per dataset**: 21. **Total runs**: 63.

**Wall-clock**:
- `n4_complete`: ~7 min
- `n6_uniform`: ~30 min
- `n8_uniform`: ~5 hours

**Deliverables**:
- One plot per $n$: mean test accuracy vs $L$ with seed error bars
- Summary table of $L^*(n)$
- Per-graph predictions saved for all 63 runs (input to RQ6)
- Per-run convergence flag: loss-curve slope over last 10 epochs

### 7. RQ4: Ansatz comparison

**Purpose**: test the $R_z$-commutation hypothesis;
$\Delta_{R_z} = \mathrm{acc}(\text{THREE\_AXIS}) - \mathrm{acc}(\text{TWO\_AXIS})$
should be consistent with zero.

**Datasets**: `n4_complete`, `n6_uniform`. ($n=8$ excluded for compute.)

**Training config**:

| Parameter | Value |
|---|---|
| $L$ | $\{2, 4, 6\}$ |
| Ansatz | $\{\text{ONE\_AXIS}, \text{TWO\_AXIS}, \text{THREE\_AXIS}\}$ |
| Reuploading | $\{\text{FIXED}, \text{VARIED}\}$ |
| Epochs | 200 |
| Seeds | 5 |

Requires code change: add `THREE_AXIS` to `AnsatzType`; apply $R_z$ in
the variational layer when `ansatz == THREE_AXIS`.

**Runs per dataset**: 90. **Total runs**: 180.

**Wall-clock**:
- `n4_complete`: ~15 min
- `n6_uniform`: ~3 hours

**Deliverables**:
- Grouped bar plot per $(n, L)$ pair: test accuracy across
  3 ansatzes × 2 encodings with seed error bars
- $\Delta_{R_z}$ table with standard error per $(n, L, \text{encoding})$
- Summary statement on null-result claim

### 8. RQ3: Classical comparison

**Purpose**: characterize sample efficiency of the quantum model vs
classical baselines.

**Dataset**: `n6_samples`.

**Models**:
- **Q**: quantum model at best $(L, \text{ansatz}, \text{encoding})$ from RQ1+RQ4
- **C-poly**: permutation-invariant polynomial regression at matching degree $k = L$
- **C-mlp**: 1-hidden-layer MLP, parameter count matched to C-poly

**Training config (Q only; classical models train much faster)**:

| Parameter | Value |
|---|---|
| $L$ | from RQ1+RQ4 result |
| Ansatz | from RQ1+RQ4 result |
| Reuploading | `VARIED` |
| Epochs | 200 |
| Seeds | 3 |
| $N_\text{train}$ sweep | $\{20, 40, 80, 160, 320\}$ |

Requires new code: `classical_baseline.py` with permutation-orbit
coefficient grouping and matched-parameter MLP.

**Runs (quantum side)**: 5 sizes × 3 seeds = 15. **Wall-clock for
quantum side**: depends on best $L$; at $L=8$, $N_\text{train}=320$,
~75 min per run, but smaller sizes are faster. Estimate ~3 hours total
quantum compute, plus negligible classical compute.

**Deliverables**:
- Sample-efficiency plot: test accuracy vs $N_\text{train}$, three curves
  (Q, C-poly, C-mlp) on log-scaled x-axis
- Parameter-efficiency plot: test accuracy vs parameter count, three curves
- Discussion of where Q wins and where it loses

### 9. Pre-launch and orchestration

Before launching any large batch:

1. Generate datasets with the seeds specified in Section 3.
2. Verify deduplication: train ∩ test = ∅ for `n6_uniform` and `n8_uniform`; `n4_complete` deliberately has train = test.
3. Verify label balance: each set is 50/50.
4. Smoke-test: run one configuration from each RQ at 50 epochs and verify shape of output.
5. Confirm `run_experiment_batch` is in resumable mode (saves per-run, skips completed runs on relaunch).

### 10. Suggested overnight batches

**Batch 1 (RQ7 + RQ1 small, ~6h wall-clock)**:
- RQ7 (15 runs, n=6)
- RQ1 on `n4_complete` (21 runs)
- RQ1 on `n6_uniform` (21 runs)
- RQ1 on `n8_uniform` (21 runs)

**Batch 2 (RQ4, ~3h wall-clock)**:
- RQ4 on `n4_complete` (90 runs)
- RQ4 on `n6_uniform` (90 runs)

**Batch 3 (RQ3, after classical-baseline code is written)**:
- RQ3 quantum side (15 runs) + classical training (negligible)

---

## Part II: Justification

### J1. Why uniform-$p$ mixture

The earlier sparse/dense split uses two fixed $p$ values, which
underrepresents the near-threshold regime $p \approx \ln(n)/n$ where
graphs are statistically hardest to classify. Uniform-$p$ mixture
$p \sim U(0,1)$ puts non-negligible mass across the entire density
range, including the threshold region, without requiring special
construction. The marginal distribution of edge count is approximately
uniform on $\{0, \ldots, \binom{n}{2}\}$.

### J2. Why $N_\text{train} = 200$ at $n=6$ and $n=8$

Matched $N_\text{train}$ across $n$ removes one confound from cross-$n$
comparison: differences in test accuracy at different $n$ then reflect
problem difficulty rather than data quantity. 200 is consistent with
prior RQ7 datasets (120) with mild headroom, and remains well within the
"small-$N$" regime where inductive bias matters for RQ3.

### J3. Why $n=4$ is full enumeration

The universe of labeled graphs on 4 nodes contains only $2^6 = 64$
distinct graphs. Any train/test split samples from this finite set with
high overlap. Rather than pretending this is a generalization benchmark,
the dataset is the full universe. Conclusions from $n=4$ are qualitative
(does the depth-accuracy curve look right? does $\Delta_{R_z} \approx 0$
hold?), not quantitative generalization claims. Those come from $n=6$
and $n=8$.

### J4. Why $N_\text{test} = 1000$

Test cost is negligible relative to training cost (forward pass only, no
gradient computation). With $N_\text{test} = 200$, the standard error on
accuracy from test sampling is ~0.012 at $p = 0.97$ — comparable to
seed variance. At $N_\text{test} = 1000$, the test-sampling SE drops to
~0.005, well below seed variance, so it stops being the bottleneck.

For RQ6's stratified analysis the gain is larger: binning 1000 graphs
by structural property leaves ~200 graphs per bin instead of ~40,
making per-bin error rates statistically resolvable.

### J5. Why uniform epoch count across $n$

The earlier proposal of fewer epochs at larger $n$ was driven by
compute, not by learning theory. Larger models do not converge faster.
Using 200 epochs everywhere removes this confound. The price is paid in
$n=8$ wall-clock (~5 hours for RQ1), which is acceptable for an
overnight run.

### J6. Why 3 seeds for RQ1, 5 seeds for RQ4

RQ1 measures a curve shape (depth-accuracy). 3 seeds with $\sigma \approx 0.013$
gives standard error of the mean ~0.0075 — enough to resolve curve
features of ~0.015 magnitude, which is the relevant scale for $L^*$
identification.

RQ4 attempts to rule in a null result ($\Delta_{R_z} \approx 0$). Ruling
in a null requires tight SEM. 5 seeds give SEM ~0.006, supporting claims
of the form $|\Delta_{R_z}| < 0.012$.

### J7. Why $\beta_2 = 0.99$ instead of 0.999

At lr = 0.05 with $\beta_2 = 0.999$, Adam's second-moment estimate
stabilizes on a ~1000-step timescale. With 200 training steps per epoch
(full-batch on 200-graph data) and 200 epochs, this is ~40k steps —
fine, but the $\beta_2 = 0.999$ smoothing offers no benefit at these
sequence lengths. $\beta_2 = 0.99$ gives faster adaptation with no
downside at this scale.

The shared learning rate across $\theta$ and $\gamma$ is retained
pending the RQ7 diagnostic: if trained $\gamma$ values across 15 seeds
look pathological (large, unstable, or wildly seed-dependent), the
optimizer is revisited before RQ1 launches. Otherwise the unified lr
stands.

### J8. Why drop $n=8$ from RQ4

RQ4's compute cost at $n = 8$ would be ~30 hours wall-clock on its own
— more than an overnight window allows. The central RQ4 claim
($\Delta_{R_z} \approx 0$) is a property of the encoding $H_G$ and the
ansatz commutation structure, not of $n$ specifically. Verification at
$n = 4$ and $n = 6$ is sufficient for the claim; $n = 8$ would
strengthen it but at disproportionate cost.

### J9. Batch sizing and failure-mode tradeoff

Larger batches parallelize better but have larger blast radius on
failure. The orchestration code is resumable (per-run save, skip-on-relaunch),
which reduces blast radius to in-flight runs at crash time. Splitting
into Batch 1 (RQ7 + RQ1) and Batch 2 (RQ4) gives a natural review point
between batches without sacrificing parallelism within each.
