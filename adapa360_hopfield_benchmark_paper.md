# A Paper-Audited Benchmark for Classical and Tensorized Hopfield Networks

## Reproducing Hopfield (1982) as a Baseline for Tensorized Associative Memory

**Ali Zareiee, Adapa360**  
**01 July 2026**


### Abstract
This paper reports a paper-audited benchmark program for classical and tensorized Hopfield networks. The objective is to establish a faithful historical baseline from Hopfield's 1982 binary attractor-memory model before evaluating tensorized modern Hopfield variants. The uploaded paper-profile run completed seven classical benchmark records without failure. The results reproduce the expected qualitative signatures of the original 1982 study: stable recall at low load, degradation near 0.15N stored memories, basin contraction under Hamming corruption, close-memory fusion, convergence under symmetric weights, nonconvergent or wandering behavior under asymmetric random weights, and familiarity discrimination under severe overload. The results are satisfactory for validating the classical reproduction harness and for proceeding to full tensorized comparison experiments. They are not, by themselves, sufficient to claim that a tensorized model is superior to the classical or modern Hopfield baselines; that claim requires the next full standard/paper-profile tensorized run with identical statistical depth.


Keywords: Hopfield network; associative memory; attractor dynamics; tensor networks; TensorTrain; content-addressable memory; benchmark reproducibility.


## Executive assessment
The results are satisfactory for the intended phase of the project: a historical reproduction and calibration benchmark. The paper-profile classical suite completed with 7/7 records OK, 0 skipped, and 0 failed, using the tensorized-hopfield-v1.1-production runtime and tensor-network-runtime-v1.1-production environment as recorded in the benchmark summary. The strongest validation points are the N=100 memory-stability trend, the N=30/P=5 basin curve, the N=100/P=8 close-memory confusion test, and the N=100/P=500 overload-familiarity test. The only material caveat is that the standard all-suite command shown in the run log stopped before reporting final completion of the tensorized-vs-classical binary-cue comparison. Therefore this manuscript treats tensorized superiority as a hypothesis and benchmark target, not as an established result.


## 1. Background
Hopfield's 1982 paper framed content-addressable memory as a phase-space flow problem: stored memories are locally stable attractors, and partial or corrupted cues evolve toward nearby stable states. The model uses binary neurons, asynchronous updates, and recurrent couplings derived from a Hebbian outer-product rule.

In the binary model, the neuron state is Vi in {0,1}. In the equivalent spin form used for implementation, xi in {-1,+1}. For P stored patterns xi^mu, the ordinary Hebbian weight matrix is W = sum_mu xi^mu (xi^mu)^T with W_ii = 0. Asynchronous updates apply xi <- sign(sum_j W_ij x_j), typically preserving the previous bit on zero field.

The modern continuous Hopfield formulation generalizes this attractor-memory view to continuous states. With stored patterns X and query xi, the update is xi_new = X softmax(beta X^T xi), and with projected query/key/value maps it is equivalent to transformer-style attention. This gives the tensorized implementation a natural bridge from attractor memory to differentiable attention and compressed tensor-network operators.


## 2. Contributions
- A benchmark protocol that ties implementation tests directly to the 1982 Hopfield experiments rather than relying only on generic recall metrics.
- A production experiment record with 7/7 successful classical paper-profile benchmark records and no failed runs in the uploaded profile.
- A calibrated baseline against which tensorized modern Hopfield models can be measured under identical random seeds, memory loads, corruption distances, and scoring rules.
- An explicit separation between confirmed results and future tensorized claims, preventing overstatement before the complete tensorized comparison is run at publication depth.


## 3. Methods
The benchmark was executed in paper profile for the classical suite. The recorded configuration used N=100 with P in {5,10,15} for memory stability, N=30/P=5 for basin and random-attractor experiments, N=100/P=8 for close-memory confusion, N=100/P=500 for familiarity under overload, 25 repeats, and 256 trials where applicable.

All reported classical tests use asynchronous random-sweep dynamics unless noted. Metrics include exact recall rate, bit-error rate, convergence rate, mean sweeps to convergence, nearest-memory success rate, attractor class proportions, and overload flip-rate separability.

The benchmark suite is deliberately divided into three layers: (i) historical classical Hopfield reproduction, (ii) modern continuous Hopfield attention-equivalence and one-update retrieval diagnostics, and (iii) dense versus TensorTrain/tensorized consistency. The uploaded final paper-profile result covers layer (i); smoke logs cover all layers but are not statistically deep enough for final claims.


## 4. Results


### 4.1 Run summary

- **Benchmark version:** hopfield-benchmark-v1.0-production
- **Profile / suite:** paper / classical
- **Started:** 2026-07-01T23:26:56+0200
- **Ended:** 2026-07-01T23:30:49+0200
- **Elapsed:** 232.817 s
- **Records:** 7
- **OK / skipped / failed:** 7 / 0 / 0
- **Hopfield runtime:** tensorized-hopfield-v1.1-production
- **Tensor runtime:** tensor-network-runtime-v1.1-production


### 4.2 Memory stability and capacity trend
At N=100, P=5 recalled exactly in all sampled cases; P=10 retained high exact recall (0.964) with a bit-error rate of 0.00052; and P=15 degraded to 0.704 exact recall with a bit-error rate of 0.02157. This is consistent with the original qualitative threshold near 0.15N, where Hopfield reported that error becomes severe and only about half of nominal memories remain well retained.


### 4.3 Basin of attraction
The basin curve shows the expected monotone contraction of reliable recall as corruption increases. For distances 0-4, nearest-memory success remained above 0.92. At distance 5 it was 0.888, near the original paper's reported >0.90 boundary for d <= 5. At distance 12 it was 0.348, above the original approximate 0.2 level but directionally consistent with a collapse toward chance as cues become highly ambiguous. Differences of this scale are plausible because the original report used fewer details on random seeds, update cutoffs, and finite-sample aggregation.


### 4.4 Random-start attractor classification
The random-start experiment produced an assigned-total rate of 0.541, near-assigned rate of 0.249, and spurious rate of 0.210 under the benchmark classifier. The stored/complement split is expected because the spin-coded implementation treats complements explicitly. The larger near-assigned and spurious proportions compared with the original 85/10/5 textual description indicate that the exact classifier radius and complement accounting materially affect this statistic. This result is satisfactory as a reproducible diagnostic but should be calibrated further before being used as a strict numerical replication claim.


### 4.5-4.7 Additional classical diagnostics
The close-memory test matches the key historical qualitative result: at Hamming distance 30 the pair is usually stable; at 20 the pair becomes substantially displaced or unstable; and at 10 the pair often fuses.

Symmetric random weights converged in all sampled trials. Fully asymmetric random weights produced mostly unresolved wandering under the benchmark cutoff, consistent with the paper's observation that nonsymmetric dynamics can wander, cycle, or behave as if subject to finite-temperature stochasticity.

At N=100/P=500, none of the sampled assigned memories were exactly stable in short-run testing, but familiar and unfamiliar initial states were separable by early flip rate. The unfamiliar-minus-familiar flip-fraction gap was 0.0901 with d-prime 2.13, reproducing the overload-familiarity phenomenon reported in the original paper.


## 5. Interpretation
The benchmark suite has passed its first required gate: it can reproduce the qualitative dynamical regimes that motivated Hopfield networks as content-addressable memories. The memory-stability curve, basin curve, fusion test, asymmetric-dynamics test, and overload-familiarity test are mutually consistent with the original scientific narrative.

The result is more than a smoke test. The paper-profile run uses 25 repeats and 6,400 trials for the major N=30/P=5 basin and random-attractor measurements, which is enough to estimate stable trends with narrow confidence intervals for the main basin curve.

However, this is not yet a final performance paper for the tensorized model. It is the historical control arm and benchmark validation paper. The next manuscript should report dense modern Hopfield, tensorized TensorTrain Hopfield, and classical binary Hopfield under matched memory/cue conditions at the same statistical depth.


## 6. Limitations and next experiments
- The uploaded full paper-profile run covers the classical suite only. The smoke all-suite run confirms that the modern and tensorized test paths execute, but smoke-size trials are insufficient for publication-grade tensorized claims.
- The random-start attractor proportions differ from Hopfield's textual 85/10/5 split. This does not invalidate the suite, but it indicates that the classifier definition, complement accounting, and near-radius threshold should be reported explicitly and may need a historical-compatibility mode.
- The basin curve is directionally correct but stronger than the original at d=12. This should be investigated by varying asynchronous stopping criteria, threshold conventions, tie handling, and whether scoring is by nearest assigned memory, complement pair, or exact original memory.
- TensorTrain compression in smoke settings can increase parameter count for small matrices. Compression claims should therefore be made only in large-dimensional regimes where TT rank constraints give genuine storage or compute advantages.


## 7. Conclusion
The Adapa360 Hopfield benchmark is satisfactory for its current purpose: it establishes a reproducible, paper-audited historical control for the 1982 Hopfield attractor-memory model. The results support proceeding to the next phase: a full tensorized-versus-classical and tensorized-versus-modern benchmark at paper-profile statistical depth. The proper claim at this stage is not that tensorization has won, but that the benchmark is now anchored tightly enough to make such a claim meaningful if future tensorized results support it.


## References
1. J. J. Hopfield. Neural networks and physical systems with emergent collective computational abilities. Proceedings of the National Academy of Sciences, 79(8):2554-2558, 1982.
2. H. Ramsauer et al. Hopfield Networks Is All You Need. arXiv:2008.02217v3, 2021.
3. Adapa360 / Ali Zareiee. Hopfield benchmark report, paper-profile classical run, 01 July 2026.
4. Adapa360 / Ali Zareiee. tensorized-hopfield-v1.1-production, hebbian-hlop-v1.1-production, tensor-network-runtime-v1.1-production, 2026.


## Appendix A. Reproducibility notes
Command profile represented by uploaded artifacts: profile=paper, suite=classical, seed=2027, trials=256, repeats=25.

Execution environment: Python 3.12.4, NumPy 1.26.4, platform Windows-11-10.0.26200-SP0.

Primary artifacts: benchmark_summary.json, benchmark_records.jsonl, benchmark_metrics.csv, benchmark_report.md, and classical_basin_curve.png.