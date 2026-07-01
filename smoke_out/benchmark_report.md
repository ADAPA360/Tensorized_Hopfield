# Hopfield Benchmark Report

Benchmark version: `hopfield-benchmark-v1.0-production`
Started: `2026-07-01T23:25:35+0200`
Ended: `2026-07-01T23:25:37+0200`
Elapsed: `2.236s`

## Environment

- Python: `3.12.4`
- NumPy: `1.26.4`
- Platform: `Windows-11-10.0.26200-SP0`
- Hopfield version: `tensorized-hopfield-v1.1-production`
- Tensor network backend: `None`

## Run Summary

- Records: `13`
- OK: `13`
- Skipped: `0`
- Failed: `0`

## Experiments

### classical / memory_stability_1982_fig2_like

Status: `ok`  
Elapsed: `0.051s`  
Seed: `327105566`  

- Starts exactly at each stored pattern and measures whether the pattern is a stable attractor.
- This is the direct binary analogue of the original paper's N=100, n=5/10/15 stability experiment.

| N | P | load_alpha | exact_recall_rate_mean | exact_recall_rate_ci95 | bit_error_rate_mean | bit_error_rate_ci95 | convergence_rate_mean | mean_sweeps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 3 | 0.03 | 1 | 0 | 0 | 0 | 1 | 1 |
| 100 | 5 | 0.05 | 1 | 0 | 0 | 0 | 1 | 1 |

### classical / basin_of_attraction_corrupted_cues

Status: `ok`  
Elapsed: `0.148s`  
Seed: `771775842`  

- Measures retrieval to the nearest stored memory from cues at fixed Hamming distance.

| N | P | corruption_distance | nearest_memory_success_rate | nearest_memory_success_ci95 | exact_original_success_rate | mean_bit_error_to_original | mean_sweeps | trials |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | 5 | 0 | 1 | 0 | 0.958333 | 0.00138889 | 1.04167 | 24 |
| 30 | 5 | 2 | 1 | 0 | 1 | 0 | 2 | 24 |
| 30 | 5 | 5 | 1 | 0 | 0.958333 | 0.00555556 | 2.08333 | 24 |
| 30 | 5 | 8 | 0.791667 | 0.16248 | 0.458333 | 0.119444 | 2.41667 | 24 |

### classical / random_start_attractor_classification

Status: `ok`  
Elapsed: `0.049s`  
Seed: `1775464770`  

- Classifies fixed points reached from iid random starts as stored, complement, near, or spurious.

| Metric | Value |
|---|---:|
| `assigned_stored_rate` | `0.291667` |
| `assigned_complement_rate` | `0.291667` |
| `assigned_total_rate` | `0.583333` |
| `near_assigned_rate` | `0.125` |
| `spurious_rate` | `0.291667` |
| `mean_sweeps` | `2.83333` |
| `total_trials` | `24` |
| `near_radius` | `3` |

### classical / close_memory_confusion_fusion

Status: `ok`  
Elapsed: `0.059s`  
Seed: `779324172`  

- Stores one close pair plus random distractors and measures whether the two minima remain distinct.

| N | P | pair_hamming_distance | both_exactly_stable_rate | one_or_both_unstable_rate | fused_or_complement_fused_rate | mean_pair_displacement_bits | repeats |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 8 | 20 | 0.5 | 0.5 | 0.5 | 5 | 2 |
| 100 | 8 | 10 | 0 | 1 | 0.5 | 4 | 2 |

### classical / clipped_binary_synapses

Status: `ok`  
Elapsed: `0.166s`  
Seed: `2043375274`  

- Compares sign-clipped synapses at P=9 to ordinary Hebbian synapses at P=12.

| N | P | mode | exact_recall_rate_mean | exact_recall_rate_ci95 | bit_error_rate_mean | bit_error_rate_ci95 |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | 9 | clipped_pm1 | 0.666667 | 0.217778 | 0.0583333 | 0.105622 |
| 100 | 12 | ordinary | 0.958333 | 0.0816667 | 0.00125 | 0.00245 |

### classical / symmetric_vs_asymmetric_random_dynamics

Status: `ok`  
Elapsed: `0.045s`  
Seed: `656808835`  

- Symmetric recurrent weights should converge; asymmetric weights may enter cycles or unresolved wandering.

| mode | N | fixed_rate | cycle_rate | unresolved_rate | mean_cycle_length_nonfixed | mean_sweeps | trials |
| --- | --- | --- | --- | --- | --- | --- | --- |
| symmetric | 30 | 1 | 0 | 0 | 0 | 3.54167 | 24 |
| asymmetric | 30 | 0 | 0 | 1 | 0 | 50 | 24 |

### classical / familiarity_recognition_overload

Status: `ok`  
Elapsed: `0.188s`  
Seed: `1624321797`  

- Overloaded network test: exact memories need not be stable, but familiar starts should produce lower early update rates.

| Metric | Value |
|---|---:|
| `N` | `100` |
| `P` | `120` |
| `overload_factor_vs_0_2N` | `6` |
| `familiar_first_sweep_flip_fraction_mean` | `0.207083` |
| `familiar_first_sweep_flip_fraction_ci95` | `0.0148989` |
| `unfamiliar_first_sweep_flip_fraction_mean` | `0.389583` |
| `unfamiliar_first_sweep_flip_fraction_ci95` | `0.0166211` |
| `flip_fraction_gap_unfamiliar_minus_familiar` | `0.1825` |
| `flip_fraction_dprime` | `4.62605` |
| `short_run_exact_stability_rate_mean` | `0` |

### modern / attention_equivalence_direct_softmax_qkv

Status: `ok`  
Elapsed: `0.002s`  
Seed: `543310869`  

- Verifies that TensorizedModernHopfield association is numerically identical to softmax(beta QK^T)V.

| Metric | Value |
|---|---:|
| `max_abs_output_error` | `0` |
| `relative_output_error` | `0` |
| `max_abs_attention_error` | `0` |
| `query_count` | `6` |
| `memory_size` | `48` |
| `input_dim` | `32` |
| `associative_dim` | `16` |

### modern / one_update_retrieval_capacity_sweep

Status: `ok`  
Elapsed: `0.005s`  
Seed: `977615036`  

- Tests one-update retrieval from noisy queries on random sphere patterns.

| d | N_patterns | load_factor_N_over_d | radius | beta | one_update_argmax_accuracy_mean | one_update_argmax_accuracy_ci95 | mean_l2_retrieval_error | mean_attention_entropy | mean_effective_patterns |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | 6 | 0.5 | 3.31662 | 1 | 1 | 0 | 0.0384115 | 0.0670397 | 1.07919 |
| 12 | 12 | 1 | 3.31662 | 1 | 1 | 0 | 0.0296606 | 0.0643298 | 1.06891 |
| 12 | 24 | 2 | 3.31662 | 1 | 1 | 0 | 0.023991 | 0.0659304 | 1.06895 |
| 20 | 10 | 0.5 | 4.3589 | 1 | 1 | 0 | 0.000114128 | 0.000324478 | 1.00032 |
| 20 | 20 | 1 | 4.3589 | 1 | 1 | 0 | 0.00153056 | 0.00303261 | 1.00309 |
| 20 | 40 | 2 | 4.3589 | 1 | 1 | 0 | 0.000427225 | 0.00119038 | 1.00119 |

### modern / separation_dependent_retrieval_error

Status: `ok`  
Elapsed: `0.003s`  
Seed: `1067891954`  

- Constructs a controlled close pair and measures modern Hopfield confusion as separation shrinks.

| target_pair_cosine | target_pair_l2_distance | mean_pair_separation | argmax_accuracy_mean | pair_fusion_rate | mean_error_pattern0 | mean_error_pattern1 | d | N_patterns | beta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 6.16441 | 12.623 | 1 | 0 | 3.05422e-05 | 1.87721e-06 | 20 | 16 | 1 |
| 0.25 | 5.33854 | 11.736 | 1 | 0 | 0.000221774 | 0.000256327 | 20 | 16 | 1 |
| 0.5 | 4.3589 | 9.5 | 1 | 0 | 0.000329049 | 0.000482778 | 20 | 16 | 1 |
| 0.75 | 3.08221 | 4.75 | 1 | 0 | 0.0264373 | 0.0264501 | 20 | 16 | 1 |
| 0.9 | 1.94936 | 1.9 | 1 | 0 | 0.253646 | 0.253655 | 20 | 16 | 1 |

### modern / global_metastable_single_pattern_regimes

Status: `ok`  
Elapsed: `0.001s`  
Seed: `1010761713`  

- Demonstrates global averaging, cluster/metastable averaging, and single-pattern retrieval by changing beta and query location.

| regime | beta | attention_entropy | effective_patterns | max_attention | argmax_index | argmax_cluster | cluster_masses | largest_cluster_mass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| global_averaging_low_beta | 0.01 | 3.46534 | 31.9875 | 0.0321928 | 8 | 1 | [0.24562007994855306, 0.2570241554156707, 0.2565176864504772, 0.24083807818529915] | 0.257024 |
| metastable_cluster_medium_beta | 0.25 | 2.273 | 9.7085 | 0.126696 | 6 | 0 | [0.962391985681454, 0.012025557180440676, 0.003761521973304139, 0.02182093516480113] | 0.962392 |
| single_pattern_high_beta | 1 | 2.06575 | 7.89119 | 0.15087 | 6 | 0 | [0.9999996542839245, 1.8039126333737255e-08, 2.7061366287057556e-10, 3.274063355072607e-07] | 1 |

### tensorized / dense_vs_tensortrain_consistency

Status: `ok`  
Elapsed: `0.007s`  
Seed: `1166853753`  

- Compresses Q/K/V projections into TensorTrain form and compares retrieval with dense projections.

| Metric | Value |
|---|---:|
| `relative_output_error` | `3.63304e-15` |
| `max_abs_output_error` | `3.83027e-15` |
| `dense_parameter_count` | `3584` |
| `tt_parameter_count` | `4352` |
| `compression_summary.tt_attached` | `True` |
| `compression_summary.dense_parameter_count` | `3584` |
| `compression_summary.tt_parameter_count` | `4352` |
| `compression_summary.reports.q.projection` | `q` |
| `compression_summary.reports.q.dense_shape` | `[16, 32]` |
| `compression_summary.reports.q.dense_parameters` | `512` |
| `compression_summary.reports.q.tt_parameters` | `768` |
| `compression_summary.reports.q.compression_ratio` | `0.666667` |
| `compression_summary.reports.q.relative_fro_error` | `1.95923e-15` |
| `compression_summary.reports.q.output_dims` | `[4, 4]` |
| `compression_summary.reports.q.input_dims` | `[4, 8]` |
| `compression_summary.reports.q.bond_ranks` | `[16]` |
| `compression_summary.reports.q.status` | `ok` |
| `compression_summary.reports.q.error` | `None` |
| `compression_summary.reports.k.projection` | `k` |
| `compression_summary.reports.k.dense_shape` | `[16, 32]` |
| `compression_summary.reports.k.dense_parameters` | `512` |
| `compression_summary.reports.k.tt_parameters` | `768` |
| `compression_summary.reports.k.compression_ratio` | `0.666667` |
| `compression_summary.reports.k.relative_fro_error` | `2.35695e-15` |
| `compression_summary.reports.k.output_dims` | `[4, 4]` |
| `compression_summary.reports.k.input_dims` | `[4, 8]` |
| `compression_summary.reports.k.bond_ranks` | `[16]` |
| `compression_summary.reports.k.status` | `ok` |
| `compression_summary.reports.k.error` | `None` |
| `compression_summary.reports.v.projection` | `v` |
| `compression_summary.reports.v.dense_shape` | `[32, 32]` |
| `compression_summary.reports.v.dense_parameters` | `1024` |
| `compression_summary.reports.v.tt_parameters` | `1280` |
| `compression_summary.reports.v.compression_ratio` | `0.8` |
| `compression_summary.reports.v.relative_fro_error` | `2.61214e-15` |
| `compression_summary.reports.v.output_dims` | `[4, 8]` |
| `compression_summary.reports.v.input_dims` | `[4, 8]` |
| `compression_summary.reports.v.bond_ranks` | `[16]` |
| `compression_summary.reports.v.status` | `ok` |
| `compression_summary.reports.v.error` | `None` |

### comparison / modern_tensorized_identity_vs_classical_binary_cues

Status: `ok`  
Elapsed: `1.430s`  
Seed: `254711023`  

- Uses identical binary memories and corrupted cues.
- Modern identity-projection Hopfield is scored by thresholding its one-update continuous output.

| N | P | corruption_distance | classical_exact_success_rate | modern_one_update_exact_success_rate | delta_modern_minus_classical | classical_mean_bit_error | modern_mean_bit_error | trials |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 3 | 0 | 1 | 1 | 0 | 0 | 0 | 24 |
| 100 | 3 | 5 | 1 | 1 | 0 | 0 | 0 | 24 |
| 100 | 3 | 10 | 1 | 1 | 0 | 0 | 0 | 24 |
| 100 | 3 | 15 | 1 | 1 | 0 | 0 | 0 | 24 |
| 100 | 3 | 20 | 1 | 1 | 0 | 0 | 0 | 24 |
| 100 | 3 | 25 | 1 | 1 | 0 | 0 | 0 | 24 |
| 100 | 5 | 0 | 1 | 1 | 0 | 0 | 0 | 24 |
| 100 | 5 | 5 | 1 | 1 | 0 | 0 | 0 | 24 |
| 100 | 5 | 10 | 1 | 1 | 0 | 0 | 0 | 24 |
| 100 | 5 | 15 | 1 | 1 | 0 | 0 | 0 | 24 |
| 100 | 5 | 20 | 1 | 1 | 0 | 0 | 0 | 24 |
| 100 | 5 | 25 | 1 | 1 | 0 | 0 | 0 | 24 |

