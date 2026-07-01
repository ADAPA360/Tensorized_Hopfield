# Hopfield Benchmark Report

Benchmark version: `hopfield-benchmark-v1.0-production`
Started: `2026-07-01T23:26:56+0200`
Ended: `2026-07-01T23:30:49+0200`
Elapsed: `232.817s`

## Environment

- Python: `3.12.4`
- NumPy: `1.26.4`
- Platform: `Windows-11-10.0.26200-SP0`
- Hopfield version: `tensorized-hopfield-v1.1-production`
- Tensor network backend: `None`

## Run Summary

- Records: `7`
- OK: `7`
- Skipped: `0`
- Failed: `0`

## Experiments

### classical / memory_stability_1982_fig2_like

Status: `ok`  
Elapsed: `2.701s`  
Seed: `327105566`  

- Starts exactly at each stored pattern and measures whether the pattern is a stable attractor.
- This is the direct binary analogue of the original paper's N=100, n=5/10/15 stability experiment.

| N | P | load_alpha | exact_recall_rate_mean | exact_recall_rate_ci95 | bit_error_rate_mean | bit_error_rate_ci95 | convergence_rate_mean | mean_sweeps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 5 | 0.05 | 1 | 0 | 0 | 0 | 1 | 1 |
| 100 | 10 | 0.1 | 0.964 | 0.0222901 | 0.00052 | 0.000359986 | 1 | 1.044 |
| 100 | 15 | 0.15 | 0.704 | 0.0675097 | 0.0215733 | 0.0109542 | 1 | 1.81067 |

### classical / basin_of_attraction_corrupted_cues

Status: `ok`  
Elapsed: `153.357s`  
Seed: `771775842`  

- Measures retrieval to the nearest stored memory from cues at fixed Hamming distance.

| N | P | corruption_distance | nearest_memory_success_rate | nearest_memory_success_ci95 | exact_original_success_rate | mean_bit_error_to_original | mean_sweeps | trials |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | 5 | 0 | 0.983281 | 0.00314128 | 0.867969 | 0.010901 | 1.19359 | 6400 |
| 30 | 5 | 1 | 0.985469 | 0.00293183 | 0.90375 | 0.00809375 | 2.06469 | 6400 |
| 30 | 5 | 2 | 0.970625 | 0.00413695 | 0.854062 | 0.0165573 | 2.10859 | 6400 |
| 30 | 5 | 3 | 0.925312 | 0.00644072 | 0.832187 | 0.026 | 2.16406 | 6400 |
| 30 | 5 | 4 | 0.934219 | 0.00607353 | 0.787656 | 0.0294479 | 2.21344 | 6400 |
| 30 | 5 | 5 | 0.887656 | 0.00773683 | 0.7525 | 0.0418542 | 2.30672 | 6400 |
| 30 | 5 | 6 | 0.849219 | 0.00876697 | 0.699375 | 0.0571198 | 2.37188 | 6400 |
| 30 | 5 | 7 | 0.768281 | 0.0103373 | 0.605 | 0.087474 | 2.45422 | 6400 |
| 30 | 5 | 8 | 0.724531 | 0.0109454 | 0.573281 | 0.11187 | 2.57828 | 6400 |
| 30 | 5 | 9 | 0.570156 | 0.0121288 | 0.390625 | 0.170849 | 2.7525 | 6400 |
| 30 | 5 | 10 | 0.494688 | 0.0122493 | 0.325625 | 0.214688 | 2.74766 | 6400 |
| 30 | 5 | 11 | 0.401719 | 0.012011 | 0.223594 | 0.278146 | 2.85828 | 6400 |
| 30 | 5 | 12 | 0.347656 | 0.0116675 | 0.144219 | 0.33438 | 2.84031 | 6400 |

### classical / random_start_attractor_classification

Status: `ok`  
Elapsed: `12.875s`  
Seed: `1775464770`  

- Classifies fixed points reached from iid random starts as stored, complement, near, or spurious.

| Metric | Value |
|---|---:|
| `assigned_stored_rate` | `0.271406` |
| `assigned_complement_rate` | `0.269531` |
| `assigned_total_rate` | `0.540937` |
| `near_assigned_rate` | `0.249219` |
| `spurious_rate` | `0.209844` |
| `mean_sweeps` | `2.76609` |
| `total_trials` | `6400` |
| `near_radius` | `3` |

### classical / close_memory_confusion_fusion

Status: `ok`  
Elapsed: `0.849s`  
Seed: `779324172`  

- Stores one close pair plus random distractors and measures whether the two minima remain distinct.

| N | P | pair_hamming_distance | both_exactly_stable_rate | one_or_both_unstable_rate | fused_or_complement_fused_rate | mean_pair_displacement_bits | repeats |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 8 | 30 | 0.72 | 0.28 | 0 | 0.6 | 25 |
| 100 | 8 | 20 | 0.2 | 0.8 | 0.16 | 4.02 | 25 |
| 100 | 8 | 10 | 0.04 | 0.96 | 0.6 | 4.38 | 25 |

### classical / clipped_binary_synapses

Status: `ok`  
Elapsed: `1.742s`  
Seed: `2043375274`  

- Compares sign-clipped synapses at P=9 to ordinary Hebbian synapses at P=12.

| N | P | mode | exact_recall_rate_mean | exact_recall_rate_ci95 | bit_error_rate_mean | bit_error_rate_ci95 |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | 9 | clipped_pm1 | 0.8 | 0.0785209 | 0.0156 | 0.0133044 |
| 100 | 12 | ordinary | 0.9 | 0.0400083 | 0.00396667 | 0.00245956 |

### classical / symmetric_vs_asymmetric_random_dynamics

Status: `ok`  
Elapsed: `11.439s`  
Seed: `656808835`  

- Symmetric recurrent weights should converge; asymmetric weights may enter cycles or unresolved wandering.

| mode | N | fixed_rate | cycle_rate | unresolved_rate | mean_cycle_length_nonfixed | mean_sweeps | trials |
| --- | --- | --- | --- | --- | --- | --- | --- |
| symmetric | 30 | 1 | 0 | 0 | 0 | 3.58156 | 6400 |
| asymmetric | 30 | 0.148594 | 0.0365625 | 0.814844 | 12.0556 | 45.273 | 6400 |

### classical / familiarity_recognition_overload

Status: `ok`  
Elapsed: `49.731s`  
Seed: `1624321797`  

- Overloaded network test: exact memories need not be stable, but familiar starts should produce lower early update rates.

| Metric | Value |
|---|---:|
| `N` | `100` |
| `P` | `500` |
| `overload_factor_vs_0_2N` | `25` |
| `familiar_first_sweep_flip_fraction_mean` | `0.279131` |
| `familiar_first_sweep_flip_fraction_ci95` | `0.00104227` |
| `unfamiliar_first_sweep_flip_fraction_mean` | `0.369227` |
| `unfamiliar_first_sweep_flip_fraction_ci95` | `0.00102946` |
| `flip_fraction_gap_unfamiliar_minus_familiar` | `0.0900953` |
| `flip_fraction_dprime` | `2.13088` |
| `short_run_exact_stability_rate_mean` | `0` |

