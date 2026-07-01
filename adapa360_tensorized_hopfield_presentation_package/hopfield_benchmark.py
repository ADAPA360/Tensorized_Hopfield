#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
hopfield_benchmark.py
======================

Production benchmark harness for classical Hopfield networks, continuous modern
Hopfield networks, and the tensorized modern Hopfield implementation used in the
Tensorized Hopfield project.

Purpose
-------
This script is designed to be the reproducible benchmark bridge between:

1. the Nobel-era binary Hopfield associative-memory model,
2. the continuous modern Hopfield / attention model introduced in
   "Hopfield Networks Is All You Need", and
3. the local tensorized implementation in ``hopfield.py`` backed by ``tn.py``.

The benchmark suite deliberately separates historical reproduction tests from
modern/tensorized tests.  The historical tests are intentionally conservative:
they use iid random binary patterns, Hebbian outer-product storage, asynchronous
updates, and fixed stopping criteria.  The modern/tensorized tests reuse the same
inputs where possible but also test continuous-state claims: one-update retrieval,
separation-dependent error, metastable/global averaging regimes, attention
identity, and dense-vs-TensorTrain consistency.

Paper-audited classical anchor
------------------------------
The classical suite is explicitly audited against Hopfield (1982), PNAS 79,
2554-2558.  It reproduces the experimental motifs stated in the paper: N=30 and
N=100 binary asynchronous networks; Hebbian storage with T_ii=0; Fig. 2 style
stability for N=100 and n=5,10,15; random-start attractor classification for
N=30,n=5; corrupted cue basins for N=30,n=5; close-memory fusion for
N=100,n=8 at Hamming distances 30,20,10; clipped synapses; one-way/asymmetric
synapse degradation; overload familiarity for N=100,n=500; and clamped partial
cues for content-addressable reconstruction.

Run examples
------------

    python hopfield_benchmark.py --profile smoke --output-dir ./bench_out
    python hopfield_benchmark.py --profile standard --suite all --seed 2027
    python hopfield_benchmark.py --profile paper --suite classical
    python hopfield_benchmark.py --profile standard --suite modern --plots

Outputs
-------
The script writes:

- ``benchmark_summary.json``: complete machine-readable results;
- ``benchmark_records.jsonl``: one JSON object per experiment record;
- ``benchmark_metrics.csv``: flattened metrics suitable for spreadsheets;
- ``benchmark_report.md``: human-readable report;
- optional PNG charts when matplotlib is installed and ``--plots`` is enabled.

Design constraints
------------------
- Framework-neutral NumPy execution by default.
- No network access.
- Deterministic seed derivation for reproducibility.
- Graceful degradation if optional TensorTrain or plotting backends are missing.
- No hidden dependency on pytest; this file is directly executable.

"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import importlib
import json
import math
import os
import platform
import statistics
import sys
import time
import traceback
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# Make imports robust when the benchmark is executed from another directory.
_THIS_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    import hopfield as hf  # local production module
except Exception as exc:  # pragma: no cover - fail explicitly at runtime
    raise RuntimeError(
        "Could not import local hopfield.py. Place hopfield_benchmark.py next to "
        "hopfield.py, tn.py, and hebbian.py or add their directory to PYTHONPATH."
    ) from exc


BENCHMARK_VERSION = "hopfield-benchmark-v1.1-paper-audited-production"
_EPS = 1.0e-12


# =============================================================================
# JSON / formatting helpers
# =============================================================================


def _json_safe(obj: Any) -> Any:
    """Convert nested Python/NumPy/dataclass objects to stable JSON values."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, np.generic):
        return _json_safe(obj.item())
    if isinstance(obj, np.ndarray):
        if obj.size > 10_000:
            return {
                "shape": list(map(int, obj.shape)),
                "dtype": str(obj.dtype),
                "mean": float(np.nanmean(obj.astype(float))) if obj.size else 0.0,
                "std": float(np.nanstd(obj.astype(float))) if obj.size else 0.0,
                "min": float(np.nanmin(obj.astype(float))) if obj.size else 0.0,
                "max": float(np.nanmax(obj.astype(float))) if obj.size else 0.0,
                "truncated": True,
            }
        return np.nan_to_num(obj, nan=0.0, posinf=0.0, neginf=0.0).tolist()
    if is_dataclass(obj):
        return _json_safe(asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        try:
            return _json_safe(obj.to_dict())
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        return _json_safe(vars(obj))
    return str(obj)


def _json_dumps(obj: Any, *, pretty: bool = False) -> str:
    return json.dumps(
        _json_safe(obj),
        sort_keys=True,
        indent=2 if pretty else None,
        separators=None if pretty else (",", ":"),
        ensure_ascii=False,
    )


def _stable_seed(base_seed: int, *parts: Any) -> int:
    """Derive a deterministic 32-bit seed from a base seed and labels."""
    h = hashlib.blake2b(digest_size=8)
    h.update(str(int(base_seed)).encode("utf-8"))
    for p in parts:
        h.update(b"\x00")
        h.update(str(p).encode("utf-8", errors="replace"))
    return int.from_bytes(h.digest(), "little") & 0x7FFFFFFF


def _mean(xs: Sequence[float]) -> float:
    return float(np.mean(np.asarray(xs, dtype=np.float64))) if len(xs) else 0.0


def _std(xs: Sequence[float]) -> float:
    return float(np.std(np.asarray(xs, dtype=np.float64), ddof=1)) if len(xs) > 1 else 0.0


def _sem95(xs: Sequence[float]) -> float:
    if len(xs) <= 1:
        return 0.0
    return float(1.96 * _std(xs) / math.sqrt(len(xs)))


def _rate_ci95(successes: int, n: int) -> float:
    """Normal-approximation 95% half-width for a Bernoulli rate."""
    if n <= 0:
        return 0.0
    p = float(successes) / float(n)
    return float(1.96 * math.sqrt(max(p * (1.0 - p), 0.0) / float(n)))


def _hopfield_1982_eq10_single_bit_error(N: int, P: int) -> float:
    """Hopfield 1982 Eq. 10 Gaussian-noise single-bit error estimate.

    The paper's 0/1 convention gives signal magnitude N/2 and cross-talk rms
    noise sqrt((P-1)N/2).  The tail probability is 0.5*erfc(signal/(sqrt(2)*rms)).
    For N=100,P=10 this evaluates near the reported 0.0091.
    """
    N = int(N)
    P = int(P)
    if N <= 0 or P <= 1:
        return 0.0
    sigma = math.sqrt(max(0.0, (P - 1) * N / 2.0))
    if sigma <= 0.0:
        return 0.0
    return float(0.5 * math.erfc((N / 2.0) / (math.sqrt(2.0) * sigma)))


def _hopfield_1982_predicted_exact_probability(N: int, P: int) -> float:
    """Approximate probability of zero bit errors under independent Eq.10 bits."""
    p = _hopfield_1982_eq10_single_bit_error(N, P)
    return float((1.0 - p) ** int(N))


def _hopfield_1982_source_anchors() -> Dict[str, str]:
    return {
        "binary_update": "Hopfield 1982 Eq.1: asynchronous threshold readjustment of 0/1 neurons",
        "hebbian_storage": "Hopfield 1982 Eq.2: T_ij=sum_s(2V_i^s-1)(2V_j^s-1), T_ii=0",
        "energy_descent": "Hopfield 1982 Eq.7-Eq.8: symmetric T gives monotone energy descent",
        "fig2_stability": "Hopfield 1982 Fig.2: N=100,n=5/10/15 error distribution from nominal memories",
        "basins": "Hopfield 1982 N=30,n=5 corrupted-cue basin; >90% success for distance<=5, ~0.2 at distance 12",
        "random_attractors": "Hopfield 1982 N=30,n=5 random starts; ~85% assigned, ~10% meaningless, ~5% near assigned",
        "clipped": "Hopfield 1982 clipped T_ij: N=100,n=9 similar error to ordinary n=12",
        "one_way_synapses": "Hopfield 1982 one ij connection with T_ji=0: soft degradation and ~1/sqrt(2) SNR decrease",
        "close_memories": "Hopfield 1982 N=100,n=8 close pair distances 30,20,10: stable, displaced, fused",
        "familiarity_overload": "Hopfield 1982 N=100,n=500 overload: familiar starts have lower early processing rate",
        "clamped_bits": "Hopfield 1982 content-addressable memory suggestion: hold known bits fixed while unknown bits adjust",
        "modern_update": "Ramsauer et al. continuous modern Hopfield: xi_new = X softmax(beta X^T xi), attention equivalence",
    }


def _l2_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64), axis=-1)


def _row_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(n, eps)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64)
    z = z - np.max(z, axis=axis, keepdims=True)
    z = np.clip(z, -80.0, 80.0)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), _EPS)


def _binary_pm1(x: Any) -> np.ndarray:
    arr = np.asarray(x)
    if np.all(np.isin(arr, [-1, 1])):
        return arr.astype(np.int8, copy=False)
    if np.all(np.isin(arr, [0, 1])):
        return (2 * arr - 1).astype(np.int8, copy=False)
    return np.where(arr >= 0, 1, -1).astype(np.int8)


def _hamming_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    A = np.asarray(a)
    B = np.asarray(b)
    return np.sum(A != B, axis=-1)


def _nearest_pm1(queries: np.ndarray, patterns: np.ndarray, *, include_complements: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Q = _binary_pm1(queries)
    P = _binary_pm1(patterns)
    if Q.ndim == 1:
        Q = Q.reshape(1, -1)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    candidates = P
    candidate_idx = np.arange(P.shape[0], dtype=np.int64)
    candidate_sign = np.ones((P.shape[0],), dtype=np.int8)
    if include_complements:
        candidates = np.concatenate([P, -P], axis=0)
        candidate_idx = np.concatenate([candidate_idx, candidate_idx], axis=0)
        candidate_sign = np.concatenate([candidate_sign, -candidate_sign], axis=0)
    d = np.sum(Q[:, None, :] != candidates[None, :, :], axis=-1)
    pos = np.argmin(d, axis=1)
    return candidate_idx[pos], candidate_sign[pos], d[np.arange(Q.shape[0]), pos]


@contextmanager
def _timer() -> Iterable[Callable[[], float]]:
    start = time.perf_counter()
    yield lambda: float(time.perf_counter() - start)


# =============================================================================
# Configuration and result containers
# =============================================================================


@dataclass
class BenchmarkConfig:
    profile: str = "standard"
    suite: str = "all"
    seed: int = 2027
    output_dir: str = "hopfield_benchmark_out"
    plots: bool = False
    fail_fast: bool = False
    verbose: bool = True

    # Monte Carlo controls. Profile-specific defaults are applied below.
    trials: Optional[int] = None
    classical_repeats: Optional[int] = None
    modern_repeats: Optional[int] = None

    # Classical paper-like sizes.
    classical_memory_N: int = 100
    classical_memory_loads: Tuple[int, ...] = (5, 10, 15)
    classical_basin_N: int = 30
    classical_basin_P: int = 5
    classical_basin_distances: Tuple[int, ...] = tuple(range(0, 13))
    classical_close_N: int = 100
    classical_close_P: int = 8
    classical_close_distances: Tuple[int, ...] = (30, 20, 10)
    classical_familiarity_N: int = 100
    classical_familiarity_P: int = 500

    # Modern continuous Hopfield controls.
    modern_dims: Tuple[int, ...] = (20, 40, 75)
    modern_load_factors: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
    modern_beta: float = 1.0
    modern_radius_k: float = 1.0
    modern_noise_fraction: float = 0.05

    # Tensorized controls.
    tensorized_dim: int = 64
    tensorized_memory_size: int = 128
    tensorized_associative_dim: int = 32
    tensorized_tt_max_bond_dim: int = 16

    def normalized(self) -> "BenchmarkConfig":
        cfg = dataclasses.replace(self)
        cfg.profile = str(cfg.profile or "standard").lower().strip()
        if cfg.profile not in {"smoke", "standard", "paper", "exhaustive"}:
            raise ValueError("profile must be one of: smoke, standard, paper, exhaustive")
        cfg.suite = str(cfg.suite or "all").lower().strip()
        if cfg.suite not in {"all", "classical", "modern", "tensorized", "comparison", "smoke"}:
            raise ValueError("suite must be one of: all, classical, modern, tensorized, comparison, smoke")

        if cfg.profile == "smoke" or cfg.suite == "smoke":
            cfg.trials = 12 if cfg.trials is None else int(cfg.trials)
            cfg.classical_repeats = 2 if cfg.classical_repeats is None else int(cfg.classical_repeats)
            cfg.modern_repeats = 2 if cfg.modern_repeats is None else int(cfg.modern_repeats)
            cfg.classical_memory_loads = (3, 5)
            cfg.classical_basin_distances = (0, 2, 5, 8)
            cfg.classical_close_distances = (20, 10)
            cfg.classical_familiarity_P = 120
            cfg.modern_dims = (12, 20)
            cfg.modern_load_factors = (0.5, 1.0, 2.0)
            cfg.tensorized_dim = 32
            cfg.tensorized_memory_size = 48
            cfg.tensorized_associative_dim = 16
        elif cfg.profile == "standard":
            # Standard should finish comfortably on a laptop while preserving
            # Monte Carlo uncertainty estimates. Use --profile paper or explicit
            # --trials/--classical-repeats for higher precision reproduction.
            cfg.trials = 32 if cfg.trials is None else int(cfg.trials)
            cfg.classical_repeats = 5 if cfg.classical_repeats is None else int(cfg.classical_repeats)
            cfg.modern_repeats = 6 if cfg.modern_repeats is None else int(cfg.modern_repeats)
        elif cfg.profile == "paper":
            cfg.trials = 256 if cfg.trials is None else int(cfg.trials)
            cfg.classical_repeats = 25 if cfg.classical_repeats is None else int(cfg.classical_repeats)
            cfg.modern_repeats = 16 if cfg.modern_repeats is None else int(cfg.modern_repeats)
        elif cfg.profile == "exhaustive":
            cfg.trials = 1024 if cfg.trials is None else int(cfg.trials)
            cfg.classical_repeats = 100 if cfg.classical_repeats is None else int(cfg.classical_repeats)
            cfg.modern_repeats = 40 if cfg.modern_repeats is None else int(cfg.modern_repeats)

        cfg.trials = int(max(1, cfg.trials or 1))
        cfg.classical_repeats = int(max(1, cfg.classical_repeats or 1))
        cfg.modern_repeats = int(max(1, cfg.modern_repeats or 1))
        cfg.output_dir = str(Path(cfg.output_dir).expanduser())
        return cfg


@dataclass
class BenchmarkRecord:
    suite: str
    name: str
    status: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    parameters: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    seed: Optional[int] = None
    error: Optional[str] = None


@dataclass
class BenchmarkRun:
    version: str
    config: Dict[str, Any]
    environment: Dict[str, Any]
    records: List[BenchmarkRecord]
    started_at: str
    ended_at: str
    elapsed_s: float


# =============================================================================
# Environment and module status
# =============================================================================


def environment_report() -> Dict[str, Any]:
    tn_status: Dict[str, Any]
    try:
        tn_mod = importlib.import_module("tn")
        tn_status = tn_mod.optional_backend_status() if hasattr(tn_mod, "optional_backend_status") else {
            "available": True,
            "module": getattr(tn_mod, "__file__", ""),
            "version": getattr(tn_mod, "TN_VERSION", "unknown"),
        }
    except Exception as exc:
        tn_status = {"available": False, "error": repr(exc)}

    hebbian_status: Dict[str, Any]
    try:
        hebb = importlib.import_module("hebbian")
        hebbian_status = {
            "available": True,
            "module": getattr(hebb, "__file__", ""),
            "version": getattr(hebb, "HEBBIAN_VERSION", "unknown"),
        }
    except Exception as exc:
        hebbian_status = {"available": False, "error": repr(exc)}

    return {
        "benchmark_version": BENCHMARK_VERSION,
        "source_anchors": _hopfield_1982_source_anchors(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "cwd": str(Path.cwd()),
        "script": str(Path(__file__).resolve()) if "__file__" in globals() else "",
        "hopfield_status": hf.hopfield_status() if hasattr(hf, "hopfield_status") else {"available": True},
        "tn_status": tn_status,
        "hebbian_status": hebbian_status,
    }


# =============================================================================
# Classical Hopfield benchmark tests
# =============================================================================


def _build_classical(patterns: np.ndarray, *, seed: int, max_sweeps: int = 30, symmetric: bool = True) -> Any:
    cfg = hf.ClassicalHopfieldConfig(
        dim=int(patterns.shape[1]),
        seed=int(seed),
        update_mode="async",
        max_sweeps=int(max_sweeps),
        tie_break="keep",
        normalize_weights=False,
        zero_diagonal=True,
        symmetric=bool(symmetric),
    )
    return hf.ClassicalHopfieldNetwork(cfg, patterns=patterns)


def classical_memory_stability(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "classical_memory_stability")
    with _timer() as elapsed:
        rows: List[Dict[str, Any]] = []
        for P in cfg.classical_memory_loads:
            exact_rates: List[float] = []
            bit_error_rates: List[float] = []
            convergence_rates: List[float] = []
            sweeps: List[float] = []
            for rep in range(cfg.classical_repeats):
                rep_seed = _stable_seed(seed, P, rep)
                patterns = hf.generate_binary_patterns(P, cfg.classical_memory_N, seed=rep_seed)
                net = _build_classical(patterns, seed=_stable_seed(rep_seed, "net"), max_sweeps=40)
                exact = 0
                bit_errors = 0
                converged = 0
                sweep_rep: List[int] = []
                for mu, pat in enumerate(patterns):
                    res = net.run(pat)
                    exact += int(np.array_equal(res.final_state, pat))
                    bit_errors += int(np.sum(res.final_state != pat))
                    converged += int(res.converged)
                    sweep_rep.append(int(res.num_sweeps))
                exact_rates.append(exact / float(P))
                bit_error_rates.append(bit_errors / float(P * cfg.classical_memory_N))
                convergence_rates.append(converged / float(P))
                sweeps.append(float(np.mean(sweep_rep)))
            eq10_p = _hopfield_1982_eq10_single_bit_error(cfg.classical_memory_N, int(P))
            eq10_exact = _hopfield_1982_predicted_exact_probability(cfg.classical_memory_N, int(P))
            rows.append({
                "N": cfg.classical_memory_N,
                "P": int(P),
                "load_alpha": float(P / cfg.classical_memory_N),
                "exact_recall_rate_mean": _mean(exact_rates),
                "exact_recall_rate_ci95": _sem95(exact_rates),
                "bit_error_rate_mean": _mean(bit_error_rates),
                "bit_error_rate_ci95": _sem95(bit_error_rates),
                "convergence_rate_mean": _mean(convergence_rates),
                "mean_sweeps": _mean(sweeps),
                "paper_eq10_predicted_single_bit_error": eq10_p,
                "paper_eq10_predicted_exact_recall_independent_bits": eq10_exact,
                "paper_reported_exact_recall_for_N100_P10": 0.6 if int(P) == 10 and int(cfg.classical_memory_N) == 100 else None,
                "paper_reported_predicted_exact_for_N100_P10": 0.40 if int(P) == 10 and int(cfg.classical_memory_N) == 100 else None,
                "delta_vs_eq10_exact_probability": _mean(exact_rates) - eq10_exact,
            })
        return BenchmarkRecord(
            suite="classical",
            name="memory_stability_1982_fig2_like",
            status="ok",
            metrics={"rows": rows},
            parameters={
                "N": cfg.classical_memory_N,
                "loads": list(cfg.classical_memory_loads),
                "repeats": cfg.classical_repeats,
                "update": "asynchronous random sweeps",
                "paper_anchor": _hopfield_1982_source_anchors()["fig2_stability"],
                "eq10_anchor": "Hopfield 1982 Eq.10 Gaussian cross-talk estimate",
            },
            notes=[
                "Starts exactly at each stored pattern and measures whether the pattern is a stable attractor.",
                "This is the direct binary analogue of the original paper's N=100, n=5/10/15 stability experiment.",
            ],
            elapsed_s=elapsed(),
            seed=seed,
        )


def classical_basin_of_attraction(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "classical_basin_of_attraction")
    with _timer() as elapsed:
        rng = np.random.default_rng(seed)
        rows: List[Dict[str, Any]] = []
        for d in cfg.classical_basin_distances:
            successes = 0
            exact_target = 0
            total = 0
            bit_error_rates: List[float] = []
            sweeps: List[int] = []
            for rep in range(cfg.classical_repeats):
                rep_seed = _stable_seed(seed, d, rep)
                patterns = hf.generate_binary_patterns(cfg.classical_basin_P, cfg.classical_basin_N, seed=rep_seed)
                net = _build_classical(patterns, seed=_stable_seed(rep_seed, "net"), max_sweeps=40)
                for t in range(cfg.trials):
                    mu = int(rng.integers(0, cfg.classical_basin_P))
                    cue = hf.corrupt_binary_patterns(patterns[mu], int(d), seed=_stable_seed(rep_seed, "cue", t)).reshape(-1)
                    nearest_idx, _, _ = _nearest_pm1(cue, patterns, include_complements=False)
                    res = net.run(cue)
                    final_idx, final_sign, _ = _nearest_pm1(res.final_state, patterns, include_complements=True)
                    successes += int(int(final_idx[0]) == int(nearest_idx[0]) and int(final_sign[0]) == 1)
                    exact_target += int(np.array_equal(res.final_state, patterns[mu]))
                    total += 1
                    bit_error_rates.append(float(np.mean(res.final_state != patterns[mu])))
                    sweeps.append(int(res.num_sweeps))
            rows.append({
                "N": cfg.classical_basin_N,
                "P": cfg.classical_basin_P,
                "corruption_distance": int(d),
                "nearest_memory_success_rate": float(successes / max(total, 1)),
                "nearest_memory_success_ci95": _rate_ci95(successes, total),
                "exact_original_success_rate": float(exact_target / max(total, 1)),
                "mean_bit_error_to_original": _mean(bit_error_rates),
                "mean_sweeps": float(np.mean(sweeps) if sweeps else 0.0),
                "trials": int(total),
            })
        return BenchmarkRecord(
            suite="classical",
            name="basin_of_attraction_corrupted_cues",
            status="ok",
            metrics={"rows": rows},
            parameters={
                "N": cfg.classical_basin_N,
                "P": cfg.classical_basin_P,
                "distances": list(cfg.classical_basin_distances),
                "trials_per_distance_per_repeat": cfg.trials,
                "repeats": cfg.classical_repeats,
            },
            notes=["Measures retrieval to the nearest stored memory from cues at fixed Hamming distance."],
            elapsed_s=elapsed(),
            seed=seed,
        )


def classical_random_attractors(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "classical_random_attractors")
    with _timer() as elapsed:
        assigned = 0
        complement = 0
        near = 0
        spurious = 0
        total = 0
        sweeps: List[int] = []
        near_radius = max(1, int(round(0.1 * cfg.classical_basin_N)))
        for rep in range(cfg.classical_repeats):
            rep_seed = _stable_seed(seed, rep)
            patterns = hf.generate_binary_patterns(cfg.classical_basin_P, cfg.classical_basin_N, seed=rep_seed)
            net = _build_classical(patterns, seed=_stable_seed(rep_seed, "net"), max_sweeps=40)
            starts = hf.generate_binary_patterns(cfg.trials, cfg.classical_basin_N, seed=_stable_seed(rep_seed, "starts"))
            for s in starts:
                res = net.run(s)
                idx, sign, dist = _nearest_pm1(res.final_state, patterns, include_complements=True)
                is_exact_candidate = int(dist[0]) == 0
                if is_exact_candidate and int(sign[0]) == 1:
                    assigned += 1
                elif is_exact_candidate and int(sign[0]) == -1:
                    complement += 1
                elif int(dist[0]) <= near_radius:
                    near += 1
                else:
                    spurious += 1
                total += 1
                sweeps.append(int(res.num_sweeps))
        return BenchmarkRecord(
            suite="classical",
            name="random_start_attractor_classification",
            status="ok",
            metrics={
                "assigned_stored_rate": assigned / max(total, 1),
                "assigned_complement_rate": complement / max(total, 1),
                "assigned_total_rate": (assigned + complement) / max(total, 1),
                "near_assigned_rate": near / max(total, 1),
                "spurious_rate": spurious / max(total, 1),
                "mean_sweeps": float(np.mean(sweeps) if sweeps else 0.0),
                "total_trials": total,
                "near_radius": near_radius,
            },
            parameters={
                "N": cfg.classical_basin_N,
                "P": cfg.classical_basin_P,
                "repeats": cfg.classical_repeats,
                "trials_per_repeat": cfg.trials,
            },
            notes=["Classifies fixed points reached from iid random starts as stored, complement, near, or spurious."],
            elapsed_s=elapsed(),
            seed=seed,
        )


def _make_close_pair_patterns(N: int, P: int, distance: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = hf.generate_binary_patterns(1, N, seed=_stable_seed(seed, "base")).reshape(-1)
    close = np.array(base, copy=True)
    idx = rng.choice(N, size=int(np.clip(distance, 0, N)), replace=False)
    close[idx] *= -1
    rest = hf.generate_binary_patterns(max(0, P - 2), N, seed=_stable_seed(seed, "rest"))
    return np.concatenate([base.reshape(1, -1), close.reshape(1, -1), rest], axis=0).astype(np.int8)


def classical_close_memory_confusion(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "classical_close_memory_confusion")
    with _timer() as elapsed:
        rows: List[Dict[str, Any]] = []
        for d in cfg.classical_close_distances:
            both_stable = 0
            one_or_both_unstable = 0
            fused = 0
            displaced_distances: List[float] = []
            total = 0
            for rep in range(cfg.classical_repeats):
                rep_seed = _stable_seed(seed, d, rep)
                patterns = _make_close_pair_patterns(cfg.classical_close_N, cfg.classical_close_P, int(d), rep_seed)
                net = _build_classical(patterns, seed=_stable_seed(rep_seed, "net"), max_sweeps=60)
                r0 = net.run(patterns[0])
                r1 = net.run(patterns[1])
                stable0 = np.array_equal(r0.final_state, patterns[0])
                stable1 = np.array_equal(r1.final_state, patterns[1])
                both_stable += int(stable0 and stable1)
                one_or_both_unstable += int(not (stable0 and stable1))
                fused += int(np.array_equal(r0.final_state, r1.final_state) or np.array_equal(r0.final_state, -r1.final_state))
                displaced_distances.append(float(0.5 * (np.sum(r0.final_state != patterns[0]) + np.sum(r1.final_state != patterns[1]))))
                total += 1
            rows.append({
                "N": cfg.classical_close_N,
                "P": cfg.classical_close_P,
                "pair_hamming_distance": int(d),
                "both_exactly_stable_rate": both_stable / max(total, 1),
                "one_or_both_unstable_rate": one_or_both_unstable / max(total, 1),
                "fused_or_complement_fused_rate": fused / max(total, 1),
                "mean_pair_displacement_bits": _mean(displaced_distances),
                "repeats": total,
            })
        return BenchmarkRecord(
            suite="classical",
            name="close_memory_confusion_fusion",
            status="ok",
            metrics={"rows": rows},
            parameters={
                "N": cfg.classical_close_N,
                "P": cfg.classical_close_P,
                "pair_distances": list(cfg.classical_close_distances),
            },
            notes=["Stores one close pair plus random distractors and measures whether the two minima remain distinct."],
            elapsed_s=elapsed(),
            seed=seed,
        )


def classical_clipped_synapses(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "classical_clipped_synapses")
    with _timer() as elapsed:
        rows: List[Dict[str, Any]] = []
        for P, mode in [(9, "clipped_pm1"), (12, "ordinary")]:
            exact_rates: List[float] = []
            bit_errors: List[float] = []
            for rep in range(cfg.classical_repeats):
                rep_seed = _stable_seed(seed, P, mode, rep)
                patterns = hf.generate_binary_patterns(P, cfg.classical_memory_N, seed=rep_seed)
                net = _build_classical(patterns, seed=_stable_seed(rep_seed, "net"), max_sweeps=40)
                if mode == "clipped_pm1":
                    W = np.sign(net.W)
                    np.fill_diagonal(W, 0.0)
                    net = hf.ClassicalHopfieldNetwork(net.config, patterns=patterns, weights=W, thresholds=net.thresholds)
                finals = net.recall(patterns)
                exact_rates.append(float(np.mean(np.all(finals == patterns, axis=1))))
                bit_errors.append(float(np.mean(finals != patterns)))
            rows.append({
                "N": cfg.classical_memory_N,
                "P": P,
                "mode": mode,
                "exact_recall_rate_mean": _mean(exact_rates),
                "exact_recall_rate_ci95": _sem95(exact_rates),
                "bit_error_rate_mean": _mean(bit_errors),
                "bit_error_rate_ci95": _sem95(bit_errors),
            })
        return BenchmarkRecord(
            suite="classical",
            name="clipped_binary_synapses",
            status="ok",
            metrics={"rows": rows},
            parameters={"N": cfg.classical_memory_N, "repeats": cfg.classical_repeats},
            notes=["Compares sign-clipped synapses at P=9 to ordinary Hebbian synapses at P=12."],
            elapsed_s=elapsed(),
            seed=seed,
        )


def _simulate_general_binary_network(
    W: np.ndarray,
    x0: np.ndarray,
    *,
    seed: int,
    max_sweeps: int = 50,
    async_update: bool = True,
) -> Dict[str, Any]:
    """Simulate a generic binary recurrent network and detect fixed/cyclic behavior."""
    rng = np.random.default_rng(seed)
    W = np.asarray(W, dtype=np.float64)
    x = _binary_pm1(x0).reshape(-1).copy()
    N = int(x.size)
    seen: Dict[bytes, int] = {x.tobytes(): 0}
    for sweep in range(1, int(max_sweeps) + 1):
        old = x.copy()
        if async_update:
            for i in rng.permutation(N):
                h = float(W[int(i)] @ x.astype(np.float64))
                if h > 0.0:
                    x[int(i)] = 1
                elif h < 0.0:
                    x[int(i)] = -1
        else:
            h = W @ x.astype(np.float64)
            x = np.where(h >= 0.0, 1, -1).astype(np.int8)
        key = x.tobytes()
        if np.array_equal(x, old):
            return {"kind": "fixed", "sweeps": sweep, "cycle_length": 1}
        if key in seen:
            return {"kind": "cycle", "sweeps": sweep, "cycle_length": int(sweep - seen[key])}
        seen[key] = sweep
    return {"kind": "unresolved", "sweeps": int(max_sweeps), "cycle_length": None}


def classical_symmetric_vs_asymmetric_dynamics(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "classical_symmetric_vs_asymmetric_dynamics")
    with _timer() as elapsed:
        rows: List[Dict[str, Any]] = []
        N = cfg.classical_basin_N
        for mode in ["symmetric", "asymmetric"]:
            fixed = 0
            cycle = 0
            unresolved = 0
            cycle_lengths: List[int] = []
            sweeps: List[int] = []
            total = 0
            for rep in range(cfg.classical_repeats):
                rng = np.random.default_rng(_stable_seed(seed, mode, rep))
                A = rng.choice([-1.0, 1.0], size=(N, N))
                np.fill_diagonal(A, 0.0)
                W = 0.5 * (A + A.T) if mode == "symmetric" else A
                starts = hf.generate_binary_patterns(cfg.trials, N, seed=_stable_seed(seed, mode, "starts", rep))
                for t, s in enumerate(starts):
                    res = _simulate_general_binary_network(
                        W,
                        s,
                        seed=_stable_seed(seed, mode, rep, t),
                        max_sweeps=50,
                        async_update=True,
                    )
                    total += 1
                    fixed += int(res["kind"] == "fixed")
                    cycle += int(res["kind"] == "cycle")
                    unresolved += int(res["kind"] == "unresolved")
                    if res.get("cycle_length") not in (None, 1):
                        cycle_lengths.append(int(res["cycle_length"]))
                    sweeps.append(int(res["sweeps"]))
            rows.append({
                "mode": mode,
                "N": N,
                "fixed_rate": fixed / max(total, 1),
                "cycle_rate": cycle / max(total, 1),
                "unresolved_rate": unresolved / max(total, 1),
                "mean_cycle_length_nonfixed": float(np.mean(cycle_lengths) if cycle_lengths else 0.0),
                "mean_sweeps": float(np.mean(sweeps) if sweeps else 0.0),
                "trials": total,
            })
        return BenchmarkRecord(
            suite="classical",
            name="symmetric_vs_asymmetric_random_dynamics",
            status="ok",
            metrics={"rows": rows},
            parameters={"N": N, "repeats": cfg.classical_repeats, "trials_per_repeat": cfg.trials},
            notes=["Symmetric recurrent weights should converge; asymmetric weights may enter cycles or unresolved wandering."],
            elapsed_s=elapsed(),
            seed=seed,
        )


def _one_async_sweep_flip_fraction(net: Any, x0: np.ndarray, *, seed: int) -> float:
    rng = np.random.default_rng(seed)
    x = _binary_pm1(x0).reshape(-1).copy()
    flips = 0
    for i in rng.permutation(x.size):
        old = int(x[int(i)])
        h = float(net.W[int(i)] @ x.astype(np.float64) - net.thresholds[int(i)])
        if h > 0.0:
            x[int(i)] = 1
        elif h < 0.0:
            x[int(i)] = -1
        flips += int(int(x[int(i)]) != old)
    return float(flips / max(1, x.size))


def classical_familiarity_overload(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "classical_familiarity_overload")
    with _timer() as elapsed:
        familiar_rates: List[float] = []
        unfamiliar_rates: List[float] = []
        stable_exact_rates: List[float] = []
        for rep in range(cfg.classical_repeats):
            rep_seed = _stable_seed(seed, rep)
            patterns = hf.generate_binary_patterns(cfg.classical_familiarity_P, cfg.classical_familiarity_N, seed=rep_seed)
            net = _build_classical(patterns, seed=_stable_seed(rep_seed, "net"), max_sweeps=5)
            rng = np.random.default_rng(_stable_seed(rep_seed, "sample"))
            fam_idx = rng.choice(cfg.classical_familiarity_P, size=min(cfg.trials, cfg.classical_familiarity_P), replace=False)
            unfamiliar = hf.generate_binary_patterns(len(fam_idx), cfg.classical_familiarity_N, seed=_stable_seed(rep_seed, "unfamiliar"))
            exact_stable = 0
            for j, idx in enumerate(fam_idx):
                familiar_rates.append(_one_async_sweep_flip_fraction(net, patterns[int(idx)], seed=_stable_seed(rep_seed, "fam", j)))
                exact_stable += int(np.array_equal(net.run(patterns[int(idx)], max_sweeps=3).final_state, patterns[int(idx)]))
            for j, u in enumerate(unfamiliar):
                unfamiliar_rates.append(_one_async_sweep_flip_fraction(net, u, seed=_stable_seed(rep_seed, "unfam", j)))
            stable_exact_rates.append(exact_stable / float(max(1, len(fam_idx))))
        fam_mean = _mean(familiar_rates)
        unfam_mean = _mean(unfamiliar_rates)
        pooled_std = math.sqrt(0.5 * (_std(familiar_rates) ** 2 + _std(unfamiliar_rates) ** 2)) if familiar_rates and unfamiliar_rates else 0.0
        return BenchmarkRecord(
            suite="classical",
            name="familiarity_recognition_overload",
            status="ok",
            metrics={
                "N": cfg.classical_familiarity_N,
                "P": cfg.classical_familiarity_P,
                "overload_factor_vs_0_2N": float(cfg.classical_familiarity_P / max(1.0, 0.2 * cfg.classical_familiarity_N)),
                "familiar_first_sweep_flip_fraction_mean": fam_mean,
                "familiar_first_sweep_flip_fraction_ci95": _sem95(familiar_rates),
                "unfamiliar_first_sweep_flip_fraction_mean": unfam_mean,
                "unfamiliar_first_sweep_flip_fraction_ci95": _sem95(unfamiliar_rates),
                "flip_fraction_gap_unfamiliar_minus_familiar": float(unfam_mean - fam_mean),
                "flip_fraction_dprime": float((unfam_mean - fam_mean) / max(pooled_std, _EPS)),
                "short_run_exact_stability_rate_mean": _mean(stable_exact_rates),
            },
            parameters={"N": cfg.classical_familiarity_N, "P": cfg.classical_familiarity_P, "repeats": cfg.classical_repeats},
            notes=["Overloaded network test: exact memories need not be stable, but familiar starts should produce lower early update rates."],
            elapsed_s=elapsed(),
            seed=seed,
        )

def classical_one_way_synapse_degradation(cfg: BenchmarkConfig) -> BenchmarkRecord:
    """Hopfield 1982 one-way synapse degradation experiment.

    Starting from a symmetric Hebbian memory matrix, retain only one directed
    connection for each nonzero unordered pair.  This reproduces the paper's
    question whether reciprocal T_ij=T_ji is essential, while scoring exact
    recall and bit error relative to the ordinary symmetric baseline.
    """
    seed = _stable_seed(cfg.seed, "classical_one_way_synapse_degradation")
    with _timer() as elapsed:
        rows: List[Dict[str, Any]] = []
        loads = list(cfg.classical_memory_loads)
        N = cfg.classical_memory_N
        for P in loads:
            baseline_exact: List[float] = []
            directed_exact: List[float] = []
            baseline_ber: List[float] = []
            directed_ber: List[float] = []
            corrupted_baseline_success: List[float] = []
            corrupted_directed_success: List[float] = []
            for rep in range(cfg.classical_repeats):
                rep_seed = _stable_seed(seed, P, rep)
                patterns = hf.generate_binary_patterns(P, N, seed=rep_seed)
                base = _build_classical(patterns, seed=_stable_seed(rep_seed, "base"), max_sweeps=50)
                rng = np.random.default_rng(_stable_seed(rep_seed, "orientation"))
                Wd = np.zeros_like(np.asarray(base.W, dtype=np.float64))
                for i in range(N):
                    for j in range(i + 1, N):
                        if base.W[i, j] == 0:
                            continue
                        if rng.random() < 0.5:
                            Wd[i, j] = base.W[i, j]
                        else:
                            Wd[j, i] = base.W[j, i]
                directed = hf.ClassicalHopfieldNetwork(base.config, patterns=patterns, weights=Wd, thresholds=base.thresholds)
                b_final = base.recall(patterns)
                d_final = directed.recall(patterns)
                baseline_exact.append(float(np.mean(np.all(b_final == patterns, axis=1))))
                directed_exact.append(float(np.mean(np.all(d_final == patterns, axis=1))))
                baseline_ber.append(float(np.mean(b_final != patterns)))
                directed_ber.append(float(np.mean(d_final != patterns)))

                cb = 0
                cd = 0
                total = 0
                max_trials = min(cfg.trials, max(1, 4 * P))
                for t in range(max_trials):
                    mu = int(rng.integers(0, P))
                    dist = min(5, N)
                    cue = hf.corrupt_binary_patterns(patterns[mu], dist, seed=_stable_seed(rep_seed, "cue", t)).reshape(-1)
                    rb = base.run(cue)
                    rd = directed.run(cue)
                    cb += int(np.array_equal(rb.final_state, patterns[mu]))
                    cd += int(np.array_equal(rd.final_state, patterns[mu]))
                    total += 1
                corrupted_baseline_success.append(cb / max(total, 1))
                corrupted_directed_success.append(cd / max(total, 1))
            rows.append({
                "N": int(N),
                "P": int(P),
                "load_alpha": float(P / max(1, N)),
                "ordinary_exact_recall_mean": _mean(baseline_exact),
                "one_way_exact_recall_mean": _mean(directed_exact),
                "ordinary_bit_error_rate_mean": _mean(baseline_ber),
                "one_way_bit_error_rate_mean": _mean(directed_ber),
                "ordinary_corrupted_d5_success_mean": _mean(corrupted_baseline_success),
                "one_way_corrupted_d5_success_mean": _mean(corrupted_directed_success),
                "delta_exact_one_way_minus_ordinary": _mean(directed_exact) - _mean(baseline_exact),
                "paper_expected_snr_factor_one_way": float(1.0 / math.sqrt(2.0)),
            })
        return BenchmarkRecord(
            suite="classical",
            name="one_way_synapse_soft_degradation",
            status="ok",
            metrics={"rows": rows},
            parameters={
                "N": N,
                "loads": loads,
                "repeats": cfg.classical_repeats,
                "paper_anchor": _hopfield_1982_source_anchors()["one_way_synapses"],
            },
            notes=[
                "Retains only one directed connection per unordered pair from the symmetric Hebbian matrix.",
                "The original paper reports increased errors but soft, not catastrophic, degradation.",
            ],
            elapsed_s=elapsed(),
            seed=seed,
        )


def _run_clamped_async(net: Any, x0: np.ndarray, clamp_mask: np.ndarray, *, seed: int, max_sweeps: int = 60) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = _binary_pm1(x0).reshape(-1).copy()
    clamp = np.asarray(clamp_mask, dtype=bool).reshape(-1)
    N = int(x.size)
    for _ in range(int(max_sweeps)):
        old = x.copy()
        for i in rng.permutation(N):
            if clamp[int(i)]:
                continue
            h = float(net.W[int(i)] @ x.astype(np.float64) - net.thresholds[int(i)])
            if h > 0.0:
                x[int(i)] = 1
            elif h < 0.0:
                x[int(i)] = -1
        if np.array_equal(x, old):
            break
    return x.astype(np.int8, copy=False)


def classical_clamped_partial_completion(cfg: BenchmarkConfig) -> BenchmarkRecord:
    """Content-addressable reconstruction with known bits clamped.

    This implements the paper's suggested silicon-CAM variant: hold known bits
    fixed while the unknown bits adjust.  Scores recovery of masked bits from
    partially specified cues.
    """
    seed = _stable_seed(cfg.seed, "classical_clamped_partial_completion")
    with _timer() as elapsed:
        N = cfg.classical_memory_N
        P = min(10, max(2, int(max(cfg.classical_memory_loads))))
        known_fracs = (0.2, 0.35, 0.5, 0.65, 0.8) if cfg.profile != "smoke" else (0.35, 0.65)
        rows: List[Dict[str, Any]] = []
        for known_frac in known_fracs:
            unknown_accs: List[float] = []
            exacts: List[float] = []
            unclamped_exacts: List[float] = []
            for rep in range(cfg.classical_repeats):
                rep_seed = _stable_seed(seed, known_frac, rep)
                rng = np.random.default_rng(rep_seed)
                patterns = hf.generate_binary_patterns(P, N, seed=rep_seed)
                net = _build_classical(patterns, seed=_stable_seed(rep_seed, "net"), max_sweeps=60)
                trials = min(cfg.trials, max(1, 4 * P))
                unk_ok = 0
                unk_total = 0
                exact = 0
                unexact = 0
                for t in range(trials):
                    mu = int(rng.integers(0, P))
                    target = patterns[mu]
                    known_k = int(np.clip(round(float(known_frac) * N), 1, N))
                    known_idx = rng.choice(N, size=known_k, replace=False)
                    clamp_mask = np.zeros((N,), dtype=bool)
                    clamp_mask[known_idx] = True
                    cue = hf.generate_binary_patterns(1, N, seed=_stable_seed(rep_seed, "unknown_init", t)).reshape(-1)
                    cue[clamp_mask] = target[clamp_mask]
                    final = _run_clamped_async(net, cue, clamp_mask, seed=_stable_seed(rep_seed, "clamped", t), max_sweeps=60)
                    free_mask = ~clamp_mask
                    unk_ok += int(np.sum(final[free_mask] == target[free_mask]))
                    unk_total += int(np.sum(free_mask))
                    exact += int(np.array_equal(final, target))
                    # Control: same cue without clamping.
                    rfree = net.run(cue, max_sweeps=60)
                    unexact += int(np.array_equal(rfree.final_state, target))
                unknown_accs.append(unk_ok / max(1, unk_total))
                exacts.append(exact / max(1, trials))
                unclamped_exacts.append(unexact / max(1, trials))
            rows.append({
                "N": int(N),
                "P": int(P),
                "known_fraction": float(known_frac),
                "unknown_bit_accuracy_mean": _mean(unknown_accs),
                "unknown_bit_accuracy_ci95": _sem95(unknown_accs),
                "exact_completion_rate_mean": _mean(exacts),
                "unclamped_control_exact_rate_mean": _mean(unclamped_exacts),
                "delta_clamped_minus_unclamped_exact": _mean(exacts) - _mean(unclamped_exacts),
            })
        return BenchmarkRecord(
            suite="classical",
            name="clamped_partial_cue_completion",
            status="ok",
            metrics={"rows": rows},
            parameters={
                "N": N,
                "P": P,
                "known_fractions": list(known_fracs),
                "paper_anchor": _hopfield_1982_source_anchors()["clamped_bits"],
            },
            notes=["Known cue bits are held fixed; unknown bits are asynchronously updated until convergence."],
            elapsed_s=elapsed(),
            seed=seed,
        )


def classical_correlated_memory_completion(cfg: BenchmarkConfig) -> BenchmarkRecord:
    """Generalization/completion from correlated memories.

    Hopfield 1982 notes that average correlations C_ij can complete unknown
    components from a partial new state.  This stress test stores clustered,
    correlated patterns and measures whether a partially observed cluster member
    is completed better than chance.
    """
    seed = _stable_seed(cfg.seed, "classical_correlated_memory_completion")
    with _timer() as elapsed:
        N = cfg.classical_memory_N
        clusters = 4
        per_cluster = 12 if cfg.profile != "smoke" else 5
        noise_levels = (0.05, 0.15, 0.25, 0.35) if cfg.profile != "smoke" else (0.10, 0.25)
        known_frac = 0.5
        rows: List[Dict[str, Any]] = []
        for noise in noise_levels:
            accs: List[float] = []
            exacts: List[float] = []
            cluster_ok: List[float] = []
            for rep in range(cfg.classical_repeats):
                rep_seed = _stable_seed(seed, noise, rep)
                rng = np.random.default_rng(rep_seed)
                prototypes = hf.generate_binary_patterns(clusters, N, seed=_stable_seed(rep_seed, "proto"))
                pats: List[np.ndarray] = []
                labels: List[int] = []
                for c in range(clusters):
                    for j in range(per_cluster):
                        dflip = int(round(float(noise) * N))
                        pat = hf.corrupt_binary_patterns(prototypes[c], dflip, seed=_stable_seed(rep_seed, c, j)).reshape(-1)
                        pats.append(pat)
                        labels.append(c)
                patterns = np.asarray(pats, dtype=np.int8)
                labels_arr = np.asarray(labels, dtype=np.int64)
                net = _build_classical(patterns, seed=_stable_seed(rep_seed, "net"), max_sweeps=80)
                trials = min(cfg.trials, max(1, clusters * 4))
                bit_ok = 0
                bit_total = 0
                exact = 0
                cok = 0
                for t in range(trials):
                    idx = int(rng.integers(0, patterns.shape[0]))
                    target = patterns[idx]
                    known_k = int(round(known_frac * N))
                    known_idx = rng.choice(N, size=known_k, replace=False)
                    clamp_mask = np.zeros((N,), dtype=bool)
                    clamp_mask[known_idx] = True
                    cue = hf.generate_binary_patterns(1, N, seed=_stable_seed(rep_seed, "cueinit", t)).reshape(-1)
                    cue[clamp_mask] = target[clamp_mask]
                    final = _run_clamped_async(net, cue, clamp_mask, seed=_stable_seed(rep_seed, "run", t), max_sweeps=80)
                    free_mask = ~clamp_mask
                    bit_ok += int(np.sum(final[free_mask] == target[free_mask]))
                    bit_total += int(np.sum(free_mask))
                    exact += int(np.array_equal(final, target))
                    nearest_idx, sign, _ = _nearest_pm1(final, patterns, include_complements=False)
                    cok += int(labels_arr[int(nearest_idx[0])] == labels_arr[idx] and int(sign[0]) == 1)
                accs.append(bit_ok / max(1, bit_total))
                exacts.append(exact / max(1, trials))
                cluster_ok.append(cok / max(1, trials))
            rows.append({
                "N": int(N),
                "patterns": int(clusters * per_cluster),
                "clusters": int(clusters),
                "per_cluster": int(per_cluster),
                "prototype_noise_fraction": float(noise),
                "known_fraction": known_frac,
                "unknown_bit_accuracy_mean": _mean(accs),
                "exact_pattern_completion_rate_mean": _mean(exacts),
                "nearest_same_cluster_rate_mean": _mean(cluster_ok),
                "chance_same_cluster_rate": float(1.0 / clusters),
            })
        return BenchmarkRecord(
            suite="classical",
            name="correlated_memory_generalization_completion",
            status="ok",
            metrics={"rows": rows},
            parameters={
                "N": N,
                "clusters": clusters,
                "known_fraction": known_frac,
                "paper_anchor": "Hopfield 1982 Eq.11-Eq.12 correlated-memory completion by average correlations",
            },
            notes=["Uses correlated/clustered memories to test completion and categorization rather than iid random recall only."],
            elapsed_s=elapsed(),
            seed=seed,
        )


# =============================================================================
# Modern continuous Hopfield benchmark tests
# =============================================================================


def _random_sphere_patterns(n: int, d: int, *, radius: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(int(n), int(d))).astype(np.float64)
    return _row_normalize(X) * float(radius)


def _build_modern_identity(memory: np.ndarray, *, beta: float, seed: int, num_updates: int = 1) -> Any:
    d = int(memory.shape[1])
    cfg = hf.ModernHopfieldConfig(
        input_dim=d,
        associative_dim=d,
        output_dim=d,
        memory_size=int(memory.shape[0]),
        beta=float(beta),
        num_updates=int(num_updates),
        dtype="float64",
        device="cpu",
        seed=int(seed),
        use_projections=False,
        normalize_queries=False,
        normalize_patterns=False,
        normalize_values=False,
        sanitize_inputs=True,
        tt_backend="dense",
    )
    return hf.TensorizedModernHopfield(cfg, memory_patterns=memory)


def modern_attention_equivalence(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "modern_attention_equivalence")
    with _timer() as elapsed:
        rng = np.random.default_rng(seed)
        d = cfg.tensorized_dim
        a = cfg.tensorized_associative_dim
        n = min(cfg.tensorized_memory_size, 96)
        s = min(17, max(4, cfg.trials // 2))
        queries = rng.normal(0.0, 1.0, size=(s, d))
        memory = rng.normal(0.0, 1.0, size=(n, d))
        model_cfg = hf.ModernHopfieldConfig(
            input_dim=d,
            associative_dim=a,
            output_dim=d,
            memory_size=n,
            beta=1.0 / math.sqrt(max(a, 1)),
            num_updates=1,
            dtype="float64",
            device="cpu",
            seed=seed,
            use_projections=True,
            projection_init_scale=1.0,
            tt_backend="dense",
        )
        model = hf.TensorizedModernHopfield(model_cfg, memory_patterns=memory)
        res = model.associate(queries, return_weights=True, return_logits=True, update_memory=False)
        Q = np.asarray(model.project_queries(queries), dtype=np.float64)
        K = np.asarray(model.project_keys(model.memory), dtype=np.float64)
        V = np.asarray(model.project_values(model.memory), dtype=np.float64)
        logits = float(model.beta) * (Q @ K.T)
        P = _softmax(logits, axis=-1)
        direct = P @ V
        out = np.asarray(res.output, dtype=np.float64)
        weights = np.asarray(res.weights, dtype=np.float64)
        return BenchmarkRecord(
            suite="modern",
            name="attention_equivalence_direct_softmax_qkv",
            status="ok",
            metrics={
                "max_abs_output_error": float(np.max(np.abs(out - direct))),
                "relative_output_error": float(np.linalg.norm(out - direct) / max(np.linalg.norm(direct), _EPS)),
                "max_abs_attention_error": float(np.max(np.abs(weights - P))),
                "query_count": int(s),
                "memory_size": int(n),
                "input_dim": int(d),
                "associative_dim": int(a),
            },
            parameters={"beta": float(model.beta), "use_projections": True, "num_updates": 1},
            notes=["Verifies that TensorizedModernHopfield association is numerically identical to softmax(beta QK^T)V."],
            elapsed_s=elapsed(),
            seed=seed,
        )


def modern_one_update_retrieval(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "modern_one_update_retrieval")
    with _timer() as elapsed:
        rows: List[Dict[str, Any]] = []
        for d in cfg.modern_dims:
            radius = float(cfg.modern_radius_k * math.sqrt(max(1, int(d) - 1)))
            for lf in cfg.modern_load_factors:
                n = max(2, int(round(float(lf) * int(d))))
                accs: List[float] = []
                errors: List[float] = []
                entropies: List[float] = []
                effs: List[float] = []
                sep_mins: List[float] = []
                for rep in range(cfg.modern_repeats):
                    rep_seed = _stable_seed(seed, d, lf, rep)
                    X = _random_sphere_patterns(n, d, radius=radius, seed=rep_seed)
                    model = _build_modern_identity(X, beta=cfg.modern_beta, seed=_stable_seed(rep_seed, "model"), num_updates=1)
                    rng = np.random.default_rng(_stable_seed(rep_seed, "noise"))
                    noise_scale = float(cfg.modern_noise_fraction * radius / math.sqrt(max(1, d)))
                    Q = X + rng.normal(0.0, noise_scale, size=X.shape)
                    res = model.associate(Q, return_weights=True, update_memory=False)
                    W = np.asarray(res.weights, dtype=np.float64)
                    idx = np.argmax(W, axis=-1)
                    Y = np.asarray(res.output, dtype=np.float64)
                    accs.append(float(np.mean(idx == np.arange(n))))
                    errors.append(float(np.mean(_l2_rows(Y, X))))
                    entropy = -np.sum(W * np.log(np.maximum(W, 1e-12)), axis=-1)
                    entropies.append(float(np.mean(entropy)))
                    effs.append(float(np.mean(np.exp(entropy))))
                    sep = model.separation_stats()
                    sep_mins.append(float(sep.separation_min))
                rows.append({
                    "d": int(d),
                    "N_patterns": int(n),
                    "load_factor_N_over_d": float(n / max(1, d)),
                    "radius": radius,
                    "beta": float(cfg.modern_beta),
                    "one_update_argmax_accuracy_mean": _mean(accs),
                    "one_update_argmax_accuracy_ci95": _sem95(accs),
                    "mean_l2_retrieval_error": _mean(errors),
                    "mean_attention_entropy": _mean(entropies),
                    "mean_effective_patterns": _mean(effs),
                    "mean_min_separation": _mean(sep_mins),
                    "repeats": cfg.modern_repeats,
                })
        return BenchmarkRecord(
            suite="modern",
            name="one_update_retrieval_capacity_sweep",
            status="ok",
            metrics={"rows": rows},
            parameters={
                "dims": list(cfg.modern_dims),
                "load_factors": list(cfg.modern_load_factors),
                "beta": cfg.modern_beta,
                "radius_k": cfg.modern_radius_k,
                "noise_fraction": cfg.modern_noise_fraction,
                "repeats": cfg.modern_repeats,
            },
            notes=["Tests one-update retrieval from noisy queries on random sphere patterns."],
            elapsed_s=elapsed(),
            seed=seed,
        )


def modern_separation_error(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "modern_separation_error")
    with _timer() as elapsed:
        d = max(20, int(cfg.modern_dims[-1]))
        radius = float(cfg.modern_radius_k * math.sqrt(max(1, d - 1)))
        # Cosine similarity levels for a designated close pair.  Larger cosine => smaller separation.
        cosines = [0.0, 0.25, 0.5, 0.75, 0.9]
        rows: List[Dict[str, Any]] = []
        for cosv in cosines:
            accs: List[float] = []
            errors0: List[float] = []
            errors1: List[float] = []
            sep0s: List[float] = []
            fused = 0
            total = 0
            for rep in range(cfg.modern_repeats):
                rep_seed = _stable_seed(seed, cosv, rep)
                rng = np.random.default_rng(rep_seed)
                x0 = _random_sphere_patterns(1, d, radius=radius, seed=_stable_seed(rep_seed, "x0")).reshape(-1)
                orth = rng.normal(0.0, 1.0, size=d)
                orth = orth - (orth @ x0) / max(float(x0 @ x0), _EPS) * x0
                orth = orth / max(np.linalg.norm(orth), _EPS) * radius
                x1 = float(cosv) * x0 + math.sqrt(max(0.0, 1.0 - float(cosv) ** 2)) * orth
                rest = _random_sphere_patterns(max(0, 16 - 2), d, radius=radius, seed=_stable_seed(rep_seed, "rest"))
                X = np.concatenate([x0.reshape(1, -1), x1.reshape(1, -1), rest], axis=0)
                model = _build_modern_identity(X, beta=cfg.modern_beta, seed=_stable_seed(rep_seed, "model"), num_updates=1)
                res = model.associate(X[:2], return_weights=True, update_memory=False)
                W = np.asarray(res.weights, dtype=np.float64)
                Y = np.asarray(res.output, dtype=np.float64)
                idx = np.argmax(W, axis=-1)
                accs.append(float(np.mean(idx == np.array([0, 1]))))
                errors0.append(float(np.linalg.norm(Y[0] - X[0])))
                errors1.append(float(np.linalg.norm(Y[1] - X[1])))
                K = X
                sims = K @ K.T
                sep0s.append(float(sims[0, 0] - np.max(sims[0, 1:])))
                fused += int(idx[0] == idx[1])
                total += 1
            rows.append({
                "target_pair_cosine": float(cosv),
                "target_pair_l2_distance": float(radius * math.sqrt(max(0.0, 2.0 - 2.0 * cosv))),
                "mean_pair_separation": _mean(sep0s),
                "argmax_accuracy_mean": _mean(accs),
                "pair_fusion_rate": fused / max(total, 1),
                "mean_error_pattern0": _mean(errors0),
                "mean_error_pattern1": _mean(errors1),
                "d": int(d),
                "N_patterns": 16,
                "beta": cfg.modern_beta,
            })
        return BenchmarkRecord(
            suite="modern",
            name="separation_dependent_retrieval_error",
            status="ok",
            metrics={"rows": rows},
            parameters={"d": d, "radius": radius, "beta": cfg.modern_beta, "repeats": cfg.modern_repeats},
            notes=["Constructs a controlled close pair and measures modern Hopfield confusion as separation shrinks."],
            elapsed_s=elapsed(),
            seed=seed,
        )


def modern_fixed_point_regimes(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "modern_fixed_point_regimes")
    with _timer() as elapsed:
        rng = np.random.default_rng(seed)
        d = max(20, int(cfg.modern_dims[0]))
        radius = math.sqrt(max(1, d - 1))
        n_clusters = 4
        cluster_size = 8
        centers = _random_sphere_patterns(n_clusters, d, radius=radius, seed=_stable_seed(seed, "centers"))
        patterns: List[np.ndarray] = []
        labels: List[int] = []
        for c in range(n_clusters):
            for j in range(cluster_size):
                noise = rng.normal(0.0, 0.06 * radius / math.sqrt(d), size=d)
                patterns.append(centers[c] + noise)
                labels.append(c)
        X = np.asarray(patterns, dtype=np.float64)
        labels_arr = np.asarray(labels, dtype=np.int64)

        regimes: List[Dict[str, Any]] = []
        for regime, beta, query in [
            ("global_averaging_low_beta", 0.01, rng.normal(0.0, 1.0, size=d)),
            ("metastable_cluster_medium_beta", 0.25, centers[0]),
            ("single_pattern_high_beta", 1.0, X[0]),
        ]:
            model = _build_modern_identity(X, beta=beta, seed=_stable_seed(seed, regime), num_updates=1)
            res = model.associate(query, return_weights=True, update_memory=False)
            W = np.asarray(res.weights, dtype=np.float64).reshape(-1)
            entropy = float(-np.sum(W * np.log(np.maximum(W, 1e-12))))
            eff = float(math.exp(entropy))
            max_idx = int(np.argmax(W))
            cluster_masses = [float(np.sum(W[labels_arr == c])) for c in range(n_clusters)]
            regimes.append({
                "regime": regime,
                "beta": float(beta),
                "attention_entropy": entropy,
                "effective_patterns": eff,
                "max_attention": float(np.max(W)),
                "argmax_index": max_idx,
                "argmax_cluster": int(labels_arr[max_idx]),
                "cluster_masses": cluster_masses,
                "largest_cluster_mass": float(max(cluster_masses)),
            })
        return BenchmarkRecord(
            suite="modern",
            name="global_metastable_single_pattern_regimes",
            status="ok",
            metrics={"rows": regimes, "N_patterns": int(X.shape[0]), "d": int(d), "cluster_size": cluster_size},
            parameters={"n_clusters": n_clusters, "cluster_size": cluster_size, "radius": radius},
            notes=["Demonstrates global averaging, cluster/metastable averaging, and single-pattern retrieval by changing beta and query location."],
            elapsed_s=elapsed(),
            seed=seed,
        )


# =============================================================================
# Tensorized and cross-model benchmarks
# =============================================================================


def tensorized_dense_vs_tt_consistency(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "tensorized_dense_vs_tt_consistency")
    with _timer() as elapsed:
        try:
            import tn  # noqa: F401
            tn_available = True
        except Exception as exc:
            return BenchmarkRecord(
                suite="tensorized",
                name="dense_vs_tensortrain_consistency",
                status="skipped",
                metrics={},
                parameters={},
                notes=[f"tn.py unavailable: {exc!r}"],
                elapsed_s=elapsed(),
                seed=seed,
            )
        rng = np.random.default_rng(seed)
        d = int(cfg.tensorized_dim)
        a = int(cfg.tensorized_associative_dim)
        n = int(cfg.tensorized_memory_size)
        qn = min(32, max(4, cfg.trials))
        memory = rng.normal(0.0, 1.0, size=(n, d))
        queries = rng.normal(0.0, 1.0, size=(qn, d))
        model_cfg = hf.ModernHopfieldConfig(
            input_dim=d,
            associative_dim=a,
            output_dim=d,
            memory_size=n,
            beta=1.0 / math.sqrt(max(1, a)),
            num_updates=1,
            dtype="float64",
            device="cpu",
            seed=seed,
            use_projections=True,
            projection_init_scale=1.0,
            tt_backend="dense",
            tt_num_modes=3 if d >= 64 else 2,
            tt_max_bond_dim=int(cfg.tensorized_tt_max_bond_dim),
            tt_energy_tol=0.999999,
            tt_deterministic=True,
            tt_consensus_safe=False,
        )
        model = hf.TensorizedModernHopfield(model_cfg, memory_patterns=memory)
        dense_res = model.associate(queries, return_weights=True, update_memory=False)
        dense_out = np.asarray(dense_res.output, dtype=np.float64)
        reports = model.compress_projections_to_tt()
        tt_res = model.associate(queries, return_weights=True, update_memory=False)
        tt_out = np.asarray(tt_res.output, dtype=np.float64)
        rel = float(np.linalg.norm(tt_out - dense_out) / max(np.linalg.norm(dense_out), _EPS))
        max_abs = float(np.max(np.abs(tt_out - dense_out))) if tt_out.size else 0.0
        return BenchmarkRecord(
            suite="tensorized",
            name="dense_vs_tensortrain_consistency",
            status="ok" if tn_available else "skipped",
            metrics={
                "relative_output_error": rel,
                "max_abs_output_error": max_abs,
                "dense_parameter_count": int(model.dense_parameter_count()),
                "tt_parameter_count": model.tt_parameter_count(),
                "compression_summary": model.compression_summary(),
                "projection_reports": reports,
            },
            parameters={
                "input_dim": d,
                "associative_dim": a,
                "memory_size": n,
                "queries": qn,
                "tt_max_bond_dim": cfg.tensorized_tt_max_bond_dim,
                "tt_energy_tol": 0.999999,
            },
            notes=["Compresses Q/K/V projections into TensorTrain form and compares retrieval with dense projections."],
            elapsed_s=elapsed(),
            seed=seed,
        )


def tensorized_vs_classical_binary_cues(cfg: BenchmarkConfig) -> BenchmarkRecord:
    seed = _stable_seed(cfg.seed, "tensorized_vs_classical_binary_cues")
    with _timer() as elapsed:
        rows: List[Dict[str, Any]] = []
        N = cfg.classical_memory_N
        distances = [0, 5, 10, 15, 20, 25]
        loads = list(cfg.classical_memory_loads)
        if cfg.profile == "smoke":
            distances = [0, 5, 10]
            loads = loads[:1]
        elif cfg.profile == "standard":
            # Keep the default all-suite comparison lightweight.  Use
            # --profile paper for the full cross-load/distance grid.
            distances = [0, 5, 10, 20]
            loads = loads[:2]
        rng = np.random.default_rng(seed)
        for P in loads:
            for d in distances:
                if d > N:
                    continue
                classical_success = 0
                modern_success = 0
                classical_bit_error: List[float] = []
                modern_bit_error: List[float] = []
                total = 0
                for rep in range(cfg.classical_repeats):
                    rep_seed = _stable_seed(seed, P, d, rep)
                    patterns = hf.generate_binary_patterns(P, N, seed=rep_seed)
                    classical = _build_classical(patterns, seed=_stable_seed(rep_seed, "classical"), max_sweeps=50)
                    modern = _build_modern_identity(patterns.astype(np.float64), beta=1.0, seed=_stable_seed(rep_seed, "modern"), num_updates=1)
                    comparison_trials = min(cfg.trials, max(1, P * 4))
                    if cfg.profile == "standard":
                        comparison_trials = min(comparison_trials, 4)
                    elif cfg.profile == "smoke":
                        comparison_trials = min(comparison_trials, 3)
                    for t in range(comparison_trials):
                        mu = int(rng.integers(0, P))
                        cue = hf.corrupt_binary_patterns(patterns[mu], int(d), seed=_stable_seed(rep_seed, "cue", t)).reshape(-1)
                        cres = classical.run(cue)
                        mres = modern.associate(cue.astype(np.float64), return_weights=True, update_memory=False)
                        mout = np.where(np.asarray(mres.output).reshape(-1) >= 0.0, 1, -1).astype(np.int8)
                        classical_success += int(np.array_equal(cres.final_state, patterns[mu]))
                        modern_success += int(np.array_equal(mout, patterns[mu]))
                        classical_bit_error.append(float(np.mean(cres.final_state != patterns[mu])))
                        modern_bit_error.append(float(np.mean(mout != patterns[mu])))
                        total += 1
                rows.append({
                    "N": int(N),
                    "P": int(P),
                    "corruption_distance": int(d),
                    "classical_exact_success_rate": classical_success / max(total, 1),
                    "modern_one_update_exact_success_rate": modern_success / max(total, 1),
                    "delta_modern_minus_classical": (modern_success - classical_success) / max(total, 1),
                    "classical_mean_bit_error": _mean(classical_bit_error),
                    "modern_mean_bit_error": _mean(modern_bit_error),
                    "trials": int(total),
                })
        return BenchmarkRecord(
            suite="comparison",
            name="modern_tensorized_identity_vs_classical_binary_cues",
            status="ok",
            metrics={"rows": rows},
            parameters={"N": N, "loads": loads, "distances": distances, "beta_modern": 1.0},
            notes=[
                "Uses identical binary memories and corrupted cues.",
                "Modern identity-projection Hopfield is scored by thresholding its one-update continuous output.",
            ],
            elapsed_s=elapsed(),
            seed=seed,
        )


# =============================================================================
# Suite orchestration
# =============================================================================


def _selected_experiments(cfg: BenchmarkConfig) -> List[Callable[[BenchmarkConfig], BenchmarkRecord]]:
    classical = [
        classical_memory_stability,
        classical_basin_of_attraction,
        classical_random_attractors,
        classical_close_memory_confusion,
        classical_clipped_synapses,
        classical_symmetric_vs_asymmetric_dynamics,
        classical_one_way_synapse_degradation,
        classical_familiarity_overload,
        classical_clamped_partial_completion,
        classical_correlated_memory_completion,
    ]
    modern = [
        modern_attention_equivalence,
        modern_one_update_retrieval,
        modern_separation_error,
        modern_fixed_point_regimes,
    ]
    tensorized = [tensorized_dense_vs_tt_consistency]
    comparison = [tensorized_vs_classical_binary_cues]
    if cfg.suite == "smoke":
        return [classical_memory_stability, modern_attention_equivalence, tensorized_dense_vs_tt_consistency]
    if cfg.suite == "classical":
        return classical
    if cfg.suite == "modern":
        return modern
    if cfg.suite == "tensorized":
        return tensorized
    if cfg.suite == "comparison":
        return comparison
    # Run cross-model comparison before TensorTrain compression.  Some BLAS/SVD
    # backends can leave large thread pools warm after TT compression; ordering
    # the lightweight binary comparison first keeps --suite all latency stable.
    return classical + modern + comparison + tensorized


def run_benchmarks(cfg: BenchmarkConfig) -> BenchmarkRun:
    cfg = cfg.normalized()
    records: List[BenchmarkRecord] = []
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    t0 = time.perf_counter()
    experiments = _selected_experiments(cfg)
    for fn in experiments:
        if cfg.verbose:
            print(f"[benchmark] running {fn.__name__}...", flush=True)
        try:
            rec = fn(cfg)
        except Exception as exc:
            rec = BenchmarkRecord(
                suite="unknown",
                name=getattr(fn, "__name__", "unknown_experiment"),
                status="failed",
                metrics={},
                parameters={},
                notes=[],
                elapsed_s=0.0,
                seed=None,
                error=repr(exc) + "\n" + traceback.format_exc(),
            )
            records.append(rec)
            if cfg.fail_fast:
                break
        else:
            records.append(rec)
        if cfg.verbose:
            print(f"[benchmark] {records[-1].name}: {records[-1].status} ({records[-1].elapsed_s:.3f}s)", flush=True)
    ended = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return BenchmarkRun(
        version=BENCHMARK_VERSION,
        config=_json_safe(cfg),
        environment=environment_report(),
        records=records,
        started_at=started,
        ended_at=ended,
        elapsed_s=float(time.perf_counter() - t0),
    )


# =============================================================================
# Artifact writing
# =============================================================================


def _flatten(prefix: str, value: Any, out: Dict[str, Any], *, max_list: int = 64) -> None:
    value = _json_safe(value)
    if isinstance(value, Mapping):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out, max_list=max_list)
    elif isinstance(value, list):
        if len(value) <= max_list and all(not isinstance(v, (Mapping, list)) for v in value):
            out[prefix] = json.dumps(value, ensure_ascii=False)
        else:
            out[prefix] = json.dumps(value[:max_list], ensure_ascii=False)
            out[prefix + ".truncated_len"] = len(value)
    else:
        out[prefix] = value


def _iter_metric_rows(records: Sequence[BenchmarkRecord]) -> Iterable[Dict[str, Any]]:
    for rec in records:
        base = {
            "suite": rec.suite,
            "name": rec.name,
            "status": rec.status,
            "elapsed_s": rec.elapsed_s,
            "seed": rec.seed,
        }
        metrics = rec.metrics or {}
        if isinstance(metrics.get("rows"), list):
            for i, row in enumerate(metrics["rows"]):
                flat = dict(base)
                flat["row_index"] = i
                _flatten("metric", row, flat)
                yield flat
        else:
            flat = dict(base)
            flat["row_index"] = 0
            _flatten("metric", metrics, flat)
            yield flat


def write_artifacts(run: BenchmarkRun, output_dir: Union[str, Path], *, plots: bool = False) -> Dict[str, str]:
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    summary_path = out / "benchmark_summary.json"
    summary_path.write_text(_json_dumps(run, pretty=True), encoding="utf-8")
    paths["summary_json"] = str(summary_path)

    jsonl_path = out / "benchmark_records.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in run.records:
            f.write(_json_dumps(rec) + "\n")
    paths["records_jsonl"] = str(jsonl_path)

    rows = list(_iter_metric_rows(run.records))
    csv_path = out / "benchmark_metrics.csv"
    fieldnames = sorted({k for row in rows for k in row.keys()}) if rows else ["suite", "name", "status"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    paths["metrics_csv"] = str(csv_path)

    md_path = out / "benchmark_report.md"
    md_path.write_text(_render_markdown_report(run), encoding="utf-8")
    paths["report_md"] = str(md_path)

    if plots:
        plot_paths = _write_plots(run, out)
        paths.update(plot_paths)
    return paths


def _render_markdown_report(run: BenchmarkRun) -> str:
    ok = sum(1 for r in run.records if r.status == "ok")
    skipped = sum(1 for r in run.records if r.status == "skipped")
    failed = sum(1 for r in run.records if r.status == "failed")
    lines = [
        "# Hopfield Benchmark Report",
        "",
        f"Benchmark version: `{run.version}`",
        f"Started: `{run.started_at}`",
        f"Ended: `{run.ended_at}`",
        f"Elapsed: `{run.elapsed_s:.3f}s`",
        "",
        "## Environment",
        "",
        f"- Python: `{run.environment.get('python')}`",
        f"- NumPy: `{run.environment.get('numpy')}`",
        f"- Platform: `{run.environment.get('platform')}`",
        f"- Hopfield version: `{run.environment.get('hopfield_status', {}).get('version', 'unknown')}`",
        f"- Tensor network backend: `{run.environment.get('tn_status', {}).get('version', run.environment.get('tn_status', {}).get('available'))}`",
        "",
        "## Run Summary",
        "",
        f"- Records: `{len(run.records)}`",
        f"- OK: `{ok}`",
        f"- Skipped: `{skipped}`",
        f"- Failed: `{failed}`",
        "",
        "## Experiments",
        "",
    ]
    for rec in run.records:
        lines.append(f"### {rec.suite} / {rec.name}")
        lines.append("")
        lines.append(f"Status: `{rec.status}`  ")
        lines.append(f"Elapsed: `{rec.elapsed_s:.3f}s`  ")
        if rec.seed is not None:
            lines.append(f"Seed: `{rec.seed}`  ")
        if rec.notes:
            lines.append("")
            for note in rec.notes:
                lines.append(f"- {note}")
        if rec.error:
            lines.append("")
            lines.append("```text")
            lines.append(str(rec.error))
            lines.append("```")
        metrics = _json_safe(rec.metrics)
        if isinstance(metrics, Mapping) and isinstance(metrics.get("rows"), list):
            rows = metrics["rows"]
            if rows:
                keys = list(rows[0].keys())[:10]
                lines.append("")
                lines.append("| " + " | ".join(keys) + " |")
                lines.append("| " + " | ".join(["---"] * len(keys)) + " |")
                for row in rows[:20]:
                    vals = []
                    for k in keys:
                        v = row.get(k, "")
                        if isinstance(v, float):
                            vals.append(f"{v:.6g}")
                        else:
                            vals.append(str(v))
                    lines.append("| " + " | ".join(vals) + " |")
                if len(rows) > 20:
                    lines.append(f"\n_Only first 20 of {len(rows)} rows shown._")
        else:
            flat: Dict[str, Any] = {}
            _flatten("", metrics, flat, max_list=10)
            if flat:
                lines.append("")
                lines.append("| Metric | Value |")
                lines.append("|---|---:|")
                for k, v in list(flat.items())[:40]:
                    if isinstance(v, float):
                        val = f"{v:.6g}"
                    else:
                        val = str(v)
                    lines.append(f"| `{k}` | `{val}` |")
        lines.append("")
    return "\n".join(lines) + "\n"


def _write_plots(run: BenchmarkRun, out: Path) -> Dict[str, str]:
    paths: Dict[str, str] = {}
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as exc:
        (out / "plots_skipped.txt").write_text(f"matplotlib unavailable: {exc!r}\n", encoding="utf-8")
        return {"plots_skipped": str(out / "plots_skipped.txt")}

    # Classical basin curve.
    for rec in run.records:
        if rec.name == "basin_of_attraction_corrupted_cues" and isinstance(rec.metrics.get("rows"), list):
            rows = rec.metrics["rows"]
            xs = [r["corruption_distance"] for r in rows]
            ys = [r["nearest_memory_success_rate"] for r in rows]
            plt.figure()
            plt.plot(xs, ys, marker="o")
            plt.xlabel("Hamming corruption distance")
            plt.ylabel("Nearest-memory retrieval rate")
            plt.title("Classical Hopfield basin of attraction")
            p = out / "classical_basin_curve.png"
            plt.savefig(p, dpi=160, bbox_inches="tight")
            plt.close()
            paths["plot_classical_basin"] = str(p)
        if rec.name == "one_update_retrieval_capacity_sweep" and isinstance(rec.metrics.get("rows"), list):
            rows = rec.metrics["rows"]
            dims = sorted(set(int(r["d"]) for r in rows))
            plt.figure()
            for d in dims:
                sub = [r for r in rows if int(r["d"]) == d]
                plt.plot(
                    [r["load_factor_N_over_d"] for r in sub],
                    [r["one_update_argmax_accuracy_mean"] for r in sub],
                    marker="o",
                    label=f"d={d}",
                )
            plt.xlabel("N / d")
            plt.ylabel("One-update argmax retrieval accuracy")
            plt.title("Modern Hopfield capacity sweep")
            plt.legend()
            p = out / "modern_capacity_sweep.png"
            plt.savefig(p, dpi=160, bbox_inches="tight")
            plt.close()
            paths["plot_modern_capacity"] = str(p)
        if rec.name == "modern_tensorized_identity_vs_classical_binary_cues" and isinstance(rec.metrics.get("rows"), list):
            rows = rec.metrics["rows"]
            loads = sorted(set(int(r["P"]) for r in rows))
            plt.figure()
            for P in loads:
                sub = [r for r in rows if int(r["P"]) == P]
                plt.plot([r["corruption_distance"] for r in sub], [r["classical_exact_success_rate"] for r in sub], marker="o", label=f"classical P={P}")
                plt.plot([r["corruption_distance"] for r in sub], [r["modern_one_update_exact_success_rate"] for r in sub], marker="x", label=f"modern P={P}")
            plt.xlabel("Hamming corruption distance")
            plt.ylabel("Exact target retrieval rate")
            plt.title("Classical vs modern identity Hopfield on binary cues")
            plt.legend(fontsize=8)
            p = out / "comparison_binary_cues.png"
            plt.savefig(p, dpi=160, bbox_inches="tight")
            plt.close()
            paths["plot_comparison_binary_cues"] = str(p)
    return paths


# =============================================================================
# CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Production benchmark suite for classical, modern, and tensorized Hopfield networks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--profile", choices=["smoke", "standard", "paper", "exhaustive"], default="standard")
    p.add_argument("--suite", choices=["all", "classical", "modern", "tensorized", "comparison", "smoke"], default="all")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--output-dir", type=str, default="/mnt/data/hopfield_benchmark_out")
    p.add_argument("--trials", type=int, default=None, help="Override trials per repeat for applicable tests.")
    p.add_argument("--classical-repeats", type=int, default=None)
    p.add_argument("--modern-repeats", type=int, default=None)
    p.add_argument("--plots", action="store_true", help="Write optional matplotlib charts.")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--print-summary", action="store_true", help="Print compact JSON summary to stdout after writing artifacts.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = BenchmarkConfig(
        profile=args.profile,
        suite=args.suite,
        seed=int(args.seed),
        output_dir=args.output_dir,
        plots=bool(args.plots),
        fail_fast=bool(args.fail_fast),
        verbose=not bool(args.quiet),
        trials=args.trials,
        classical_repeats=args.classical_repeats,
        modern_repeats=args.modern_repeats,
    ).normalized()

    run = run_benchmarks(cfg)
    paths = write_artifacts(run, cfg.output_dir, plots=cfg.plots)
    failed = [r for r in run.records if r.status == "failed"]

    if not args.quiet:
        print("[benchmark] artifacts:")
        for k, v in paths.items():
            print(f"  - {k}: {v}")
        print(f"[benchmark] completed: ok={sum(r.status == 'ok' for r in run.records)} skipped={sum(r.status == 'skipped' for r in run.records)} failed={len(failed)}")

    if args.print_summary:
        compact = {
            "version": run.version,
            "records": len(run.records),
            "ok": sum(r.status == "ok" for r in run.records),
            "skipped": sum(r.status == "skipped" for r in run.records),
            "failed": len(failed),
            "elapsed_s": run.elapsed_s,
            "paths": paths,
        }
        print(_json_dumps(compact, pretty=True))
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
