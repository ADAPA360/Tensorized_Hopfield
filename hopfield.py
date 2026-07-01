#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Project Chimera / Akkurat - Tensorized Hopfield Runtime
=======================================================

Production CPU-first implementation of modern continuous-state Hopfield
networks, TensorTrain/MPO projection compression, classical binary Hopfield
baselines, and lightweight Akkurat adapter compatibility.

Design boundaries
-----------------
This module owns associative-memory retrieval, Hopfield energy diagnostics,
projection compression, binary Hopfield reference dynamics, persistence, and
adapter-facing inference. It does not own datasets, benchmarking orchestration,
autograd, distributed training, blockchain policy, or digital-twin governance.

Modern continuous Hopfield core
-------------------------------
For row-major query states ``Q_raw`` and stored patterns ``Y``:

    Q      = Q_raw W_q.T
    K      = Y     W_k.T
    V      = Y     W_v.T
    logits = beta * Q K.T
    P      = softmax(logits)
    Q_next = P K                       # repeated for fixed-point refinement
    Z      = P V                       # key/value retrieval output

When ``W_q`` and ``W_k`` are identities and ``V = K = X``, this is the
continuous modern Hopfield update

    xi_new = X softmax(beta X.T xi)

written in row-major form. The same update is the key-value attention mechanism
used by transformers after query/key/value projections.

Classical binary Hopfield core
------------------------------
The ``ClassicalHopfieldNetwork`` class is included for exact historical
benchmarks against the Hebbian binary attractor model:

    W = sum_mu xi_mu xi_mu.T, W_ii = 0,
    x_i <- sign(sum_j W_ij x_j - theta_i).

Dependencies
------------
Required: NumPy.
Optional: CuPy for non-consensus GPU arrays, local ``tn.py`` for TensorTrain
compression.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import numpy as np

try:  # optional GPU backend
    import cupy as cp  # type: ignore

    _CUPY_OK = True
except Exception:  # pragma: no cover - optional dependency
    cp = None  # type: ignore
    _CUPY_OK = False

try:  # optional local tensor-network runtime
    import tn  # type: ignore

    _TN_OK = True
except Exception:  # pragma: no cover - optional dependency
    tn = None  # type: ignore
    _TN_OK = False

Array = Any
PathLike = Union[str, os.PathLike, Path]

HOPFIELD_VERSION = "tensorized-hopfield-v1.1-production"
HOPFIELD_NPZ_FORMAT = "ProjectChimera.TensorizedModernHopfieldNPZ.v2"
CLASSICAL_HOPFIELD_NPZ_FORMAT = "ProjectChimera.ClassicalHopfieldNPZ.v1"
_EPS = 1.0e-12

__all__ = [
    "HOPFIELD_VERSION",
    "HOPFIELD_NPZ_FORMAT",
    "CLASSICAL_HOPFIELD_NPZ_FORMAT",
    "ModernHopfieldConfig",
    "HopfieldRetrievalResult",
    "HopfieldDiagnostics",
    "HopfieldCompressionReport",
    "HopfieldSeparationStats",
    "ClassicalHopfieldConfig",
    "ClassicalHopfieldResult",
    "ClassicalHopfieldDiagnostics",
    "TensorizedModernHopfield",
    "ClassicalHopfieldNetwork",
    "HopfieldAssociationLayer",
    "HopfieldPoolingLayer",
    "HopfieldPrototypeLayer",
    "AkkuratHopfieldConfig",
    "AkkuratHopfieldStepResult",
    "AkkuratHopfieldRuntime",
    "HybridRuntimeHopfieldAugmentor",
    "build_hopfield_runtime",
    "build_from_hybrid_config",
    "attach_hopfield_as_atom_runtime",
    "build_hopfield_augmentor_for_hybrid_runtime",
    "generate_binary_patterns",
    "corrupt_binary_patterns",
    "hamming_distance",
    "nearest_pattern_indices",
    "hopfield_status",
    "tensor_network_status",
    "configure_paths",
]


# =============================================================================
# Path bootstrap / generic helpers
# =============================================================================


def _module_dir() -> Path:
    try:
        return Path(__file__).resolve().parent
    except Exception:
        return Path.cwd()


def _add_path(p: Optional[Union[str, os.PathLike]], prepend: bool = False) -> Optional[Path]:
    if p is None or str(p).strip() == "":
        return None
    try:
        path = Path(p).expanduser().resolve()
    except Exception:
        return None
    if not path.exists():
        return None
    s = str(path)
    if s in sys.path:
        sys.path.remove(s)
    if prepend:
        sys.path.insert(0, s)
    else:
        sys.path.append(s)
    return path


def configure_paths(
    *,
    atomtn_root: Optional[Union[str, os.PathLike]] = None,
    akkurat_root: Optional[Union[str, os.PathLike]] = None,
) -> Dict[str, Optional[str]]:
    """Add likely Akkurat / AtomTN paths to ``sys.path`` without importing heavy objects."""
    here = _module_dir()
    anu_root = here.parent.parent if here.name == "cognitive_model_3" else here.parent

    atom_candidates = [
        atomtn_root,
        os.environ.get("ATOMTN_ROOT"),
        os.environ.get("AKKURAT_ATOMTN_ROOT"),
        anu_root / "AtomTN",
        here.parent / "AtomTN",
        here.parent.parent / "AtomTN",
        Path.cwd(),
    ]
    akkurat_candidates = [
        akkurat_root,
        os.environ.get("AKKURAT_ROOT"),
        os.environ.get("AKKURAT_COGNITIVE_ROOT"),
        here,
        Path.cwd(),
    ]

    found_atom = None
    for c in atom_candidates:
        p = _add_path(c, prepend=False)
        if p is not None and (p / "neuromorphic.py").exists():
            found_atom = p
            break

    found_akkurat = None
    for c in akkurat_candidates:
        p = _add_path(c, prepend=True)
        if p is not None and ((p / "akkurat_atom_hybrid.py").exists() or (p / "atom_adapter_runtime.py").exists()):
            found_akkurat = p
            break

    _add_path(here, prepend=True)
    return {
        "atomtn_root": None if found_atom is None else str(found_atom),
        "akkurat_root": None if found_akkurat is None else str(found_akkurat),
    }


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _stable_seed(seed: int, salt: str) -> int:
    h = 2166136261 ^ int(seed)
    for b in salt.encode("utf-8", errors="ignore"):
        h ^= int(b)
        h = (h * 16777619) & 0xFFFFFFFF
    return int(h)


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else float(default)
    except Exception:
        return float(default)


def _safe_norm(x: Any) -> float:
    try:
        arr = _to_cpu(x)
        if arr.size == 0:
            return 0.0
        val = float(np.linalg.norm(arr.reshape(-1)))
        return val if math.isfinite(val) else 0.0
    except Exception:
        return 0.0


def _is_cupy_array(x: Any) -> bool:
    return bool(_CUPY_OK and hasattr(x, "__cuda_array_interface__"))


def _xp_for_device(device: str):
    dev = str(device or "cpu").lower().strip()
    if dev == "gpu":
        if not _CUPY_OK:
            raise RuntimeError("device='gpu' requested but CuPy is not installed.")
        return cp
    return np


def _to_cpu(x: Any) -> np.ndarray:
    if _is_cupy_array(x):
        return cp.asnumpy(x)  # type: ignore[union-attr]
    return np.asarray(x)


def _to_device(x: Any, *, xp, dtype: Union[str, np.dtype]) -> Array:
    dt = np.dtype(dtype)
    if xp is np:
        return np.asarray(_to_cpu(x), dtype=dt)
    if not _CUPY_OK:
        raise RuntimeError("CuPy is not installed.")
    if _is_cupy_array(x):
        return x.astype(dt, copy=False)
    return cp.asarray(x, dtype=dt)  # type: ignore[union-attr]


def _sanitize_array(x: Any, *, nan: float = 0.0, posinf: Optional[float] = None, neginf: Optional[float] = None) -> Any:
    xp = cp if _is_cupy_array(x) else np
    if posinf is None:
        posinf = nan
    if neginf is None:
        neginf = nan
    if xp is np:
        return np.nan_to_num(np.asarray(x), nan=nan, posinf=posinf, neginf=neginf)
    return cp.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)  # type: ignore[union-attr]


def _all_finite(*arrays: Optional[Array]) -> bool:
    for arr in arrays:
        if arr is None or not hasattr(arr, "size") or int(arr.size) == 0:
            continue
        if _is_cupy_array(arr):
            if not bool(cp.isfinite(arr).all().item()):  # type: ignore[union-attr]
                return False
        else:
            if not bool(np.isfinite(np.asarray(arr)).all()):
                return False
    return True


def _as_float32_vector(
    x: Any,
    *,
    expected_dim: Optional[int] = None,
    resize: bool = True,
    name: str = "vector",
) -> np.ndarray:
    try:
        arr = np.asarray(_to_cpu(x), dtype=np.float32).reshape(-1)
    except Exception:
        arr = np.zeros((0,), dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    if expected_dim is not None:
        d = int(expected_dim)
        if arr.size != d:
            if not resize:
                raise ValueError(f"{name} size mismatch: expected {d}, got {arr.size}")
            out = np.zeros((d,), dtype=np.float32)
            if arr.size:
                n = min(int(arr.size), d)
                out[:n] = arr[:n]
            arr = out
    return arr


def _resize_last_dim(x: Any, dim: int, *, dtype: np.dtype = np.float32) -> np.ndarray:
    arr = np.asarray(_to_cpu(x), dtype=dtype)
    d = int(max(1, dim))
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if int(arr.shape[-1]) == d:
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(dtype, copy=False)
    leading = tuple(arr.shape[:-1]) if arr.ndim > 1 else ()
    flat = arr.reshape(-1, int(arr.shape[-1]) if arr.ndim > 1 else int(arr.size))
    out = np.zeros((flat.shape[0], d), dtype=dtype)
    n = min(d, flat.shape[1])
    if n > 0:
        out[:, :n] = flat[:, :n]
    out = out.reshape(leading + (d,)) if leading else out.reshape(d)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(dtype, copy=False)


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, np.generic):
        return _json_safe(obj.item())
    if isinstance(obj, np.dtype):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return np.nan_to_num(obj, nan=0.0, posinf=0.0, neginf=0.0).astype(float).tolist()
    if _is_cupy_array(obj):
        return _json_safe(_to_cpu(obj))
    if is_dataclass(obj):
        return _json_safe(asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "__dict__"):
        return _json_safe(vars(obj))
    return str(obj)


def _json_dumps(obj: Any) -> str:
    return json.dumps(_json_safe(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _atomic_save_npz(path: PathLike, arrays: Mapping[str, Any], *, compressed: bool = True) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        if compressed:
            np.savez_compressed(tmp, **dict(arrays))
        else:
            np.savez(tmp, **dict(arrays))
        actual_npz = Path(str(tmp) + ".npz")
        actual = actual_npz if actual_npz.exists() else tmp
        os.replace(actual, p)
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass
    except Exception:
        for candidate in (tmp, Path(str(tmp) + ".npz")):
            try:
                if candidate.exists():
                    candidate.unlink()
            except Exception:
                pass
        raise


def _prod(xs: Sequence[int]) -> int:
    p = 1
    for x in xs:
        p *= int(x)
    return int(p)


def _factorize_modes(n: int, num_modes: int = 2) -> List[int]:
    n = int(n)
    num_modes = int(max(1, num_modes))
    if n <= 0:
        raise ValueError("n must be positive.")
    if _TN_OK and hasattr(tn, "factorize_into_modes"):
        try:
            modes = [int(x) for x in tn.factorize_into_modes(n, num_modes)]
            if _prod(modes) == n:
                return modes
        except Exception:
            pass
    if num_modes == 1:
        return [n]
    modes: List[int] = []
    remaining = n
    slots = num_modes
    while slots > 1:
        a = int(math.isqrt(remaining))
        while a > 1 and remaining % a != 0:
            a -= 1
        if a <= 1:
            modes.append(1)
        else:
            modes.append(a)
            remaining //= a
        slots -= 1
    modes.append(int(remaining))
    if _prod(modes) != n:
        return [1] * (num_modes - 1) + [n]
    return modes


def _row_normalize(x: Array, eps: float = _EPS) -> Array:
    if not hasattr(x, "size") or int(x.size) == 0:
        return x
    xp = cp if _is_cupy_array(x) else np
    n = xp.linalg.norm(x, axis=-1, keepdims=True)
    return x / xp.maximum(n, eps)


def _softmax_stable(logits: Array, *, axis: int = -1) -> Array:
    xp = cp if _is_cupy_array(logits) else np
    z = logits - xp.max(logits, axis=axis, keepdims=True)
    z = xp.clip(z, -80.0, 80.0)
    e = xp.exp(z)
    denom = xp.sum(e, axis=axis, keepdims=True)
    return e / xp.maximum(denom, _EPS)


def _logsumexp_stable(x: Array, *, beta: float = 1.0, axis: int = -1) -> Array:
    xp = cp if _is_cupy_array(x) else np
    b = max(float(beta), _EPS)
    z = b * x
    zmax = xp.max(z, axis=axis, keepdims=True)
    return (xp.squeeze(zmax, axis=axis) + xp.log(xp.sum(xp.exp(z - zmax), axis=axis))) / b


def _sign_keep_zero(field: np.ndarray, previous: np.ndarray) -> np.ndarray:
    out = np.where(field > 0.0, 1, np.where(field < 0.0, -1, previous))
    return out.astype(np.int8, copy=False)


# =============================================================================
# Binary-pattern benchmark helpers
# =============================================================================


def generate_binary_patterns(num_patterns: int, dim: int, *, seed: Optional[int] = None, values: str = "pm1") -> np.ndarray:
    """Generate iid random binary patterns for Hopfield benchmarks."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(int(num_patterns), int(dim)), dtype=np.int8)
    if str(values).lower() in {"01", "zero_one", "binary"}:
        return bits.astype(np.int8, copy=False)
    return (2 * bits - 1).astype(np.int8, copy=False)


def hamming_distance(a: Array, b: Array) -> np.ndarray:
    """Pairwise Hamming distance along the final axis with broadcasting."""
    A = np.asarray(_to_cpu(a))
    B = np.asarray(_to_cpu(b))
    return np.sum(A != B, axis=-1)


def corrupt_binary_patterns(patterns: Array, distances: Union[int, Sequence[int]], *, seed: Optional[int] = None) -> np.ndarray:
    """Flip exactly ``distance`` coordinates in each +/-1 or 0/1 binary pattern."""
    X = np.asarray(_to_cpu(patterns)).copy()
    if X.ndim == 1:
        X = X.reshape(1, -1)
        squeeze = True
    else:
        squeeze = False
    n, d = X.shape
    if isinstance(distances, (int, np.integer)):
        ds = np.full((n,), int(distances), dtype=np.int64)
    else:
        ds = np.asarray(list(distances), dtype=np.int64).reshape(-1)
        if ds.size == 1:
            ds = np.full((n,), int(ds[0]), dtype=np.int64)
        if ds.size != n:
            raise ValueError("distances must be scalar or have one value per pattern.")
    rng = np.random.default_rng(seed)
    is_pm1 = np.all(np.isin(X, [-1, 1]))
    for i in range(n):
        k = int(np.clip(ds[i], 0, d))
        if k <= 0:
            continue
        idx = rng.choice(d, size=k, replace=False)
        if is_pm1:
            X[i, idx] = -X[i, idx]
        else:
            X[i, idx] = 1 - X[i, idx]
    return X.reshape(-1) if squeeze else X


def nearest_pattern_indices(queries: Array, patterns: Array, *, include_complements: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Return nearest pattern indices and Hamming distances for binary arrays."""
    Q = np.asarray(_to_cpu(queries))
    P = np.asarray(_to_cpu(patterns))
    if Q.ndim == 1:
        Q = Q.reshape(1, -1)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    candidates = P
    candidate_idx = np.arange(P.shape[0], dtype=np.int64)
    if include_complements and np.all(np.isin(P, [-1, 1])):
        candidates = np.concatenate([P, -P], axis=0)
        candidate_idx = np.concatenate([candidate_idx, candidate_idx], axis=0)
    dists = np.sum(Q[:, None, :] != candidates[None, :, :], axis=-1)
    best_pos = np.argmin(dists, axis=1)
    return candidate_idx[best_pos], dists[np.arange(Q.shape[0]), best_pos]


# =============================================================================
# Optional backend status
# =============================================================================


def tensor_network_status() -> Dict[str, Any]:
    configure_paths()
    try:
        mod = importlib.import_module("tn")
        return {
            "available": True,
            "module": getattr(mod, "__file__", ""),
            "version": str(getattr(mod, "TN_VERSION", "unknown")),
            "has_tensor_train": hasattr(mod, "TensorTrain"),
            "backend_status": mod.optional_backend_status() if hasattr(mod, "optional_backend_status") else {},
        }
    except BaseException as exc:
        return {"available": False, "module": None, "error": repr(exc)}


def hopfield_status() -> Dict[str, Any]:
    return {
        "available": True,
        "version": HOPFIELD_VERSION,
        "module": str(Path(__file__).resolve()) if "__file__" in globals() else "",
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "cupy": bool(_CUPY_OK),
        "tn": tensor_network_status(),
        "public_api": list(__all__),
    }


# =============================================================================
# Modern Hopfield configuration and result containers
# =============================================================================


@dataclass
class ModernHopfieldConfig:
    """Configuration for a tensorized continuous-state modern Hopfield memory."""

    input_dim: int
    associative_dim: int
    output_dim: int
    memory_size: int = 64

    beta: Optional[float] = None
    num_updates: int = 1
    dtype: str = "float32"
    device: str = "cpu"  # cpu | gpu
    seed: int = 2027

    use_projections: bool = True
    projection_init_scale: float = 0.05
    memory_init_scale: float = 0.1
    normalize_queries: bool = False
    normalize_patterns: bool = False
    normalize_values: bool = False
    center_patterns: bool = False
    sanitize_inputs: bool = True
    normalization_eps: float = 1.0e-12

    # Online memory policy. static: never modify; ring: append/overwrite; ema: update nearest slot.
    memory_policy: str = "static"  # static | ring | ema
    memory_decay: float = 0.05
    store_inputs_after_step: bool = False

    # Stability / diagnostics.
    attention_clip: Optional[float] = None
    output_clip: Optional[float] = None
    check_finite: bool = True
    retain_last_weights: bool = True

    # Optional TensorTrain compression for Wq/Wk/Wv.
    tt_backend: str = "dense"  # dense | tensor_train | auto
    tt_num_modes: int = 2
    tt_max_bond_dim: int = 16
    tt_energy_tol: Optional[float] = 0.999
    tt_randomized: bool = False
    tt_oversampling: int = 8
    tt_n_iter: int = 1
    tt_consensus_safe: bool = False
    tt_deterministic: bool = True
    tt_max_dense_entries: int = 1_000_000

    def normalized(self) -> "ModernHopfieldConfig":
        cfg = copy.deepcopy(self)
        cfg.input_dim = int(max(1, cfg.input_dim))
        cfg.associative_dim = int(max(1, cfg.associative_dim))
        cfg.output_dim = int(max(1, cfg.output_dim))
        cfg.memory_size = int(max(1, cfg.memory_size))
        cfg.num_updates = int(max(1, cfg.num_updates))
        cfg.device = str(cfg.device or "cpu").lower().strip()
        if cfg.device not in {"cpu", "gpu"}:
            cfg.device = "cpu"
        if cfg.device == "gpu" and not _CUPY_OK:
            raise RuntimeError("device='gpu' requested but CuPy is not installed.")
        cfg.memory_policy = str(cfg.memory_policy or "static").lower().strip()
        if cfg.memory_policy not in {"static", "ring", "ema"}:
            cfg.memory_policy = "static"
        cfg.tt_backend = str(cfg.tt_backend or "dense").lower().strip()
        if cfg.tt_backend not in {"dense", "tensor_train", "auto"}:
            cfg.tt_backend = "dense"
        cfg.memory_decay = float(np.clip(_safe_float(cfg.memory_decay, 0.05), 0.0, 1.0))
        cfg.projection_init_scale = max(_safe_float(cfg.projection_init_scale, 0.05), 0.0)
        cfg.memory_init_scale = max(_safe_float(cfg.memory_init_scale, 0.1), 0.0)
        cfg.normalization_eps = max(_safe_float(cfg.normalization_eps, 1e-12), 1e-30)
        if cfg.beta is not None:
            cfg.beta = max(_safe_float(cfg.beta, 1.0), _EPS)
        cfg.tt_num_modes = int(max(1, cfg.tt_num_modes))
        cfg.tt_max_bond_dim = int(max(1, cfg.tt_max_bond_dim))
        cfg.tt_oversampling = int(max(0, cfg.tt_oversampling))
        cfg.tt_n_iter = int(max(0, cfg.tt_n_iter))
        cfg.tt_max_dense_entries = int(max(1, cfg.tt_max_dense_entries))
        np.dtype(cfg.dtype)
        return cfg


@dataclass
class HopfieldRetrievalResult:
    """Result returned by modern Hopfield association."""

    output: Array
    weights: Optional[Array]
    query_state: Array
    keys: Array
    values: Array
    energy: Optional[Array]
    original_query_shape: Tuple[int, ...]
    memory_shape: Tuple[int, ...]
    num_updates: int
    logits: Optional[Array] = None


@dataclass
class HopfieldDiagnostics:
    """Small JSON-safe summary of one retrieval."""

    batch_size: int
    memory_size: int
    associative_dim: int
    output_dim: int
    beta: float
    num_updates: int
    output_norm: float
    query_state_norm: float
    attention_entropy_mean: float
    attention_max_mean: float
    attention_effective_patterns_mean: float
    energy_mean: Optional[float]
    energy_min: Optional[float] = None
    energy_max: Optional[float] = None


@dataclass
class HopfieldCompressionReport:
    """Diagnostics for dense projection compression into TensorTrain/MPO form."""

    projection: str
    dense_shape: Tuple[int, int]
    dense_parameters: int
    tt_parameters: Optional[int]
    compression_ratio: Optional[float]
    relative_fro_error: Optional[float]
    output_dims: List[int]
    input_dims: List[int]
    bond_ranks: List[int]
    status: str
    error: Optional[str] = None


@dataclass
class HopfieldSeparationStats:
    """Separation diagnostics for stored patterns in associative/key space."""

    memory_size: int
    associative_dim: int
    beta: float
    norm_min: float
    norm_mean: float
    norm_max: float
    separation_min: float
    separation_mean: float
    separation_max: float
    nearest_similarity_mean: float


# =============================================================================
# Classical binary Hopfield reference baseline
# =============================================================================


@dataclass
class ClassicalHopfieldConfig:
    """Configuration for the binary Hebbian Hopfield benchmark baseline."""

    dim: int
    threshold: float = 0.0
    normalize_weights: bool = False
    zero_diagonal: bool = True
    symmetric: bool = True
    update_mode: str = "async"  # async | sync
    max_sweeps: int = 100
    tie_break: str = "keep"  # keep | plus | minus
    seed: int = 1982

    def normalized(self) -> "ClassicalHopfieldConfig":
        cfg = copy.deepcopy(self)
        cfg.dim = int(max(1, cfg.dim))
        cfg.update_mode = str(cfg.update_mode or "async").lower().strip()
        if cfg.update_mode not in {"async", "sync"}:
            cfg.update_mode = "async"
        cfg.max_sweeps = int(max(1, cfg.max_sweeps))
        cfg.tie_break = str(cfg.tie_break or "keep").lower().strip()
        if cfg.tie_break not in {"keep", "plus", "minus"}:
            cfg.tie_break = "keep"
        return cfg


@dataclass
class ClassicalHopfieldResult:
    final_state: np.ndarray
    converged: bool
    num_sweeps: int
    num_updates: int
    energy_trace: List[float]
    state_trace: Optional[np.ndarray] = None


@dataclass
class ClassicalHopfieldDiagnostics:
    num_patterns: int
    dim: int
    exact_stored_recall_rate: float
    mean_bit_error_rate: float
    spurious_rate: float
    mean_convergence_sweeps: float


class ClassicalHopfieldNetwork:
    """Binary Hebbian Hopfield network for exact baseline reproduction."""

    def __init__(
        self,
        config: ClassicalHopfieldConfig,
        *,
        patterns: Optional[Array] = None,
        weights: Optional[Array] = None,
        thresholds: Optional[Array] = None,
    ) -> None:
        self.config = config.normalized()
        self.dim = int(self.config.dim)
        self.rng = np.random.default_rng(int(self.config.seed))
        self.patterns: Optional[np.ndarray] = None
        if thresholds is None:
            self.thresholds = np.full((self.dim,), float(self.config.threshold), dtype=np.float64)
        else:
            th = np.asarray(_to_cpu(thresholds), dtype=np.float64).reshape(-1)
            if th.size != self.dim:
                raise ValueError(f"thresholds length {th.size} != dim {self.dim}.")
            self.thresholds = th
        if weights is not None:
            W = np.asarray(_to_cpu(weights), dtype=np.float64)
            if W.shape != (self.dim, self.dim):
                raise ValueError(f"weights shape {W.shape} != ({self.dim}, {self.dim}).")
            if self.config.symmetric:
                W = 0.5 * (W + W.T)
            if self.config.zero_diagonal:
                np.fill_diagonal(W, 0.0)
            self.W = W
        else:
            self.W = np.zeros((self.dim, self.dim), dtype=np.float64)
            if patterns is not None:
                self.store(patterns, replace=True)

    @staticmethod
    def to_pm1(patterns: Array) -> np.ndarray:
        X = np.asarray(_to_cpu(patterns))
        if np.all(np.isin(X, [-1, 1])):
            return X.astype(np.int8, copy=False)
        if np.all(np.isin(X, [0, 1])):
            return (2 * X - 1).astype(np.int8, copy=False)
        return np.where(X >= 0, 1, -1).astype(np.int8)

    def store(self, patterns: Array, *, replace: bool = True) -> None:
        X = self.to_pm1(patterns)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or int(X.shape[1]) != self.dim:
            raise ValueError(f"patterns must have shape (P, {self.dim}).")
        W_new = X.astype(np.float64).T @ X.astype(np.float64)
        if self.config.normalize_weights:
            W_new = W_new / float(self.dim)
        if self.config.zero_diagonal:
            np.fill_diagonal(W_new, 0.0)
        if replace:
            self.W = W_new
            self.patterns = X.copy()
        else:
            self.W = self.W + W_new
            self.patterns = X.copy() if self.patterns is None else np.concatenate([self.patterns, X], axis=0)
        if self.config.symmetric:
            self.W = 0.5 * (self.W + self.W.T)

    def energy(self, state: Array) -> float:
        x = self.to_pm1(state).reshape(-1).astype(np.float64)
        if x.size != self.dim:
            raise ValueError(f"state length {x.size} != dim {self.dim}.")
        return float(-0.5 * x @ self.W @ x + self.thresholds @ x)

    def _resolve_ties(self, field: np.ndarray, previous: np.ndarray) -> np.ndarray:
        if self.config.tie_break == "plus":
            return np.where(field >= 0.0, 1, -1).astype(np.int8)
        if self.config.tie_break == "minus":
            return np.where(field > 0.0, 1, -1).astype(np.int8)
        return _sign_keep_zero(field, previous)

    def update_once(self, state: Array, *, index: Optional[int] = None) -> np.ndarray:
        x = self.to_pm1(state).reshape(-1).copy()
        if self.config.update_mode == "sync" or index is None:
            field = self.W @ x.astype(np.float64) - self.thresholds
            return self._resolve_ties(field, x)
        i = int(index) % self.dim
        field_i = float(self.W[i] @ x.astype(np.float64) - self.thresholds[i])
        x[i] = self._resolve_ties(np.array([field_i]), np.array([x[i]], dtype=np.int8))[0]
        return x

    def run(
        self,
        initial_state: Array,
        *,
        max_sweeps: Optional[int] = None,
        update_order: str = "random",
        record_trace: bool = False,
    ) -> ClassicalHopfieldResult:
        x = self.to_pm1(initial_state).reshape(-1).copy()
        if x.size != self.dim:
            raise ValueError(f"initial_state length {x.size} != dim {self.dim}.")
        sweeps = int(max_sweeps if max_sweeps is not None else self.config.max_sweeps)
        energy_trace = [self.energy(x)]
        state_trace: List[np.ndarray] = [x.copy()] if record_trace else []
        total_updates = 0
        converged = False
        for sweep in range(1, sweeps + 1):
            x_old = x.copy()
            if self.config.update_mode == "sync":
                x = self.update_once(x)
                total_updates += self.dim
            else:
                if update_order == "sequential":
                    order = np.arange(self.dim)
                else:
                    order = self.rng.permutation(self.dim)
                for i in order:
                    x = self.update_once(x, index=int(i))
                    total_updates += 1
            energy_trace.append(self.energy(x))
            if record_trace:
                state_trace.append(x.copy())
            if np.array_equal(x, x_old):
                converged = True
                return ClassicalHopfieldResult(
                    final_state=x,
                    converged=True,
                    num_sweeps=sweep,
                    num_updates=total_updates,
                    energy_trace=energy_trace,
                    state_trace=np.stack(state_trace, axis=0) if record_trace else None,
                )
        return ClassicalHopfieldResult(
            final_state=x,
            converged=converged,
            num_sweeps=sweeps,
            num_updates=total_updates,
            energy_trace=energy_trace,
            state_trace=np.stack(state_trace, axis=0) if record_trace else None,
        )

    def recall(self, cues: Array, **kwargs: Any) -> np.ndarray:
        X = self.to_pm1(cues)
        if X.ndim == 1:
            return self.run(X, **kwargs).final_state
        return np.stack([self.run(row, **kwargs).final_state for row in X], axis=0)

    def diagnostics(self, *, trials: int = 100, seed: Optional[int] = None, include_complements: bool = True) -> ClassicalHopfieldDiagnostics:
        if self.patterns is None or self.patterns.size == 0:
            return ClassicalHopfieldDiagnostics(0, self.dim, 0.0, 0.0, 1.0, 0.0)
        X = self.patterns
        finals = self.recall(X)
        exact = np.mean(np.all(finals == X, axis=1))
        ber = np.mean(finals != X)
        rng = np.random.default_rng(self.config.seed if seed is None else seed)
        starts = generate_binary_patterns(int(trials), self.dim, seed=int(rng.integers(0, 2**31 - 1)))
        spurious = 0
        sweeps: List[int] = []
        candidates = X
        if include_complements:
            candidates = np.concatenate([X, -X], axis=0)
        for s in starts:
            res = self.run(s)
            sweeps.append(res.num_sweeps)
            if not np.any(np.all(candidates == res.final_state.reshape(1, -1), axis=1)):
                spurious += 1
        return ClassicalHopfieldDiagnostics(
            num_patterns=int(X.shape[0]),
            dim=self.dim,
            exact_stored_recall_rate=float(exact),
            mean_bit_error_rate=float(ber),
            spurious_rate=float(spurious / max(1, trials)),
            mean_convergence_sweeps=float(np.mean(sweeps) if sweeps else 0.0),
        )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "config": _json_safe(self.config),
            "weights": self.W.astype(np.float64, copy=False),
            "thresholds": self.thresholds.astype(np.float64, copy=False),
            "patterns": np.zeros((0, self.dim), dtype=np.int8) if self.patterns is None else self.patterns,
        }

    def save_npz(self, path: PathLike, *, compressed: bool = True) -> None:
        st = self.state_dict()
        meta = {"format": CLASSICAL_HOPFIELD_NPZ_FORMAT, "version": HOPFIELD_VERSION, "config": st["config"]}
        arrays = {
            "__metadata_json__": np.array(_json_dumps(meta)),
            "weights": st["weights"],
            "thresholds": st["thresholds"],
            "patterns": st["patterns"],
        }
        _atomic_save_npz(path, arrays, compressed=compressed)

    @classmethod
    def load_npz(cls, path: PathLike) -> "ClassicalHopfieldNetwork":
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["__metadata_json__"].item()))
            cfg = ClassicalHopfieldConfig(**dict(meta["config"]))
            patterns = np.asarray(data["patterns"])
            obj = cls(cfg, weights=np.asarray(data["weights"]), thresholds=np.asarray(data["thresholds"]))
            obj.patterns = patterns if patterns.size else None
            return obj


# =============================================================================
# Tensorized modern Hopfield core
# =============================================================================


class TensorizedModernHopfield:
    """
    Continuous-state modern Hopfield memory with projected query/key/value maps.

    Stored raw patterns are row-major: memory shape ``(N, input_dim)``. The
    projected keys have shape ``(N, associative_dim)``, values have shape
    ``(N, output_dim)``, and queries have shape ``(..., associative_dim)``.
    Association is batched and can handle either a shared memory matrix or a
    per-batch memory tensor.
    """

    def __init__(
        self,
        config: ModernHopfieldConfig,
        *,
        memory_patterns: Optional[Array] = None,
        W_q: Optional[Array] = None,
        W_k: Optional[Array] = None,
        W_v: Optional[Array] = None,
    ) -> None:
        self.config = config.normalized()
        self.input_dim = int(self.config.input_dim)
        self.associative_dim = int(self.config.associative_dim)
        self.output_dim = int(self.config.output_dim)
        self.dtype = np.dtype(self.config.dtype)
        self.xp = _xp_for_device(self.config.device)
        self.rng = np.random.default_rng(int(self.config.seed))
        self.beta = float(self.config.beta if self.config.beta is not None else 1.0 / math.sqrt(self.associative_dim))
        self.step_count = 0
        self.write_index = 0
        self.last_result: Optional[HopfieldRetrievalResult] = None
        self.attachment_error: Optional[str] = None
        self.compression_reports: Dict[str, HopfieldCompressionReport] = {}

        self.memory = self._init_memory(memory_patterns)
        self.W_q = self._init_projection(W_q, self.associative_dim, self.input_dim, "q")
        self.W_k = self._init_projection(W_k, self.associative_dim, self.input_dim, "k")
        self.W_v = self._init_projection(W_v, self.output_dim, self.input_dim, "v")

        self.tt_q = None
        self.tt_k = None
        self.tt_v = None
        if self.config.tt_backend in {"tensor_train", "auto"}:
            try:
                self.compress_projections_to_tt()
            except BaseException as exc:
                self.attachment_error = f"tt_compression_failed: {exc!r}"
                if self.config.tt_backend == "tensor_train":
                    raise
                self.tt_q = self.tt_k = self.tt_v = None

        self._finite_guard("__init__", self.memory, self.W_q, self.W_k, self.W_v)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _preprocess_patterns(self, mem: np.ndarray) -> np.ndarray:
        mem = np.asarray(mem, dtype=self.dtype)
        if self.config.sanitize_inputs:
            mem = np.nan_to_num(mem, nan=0.0, posinf=0.0, neginf=0.0).astype(self.dtype, copy=False)
        if self.config.center_patterns and mem.shape[0] > 0:
            mem = mem - np.mean(mem, axis=0, keepdims=True)
        if self.config.normalize_patterns:
            mem = _row_normalize(mem, self.config.normalization_eps).astype(self.dtype, copy=False)
        return mem.astype(self.dtype, copy=False)

    def _init_memory(self, memory_patterns: Optional[Array]) -> Array:
        if memory_patterns is None:
            mem = self.rng.normal(
                0.0,
                float(self.config.memory_init_scale),
                size=(self.config.memory_size, self.input_dim),
            ).astype(self.dtype)
        else:
            mem_np = np.asarray(_to_cpu(memory_patterns), dtype=self.dtype)
            if mem_np.ndim == 1:
                mem_np = mem_np.reshape(1, -1)
            if mem_np.ndim != 2:
                raise ValueError(f"memory_patterns must be 1D or 2D, got shape {mem_np.shape}.")
            mem = _resize_last_dim(mem_np, self.input_dim, dtype=self.dtype)
            if mem.shape[0] > self.config.memory_size and self.config.memory_policy != "static":
                mem = mem[: self.config.memory_size]
        mem = self._preprocess_patterns(mem)
        return _to_device(mem, xp=self.xp, dtype=self.dtype)

    def _init_projection(self, W: Optional[Array], out_dim: int, in_dim: int, salt: str) -> Array:
        if not self.config.use_projections and out_dim == in_dim:
            mat = np.eye(out_dim, in_dim, dtype=self.dtype)
        elif W is None:
            rng = np.random.default_rng(_stable_seed(self.config.seed, f"hopfield_proj_{salt}"))
            scale = float(self.config.projection_init_scale) / math.sqrt(max(1, in_dim))
            mat = rng.normal(0.0, scale, size=(out_dim, in_dim)).astype(self.dtype)
        else:
            mat = np.asarray(_to_cpu(W), dtype=self.dtype)
            if mat.shape != (out_dim, in_dim):
                raise ValueError(f"Projection W_{salt} shape {mat.shape} != ({out_dim}, {in_dim}).")
        if self.config.sanitize_inputs:
            mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(self.dtype, copy=False)
        return _to_device(mat, xp=self.xp, dtype=self.dtype)

    def _finite_guard(self, where: str, *arrays: Optional[Array]) -> None:
        if self.config.check_finite and not _all_finite(*arrays):
            raise FloatingPointError(f"Non-finite values detected in {where}.")

    @property
    def memory_size(self) -> int:
        return int(self.memory.shape[0])

    @property
    def tt_attached(self) -> bool:
        return self.tt_q is not None and self.tt_k is not None and self.tt_v is not None

    def describe(self) -> Dict[str, Any]:
        return {
            "kind": "TensorizedModernHopfield",
            "version": HOPFIELD_VERSION,
            "input_dim": self.input_dim,
            "associative_dim": self.associative_dim,
            "output_dim": self.output_dim,
            "memory_size": self.memory_size,
            "beta": float(self.beta),
            "num_updates": int(self.config.num_updates),
            "dtype": str(self.dtype),
            "device": str(self.config.device),
            "memory_policy": str(self.config.memory_policy),
            "tt_backend": str(self.config.tt_backend),
            "tt_attached": self.tt_attached,
            "dense_parameter_count": self.dense_parameter_count(),
            "parameter_count": self.parameter_count(),
            "step_count": int(self.step_count),
            "write_index": int(self.write_index),
            "attachment_error": self.attachment_error,
        }

    def dense_parameter_count(self) -> int:
        return int(self.memory.size + self.W_q.size + self.W_k.size + self.W_v.size)

    def tt_parameter_count(self) -> Optional[int]:
        if not self.tt_attached:
            return None
        total = int(self.memory.size)
        for obj in (self.tt_q, self.tt_k, self.tt_v):
            if hasattr(obj, "parameter_count"):
                total += int(obj.parameter_count())
            else:
                return None
        return total

    def parameter_count(self) -> int:
        return int(self.tt_parameter_count() or self.dense_parameter_count())

    def copy(self) -> "TensorizedModernHopfield":
        clone = TensorizedModernHopfield(
            ModernHopfieldConfig(**_json_safe(self.config)),
            memory_patterns=_to_cpu(self.memory).copy(),
            W_q=_to_cpu(self.W_q).copy(),
            W_k=_to_cpu(self.W_k).copy(),
            W_v=_to_cpu(self.W_v).copy(),
        )
        clone.beta = float(self.beta)
        clone.step_count = int(self.step_count)
        clone.write_index = int(self.write_index)
        clone.attachment_error = self.attachment_error
        if self.tt_attached:
            clone.compress_projections_to_tt()
        return clone

    def validate(self) -> Dict[str, Any]:
        checks = {
            "memory_shape_ok": tuple(map(int, self.memory.shape)) == (self.memory_size, self.input_dim),
            "W_q_shape_ok": tuple(map(int, self.W_q.shape)) == (self.associative_dim, self.input_dim),
            "W_k_shape_ok": tuple(map(int, self.W_k.shape)) == (self.associative_dim, self.input_dim),
            "W_v_shape_ok": tuple(map(int, self.W_v.shape)) == (self.output_dim, self.input_dim),
            "finite": _all_finite(self.memory, self.W_q, self.W_k, self.W_v),
            "tt_attached": self.tt_attached,
        }
        checks["ok"] = bool(all(v for k, v in checks.items() if k != "tt_attached"))
        return checks

    # ------------------------------------------------------------------
    # Projection and energy
    # ------------------------------------------------------------------
    def _project(self, X: Array, W: Array, tt_obj: Any, out_dim: int, *, use_tt: bool = False) -> Array:
        Xd = _to_device(X, xp=self.xp, dtype=self.dtype)
        if self.config.sanitize_inputs:
            Xd = _sanitize_array(Xd).astype(self.dtype, copy=False)
        if int(Xd.shape[-1]) != self.input_dim:
            raise ValueError(f"Projection input final dim {int(Xd.shape[-1])} != input_dim {self.input_dim}.")
        leading = tuple(map(int, Xd.shape[:-1]))
        Xf = Xd.reshape(-1, self.input_dim)
        if use_tt and tt_obj is not None:
            try:
                y = tt_obj.apply(_to_cpu(Xf))
                yd = _to_device(y, xp=self.xp, dtype=self.dtype)
            except BaseException as exc:
                self.attachment_error = f"tt_apply_failed: {exc!r}"
                yd = Xf @ W.T
        else:
            yd = Xf @ W.T
        return yd.reshape(leading + (out_dim,))

    def project_queries(self, queries: Array, *, use_tt: Optional[bool] = None) -> Array:
        use = self.tt_attached if use_tt is None else bool(use_tt)
        q = self._project(queries, self.W_q, self.tt_q, self.associative_dim, use_tt=use)
        if self.config.normalize_queries:
            q = _row_normalize(q, self.config.normalization_eps).astype(self.dtype, copy=False)
        return q

    def project_keys(self, memory: Array, *, use_tt: Optional[bool] = None) -> Array:
        use = self.tt_attached if use_tt is None else bool(use_tt)
        k = self._project(memory, self.W_k, self.tt_k, self.associative_dim, use_tt=use)
        if self.config.normalize_patterns:
            k = _row_normalize(k, self.config.normalization_eps).astype(self.dtype, copy=False)
        return k

    def project_values(self, memory: Array, *, use_tt: Optional[bool] = None) -> Array:
        use = self.tt_attached if use_tt is None else bool(use_tt)
        v = self._project(memory, self.W_v, self.tt_v, self.output_dim, use_tt=use)
        if self.config.normalize_values:
            v = _row_normalize(v, self.config.normalization_eps).astype(self.dtype, copy=False)
        return v

    def attention_logits(self, queries: Array, memory: Optional[Array] = None) -> Array:
        mem = self.memory if memory is None else _to_device(memory, xp=self.xp, dtype=self.dtype)
        Q = self.project_queries(queries)
        K = self.project_keys(mem)
        if K.ndim != 2:
            raise ValueError("attention_logits expects shared 2D memory.")
        return float(self.beta) * (Q.reshape(-1, self.associative_dim) @ K.reshape(-1, self.associative_dim).T)

    def energy(self, query_state: Array, keys: Optional[Array] = None) -> Array:
        """Compute the continuous modern Hopfield energy per associative query state."""
        Q = _to_device(query_state, xp=self.xp, dtype=self.dtype)
        K = self.project_keys(self.memory) if keys is None else _to_device(keys, xp=self.xp, dtype=self.dtype)
        if K.ndim != 2:
            raise ValueError("energy expects shared 2D key memory.")
        if int(Q.shape[-1]) != self.associative_dim:
            # Interpret raw query input and project it when needed.
            Q = self.project_queries(Q)
        logits_raw = Q.reshape(-1, self.associative_dim) @ K.reshape(-1, self.associative_dim).T
        lse = _logsumexp_stable(logits_raw, beta=float(self.beta), axis=-1)
        qnorm = 0.5 * self.xp.sum(Q.reshape(-1, self.associative_dim) ** 2, axis=-1)
        M = self.xp.max(self.xp.linalg.norm(K.reshape(-1, self.associative_dim), axis=-1)) if int(K.size) else 0.0
        e = -lse + qnorm + (math.log(max(1, int(K.shape[0]))) / float(self.beta)) + 0.5 * (M ** 2)
        return e.reshape(Q.shape[:-1])

    def separation_stats(self, memory: Optional[Array] = None) -> HopfieldSeparationStats:
        mem = self.memory if memory is None else _to_device(memory, xp=self.xp, dtype=self.dtype)
        K = np.asarray(_to_cpu(self.project_keys(mem)), dtype=np.float64).reshape(-1, self.associative_dim)
        n = int(K.shape[0])
        if n == 0:
            return HopfieldSeparationStats(0, self.associative_dim, float(self.beta), 0, 0, 0, 0, 0, 0, 0)
        norms2 = np.sum(K * K, axis=1)
        norms = np.sqrt(norms2)
        if n == 1:
            sep = np.array([float("inf")])
            nn = np.array([-float("inf")])
        else:
            sims = K @ K.T
            np.fill_diagonal(sims, -np.inf)
            nn = np.max(sims, axis=1)
            sep = norms2 - nn
        finite_sep = sep[np.isfinite(sep)]
        if finite_sep.size == 0:
            finite_sep = np.array([0.0])
        finite_nn = nn[np.isfinite(nn)]
        if finite_nn.size == 0:
            finite_nn = np.array([0.0])
        return HopfieldSeparationStats(
            memory_size=n,
            associative_dim=self.associative_dim,
            beta=float(self.beta),
            norm_min=float(np.min(norms)),
            norm_mean=float(np.mean(norms)),
            norm_max=float(np.max(norms)),
            separation_min=float(np.min(finite_sep)),
            separation_mean=float(np.mean(finite_sep)),
            separation_max=float(np.max(finite_sep)),
            nearest_similarity_mean=float(np.mean(finite_nn)),
        )

    # ------------------------------------------------------------------
    # Association / update
    # ------------------------------------------------------------------
    def _associate_shared_memory(
        self,
        queries: Array,
        memory: Array,
        *,
        values: Optional[Array] = None,
        num_updates: Optional[int] = None,
        return_weights: bool = False,
        return_logits: bool = False,
    ) -> HopfieldRetrievalResult:
        Q_raw = _to_device(queries, xp=self.xp, dtype=self.dtype)
        if self.config.sanitize_inputs:
            Q_raw = _sanitize_array(Q_raw).astype(self.dtype, copy=False)
        original_shape = tuple(map(int, Q_raw.shape))
        if Q_raw.ndim == 1:
            Q_raw = Q_raw.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
        if int(Q_raw.shape[-1]) != self.input_dim:
            raise ValueError(f"query final dim must be input_dim={self.input_dim}; got {original_shape}.")
        leading = tuple(map(int, Q_raw.shape[:-1]))
        Q = self.project_queries(Q_raw).reshape(-1, self.associative_dim)

        M_raw = _to_device(memory, xp=self.xp, dtype=self.dtype)
        if self.config.sanitize_inputs:
            M_raw = _sanitize_array(M_raw).astype(self.dtype, copy=False)
        if M_raw.ndim != 2:
            raise ValueError(f"shared memory must be 2D, got shape {tuple(M_raw.shape)}.")
        if int(M_raw.shape[-1]) != self.input_dim:
            raise ValueError(f"memory final dim must be input_dim={self.input_dim}; got {tuple(M_raw.shape)}.")
        K = self.project_keys(M_raw).reshape(-1, self.associative_dim)
        if values is None:
            V = self.project_values(M_raw).reshape(-1, self.output_dim)
        else:
            V0 = _to_device(values, xp=self.xp, dtype=self.dtype)
            if self.config.sanitize_inputs:
                V0 = _sanitize_array(V0).astype(self.dtype, copy=False)
            if V0.ndim != 2 or int(V0.shape[0]) != int(M_raw.shape[0]):
                raise ValueError("values must have shape (memory_size, value_dim).")
            if int(V0.shape[-1]) != self.output_dim:
                V0 = _to_device(_resize_last_dim(V0, self.output_dim, dtype=self.dtype), xp=self.xp, dtype=self.dtype)
            V = V0.reshape(-1, self.output_dim)

        n_updates = int(self.config.num_updates if num_updates is None else max(1, num_updates))
        weights = None
        logits = None
        for _ in range(n_updates):
            logits = float(self.beta) * (Q @ K.T)
            if self.config.attention_clip is not None and self.config.attention_clip > 0:
                logits = self.xp.clip(logits, -float(self.config.attention_clip), float(self.config.attention_clip))
            weights = _softmax_stable(logits, axis=-1)
            if n_updates > 1:
                Q = weights @ K
        assert weights is not None
        Z = weights @ V
        if self.config.output_clip is not None and self.config.output_clip > 0:
            Z = self.xp.clip(Z, -float(self.config.output_clip), float(self.config.output_clip))
        E = self.energy(Q, K)

        out = Z.reshape(leading + (self.output_dim,))
        q_state = Q.reshape(leading + (self.associative_dim,))
        if squeeze:
            out = out.reshape(self.output_dim)
            q_state = q_state.reshape(self.associative_dim)
        self._finite_guard("associate_shared", out, q_state, weights)
        stored_weights = weights.reshape(leading + (int(K.shape[0]),)) if not squeeze else weights.reshape(int(K.shape[0]))
        return HopfieldRetrievalResult(
            output=out,
            weights=stored_weights if return_weights else None,
            query_state=q_state,
            keys=K,
            values=V,
            energy=E,
            original_query_shape=original_shape,
            memory_shape=tuple(map(int, M_raw.shape)),
            num_updates=n_updates,
            logits=(logits.reshape(leading + (int(K.shape[0]),)) if return_logits and not squeeze else (logits.reshape(int(K.shape[0])) if return_logits and squeeze else None)),
        )

    def _associate_batched_memory(
        self,
        queries: Array,
        memory: Array,
        *,
        values: Optional[Array] = None,
        num_updates: Optional[int] = None,
        return_weights: bool = False,
        return_logits: bool = False,
    ) -> HopfieldRetrievalResult:
        Q_raw = _to_device(queries, xp=self.xp, dtype=self.dtype)
        M_raw = _to_device(memory, xp=self.xp, dtype=self.dtype)
        if self.config.sanitize_inputs:
            Q_raw = _sanitize_array(Q_raw).astype(self.dtype, copy=False)
            M_raw = _sanitize_array(M_raw).astype(self.dtype, copy=False)
        if M_raw.ndim != 3:
            raise ValueError(f"batched memory must be 3D (B,N,D), got shape {tuple(M_raw.shape)}.")
        B, N, D = map(int, M_raw.shape)
        if D != self.input_dim:
            raise ValueError(f"memory final dim must be input_dim={self.input_dim}; got {D}.")

        original_shape = tuple(map(int, Q_raw.shape))
        if Q_raw.ndim == 1:
            Q_raw = self.xp.broadcast_to(Q_raw.reshape(1, 1, -1), (B, 1, self.input_dim))
        elif Q_raw.ndim == 2:
            if int(Q_raw.shape[-1]) != self.input_dim:
                raise ValueError(f"query final dim must be input_dim={self.input_dim}; got {original_shape}.")
            Q_raw = self.xp.broadcast_to(Q_raw.reshape(1, int(Q_raw.shape[0]), self.input_dim), (B, int(Q_raw.shape[0]), self.input_dim))
        elif Q_raw.ndim == 3:
            if int(Q_raw.shape[0]) != B:
                raise ValueError("batched query first dimension must match batched memory.")
        else:
            raise ValueError(f"queries must be 1D, 2D, or 3D, got shape {original_shape}.")
        if int(Q_raw.shape[-1]) != self.input_dim:
            raise ValueError(f"query final dim must be input_dim={self.input_dim}; got {original_shape}.")
        S = int(Q_raw.shape[1])

        Q = self.project_queries(Q_raw.reshape(B * S, self.input_dim)).reshape(B, S, self.associative_dim)
        K = self.project_keys(M_raw.reshape(B * N, self.input_dim)).reshape(B, N, self.associative_dim)
        if values is None:
            V = self.project_values(M_raw.reshape(B * N, self.input_dim)).reshape(B, N, self.output_dim)
        else:
            V0 = _to_device(values, xp=self.xp, dtype=self.dtype)
            if self.config.sanitize_inputs:
                V0 = _sanitize_array(V0).astype(self.dtype, copy=False)
            if V0.ndim != 3 or int(V0.shape[0]) != B or int(V0.shape[1]) != N:
                raise ValueError("batched values must have shape (B, N, output_dim).")
            if int(V0.shape[-1]) != self.output_dim:
                V0 = _to_device(_resize_last_dim(V0, self.output_dim, dtype=self.dtype), xp=self.xp, dtype=self.dtype)
            V = V0

        n_updates = int(self.config.num_updates if num_updates is None else max(1, num_updates))
        weights = None
        logits = None
        for _ in range(n_updates):
            logits = float(self.beta) * self.xp.einsum("bsa,bna->bsn", Q, K)
            if self.config.attention_clip is not None and self.config.attention_clip > 0:
                logits = self.xp.clip(logits, -float(self.config.attention_clip), float(self.config.attention_clip))
            weights = _softmax_stable(logits, axis=-1)
            if n_updates > 1:
                Q = self.xp.einsum("bsn,bna->bsa", weights, K)
        assert weights is not None
        Z = self.xp.einsum("bsn,bno->bso", weights, V)
        if self.config.output_clip is not None and self.config.output_clip > 0:
            Z = self.xp.clip(Z, -float(self.config.output_clip), float(self.config.output_clip))

        self._finite_guard("associate_batched", Z, Q, weights)
        return HopfieldRetrievalResult(
            output=Z,
            weights=weights if return_weights else None,
            query_state=Q,
            keys=K,
            values=V,
            energy=None,
            original_query_shape=original_shape,
            memory_shape=tuple(map(int, M_raw.shape)),
            num_updates=n_updates,
            logits=logits if return_logits else None,
        )

    def associate(
        self,
        queries: Array,
        *,
        memory: Optional[Array] = None,
        values: Optional[Array] = None,
        num_updates: Optional[int] = None,
        return_weights: bool = False,
        return_logits: bool = False,
        update_memory: Optional[bool] = None,
    ) -> HopfieldRetrievalResult:
        """Associate query vectors with stored patterns using modern Hopfield retrieval."""
        mem = self.memory if memory is None else _to_device(memory, xp=self.xp, dtype=self.dtype)
        if mem.ndim == 3:
            result = self._associate_batched_memory(queries, mem, values=values, num_updates=num_updates, return_weights=return_weights, return_logits=return_logits)
        else:
            result = self._associate_shared_memory(queries, mem, values=values, num_updates=num_updates, return_weights=return_weights, return_logits=return_logits)
        self.last_result = result if self.config.retain_last_weights or return_weights else result
        self.step_count += 1
        do_write = self.config.store_inputs_after_step if update_memory is None else bool(update_memory)
        if do_write and memory is None:
            self.write(queries)
        return result

    def retrieve_indices(self, queries: Array, *, memory: Optional[Array] = None, num_updates: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return argmax memory index and confidence for each query."""
        res = self.associate(queries, memory=memory, num_updates=num_updates, return_weights=True, update_memory=False)
        W = np.asarray(_to_cpu(res.weights), dtype=np.float64)
        if W.ndim == 1:
            return np.array([int(np.argmax(W))]), np.array([float(np.max(W))])
        flat = W.reshape(-1, W.shape[-1])
        return np.argmax(flat, axis=1).astype(np.int64), np.max(flat, axis=1).astype(np.float64)

    def diagnostics(self, result: Optional[HopfieldRetrievalResult] = None) -> HopfieldDiagnostics:
        res = result or self.last_result
        if res is None:
            return HopfieldDiagnostics(0, self.memory_size, self.associative_dim, self.output_dim, float(self.beta), int(self.config.num_updates), 0.0, 0.0, 0.0, 0.0, 0.0, None)
        W = res.weights
        if W is None:
            entropy = 0.0
            max_mean = 0.0
            eff = 0.0
            out_shape = np.asarray(_to_cpu(res.output)).shape
            batch = int(np.prod(out_shape[:-1])) if len(out_shape) > 1 else 1
        else:
            Wcpu = np.asarray(_to_cpu(W), dtype=np.float64).reshape(-1, int(np.asarray(_to_cpu(W)).shape[-1]))
            entropy_vals = -np.sum(Wcpu * np.log(np.maximum(Wcpu, 1e-12)), axis=-1) if Wcpu.size else np.zeros((0,))
            entropy = float(np.mean(entropy_vals)) if entropy_vals.size else 0.0
            eff = float(np.mean(np.exp(entropy_vals))) if entropy_vals.size else 0.0
            max_mean = float(np.mean(np.max(Wcpu, axis=-1))) if Wcpu.size else 0.0
            batch = int(Wcpu.shape[0])
        Emean = Emin = Emax = None
        if res.energy is not None:
            e_cpu = np.asarray(_to_cpu(res.energy), dtype=np.float64)
            if e_cpu.size:
                Emean = float(np.mean(e_cpu))
                Emin = float(np.min(e_cpu))
                Emax = float(np.max(e_cpu))
        return HopfieldDiagnostics(
            batch_size=batch,
            memory_size=int(res.memory_shape[-2] if len(res.memory_shape) >= 2 else self.memory_size),
            associative_dim=self.associative_dim,
            output_dim=self.output_dim,
            beta=float(self.beta),
            num_updates=int(res.num_updates),
            output_norm=_safe_norm(res.output),
            query_state_norm=_safe_norm(res.query_state),
            attention_entropy_mean=entropy,
            attention_max_mean=max_mean,
            attention_effective_patterns_mean=eff,
            energy_mean=Emean,
            energy_min=Emin,
            energy_max=Emax,
        )

    # ------------------------------------------------------------------
    # Online memory write
    # ------------------------------------------------------------------
    def write(self, patterns: Array) -> None:
        """Write raw input-space patterns into memory according to memory_policy."""
        if self.config.memory_policy == "static":
            return
        arr = _to_device(_resize_last_dim(patterns, self.input_dim, dtype=self.dtype), xp=self.xp, dtype=self.dtype)
        if self.config.sanitize_inputs:
            arr = _sanitize_array(arr).astype(self.dtype, copy=False)
        arr = arr.reshape(-1, self.input_dim)
        arr_np = _to_cpu(arr)
        arr_np = self._preprocess_patterns(arr_np)
        arr = _to_device(arr_np, xp=self.xp, dtype=self.dtype)
        if int(arr.shape[0]) == 0:
            return

        if self.config.memory_policy == "ring":
            for i in range(int(arr.shape[0])):
                self.memory[self.write_index % self.memory_size] = arr[i]
                self.write_index = (self.write_index + 1) % self.memory_size
        elif self.config.memory_policy == "ema":
            K = self.project_keys(self.memory)
            Q = self.project_keys(arr)
            sims = Q @ K.T
            idx = self.xp.argmax(sims, axis=-1)
            decay = float(self.config.memory_decay)
            for i in range(int(arr.shape[0])):
                j = int(idx[i].item()) if hasattr(idx[i], "item") else int(idx[i])
                self.memory[j] = (1.0 - decay) * self.memory[j] + decay * arr[i]
            if self.config.normalize_patterns:
                self.memory = _row_normalize(self.memory, self.config.normalization_eps).astype(self.dtype, copy=False)
        self._finite_guard("write", self.memory)

    def reset_memory(self, memory_patterns: Optional[Array] = None) -> None:
        self.memory = self._init_memory(memory_patterns)
        self.write_index = 0
        self.last_result = None
        self.step_count = 0

    # ------------------------------------------------------------------
    # TensorTrain integration
    # ------------------------------------------------------------------
    def _tt_config(self) -> Any:
        if not _TN_OK:
            raise RuntimeError("tn.py could not be imported; TensorTrain compression is unavailable.")
        kwargs = dict(
            dtype=self.dtype,
            device="cpu",
            check_finite=bool(self.config.check_finite),
            deterministic=bool(self.config.tt_deterministic),
            seed=int(self.config.seed),
            max_dense_entries=int(self.config.tt_max_dense_entries),
            consensus_safe=bool(self.config.tt_consensus_safe),
        )
        return tn.TTConfig(**kwargs)

    def _compress_matrix(self, W: Array, out_dim: int, in_dim: int, name: str) -> Tuple[Any, HopfieldCompressionReport]:
        if not _TN_OK:
            raise RuntimeError("tn.py could not be imported; TensorTrain compression is unavailable.")
        W_cpu = np.asarray(_to_cpu(W), dtype=np.float64)
        try:
            if hasattr(tn, "suggest_mpo_modes"):
                out_modes, in_modes = tn.suggest_mpo_modes(out_dim, in_dim, int(self.config.tt_num_modes))
            else:
                out_modes = _factorize_modes(out_dim, self.config.tt_num_modes)
                in_modes = _factorize_modes(in_dim, self.config.tt_num_modes)
            tt_cfg = self._tt_config()
            if hasattr(tn, "dense_to_tt"):
                tt_obj = tn.dense_to_tt(
                    W_cpu,
                    output_dims=out_modes,
                    input_dims=in_modes,
                    max_bond_dim=int(self.config.tt_max_bond_dim),
                    dtype=self.dtype,
                    energy_tol=self.config.tt_energy_tol,
                    device="cpu",
                    use_scipy_gesdd=bool(tt_cfg.svd_use_scipy_gesdd),
                    svd_jitter=float(tt_cfg.svd_jitter),
                    stable_factor_dtype=tt_cfg.stable_factor_dtype,
                    check_finite=bool(tt_cfg.check_finite),
                    seed=tt_cfg.seed,
                    deterministic=bool(tt_cfg.deterministic),
                    consensus_safe=bool(tt_cfg.consensus_safe),
                )
            else:
                tt_obj = tn.TensorTrain.from_dense(
                    W_cpu,
                    output_dims=list(out_modes),
                    input_dims=list(in_modes),
                    max_bond_dim=int(self.config.tt_max_bond_dim),
                    dtype=self.dtype,
                    energy_tol=self.config.tt_energy_tol,
                    device="cpu",
                    config=tt_cfg,
                )
            dense_params = int(W_cpu.size)
            tt_params = int(tt_obj.parameter_count()) if hasattr(tt_obj, "parameter_count") else None
            try:
                W_hat = np.asarray(tt_obj.to_matrix(max_entries=int(max(dense_params * 2, 1))), dtype=np.float64)
                rel = float(np.linalg.norm(W_cpu - W_hat) / (np.linalg.norm(W_cpu) + 1e-12))
            except Exception:
                rel = None
            report = HopfieldCompressionReport(
                projection=name,
                dense_shape=(int(out_dim), int(in_dim)),
                dense_parameters=dense_params,
                tt_parameters=tt_params,
                compression_ratio=(None if tt_params is None or tt_params == 0 else float(dense_params / tt_params)),
                relative_fro_error=rel,
                output_dims=[int(x) for x in getattr(tt_obj, "output_dims", out_modes)],
                input_dims=[int(x) for x in getattr(tt_obj, "input_dims", in_modes)],
                bond_ranks=[int(x) for x in (tt_obj.bond_ranks() if hasattr(tt_obj, "bond_ranks") else [])],
                status="ok",
            )
            return tt_obj, report
        except BaseException as exc:
            report = HopfieldCompressionReport(
                projection=name,
                dense_shape=(int(out_dim), int(in_dim)),
                dense_parameters=int(W_cpu.size),
                tt_parameters=None,
                compression_ratio=None,
                relative_fro_error=None,
                output_dims=[],
                input_dims=[],
                bond_ranks=[],
                status="failed",
                error=repr(exc),
            )
            raise RuntimeError(f"TT compression failed for {name}: {exc!r}") from exc

    def compress_projections_to_tt(self) -> Dict[str, HopfieldCompressionReport]:
        self.tt_q, rq = self._compress_matrix(self.W_q, self.associative_dim, self.input_dim, "q")
        self.tt_k, rk = self._compress_matrix(self.W_k, self.associative_dim, self.input_dim, "k")
        self.tt_v, rv = self._compress_matrix(self.W_v, self.output_dim, self.input_dim, "v")
        self.compression_reports = {"q": rq, "k": rk, "v": rv}
        return dict(self.compression_reports)

    def detach_tt(self) -> None:
        self.tt_q = self.tt_k = self.tt_v = None
        self.compression_reports = {}

    def compression_summary(self) -> Dict[str, Any]:
        return _json_safe({
            "tt_attached": self.tt_attached,
            "dense_parameter_count": self.dense_parameter_count(),
            "tt_parameter_count": self.tt_parameter_count(),
            "reports": self.compression_reports,
        })

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": HOPFIELD_VERSION,
            "config": _json_safe(self.config),
            "memory": _to_cpu(self.memory),
            "W_q": _to_cpu(self.W_q),
            "W_k": _to_cpu(self.W_k),
            "W_v": _to_cpu(self.W_v),
            "beta": float(self.beta),
            "step_count": int(self.step_count),
            "write_index": int(self.write_index),
            "compression_reports": _json_safe(self.compression_reports),
        }

    def save_npz(self, path: PathLike, *, compressed: bool = True) -> None:
        st = self.state_dict()
        meta = {
            "format": HOPFIELD_NPZ_FORMAT,
            "version": HOPFIELD_VERSION,
            "config": st["config"],
            "beta": st["beta"],
            "step_count": st["step_count"],
            "write_index": st["write_index"],
            "compression_reports": st["compression_reports"],
        }
        arrays: Dict[str, Any] = {
            "__metadata_json__": np.array(_json_dumps(meta)),
            "memory": st["memory"],
            "W_q": st["W_q"],
            "W_k": st["W_k"],
            "W_v": st["W_v"],
        }
        _atomic_save_npz(path, arrays, compressed=compressed)

    @classmethod
    def load_npz(cls, path: PathLike, *, device: Optional[str] = None, tt_backend: Optional[str] = None) -> "TensorizedModernHopfield":
        with np.load(Path(path), allow_pickle=False) as data:
            if "__metadata_json__" not in data:
                raise ValueError("Not a TensorizedModernHopfield NPZ file: missing metadata.")
            meta = json.loads(str(data["__metadata_json__"].item()))
            fmt = str(meta.get("format", ""))
            if fmt and fmt != HOPFIELD_NPZ_FORMAT and not fmt.startswith("ProjectChimera.TensorizedModernHopfield"):
                raise ValueError(f"Unsupported Hopfield NPZ format: {fmt}")
            cfg_dict = dict(meta["config"])
            if device is not None:
                cfg_dict["device"] = device
            if tt_backend is not None:
                cfg_dict["tt_backend"] = tt_backend
            cfg = ModernHopfieldConfig(**cfg_dict).normalized()
            obj = cls(
                cfg,
                memory_patterns=np.asarray(data["memory"]),
                W_q=np.asarray(data["W_q"]),
                W_k=np.asarray(data["W_k"]),
                W_v=np.asarray(data["W_v"]),
            )
            obj.beta = float(meta.get("beta", obj.beta))
            obj.step_count = int(meta.get("step_count", 0))
            obj.write_index = int(meta.get("write_index", 0))
            return obj


# =============================================================================
# Layer wrappers
# =============================================================================


class HopfieldAssociationLayer:
    """Hopfield layer for associating query set R with memory/key set Y."""

    def __init__(self, core: TensorizedModernHopfield):
        self.core = core

    def __call__(self, queries: Array, memory: Optional[Array] = None, *, return_weights: bool = False) -> Array:
        return self.forward(queries, memory=memory, return_weights=return_weights).output

    def forward(self, queries: Array, memory: Optional[Array] = None, *, return_weights: bool = False) -> HopfieldRetrievalResult:
        return self.core.associate(queries, memory=memory, return_weights=return_weights)


class HopfieldPoolingLayer:
    """
    HopfieldPooling layer with static query patterns.

    For memory/set input Y of shape (N,D) or (B,N,D), returns a fixed number of
    pooled vectors corresponding to the learned/static query patterns.
    """

    def __init__(
        self,
        core: TensorizedModernHopfield,
        num_queries: int = 1,
        query_patterns: Optional[Array] = None,
        *,
        seed: Optional[int] = None,
    ) -> None:
        self.core = core
        self.num_queries = int(max(1, num_queries))
        rng = np.random.default_rng(_stable_seed(core.config.seed if seed is None else int(seed), "hopfield_pool_queries"))
        if query_patterns is None:
            q = rng.normal(0.0, 0.1, size=(self.num_queries, core.input_dim)).astype(core.dtype)
        else:
            q = _resize_last_dim(query_patterns, core.input_dim, dtype=core.dtype)
            if q.ndim == 1:
                q = q.reshape(1, -1)
            if int(q.shape[0]) != self.num_queries:
                q2 = np.zeros((self.num_queries, core.input_dim), dtype=core.dtype)
                n = min(self.num_queries, int(q.shape[0]))
                q2[:n] = q[:n]
                if n < self.num_queries:
                    q2[n:] = rng.normal(0.0, 0.1, size=(self.num_queries - n, core.input_dim)).astype(core.dtype)
                q = q2
        self.query_patterns = _to_device(q, xp=core.xp, dtype=core.dtype)

    def __call__(self, memory: Array, *, return_weights: bool = False) -> Array:
        return self.forward(memory, return_weights=return_weights).output

    def forward(self, memory: Array, *, return_weights: bool = False) -> HopfieldRetrievalResult:
        return self.core.associate(self.query_patterns, memory=memory, return_weights=return_weights)

    def state_dict(self) -> Dict[str, Any]:
        return {"query_patterns": _to_cpu(self.query_patterns), "num_queries": int(self.num_queries)}


class HopfieldPrototypeLayer:
    """
    HopfieldLayer-style fixed prototype memory.

    The memory can be a training/reference/prototype set. Query vectors retrieve
    weighted value averages from that set, enabling nearest-neighbor, LVQ-like,
    SVM-like, or retrieval-augmented behavior.
    """

    def __init__(self, core: TensorizedModernHopfield, prototypes: Optional[Array] = None):
        self.core = core
        if prototypes is not None:
            self.core.reset_memory(prototypes)

    def __call__(self, queries: Array, *, return_weights: bool = False) -> Array:
        return self.forward(queries, return_weights=return_weights).output

    def forward(self, queries: Array, *, return_weights: bool = False) -> HopfieldRetrievalResult:
        return self.core.associate(queries, return_weights=return_weights)


# =============================================================================
# Akkurat-compatible runtime adapter
# =============================================================================


@dataclass
class AkkuratHopfieldConfig:
    """Configuration for Hopfield-as-AtomRuntime adapter."""

    adapter_id: str = "akkurat_hopfield_adapter"
    input_dim: int = 3
    feature_dim: int = 64
    output_dim: int = 64
    associative_dim: Optional[int] = None
    memory_size: int = 64

    beta: Optional[float] = None
    num_updates: int = 1
    seed: int = 2027
    dtype: str = "float32"
    device: str = "cpu"

    normalize_queries: bool = False
    normalize_patterns: bool = True
    normalize_values: bool = False
    memory_policy: str = "ring"  # ring is useful for streaming adapter mode
    memory_decay: float = 0.05
    store_inputs_after_step: bool = True
    output_activation: str = "tanh"  # tanh | sigmoid | linear
    output_clip: Optional[float] = 10.0

    tt_backend: str = "dense"  # dense | tensor_train | auto
    tt_max_bond_dim: int = 16
    tt_energy_tol: Optional[float] = 0.999

    atomtn_root: str = ""
    akkurat_root: str = ""
    strict: bool = False
    fail_fast: bool = False
    check_finite: bool = True

    def normalized(self) -> "AkkuratHopfieldConfig":
        cfg = copy.deepcopy(self)
        cfg.input_dim = int(max(1, cfg.input_dim))
        cfg.feature_dim = int(max(1, cfg.feature_dim))
        cfg.output_dim = int(max(1, cfg.output_dim))
        cfg.associative_dim = int(max(1, cfg.associative_dim or cfg.feature_dim))
        cfg.memory_size = int(max(1, cfg.memory_size))
        cfg.num_updates = int(max(1, cfg.num_updates))
        cfg.memory_policy = str(cfg.memory_policy or "ring").lower().strip()
        if cfg.memory_policy not in {"static", "ring", "ema"}:
            cfg.memory_policy = "ring"
        cfg.output_activation = str(cfg.output_activation or "tanh").lower().strip()
        if cfg.output_activation not in {"tanh", "sigmoid", "linear"}:
            cfg.output_activation = "tanh"
        cfg.tt_backend = str(cfg.tt_backend or "dense").lower().strip()
        if cfg.tt_backend not in {"dense", "tensor_train", "auto"}:
            cfg.tt_backend = "dense"
        return cfg


@dataclass
class AkkuratHopfieldStepResult:
    ok: bool
    step: int
    ts: str
    features: np.ndarray
    output: np.ndarray
    query_state: np.ndarray
    metrics: Dict[str, Any]
    health: Dict[str, Any]
    elapsed_s: float = 0.0
    error: Optional[str] = None
    warnings: Optional[List[str]] = None

    def __post_init__(self) -> None:
        if self.warnings is None:
            self.warnings = []

    def to_dict(self) -> Dict[str, Any]:
        return _json_safe(self)


class AkkuratHopfieldRuntime:
    """Atom-runtime compatible wrapper around TensorizedModernHopfield."""

    def __init__(
        self,
        cfg: Optional[AkkuratHopfieldConfig] = None,
        *,
        core: Optional[TensorizedModernHopfield] = None,
        memory_patterns: Optional[Array] = None,
    ) -> None:
        self.cfg = (cfg or AkkuratHopfieldConfig()).normalized()
        configure_paths(atomtn_root=(self.cfg.atomtn_root or None), akkurat_root=(self.cfg.akkurat_root or None))
        self.step_count = 0
        self.last_result: Optional[AkkuratHopfieldStepResult] = None
        self.attachment_errors: Dict[str, Optional[str]] = {"hopfield": None, "tn": None}
        self.atom_attached = True
        self.digital_twin_attached = False
        self.core = core if core is not None else self._build_core(memory_patterns)

        rng = np.random.default_rng(_stable_seed(self.cfg.seed, "hopfield_adapter_output"))
        self.output_W = rng.normal(
            0.0,
            1.0 / math.sqrt(max(1, self.cfg.feature_dim)),
            size=(self.cfg.output_dim, self.cfg.feature_dim),
        ).astype(np.float32)
        self.output_b = np.zeros((self.cfg.output_dim,), dtype=np.float32)

    def _build_core(self, memory_patterns: Optional[Array]) -> TensorizedModernHopfield:
        hcfg = ModernHopfieldConfig(
            input_dim=self.cfg.input_dim,
            associative_dim=int(self.cfg.associative_dim or self.cfg.feature_dim),
            output_dim=self.cfg.feature_dim,
            memory_size=self.cfg.memory_size,
            beta=self.cfg.beta,
            num_updates=self.cfg.num_updates,
            dtype=self.cfg.dtype,
            device=self.cfg.device,
            seed=self.cfg.seed,
            normalize_queries=self.cfg.normalize_queries,
            normalize_patterns=self.cfg.normalize_patterns,
            normalize_values=self.cfg.normalize_values,
            memory_policy=self.cfg.memory_policy,
            memory_decay=self.cfg.memory_decay,
            store_inputs_after_step=self.cfg.store_inputs_after_step,
            output_clip=self.cfg.output_clip,
            check_finite=self.cfg.check_finite,
            tt_backend=self.cfg.tt_backend,
            tt_max_bond_dim=self.cfg.tt_max_bond_dim,
            tt_energy_tol=self.cfg.tt_energy_tol,
        )
        try:
            core = TensorizedModernHopfield(hcfg, memory_patterns=memory_patterns)
            self.attachment_errors["tn"] = core.attachment_error
            return core
        except BaseException as exc:
            self.attachment_errors["hopfield"] = repr(exc)
            if self.cfg.fail_fast or self.cfg.strict:
                raise
            fallback = ModernHopfieldConfig(
                input_dim=self.cfg.input_dim,
                associative_dim=int(self.cfg.associative_dim or self.cfg.feature_dim),
                output_dim=self.cfg.feature_dim,
                memory_size=self.cfg.memory_size,
                seed=self.cfg.seed,
                tt_backend="dense",
            )
            return TensorizedModernHopfield(fallback, memory_patterns=memory_patterns)

    def _decode_output(self, features: np.ndarray) -> np.ndarray:
        y = (self.output_W @ features.reshape(-1) + self.output_b).astype(np.float32)
        act = self.cfg.output_activation
        if act == "tanh":
            y = np.tanh(y).astype(np.float32)
        elif act == "sigmoid":
            y = (1.0 / (1.0 + np.exp(-np.clip(y, -40.0, 40.0)))).astype(np.float32)
        if self.cfg.output_clip is not None and self.cfg.output_clip > 0:
            np.clip(y, -float(self.cfg.output_clip), float(self.cfg.output_clip), out=y)
        return y

    def step(self, external_input: Any, *, dt: float = 0.05) -> AkkuratHopfieldStepResult:
        t0 = time.perf_counter()
        ok = True
        err = None
        warnings: List[str] = []
        x = _as_float32_vector(external_input, expected_dim=self.cfg.input_dim, name="AkkuratHopfield input")
        try:
            res = self.core.associate(x, return_weights=True, update_memory=self.cfg.store_inputs_after_step)
            features = _as_float32_vector(_to_cpu(res.output), expected_dim=self.cfg.feature_dim, name="features")
            output = self._decode_output(features)
            diag = self.core.diagnostics(res)
            health = self.health_metrics()
            metrics = _json_safe(diag)
            qstate = _as_float32_vector(_to_cpu(res.query_state), expected_dim=self.core.associative_dim, name="query_state")
        except BaseException as exc:
            if self.cfg.fail_fast or self.cfg.strict:
                raise
            ok = False
            err = repr(exc)
            self.attachment_errors["hopfield"] = err
            features = np.zeros((self.cfg.feature_dim,), dtype=np.float32)
            output = np.zeros((self.cfg.output_dim,), dtype=np.float32)
            qstate = np.zeros((int(self.cfg.associative_dim or self.cfg.feature_dim),), dtype=np.float32)
            metrics = {}
            health = {"stable": False, "error": err}
            warnings.append("hopfield_step_failed")

        elapsed = float(time.perf_counter() - t0)
        result = AkkuratHopfieldStepResult(
            ok=bool(ok),
            step=int(self.step_count),
            ts=_now_iso(),
            features=features.astype(np.float32, copy=False),
            output=output.astype(np.float32, copy=False),
            query_state=qstate.astype(np.float32, copy=False),
            metrics=metrics,
            health=health,
            elapsed_s=elapsed,
            error=err,
            warnings=warnings,
        )
        self.step_count += 1
        self.last_result = result
        return result

    def step_sequence(self, inputs: Iterable[Any], *, dt: float = 0.05) -> List[AkkuratHopfieldStepResult]:
        return [self.step(x, dt=dt) for x in inputs]

    def health_metrics(self) -> Dict[str, Any]:
        desc = self.core.describe()
        return {
            "stable": self.attachment_errors.get("hopfield") is None,
            "step_count": int(self.step_count),
            "core": desc,
            "attachment_errors": dict(self.attachment_errors),
            "last_ok": None if self.last_result is None else bool(self.last_result.ok),
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "kind": "AkkuratHopfieldRuntime",
            "version": HOPFIELD_VERSION,
            "cfg": _json_safe(self.cfg),
            "core": self.core.describe(),
            "output_W_shape": list(self.output_W.shape),
            "output_b_shape": list(self.output_b.shape),
            "health": self.health_metrics(),
        }

    def summary(self) -> str:
        h = self.health_metrics()
        return (
            f"AkkuratHopfieldRuntime(adapter_id={self.cfg.adapter_id!r}, "
            f"input_dim={self.cfg.input_dim}, feature_dim={self.cfg.feature_dim}, "
            f"output_dim={self.cfg.output_dim}, memory_size={self.core.memory_size}, "
            f"stable={h.get('stable')})"
        )


# =============================================================================
# Runtime builders / integration helpers
# =============================================================================


def build_hopfield_runtime(config: Optional[AkkuratHopfieldConfig] = None, **overrides: Any) -> AkkuratHopfieldRuntime:
    cfg = config or AkkuratHopfieldConfig()
    if overrides:
        payload = asdict(cfg)
        payload.update(overrides)
        cfg = AkkuratHopfieldConfig(**payload)
    return AkkuratHopfieldRuntime(cfg)


def build_from_hybrid_config(hybrid_cfg: Any, **overrides: Any) -> AkkuratHopfieldRuntime:
    input_dim = int(getattr(hybrid_cfg, "input_dim", 3))
    feature_dim = int(overrides.pop("feature_dim", getattr(hybrid_cfg, "atom_output_dim", getattr(hybrid_cfg, "control_dim", 64))))
    output_dim = int(overrides.pop("output_dim", feature_dim))
    seed = int(getattr(hybrid_cfg, "seed", 2027))
    cfg = AkkuratHopfieldConfig(input_dim=input_dim, feature_dim=feature_dim, output_dim=output_dim, seed=seed, **overrides)
    return AkkuratHopfieldRuntime(cfg)


def attach_hopfield_as_atom_runtime(hybrid_runtime: Any, **overrides: Any) -> AkkuratHopfieldRuntime:
    cfg = getattr(hybrid_runtime, "cfg", None)
    if cfg is None:
        adapter = build_hopfield_runtime(**overrides)
    else:
        adapter = build_from_hybrid_config(cfg, **overrides)
    try:
        hybrid_runtime.atom_runtime = adapter
        hybrid_runtime.enable_atom = True
    except Exception:
        pass
    if hasattr(hybrid_runtime, "attachment_errors") and isinstance(hybrid_runtime.attachment_errors, dict):
        hybrid_runtime.attachment_errors["atom"] = None
        hybrid_runtime.attachment_errors["hopfield"] = None
    return adapter


class HybridRuntimeHopfieldAugmentor:
    """
    Optional Hopfield memory over a hybrid runtime's fused states.

    This utility is intentionally non-invasive. It can be called after
    ``runtime.step(...)`` to write the latest fused_state into a memory and
    return a Hopfield-retrieved augmentation vector. It does not mutate the
    hybrid runtime's decoder unless the caller explicitly uses the returned
    vector.
    """

    def __init__(self, hybrid_runtime: Any, *, memory_size: int = 64, associative_dim: Optional[int] = None):
        self.runtime = hybrid_runtime
        control_dim = int(getattr(hybrid_runtime.cfg, "control_dim", 16))
        cfg = ModernHopfieldConfig(
            input_dim=control_dim,
            associative_dim=int(associative_dim or control_dim),
            output_dim=control_dim,
            memory_size=int(memory_size),
            seed=int(getattr(hybrid_runtime.cfg, "seed", 2027)),
            memory_policy="ring",
            store_inputs_after_step=True,
            normalize_patterns=True,
        )
        self.core = TensorizedModernHopfield(cfg)

    def update_from_last_result(self, *, return_weights: bool = False) -> HopfieldRetrievalResult:
        if getattr(self.runtime, "last_result", None) is None:
            raise RuntimeError("Hybrid runtime has no last_result. Call runtime.step(...) first.")
        fused = np.asarray(_to_cpu(self.runtime.last_result.fused_state), dtype=np.float32).reshape(-1)
        return self.core.associate(fused, return_weights=return_weights, update_memory=True)

    def snapshot(self) -> Dict[str, Any]:
        return {"kind": "HybridRuntimeHopfieldAugmentor", "core": self.core.describe()}


def build_hopfield_augmentor_for_hybrid_runtime(hybrid_runtime: Any, **kwargs: Any) -> HybridRuntimeHopfieldAugmentor:
    return HybridRuntimeHopfieldAugmentor(hybrid_runtime, **kwargs)


# =============================================================================
# Smoke tests / CLI
# =============================================================================


def _demo_inputs(input_dim: int, steps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    steps = int(max(1, steps))
    t = np.linspace(0.0, 2.0 * np.pi, steps, dtype=np.float32)
    cols = [np.sin(t), np.cos(t)]
    while len(cols) < int(input_dim):
        cols.append(rng.normal(0.0, 0.05, size=steps).astype(np.float32))
    return np.stack(cols[: int(input_dim)], axis=1).astype(np.float32)


def _smoke_test() -> Dict[str, Any]:
    cfg = ModernHopfieldConfig(
        input_dim=12,
        associative_dim=16,
        output_dim=10,
        memory_size=32,
        seed=123,
        num_updates=2,
        normalize_patterns=True,
        memory_policy="ring",
        store_inputs_after_step=True,
        tt_backend="auto",
        tt_max_bond_dim=8,
        tt_energy_tol=None,
    )
    core = TensorizedModernHopfield(cfg)
    rng = np.random.default_rng(321)
    Q = rng.normal(size=(5, cfg.input_dim)).astype(np.float32)
    res = core.associate(Q, return_weights=True, update_memory=True)
    if tuple(np.asarray(_to_cpu(res.output)).shape) != (5, cfg.output_dim):
        raise AssertionError("shared-memory association shape check failed")
    if not core.validate()["ok"]:
        raise AssertionError("core validation failed")

    bags = rng.normal(size=(3, 7, cfg.input_dim)).astype(np.float32)
    pool = HopfieldPoolingLayer(core, num_queries=2)
    pooled = pool.forward(bags, return_weights=True)
    if tuple(np.asarray(_to_cpu(pooled.output)).shape) != (3, 2, cfg.output_dim):
        raise AssertionError("batched pooling shape check failed")

    idx, conf = core.retrieve_indices(Q)
    if idx.shape[0] != 5 or conf.shape[0] != 5:
        raise AssertionError("retrieve_indices shape check failed")

    tmp = Path("/tmp/hopfield_smoke_core.npz")
    core.save_npz(tmp)
    loaded = TensorizedModernHopfield.load_npz(tmp, tt_backend="dense")
    res2 = loaded.associate(Q, return_weights=True, update_memory=False)
    if tuple(np.asarray(_to_cpu(res2.output)).shape) != (5, cfg.output_dim):
        raise AssertionError("save/load association shape check failed")

    patterns = generate_binary_patterns(5, 30, seed=11)
    classical = ClassicalHopfieldNetwork(ClassicalHopfieldConfig(dim=30, max_sweeps=20, seed=22), patterns=patterns)
    corrupted = corrupt_binary_patterns(patterns[0], 3, seed=33)
    cres = classical.run(corrupted)
    if cres.final_state.shape != (30,):
        raise AssertionError("classical Hopfield result shape check failed")

    adapter = AkkuratHopfieldRuntime(AkkuratHopfieldConfig(input_dim=3, feature_dim=16, output_dim=4, memory_size=8, seed=77))
    step = adapter.step([0.1, -0.2, 0.3])
    if not step.ok or step.features.shape != (16,) or step.output.shape != (4,):
        raise AssertionError("adapter step check failed")

    return {
        "ok": True,
        "version": HOPFIELD_VERSION,
        "core": core.describe(),
        "diagnostics": asdict(core.diagnostics(res)),
        "separation": asdict(core.separation_stats()),
        "compression": core.compression_summary(),
        "pooled_shape": list(np.asarray(_to_cpu(pooled.output)).shape),
        "classical": asdict(classical.diagnostics(trials=10, seed=44)),
        "adapter": adapter.snapshot(),
    }


def _hybrid_compat_smoke_test() -> Dict[str, Any]:
    configure_paths()
    try:
        hybrid_mod = importlib.import_module("akkurat_atom_hybrid")
    except Exception:
        import importlib.util

        candidate = Path("/mnt/data/Pasted code.py")
        if not candidate.exists():
            return {"ok": False, "skipped": True, "reason": "akkurat_atom_hybrid.py not importable"}
        spec = importlib.util.spec_from_file_location("akkurat_atom_hybrid", str(candidate))
        if spec is None or spec.loader is None:
            return {"ok": False, "skipped": True, "reason": "could not load Pasted code.py"}
        hybrid_mod = importlib.util.module_from_spec(spec)
        sys.modules["akkurat_atom_hybrid"] = hybrid_mod
        spec.loader.exec_module(hybrid_mod)

    HybridCfg = getattr(hybrid_mod, "AkkuratAtomHybridConfig")
    HybridRuntime = getattr(hybrid_mod, "AkkuratAtomHybridRuntime")
    cfg = HybridCfg(input_dim=3, atom_output_dim=16, control_dim=8, output_dim=4, enable_atom=True, enable_tcfc=True)
    adapter = build_from_hybrid_config(cfg, feature_dim=16, output_dim=16, memory_size=8)
    rt = HybridRuntime(cfg, atom_runtime=adapter)
    result = rt.step([0.1, -0.2, 0.3], dt=0.05)
    if not result.ok:
        raise AssertionError("hybrid runtime step failed")
    return {
        "ok": True,
        "hybrid_summary": rt.summary() if hasattr(rt, "summary") else "",
        "adapter_summary": adapter.summary(),
        "output_shape": list(np.asarray(result.output).shape),
        "atom_feature_shape": list(np.asarray(result.atom_features).shape),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tensorized modern Hopfield memory utilities.")
    p.add_argument("--smoke-test", action="store_true", help="Run deterministic module smoke test.")
    p.add_argument("--hybrid-compat-smoke-test", action="store_true", help="Run compatibility check against AkkuratAtomHybridRuntime if available.")
    p.add_argument("--backend-status", action="store_true", help="Print optional backend status.")
    p.add_argument("--version", action="store_true", help="Print module version.")
    p.add_argument("--demo", action="store_true", help="Run a short adapter demo.")
    p.add_argument("--input-dim", type=int, default=3)
    p.add_argument("--feature-dim", type=int, default=16)
    p.add_argument("--output-dim", type=int, default=4)
    p.add_argument("--memory-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=2027)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.version:
        print(HOPFIELD_VERSION)
        return 0
    if args.backend_status:
        print(json.dumps(_json_safe(hopfield_status()), indent=2, sort_keys=True))
        return 0
    if args.smoke_test:
        print(json.dumps(_json_safe(_smoke_test()), indent=2, sort_keys=True))
        return 0
    if args.hybrid_compat_smoke_test:
        print(json.dumps(_json_safe(_hybrid_compat_smoke_test()), indent=2, sort_keys=True))
        return 0
    if args.demo:
        rt = AkkuratHopfieldRuntime(
            AkkuratHopfieldConfig(
                input_dim=args.input_dim,
                feature_dim=args.feature_dim,
                output_dim=args.output_dim,
                memory_size=args.memory_size,
                seed=args.seed,
            )
        )
        X = _demo_inputs(args.input_dim, args.steps, args.seed)
        rows = [r.to_dict() for r in rt.step_sequence(X)]
        print(json.dumps(_json_safe({"summary": rt.summary(), "rows": rows}), indent=2, sort_keys=True))
        return 0
    _build_arg_parser().print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
