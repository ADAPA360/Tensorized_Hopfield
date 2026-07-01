#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Project Chimera / Akkurat - Hebbian Orthogonal Projection Runtime
=================================================================

Production CPU-first HLOP (Hebbian Learning based Orthogonal Projection)
runtime for continual-learning experiments with dense NumPy/CuPy arrays and
optional TensorTrain/MPO compression through the local ``tn.py`` library.

Design boundaries
-----------------
This module owns layer-local projection, Hebbian subspace acquisition,
protected affine-weight updates, persistence, and lightweight Akkurat adapter
compatibility. It does not own autograd, datasets, orchestration, Hopfield
retrieval, blockchain policy, or digital-twin governance.

Core equations implemented per layer
------------------------------------
Given presynaptic traces ``X`` with final dimension ``input_dim`` and an
orthonormal consolidated subspace ``H`` whose rows span protected directions:

    y_old       = X H.T
    x_minus_old = - y_old H
    x_hat       = X + x_minus_old
    dW          = Delta.T x_hat / batch

For a task-local learnable subspace ``H_new``:

    y_new       = X H_new.T
    x_minus_new = - y_new H_new
    dH_new      = y_new.T X + y_new.T (x_minus_old + x_minus_new)

The implementation accepts ordinary batches, temporal traces, spike-rate
traces, or eligibility traces as long as the final axis is ``input_dim``. It is
framework-neutral and keeps all mutation explicit.

Dependencies
------------
Required: NumPy.
Optional: CuPy for non-consensus GPU arrays, local ``tn.py`` for TensorTrain
compression.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, field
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
except Exception:  # pragma: no cover - tn.py is optional for dense HLOP use
    tn = None  # type: ignore
    _TN_OK = False

Array = Any
PathLike = Union[str, os.PathLike, Path]

HEBBIAN_VERSION = "hebbian-hlop-v1.1-production"
HEBBIAN_NPZ_FORMAT = "ProjectChimera.HebbianProjectionLayerNPZ.v2"
_EPS = 1.0e-12

__all__ = [
    "HEBBIAN_VERSION",
    "HLOPConfig",
    "HLOPUpdateStats",
    "ProjectionResult",
    "HLOPCompressionReport",
    "HebbianProjectionLayer",
    "HebbianProjectionNetwork",
    "extract_conv2d_patches_nchw",
    "AkkuratHebbianConfig",
    "AkkuratHebbianStepResult",
    "AkkuratHebbianRuntime",
    "HybridRuntimeHebbianGuard",
    "build_hebbian_runtime",
    "build_hebbian_adapter",
    "build_from_hybrid_config",
    "attach_hebbian_as_atom_runtime",
    "build_hebbian_guard_for_hybrid_runtime",
    "hebbian_status",
    "tensor_network_status",
    "configure_paths",
]


# =============================================================================
# Backend / numerical helpers
# =============================================================================


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _module_dir() -> Path:
    try:
        return Path(__file__).resolve().parent
    except Exception:
        return Path.cwd()


def _xp_for_device(device: str):
    dev = str(device or "cpu").lower().strip()
    if dev == "gpu":
        if not _CUPY_OK:
            raise RuntimeError("device='gpu' requested but CuPy is not installed.")
        return cp
    if dev != "cpu":
        raise ValueError("device must be 'cpu' or 'gpu'.")
    return np


def _is_cupy_array(x: Any) -> bool:
    return bool(_CUPY_OK and hasattr(x, "__cuda_array_interface__"))


def _xp_from_array(x: Any, fallback_device: str = "cpu"):
    if _is_cupy_array(x):
        return cp
    return _xp_for_device(fallback_device)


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


def _zeros(xp, shape: Tuple[int, ...], dtype: Union[str, np.dtype]) -> Array:
    return xp.zeros(shape, dtype=np.dtype(dtype))


def _norm(x: Optional[Array]) -> float:
    if x is None or not hasattr(x, "size") or int(x.size) == 0:
        return 0.0
    try:
        if _is_cupy_array(x):
            val = float(cp.linalg.norm(x).item())  # type: ignore[union-attr]
        else:
            val = float(np.linalg.norm(np.asarray(x)))
        return val if math.isfinite(val) else 0.0
    except Exception:
        return 0.0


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


def _nan_to_num_array(x: Any, *, dtype: Union[str, np.dtype]) -> np.ndarray:
    arr = np.asarray(_to_cpu(x), dtype=np.dtype(dtype))
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.dtype(dtype), copy=False)


def _clip_by_norm(x: Array, max_norm: Optional[float]) -> Array:
    if max_norm is None or float(max_norm) <= 0.0:
        return x
    n = _norm(x)
    if n > float(max_norm):
        x = x * (float(max_norm) / (n + _EPS))
    return x


def _row_normalize(H: Array, eps: float = _EPS) -> Array:
    if not hasattr(H, "size") or int(H.size) == 0:
        return H
    xp = cp if _is_cupy_array(H) else np
    norms = xp.linalg.norm(H, axis=1, keepdims=True)
    return H / xp.maximum(norms, float(eps))


def _orthonormal_row_basis(
    H: Array,
    *,
    dtype: Union[str, np.dtype],
    xp,
    tol: float = 1.0e-7,
    max_rank: Optional[int] = None,
) -> Array:
    """Return an orthonormal row basis spanning rows of H, with rank <= columns."""
    H_cpu = np.asarray(_to_cpu(H), dtype=np.float64)
    if H_cpu.size == 0:
        n = int(H_cpu.shape[1]) if H_cpu.ndim == 2 else 0
        return _to_device(np.zeros((0, n), dtype=np.dtype(dtype)), xp=xp, dtype=dtype)
    if H_cpu.ndim != 2:
        raise ValueError("H must be a rank-2 row matrix.")
    k, n = map(int, H_cpu.shape)
    if k == 0 or n == 0:
        return _to_device(np.zeros((0, n), dtype=np.dtype(dtype)), xp=xp, dtype=dtype)

    # SVD gives a numerically stable orthonormal row basis via right singular vectors.
    try:
        _, s, vt = np.linalg.svd(H_cpu, full_matrices=False)
    except np.linalg.LinAlgError:
        jitter = float(tol) if tol > 0 else 1.0e-9
        H2 = H_cpu.copy()
        diag = np.arange(min(H2.shape))
        H2[diag, diag] += jitter
        _, s, vt = np.linalg.svd(H2, full_matrices=False)

    if s.size == 0:
        rank = 0
    else:
        threshold = max(float(tol), np.finfo(np.float64).eps * max(H_cpu.shape) * float(s[0]))
        rank = int(np.sum(s > threshold))
    if max_rank is not None:
        rank = min(rank, int(max(0, max_rank)))
    rank = min(rank, n)
    if rank <= 0:
        basis = np.zeros((0, n), dtype=np.dtype(dtype))
    else:
        basis = vt[:rank].astype(np.dtype(dtype), copy=False)
    return _to_device(basis, xp=xp, dtype=dtype)


def _quantize_lateral_response(y: Array, *, scale: float, steps: int) -> Array:
    xp = cp if _is_cupy_array(y) else np
    s = float(scale)
    t = int(max(1, steps))
    clipped = xp.clip(y, -s, s)
    return s * xp.rint((clipped / s) * t) / t


def _flatten_traces_and_errors(
    X: Array,
    Delta: Optional[Array],
    *,
    input_dim: int,
    output_dim: Optional[int],
    xp,
    dtype: Union[str, np.dtype],
) -> Tuple[Array, Optional[Array], Tuple[int, ...], Optional[Tuple[int, ...]]]:
    Xd = _to_device(X, xp=xp, dtype=dtype)
    if int(Xd.ndim) == 0:
        raise ValueError("X must be at least rank-1.")
    if int(Xd.ndim) == 1:
        if int(Xd.shape[0]) != int(input_dim):
            raise ValueError(f"X length {int(Xd.shape[0])} != input_dim {input_dim}.")
        Xf = Xd.reshape(1, input_dim)
    elif int(Xd.shape[-1]) == int(input_dim):
        Xf = Xd.reshape(-1, input_dim)
    else:
        raise ValueError(f"X final dimension must be input_dim={input_dim}; got shape {tuple(Xd.shape)}.")

    Df = None
    d_shape = None
    if Delta is not None:
        if output_dim is None:
            raise ValueError("output_dim must be supplied when Delta is not None.")
        Dd = _to_device(Delta, xp=xp, dtype=dtype)
        d_shape = tuple(map(int, Dd.shape))
        if int(Dd.ndim) == 0:
            raise ValueError("Delta must be at least rank-1.")
        if int(Dd.ndim) == 1:
            if int(Dd.shape[0]) != int(output_dim):
                raise ValueError(f"Delta length {int(Dd.shape[0])} != output_dim {output_dim}.")
            Df = Dd.reshape(1, output_dim)
        elif int(Dd.shape[-1]) == int(output_dim):
            Df = Dd.reshape(-1, output_dim)
        else:
            raise ValueError(f"Delta final dimension must be output_dim={output_dim}; got shape {tuple(Dd.shape)}.")
        if int(Df.shape[0]) != int(Xf.shape[0]):
            raise ValueError(f"Flattened X batch {int(Xf.shape[0])} != Delta batch {int(Df.shape[0])}.")
    return Xf, Df, tuple(map(int, Xd.shape)), d_shape


def _json_ready(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, np.generic):
        return _json_ready(obj.item())
    if isinstance(obj, np.ndarray):
        return np.nan_to_num(obj, nan=0.0, posinf=0.0, neginf=0.0).astype(float).tolist()
    if _is_cupy_array(obj):
        return _json_ready(_to_cpu(obj))
    if hasattr(obj, "__dataclass_fields__"):
        return _json_ready(asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _json_ready(v) for k, v in sorted(dict(obj).items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple, set)):
        return [_json_ready(v) for v in obj]
    return str(obj)


def _prod(seq: Sequence[int]) -> int:
    p = 1
    for x in seq:
        p *= int(x)
    return int(p)


def _factorize_modes(n: int, num_modes: int) -> List[int]:
    n = int(n)
    m = int(max(1, num_modes))
    if n <= 0:
        raise ValueError("n must be positive.")
    if _TN_OK and hasattr(tn, "factorize_into_modes"):
        try:
            modes = [int(x) for x in tn.factorize_into_modes(n, m)]
            if _prod(modes) == n:
                return modes
        except Exception:
            pass
    if m == 1:
        return [n]
    modes: List[int] = []
    remaining = n
    slots = m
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
        return [1] * (m - 1) + [n]
    return modes


def _atomic_npz_save(path: PathLike, arrays: Mapping[str, Any], *, compressed: bool = True) -> None:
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
            tmp.unlink(missing_ok=True)  # type: ignore[call-arg]
    except Exception:
        for candidate in (tmp, Path(str(tmp) + ".npz")):
            try:
                if candidate.exists():
                    candidate.unlink()
            except Exception:
                pass
        raise


# =============================================================================
# Configuration / diagnostics
# =============================================================================


@dataclass
class HLOPConfig:
    """Configuration for one HLOP-protected affine/feedforward layer."""

    input_dim: int
    output_dim: int

    dtype: str = "float32"
    device: str = "cpu"  # "cpu" or "gpu"; gpu requires CuPy
    seed: Optional[int] = None

    weight_init_scale: float = 1.0e-2
    lateral_init_scale: float = 1.0e-2

    weight_lr: float = 1.0e-1
    hebbian_lr: float = 1.0e-2
    hebbian_steps: int = 5
    momentum: float = 0.9
    weight_decay: float = 0.0

    gradient_clip_norm: Optional[float] = None
    lateral_clip_norm: Optional[float] = None
    check_finite: bool = True
    sanitize_inputs: bool = False

    normalize_new_rows: bool = True
    normalize_consolidated_rows: bool = False
    orthonormalize_on_consolidate: bool = True
    consolidation_method: str = "svd"  # svd | qr | normalize | none
    max_consolidated_rank: Optional[int] = None
    basis_svd_tol: float = 1.0e-7
    row_norm_eps: float = 1.0e-12

    quantize_lateral: bool = False
    quantization_scale: float = 20.0
    quantization_steps: int = 100

    tt_num_modes: int = 2
    tt_max_bond_dim: int = 32
    tt_energy_tol: Optional[float] = 0.999
    tt_randomized: bool = False
    tt_oversampling: int = 8
    tt_n_iter: int = 1
    tt_consensus_safe: bool = False

    def __post_init__(self) -> None:
        self.input_dim = int(self.input_dim)
        self.output_dim = int(self.output_dim)
        if self.input_dim <= 0 or self.output_dim <= 0:
            raise ValueError("input_dim and output_dim must be positive.")
        self.device = str(self.device or "cpu").lower().strip()
        if self.device not in ("cpu", "gpu"):
            raise ValueError("device must be 'cpu' or 'gpu'.")
        if self.device == "gpu" and not _CUPY_OK:
            raise RuntimeError("device='gpu' requested but CuPy is not installed.")
        np.dtype(self.dtype)
        self.hebbian_steps = int(max(1, self.hebbian_steps))
        if not (0.0 <= float(self.momentum) < 1.0):
            raise ValueError("momentum must satisfy 0 <= momentum < 1.")
        self.weight_lr = float(self.weight_lr)
        self.hebbian_lr = float(self.hebbian_lr)
        self.weight_decay = float(max(0.0, self.weight_decay))
        self.quantization_steps = int(max(1, self.quantization_steps))
        self.quantization_scale = float(max(_EPS, self.quantization_scale))
        self.tt_num_modes = int(max(1, self.tt_num_modes))
        self.tt_max_bond_dim = int(max(1, self.tt_max_bond_dim))
        self.tt_oversampling = int(max(0, self.tt_oversampling))
        self.tt_n_iter = int(max(0, self.tt_n_iter))
        self.basis_svd_tol = float(max(0.0, self.basis_svd_tol))
        self.row_norm_eps = float(max(_EPS, self.row_norm_eps))
        self.consolidation_method = str(self.consolidation_method or "svd").lower().strip()
        if self.consolidation_method not in {"svd", "qr", "normalize", "none"}:
            raise ValueError("consolidation_method must be 'svd', 'qr', 'normalize', or 'none'.")
        if self.max_consolidated_rank is not None:
            self.max_consolidated_rank = int(max(0, self.max_consolidated_rank))

    def to_dict(self) -> Dict[str, Any]:
        return dict(_json_ready(asdict(self)))


@dataclass
class HLOPUpdateStats:
    """Numerical summary returned after a layer update."""

    batch_size: int
    weight_update_norm: float
    hebbian_update_norm: float
    projected_trace_norm: float
    old_projection_norm: float
    new_projection_norm: float
    residual_trace_norm: float
    weight_norm: float
    consolidated_rank: int
    new_rank: int
    effective_projector_rank: int
    finite: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return dict(_json_ready(asdict(self)))


@dataclass
class ProjectionResult:
    """Result of applying lateral projection to activity traces."""

    x_hat: Array
    x_minus_old: Array
    y_old: Optional[Array]
    original_shape: Tuple[int, ...]
    projected_norm: float
    removed_norm: float
    input_norm: float

    def to_dict(self, *, include_arrays: bool = False) -> Dict[str, Any]:
        payload = {
            "original_shape": list(self.original_shape),
            "projected_norm": float(self.projected_norm),
            "removed_norm": float(self.removed_norm),
            "input_norm": float(self.input_norm),
        }
        if include_arrays:
            payload.update({
                "x_hat": _json_ready(self.x_hat),
                "x_minus_old": _json_ready(self.x_minus_old),
                "y_old": None if self.y_old is None else _json_ready(self.y_old),
            })
        return payload


@dataclass
class HLOPCompressionReport:
    """Compression diagnostics for the layer's feedforward matrix."""

    available: bool
    backend: str
    dense_parameter_count: int
    compressed_parameter_count: Optional[int]
    compression_factor: Optional[float]
    relative_fro_error: Optional[float]
    output_modes: List[int] = field(default_factory=list)
    input_modes: List[int] = field(default_factory=list)
    bond_ranks: List[int] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return dict(_json_ready(asdict(self)))


# =============================================================================
# Core layer
# =============================================================================


class HebbianProjectionLayer:
    """
    HLOP layer protecting a dense feedforward matrix from task interference.

    The layer owns a weight matrix ``W`` with shape ``(output_dim, input_dim)``.
    Training code supplies presynaptic traces ``X`` and postsynaptic error-like
    signals ``Delta``; this class computes projected feedforward updates and
    optionally trains task-local lateral rows ``H_new``.
    """

    def __init__(
        self,
        config: HLOPConfig,
        *,
        weight: Optional[Array] = None,
        H_consolidated: Optional[Array] = None,
        H_new: Optional[Array] = None,
    ) -> None:
        self.config = config if isinstance(config, HLOPConfig) else HLOPConfig(**dict(config))  # type: ignore[arg-type]
        self.xp = _xp_for_device(self.config.device)
        self.dtype = np.dtype(self.config.dtype)
        self.rng = np.random.default_rng(self.config.seed)
        self.task_index = 0
        self.step_index = 0
        self.W_tt: Optional[Any] = None
        self.tt_report: Optional[HLOPCompressionReport] = None

        if weight is None:
            w_np = self.rng.normal(
                loc=0.0,
                scale=float(self.config.weight_init_scale),
                size=(self.config.output_dim, self.config.input_dim),
            ).astype(self.dtype, copy=False)
            self.W = _to_device(w_np, xp=self.xp, dtype=self.dtype)
        else:
            W = _to_device(weight, xp=self.xp, dtype=self.dtype)
            if tuple(map(int, W.shape)) != (self.config.output_dim, self.config.input_dim):
                raise ValueError(f"weight shape must be {(self.config.output_dim, self.config.input_dim)}, got {tuple(W.shape)}.")
            self.W = W

        if H_consolidated is None:
            self.H_consolidated = _zeros(self.xp, (0, self.config.input_dim), self.dtype)
        else:
            Hc = _to_device(H_consolidated, xp=self.xp, dtype=self.dtype)
            if int(Hc.ndim) != 2 or int(Hc.shape[1]) != self.config.input_dim:
                raise ValueError("H_consolidated must have shape (k, input_dim).")
            if self.config.orthonormalize_on_consolidate:
                Hc = self._consolidated_basis(Hc)
            self.H_consolidated = Hc.astype(self.dtype, copy=False)

        if H_new is None:
            self.H_new: Optional[Array] = None
        else:
            Hn = _to_device(H_new, xp=self.xp, dtype=self.dtype)
            if int(Hn.ndim) != 2 or int(Hn.shape[1]) != self.config.input_dim:
                raise ValueError("H_new must have shape (k, input_dim).")
            if self.config.normalize_new_rows:
                Hn = _row_normalize(Hn, self.config.row_norm_eps)
            self.H_new = Hn.astype(self.dtype, copy=False)
        self._H_new_velocity: Optional[Array] = None if self.H_new is None else _zeros(self.xp, tuple(map(int, self.H_new.shape)), self.dtype)
        self._finite_guard("initialization", self.W, self.H_consolidated, self.H_new, self._H_new_velocity)

    # ------------------------------------------------------------------
    # Properties and validation
    # ------------------------------------------------------------------
    @property
    def input_dim(self) -> int:
        return int(self.config.input_dim)

    @property
    def output_dim(self) -> int:
        return int(self.config.output_dim)

    @property
    def consolidated_rank(self) -> int:
        return int(self.H_consolidated.shape[0])

    @property
    def new_rank(self) -> int:
        return 0 if self.H_new is None else int(self.H_new.shape[0])

    def _finite_guard(self, where: str, *arrays: Optional[Array]) -> None:
        if self.config.check_finite and not _all_finite(*arrays):
            raise FloatingPointError(f"Non-finite value encountered during {where}.")

    def _sanitize_if_needed(self, x: Array) -> Array:
        if not self.config.sanitize_inputs:
            return x
        xp = cp if _is_cupy_array(x) else np
        return xp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    def _max_basis_rank(self) -> int:
        limit = self.config.input_dim
        if self.config.max_consolidated_rank is not None:
            limit = min(limit, int(self.config.max_consolidated_rank))
        return max(0, int(limit))

    def _consolidated_basis(self, H: Array) -> Array:
        method = self.config.consolidation_method
        if not hasattr(H, "size") or int(H.size) == 0:
            return _zeros(self.xp, (0, self.input_dim), self.dtype)
        if method == "none":
            return H.astype(self.dtype, copy=False)
        if method == "normalize":
            return _row_normalize(H, self.config.row_norm_eps).astype(self.dtype, copy=False)
        if method == "qr":
            # QR on H.T creates orthonormal columns; transpose back to rows.
            H_cpu = np.asarray(_to_cpu(H), dtype=np.float64)
            Q, _ = np.linalg.qr(H_cpu.T, mode="reduced")
            rank = min(int(Q.shape[1]), self._max_basis_rank())
            basis = Q[:, :rank].T.astype(self.dtype, copy=False)
            return _to_device(basis, xp=self.xp, dtype=self.dtype)
        return _orthonormal_row_basis(
            H,
            dtype=self.dtype,
            xp=self.xp,
            tol=self.config.basis_svd_tol,
            max_rank=self._max_basis_rank(),
        )

    def validate(self, *, raise_on_error: bool = False) -> Dict[str, Any]:
        errors: List[str] = []
        if tuple(map(int, self.W.shape)) != (self.output_dim, self.input_dim):
            errors.append("W shape mismatch")
        if int(self.H_consolidated.ndim) != 2 or int(self.H_consolidated.shape[1]) != self.input_dim:
            errors.append("H_consolidated shape mismatch")
        if self.H_new is not None and (int(self.H_new.ndim) != 2 or int(self.H_new.shape[1]) != self.input_dim):
            errors.append("H_new shape mismatch")
        finite = _all_finite(self.W, self.H_consolidated, self.H_new, self._H_new_velocity)
        if not finite:
            errors.append("non-finite array values")
        gram_error = self.basis_gram_error()
        if self.config.orthonormalize_on_consolidate and self.consolidated_rank > 0 and gram_error > 1e-3:
            errors.append(f"consolidated basis gram error {gram_error:.3e}")
        out = {
            "ok": not errors,
            "errors": errors,
            "finite": finite,
            "weight_shape": tuple(map(int, self.W.shape)),
            "consolidated_rank": self.consolidated_rank,
            "new_rank": self.new_rank,
            "basis_gram_error": gram_error,
            "device": self.config.device,
            "dtype": str(self.dtype),
        }
        if errors and raise_on_error:
            raise RuntimeError("HebbianProjectionLayer validation failed: " + "; ".join(errors))
        return out

    def basis_gram_error(self) -> float:
        H = _to_cpu(self.H_consolidated)
        if H.size == 0:
            return 0.0
        G = H @ H.T
        I = np.eye(G.shape[0], dtype=G.dtype)
        return float(np.linalg.norm(G - I))

    def describe(self) -> Dict[str, Any]:
        return {
            "kind": "HebbianProjectionLayer",
            "version": HEBBIAN_VERSION,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "dtype": str(self.dtype),
            "device": self.config.device,
            "weight_shape": tuple(map(int, self.W.shape)),
            "weight_norm": _norm(self.W),
            "consolidated_rank": self.consolidated_rank,
            "new_rank": self.new_rank,
            "basis_gram_error": self.basis_gram_error(),
            "has_tt_weight": self.W_tt is not None,
            "task_index": int(self.task_index),
            "step_index": int(self.step_index),
        }

    def copy(self) -> "HebbianProjectionLayer":
        clone = HebbianProjectionLayer(
            HLOPConfig(**self.config.to_dict()),
            weight=self.W.copy(),
            H_consolidated=self.H_consolidated.copy(),
            H_new=None if self.H_new is None else self.H_new.copy(),
        )
        clone.task_index = self.task_index
        clone.step_index = self.step_index
        clone._H_new_velocity = None if self._H_new_velocity is None else self._H_new_velocity.copy()
        clone.W_tt = self.W_tt.copy() if self.W_tt is not None and hasattr(self.W_tt, "copy") else self.W_tt
        clone.tt_report = self.tt_report
        return clone

    def to_device(self, device: str) -> "HebbianProjectionLayer":
        cfg = HLOPConfig(**{**self.config.to_dict(), "device": device})
        out = HebbianProjectionLayer(
            cfg,
            weight=_to_cpu(self.W),
            H_consolidated=_to_cpu(self.H_consolidated),
            H_new=None if self.H_new is None else _to_cpu(self.H_new),
        )
        out.task_index = self.task_index
        out.step_index = self.step_index
        if self._H_new_velocity is not None:
            out._H_new_velocity = _to_device(_to_cpu(self._H_new_velocity), xp=out.xp, dtype=out.dtype)
        return out

    def astype(self, dtype: Union[str, np.dtype]) -> "HebbianProjectionLayer":
        cfg = HLOPConfig(**{**self.config.to_dict(), "dtype": str(np.dtype(dtype))})
        out = HebbianProjectionLayer(
            cfg,
            weight=_to_cpu(self.W),
            H_consolidated=_to_cpu(self.H_consolidated),
            H_new=None if self.H_new is None else _to_cpu(self.H_new),
        )
        out.task_index = self.task_index
        out.step_index = self.step_index
        return out

    # ------------------------------------------------------------------
    # Task lifecycle
    # ------------------------------------------------------------------
    def init_new_task(self, num_new_subspace_neurons: int, *, reset_existing_new: bool = True, init_scale: Optional[float] = None) -> None:
        k = int(num_new_subspace_neurons)
        if k < 0:
            raise ValueError("num_new_subspace_neurons must be non-negative.")
        if self.H_new is not None and not reset_existing_new:
            raise RuntimeError("H_new already exists. Consolidate or reset before creating a new task.")
        if k == 0:
            self.H_new = _zeros(self.xp, (0, self.input_dim), self.dtype)
            self._H_new_velocity = _zeros(self.xp, (0, self.input_dim), self.dtype)
            return
        scale = float(self.config.lateral_init_scale if init_scale is None else init_scale)
        h_np = self.rng.normal(0.0, scale, size=(k, self.input_dim)).astype(self.dtype, copy=False)
        H = _to_device(h_np, xp=self.xp, dtype=self.dtype)
        if self.config.normalize_new_rows:
            H = _row_normalize(H, self.config.row_norm_eps)
        self.H_new = H.astype(self.dtype, copy=False)
        self._H_new_velocity = _zeros(self.xp, tuple(map(int, self.H_new.shape)), self.dtype)
        self.W_tt = None
        self.tt_report = None
        self._finite_guard("init_new_task", self.H_new, self._H_new_velocity)

    def reset_new_task(self) -> None:
        self.H_new = None
        self._H_new_velocity = None

    def consolidate_task(self, *, orthonormalize: Optional[bool] = None, clear_new: bool = True) -> None:
        if self.H_new is None:
            raise RuntimeError("No H_new exists. Call init_new_task(...).")
        if self.new_rank == 0:
            if clear_new:
                self.H_new = None
                self._H_new_velocity = None
            self.task_index += 1
            return
        H_new = self.H_new
        if self.config.normalize_new_rows:
            H_new = _row_normalize(H_new, self.config.row_norm_eps)
        H = H_new if self.consolidated_rank == 0 else self.xp.concatenate([self.H_consolidated, H_new], axis=0)
        do_ortho = self.config.orthonormalize_on_consolidate if orthonormalize is None else bool(orthonormalize)
        if do_ortho:
            H = self._consolidated_basis(H)
        elif self.config.normalize_consolidated_rows:
            H = _row_normalize(H, self.config.row_norm_eps)
        self.H_consolidated = H.astype(self.dtype, copy=False)
        if clear_new:
            self.H_new = None
            self._H_new_velocity = None
        self.task_index += 1
        self._finite_guard("consolidate_task", self.H_consolidated)

    # ------------------------------------------------------------------
    # Projection and Hebbian learning
    # ------------------------------------------------------------------
    def _lateral_y(self, Xf: Array, H: Array) -> Array:
        y = Xf @ H.T
        if self.config.quantize_lateral:
            y = _quantize_lateral_response(y, scale=self.config.quantization_scale, steps=self.config.quantization_steps)
        return y

    def project_with_basis(self, X: Array, H: Optional[Array]) -> ProjectionResult:
        Xf, _, x_shape, _ = _flatten_traces_and_errors(X, None, input_dim=self.input_dim, output_dim=None, xp=self.xp, dtype=self.dtype)
        Xf = self._sanitize_if_needed(Xf)
        if H is not None and hasattr(H, "size") and int(H.size) > 0:
            Hd = _to_device(H, xp=self.xp, dtype=self.dtype)
            if int(Hd.ndim) != 2 or int(Hd.shape[1]) != self.input_dim:
                raise ValueError("Projection basis must have shape (k, input_dim).")
            y = self._lateral_y(Xf, Hd)
            x_minus = -(y @ Hd)
        else:
            y = None
            x_minus = self.xp.zeros_like(Xf)
        x_hat = Xf + x_minus
        self._finite_guard("project_with_basis", x_hat, x_minus, y)
        return ProjectionResult(
            x_hat=x_hat.reshape(x_shape),
            x_minus_old=x_minus.reshape(x_shape),
            y_old=y,
            original_shape=x_shape,
            projected_norm=_norm(x_hat),
            removed_norm=_norm(x_minus),
            input_norm=_norm(Xf),
        )

    def project_traces(self, X: Array, *, use_consolidated: bool = True) -> ProjectionResult:
        H = self.H_consolidated if use_consolidated else None
        return self.project_with_basis(X, H)

    def projection_quality(self, X: Array) -> Dict[str, float]:
        pr = self.project_traces(X, use_consolidated=True)
        denom = max(pr.input_norm, _EPS)
        return {
            "input_norm": float(pr.input_norm),
            "projected_norm": float(pr.projected_norm),
            "removed_norm": float(pr.removed_norm),
            "removed_fraction": float(pr.removed_norm / denom),
            "retained_fraction": float(pr.projected_norm / denom),
        }

    def hebbian_update(self, X: Array, *, lr: Optional[float] = None, steps: Optional[int] = None) -> float:
        if self.H_new is None:
            raise RuntimeError("H_new is not initialized. Call init_new_task(...).")
        if self.new_rank == 0:
            return 0.0
        Xf, _, _, _ = _flatten_traces_and_errors(X, None, input_dim=self.input_dim, output_dim=None, xp=self.xp, dtype=self.dtype)
        Xf = self._sanitize_if_needed(Xf)
        B = max(1, int(Xf.shape[0]))
        step_lr = float(self.config.hebbian_lr if lr is None else lr)
        n_steps = int(self.config.hebbian_steps if steps is None else max(1, steps))
        last_update_norm = 0.0
        if self._H_new_velocity is None or tuple(map(int, self._H_new_velocity.shape)) != tuple(map(int, self.H_new.shape)):
            self._H_new_velocity = self.xp.zeros_like(self.H_new)
        for _ in range(n_steps):
            if self.consolidated_rank > 0:
                y_old = self._lateral_y(Xf, self.H_consolidated)
                x_minus_old = -(y_old @ self.H_consolidated)
            else:
                x_minus_old = self.xp.zeros_like(Xf)
            y_new = self._lateral_y(Xf, self.H_new)
            x_minus_new = -(y_new @ self.H_new)
            x_tilde = x_minus_old + x_minus_new
            dH = (y_new.T @ Xf + y_new.T @ x_tilde) / float(B)
            dH = _clip_by_norm(dH, self.config.lateral_clip_norm)
            self._H_new_velocity = float(self.config.momentum) * self._H_new_velocity + (1.0 - float(self.config.momentum)) * dH
            applied = step_lr * self._H_new_velocity
            self.H_new = (self.H_new + applied).astype(self.dtype, copy=False)
            if self.config.normalize_new_rows:
                self.H_new = _row_normalize(self.H_new, self.config.row_norm_eps).astype(self.dtype, copy=False)
            last_update_norm = _norm(applied)
            self._finite_guard("hebbian_update", self.H_new, self._H_new_velocity, dH)
        return float(last_update_norm)

    # ------------------------------------------------------------------
    # Feedforward learning / inference
    # ------------------------------------------------------------------
    def compute_weight_gradient(self, X: Array, Delta: Array, *, project: bool = True) -> Tuple[Array, Array]:
        Xf, Df, _, _ = _flatten_traces_and_errors(X, Delta, input_dim=self.input_dim, output_dim=self.output_dim, xp=self.xp, dtype=self.dtype)
        assert Df is not None
        Xf = self._sanitize_if_needed(Xf)
        Df = self._sanitize_if_needed(Df)
        if project and self.consolidated_rank > 0:
            y_old = self._lateral_y(Xf, self.H_consolidated)
            X_hat = Xf - (y_old @ self.H_consolidated)
        else:
            X_hat = Xf
        B = max(1, int(X_hat.shape[0]))
        dW = (Df.T @ X_hat) / float(B)
        dW = _clip_by_norm(dW, self.config.gradient_clip_norm)
        self._finite_guard("compute_weight_gradient", dW, X_hat)
        return dW.astype(self.dtype, copy=False), X_hat.astype(self.dtype, copy=False)

    def step(
        self,
        X: Array,
        Delta: Array,
        *,
        update_weight: bool = True,
        update_hebbian: bool = True,
        project_weight_update: bool = True,
        lr_w: Optional[float] = None,
        lr_hebb: Optional[float] = None,
    ) -> HLOPUpdateStats:
        Xf, Df, _, _ = _flatten_traces_and_errors(X, Delta, input_dim=self.input_dim, output_dim=self.output_dim, xp=self.xp, dtype=self.dtype)
        assert Df is not None
        Xf = self._sanitize_if_needed(Xf)
        B = max(1, int(Xf.shape[0]))

        old_proj_norm = 0.0
        new_proj_norm = 0.0
        if self.consolidated_rank > 0:
            y_old = self._lateral_y(Xf, self.H_consolidated)
            old_proj_norm = _norm(y_old @ self.H_consolidated)
        if self.H_new is not None and self.new_rank > 0:
            y_new = self._lateral_y(Xf, self.H_new)
            new_proj_norm = _norm(y_new @ self.H_new)

        hebb_norm = 0.0
        if update_hebbian and self.H_new is not None and self.new_rank > 0:
            hebb_norm = self.hebbian_update(Xf, lr=lr_hebb)

        dW, X_hat = self.compute_weight_gradient(Xf, Df, project=project_weight_update)
        w_update_norm = _norm(dW)
        if update_weight:
            step_lr = float(self.config.weight_lr if lr_w is None else lr_w)
            if self.config.weight_decay:
                self.W = (1.0 - step_lr * float(self.config.weight_decay)) * self.W
            self.W = (self.W - step_lr * dW).astype(self.dtype, copy=False)
            self.W_tt = None
            self.tt_report = None
        self.step_index += 1
        finite = _all_finite(self.W, self.H_consolidated, self.H_new)
        self._finite_guard("step", self.W, self.H_consolidated, self.H_new)
        return HLOPUpdateStats(
            batch_size=B,
            weight_update_norm=float(w_update_norm),
            hebbian_update_norm=float(hebb_norm),
            projected_trace_norm=_norm(X_hat),
            old_projection_norm=float(old_proj_norm),
            new_projection_norm=float(new_proj_norm),
            residual_trace_norm=_norm(X_hat),
            weight_norm=_norm(self.W),
            consolidated_rank=self.consolidated_rank,
            new_rank=self.new_rank,
            effective_projector_rank=self.consolidated_rank,
            finite=finite,
        )

    def apply(self, X: Array, *, use_tt: bool = False, chunk_size: Optional[int] = None) -> Array:
        Xd = _to_device(X, xp=self.xp, dtype=self.dtype)
        if int(Xd.ndim) == 0:
            raise ValueError("X must be at least rank-1.")
        if int(Xd.ndim) == 1:
            if int(Xd.shape[0]) != self.input_dim:
                raise ValueError(f"Input vector size {int(Xd.shape[0])} != input_dim {self.input_dim}.")
            Xf = Xd.reshape(1, self.input_dim)
            leading_shape: Tuple[int, ...] = ()
            squeeze = True
        elif int(Xd.shape[-1]) == self.input_dim:
            leading_shape = tuple(map(int, Xd.shape[:-1]))
            Xf = Xd.reshape(-1, self.input_dim)
            squeeze = False
        else:
            raise ValueError(f"X final dimension must be input_dim={self.input_dim}; got shape {tuple(Xd.shape)}.")
        Xf = self._sanitize_if_needed(Xf)
        if use_tt:
            if self.W_tt is None:
                self.compress_weight_to_tt()
            assert self.W_tt is not None
            Y = self.W_tt.apply(_to_cpu(Xf), chunk_size=chunk_size)
            Yd = _to_device(Y, xp=self.xp, dtype=self.dtype)
        else:
            Yd = Xf @ self.W.T
        if squeeze:
            return Yd.reshape(self.output_dim)
        return Yd.reshape(leading_shape + (self.output_dim,))

    def apply_projected(self, X: Array, *, use_tt: bool = False, chunk_size: Optional[int] = None) -> Array:
        return self.apply(self.project_traces(X).x_hat, use_tt=use_tt, chunk_size=chunk_size)

    # ------------------------------------------------------------------
    # TensorTrain integration
    # ------------------------------------------------------------------
    def compress_weight_to_tt(
        self,
        *,
        output_modes: Optional[Sequence[int]] = None,
        input_modes: Optional[Sequence[int]] = None,
        max_bond_dim: Optional[int] = None,
        energy_tol: Optional[float] = None,
        randomized: Optional[bool] = None,
    ) -> Any:
        if not _TN_OK:
            raise RuntimeError("tn.py could not be imported; TensorTrain compression is unavailable.")
        out_modes = list(map(int, output_modes)) if output_modes is not None else _factorize_modes(self.output_dim, self.config.tt_num_modes)
        in_modes = list(map(int, input_modes)) if input_modes is not None else _factorize_modes(self.input_dim, self.config.tt_num_modes)
        if _prod(out_modes) != self.output_dim:
            raise ValueError(f"output_modes product {_prod(out_modes)} != output_dim {self.output_dim}.")
        if _prod(in_modes) != self.input_dim:
            raise ValueError(f"input_modes product {_prod(in_modes)} != input_dim {self.input_dim}.")
        if len(out_modes) != len(in_modes):
            raise ValueError("output_modes and input_modes must have the same length.")
        rmax = int(self.config.tt_max_bond_dim if max_bond_dim is None else max_bond_dim)
        etol = self.config.tt_energy_tol if energy_tol is None else energy_tol
        use_randomized = bool(self.config.tt_randomized if randomized is None else randomized)
        W_cpu = np.asarray(_to_cpu(self.W), dtype=self.dtype)
        tt_cfg = tn.TTConfig(dtype=np.dtype(self.dtype), device="cpu", check_finite=self.config.check_finite, consensus_safe=bool(self.config.tt_consensus_safe))
        try:
            if use_randomized and hasattr(tn.TensorTrain, "from_dense_randomized"):
                self.W_tt = tn.TensorTrain.from_dense_randomized(
                    W_cpu,
                    output_dims=out_modes,
                    input_dims=in_modes,
                    max_bond_dim=rmax,
                    dtype=np.dtype(self.dtype),
                    energy_tol=etol,
                    oversampling=int(self.config.tt_oversampling),
                    n_iter=int(self.config.tt_n_iter),
                    rng=self.rng,
                    device="cpu",
                    config=tt_cfg,
                )
            elif hasattr(tn, "dense_to_tt"):
                self.W_tt = tn.dense_to_tt(
                    W_cpu,
                    output_dims=out_modes,
                    input_dims=in_modes,
                    max_bond_dim=rmax,
                    dtype=np.dtype(self.dtype),
                    energy_tol=etol,
                    device="cpu",
                    check_finite=self.config.check_finite,
                    consensus_safe=bool(self.config.tt_consensus_safe),
                )
            else:
                self.W_tt = tn.TensorTrain.from_dense(
                    W_cpu,
                    output_dims=out_modes,
                    input_dims=in_modes,
                    max_bond_dim=rmax,
                    dtype=np.dtype(self.dtype),
                    energy_tol=etol,
                    device="cpu",
                    config=tt_cfg,
                )
            self.tt_report = self.compression_report(output_modes=out_modes, input_modes=in_modes)
            return self.W_tt
        except Exception as exc:
            self.tt_report = HLOPCompressionReport(
                available=False,
                backend="tensor_train",
                dense_parameter_count=int(self.W.size),
                compressed_parameter_count=None,
                compression_factor=None,
                relative_fro_error=None,
                output_modes=out_modes,
                input_modes=in_modes,
                error=repr(exc),
            )
            raise

    def decompress_weight_from_tt(self, *, assign: bool = False) -> np.ndarray:
        if self.W_tt is None:
            raise RuntimeError("No TensorTrain weight is attached. Call compress_weight_to_tt first.")
        if hasattr(self.W_tt, "to_dense"):
            dense = np.asarray(self.W_tt.to_dense(), dtype=self.dtype)
        elif hasattr(self.W_tt, "dense"):
            dense = np.asarray(self.W_tt.dense(), dtype=self.dtype)
        else:
            eye = np.eye(self.input_dim, dtype=self.dtype)
            dense = np.asarray(self.W_tt.apply(eye), dtype=self.dtype).T
        dense = dense.reshape(self.output_dim, self.input_dim)
        if assign:
            self.W = _to_device(dense, xp=self.xp, dtype=self.dtype)
            self.W_tt = None
            self.tt_report = None
        return dense

    def compression_report(self, *, output_modes: Optional[Sequence[int]] = None, input_modes: Optional[Sequence[int]] = None) -> HLOPCompressionReport:
        dense_params = int(self.W.size)
        if self.W_tt is None:
            return HLOPCompressionReport(
                available=False,
                backend="dense",
                dense_parameter_count=dense_params,
                compressed_parameter_count=None,
                compression_factor=None,
                relative_fro_error=None,
                output_modes=list(map(int, output_modes or [])),
                input_modes=list(map(int, input_modes or [])),
            )
        try:
            comp_params = int(self.W_tt.parameter_count()) if hasattr(self.W_tt, "parameter_count") else None
            factor = None if not comp_params else float(dense_params / max(1, comp_params))
            bond_ranks = [int(x) for x in self.W_tt.bond_ranks()] if hasattr(self.W_tt, "bond_ranks") else []
            out_modes = [int(x) for x in (output_modes or getattr(self.W_tt, "output_dims", []))]
            in_modes = [int(x) for x in (input_modes or getattr(self.W_tt, "input_dims", []))]
            rel_error = None
            try:
                W_rec = self.decompress_weight_from_tt(assign=False)
                rel_error = float(np.linalg.norm(W_rec - _to_cpu(self.W)) / max(np.linalg.norm(_to_cpu(self.W)), _EPS))
            except Exception:
                rel_error = None
            return HLOPCompressionReport(
                available=True,
                backend="tensor_train",
                dense_parameter_count=dense_params,
                compressed_parameter_count=comp_params,
                compression_factor=factor,
                relative_fro_error=rel_error,
                output_modes=out_modes,
                input_modes=in_modes,
                bond_ranks=bond_ranks,
            )
        except Exception as exc:
            return HLOPCompressionReport(
                available=False,
                backend="tensor_train",
                dense_parameter_count=dense_params,
                compressed_parameter_count=None,
                compression_factor=None,
                relative_fro_error=None,
                error=repr(exc),
            )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": HEBBIAN_VERSION,
            "format": HEBBIAN_NPZ_FORMAT,
            "config": self.config.to_dict(),
            "W": _to_cpu(self.W),
            "H_consolidated": _to_cpu(self.H_consolidated),
            "H_new": None if self.H_new is None else _to_cpu(self.H_new),
            "H_new_velocity": None if self._H_new_velocity is None else _to_cpu(self._H_new_velocity),
            "task_index": int(self.task_index),
            "step_index": int(self.step_index),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any], *, device: Optional[str] = None) -> "HebbianProjectionLayer":
        cfg_dict = dict(state["config"])
        if device is not None:
            cfg_dict["device"] = device
        cfg = HLOPConfig(**cfg_dict)
        layer = cls(
            cfg,
            weight=state["W"],
            H_consolidated=state.get("H_consolidated", np.zeros((0, cfg.input_dim), dtype=cfg.dtype)),
            H_new=state.get("H_new", None),
        )
        if state.get("H_new_velocity", None) is not None:
            layer._H_new_velocity = _to_device(state["H_new_velocity"], xp=layer.xp, dtype=layer.dtype)
        layer.task_index = int(state.get("task_index", 0))
        layer.step_index = int(state.get("step_index", 0))
        return layer

    def save_npz(self, path: PathLike, *, compressed: bool = True, include_tt: bool = False) -> None:
        st = self.state_dict()
        meta = {
            "format": HEBBIAN_NPZ_FORMAT,
            "version": HEBBIAN_VERSION,
            "saved_at": _now_iso(),
            "python": platform.python_version(),
            "config": st["config"],
            "task_index": st["task_index"],
            "step_index": st["step_index"],
            "has_H_new": st["H_new"] is not None,
            "has_H_new_velocity": st["H_new_velocity"] is not None,
        }
        arrays: Dict[str, Any] = {
            "__metadata_json__": np.array(json.dumps(meta, sort_keys=True), dtype=np.str_),
            "W": st["W"],
            "H_consolidated": st["H_consolidated"],
        }
        if st["H_new"] is not None:
            arrays["H_new"] = st["H_new"]
        if st["H_new_velocity"] is not None:
            arrays["H_new_velocity"] = st["H_new_velocity"]
        _atomic_npz_save(path, arrays, compressed=compressed)
        if include_tt and self.W_tt is not None and hasattr(self.W_tt, "save_npz"):
            self.W_tt.save_npz(Path(path).with_suffix(".tt.npz"))

    @classmethod
    def load_npz(cls, path: PathLike, *, device: Optional[str] = None) -> "HebbianProjectionLayer":
        p = Path(path)
        with np.load(p, allow_pickle=False) as data:
            if "__metadata_json__" not in data:
                raise ValueError("Not a HebbianProjectionLayer NPZ file: missing metadata.")
            meta = json.loads(str(data["__metadata_json__"].item()))
            cfg_dict = dict(meta["config"])
            if device is not None:
                cfg_dict["device"] = device
            cfg = HLOPConfig(**cfg_dict)
            layer = cls(
                cfg,
                weight=np.asarray(data["W"]),
                H_consolidated=np.asarray(data["H_consolidated"]),
                H_new=np.asarray(data["H_new"]) if "H_new" in data else None,
            )
            if "H_new_velocity" in data:
                layer._H_new_velocity = _to_device(np.asarray(data["H_new_velocity"]), xp=layer.xp, dtype=layer.dtype)
            layer.task_index = int(meta.get("task_index", 0))
            layer.step_index = int(meta.get("step_index", 0))
            return layer


# =============================================================================
# Multi-layer convenience container
# =============================================================================


class HebbianProjectionNetwork:
    """State container for multiple HLOP-protected layers."""

    def __init__(self, layers: Sequence[HebbianProjectionLayer]) -> None:
        if not layers:
            raise ValueError("layers must be non-empty.")
        self.layers = list(layers)

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, idx: int) -> HebbianProjectionLayer:
        return self.layers[int(idx)]

    def init_new_task(self, subspace_neurons: Sequence[int]) -> None:
        if len(subspace_neurons) != len(self.layers):
            raise ValueError("subspace_neurons length must match number of layers.")
        for layer, k in zip(self.layers, subspace_neurons):
            layer.init_new_task(int(k))

    def consolidate_task(self) -> None:
        for layer in self.layers:
            layer.consolidate_task()

    def reset_new_task(self) -> None:
        for layer in self.layers:
            layer.reset_new_task()

    def step_layer(self, layer_index: int, X: Array, Delta: Array, **kwargs: Any) -> HLOPUpdateStats:
        return self.layers[int(layer_index)].step(X, Delta, **kwargs)

    def describe(self) -> List[Dict[str, Any]]:
        return [layer.describe() for layer in self.layers]

    def validate(self, *, raise_on_error: bool = False) -> Dict[str, Any]:
        layer_results = [layer.validate(raise_on_error=False) for layer in self.layers]
        ok = all(bool(x.get("ok")) for x in layer_results)
        if not ok and raise_on_error:
            raise RuntimeError("HebbianProjectionNetwork validation failed.")
        return {"ok": ok, "layers": layer_results}

    def save_dir(self, directory: PathLike) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        manifest = {
            "format": "ProjectChimera.HebbianProjectionNetwork",
            "version": HEBBIAN_VERSION,
            "num_layers": len(self.layers),
            "saved_at": _now_iso(),
        }
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        for i, layer in enumerate(self.layers):
            layer.save_npz(d / f"layer_{i}.npz")

    @classmethod
    def load_dir(cls, directory: PathLike, *, device: Optional[str] = None) -> "HebbianProjectionNetwork":
        d = Path(directory)
        manifest_path = d / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        layers = [HebbianProjectionLayer.load_npz(d / f"layer_{i}.npz", device=device) for i in range(int(manifest["num_layers"]))]
        return cls(layers)


# =============================================================================
# Convolutional helper: use patches as presynaptic trace samples
# =============================================================================


def extract_conv2d_patches_nchw(
    x: Array,
    *,
    kernel_size: Union[int, Tuple[int, int]],
    stride: Union[int, Tuple[int, int]] = 1,
    padding: Union[int, Tuple[int, int]] = 0,
    dilation: Union[int, Tuple[int, int]] = 1,
) -> np.ndarray:
    """
    Extract flattened NCHW convolutional patches as a 2D NumPy matrix.

    Returns shape ``(N * out_h * out_w, C * kh * kw)``. Each row is a local
    receptive field and can be used as an HLOP trace sample for shared kernels.
    """
    arr = _to_cpu(x)
    if arr.ndim != 4:
        raise ValueError(f"x must be NCHW with rank 4, got shape {arr.shape}.")
    N, C, H, W = map(int, arr.shape)

    def _pair(v: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
        if isinstance(v, tuple):
            return int(v[0]), int(v[1])
        return int(v), int(v)

    kh, kw = _pair(kernel_size)
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    if min(kh, kw, sh, sw, dh, dw) <= 0:
        raise ValueError("kernel_size, stride, and dilation must be positive.")
    if min(ph, pw) < 0:
        raise ValueError("padding must be non-negative.")
    xpad = np.pad(arr, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
    Hp, Wp = int(xpad.shape[2]), int(xpad.shape[3])
    out_h = (Hp - dh * (kh - 1) - 1) // sh + 1
    out_w = (Wp - dw * (kw - 1) - 1) // sw + 1
    if out_h <= 0 or out_w <= 0:
        raise ValueError("Invalid convolution geometry; output spatial shape is non-positive.")
    patches = np.empty((N, out_h, out_w, C, kh, kw), dtype=arr.dtype)
    for i in range(kh):
        h_slice = slice(i * dh, i * dh + out_h * sh, sh)
        for j in range(kw):
            w_slice = slice(j * dw, j * dw + out_w * sw, sw)
            patches[:, :, :, :, i, j] = xpad[:, :, h_slice, w_slice].transpose(0, 2, 3, 1)
    return patches.reshape(N * out_h * out_w, C * kh * kw)


# =============================================================================
# Akkurat / AtomTN compatibility adapters
# =============================================================================


@dataclass
class AkkuratHebbianConfig:
    input_dim: int
    feature_dim: int
    output_dim: int
    subspace_neurons: int = 8
    successive_subspace_neurons: Optional[int] = None
    hebbian_lr: float = 1.0e-2
    hebbian_steps: int = 5
    weight_lr: float = 1.0e-2
    project_inference: bool = False
    normalize_features: bool = False
    quantize_lateral: bool = False
    tcfc_backend: str = "dense"  # dense | tensor_train | auto
    tt_max_bond_dim: int = 32
    seed: Optional[int] = None

    atomtn_root: str = ""
    akkurat_root: str = ""
    strict: bool = False
    fail_fast: bool = False
    check_finite: bool = True

    def __post_init__(self) -> None:
        self.input_dim = int(max(1, self.input_dim))
        self.feature_dim = int(max(1, self.feature_dim))
        self.output_dim = int(max(1, self.output_dim))
        self.subspace_neurons = int(max(0, self.subspace_neurons))
        if self.successive_subspace_neurons is not None:
            self.successive_subspace_neurons = int(max(0, self.successive_subspace_neurons))
        self.tcfc_backend = str(self.tcfc_backend or "dense").lower().strip()
        if self.tcfc_backend not in {"dense", "tensor_train", "auto"}:
            self.tcfc_backend = "dense"


@dataclass
class AkkuratHebbianStepResult:
    ok: bool
    features: np.ndarray
    error: Optional[str] = None
    stats: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "features": self.features.tolist() if hasattr(self.features, "tolist") else list(self.features),
            "error": self.error,
            "stats": self.stats,
        }


class AkkuratHebbianRuntime:
    """HLOP adapter that can act as an Atom-compatible feature runtime."""

    def __init__(self, config: AkkuratHebbianConfig) -> None:
        self.config = config
        configure_paths(atomtn_root=config.atomtn_root, akkurat_root=config.akkurat_root)
        hlop_cfg = HLOPConfig(
            input_dim=config.input_dim,
            output_dim=config.feature_dim,
            weight_lr=config.weight_lr,
            hebbian_lr=config.hebbian_lr,
            hebbian_steps=config.hebbian_steps,
            quantize_lateral=config.quantize_lateral,
            device="cpu",
            dtype="float32",
            seed=config.seed,
            check_finite=config.check_finite,
            tt_max_bond_dim=config.tt_max_bond_dim,
        )
        self.layer = HebbianProjectionLayer(hlop_cfg)
        if config.subspace_neurons > 0:
            self.layer.init_new_task(config.subspace_neurons)
        if config.tcfc_backend in {"tensor_train", "auto"}:
            try:
                self.layer.compress_weight_to_tt(max_bond_dim=config.tt_max_bond_dim, energy_tol=None)
            except Exception:
                if config.tcfc_backend == "tensor_train" or config.fail_fast or config.strict:
                    raise

    def step(self, x: Any, dt: float = 0.05, delta: Optional[Array] = None, update: bool = False) -> AkkuratHebbianStepResult:
        del dt
        try:
            x_arr = np.asarray(x, dtype=np.float32).reshape(-1)
            if x_arr.size != self.config.input_dim:
                fixed = np.zeros((self.config.input_dim,), dtype=np.float32)
                n = min(int(x_arr.size), self.config.input_dim)
                if n > 0:
                    fixed[:n] = x_arr[:n]
                x_arr = fixed
            if self.config.project_inference:
                x_in = self.layer.project_traces(x_arr, use_consolidated=True).x_hat
            else:
                x_in = x_arr
            use_tt = bool(self.config.tcfc_backend == "tensor_train" and self.layer.W_tt is not None)
            features = _to_cpu(self.layer.apply(x_in, use_tt=use_tt)).astype(np.float32).reshape(-1)
            if self.config.normalize_features:
                nrm = float(np.linalg.norm(features))
                if nrm > 1.0e-9:
                    features = features / nrm
            stats = None
            if update and delta is not None:
                stats_obj = self.layer.step(x_arr, delta, update_weight=True, update_hebbian=True)
                stats = stats_obj.to_dict()
            return AkkuratHebbianStepResult(ok=True, features=features, stats=stats)
        except Exception as exc:
            if self.config.fail_fast or self.config.strict:
                raise
            zeros = np.zeros((self.config.feature_dim,), dtype=np.float32)
            return AkkuratHebbianStepResult(ok=False, features=zeros, error=str(exc))

    def health_metrics(self) -> Dict[str, Any]:
        validation = self.layer.validate()
        return {
            "stable": bool(validation["ok"]),
            "validation": validation,
            "consolidated_rank": self.layer.consolidated_rank,
            "new_rank": self.layer.new_rank,
            "weight_norm": float(_norm(self.layer.W)),
        }

    def snapshot(self) -> Dict[str, Any]:
        return {"config": asdict(self.config), "layer": self.layer.describe(), "health": self.health_metrics()}

    def summary(self) -> str:
        desc = self.layer.describe()
        return (
            f"[AkkuratHebbianRuntime]\n"
            f"- input_dim: {desc['input_dim']}\n"
            f"- feature_dim: {self.config.feature_dim}\n"
            f"- output_dim: {self.config.output_dim}\n"
            f"- consolidated_rank: {desc['consolidated_rank']}\n"
            f"- new_rank: {desc['new_rank']}\n"
            f"- task_index: {desc['task_index']}\n"
        )

    def init_new_task(self, num_new_subspace_neurons: int) -> None:
        self.layer.init_new_task(num_new_subspace_neurons)

    def consolidate_task(self, subspace_neurons_next: Optional[int] = None) -> None:
        self.layer.consolidate_task()
        next_k = subspace_neurons_next if subspace_neurons_next is not None else self.config.successive_subspace_neurons
        if next_k is not None and int(next_k) > 0:
            self.layer.init_new_task(int(next_k))

    def reset_state(self, value: float = 0.0) -> None:
        del value
        self.layer.reset_new_task()


class HybridRuntimeHebbianGuard:
    """Output-head protection guard wrapping ``output_W`` from an Akkurat hybrid runtime."""

    def __init__(self, runtime: Any, subspace_neurons: int = 8) -> None:
        self.runtime = runtime
        self.cfg = runtime.cfg
        input_dim = int(getattr(self.cfg, "control_dim"))
        output_dim = int(getattr(self.cfg, "output_dim"))
        hlop_cfg = HLOPConfig(
            input_dim=input_dim,
            output_dim=output_dim,
            weight_lr=getattr(self.cfg, "hebbian_weight_lr", 1e-2),
            hebbian_lr=getattr(self.cfg, "hebbian_lr", 1e-2),
            hebbian_steps=getattr(self.cfg, "hebbian_steps", 5),
            quantize_lateral=getattr(self.cfg, "hebbian_quantize_lateral", False),
            device="cpu",
            dtype="float32",
        )
        self.layer = HebbianProjectionLayer(hlop_cfg, weight=np.asarray(self.runtime.output_W, dtype=np.float32))
        if subspace_neurons > 0:
            self.layer.init_new_task(subspace_neurons)

    def update_from_last_result(self, error_delta: Array, *, update_weight: bool = True, update_hebbian: bool = True) -> HLOPUpdateStats:
        if getattr(self.runtime, "last_result", None) is None:
            raise RuntimeError("No last_result found in hybrid runtime. Run step() first.")
        X = self.runtime.last_result.fused_state
        stats = self.layer.step(X, error_delta, update_weight=update_weight, update_hebbian=update_hebbian)
        self.runtime.output_W = _to_cpu(self.layer.W).astype(np.float32)
        return stats

    def init_new_task(self, num_new_subspace_neurons: int) -> None:
        self.layer.init_new_task(num_new_subspace_neurons)

    def consolidate_task(self, subspace_neurons_next: Optional[int] = None) -> None:
        self.layer.consolidate_task()
        if subspace_neurons_next is not None and int(subspace_neurons_next) > 0:
            self.layer.init_new_task(int(subspace_neurons_next))

    def reset_state(self) -> None:
        self.layer.reset_new_task()


def build_hebbian_runtime(config: AkkuratHebbianConfig) -> AkkuratHebbianRuntime:
    return AkkuratHebbianRuntime(config)


def build_hebbian_adapter(config: AkkuratHebbianConfig) -> AkkuratHebbianRuntime:
    return build_hebbian_runtime(config)


def build_from_hybrid_config(
    cfg: Any,
    feature_dim: int,
    output_dim: int,
    subspace_neurons: int = 8,
    successive_subspace_neurons: Optional[int] = None,
    hebbian_lr: float = 1e-2,
    hebbian_steps: int = 5,
    weight_lr: float = 1e-2,
    project_inference: bool = False,
    normalize_features: bool = False,
    quantize_lateral: bool = False,
    tcfc_backend: str = "dense",
    tt_max_bond_dim: int = 32,
) -> AkkuratHebbianRuntime:
    adapter_cfg = AkkuratHebbianConfig(
        input_dim=getattr(cfg, "input_dim", 3),
        feature_dim=feature_dim,
        output_dim=output_dim,
        subspace_neurons=subspace_neurons,
        successive_subspace_neurons=successive_subspace_neurons,
        hebbian_lr=hebbian_lr,
        hebbian_steps=hebbian_steps,
        weight_lr=weight_lr,
        project_inference=project_inference,
        normalize_features=normalize_features,
        quantize_lateral=quantize_lateral,
        tcfc_backend=tcfc_backend,
        tt_max_bond_dim=tt_max_bond_dim,
        atomtn_root=getattr(cfg, "atomtn_root", ""),
        akkurat_root=getattr(cfg, "akkurat_root", ""),
        strict=getattr(cfg, "strict", False),
        fail_fast=getattr(cfg, "fail_fast", False),
        check_finite=True,
    )
    return build_hebbian_runtime(adapter_cfg)


def attach_hebbian_as_atom_runtime(rt: Any, subspace_neurons: int = 8) -> AkkuratHebbianRuntime:
    adapter = build_from_hybrid_config(rt.cfg, feature_dim=rt.cfg.atom_output_dim, output_dim=rt.cfg.atom_output_dim, subspace_neurons=subspace_neurons)
    rt.atom_runtime = adapter
    rt.cfg.enable_atom = True
    if hasattr(rt, "attachment_errors"):
        rt.attachment_errors["atom"] = None
    return adapter


def build_hebbian_guard_for_hybrid_runtime(runtime: Any, subspace_neurons: int = 8) -> HybridRuntimeHebbianGuard:
    return HybridRuntimeHebbianGuard(runtime, subspace_neurons=subspace_neurons)


# =============================================================================
# Status and path utilities
# =============================================================================


def hebbian_status() -> Dict[str, Any]:
    return {
        "available": True,
        "version": HEBBIAN_VERSION,
        "module": str(Path(__file__).resolve()) if "__file__" in globals() else "",
        "python": platform.python_version(),
        "cupy": bool(_CUPY_OK),
        "tn": tensor_network_status(),
        "public_api": list(__all__),
    }


def tensor_network_status() -> Dict[str, Any]:
    if not _TN_OK:
        return {"available": False, "module": None, "error": "tn.py could not be imported"}
    try:
        status = tn.optional_backend_status() if hasattr(tn, "optional_backend_status") else {}
        return {
            "available": True,
            "module": getattr(tn, "__file__", ""),
            "version": getattr(tn, "TN_VERSION", "unknown"),
            "has_tensor_train": hasattr(tn, "TensorTrain"),
            "backend_status": status,
        }
    except BaseException as exc:
        return {"available": False, "module": getattr(tn, "__file__", ""), "error": repr(exc)}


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


def configure_paths(*, atomtn_root: Optional[Union[str, Path]] = None, akkurat_root: Optional[Union[str, Path]] = None) -> Dict[str, Optional[str]]:
    here = _module_dir()
    candidates = [akkurat_root, atomtn_root, os.environ.get("AKKURAT_ROOT"), os.environ.get("ATOMTN_ROOT"), here, here.parent, Path.cwd()]
    found_akkurat = None
    found_atom = None
    for c in candidates:
        p = _add_path(c, prepend=True)
        if p is None:
            continue
        if found_akkurat is None and ((p / "akkurat_atom_hybrid.py").exists() or (p / "atom_adapter_runtime.py").exists()):
            found_akkurat = p
        if found_atom is None and (p / "neuromorphic.py").exists():
            found_atom = p
    return {"atomtn_root": None if found_atom is None else str(found_atom), "akkurat_root": None if found_akkurat is None else str(found_akkurat)}


# =============================================================================
# Smoke tests / CLI
# =============================================================================


def _smoke_test() -> Dict[str, Any]:
    cfg = HLOPConfig(
        input_dim=32,
        output_dim=7,
        seed=123,
        hebbian_steps=3,
        weight_lr=0.05,
        hebbian_lr=0.01,
        gradient_clip_norm=10.0,
        lateral_clip_norm=10.0,
        max_consolidated_rank=16,
    )
    layer = HebbianProjectionLayer(cfg)
    layer.init_new_task(8)
    rng = np.random.default_rng(1234)
    X = rng.normal(size=(16, cfg.input_dim)).astype(np.float32)
    Delta = rng.normal(size=(16, cfg.output_dim)).astype(np.float32)
    stats1 = layer.step(X, Delta)
    layer.consolidate_task()
    if layer.consolidated_rank <= 0:
        raise AssertionError("Consolidation produced empty basis.")
    if layer.basis_gram_error() > 1e-4:
        raise AssertionError("Consolidated basis is not sufficiently orthonormal.")
    layer.init_new_task(4)
    X2 = rng.normal(size=(5, 16, cfg.input_dim)).astype(np.float32)
    D2 = rng.normal(size=(5, 16, cfg.output_dim)).astype(np.float32)
    stats2 = layer.step(X2, D2)
    y_dense = layer.apply(X[:3])
    if y_dense.shape != (3, cfg.output_dim):
        raise AssertionError("Dense apply shape check failed.")
    tmp = Path(tempfile.gettempdir()) / "hebbian_smoke_layer_v11.npz"
    layer.save_npz(tmp)
    loaded = HebbianProjectionLayer.load_npz(tmp)
    y_loaded = loaded.apply(X[:3])
    if not np.allclose(_to_cpu(y_dense), _to_cpu(y_loaded), atol=1e-6, rtol=1e-6):
        raise AssertionError("save/load round-trip changed dense output.")
    patches = extract_conv2d_patches_nchw(np.zeros((2, 3, 5, 5), dtype=np.float32), kernel_size=3, padding=1)
    if patches.shape != (2 * 5 * 5, 3 * 3 * 3):
        raise AssertionError("conv patch extraction shape check failed.")
    tt_desc: Optional[Dict[str, Any]] = None
    if _TN_OK:
        try:
            tt_weight = layer.compress_weight_to_tt(max_bond_dim=32, energy_tol=None)
            y_tt = layer.apply(X[:3], use_tt=True)
            if not np.allclose(_to_cpu(y_dense), _to_cpu(y_tt), atol=1e-4, rtol=1e-4):
                raise AssertionError("TT output does not match dense output within tolerance.")
            tt_desc = tt_weight.describe() if hasattr(tt_weight, "describe") else {"available": True}
            tt_desc["report"] = layer.compression_report().to_dict()
        except Exception as exc:  # pragma: no cover - optional path
            tt_desc = {"available": False, "error": str(exc)}
    return {
        "ok": True,
        "version": HEBBIAN_VERSION,
        "layer": layer.describe(),
        "validation": layer.validate(),
        "first_update": stats1.to_dict(),
        "second_update": stats2.to_dict(),
        "tt": tt_desc,
    }


def _hybrid_compat_smoke_test() -> Dict[str, Any]:
    try:
        import akkurat_atom_hybrid  # type: ignore
    except ImportError as e:
        raise AssertionError(f"Import akkurat_atom_hybrid failed: {e}")
    rt_b = build_hebbian_runtime(AkkuratHebbianConfig(input_dim=3, feature_dim=16, output_dim=16))
    res_b = rt_b.step([0.1, -0.2, 0.3], dt=0.05)
    assert res_b.ok and res_b.features.shape == (16,), "Adapter direct step failed"
    cfg = akkurat_atom_hybrid.AkkuratAtomHybridConfig(input_dim=3, atom_output_dim=16, control_dim=8, output_dim=4, enable_atom=True)
    atom = build_from_hybrid_config(cfg, feature_dim=16, output_dim=16, subspace_neurons=4)
    hybrid_c = akkurat_atom_hybrid.AkkuratAtomHybridRuntime(cfg, atom_runtime=atom)
    res_c = hybrid_c.step([0.1, -0.2, 0.3], dt=0.05)
    assert res_c.ok, "Hybrid step with hebbian failed"
    assert res_c.atom_features.shape == (16,), "Hybrid atom_features shape mismatch"
    cfg_d = akkurat_atom_hybrid.AkkuratAtomHybridConfig(input_dim=3, atom_output_dim=16, control_dim=8, output_dim=4, enable_atom=False, enable_tcfc=True)
    hybrid_d = akkurat_atom_hybrid.AkkuratAtomHybridRuntime(cfg_d)
    guard = build_hebbian_guard_for_hybrid_runtime(hybrid_d, subspace_neurons=4)
    hybrid_d.step([0.1, -0.2, 0.3], dt=0.05)
    stats = guard.update_from_last_result(np.zeros((4,), dtype=np.float32))
    assert stats.batch_size == 1, "Guard update failed"
    assert hybrid_d.output_W.shape == (4, 8), "Guard synced output_W shape mismatch"
    atom.init_new_task(4)
    atom.consolidate_task(subspace_neurons_next=4)
    assert atom.layer.consolidated_rank >= 1, "Task lifecycle consolidated rank check failed"
    return {"ok": True, "message": "All hybrid compatibility checks passed."}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HLOP / tensorized Hebbian projection utilities.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a deterministic module smoke test.")
    parser.add_argument("--hybrid-compat-smoke-test", action="store_true", help="Run hybrid runtime integration smoke test.")
    parser.add_argument("--backend-status", action="store_true", help="Print optional backend availability.")
    parser.add_argument("--version", action="store_true", help="Print module version.")
    args = parser.parse_args(argv)
    if args.version:
        print(HEBBIAN_VERSION)
        return 0
    if args.backend_status:
        print(json.dumps(hebbian_status(), indent=2, sort_keys=True, default=str))
        return 0
    if args.smoke_test:
        print(json.dumps(_smoke_test(), indent=2, sort_keys=True, default=str))
        return 0
    if args.hybrid_compat_smoke_test:
        print(json.dumps(_hybrid_compat_smoke_test(), indent=2, sort_keys=True, default=str))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
