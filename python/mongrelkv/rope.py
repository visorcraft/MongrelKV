# SPDX-License-Identifier: MIT OR Apache-2.0

"""Exact FP64-accumulated RoPE position rebasing for MongrelKV sparse global KV pages."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from .security import (
    MAX_HEAD_DIM,
    MongrelKVCompatibilityError,
    MongrelKVValidationError,
)

MAX_ROPE_DELTA_POS = (1 << 53) - 1
_F32_MAX_F64 = float(np.finfo(np.float32).max)

_ROPE_TYPE_ALIASES = {
    "proportional": "proportional",
    "gemma4_proportional": "proportional",
    "neox": "neox",
    "traditional": "traditional",
    "norm": "traditional",
    "interleaved": "traditional",
    "none": "none",
    "nope": "none",
}


def rebase_partial_rope_keys(
    keys: np.ndarray,
    *,
    delta_pos: int,
    rope_dim: int,
    rope_base: float = 1_000_000.0,
    rope_type: str = "proportional",
    factor: Optional[float] = None,
    freq_scale: Optional[float] = None,
    freq_factors: Optional[Sequence[float]] = None,
    has_k_norm_after_rope: bool = False,
    ext_factor: float = 0.0,
) -> np.ndarray:
    """Apply exact FP64 RoPE position delta rotation to keys of shape `[..., head_dim]`.

    Supported `rope_type` values:
    - `'proportional'` / `'gemma4_proportional'`: Gemma 4 proportional split-half
      `(j, j + head_dim // 2)` for `j in 0..(rope_dim // 2)` with full `head_dim` denominator.
    - `'neox'`: Standard split-half `(j, j + rope_dim // 2)` with `rope_dim` denominator.
    - `'norm'` / `'traditional'` / `'interleaved'`: Adjacent pairs `(2j, 2j + 1)` with
      `rope_dim` denominator.
    - `'none'` / `'nope'` (or `rope_dim == 0`): Pure NoPE pass-through (no rotation).
    """
    if isinstance(delta_pos, bool) or not isinstance(delta_pos, int):
        raise MongrelKVValidationError(f"delta_pos must be an int, got {delta_pos!r}")
    if abs(delta_pos) > MAX_ROPE_DELTA_POS:
        raise MongrelKVValidationError(
            f"delta_pos={delta_pos} exceeds exact FP64 integer bound +/-{MAX_ROPE_DELTA_POS}"
        )
    if isinstance(rope_dim, bool) or not isinstance(rope_dim, int):
        raise MongrelKVValidationError(f"rope_dim must be an int, got {rope_dim!r}")
    if not isinstance(has_k_norm_after_rope, bool):
        raise MongrelKVValidationError("has_k_norm_after_rope must be a bool")
    if isinstance(ext_factor, bool) or not math.isfinite(float(ext_factor)):
        raise MongrelKVValidationError(f"ext_factor must be finite, got {ext_factor!r}")

    arr = np.ascontiguousarray(keys, dtype=np.float32)
    if arr.ndim < 1:
        raise MongrelKVValidationError(
            "RoPE rebase keys must have at least 1 dimension"
        )
    if not np.all(np.isfinite(arr)):
        raise MongrelKVValidationError(
            "RoPE rebase input keys contain non-finite value"
        )
    head_dim = int(arr.shape[-1])
    if head_dim <= 0 or head_dim % 2 != 0 or head_dim > MAX_HEAD_DIM:
        raise MongrelKVValidationError(f"Invalid head_dim {head_dim} for RoPE rebase")
    if rope_dim < 0 or rope_dim % 2 != 0 or rope_dim > head_dim:
        raise MongrelKVValidationError(
            f"Invalid rope_dim {rope_dim} for head_dim {head_dim}"
        )
    if not math.isfinite(rope_base) or rope_base <= 1.0:
        raise MongrelKVValidationError(f"Invalid rope_base {rope_base}")

    if factor is not None and freq_scale is not None:
        raise MongrelKVValidationError(
            "Specify at most one of freq_scale (multiplier) or factor (divisor)"
        )
    if freq_scale is not None:
        eff_freq_scale = float(freq_scale)
        if not math.isfinite(eff_freq_scale) or eff_freq_scale <= 0.0:
            raise MongrelKVValidationError(f"Invalid RoPE freq_scale {freq_scale}")
    elif factor is not None:
        f_val = float(factor)
        if not math.isfinite(f_val) or f_val <= 0.0:
            raise MongrelKVValidationError(f"Invalid RoPE scaling factor {factor}")
        eff_freq_scale = 1.0 / f_val
    else:
        eff_freq_scale = 1.0

    norm_type = _ROPE_TYPE_ALIASES.get(str(rope_type).strip().lower())
    if norm_type is None:
        raise MongrelKVCompatibilityError(
            f"Unsupported rope_type {rope_type!r} for RoPE rebasing"
        )

    pairs = rope_dim // 2
    ff_arr: Optional[np.ndarray] = None
    if freq_factors is not None:
        ff_arr = np.asarray(freq_factors, dtype=np.float64)
        if ff_arr.ndim != 1 or ff_arr.size != pairs:
            raise MongrelKVValidationError(
                f"freq_factors length {ff_arr.size} != rope_dim // 2 ({pairs})"
            )
        if not np.all(np.isfinite(ff_arr)) or np.any(ff_arr <= 0.0):
            raise MongrelKVValidationError(
                "freq_factors entries must all be finite and > 0.0"
            )

    if delta_pos != 0 and has_k_norm_after_rope:
        raise MongrelKVCompatibilityError(
            "Non-zero RoPE delta is unsupported when K-norm is applied after RoPE"
        )
    if delta_pos != 0 and float(ext_factor) != 0.0:
        raise MongrelKVCompatibilityError(
            "Non-zero RoPE delta is unsupported when YaRN ext_factor != 0"
        )

    if delta_pos == 0 or rope_dim == 0 or norm_type == "none" or arr.size == 0:
        return arr.copy()

    j = np.arange(pairs, dtype=np.float64)
    denom = float(head_dim if norm_type == "proportional" else rope_dim)
    dp_scaled = float(delta_pos) * eff_freq_scale
    if not math.isfinite(dp_scaled):
        raise MongrelKVValidationError("RoPE delta_pos * freq_scale overflowed FP64")
    theta = dp_scaled * (float(rope_base) ** (-2.0 * j / denom))
    if ff_arr is not None:
        theta = theta / ff_arr
    if not np.all(np.isfinite(theta)):
        raise MongrelKVValidationError("RoPE angle theta is non-finite")
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    if not (np.all(np.isfinite(cos_t)) and np.all(np.isfinite(sin_t))):
        raise MongrelKVValidationError("RoPE trig output is non-finite")

    out = arr.copy()
    if norm_type == "proportional":
        half = head_dim // 2
        x0 = out[..., :pairs].astype(np.float64)
        x1 = out[..., half : half + pairs].astype(np.float64)
        y0 = x0 * cos_t - x1 * sin_t
        y1 = x0 * sin_t + x1 * cos_t
        if not (
            np.all(np.isfinite(y0))
            and np.all(np.isfinite(y1))
            and np.all(np.abs(y0) <= _F32_MAX_F64)
            and np.all(np.abs(y1) <= _F32_MAX_F64)
        ):
            raise MongrelKVValidationError(
                "RoPE rebase produced out-of-range or non-finite FP32 value"
            )
        out[..., :pairs] = y0.astype(np.float32)
        out[..., half : half + pairs] = y1.astype(np.float32)
    elif norm_type == "neox":
        x0 = out[..., :pairs].astype(np.float64)
        x1 = out[..., pairs:rope_dim].astype(np.float64)
        y0 = x0 * cos_t - x1 * sin_t
        y1 = x0 * sin_t + x1 * cos_t
        if not (
            np.all(np.isfinite(y0))
            and np.all(np.isfinite(y1))
            and np.all(np.abs(y0) <= _F32_MAX_F64)
            and np.all(np.abs(y1) <= _F32_MAX_F64)
        ):
            raise MongrelKVValidationError(
                "RoPE rebase produced out-of-range or non-finite FP32 value"
            )
        out[..., :pairs] = y0.astype(np.float32)
        out[..., pairs:rope_dim] = y1.astype(np.float32)
    else:
        x0 = out[..., 0:rope_dim:2].astype(np.float64)
        x1 = out[..., 1:rope_dim:2].astype(np.float64)
        y0 = x0 * cos_t - x1 * sin_t
        y1 = x0 * sin_t + x1 * cos_t
        if not (
            np.all(np.isfinite(y0))
            and np.all(np.isfinite(y1))
            and np.all(np.abs(y0) <= _F32_MAX_F64)
            and np.all(np.abs(y1) <= _F32_MAX_F64)
        ):
            raise MongrelKVValidationError(
                "RoPE rebase produced out-of-range or non-finite FP32 value"
            )
        out[..., 0:rope_dim:2] = y0.astype(np.float32)
        out[..., 1:rope_dim:2] = y1.astype(np.float32)

    return out
