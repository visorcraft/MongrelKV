# SPDX-License-Identifier: MIT OR Apache-2.0

"""Exact FP64-accumulated RoPE position rebasing for MongrelKV sparse global KV pages."""

from __future__ import annotations

import math

import numpy as np

from .security import (
    MAX_HEAD_DIM,
    MongrelKVCompatibilityError,
    MongrelKVValidationError,
)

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
    factor: float = 1.0,
) -> np.ndarray:
    """Apply exact FP64 RoPE position delta rotation to keys of shape `[..., head_dim]`.

    Supported `rope_type` values:
    - `'proportional'`: Gemma 4 proportional split-half `(j, j + head_dim // 2)` for
      `j in 0..(rope_dim // 2)` with full `head_dim` denominator.
    - `'neox'`: Standard split-half `(j, j + rope_dim // 2)` with `rope_dim` denominator.
    - `'norm'` / `'traditional'` / `'interleaved'`: Adjacent pairs `(2j, 2j + 1)` with
      `rope_dim` denominator.
    - `'none'` / `'nope'` (or `rope_dim == 0`): Pure NoPE pass-through (no rotation).
    """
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
    if not math.isfinite(factor) or factor <= 0.0:
        raise MongrelKVValidationError(f"Invalid RoPE scaling factor {factor}")
    norm_type = _ROPE_TYPE_ALIASES.get(str(rope_type).strip().lower())
    if norm_type is None:
        raise MongrelKVCompatibilityError(
            f"Unsupported rope_type {rope_type!r} for RoPE rebasing"
        )
    if delta_pos == 0 or rope_dim == 0 or norm_type == "none" or arr.size == 0:
        return arr.copy()

    pairs = rope_dim // 2
    j = np.arange(pairs, dtype=np.float64)
    denom = float(head_dim if norm_type == "proportional" else rope_dim)
    theta = (float(delta_pos) * (float(rope_base) ** (-2.0 * j / denom))) / float(
        factor
    )
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    out = arr.copy()
    if norm_type == "proportional":
        half = head_dim // 2
        x0 = out[..., :pairs].astype(np.float64)
        x1 = out[..., half : half + pairs].astype(np.float64)
        out[..., :pairs] = (x0 * cos_t - x1 * sin_t).astype(np.float32)
        out[..., half : half + pairs] = (x0 * sin_t + x1 * cos_t).astype(np.float32)
    elif norm_type == "neox":
        x0 = out[..., :pairs].astype(np.float64)
        x1 = out[..., pairs:rope_dim].astype(np.float64)
        out[..., :pairs] = (x0 * cos_t - x1 * sin_t).astype(np.float32)
        out[..., pairs:rope_dim] = (x0 * sin_t + x1 * cos_t).astype(np.float32)
    else:
        x0 = out[..., 0:rope_dim:2].astype(np.float64)
        x1 = out[..., 1:rope_dim:2].astype(np.float64)
        out[..., 0:rope_dim:2] = (x0 * cos_t - x1 * sin_t).astype(np.float32)
        out[..., 1:rope_dim:2] = (x0 * sin_t + x1 * cos_t).astype(np.float32)

    if not np.all(np.isfinite(out)):
        raise MongrelKVValidationError("RoPE rebase produced non-finite keys")
    return out
