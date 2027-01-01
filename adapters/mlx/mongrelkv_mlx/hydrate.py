# SPDX-License-Identifier: MIT OR Apache-2.0

"""MLX native cache hydration consuming the canonical `mongrelkv` reference package."""

from __future__ import annotations

import hashlib
import logging
import os
import stat
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import mlx.core as mx

    _HAS_MLX = True
except ImportError:  # pragma: no cover - non-Apple CPU fallback
    mx = None  # type: ignore[assignment]
    _HAS_MLX = False

try:
    from mlx_lm.models.cache import (
        ArraysCache,
        CacheList,
        KVCache,
        RotatingKVCache,
        make_prompt_cache,
    )

    _HAS_MLX_LM = True
except ImportError:  # pragma: no cover - non-Apple CPU fallback
    ArraysCache = None  # type: ignore[assignment,misc]
    CacheList = None  # type: ignore[assignment,misc]
    KVCache = None  # type: ignore[assignment,misc]
    RotatingKVCache = None  # type: ignore[assignment,misc]
    make_prompt_cache = None  # type: ignore[assignment]
    _HAS_MLX_LM = False

from mongrelkv import (
    HYBRID_RECURRENT_GROUP_SIZE,
    MAX_HYBRID_PAGE_BYTES,
    MAX_MANIFEST_BYTES,
    MAX_MONGREL_KV_BLOB_BYTES,
    MHSP_INDEXER_RING_ENTRIES,
    MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_MTP,
    MHSP_LAYER_TYPE_QSA,
    CascadeKvType,
    CascadeStatePage,
    HybridRecurrentQuant,
    KvQuantKind,
    LoadedMongrelKVPage,
    MongrelKVCompatibilityError,
    MongrelKVPage,
    MongrelKVSecurityError,
    MongrelKVValidationError,
    Qwen4KvType,
    Qwen4StatePage,
    compute_sha256_hex,
    decode_hybrid_kv_tensor,
    dequantize_mkkv_tensor,
    dequantize_recurrent_state,
    estimate_parsed_page_expanded_bytes,
    match_tok_hist_prefix_le32,
    pack_tok_hist_le32,
    parse_mongrelkv_page,
    parse_mongrelkv_page_metadata,
    parse_strict_json_object,
    rebase_partial_rope_keys,
    verify_blob_digests,
    verify_page_security,
)
from mongrelkv.security import (
    _discover_sidecar_manifest,
    _open_confined_parent_dirfd,
    _path_exists_no_follow,
    _read_bounded_regular_file,
    _read_confined_file,
    _read_confined_leaf,
)

logger = logging.getLogger(__name__)

ParsedPage = Union[MongrelKVPage, Qwen4StatePage, CascadeStatePage]

DEFAULT_DIGEST_CACHE_MAX_ENTRIES = 256
DEFAULT_DIGEST_CACHE_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES = 256
DEFAULT_IMMUTABLE_CACHE_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_HYDRATED_CACHE_MAX_ENTRIES = 16
DEFAULT_HYDRATED_CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024


def _require_mlx() -> None:
    if not _HAS_MLX or not _HAS_MLX_LM:
        raise MongrelKVCompatibilityError(
            "mlx and mlx-lm are required for native MLX prompt-cache hydration"
        )


@dataclass(frozen=True)
class MongrelKVHydrationResult:
    """Summary returned after hydrating a MongrelKV / MHSP / CHSP page into mlx_lm caches."""

    format: str
    n_tokens: int
    pos_offset: int
    populated_layers: Tuple[int, ...]
    untouched_swa_layers: Tuple[int, ...] = ()
    recurrent_layers: Tuple[int, ...] = ()
    mtp_kv_present: bool = False
    last_hidden: Optional[Any] = None
    last_h_nextn: Optional[Any] = None
    extra_metadata: Dict[str, Any] = field(default_factory=dict)


def _infer_model_dtype(model: Optional[Any]) -> Any:
    """Infer activation/KV floating dtype from model embeddings or norm weights."""
    if not _HAS_MLX:
        return np.float32
    if model is None:
        return mx.float32
    candidates = []
    for attr in ("model", "backbone"):
        sub = getattr(model, attr, None)
        if sub is not None:
            candidates.append(sub)
            lm = getattr(sub, "language_model", None)
            if lm is not None:
                candidates.append(lm)
    candidates.append(model)
    for obj in candidates:
        for emb_name in ("embed_tokens", "embeddings"):
            emb = getattr(obj, emb_name, None)
            w = getattr(emb, "weight", None)
            if isinstance(w, mx.array) and w.dtype in (
                mx.float32,
                mx.float16,
                mx.bfloat16,
            ):
                return w.dtype
        norm = getattr(obj, "norm", None) or getattr(obj, "norm_f", None)
        w = getattr(norm, "weight", None)
        if isinstance(w, mx.array) and w.dtype in (
            mx.float32,
            mx.float16,
            mx.bfloat16,
        ):
            return w.dtype
    return mx.float32


def _infer_layer_rope_params(
    model: Any, layer_idx: int, head_dim: int
) -> Tuple[int, float, str, float]:
    """Extract `(rope_dim, rope_base, rope_type, freq_scale)` for a model attention layer (fail closed)."""
    layers = getattr(model, "layers", None)
    if layers is None or layer_idx >= len(layers):
        raise MongrelKVCompatibilityError(
            f"Cannot resolve RoPE parameters for layer {layer_idx}"
        )
    layer = layers[layer_idx]
    attn = getattr(layer, "self_attn", None) or getattr(layer, "mixer", None)
    if attn is None:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} has no attention module for RoPE rebasing"
        )
    if getattr(attn, "k_norm_after_rope", False) or getattr(
        attn, "has_k_norm_after_rope", False
    ):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} applies K-norm after RoPE; non-zero delta_pos is unsupported"
        )
    rope = getattr(attn, "rope", None)
    cfg = getattr(attn, "config", None) or getattr(model, "args", None)
    is_sliding = getattr(attn, "is_sliding", False)

    def _extract_layer_rope_cfg() -> Optional[Dict[str, Any]]:
        if cfg is None:
            return None
        rp_map = getattr(cfg, "rope_parameters", None)
        if isinstance(rp_map, dict):
            key = "sliding_attention" if is_sliding else "full_attention"
            if key in rp_map and isinstance(rp_map[key], dict):
                return rp_map[key]
            if "full_attention" not in rp_map and "sliding_attention" not in rp_map:
                return rp_map
        rs = getattr(cfg, "rope_scaling", None)
        if isinstance(rs, dict):
            return rs
        return None

    rp = _extract_layer_rope_cfg()
    if rope is None:
        # Only treat missing rope module as NoPE when config explicitly declares rotary width 0.
        if rp is not None and float(rp.get("partial_rotary_factor", 1.0)) == 0.0:
            return 0, 10000.0, "none", 1.0
        if (
            cfg is not None
            and getattr(cfg, "partial_rotary_factor", None) is not None
            and float(getattr(cfg, "partial_rotary_factor")) == 0.0
        ):
            return 0, 10000.0, "none", 1.0
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} has no RoPE module and does not explicitly declare NoPE"
        )

    if rp is not None:
        rtype = str(rp.get("type") or rp.get("rope_type") or "default").lower()
        if (
            float(rp.get("ext_factor", 0.0)) != 0.0
            or float(rp.get("mscale", 1.0)) != 1.0
            or float(rp.get("mscale_all_dim", 1.0)) != 1.0
            or rp.get("beta_fast") is not None
            or rp.get("beta_slow") is not None
        ):
            raise MongrelKVCompatibilityError(
                f"Non-zero delta_pos is unsupported for extended YaRN/mscale RoPE config on layer {layer_idx}"
            )
        default_theta = (
            float(getattr(cfg, "rope_theta", 10000.0)) if cfg is not None else 10000.0
        )
        default_prf = (
            float(getattr(cfg, "partial_rotary_factor", 1.0))
            if cfg is not None
            else 1.0
        )
        base = float(rp.get("rope_theta", default_theta))
        prf = float(rp.get("partial_rotary_factor", default_prf))
        raw_rdim = head_dim * prf
        rdim = int(round(raw_rdim))
        if abs(raw_rdim - rdim) > 1e-9 or rdim < 0 or rdim > head_dim or rdim % 2 != 0:
            raise MongrelKVCompatibilityError(
                f"Layer {layer_idx} partial_rotary_factor={prf} yields invalid rope_dim={raw_rdim} for head_dim={head_dim}"
            )
        factor = float(rp.get("factor", 1.0))
        if not np.isfinite(factor) or factor <= 0.0:
            raise MongrelKVCompatibilityError(
                f"Layer {layer_idx} has invalid non-positive RoPE factor {factor}"
            )
        if rtype == "proportional":
            return rdim, base, "proportional", 1.0 / factor
        if rtype in ("default", "linear"):
            if rtype == "default" and factor != 1.0:
                raise MongrelKVCompatibilityError(
                    f"Layer {layer_idx} has unsupported default RoPE factor {factor} != 1.0"
                )
            traditional = bool(getattr(cfg, "rope_traditional", False))
            freq_scale = (1.0 / factor) if rtype == "linear" else 1.0
            return (
                rdim,
                base,
                "traditional" if traditional else "neox",
                freq_scale,
            )
        raise MongrelKVCompatibilityError(
            f"Non-zero delta_pos is unsupported for RoPE type {rtype!r}"
        )

    rope_cls = type(rope).__name__
    if rope_cls == "ProportionalRoPE":
        freqs = np.asarray(rope._freqs, dtype=np.float64)
        finite_count = int(np.sum(np.isfinite(freqs)))
        if finite_count == 0:
            return 0, 10000.0, "none", 1.0
        factor = float(freqs[0])
        if not np.isfinite(factor) or factor <= 0.0:
            raise MongrelKVCompatibilityError(
                f"Layer {layer_idx} ProportionalRoPE has invalid frequency factor {factor}"
            )
        if finite_count > 1:
            ratio = float(freqs[1]) / factor
            base = ratio ** (float(rope.dims) / 2.0)
        else:
            base = 1_000_000.0
        return finite_count * 2, base, "proportional", 1.0 / factor
    if rope_cls == "RoPE":
        traditional = bool(getattr(rope, "traditional", False))
        base = float(getattr(rope, "base", 10000.0))
        scale = float(getattr(rope, "scale", 1.0))
        if not np.isfinite(scale) or scale <= 0.0:
            raise MongrelKVCompatibilityError(
                f"Layer {layer_idx} RoPE has invalid non-positive scale {scale}"
            )
        return (
            int(rope.dims),
            base,
            "traditional" if traditional else "neox",
            scale,
        )
    raise MongrelKVCompatibilityError(
        f"Non-zero delta_pos is unsupported for RoPE class {rope_cls!r}"
    )


def _cast_mx_lazy(arr_f32: np.ndarray, dtype: Any) -> Any:
    mx_arr = mx.array(arr_f32, dtype=mx.float32)
    if dtype != mx.float32:
        mx_arr = mx_arr.astype(dtype)
    return mx_arr


# ---------------------------------------------------------------------------
# Compiled shapeless MLX dequantization kernels (with NumPy fallback) & warmup
# ---------------------------------------------------------------------------


if _HAS_MLX:

    def _mx_dequant_int8_g32_impl(q: Any, s_u16: Any, s_f16: Any) -> Tuple[Any, Any]:
        m_sign = mx.array(0x8000, dtype=mx.uint16)
        m_exp = mx.array(0x7C00, dtype=mx.uint16)
        zero_u16 = mx.array(0, dtype=mx.uint16)
        zero_i8 = mx.array(0, dtype=mx.int8)
        min_i8 = mx.array(-128, dtype=mx.int8)
        bad_scale = mx.any(
            ((s_u16 & m_sign) != zero_u16) | ((s_u16 & m_exp) == m_exp)
        )
        bad_q = mx.any(q == min_i8)
        bad_z = mx.any((s_u16 == zero_u16) & (q != zero_i8))
        ok = ~(bad_scale | bad_q | bad_z)
        out = q.astype(mx.float32) * s_f16.astype(mx.float32)
        return out, ok

    def _mx_dequant_int4_g32_impl(
        packed: Any, s_u16: Any, s_f16: Any
    ) -> Tuple[Any, Any]:
        m_exp = mx.array(0x7C00, dtype=mx.uint16)
        m_lo = mx.array(0x0F, dtype=mx.uint8)
        s_hi = mx.array(4, dtype=mx.uint8)
        eight_i8 = mx.array(8, dtype=mx.int8)
        sixteen_i8 = mx.array(16, dtype=mx.int8)
        bad_scale = mx.any((s_u16 & m_exp) == m_exp)
        lo = (packed & m_lo).astype(mx.int8)
        hi = ((packed >> s_hi) & m_lo).astype(mx.int8)
        lo = mx.where(lo >= eight_i8, lo - sixteen_i8, lo)
        hi = mx.where(hi >= eight_i8, hi - sixteen_i8, hi)
        q = mx.stack([lo, hi], axis=-1).reshape(-1, 32)
        out = q.astype(mx.float32) * s_f16.astype(mx.float32)
        return out, ~bad_scale

    def _mx_dequant_q8_0_impl(q: Any, s_u16: Any, s_f16: Any) -> Tuple[Any, Any]:
        m_exp = mx.array(0x7C00, dtype=mx.uint16)
        bad_scale = mx.any((s_u16 & m_exp) == m_exp)
        out = q.astype(mx.float32) * s_f16.astype(mx.float32)
        return out, ~bad_scale

    def _mx_dequant_bf16_impl(u16: Any, bf16: Any) -> Tuple[Any, Any]:
        m_exp = mx.array(0x7F80, dtype=mx.uint16)
        bad = mx.any((u16 & m_exp) == m_exp)
        return bf16.astype(mx.float32), ~bad

    _mx_dequant_int8_g32 = mx.compile(_mx_dequant_int8_g32_impl, shapeless=True)
    _mx_dequant_int4_g32 = mx.compile(_mx_dequant_int4_g32_impl, shapeless=True)
    _mx_dequant_q8_0 = mx.compile(_mx_dequant_q8_0_impl, shapeless=True)
    _mx_dequant_bf16 = mx.compile(_mx_dequant_bf16_impl, shapeless=True)
else:  # pragma: no cover
    _mx_dequant_int8_g32 = None
    _mx_dequant_int4_g32 = None
    _mx_dequant_q8_0 = None
    _mx_dequant_bf16 = None

_WARMUP_LOCK = threading.Lock()
_WARMED_DTYPES: set = set()


def warmup_mongrelkv_mlx(
    *,
    dtypes: Optional[Sequence[Any]] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Warm up compiled MLX dequantization kernels on tiny synthetic shapes at startup (Issue 11).

    Prevents first-request Metal/MLX JIT compilation latency spikes on Req 0.
    Cleanly returns a no-op status dict when `mlx` is unavailable on non-Apple CPU hosts.
    """
    if not _HAS_MLX:
        return {
            "mlx_available": False,
            "warmed": False,
            "dtypes": [],
            "kernels": [],
        }
    target_dtypes = (
        tuple(dtypes)
        if dtypes is not None
        else (mx.bfloat16, mx.float16, mx.float32)
    )
    dtype_labels = [str(dt) for dt in target_dtypes]
    with _WARMUP_LOCK:
        if not force and all(lbl in _WARMED_DTYPES for lbl in dtype_labels):
            return {
                "mlx_available": True,
                "warmed": False,
                "already_warmed": True,
                "dtypes": dtype_labels,
                "kernels": [
                    "int8_g32",
                    "int4_g32",
                    "q8_0",
                    "bf16",
                    "recurrent_int8_g32_tail",
                ],
            }
        q_full = mx.zeros((1, 32), dtype=mx.int8)
        q_tail = mx.zeros((1, 5), dtype=mx.int8)
        p_full = mx.zeros((1, 16), dtype=mx.uint8)
        s_u16 = mx.full((1, 1), 0x3C00, dtype=mx.uint16)
        s_f16 = s_u16.view(mx.float16)
        bf_u16 = mx.full((1, 32), 0x3F80, dtype=mx.uint16)
        bf_arr = bf_u16.view(mx.bfloat16)
        o_i8, ok_i8 = _mx_dequant_int8_g32(q_full, s_u16, s_f16)
        o_i8t, ok_i8t = _mx_dequant_int8_g32(q_tail, s_u16, s_f16)
        o_i4, ok_i4 = _mx_dequant_int4_g32(p_full, s_u16, s_f16)
        o_q8, ok_q8 = _mx_dequant_q8_0(q_full, s_u16, s_f16)
        o_bf, ok_bf = _mx_dequant_bf16(bf_u16, bf_arr)
        evals: List[Any] = [
            o_i8,
            ok_i8,
            o_i8t,
            ok_i8t,
            o_i4,
            ok_i4,
            o_q8,
            ok_q8,
            o_bf,
            ok_bf,
        ]
        for dt in target_dtypes:
            if dt != mx.float32:
                evals.append(o_i8.astype(dt))
                evals.append(o_i4.astype(dt))
                evals.append(o_q8.astype(dt))
            if dt != mx.bfloat16:
                evals.append(bf_arr.astype(dt))
        mx.eval(*evals)
        _WARMED_DTYPES.update(dtype_labels)
    return {
        "mlx_available": True,
        "warmed": True,
        "already_warmed": False,
        "dtypes": dtype_labels,
        "kernels": [
            "int8_g32",
            "int4_g32",
            "q8_0",
            "bf16",
            "recurrent_int8_g32_tail",
        ],
    }


def _stage_bf16_wire_mx(
    raw_bytes: Union[bytes, memoryview],
    shape_thd: Tuple[int, int, int],
    dtype: Any,
    *,
    token_start: int = 0,
    token_count: Optional[int] = None,
) -> Tuple[Any, bool]:
    n_tok, n_h, hd = shape_thd
    expected_bytes = n_tok * n_h * hd * 2
    if len(raw_bytes) != expected_bytes:
        raise MongrelKVValidationError(
            f"MKKV BF16 buffer length ({len(raw_bytes)}) != expected {expected_bytes}"
        )
    load_tok = (n_tok - token_start) if token_count is None else token_count
    u16_full = np.frombuffer(raw_bytes, dtype="<u2").reshape(shape_thd)
    u16 = u16_full[token_start : token_start + load_tok]
    if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise MongrelKVValidationError(
            f"Casting MongrelKV tensor to {dtype} produced non-finite value"
        )
    u16_bhtd = np.ascontiguousarray(u16.transpose(1, 0, 2))[None, ...]
    mx_arr = mx.array(u16_bhtd).view(mx.bfloat16)
    if dtype != mx.bfloat16:
        mx_arr = mx_arr.astype(dtype)
    # Only narrowing BF16 -> FP16 can overflow to Inf; BF16 -> BF16/FP32 is guaranteed finite.
    return mx_arr, (dtype == mx.float16)


def _stage_mkkv_quant_wire_mx(
    raw_data: Union[bytes, memoryview],
    raw_scales: Union[bytes, memoryview],
    quant: KvQuantKind,
    shape_thd: Tuple[int, int, int],
    dtype: Any,
    *,
    token_start: int = 0,
    token_count: Optional[int] = None,
    bool_checks: Optional[List[Any]] = None,
) -> Tuple[Any, bool]:
    """Dequantize MKKV BF16 / INT8_G32 / INT4_G32 wire bytes directly via MLX ops (zero CPU FP32)."""
    if quant == KvQuantKind.BF16:
        return _stage_bf16_wire_mx(
            raw_data,
            shape_thd,
            dtype,
            token_start=token_start,
            token_count=token_count,
        )
    n_tok, n_h, hd = shape_thd
    load_tok = (n_tok - token_start) if token_count is None else token_count
    row_el = n_h * hd
    g_per_row = row_el // 32
    s_start = token_start * g_per_row * 2
    s_end = (token_start + load_tok) * g_per_row * 2
    n_groups = load_tok * g_per_row
    s_u16_np = np.frombuffer(
        raw_scales[s_start:s_end], dtype="<u2"
    ).reshape(n_groups, 1)
    s_u16_mx = mx.array(s_u16_np)
    s_f16_mx = s_u16_mx.view(mx.float16)

    if quant == KvQuantKind.INT8_G32:
        d_start = token_start * row_el
        d_end = (token_start + load_tok) * row_el
        q_mx = mx.array(
            np.frombuffer(raw_data[d_start:d_end], dtype=np.int8).reshape(n_groups, 32)
        )
        out_f32, ok_canon = _mx_dequant_int8_g32(q_mx, s_u16_mx, s_f16_mx)
    elif quant == KvQuantKind.INT4_G32:
        d_start = (token_start * row_el) // 2
        d_end = ((token_start + load_tok) * row_el) // 2
        p_mx = mx.array(
            np.frombuffer(raw_data[d_start:d_end], dtype=np.uint8).reshape(
                n_groups, 16
            )
        )
        out_f32, ok_canon = _mx_dequant_int4_g32(p_mx, s_u16_mx, s_f16_mx)
    else:
        raise MongrelKVValidationError(f"Unsupported MKKV quant kind {quant!r}")

    if bool_checks is not None:
        bool_checks.append(ok_canon)
    out_bhtd = mx.transpose(out_f32.reshape(load_tok, n_h, hd), (1, 0, 2))[None, ...]
    if dtype != mx.float32:
        out_bhtd = out_bhtd.astype(dtype)
    return out_bhtd, True


def _stage_hybrid_kv_mx(
    raw_bytes: Union[bytes, memoryview],
    kv_type: int,
    shape_thd: Tuple[int, int, int],
    dtype: Any,
    *,
    bool_checks: Optional[List[Any]] = None,
) -> Tuple[Any, bool]:
    n_pos, n_h, hd = shape_thd
    if int(kv_type) == 0:
        expected_bytes = n_pos * n_h * hd * 2
        if len(raw_bytes) != expected_bytes:
            raise MongrelKVValidationError(
                f"Hybrid F16 KV buffer length ({len(raw_bytes)}) != expected {expected_bytes}"
            )
        u16 = np.frombuffer(raw_bytes, dtype="<u2").reshape(shape_thd)
        if np.any((u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError(
                f"Casting MongrelKV tensor to {dtype} produced non-finite value"
            )
        u16_bhtd = np.ascontiguousarray(u16.transpose(1, 0, 2))[None, ...]
        mx_arr = mx.array(u16_bhtd).view(mx.float16)
        if dtype != mx.float16:
            mx_arr = mx_arr.astype(dtype)
        # Finite F16 widened to F16/BF16/FP32 can never overflow.
        return mx_arr, False
    if int(kv_type) != 1:
        raise MongrelKVValidationError(f"Unsupported hybrid kv_type {kv_type}")
    if hd % 32 != 0:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV head_dim ({hd}) must be a multiple of 32"
        )
    n_blocks = n_pos * n_h * (hd // 32)
    exp_bytes = n_blocks * 34
    if len(raw_bytes) != exp_bytes:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV length {len(raw_bytes)} != expected {exp_bytes}"
        )
    if _HAS_MLX:
        buf = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 34)
        s_u16_mx = mx.array(
            np.ascontiguousarray(buf[:, :2]).view("<u2").reshape(n_blocks, 1)
        )
        s_f16_mx = s_u16_mx.view(mx.float16)
        q_mx = mx.array(np.ascontiguousarray(buf[:, 2:]).view(np.int8))
        out_f32, ok_scale = _mx_dequant_q8_0(q_mx, s_u16_mx, s_f16_mx)
        if bool_checks is not None:
            bool_checks.append(ok_scale)
        out_bhtd = mx.transpose(out_f32.reshape(n_pos, n_h, hd), (1, 0, 2))[None, ...]
        if dtype != mx.float32:
            out_bhtd = out_bhtd.astype(dtype)
        return out_bhtd, True
    arr_f32 = decode_hybrid_kv_tensor(raw_bytes, kv_type, shape_thd)
    return _cast_mx_lazy(np.transpose(arr_f32, (1, 0, 2))[None, ...], dtype), True


def _stage_recurrent_state_mx(
    raw_bytes: Union[bytes, bytearray, memoryview],
    shape: Tuple[int, ...],
    quant: HybridRecurrentQuant,
    *,
    bool_checks: Optional[List[Any]] = None,
) -> Any:
    """Dequantize MHSP/CHSP recurrent state wire bytes directly into FP32 `[1, *shape]` via MLX ops."""
    n_el = 1
    for dim in shape:
        n_el *= int(dim)
    exp_len = quant.encoded_byte_len(n_el, "recurrent state")
    if len(raw_bytes) != exp_len:
        raise MongrelKVValidationError(
            f"recurrent state length {len(raw_bytes)} != expected {exp_len} for {quant.label}"
        )
    if not _HAS_MLX:
        arr = dequantize_recurrent_state(raw_bytes, n_el, quant).reshape(1, *shape)
        return arr
    if n_el == 0:
        return mx.zeros((1, *shape), dtype=mx.float32)
    if quant == HybridRecurrentQuant.FP32:
        u32_mx = mx.array(np.frombuffer(raw_bytes, dtype="<u4"))
        f32_mx = u32_mx.view(mx.float32).reshape(1, *shape)
        if bool_checks is not None:
            bool_checks.append(mx.all(mx.isfinite(f32_mx)))
        return f32_mx
    if quant == HybridRecurrentQuant.BF16:
        u16_mx = mx.array(np.frombuffer(raw_bytes, dtype="<u2"))
        bf16_mx = u16_mx.view(mx.bfloat16)
        out_f32, ok_bf = _mx_dequant_bf16(u16_mx, bf16_mx)
        if bool_checks is not None:
            bool_checks.append(ok_bf)
        return out_f32.reshape(1, *shape)
    if quant != HybridRecurrentQuant.INT8_G32:
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")

    n_full = n_el // HYBRID_RECURRENT_GROUP_SIZE
    tail = n_el % HYBRID_RECURRENT_GROUP_SIZE
    parts: List[Any] = []
    cursor = 0
    if n_full > 0:
        full_bytes = n_full * (2 + HYBRID_RECURRENT_GROUP_SIZE)
        buf = np.frombuffer(raw_bytes, dtype=np.uint8, count=full_bytes, offset=0).reshape(
            n_full, 2 + HYBRID_RECURRENT_GROUP_SIZE
        )
        s_u16_mx = mx.array(
            np.ascontiguousarray(buf[:, :2]).view("<u2").reshape(n_full, 1)
        )
        s_f16_mx = s_u16_mx.view(mx.float16)
        q_mx = mx.array(np.ascontiguousarray(buf[:, 2:]).view(np.int8))
        dec_full, ok_full = _mx_dequant_int8_g32(q_mx, s_u16_mx, s_f16_mx)
        if bool_checks is not None:
            bool_checks.append(ok_full)
        parts.append(dec_full.reshape(-1))
        cursor = full_bytes
    if tail > 0:
        s_u16_t = mx.array(
            np.frombuffer(raw_bytes, dtype="<u2", count=1, offset=cursor).reshape(1, 1)
        )
        s_f16_t = s_u16_t.view(mx.float16)
        q_t = mx.array(
            np.frombuffer(
                raw_bytes, dtype=np.int8, count=tail, offset=cursor + 2
            ).reshape(1, tail)
        )
        dec_tail, ok_tail = _mx_dequant_int8_g32(q_t, s_u16_t, s_f16_t)
        if bool_checks is not None:
            bool_checks.append(ok_tail)
        parts.append(dec_tail.reshape(-1))
    flat = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
    return flat.reshape(1, *shape)


def _eval_and_verify_finite_mx(
    eval_arrays: Sequence[Any],
    check_arrays: Sequence[Any],
    dtype: Any,
    *,
    bool_checks: Sequence[Any] = (),
) -> None:
    if not eval_arrays and not check_arrays and not bool_checks:
        return
    preds: List[Any] = [mx.all(mx.isfinite(a)) for a in check_arrays]
    preds.extend(bool_checks)
    if preds:
        all_ok = mx.all(mx.stack(preds))
        mx.eval(*eval_arrays, all_ok)
        if not bool(all_ok.item()):
            raise MongrelKVValidationError(
                f"Staging/casting MongrelKV tensor to {dtype} failed finiteness or canonical validation"
            )
    else:
        mx.eval(*eval_arrays)


# ---------------------------------------------------------------------------
# Bounded LRU caches: TOCTOU-safe digest cache, opt-in immutable cache,
# and tenant-isolated hydrated MLX array cache (Issues 6, 7 & F5)
# ---------------------------------------------------------------------------


class _BoundedLruCache:
    """Thread-safe bounded LRU cache enforcing both entry-count and byte caps."""

    def __init__(self, max_entries: int, max_bytes: int) -> None:
        if isinstance(max_entries, bool) or max_entries < 0:
            raise MongrelKVValidationError("max_entries must be an int >= 0")
        if isinstance(max_bytes, bool) or max_bytes < 0:
            raise MongrelKVValidationError("max_bytes must be an int >= 0")
        self._max_entries = int(max_entries)
        self._max_bytes = int(max_bytes)
        self._lock = threading.RLock()
        self._entries: "OrderedDict[Any, Tuple[Any, int]]" = OrderedDict()
        self._total_bytes = 0

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, key: Any) -> Optional[Any]:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            self._entries.move_to_end(key)
            return item[0]

    def put(self, key: Any, value: Any, nbytes: int) -> bool:
        size = max(0, int(nbytes))
        with self._lock:
            if self._max_entries <= 0 or self._max_bytes <= 0 or size > self._max_bytes:
                return False
            existing = self._entries.pop(key, None)
            if existing is not None:
                self._total_bytes -= existing[1]
            while self._entries and (
                len(self._entries) >= self._max_entries
                or self._total_bytes + size > self._max_bytes
            ):
                _, (_, old_sz) = self._entries.popitem(last=False)
                self._total_bytes -= old_sz
            self._entries[key] = (value, size)
            self._total_bytes += size
            return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0


def _estimate_mlx_arrays_bytes(arrays: Sequence[Any]) -> int:
    """Accurate unique-object byte accounting across staged MLX / NumPy arrays (F5)."""
    seen: set = set()
    total = 0
    for arr in arrays:
        if arr is None:
            continue
        oid = id(arr)
        if oid in seen:
            continue
        seen.add(oid)
        nb = getattr(arr, "nbytes", None)
        if isinstance(nb, int):
            total += nb
    return total


@dataclass(frozen=True)
class _VerifiedPageSummary:
    """Compact metadata-only verification summary (zero FP32 tensors, packed 4B/tok tok_hist)."""

    page_metadata: ParsedPage
    sha256: str
    crc32: int
    nbytes: int
    manifest: Optional[Dict[str, Any]]
    manifest_sha256: str
    raw_sha256: str
    source_path: Optional[Path]
    mhsp_tok_hist_le32: Optional[bytes]
    memory_bytes: int

    def to_loaded_page(self, page: Optional[ParsedPage] = None) -> LoadedMongrelKVPage:
        return LoadedMongrelKVPage(
            page=self.page_metadata if page is None else page,
            sha256=self.sha256,
            crc32=self.crc32,
            nbytes=self.nbytes,
            manifest=self.manifest,
            source_path=self.source_path,
        )

    def matches_prompt_tokens(self, prompt_token_ids: Sequence[int]) -> bool:
        if self.mhsp_tok_hist_le32 is None:
            return True
        return match_tok_hist_prefix_le32(self.mhsp_tok_hist_le32, prompt_token_ids)


@dataclass(frozen=True)
class _HydratedMlxPage:
    """Immutable, pre-evaluated MLX arrays cached per-tenant for zero-dequant repeated hydration."""

    format: str
    n_tokens: int
    memory_bytes: int
    mkkv_layers: Optional[Tuple[Tuple[int, Any, Any], ...]] = None
    mkkv_meta: Optional[Dict[str, Any]] = None
    mkkv_has_local_layers: bool = False
    mkkv_scope: Optional[str] = None
    mhsp_qsa: Optional[
        Tuple[Tuple[int, Any, Any, Optional[Tuple[Any, Any]]], ...]
    ] = None
    mhsp_gdn: Optional[
        Tuple[Tuple[int, Any, Any, Optional[Any], Optional[Any]], ...]
    ] = None
    mhsp_mtp_kv_present: bool = False
    mhsp_last_h_nextn: Optional[Any] = None
    mhsp_meta: Optional[Dict[str, Any]] = None
    chsp_mamba: Optional[Tuple[Tuple[int, Any, Any], ...]] = None
    chsp_attn: Optional[Tuple[Tuple[int, Any, Any], ...]] = None
    chsp_last_hidden: Optional[Any] = None
    chsp_meta: Optional[Dict[str, Any]] = None


def _compute_policy_digest(
    *,
    hmac_key: Optional[Union[bytes, str]],
    require_manifest: bool,
    require_checksum: bool,
    require_system_prompt_sha256: bool,
    require_base_fingerprint: bool,
    require_complete_hybrid_contract: bool,
    strict_bolt_geometry: bool,
) -> str:
    h = hashlib.sha256()
    h.update(b"mongrelkv_mlx:policy_v1:")
    if hmac_key is not None:
        kb = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
        h.update(b"1:")
        h.update(hashlib.sha256(kb).digest())
    else:
        h.update(b"0:")
    flags = (
        (1 if require_manifest else 0)
        | (2 if require_checksum else 0)
        | (4 if require_system_prompt_sha256 else 0)
        | (8 if require_base_fingerprint else 0)
        | (16 if require_complete_hybrid_contract else 0)
        | (32 if strict_bolt_geometry else 0)
    )
    h.update(bytes([flags]))
    return h.hexdigest()


class MongrelKVPageCache:
    """Bounded TOCTOU-safe digest cache, opt-in immutable path cache, and tenant-isolated MLX cache.

    Security invariants:
    - `immutable_page_cache` defaults to `False` (disabled by default!). On mutable
      directories, every request reads via confined `dirfd` and computes SHA-256 + CRC32
      before hitting `digest_cache` (zero TOCTOU risk).
    - All per-request constraints (CRC32/SHA-256 pins, system prompt, base fingerprint,
      principal scope, generation/validity windows) are ALWAYS re-checked on every hit.
    - Hydrated MLX arrays are strictly partitioned by `tenant_id`, page `(sha256, crc32)`,
      policy digest, model key, dtype, RoPE delta key, and generation counters.
    """

    def __init__(
        self,
        *,
        immutable_page_cache: bool = False,
        digest_cache_max_entries: int = DEFAULT_DIGEST_CACHE_MAX_ENTRIES,
        digest_cache_max_bytes: int = DEFAULT_DIGEST_CACHE_MAX_BYTES,
        immutable_cache_max_entries: int = DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES,
        immutable_cache_max_bytes: int = DEFAULT_IMMUTABLE_CACHE_MAX_BYTES,
        hydrated_cache_max_entries: int = DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
        hydrated_cache_max_bytes: int = DEFAULT_HYDRATED_CACHE_MAX_BYTES,
    ) -> None:
        if not isinstance(immutable_page_cache, bool):
            raise MongrelKVValidationError("immutable_page_cache must be a bool")
        self.immutable_page_cache = immutable_page_cache
        self.digest_cache = _BoundedLruCache(
            digest_cache_max_entries, digest_cache_max_bytes
        )
        self.immutable_path_cache = _BoundedLruCache(
            immutable_cache_max_entries, immutable_cache_max_bytes
        )
        self.hydrated_cache = _BoundedLruCache(
            hydrated_cache_max_entries, hydrated_cache_max_bytes
        )
        self._gen_lock = threading.Lock()
        self._immutable_generation = 0
        self._hydrated_generation = 0
        self.stats: Dict[str, int] = {
            "digest_hits": 0,
            "digest_misses": 0,
            "immutable_hits": 0,
            "immutable_misses": 0,
            "hydrated_hits": 0,
            "hydrated_misses": 0,
        }

    @property
    def immutable_generation(self) -> int:
        with self._gen_lock:
            return self._immutable_generation

    @property
    def hydrated_generation(self) -> int:
        with self._gen_lock:
            return self._hydrated_generation

    def invalidate_immutable_page_cache(self) -> int:
        with self._gen_lock:
            self._immutable_generation += 1
            gen = self._immutable_generation
        self.immutable_path_cache.clear()
        return gen

    def invalidate_hydrated_cache(self) -> int:
        with self._gen_lock:
            self._hydrated_generation += 1
            gen = self._hydrated_generation
        self.hydrated_cache.clear()
        return gen

    def clear(self) -> None:
        self.digest_cache.clear()
        self.invalidate_immutable_page_cache()
        self.invalidate_hydrated_cache()

    @staticmethod
    def _read_page_bundle(
        path: Union[str, Path],
        *,
        allowed_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[bytes, Optional[bytes], Optional[bytes], Path]:
        raw_manifest: Optional[bytes] = None
        raw_sidecar_bytes: Optional[bytes] = None
        if allowed_dir is not None:
            parent_fd, leaf, resolved = _open_confined_parent_dirfd(
                allowed_dir, str(path)
            )
            try:
                raw_blob = _read_confined_leaf(
                    parent_fd,
                    leaf,
                    MAX_MONGREL_KV_BLOB_BYTES,
                    str(path),
                    optional=False,
                )
                assert raw_blob is not None
                stem = Path(leaf).stem
                raw_sidecar_bytes = _read_confined_leaf(
                    parent_fd,
                    f"{stem}.raw",
                    MAX_MONGREL_KV_BLOB_BYTES,
                    f"{stem}.raw",
                    optional=True,
                )
                if manifest_path is None:
                    raw_manifest = _read_confined_leaf(
                        parent_fd,
                        f"{stem}.manifest.json",
                        MAX_MANIFEST_BYTES,
                        f"{stem}.manifest.json",
                        optional=True,
                    )
                    if raw_manifest is None:
                        raw_manifest = _read_confined_leaf(
                            parent_fd,
                            f"{leaf}.manifest.json",
                            MAX_MANIFEST_BYTES,
                            f"{leaf}.manifest.json",
                            optional=True,
                        )
            finally:
                os.close(parent_fd)
            if manifest_path is not None:
                raw_manifest, _ = _read_confined_file(
                    allowed_dir, str(manifest_path), MAX_MANIFEST_BYTES
                )
        else:
            resolved = Path(path)
            try:
                st = os.lstat(resolved)
            except OSError as exc:
                raise MongrelKVValidationError(
                    f"MongrelKV page not found: {path}"
                ) from exc
            if stat.S_ISLNK(st.st_mode):
                raise MongrelKVSecurityError(
                    f"Refusing to open symlinked file: {path}"
                )
            raw_blob = _read_bounded_regular_file(resolved, MAX_MONGREL_KV_BLOB_BYTES)
            mpath: Optional[Path] = (
                Path(manifest_path) if manifest_path is not None else None
            )
            rpath: Optional[Path] = None
            if mpath is None:
                mpath, rpath = _discover_sidecar_manifest(resolved)
            else:
                rpath = resolved.with_suffix(".raw")
                if not _path_exists_no_follow(rpath):
                    rpath = None
            if mpath is not None:
                try:
                    mst = os.lstat(mpath)
                except OSError as exc:
                    raise MongrelKVSecurityError(
                        f"Sidecar manifest not found: {mpath}"
                    ) from exc
                if stat.S_ISLNK(mst.st_mode):
                    raise MongrelKVSecurityError(
                        f"Refusing to open symlinked sidecar manifest: {mpath}"
                    )
                raw_manifest = _read_bounded_regular_file(mpath, MAX_MANIFEST_BYTES)
            if rpath is not None:
                try:
                    rst = os.lstat(rpath)
                except OSError as exc:
                    raise MongrelKVSecurityError(
                        f"Sidecar .raw file not found: {rpath}"
                    ) from exc
                if stat.S_ISLNK(rst.st_mode):
                    raise MongrelKVSecurityError(
                        f"Refusing to open symlinked sidecar .raw file: {rpath}"
                    )
                raw_sidecar_bytes = _read_bounded_regular_file(
                    rpath, MAX_MONGREL_KV_BLOB_BYTES
                )
        return raw_blob, raw_manifest, raw_sidecar_bytes, resolved

    def _recheck_summary_constraints(
        self,
        summary: _VerifiedPageSummary,
        *,
        expected_crc32: Optional[Union[int, str]] = None,
        expected_sha256: Optional[str] = None,
        expected_system_prompt_sha256: Optional[str] = None,
        expected_base_fingerprint: Optional[Union[str, bytes]] = None,
        expected_is_oscar_rv_folded: Optional[bool] = None,
        expected_model_fingerprint: Optional[Union[str, bytes]] = None,
        expected_tokenizer_fingerprint: Optional[Union[str, bytes]] = None,
        expected_adapter_fingerprint: Optional[Union[str, bytes]] = None,
        expected_prefix_token_sha256: Optional[Union[str, bytes]] = None,
        require_manifest: bool = False,
        require_checksum: bool = False,
        require_system_prompt_sha256: bool = False,
        require_base_fingerprint: bool = False,
        require_complete_hybrid_contract: bool = False,
        expected_principal_scope: Optional[Tuple[int, int]] = None,
        min_policy_generation: Optional[int] = None,
        min_transaction_generation: Optional[int] = None,
        current_unix_ts: Optional[int] = None,
    ) -> None:
        # Always verify caller pins against cached summary digests in constant time.
        verify_blob_digests(
            b"",
            expected_sha256=expected_sha256,
            expected_crc32=expected_crc32,
            precomputed_sha256=summary.sha256,
            precomputed_crc32=summary.crc32,
        )
        # Re-verify all non-cryptographic per-request policy/provenance/temporal constraints.
        # Note: HMAC & .raw combined checksum were already cryptographically bound into policy_digest + raw_sha256.
        manifest_for_recheck = summary.manifest
        if manifest_for_recheck is not None:
            # Strip content_hash/checksum only for the cached metadata-only recheck because
            # raw_sidecar_bytes was already authenticated when the summary entered the cache.
            recheck_manifest = dict(manifest_for_recheck)
            recheck_manifest["content_hash"] = ""
            recheck_manifest["checksum"] = ""
        else:
            recheck_manifest = None
        verify_page_security(
            b"",
            summary.page_metadata,
            manifest=recheck_manifest,
            raw_sidecar_bytes=None,
            expected_crc32=expected_crc32,
            expected_sha256=expected_sha256,
            precomputed_sha256=summary.sha256,
            precomputed_crc32=summary.crc32,
            expected_system_prompt_sha256=expected_system_prompt_sha256,
            expected_base_fingerprint=expected_base_fingerprint,
            expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
            expected_model_fingerprint=expected_model_fingerprint,
            expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=expected_adapter_fingerprint,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
            hmac_key=None,
            require_manifest=require_manifest,
            require_checksum=False,
            require_system_prompt_sha256=require_system_prompt_sha256,
            require_base_fingerprint=require_base_fingerprint,
            require_complete_hybrid_contract=require_complete_hybrid_contract,
            expected_principal_scope=expected_principal_scope,
            min_policy_generation=min_policy_generation,
            min_transaction_generation=min_transaction_generation,
            current_unix_ts=current_unix_ts,
        )
        if require_checksum:
            if not isinstance(summary.manifest, Mapping) or not (
                isinstance(summary.manifest.get("content_hash"), str)
                and summary.manifest["content_hash"].strip()
                and isinstance(summary.manifest.get("checksum"), str)
                and summary.manifest["checksum"].strip()
            ):
                raise MongrelKVSecurityError(
                    "Checksum-required policy rejects manifest without bound content_hash and checksum"
                )

    def load_verified_summary(
        self,
        path: Union[str, Path],
        *,
        tenant_id: str = "",
        allowed_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        expected_crc32: Optional[Union[int, str]] = None,
        expected_sha256: Optional[str] = None,
        expected_system_prompt_sha256: Optional[str] = None,
        expected_base_fingerprint: Optional[Union[str, bytes]] = None,
        expected_is_oscar_rv_folded: Optional[bool] = None,
        expected_model_fingerprint: Optional[Union[str, bytes]] = None,
        expected_tokenizer_fingerprint: Optional[Union[str, bytes]] = None,
        expected_adapter_fingerprint: Optional[Union[str, bytes]] = None,
        expected_prefix_token_sha256: Optional[Union[str, bytes]] = None,
        hmac_key: Optional[Union[bytes, str]] = None,
        require_manifest: bool = False,
        require_checksum: bool = False,
        require_system_prompt_sha256: bool = False,
        require_base_fingerprint: bool = False,
        require_complete_hybrid_contract: bool = False,
        expected_principal_scope: Optional[Tuple[int, int]] = None,
        min_policy_generation: Optional[int] = None,
        min_transaction_generation: Optional[int] = None,
        current_unix_ts: Optional[int] = None,
        strict_bolt_geometry: bool = False,
    ) -> Tuple[_VerifiedPageSummary, Optional[bytes], str]:
        """Verify page metadata using TOCTOU-safe digest cache (or opt-in immutable path cache).

        Returns `(summary, raw_blob_or_none, policy_digest)`. `raw_blob_or_none` is `None`
        only on an `immutable_page_cache=True` hit (where hydrated cache hits avoid all disk I/O).
        """
        policy_digest = _compute_policy_digest(
            hmac_key=hmac_key,
            require_manifest=require_manifest,
            require_checksum=require_checksum,
            require_system_prompt_sha256=require_system_prompt_sha256,
            require_base_fingerprint=require_base_fingerprint,
            require_complete_hybrid_contract=require_complete_hybrid_contract,
            strict_bolt_geometry=strict_bolt_geometry,
        )
        imm_key = None
        if self.immutable_page_cache:
            imm_key = (
                tenant_id,
                str(path),
                str(allowed_dir) if allowed_dir is not None else None,
                str(manifest_path) if manifest_path is not None else None,
                policy_digest,
                self.immutable_generation,
                strict_bolt_geometry,
            )
            cached_imm = self.immutable_path_cache.get(imm_key)
            if cached_imm is not None:
                self._recheck_summary_constraints(
                    cached_imm,
                    expected_crc32=expected_crc32,
                    expected_sha256=expected_sha256,
                    expected_system_prompt_sha256=expected_system_prompt_sha256,
                    expected_base_fingerprint=expected_base_fingerprint,
                    expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
                    expected_model_fingerprint=expected_model_fingerprint,
                    expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
                    expected_adapter_fingerprint=expected_adapter_fingerprint,
                    expected_prefix_token_sha256=expected_prefix_token_sha256,
                    require_manifest=require_manifest,
                    require_checksum=require_checksum,
                    require_system_prompt_sha256=require_system_prompt_sha256,
                    require_base_fingerprint=require_base_fingerprint,
                    require_complete_hybrid_contract=require_complete_hybrid_contract,
                    expected_principal_scope=expected_principal_scope,
                    min_policy_generation=min_policy_generation,
                    min_transaction_generation=min_transaction_generation,
                    current_unix_ts=current_unix_ts,
                )
                self.stats["immutable_hits"] += 1
                return cached_imm, None, policy_digest
            self.stats["immutable_misses"] += 1

        raw_blob, raw_manifest, raw_sidecar_bytes, resolved = self._read_page_bundle(
            path, allowed_dir=allowed_dir, manifest_path=manifest_path
        )
        blob_sha256, blob_crc32 = verify_blob_digests(
            raw_blob,
            expected_sha256=expected_sha256,
            expected_crc32=expected_crc32,
        )
        manifest_sha = (
            compute_sha256_hex(raw_manifest) if raw_manifest is not None else ""
        )
        raw_sha = (
            compute_sha256_hex(raw_sidecar_bytes)
            if raw_sidecar_bytes is not None
            else ""
        )
        digest_key = (
            blob_sha256,
            blob_crc32,
            manifest_sha,
            raw_sha,
            policy_digest,
            strict_bolt_geometry,
        )
        cached_dig = self.digest_cache.get(digest_key)
        if cached_dig is not None:
            self._recheck_summary_constraints(
                cached_dig,
                expected_crc32=expected_crc32,
                expected_sha256=expected_sha256,
                expected_system_prompt_sha256=expected_system_prompt_sha256,
                expected_base_fingerprint=expected_base_fingerprint,
                expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
                expected_model_fingerprint=expected_model_fingerprint,
                expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
                expected_adapter_fingerprint=expected_adapter_fingerprint,
                expected_prefix_token_sha256=expected_prefix_token_sha256,
                require_manifest=require_manifest,
                require_checksum=require_checksum,
                require_system_prompt_sha256=require_system_prompt_sha256,
                require_base_fingerprint=require_base_fingerprint,
                require_complete_hybrid_contract=require_complete_hybrid_contract,
                expected_principal_scope=expected_principal_scope,
                min_policy_generation=min_policy_generation,
                min_transaction_generation=min_transaction_generation,
                current_unix_ts=current_unix_ts,
            )
            self.stats["digest_hits"] += 1
            if imm_key is not None:
                self.immutable_path_cache.put(
                    imm_key, cached_dig, cached_dig.memory_bytes
                )
            return cached_dig, raw_blob, policy_digest

        self.stats["digest_misses"] += 1
        manifest_obj = (
            parse_strict_json_object(raw_manifest, str(manifest_path or resolved))
            if raw_manifest is not None
            else None
        )
        # Zero-dequant metadata parse (O(1) framing + MHSP tok_hist SHA-256 + zero-alloc wire validation).
        page_meta = parse_mongrelkv_page_metadata(
            raw_blob,
            strict_bolt_geometry=strict_bolt_geometry,
            validate_numeric=True,
        )
        verify_page_security(
            raw_blob,
            page_meta,
            manifest=manifest_obj,
            raw_sidecar_bytes=raw_sidecar_bytes,
            expected_crc32=expected_crc32,
            expected_sha256=expected_sha256,
            precomputed_sha256=blob_sha256,
            precomputed_crc32=blob_crc32,
            expected_system_prompt_sha256=expected_system_prompt_sha256,
            expected_base_fingerprint=expected_base_fingerprint,
            expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
            expected_model_fingerprint=expected_model_fingerprint,
            expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=expected_adapter_fingerprint,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
            hmac_key=hmac_key,
            require_manifest=require_manifest,
            require_checksum=require_checksum,
            require_system_prompt_sha256=require_system_prompt_sha256,
            require_base_fingerprint=require_base_fingerprint,
            require_complete_hybrid_contract=require_complete_hybrid_contract,
            expected_principal_scope=expected_principal_scope,
            min_policy_generation=min_policy_generation,
            min_transaction_generation=min_transaction_generation,
            current_unix_ts=current_unix_ts,
        )
        tok_le32 = (
            pack_tok_hist_le32(page_meta.tok_hist)
            if isinstance(page_meta, Qwen4StatePage)
            else None
        )
        # Accurate F5 host byte accounting: fixed metadata overhead + packed 4B/tok + manifest bytes.
        mem_bytes = (
            512
            + (len(tok_le32) if tok_le32 is not None else 0)
            + (len(raw_manifest) if raw_manifest is not None else 0)
            + estimate_parsed_page_expanded_bytes(page_meta)
        )
        summary = _VerifiedPageSummary(
            page_metadata=page_meta,
            sha256=blob_sha256,
            crc32=blob_crc32,
            nbytes=len(raw_blob),
            manifest=manifest_obj,
            manifest_sha256=manifest_sha,
            raw_sha256=raw_sha,
            source_path=resolved,
            mhsp_tok_hist_le32=tok_le32,
            memory_bytes=mem_bytes,
        )
        self.digest_cache.put(digest_key, summary, mem_bytes)
        if imm_key is not None:
            self.immutable_path_cache.put(imm_key, summary, mem_bytes)
        return summary, raw_blob, policy_digest

    def load_pinned_blob(
        self,
        path: Union[str, Path],
        summary: _VerifiedPageSummary,
        *,
        allowed_dir: Optional[Union[str, Path]] = None,
    ) -> bytes:
        """Re-read a page blob after an immutable metadata hit, pinning `(sha256, crc32)` fail closed."""
        raw_blob, _, _, _ = self._read_page_bundle(path, allowed_dir=allowed_dir)
        verify_blob_digests(
            raw_blob,
            expected_sha256=summary.sha256,
            expected_crc32=summary.crc32,
        )
        return raw_blob


def _rollback_kv_entries(
    saved: Sequence[Tuple[Any, Any, Any, int, Optional[int]]],
) -> None:
    """Restore saved KVCache/RotatingKVCache states defensively per entry (F2)."""
    for c_obj, old_k, old_v, old_off, old_idx in saved:
        try:
            c_obj.keys = old_k
            c_obj.values = old_v
            c_obj.offset = old_off
            if old_idx is not None and hasattr(c_obj, "_idx"):
                c_obj._idx = old_idx
        except Exception:
            logger.exception("Failed rolling back KV cache entry %r", c_obj)


def _rollback_array_entries(saved: Sequence[Tuple[Any, List[Any]]]) -> None:
    """Restore saved ArraysCache slot states defensively per entry (F2)."""
    for target, old_slots in saved:
        for slot_i, slot_v in enumerate(old_slots):
            try:
                target[slot_i] = slot_v
            except Exception:
                logger.exception(
                    "Failed rolling back ArraysCache %r slot %d", target, slot_i
                )


def _is_pure_gqa_mkkv_cache(
    model: Optional[Any],
    cache: Sequence[Any],
    page_has_local_layers: bool,
) -> bool:
    """Return True iff the target model/cache is pure-GQA (no SWA, no recurrent, no local layers)."""
    if page_has_local_layers or not cache:
        return False
    for c in cache:
        if not isinstance(c, KVCache) or isinstance(c, RotatingKVCache):
            return False
    if model is not None:
        model_layers = getattr(model, "layers", None)
        if model_layers is not None:
            raw_args = getattr(model, "args", None)
            text_args = (
                getattr(raw_args, "text", None)
                or getattr(raw_args, "text_config", None)
                or raw_args
            )
            shared = (
                getattr(text_args, "num_kv_shared_layers", 0)
                if text_args is not None
                else 0
            )
            concrete = (
                len(model_layers) - shared
                if isinstance(shared, int) and 0 < shared < len(model_layers)
                else len(model_layers)
            )
            for idx in range(concrete):
                ml = model_layers[idx]
                ltype = getattr(ml, "layer_type", None)
                if ltype is not None and ltype != "full_attention":
                    return False
                if getattr(ml, "linear_attn", None) is not None or getattr(
                    ml, "mamba", None
                ) is not None:
                    return False
                attn = getattr(ml, "self_attn", None)
                if attn is not None and getattr(attn, "is_sliding", False):
                    return False
    return True


def _hydrate_mkkv(
    model: Optional[Any],
    cache: List[Any],
    page: MongrelKVPage,
    *,
    pos_offset: int,
    captured_token_origin: int,
    dtype: Any,
    rope_dim: Optional[int],
    rope_base: Optional[float],
    rope_type: Optional[str],
    allow_partial_layer_type_mismatch: bool,
    allow_verified_prefilled_swa: bool,
    hydrated_entry: Optional[_HydratedMlxPage] = None,
    hydrated_cache_store: Optional[Tuple[MongrelKVPageCache, Any]] = None,
) -> MongrelKVHydrationResult:
    _require_mlx()
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKVValidationError(
            f"pos_offset must be an integer >= 0, got {pos_offset!r}"
        )
    if (
        isinstance(captured_token_origin, bool)
        or not isinstance(captured_token_origin, int)
        or captured_token_origin < 0
    ):
        raise MongrelKVValidationError(
            f"captured_token_origin must be an integer >= 0, got {captured_token_origin!r}"
        )
    delta_pos = pos_offset - captured_token_origin
    if delta_pos != 0 and page.has_local_layers:
        raise MongrelKVCompatibilityError(
            "Non-zero RoPE delta (pos_offset - captured_token_origin) is unsupported "
            "for MKKV scopes containing local SWA layers"
        )

    model_layers = getattr(model, "layers", None) if model is not None else None
    n_cache = len(cache)
    populated_set = set()
    layer_offsets: set = set()

    # Pass 1: validate layer bounds, types, model geometry, and cache offsets before staging.
    for lv in page.layers:
        lid = lv.layer_id
        if lid < 0 or lid >= n_cache:
            raise MongrelKVCompatibilityError(
                f"MKKV layer_id {lid} out of range for cache length {n_cache}"
            )
        target = cache[lid]
        if isinstance(target, ArraysCache):
            raise MongrelKVCompatibilityError(
                f"MKKV layer {lid} cannot hydrate into recurrent ArraysCache"
            )
        if lv.is_global:
            if not isinstance(target, KVCache) or isinstance(target, RotatingKVCache):
                raise MongrelKVCompatibilityError(
                    f"MKKV global layer {lid} requires KVCache, got {type(target).__name__}"
                )
        else:
            if not isinstance(target, (RotatingKVCache, KVCache)):
                raise MongrelKVCompatibilityError(
                    f"MKKV local layer {lid} requires RotatingKVCache/KVCache, got {type(target).__name__}"
                )

        if model_layers is not None:
            if lid >= len(model_layers):
                raise MongrelKVCompatibilityError(
                    f"MKKV layer_id {lid} out of range for model with {len(model_layers)} layers"
                )
            ml = model_layers[lid]
            ltype = getattr(ml, "layer_type", None)
            if ltype is not None:
                model_is_global = ltype == "full_attention"
                if model_is_global != lv.is_global:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} is_global={lv.is_global} mismatches model layer_type={ltype!r}"
                    )
            attn = getattr(ml, "self_attn", None)
            if attn is not None:
                m_nkv = getattr(attn, "n_kv_heads", None)
                m_hd = getattr(attn, "head_dim", None)
                if m_nkv is not None and int(m_nkv) != page.n_kv_heads:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} n_kv_heads={page.n_kv_heads} != model {m_nkv}"
                    )
                if m_hd is not None and int(m_hd) != lv.head_dim:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} head_dim={lv.head_dim} != model {m_hd}"
                    )
        layer_offsets.add(int(target.offset))
        populated_set.add(lid)

    # Mandatory 100% KV-owning global full-attention layer coverage (spec/MKKV-v2.md §7).
    if model_layers is not None:
        raw_args = getattr(model, "args", None)
        text_args = (
            getattr(raw_args, "text", None)
            or getattr(raw_args, "text_config", None)
            or raw_args
        )
        shared = (
            getattr(text_args, "num_kv_shared_layers", 0)
            if text_args is not None
            else 0
        )
        concrete = (
            len(model_layers) - shared
            if isinstance(shared, int) and 0 < shared < len(model_layers)
            else len(model_layers)
        )
        required_global: List[int] = []
        for ml_idx in range(concrete):
            ml_obj = model_layers[ml_idx]
            ml_ltype = getattr(ml_obj, "layer_type", None)
            if ml_ltype == "full_attention":
                required_global.append(ml_idx)
            elif ml_ltype is None:
                ml_attn = getattr(ml_obj, "self_attn", None)
                if ml_attn is not None and not getattr(ml_attn, "is_sliding", False):
                    required_global.append(ml_idx)
        missing_model_global = [
            ml_idx for ml_idx in required_global if ml_idx not in populated_set
        ]
        if missing_model_global:
            raise MongrelKVCompatibilityError(
                f"MKKV scope {page.scope!r} leaves KV-owning global full-attention layer(s) "
                f"{missing_model_global} uncovered (model requires 100% global coverage: "
                f"{required_global}, page provides {list(page.layer_ids)})"
            )
    missing_cache_global = [
        lid
        for lid, c in enumerate(cache)
        if isinstance(c, KVCache)
        and not isinstance(c, RotatingKVCache)
        and lid not in populated_set
    ]
    if missing_cache_global:
        raise MongrelKVCompatibilityError(
            f"MKKV scope {page.scope!r} leaves KV-owning global cache layer(s) "
            f"{missing_cache_global} uncovered (100% global-layer coverage required)"
        )

    # Resolve pure-GQA partial/full prefix overlap (Issue 4) vs fail-closed mismatch.
    if len(layer_offsets) > 1:
        raise MongrelKVCompatibilityError(
            f"MKKV target layers have inconsistent cache offsets {sorted(layer_offsets)}"
        )
    existing_offset = next(iter(layer_offsets)) if layer_offsets else pos_offset
    page_end = pos_offset + page.n_tokens
    is_pure_gqa = _is_pure_gqa_mkkv_cache(model, cache, page.has_local_layers)
    source_token_start = 0
    load_tokens = page.n_tokens
    partial_overlap = False

    if existing_offset < pos_offset:
        raise MongrelKVCompatibilityError(
            f"MKKV target cache offset ({existing_offset}) < requested pos_offset ({pos_offset})"
        )
    if existing_offset > pos_offset:
        if not is_pure_gqa:
            raise MongrelKVCompatibilityError(
                f"MKKV target cache offset ({existing_offset}) != requested pos_offset ({pos_offset}); "
                "partial prefix overlap is only supported for complete pure-GQA global caches"
            )
        partial_overlap = True
        # Ensure full-page wire integrity even when slicing a suffix (spec/SECURITY.md §3.3).
        if hydrated_entry is None and not page.has_decoded_tensors:
            page.validate_numeric()
        if existing_offset >= page_end:
            return MongrelKVHydrationResult(
                format=f"mkkv_v{page.version}",
                n_tokens=0,
                pos_offset=pos_offset,
                populated_layers=(),
                untouched_swa_layers=(),
                extra_metadata={
                    "scope": page.scope,
                    "is_mixed_v2": page.is_mixed_v2,
                    "captured_token_origin": captured_token_origin,
                    "delta_pos": delta_pos,
                    "layer_quants": {lv.layer_id: lv.quant.label for lv in page.layers},
                    "partial_overlap": True,
                    "already_covered": True,
                    "source_token_start": page.n_tokens,
                    "page_n_tokens": page.n_tokens,
                    "effective_start_offset": existing_offset,
                    "injected_tokens": 0,
                    "hydrated_cache_hit": hydrated_entry is not None,
                },
            )
        source_token_start = existing_offset - pos_offset
        load_tokens = page_end - existing_offset

    # Guard against stale / prior-tenant SWA state in caller-supplied caches (spec/MKKV-v2.md §7).
    expired_swa_lids: List[int] = []
    for lid, c in enumerate(cache):
        if isinstance(c, RotatingKVCache) and lid not in populated_set:
            if allow_verified_prefilled_swa and pos_offset > 0:
                if c.offset != pos_offset:
                    raise MongrelKVCompatibilityError(
                        f"Untouched SWA layer {lid} cache offset ({c.offset}) != verified prefilled pos_offset ({pos_offset})"
                    )
                if page.n_tokens >= c.max_size:
                    expired_swa_lids.append(lid)
            elif not c.empty() or c.offset != 0:
                raise MongrelKVCompatibilityError(
                    f"Untouched SWA layer {lid} cache is non-empty (offset={c.offset}); "
                    "refusing stale/unverified SWA state during sparse MKKV hydration"
                )
    expired_swa_set = set(expired_swa_lids)

    if not allow_partial_layer_type_mismatch:
        final_offsets_by_type: Dict[str, set] = {}
        for lid, c in enumerate(cache):
            if isinstance(c, RotatingKVCache):
                kind = "sliding_attention"
            elif isinstance(c, KVCache):
                kind = "full_attention"
            else:
                continue
            final_off = (
                page_end
                if lid in populated_set
                else (0 if lid in expired_swa_set else c.offset)
            )
            final_offsets_by_type.setdefault(kind, set()).add(final_off)
        for kind, offs in final_offsets_by_type.items():
            if len(offs) > 1:
                raise MongrelKVCompatibilityError(
                    f"Partial scope {page.scope!r} leaves {kind} layers at inconsistent offsets {sorted(offs)}"
                )

    # Pass 2: stage MLX tensors (either from hydrated cache or direct MLX device dequant).
    staged: List[Tuple[int, Any, Any]] = []
    check_list: List[Any] = []
    bool_checks: List[Any] = []

    if hydrated_entry is not None and hydrated_entry.mkkv_layers is not None:
        for lid, k_cached, v_cached in hydrated_entry.mkkv_layers:
            if source_token_start > 0:
                staged.append(
                    (
                        lid,
                        k_cached[:, :, source_token_start:, :],
                        v_cached[:, :, source_token_start:, :],
                    )
                )
            else:
                staged.append((lid, k_cached, v_cached))
    else:
        for lv in page.layers:
            lid = lv.layer_id
            shape_thd = (page.n_tokens, page.n_kv_heads, lv.head_dim)
            ks = lv.k_scales_f16 if lv.k_scales_f16 is not None else b""
            vs = lv.v_scales_f16 if lv.v_scales_f16 is not None else b""

            if delta_pos == 0 and lv.k_data is not None:
                k_mx, k_needs_check = _stage_mkkv_quant_wire_mx(
                    lv.k_data,
                    ks,
                    lv.quant,
                    shape_thd,
                    dtype,
                    token_start=source_token_start,
                    token_count=load_tokens,
                    bool_checks=bool_checks,
                )
                if k_needs_check:
                    check_list.append(k_mx)
            else:
                if lv.k is not None:
                    k_np = lv.k[source_token_start : source_token_start + load_tokens]
                elif lv.k_data is not None:
                    k_full = dequantize_mkkv_tensor(lv.k_data, ks, lv.quant, shape_thd)
                    k_np = k_full[source_token_start : source_token_start + load_tokens]
                else:
                    raise MongrelKVValidationError(
                        f"MKKV layer {lid} has neither decoded K tensor nor raw wire bytes"
                    )
                if delta_pos != 0:
                    if rope_dim is not None:
                        r_dim = int(rope_dim)
                        r_base = float(
                            rope_base if rope_base is not None else 1_000_000.0
                        )
                        r_type = str(
                            rope_type if rope_type is not None else "proportional"
                        )
                        r_freq_scale = 1.0
                    elif model is not None:
                        r_dim, r_base, r_type, r_freq_scale = _infer_layer_rope_params(
                            model, lid, lv.head_dim
                        )
                    else:
                        raise MongrelKVCompatibilityError(
                            "Non-zero RoPE delta requires either a model with resolvable RoPE parameters "
                            "or explicit rope_dim/rope_base/rope_type arguments"
                        )
                    # Critical Issue 4 invariant: delta_pos = pos_offset - captured_token_origin (never double-shifted!).
                    k_np = rebase_partial_rope_keys(
                        k_np,
                        delta_pos=delta_pos,
                        rope_dim=r_dim,
                        rope_base=r_base,
                        rope_type=r_type,
                        freq_scale=r_freq_scale,
                    )
                k_mx = _cast_mx_lazy(np.transpose(k_np, (1, 0, 2))[None, ...], dtype)
                check_list.append(k_mx)

            # V is never RoPE-rebased, so wire bytes ALWAYS stage directly on MLX device!
            if lv.v_data is not None:
                v_mx, v_needs_check = _stage_mkkv_quant_wire_mx(
                    lv.v_data,
                    vs,
                    lv.quant,
                    shape_thd,
                    dtype,
                    token_start=source_token_start,
                    token_count=load_tokens,
                    bool_checks=bool_checks,
                )
                if v_needs_check:
                    check_list.append(v_mx)
            else:
                if lv.v is not None:
                    v_np = lv.v[source_token_start : source_token_start + load_tokens]
                else:
                    raise MongrelKVValidationError(
                        f"MKKV layer {lid} has neither decoded V tensor nor raw wire bytes"
                    )
                v_mx = _cast_mx_lazy(np.transpose(v_np, (1, 0, 2))[None, ...], dtype)
                check_list.append(v_mx)

            staged.append((lid, k_mx, v_mx))

        if staged:
            staged_arrs = [arr for _, k_mx, v_mx in staged for arr in (k_mx, v_mx)]
            _eval_and_verify_finite_mx(
                staged_arrs, check_list, dtype, bool_checks=bool_checks
            )
            if hydrated_cache_store is not None and source_token_start == 0:
                pcache, hkey = hydrated_cache_store
                entry = _HydratedMlxPage(
                    format=f"mkkv_v{page.version}",
                    n_tokens=page.n_tokens,
                    memory_bytes=256 + _estimate_mlx_arrays_bytes(staged_arrs),
                    mkkv_layers=tuple(staged),
                    mkkv_has_local_layers=page.has_local_layers,
                    mkkv_scope=page.scope,
                    mkkv_meta={
                        "scope": page.scope,
                        "is_mixed_v2": page.is_mixed_v2,
                        "layer_quants": {
                            lv.layer_id: lv.quant.label for lv in page.layers
                        },
                    },
                )
                pcache.hydrated_cache.put(hkey, entry, entry.memory_bytes)

    # Phase 2 transactional commit with per-entry try/except rollback (F2).
    saved_states = [
        (
            cache[lid],
            cache[lid].keys,
            cache[lid].values,
            cache[lid].offset,
            getattr(cache[lid], "_idx", None),
        )
        for lid, _, _ in staged
    ]
    saved_expired_swa = [
        (
            cache[lid],
            cache[lid].keys,
            cache[lid].values,
            cache[lid].offset,
            getattr(cache[lid], "_idx", None),
        )
        for lid in expired_swa_lids
    ]
    try:
        for lid, k_mx, v_mx in staged:
            cache[lid].update_and_fetch(k_mx, v_mx)
        for lid in expired_swa_lids:
            cache[lid].keys = None
            cache[lid].values = None
            cache[lid].offset = 0
            if hasattr(cache[lid], "_idx"):
                cache[lid]._idx = 0
    except Exception:
        _rollback_kv_entries(saved_states)
        _rollback_kv_entries(saved_expired_swa)
        raise

    untouched_swa = tuple(
        lid
        for lid, c in enumerate(cache)
        if isinstance(c, RotatingKVCache) and lid not in populated_set
    )
    return MongrelKVHydrationResult(
        format=f"mkkv_v{page.version}",
        n_tokens=load_tokens,
        pos_offset=pos_offset,
        populated_layers=tuple(lid for lid, _, _ in staged),
        untouched_swa_layers=untouched_swa,
        extra_metadata={
            "scope": page.scope,
            "is_mixed_v2": page.is_mixed_v2,
            "captured_token_origin": captured_token_origin,
            "delta_pos": delta_pos,
            "layer_quants": {lv.layer_id: lv.quant.label for lv in page.layers},
            "partial_overlap": partial_overlap,
            "source_token_start": source_token_start,
            "page_n_tokens": page.n_tokens,
            "effective_start_offset": existing_offset,
            "injected_tokens": load_tokens,
            "hydrated_cache_hit": hydrated_entry is not None,
        },
    )


def _hydrate_mhsp(
    model: Optional[Any],
    cache: List[Any],
    page: Qwen4StatePage,
    *,
    pos_offset: int,
    dtype: Any,
    ple_eos_token_id: Optional[int],
    hydrated_entry: Optional[_HydratedMlxPage] = None,
    hydrated_cache_store: Optional[Tuple[MongrelKVPageCache, Any]] = None,
) -> MongrelKVHydrationResult:
    _require_mlx()
    if pos_offset != 0:
        raise MongrelKVCompatibilityError(
            "MHSP hybrid-state pages are full prefix snapshots and require pos_offset == 0"
        )
    if hydrated_entry is None and not page.tensors_decoded:
        raise MongrelKVValidationError(
            "Cannot hydrate metadata-only MHSP page without decoded tensors or raw_blob"
        )
    hdr = page.header
    n_pos = page.envelope.n_pos
    if len(cache) != hdr.n_layers:
        raise MongrelKVCompatibilityError(
            f"MHSP header declares n_layers={hdr.n_layers}, but model cache has {len(cache)} entries"
        )

    model_layers = getattr(model, "layers", None) if model is not None else None
    if model_layers is not None and len(model_layers) != hdr.n_layers:
        raise MongrelKVCompatibilityError(
            f"MHSP n_layers={hdr.n_layers} != model layers {len(model_layers)}"
        )

    if model is not None:
        raw_args = getattr(model, "args", None)
        text_args = getattr(raw_args, "text", None) or raw_args
        if text_args is not None:
            for attr, exp in (
                ("hidden_size", hdr.hidden),
                ("vocab_size", hdr.vocab),
                ("hc_count", hdr.hc),
                ("ple_conv_kernel_size", hdr.ple_conv_k),
                ("ngram_size", hdr.ple_ngram),
            ):
                val = getattr(text_args, attr, None)
                if val is not None and int(val) != exp:
                    raise MongrelKVCompatibilityError(
                        f"MHSP {attr}={exp} mismatches model {val}"
                    )

    ple_cache_indices = [
        i
        for i, c in enumerate(cache)
        if isinstance(c, ArraysCache) and len(c.cache) >= 4
    ]
    if ple_cache_indices and ple_cache_indices != [hdr.ple_index]:
        raise MongrelKVCompatibilityError(
            f"MHSP ple_index={hdr.ple_index} mismatches cache PLE layer(s) {ple_cache_indices}"
        )

    resolved_ple_eos = ple_eos_token_id
    if model_layers is not None:
        model_ple_indices = [
            i
            for i, ml in enumerate(model_layers)
            if getattr(ml, "ple", None) is not None
        ]
        if model_ple_indices:
            if model_ple_indices != [hdr.ple_index]:
                raise MongrelKVCompatibilityError(
                    f"MHSP ple_index={hdr.ple_index} mismatches model PLE layer(s) {model_ple_indices}"
                )
            ple_cache = cache[hdr.ple_index]
            if not isinstance(ple_cache, ArraysCache) or len(ple_cache.cache) < 4:
                raise MongrelKVCompatibilityError(
                    f"MHSP PLE layer {hdr.ple_index} requires ArraysCache(size>=4)"
                )
            ple_mod = model_layers[hdr.ple_index].ple
            if int(getattr(ple_mod, "d", hdr.hidden)) != hdr.hidden:
                raise MongrelKVCompatibilityError(
                    f"MHSP hidden={hdr.hidden} mismatches model PLE d={ple_mod.d}"
                )
            if int(getattr(ple_mod, "hc", hdr.hc)) != hdr.hc:
                raise MongrelKVCompatibilityError(
                    f"MHSP hc={hdr.hc} mismatches model PLE hc={ple_mod.hc}"
                )
            exp_conv_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
            if (
                int(getattr(ple_mod, "short_conv_state_len", exp_conv_len))
                != exp_conv_len
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP PLE conv length {exp_conv_len} mismatches model {ple_mod.short_conv_state_len}"
                )
            if hasattr(ple_mod, "ple_embedding"):
                if (
                    int(getattr(ple_mod.ple_embedding, "ngram_size", hdr.ple_ngram))
                    != hdr.ple_ngram
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP ple_ngram={hdr.ple_ngram} mismatches model {ple_mod.ple_embedding.ngram_size}"
                    )
                model_eos = int(ple_mod.ple_embedding.eos_token_id)
                if resolved_ple_eos is None:
                    resolved_ple_eos = model_eos
                elif resolved_ple_eos != model_eos:
                    raise MongrelKVCompatibilityError(
                        f"ple_eos_token_id ({resolved_ple_eos}) != model PLE eos_token_id ({model_eos})"
                    )
    if resolved_ple_eos is None:
        resolved_ple_eos = 0

    staged_qsa: List[
        Tuple[int, Any, Any, Optional[Tuple[Any, Any]]]
    ] = []
    staged_gdn: List[
        Tuple[int, Any, Any, Optional[Any], Optional[Any]]
    ] = []
    check_list_mhsp: List[Any] = []
    bool_checks_mhsp: List[Any] = []
    mtp_kv_present = False
    ple_hydrated = False

    if (
        hydrated_entry is not None
        and hydrated_entry.mhsp_qsa is not None
        and hydrated_entry.mhsp_gdn is not None
    ):
        for lid, k_mx, v_mx, idx_pair in hydrated_entry.mhsp_qsa:
            target = cache[lid]
            if isinstance(target, CacheList):
                if len(target.caches) < 2 or not (
                    isinstance(target[0], KVCache) and isinstance(target[1], KVCache)
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} CacheList must hold (KVCache, KVCache)"
                    )
                if not target[0].empty() or not target[1].empty():
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} target cache must be empty before hydration"
                    )
                if idx_pair is None:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} missing indexer state required by CacheList(KVCache, KVCache)"
                    )
            elif isinstance(target, KVCache) and not isinstance(
                target, RotatingKVCache
            ):
                if not target.empty():
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} target KVCache must be empty before hydration"
                    )
            else:
                raise MongrelKVCompatibilityError(
                    f"MHSP QSA layer {lid} requires CacheList or KVCache, got {type(target).__name__}"
                )
            staged_qsa.append((lid, k_mx, v_mx, idx_pair))
        for lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx in hydrated_entry.mhsp_gdn:
            target = cache[lid]
            if not isinstance(target, ArraysCache) or len(target.cache) < 2:
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} requires ArraysCache(size>=2), got {type(target).__name__}"
                )
            if not target.empty():
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} target ArraysCache must be empty before hydration"
                )
            if lid == hdr.ple_index and len(target.cache) >= 4:
                ple_hydrated = True
            staged_gdn.append((lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx))
        if ple_cache_indices and not ple_hydrated:
            raise MongrelKVCompatibilityError(
                f"MHSP did not populate model PLE layer {hdr.ple_index}"
            )
        mtp_kv_present = hydrated_entry.mhsp_mtp_kv_present
        last_h_nextn_mx = hydrated_entry.mhsp_last_h_nextn
    else:
        for layer in page.layers:
            row = layer.row
            if row.layer_type == MHSP_LAYER_TYPE_MTP:
                mtp_kv_present = layer.k_bytes is not None
                continue
            lid = row.layer_id
            target = cache[lid]
            if row.layer_type == MHSP_LAYER_TYPE_QSA:
                if isinstance(target, CacheList):
                    if len(target.caches) < 2 or not (
                        isinstance(target[0], KVCache)
                        and isinstance(target[1], KVCache)
                    ):
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} CacheList must hold (KVCache, KVCache)"
                        )
                    if not target[0].empty() or not target[1].empty():
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} target cache must be empty before hydration"
                        )
                    has_idx_cache = True
                elif isinstance(target, KVCache) and not isinstance(
                    target, RotatingKVCache
                ):
                    if not target.empty():
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} target KVCache must be empty before hydration"
                        )
                    has_idx_cache = False
                else:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} requires CacheList or KVCache, got {type(target).__name__}"
                    )

                if model_layers is not None:
                    attn = getattr(model_layers[lid], "self_attn", None)
                    if attn is None:
                        raise MongrelKVCompatibilityError(
                            f"Model layer {lid} is not a QSA attention layer"
                        )
                    if (
                        int(attn.n_kv_heads) != hdr.n_kv_heads
                        or int(attn.head_dim) != hdr.head_dim
                    ):
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} KV geometry mismatches model"
                        )
                    idx_mod = getattr(attn, "indexer", None)
                    if idx_mod is not None:
                        if int(idx_mod.head_dim) != hdr.idx_hd:
                            raise MongrelKVCompatibilityError(
                                f"MHSP QSA layer {lid} indexer head_dim={hdr.idx_hd} != model {idx_mod.head_dim}"
                            )
                        if int(idx_mod.compress_ratio) != hdr.idx_kpool:
                            raise MongrelKVCompatibilityError(
                                f"MHSP QSA layer {lid} idx_kpool={hdr.idx_kpool} != model {idx_mod.compress_ratio}"
                            )
                        if row.pool_stride != int(idx_mod.compress_ratio):
                            raise MongrelKVCompatibilityError(
                                f"MHSP QSA layer {lid} pool_stride={row.pool_stride} != model {idx_mod.compress_ratio}"
                            )

                if layer.k_bytes is None or layer.v_bytes is None:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} missing KV payload"
                    )
                kv_shape = (n_pos, hdr.n_kv_heads, hdr.head_dim)
                k_mx, k_chk = _stage_hybrid_kv_mx(
                    layer.k_bytes,
                    hdr.kv_type,
                    kv_shape,
                    dtype,
                    bool_checks=bool_checks_mhsp,
                )
                v_mx, v_chk = _stage_hybrid_kv_mx(
                    layer.v_bytes,
                    hdr.kv_type,
                    kv_shape,
                    dtype,
                    bool_checks=bool_checks_mhsp,
                )
                if k_chk:
                    check_list_mhsp.append(k_mx)
                if v_chk:
                    check_list_mhsp.append(v_mx)

                idx_pair: Optional[Tuple[Any, Any]] = None
                if has_idx_cache:
                    if layer.indexer is None:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} missing indexer state required by CacheList(KVCache, KVCache)"
                        )
                    if row.pool_stride > MHSP_INDEXER_RING_ENTRIES:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} pool_stride={row.pool_stride} exceeds ring capacity {MHSP_INDEXER_RING_ENTRIES}"
                        )
                    idx_stage_bytes = 2 * n_pos * hdr.idx_hd * 4
                    if idx_stage_bytes > MAX_HYBRID_PAGE_BYTES:
                        raise MongrelKVValidationError(
                            f"MHSP QSA layer {lid} indexer staging size {idx_stage_bytes} exceeds {MAX_HYBRID_PAGE_BYTES}"
                        )
                    raw_k_buf = np.zeros((1, 1, n_pos, hdr.idx_hd), dtype=np.float32)
                    ring_start = max(0, n_pos - MHSP_INDEXER_RING_ENTRIES)
                    if n_pos > ring_start:
                        ring_slots = np.arange(ring_start, n_pos, dtype=np.intp) & (
                            MHSP_INDEXER_RING_ENTRIES - 1
                        )
                        raw_k_buf[0, 0, ring_start:n_pos, :] = layer.indexer.ring[
                            ring_slots
                        ]
                    blk_v_buf = np.zeros((1, 1, n_pos, hdr.idx_hd), dtype=np.float32)
                    stride = row.pool_stride
                    if row.n_pool > 0:
                        blk_v_buf[
                            0, 0, stride - 1 : row.n_pool * stride : stride, :
                        ] = layer.indexer.pooled_keys[: row.n_pool]
                    idx_pair = (
                        _cast_mx_lazy(raw_k_buf, dtype),
                        _cast_mx_lazy(blk_v_buf, dtype),
                    )
                staged_qsa.append((lid, k_mx, v_mx, idx_pair))

            elif row.layer_type == MHSP_LAYER_TYPE_GDN:
                if not isinstance(target, ArraysCache) or len(target.cache) < 2:
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} requires ArraysCache(size>=2), got {type(target).__name__}"
                    )
                if not target.empty():
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} target ArraysCache must be empty before hydration"
                    )
                if model_layers is not None:
                    lin = getattr(model_layers[lid], "linear_attn", None)
                    if lin is None:
                        raise MongrelKVCompatibilityError(
                            f"Model layer {lid} is not a GatedDeltaNet linear_attention layer"
                        )
                    if (
                        int(lin.n_k) != hdr.gdn_nk
                        or int(lin.n_v) != hdr.gdn_nv
                        or int(lin.dk) != hdr.gdn_dk
                        or int(lin.dv) != hdr.gdn_dv
                        or int(lin.conv_kernel_size) != hdr.gdn_dconv
                    ):
                        raise MongrelKVCompatibilityError(
                            f"MHSP GDN layer {lid} geometry mismatches model"
                        )
                if (
                    layer.gdn is None
                    or layer.gdn.conv_state is None
                    or (
                        layer.gdn.state is None
                        and layer.gdn.raw_state_bytes is None
                    )
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} missing conv_state or recurrent state"
                    )
                conv_mx = _cast_mx_lazy(layer.gdn.conv_state[None, ...], dtype)
                if layer.gdn.raw_state_bytes is not None:
                    state_mx = _stage_recurrent_state_mx(
                        layer.gdn.raw_state_bytes,
                        (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
                        page.recurrent_quant,
                        bool_checks=bool_checks_mhsp,
                    )
                else:
                    assert layer.gdn.state is not None
                    state_mx = mx.array(layer.gdn.state[None, ...], dtype=mx.float32)

                ple_conv_mx = None
                ple_tok_mx = None
                if lid == hdr.ple_index and len(target.cache) >= 4:
                    ple_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
                    ple_dim = hdr.hc * hdr.hidden
                    ple_conv_mx = _cast_mx_lazy(
                        page.ple_conv.reshape(1, ple_len, ple_dim), dtype
                    )
                    hist_need = max(0, hdr.ple_ngram - 1)
                    if hist_need > 0:
                        tail = page.tok_hist[-hist_need:].tolist()
                        if len(tail) < hist_need:
                            tail = [resolved_ple_eos] * (hist_need - len(tail)) + tail
                        xored = [int(t) ^ int(resolved_ple_eos) for t in tail]
                        ple_tok_mx = mx.array([xored], dtype=mx.int32)
                    ple_hydrated = True
                staged_gdn.append((lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx))

        if ple_cache_indices and not ple_hydrated:
            raise MongrelKVCompatibilityError(
                f"MHSP did not populate model PLE layer {hdr.ple_index}"
            )

        last_h_nextn_mx = mx.array(page.last_h_nextn, dtype=mx.float32)
        eval_list: List[Any] = [last_h_nextn_mx]
        for _, k_mx, v_mx, idx_pair in staged_qsa:
            eval_list.extend((k_mx, v_mx))
            if idx_pair is not None:
                eval_list.extend(idx_pair)
                check_list_mhsp.extend(idx_pair)
        for _, conv_mx, state_mx, ple_conv_mx, ple_tok_mx in staged_gdn:
            eval_list.extend((conv_mx, state_mx))
            check_list_mhsp.append(conv_mx)
            if ple_conv_mx is not None:
                eval_list.append(ple_conv_mx)
                check_list_mhsp.append(ple_conv_mx)
            if ple_tok_mx is not None:
                eval_list.append(ple_tok_mx)
        _eval_and_verify_finite_mx(
            eval_list, check_list_mhsp, dtype, bool_checks=bool_checks_mhsp
        )
        if hydrated_cache_store is not None:
            pcache, hkey = hydrated_cache_store
            entry = _HydratedMlxPage(
                format=f"mhsp_v{page.envelope.version}",
                n_tokens=n_pos,
                memory_bytes=256 + _estimate_mlx_arrays_bytes(eval_list),
                mhsp_qsa=tuple(staged_qsa),
                mhsp_gdn=tuple(staged_gdn),
                mhsp_mtp_kv_present=mtp_kv_present,
                mhsp_last_h_nextn=last_h_nextn_mx,
                mhsp_meta={
                    "recurrent_quant": page.recurrent_quant.label,
                    "kv_type": "f16" if hdr.kv_type == Qwen4KvType.F16 else "q8_0",
                    "ple_index": hdr.ple_index,
                },
            )
            pcache.hydrated_cache.put(hkey, entry, entry.memory_bytes)

    # Phase 2 transactional commit with per-entry try/except rollback (F2).
    saved_qsa = []
    for lid, _, _, idx_pair in staged_qsa:
        target = cache[lid]
        if isinstance(target, CacheList):
            c0 = target[0]
            c1 = target[1] if idx_pair is not None else None
            saved_qsa.append(
                (
                    c0,
                    c0.keys,
                    c0.values,
                    c0.offset,
                    getattr(c0, "_idx", None),
                )
            )
            if c1 is not None:
                saved_qsa.append(
                    (
                        c1,
                        c1.keys,
                        c1.values,
                        c1.offset,
                        getattr(c1, "_idx", None),
                    )
                )
        else:
            saved_qsa.append(
                (
                    target,
                    target.keys,
                    target.values,
                    target.offset,
                    getattr(target, "_idx", None),
                )
            )
    saved_gdn = [(cache[lid], list(cache[lid].cache)) for lid, _, _, _, _ in staged_gdn]
    try:
        for lid, k_mx, v_mx, idx_pair in staged_qsa:
            target = cache[lid]
            if isinstance(target, CacheList):
                target[0].update_and_fetch(k_mx, v_mx)
                if idx_pair is not None:
                    target[1].update_and_fetch(idx_pair[0], idx_pair[1])
            else:
                target.update_and_fetch(k_mx, v_mx)
        for lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx in staged_gdn:
            target = cache[lid]
            target[0] = conv_mx
            target[1] = state_mx
            if ple_conv_mx is not None:
                target[2] = ple_conv_mx
            if ple_tok_mx is not None:
                target[3] = ple_tok_mx
    except Exception:
        _rollback_kv_entries(saved_qsa)
        _rollback_array_entries(saved_gdn)
        raise

    return MongrelKVHydrationResult(
        format=f"mhsp_v{page.envelope.version}",
        n_tokens=n_pos,
        pos_offset=0,
        populated_layers=tuple(lid for lid, _, _, _ in staged_qsa),
        recurrent_layers=tuple(lid for lid, _, _, _, _ in staged_gdn),
        mtp_kv_present=mtp_kv_present,
        last_h_nextn=last_h_nextn_mx,
        extra_metadata={
            "recurrent_quant": page.recurrent_quant.label,
            "kv_type": "f16" if hdr.kv_type == Qwen4KvType.F16 else "q8_0",
            "ple_index": hdr.ple_index,
            "hydrated_cache_hit": hydrated_entry is not None,
        },
    )


def _hydrate_chsp(
    model: Optional[Any],
    cache: List[Any],
    page: CascadeStatePage,
    *,
    pos_offset: int,
    dtype: Any,
    hydrated_entry: Optional[_HydratedMlxPage] = None,
    hydrated_cache_store: Optional[Tuple[MongrelKVPageCache, Any]] = None,
) -> MongrelKVHydrationResult:
    _require_mlx()
    if pos_offset != 0:
        raise MongrelKVCompatibilityError(
            "CHSP hybrid-state pages are full prefix snapshots and require pos_offset == 0"
        )
    if hydrated_entry is None and not page.tensors_decoded:
        raise MongrelKVValidationError(
            "Cannot hydrate metadata-only CHSP page without decoded tensors or raw_blob"
        )
    hdr = page.header
    n_pos = page.envelope.n_pos
    expected_entries = hdr.n_mamba + hdr.n_attn
    if len(cache) != expected_entries:
        raise MongrelKVCompatibilityError(
            f"CHSP expects {expected_entries} cache entries ({hdr.n_mamba} Mamba + {hdr.n_attn} Attn), got {len(cache)}"
        )

    pattern_slots: List[str] = []
    if hdr.layer_pattern:
        try:
            pat_str = hdr.layer_pattern.decode("ascii")
        except UnicodeDecodeError as exc:
            raise MongrelKVValidationError(
                "CHSP layer_pattern must be valid ASCII"
            ) from exc
        for ch in pat_str:
            if ch == "M":
                pattern_slots.append("M")
            elif ch in ("*", "A"):
                pattern_slots.append("*")
            elif ch in ("E", "-"):
                continue
            else:
                raise MongrelKVValidationError(
                    f"CHSP layer_pattern contains unsupported char {ch!r}"
                )
        if len(pattern_slots) != expected_entries:
            raise MongrelKVCompatibilityError(
                f"CHSP layer_pattern has {len(pattern_slots)} stateful layers != n_mamba+n_attn ({expected_entries})"
            )

    if model is not None:
        args = getattr(model, "args", None)
        if args is not None:
            for attr, exp in (
                ("mamba_num_heads", hdr.ssm_n_heads),
                ("mamba_head_dim", hdr.ssm_head_dim),
                ("ssm_state_size", hdr.ssm_state_size),
                ("conv_kernel", hdr.ssm_conv_kernel),
                ("n_groups", hdr.ssm_n_groups),
                ("num_key_value_heads", hdr.n_kv_heads),
            ):
                val = getattr(args, attr, None)
                if val is not None and int(val) != exp:
                    raise MongrelKVCompatibilityError(
                        f"CHSP {attr}={exp} mismatches model {val}"
                    )
            m_hd = getattr(args, "head_dim", None)
            if m_hd is None and getattr(args, "num_attention_heads", None):
                m_hd = int(args.hidden_size) // int(args.num_attention_heads)
            if m_hd is not None and int(m_hd) != hdr.head_dim:
                raise MongrelKVCompatibilityError(
                    f"CHSP head_dim={hdr.head_dim} mismatches model {m_hd}"
                )

    try:
        pos_contract_str = hdr.position_contract.decode("ascii")
    except UnicodeDecodeError as exc:
        raise MongrelKVValidationError(
            "CHSP position_contract must be valid ASCII"
        ) from exc

    staged_mamba: List[Tuple[int, Any, Any]] = []
    staged_attn: List[Tuple[int, Any, Any]] = []
    check_list_chsp: List[Any] = []
    bool_checks_chsp: List[Any] = []

    if (
        hydrated_entry is not None
        and hydrated_entry.chsp_mamba is not None
        and hydrated_entry.chsp_attn is not None
    ):
        for c_idx, conv_mx, ssm_mx in hydrated_entry.chsp_mamba:
            target = cache[c_idx]
            if not isinstance(target, ArraysCache) or len(target.cache) < 2:
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] ArraysCache requires size >= 2"
                )
            if not target.empty():
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] ArraysCache must be empty before hydration"
                )
            staged_mamba.append((c_idx, conv_mx, ssm_mx))
        for c_idx, k_mx, v_mx in hydrated_entry.chsp_attn:
            target = cache[c_idx]
            if not isinstance(target, KVCache) or isinstance(target, RotatingKVCache):
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] requires KVCache"
                )
            if not target.empty():
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] KVCache must be empty before hydration"
                )
            staged_attn.append((c_idx, k_mx, v_mx))
        last_hidden_mx = hydrated_entry.chsp_last_hidden
    else:
        mamba_idx = 0
        attn_idx = 0
        for c_idx, target in enumerate(cache):
            expected_slot = pattern_slots[c_idx] if pattern_slots else None
            if isinstance(target, ArraysCache):
                if expected_slot is not None and expected_slot != "M":
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] is ArraysCache but layer_pattern expects attention"
                    )
                if len(target.cache) < 2:
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] ArraysCache requires size >= 2"
                    )
                if not target.empty():
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] ArraysCache must be empty before hydration"
                    )
                if mamba_idx >= hdr.n_mamba:
                    raise MongrelKVCompatibilityError(
                        f"Model cache has more ArraysCache entries than CHSP n_mamba={hdr.n_mamba}"
                    )
                mlayer = page.mamba_layers[mamba_idx]
                conv_mx = _cast_mx_lazy(mlayer.conv_state[None, ...], dtype)
                if mlayer.raw_state_bytes is not None:
                    ssm_mx = _stage_recurrent_state_mx(
                        mlayer.raw_state_bytes,
                        (hdr.ssm_n_heads, hdr.ssm_head_dim, hdr.ssm_state_size),
                        page.recurrent_quant,
                        bool_checks=bool_checks_chsp,
                    )
                else:
                    assert mlayer.ssm_state is not None
                    ssm_mx = mx.array(mlayer.ssm_state[None, ...], dtype=mx.float32)
                staged_mamba.append((c_idx, conv_mx, ssm_mx))
                mamba_idx += 1
            elif isinstance(target, KVCache) and not isinstance(
                target, RotatingKVCache
            ):
                if expected_slot is not None and expected_slot != "*":
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] is KVCache but layer_pattern expects Mamba"
                    )
                if not target.empty():
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] KVCache must be empty before hydration"
                    )
                if attn_idx >= hdr.n_attn:
                    raise MongrelKVCompatibilityError(
                        f"Model cache has more KVCache entries than CHSP n_attn={hdr.n_attn}"
                    )
                alayer = page.attn_layers[attn_idx]
                kv_shape = (n_pos, hdr.n_kv_heads, hdr.head_dim)
                k_mx, k_chk = _stage_hybrid_kv_mx(
                    alayer.k_bytes,
                    hdr.kv_type,
                    kv_shape,
                    dtype,
                    bool_checks=bool_checks_chsp,
                )
                v_mx, v_chk = _stage_hybrid_kv_mx(
                    alayer.v_bytes,
                    hdr.kv_type,
                    kv_shape,
                    dtype,
                    bool_checks=bool_checks_chsp,
                )
                if k_chk:
                    check_list_chsp.append(k_mx)
                if v_chk:
                    check_list_chsp.append(v_mx)
                staged_attn.append((c_idx, k_mx, v_mx))
                attn_idx += 1
            else:
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] unsupported cache type {type(target).__name__}"
                )

        if mamba_idx != hdr.n_mamba or attn_idx != hdr.n_attn:
            raise MongrelKVCompatibilityError(
                f"CHSP slot count mismatch: hydrated ({mamba_idx} Mamba, {attn_idx} Attn), "
                f"expected ({hdr.n_mamba}, {hdr.n_attn})"
            )

        last_hidden_mx = mx.array(page.last_hidden, dtype=mx.float32)
        eval_list: List[Any] = [last_hidden_mx]
        for _, conv_mx, ssm_mx in staged_mamba:
            eval_list.extend((conv_mx, ssm_mx))
            check_list_chsp.append(conv_mx)
        for _, k_mx, v_mx in staged_attn:
            eval_list.extend((k_mx, v_mx))
        _eval_and_verify_finite_mx(
            eval_list, check_list_chsp, dtype, bool_checks=bool_checks_chsp
        )
        if hydrated_cache_store is not None:
            pcache, hkey = hydrated_cache_store
            entry = _HydratedMlxPage(
                format=f"chsp_v{page.envelope.version}",
                n_tokens=n_pos,
                memory_bytes=256 + _estimate_mlx_arrays_bytes(eval_list),
                chsp_mamba=tuple(staged_mamba),
                chsp_attn=tuple(staged_attn),
                chsp_last_hidden=last_hidden_mx,
                chsp_meta={
                    "recurrent_quant": page.recurrent_quant.label,
                    "kv_type": "f16" if hdr.kv_type == CascadeKvType.F16 else "q8_0",
                    "position_contract": pos_contract_str,
                },
            )
            pcache.hydrated_cache.put(hkey, entry, entry.memory_bytes)

    # Phase 2 transactional commit with per-entry try/except rollback (F2).
    saved_mamba = [
        (cache[c_idx], list(cache[c_idx].cache)) for c_idx, _, _ in staged_mamba
    ]
    saved_attn = [
        (
            cache[c_idx],
            cache[c_idx].keys,
            cache[c_idx].values,
            cache[c_idx].offset,
            getattr(cache[c_idx], "_idx", None),
        )
        for c_idx, _, _ in staged_attn
    ]
    try:
        for c_idx, conv_mx, ssm_mx in staged_mamba:
            cache[c_idx][0] = conv_mx
            cache[c_idx][1] = ssm_mx
        for c_idx, k_mx, v_mx in staged_attn:
            cache[c_idx].update_and_fetch(k_mx, v_mx)
    except Exception:
        _rollback_array_entries(saved_mamba)
        _rollback_kv_entries(saved_attn)
        raise

    return MongrelKVHydrationResult(
        format=f"chsp_v{page.envelope.version}",
        n_tokens=n_pos,
        pos_offset=0,
        populated_layers=tuple(c_idx for c_idx, _, _ in staged_attn),
        recurrent_layers=tuple(c_idx for c_idx, _, _ in staged_mamba),
        last_hidden=last_hidden_mx,
        extra_metadata={
            "recurrent_quant": page.recurrent_quant.label,
            "kv_type": "f16" if hdr.kv_type == CascadeKvType.F16 else "q8_0",
            "position_contract": pos_contract_str,
            "hydrated_cache_hit": hydrated_entry is not None,
        },
    )


def _resolve_captured_token_origin(
    page: Union[ParsedPage, LoadedMongrelKVPage],
    explicit_origin: Optional[int],
) -> int:
    manifest_origin: Optional[int] = None
    if isinstance(page, LoadedMongrelKVPage) and isinstance(page.manifest, dict):
        raw_orig = page.manifest.get("captured_token_origin")
        if raw_orig is not None:
            if (
                isinstance(raw_orig, bool)
                or not isinstance(raw_orig, int)
                or raw_orig < 0
            ):
                raise MongrelKVValidationError(
                    f"manifest.captured_token_origin must be integer >= 0, got {raw_orig!r}"
                )
            manifest_origin = raw_orig
    if explicit_origin is not None:
        if (
            isinstance(explicit_origin, bool)
            or not isinstance(explicit_origin, int)
            or explicit_origin < 0
        ):
            raise MongrelKVValidationError(
                f"captured_token_origin must be integer >= 0, got {explicit_origin!r}"
            )
        if manifest_origin is not None and manifest_origin != explicit_origin:
            raise MongrelKVCompatibilityError(
                f"Explicit captured_token_origin ({explicit_origin}) conflicts with manifest ({manifest_origin})"
            )
        return explicit_origin
    return manifest_origin if manifest_origin is not None else 0


def hydrate_prompt_cache(
    model: Optional[Any],
    cache: List[Any],
    page: Union[ParsedPage, LoadedMongrelKVPage],
    *,
    pos_offset: int = 0,
    captured_token_origin: Optional[int] = None,
    dtype: Optional[Any] = None,
    rope_dim: Optional[int] = None,
    rope_base: Optional[float] = None,
    rope_type: Optional[str] = None,
    ple_eos_token_id: Optional[int] = None,
    allow_partial_layer_type_mismatch: bool = False,
    _allow_verified_prefilled_swa: bool = False,
    page_cache: Optional[MongrelKVPageCache] = None,
    raw_blob: Optional[bytes] = None,
    raw_blob_loader: Optional[Callable[[], bytes]] = None,
    tenant_id: str = "",
    policy_digest: str = "",
    model_key: Any = None,
    strict_bolt_geometry: bool = False,
) -> MongrelKVHydrationResult:
    """Hydrate a validated `.mkkv`, `MHSP`, or `CHSP` page into native stock mlx_lm caches."""
    _require_mlx()
    resolved_dtype = _infer_model_dtype(model) if dtype is None else dtype
    origin = _resolve_captured_token_origin(page, captured_token_origin)
    inner = page.page if isinstance(page, LoadedMongrelKVPage) else page

    hydrated_entry: Optional[_HydratedMlxPage] = None
    hydrated_store: Optional[Tuple[MongrelKVPageCache, Any]] = None
    if page_cache is not None and isinstance(page, LoadedMongrelKVPage):
        delta_pos = pos_offset - origin
        rope_key = (
            (delta_pos, rope_dim, rope_base, rope_type)
            if isinstance(inner, MongrelKVPage)
            else None
        )
        m_id = (
            model_key
            if model_key is not None
            else (id(model) if model is not None else None)
        )
        hkey = (
            tenant_id,
            page.sha256,
            page.crc32,
            inner.magic,
            policy_digest,
            page_cache.hydrated_generation,
            m_id,
            str(resolved_dtype),
            rope_key,
            ple_eos_token_id if isinstance(inner, Qwen4StatePage) else None,
        )
        hydrated_entry = page_cache.hydrated_cache.get(hkey)
        if hydrated_entry is not None:
            page_cache.stats["hydrated_hits"] += 1
        else:
            page_cache.stats["hydrated_misses"] += 1
            hydrated_store = (page_cache, hkey)

    # On hydrated cache miss with metadata-only hybrid page, parse raw_blob lazily for MLX GPU dequant.
    if (
        hydrated_entry is None
        and isinstance(inner, (Qwen4StatePage, CascadeStatePage))
        and not inner.tensors_decoded
    ):
        blob_bytes = raw_blob
        if blob_bytes is None and raw_blob_loader is not None:
            blob_bytes = raw_blob_loader()
        if blob_bytes is not None:
            inner = parse_mongrelkv_page(
                blob_bytes,
                strict_bolt_geometry=strict_bolt_geometry,
                decode_tensors=True,
                decode_recurrent_states=False,
                validate_numeric=False,
            )

    if isinstance(inner, MongrelKVPage):
        return _hydrate_mkkv(
            model,
            cache,
            inner,
            pos_offset=pos_offset,
            captured_token_origin=origin,
            dtype=resolved_dtype,
            rope_dim=rope_dim,
            rope_base=rope_base,
            rope_type=rope_type,
            allow_partial_layer_type_mismatch=allow_partial_layer_type_mismatch,
            allow_verified_prefilled_swa=_allow_verified_prefilled_swa,
            hydrated_entry=hydrated_entry,
            hydrated_cache_store=hydrated_store,
        )
    if origin != 0:
        raise MongrelKVCompatibilityError(
            f"Hybrid state pages require captured_token_origin == 0, got {origin}"
        )
    if isinstance(inner, Qwen4StatePage):
        return _hydrate_mhsp(
            model,
            cache,
            inner,
            pos_offset=pos_offset,
            dtype=resolved_dtype,
            ple_eos_token_id=ple_eos_token_id,
            hydrated_entry=hydrated_entry,
            hydrated_cache_store=hydrated_store,
        )
    if isinstance(inner, CascadeStatePage):
        return _hydrate_chsp(
            model,
            cache,
            inner,
            pos_offset=pos_offset,
            dtype=resolved_dtype,
            hydrated_entry=hydrated_entry,
            hydrated_cache_store=hydrated_store,
        )
    raise MongrelKVValidationError(f"Unsupported page type {type(inner).__name__}")


def prepare_and_hydrate_prompt_cache(
    model: Any,
    prompt_tokens: Sequence[int],
    page: Union[ParsedPage, LoadedMongrelKVPage],
    *,
    pos_offset: int = 0,
    captured_token_origin: Optional[int] = None,
    max_kv_size: Optional[int] = None,
    input_embeddings: Optional[Any] = None,
    prefill_step_size: int = 2048,
    dtype: Optional[Any] = None,
    rope_dim: Optional[int] = None,
    rope_base: Optional[float] = None,
    rope_type: Optional[str] = None,
    ple_eos_token_id: Optional[int] = None,
    prompt_cache: Optional[List[Any]] = None,
    page_cache: Optional[MongrelKVPageCache] = None,
    raw_blob: Optional[bytes] = None,
    raw_blob_loader: Optional[Callable[[], bytes]] = None,
    tenant_id: str = "",
    policy_digest: str = "",
    model_key: Any = None,
    strict_bolt_geometry: bool = False,
) -> Tuple[List[Any], List[int], MongrelKVHydrationResult]:
    """Allocate (or reuse) a prompt cache, optionally prefill `prompt_tokens[:pos_offset]`, and hydrate."""
    _require_mlx()
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKVValidationError(
            f"pos_offset must be an integer >= 0, got {pos_offset!r}"
        )
    origin = _resolve_captured_token_origin(page, captured_token_origin)
    delta_pos = pos_offset - origin
    inner = page.page if isinstance(page, LoadedMongrelKVPage) else page
    tokens = [int(t) for t in prompt_tokens]
    if pos_offset > 0 or delta_pos != 0:
        if not isinstance(inner, MongrelKVPage):
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset or captured_token_origin is only supported for .mkkv pages"
            )
        if delta_pos != 0 and inner.has_local_layers:
            raise MongrelKVCompatibilityError(
                "Non-zero RoPE delta is unsupported for MKKV scopes containing local SWA layers"
            )
        if input_embeddings is not None:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset or RoPE delta is not supported with multimodal input_embeddings"
            )
    if pos_offset > 0 and len(tokens) <= pos_offset:
        raise MongrelKVValidationError(
            f"Prompt token length ({len(tokens)}) must exceed pos_offset ({pos_offset}) "
            "to leave at least 1 continuation token"
        )

    cache = (
        prompt_cache
        if prompt_cache is not None
        else make_prompt_cache(model, max_kv_size=max_kv_size)
    )
    existing_off = int(cache[0].offset) if (prompt_cache is not None and cache and hasattr(cache[0], "offset")) else 0
    if pos_offset > existing_off:
        step = max(1, int(prefill_step_size))
        prefix = tokens[existing_off:pos_offset]
        y = mx.array(prefix, dtype=mx.int32)
        for start in range(0, len(prefix), step):
            chunk = y[start : start + step]
            model(chunk[None], cache=cache)
            mx.eval([c.state for c in cache])
        continuation = tokens[pos_offset:]
    elif pos_offset > 0:
        continuation = tokens[pos_offset:]
    else:
        continuation = tokens

    hydration = hydrate_prompt_cache(
        model,
        cache,
        page,
        pos_offset=pos_offset,
        captured_token_origin=origin,
        dtype=dtype,
        rope_dim=rope_dim,
        rope_base=rope_base,
        rope_type=rope_type,
        ple_eos_token_id=ple_eos_token_id,
        _allow_verified_prefilled_swa=(pos_offset > 0 and prompt_cache is None),
        page_cache=page_cache,
        raw_blob=raw_blob,
        raw_blob_loader=raw_blob_loader,
        tenant_id=tenant_id,
        policy_digest=policy_digest,
        model_key=model_key,
        strict_bolt_geometry=strict_bolt_geometry,
    )
    return cache, continuation, hydration
