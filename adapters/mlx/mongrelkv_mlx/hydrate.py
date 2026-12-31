# SPDX-License-Identifier: MIT OR Apache-2.0

"""MLX native cache hydration consuming the canonical `mongrelkv` reference package."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    KVCache,
    RotatingKVCache,
    make_prompt_cache,
)
from mongrelkv import (
    MAX_HYBRID_PAGE_BYTES,
    MHSP_INDEXER_RING_ENTRIES,
    MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_MTP,
    MHSP_LAYER_TYPE_QSA,
    CascadeKvType,
    CascadeStatePage,
    KvQuantKind,
    LoadedMongrelKVPage,
    MongrelKVCompatibilityError,
    MongrelKVPage,
    MongrelKVValidationError,
    Qwen4KvType,
    Qwen4StatePage,
    decode_hybrid_kv_tensor,
    dequantize_mkkv_tensor,
    rebase_partial_rope_keys,
)

ParsedPage = Union[MongrelKVPage, Qwen4StatePage, CascadeStatePage]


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
    last_hidden: Optional[mx.array] = None
    last_h_nextn: Optional[mx.array] = None
    extra_metadata: Dict[str, Any] = field(default_factory=dict)


def _infer_model_dtype(model: Optional[Any]) -> mx.Dtype:
    """Infer activation/KV floating dtype from model embeddings or norm weights."""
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


def _cast_checked_mx(arr_f32: np.ndarray, dtype: mx.Dtype) -> mx.array:
    mx_arr = mx.array(arr_f32, dtype=mx.float32)
    if dtype != mx.float32:
        mx_arr = mx_arr.astype(dtype)
    if not bool(mx.all(mx.isfinite(mx_arr)).item()):
        raise MongrelKVValidationError(
            f"Casting MongrelKV tensor to {dtype} produced non-finite value"
        )
    return mx_arr


def _cast_mx_lazy(arr_f32: np.ndarray, dtype: mx.Dtype) -> mx.array:
    mx_arr = mx.array(arr_f32, dtype=mx.float32)
    if dtype != mx.float32:
        mx_arr = mx_arr.astype(dtype)
    return mx_arr


def _stage_bf16_wire_mx(
    raw_bytes: Union[bytes, memoryview],
    shape_thd: Tuple[int, int, int],
    dtype: mx.Dtype,
) -> Tuple[mx.array, bool]:
    expected_bytes = shape_thd[0] * shape_thd[1] * shape_thd[2] * 2
    if len(raw_bytes) != expected_bytes:
        raise MongrelKVValidationError(
            f"MKKV BF16 buffer length ({len(raw_bytes)}) != expected {expected_bytes}"
        )
    u16 = np.frombuffer(raw_bytes, dtype="<u2").reshape(shape_thd)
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


def _stage_hybrid_kv_mx(
    raw_bytes: Union[bytes, memoryview],
    kv_type: int,
    shape_thd: Tuple[int, int, int],
    dtype: mx.Dtype,
) -> Tuple[mx.array, bool]:
    if int(kv_type) == 0:
        expected_bytes = shape_thd[0] * shape_thd[1] * shape_thd[2] * 2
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
    arr_f32 = decode_hybrid_kv_tensor(raw_bytes, kv_type, shape_thd)
    return _cast_mx_lazy(np.transpose(arr_f32, (1, 0, 2))[None, ...], dtype), True


def _eval_and_verify_finite_mx(
    eval_arrays: Sequence[mx.array],
    check_arrays: Sequence[mx.array],
    dtype: mx.Dtype,
) -> None:
    if not eval_arrays and not check_arrays:
        return
    if check_arrays:
        all_ok = mx.all(mx.stack([mx.all(mx.isfinite(a)) for a in check_arrays]))
        mx.eval(*eval_arrays, all_ok)
        if not bool(all_ok.item()):
            raise MongrelKVValidationError(
                f"Casting MongrelKV tensor to {dtype} produced non-finite value"
            )
    else:
        mx.eval(*eval_arrays)


def _hydrate_mkkv(
    model: Optional[Any],
    cache: List[Any],
    page: MongrelKVPage,
    *,
    pos_offset: int,
    captured_token_origin: int,
    dtype: mx.Dtype,
    rope_dim: Optional[int],
    rope_base: Optional[float],
    rope_type: Optional[str],
    allow_partial_layer_type_mismatch: bool,
    allow_verified_prefilled_swa: bool,
) -> MongrelKVHydrationResult:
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
    staged: List[Tuple[int, mx.array, mx.array]] = []
    check_list: List[mx.array] = []
    populated_set = set()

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

        if target.offset != pos_offset:
            raise MongrelKVCompatibilityError(
                f"MKKV layer {lid} target cache offset ({target.offset}) != requested pos_offset ({pos_offset})"
            )

        shape_thd = (page.n_tokens, page.n_kv_heads, lv.head_dim)
        if (
            delta_pos == 0
            and lv.quant == KvQuantKind.BF16
            and lv.k_data is not None
        ):
            k_mx, k_needs_check = _stage_bf16_wire_mx(lv.k_data, shape_thd, dtype)
            if k_needs_check:
                check_list.append(k_mx)
        else:
            if lv.k is not None:
                k_np = lv.k
            elif lv.k_data is not None:
                k_np = dequantize_mkkv_tensor(
                    lv.k_data, lv.k_scales_f16, lv.quant, shape_thd
                )
            else:
                raise MongrelKVValidationError(
                    f"MKKV layer {lid} has neither decoded K tensor nor raw wire bytes"
                )
            if delta_pos != 0:
                if rope_dim is not None:
                    r_dim = int(rope_dim)
                    r_base = float(rope_base if rope_base is not None else 1_000_000.0)
                    r_type = str(rope_type if rope_type is not None else "proportional")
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

        # V is never RoPE-rebased, so BF16 wire bytes can always stage directly.
        if lv.quant == KvQuantKind.BF16 and lv.v_data is not None:
            v_mx, v_needs_check = _stage_bf16_wire_mx(lv.v_data, shape_thd, dtype)
            if v_needs_check:
                check_list.append(v_mx)
        else:
            if lv.v is not None:
                v_np = lv.v
            elif lv.v_data is not None:
                v_np = dequantize_mkkv_tensor(
                    lv.v_data, lv.v_scales_f16, lv.quant, shape_thd
                )
            else:
                raise MongrelKVValidationError(
                    f"MKKV layer {lid} has neither decoded V tensor nor raw wire bytes"
                )
            v_mx = _cast_mx_lazy(np.transpose(v_np, (1, 0, 2))[None, ...], dtype)
            check_list.append(v_mx)

        staged.append((lid, k_mx, v_mx))
        populated_set.add(lid)

    # Mandatory 100% KV-owning global full-attention layer coverage (spec/MKKV-v2.md §7).
    # Fails closed unconditionally even if allow_partial_layer_type_mismatch=True so engines
    # never silently zero upper global layers (e.g. L29..59 on Gemma 4 26B-A4B / 31B).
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

    # Guard against stale / prior-tenant SWA state in caller-supplied caches (spec/MKKV-v2.md §7).
    expired_swa_lids: List[int] = []
    for lid, c in enumerate(cache):
        if isinstance(c, RotatingKVCache) and lid not in populated_set:
            if allow_verified_prefilled_swa and pos_offset > 0:
                if c.offset != pos_offset:
                    raise MongrelKVCompatibilityError(
                        f"Untouched SWA layer {lid} cache offset ({c.offset}) != verified prefilled pos_offset ({pos_offset})"
                    )
                # When the injected page spans >= the full sliding window, pre-window [0, pos_offset)
                # tokens are completely expired and MUST be cleared rather than retained.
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
                (pos_offset + page.n_tokens)
                if lid in populated_set
                else (0 if lid in expired_swa_set else c.offset)
            )
            final_offsets_by_type.setdefault(kind, set()).add(final_off)
        for kind, offs in final_offsets_by_type.items():
            if len(offs) > 1:
                raise MongrelKVCompatibilityError(
                    f"Partial scope {page.scope!r} leaves {kind} layers at inconsistent offsets {sorted(offs)}"
                )

    # Phase 2 transactional commit: evaluate & verify finiteness of all staged tensors in ONE sync before mutating cache.
    if staged:
        staged_arrs = [arr for _, k_mx, v_mx in staged for arr in (k_mx, v_mx)]
        _eval_and_verify_finite_mx(staged_arrs, check_list, dtype)
    saved_states = [
        (
            lid,
            cache[lid].keys,
            cache[lid].values,
            cache[lid].offset,
            getattr(cache[lid], "_idx", None),
        )
        for lid, _, _ in staged
    ]
    saved_expired_swa = [
        (
            lid,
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
        for lid, old_k, old_v, old_off, old_idx in saved_states:
            cache[lid].keys = old_k
            cache[lid].values = old_v
            cache[lid].offset = old_off
            if old_idx is not None and hasattr(cache[lid], "_idx"):
                cache[lid]._idx = old_idx
        for lid, old_k, old_v, old_off, old_idx in saved_expired_swa:
            cache[lid].keys = old_k
            cache[lid].values = old_v
            cache[lid].offset = old_off
            if old_idx is not None and hasattr(cache[lid], "_idx"):
                cache[lid]._idx = old_idx
        raise

    untouched_swa = tuple(
        lid
        for lid, c in enumerate(cache)
        if isinstance(c, RotatingKVCache) and lid not in populated_set
    )
    return MongrelKVHydrationResult(
        format=f"mkkv_v{page.version}",
        n_tokens=page.n_tokens,
        pos_offset=pos_offset,
        populated_layers=tuple(lid for lid, _, _ in staged),
        untouched_swa_layers=untouched_swa,
        extra_metadata={
            "scope": page.scope,
            "is_mixed_v2": page.is_mixed_v2,
            "captured_token_origin": captured_token_origin,
            "delta_pos": delta_pos,
            "layer_quants": {lv.layer_id: lv.quant.label for lv in page.layers},
        },
    )


def _hydrate_mhsp(
    model: Optional[Any],
    cache: List[Any],
    page: Qwen4StatePage,
    *,
    pos_offset: int,
    dtype: mx.Dtype,
    ple_eos_token_id: Optional[int],
) -> MongrelKVHydrationResult:
    if pos_offset != 0:
        raise MongrelKVCompatibilityError(
            "MHSP hybrid-state pages are full prefix snapshots and require pos_offset == 0"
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
        Tuple[int, mx.array, mx.array, Optional[Tuple[mx.array, mx.array]]]
    ] = []
    staged_gdn: List[
        Tuple[int, mx.array, mx.array, Optional[mx.array], Optional[mx.array]]
    ] = []
    check_list_mhsp: List[mx.array] = []
    mtp_kv_present = False
    ple_hydrated = False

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
                    isinstance(target[0], KVCache) and isinstance(target[1], KVCache)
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
            k_mx, k_chk = _stage_hybrid_kv_mx(layer.k_bytes, hdr.kv_type, kv_shape, dtype)
            v_mx, v_chk = _stage_hybrid_kv_mx(layer.v_bytes, hdr.kv_type, kv_shape, dtype)
            if k_chk:
                check_list_mhsp.append(k_mx)
            if v_chk:
                check_list_mhsp.append(v_mx)

            idx_pair: Optional[Tuple[mx.array, mx.array]] = None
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
                    blk_v_buf[0, 0, stride - 1 : row.n_pool * stride : stride, :] = (
                        layer.indexer.pooled_keys[: row.n_pool]
                    )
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
                or layer.gdn.state is None
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} missing conv_state or recurrent state"
                )
            conv_mx = _cast_mx_lazy(layer.gdn.conv_state[None, ...], dtype)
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
    eval_list: List[mx.array] = [last_h_nextn_mx]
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
    _eval_and_verify_finite_mx(eval_list, check_list_mhsp, dtype)

    # Phase 2 transactional commit: snapshot all QSA/indexer/GDN/PLE cache slots & rollback on error.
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
        for c_obj, old_k, old_v, old_off, old_idx in saved_qsa:
            c_obj.keys = old_k
            c_obj.values = old_v
            c_obj.offset = old_off
            if old_idx is not None and hasattr(c_obj, "_idx"):
                c_obj._idx = old_idx
        for target, old_slots in saved_gdn:
            for slot_i, slot_v in enumerate(old_slots):
                target[slot_i] = slot_v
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
        },
    )


def _hydrate_chsp(
    model: Optional[Any],
    cache: List[Any],
    page: CascadeStatePage,
    *,
    pos_offset: int,
    dtype: mx.Dtype,
) -> MongrelKVHydrationResult:
    if pos_offset != 0:
        raise MongrelKVCompatibilityError(
            "CHSP hybrid-state pages are full prefix snapshots and require pos_offset == 0"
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

    mamba_idx = 0
    attn_idx = 0
    staged_mamba: List[Tuple[int, mx.array, mx.array]] = []
    staged_attn: List[Tuple[int, mx.array, mx.array]] = []
    check_list_chsp: List[mx.array] = []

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
            ssm_mx = mx.array(mlayer.ssm_state[None, ...], dtype=mx.float32)
            staged_mamba.append((c_idx, conv_mx, ssm_mx))
            mamba_idx += 1
        elif isinstance(target, KVCache) and not isinstance(target, RotatingKVCache):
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
            k_mx, k_chk = _stage_hybrid_kv_mx(alayer.k_bytes, hdr.kv_type, kv_shape, dtype)
            v_mx, v_chk = _stage_hybrid_kv_mx(alayer.v_bytes, hdr.kv_type, kv_shape, dtype)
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
    try:
        pos_contract_str = hdr.position_contract.decode("ascii")
    except UnicodeDecodeError as exc:
        raise MongrelKVValidationError(
            "CHSP position_contract must be valid ASCII"
        ) from exc
    eval_list: List[mx.array] = [last_hidden_mx]
    for _, conv_mx, ssm_mx in staged_mamba:
        eval_list.extend((conv_mx, ssm_mx))
        check_list_chsp.append(conv_mx)
    for _, k_mx, v_mx in staged_attn:
        eval_list.extend((k_mx, v_mx))
    _eval_and_verify_finite_mx(eval_list, check_list_chsp, dtype)

    # Phase 2 transactional commit: snapshot all Mamba & Attn slots & rollback on error.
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
        for target, old_slots in saved_mamba:
            for slot_i, slot_v in enumerate(old_slots):
                target[slot_i] = slot_v
        for c_obj, old_k, old_v, old_off, old_idx in saved_attn:
            c_obj.keys = old_k
            c_obj.values = old_v
            c_obj.offset = old_off
            if old_idx is not None and hasattr(c_obj, "_idx"):
                c_obj._idx = old_idx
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
    dtype: Optional[mx.Dtype] = None,
    rope_dim: Optional[int] = None,
    rope_base: Optional[float] = None,
    rope_type: Optional[str] = None,
    ple_eos_token_id: Optional[int] = None,
    allow_partial_layer_type_mismatch: bool = False,
    _allow_verified_prefilled_swa: bool = False,
) -> MongrelKVHydrationResult:
    """Hydrate a validated `.mkkv`, `MHSP`, or `CHSP` page into native stock mlx_lm caches."""
    resolved_dtype = _infer_model_dtype(model) if dtype is None else dtype
    origin = _resolve_captured_token_origin(page, captured_token_origin)
    inner = page.page if isinstance(page, LoadedMongrelKVPage) else page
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
        )
    if isinstance(inner, CascadeStatePage):
        return _hydrate_chsp(
            model,
            cache,
            inner,
            pos_offset=pos_offset,
            dtype=resolved_dtype,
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
    input_embeddings: Optional[mx.array] = None,
    prefill_step_size: int = 2048,
    dtype: Optional[mx.Dtype] = None,
    rope_dim: Optional[int] = None,
    rope_base: Optional[float] = None,
    rope_type: Optional[str] = None,
    ple_eos_token_id: Optional[int] = None,
) -> Tuple[List[Any], List[int], MongrelKVHydrationResult]:
    """Allocate a fresh cache, optionally prefill `prompt_tokens[:pos_offset]`, and hydrate."""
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

    cache = make_prompt_cache(model, max_kv_size=max_kv_size)
    if pos_offset > 0:
        step = max(1, int(prefill_step_size))
        prefix = tokens[:pos_offset]
        y = mx.array(prefix, dtype=mx.int32)
        for start in range(0, len(prefix), step):
            chunk = y[start : start + step]
            model(chunk[None], cache=cache)
            mx.eval([c.state for c in cache])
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
        _allow_verified_prefilled_swa=(pos_offset > 0),
    )
    return cache, continuation, hydration
