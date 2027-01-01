# SPDX-License-Identifier: MIT OR Apache-2.0

"""MongrelKV MKKV v1 (uniform) and v2 (mixed per-layer precision) binary codec."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from .security import (
    MAX_DECODED_BYTES,
    MAX_HEAD_DIM,
    MAX_MONGREL_KV_BLOB_BYTES,
    MongrelKVValidationError,
    _BLOB_LIMIT_OVERRIDE_HINT,
    _DECODED_LIMIT_OVERRIDE_HINT,
    _blob_limit_override_hint,
    _decoded_limit_override_hint,
    _format_ceiling_error,
    bf16_bytes_to_f32,
    f32_to_bf16_bytes,
    resolve_max_blob_bytes,
    resolve_max_decoded_bytes,
)

MKKV_MAGIC = b"MKKV"
MKKV_VERSION_V1 = 1
MKKV_VERSION_V2 = 2
MKKV_QUANT_MIXED_V2 = 0xFF
MKKV_HEADER_FMT = "<4sHBBHHIHH"
MKKV_HEADER_BYTES = struct.calcsize(MKKV_HEADER_FMT)  # 20
MKKV_V1_LAYER_DESC_FMT = "<HHBBIIII"
MKKV_V1_LAYER_DESC_BYTES = struct.calcsize(MKKV_V1_LAYER_DESC_FMT)  # 22
MKKV_V2_LAYER_DESC_FMT = "<HHBBBBIIII"
MKKV_V2_LAYER_DESC_BYTES = struct.calcsize(MKKV_V2_LAYER_DESC_FMT)  # 24
MKKV_MAX_GENERIC_LAYERS = 64

BOLT_KV_HEADS = 2
BOLT_LOCAL_HEAD_DIM = 256
BOLT_GLOBAL_HEAD_DIM = 512

GLOBAL_LAYERS = frozenset({5, 11, 17, 23, 29, 35, 41})

SCOPE_LAYERS: Dict[str, Tuple[int, ...]] = {
    "full_0_23": tuple(range(24)),
    "top_17_23": (17, 18, 19, 20, 21, 22, 23),
    "donor_22_23": (22, 23),
    "donor_23_only": (23,),
    "fa_5_11_17_23": (5, 11, 17, 23),
    "fa_plus_22": (5, 11, 17, 22, 23),
    "fa_plus_top17": (5, 11, 17, 18, 19, 20, 21, 22, 23),
    "top_11_23": tuple(range(11, 24)),
}

SCOPE_TO_WIRE_ID: Dict[str, int] = {
    "full_0_23": 0,
    "top_17_23": 1,
    "donor_22_23": 2,
    "donor_23_only": 3,
    "fa_5_11_17_23": 4,
    "fa_plus_22": 5,
    "fa_plus_top17": 6,
    "top_11_23": 7,
    "generic_global": 8,
    "generic_mla": 9,
}
WIRE_ID_TO_SCOPE: Dict[int, str] = {v: k for k, v in SCOPE_TO_WIRE_ID.items()}


class KvQuantKind(IntEnum):
    """MKKV tensor quantization kinds (v1 wire IDs are 0/1/2; v2 IDs are 1/2/3)."""

    BF16 = 0
    INT8_G32 = 1
    INT4_G32 = 2

    @classmethod
    def from_v1_u8(cls, value: int) -> "KvQuantKind":
        if value == 0:
            return cls.BF16
        if value == 1:
            return cls.INT8_G32
        if value == 2:
            return cls.INT4_G32
        raise MongrelKVValidationError(f"Unknown MKKV v1 quant_id {value}")

    @classmethod
    def from_v2_u8(cls, value: int) -> "KvQuantKind":
        if value == 1:
            return cls.BF16
        if value == 2:
            return cls.INT8_G32
        if value == 3:
            return cls.INT4_G32
        raise MongrelKVValidationError(
            f"Invalid MKKV v2 layer_quant_id {value} (expected 1=bf16, 2=int8_g32, 3=int4_g32)"
        )

    @classmethod
    def from_str(cls, raw: str) -> "KvQuantKind":
        norm = str(raw).strip().lower()
        if norm == "bf16":
            return cls.BF16
        if norm == "int8_g32":
            return cls.INT8_G32
        if norm == "int4_g32":
            return cls.INT4_G32
        raise MongrelKVValidationError(f"Unknown MKKV quantization kind {raw!r}")

    def as_v1_u8(self) -> int:
        return int(self.value)

    def as_v2_u8(self) -> int:
        return int(self.value) + 1

    @property
    def group_size(self) -> int:
        return 0 if self == KvQuantKind.BF16 else 32

    @property
    def label(self) -> str:
        if self == KvQuantKind.BF16:
            return "bf16"
        if self == KvQuantKind.INT8_G32:
            return "int8_g32"
        return "int4_g32"


def is_global_layer(layer_id: int) -> bool:
    """Return True for global full-attention layers in Bolt E4B (42L)."""
    return int(layer_id) in GLOBAL_LAYERS


def is_mla_scope(scope: str) -> bool:
    """Return True for K-only 1-plane MLA scopes (`generic_mla`, scope_id=9)."""
    return scope == "generic_mla"


def scope_has_local_layers(scope: str) -> bool:
    """Return True if the named MKKV scope contains any local SWA layer."""
    if scope in ("generic_global", "generic_mla"):
        return False
    if scope not in SCOPE_LAYERS:
        raise MongrelKVValidationError(f"Unknown MKKV scope {scope!r}")
    return any(not is_global_layer(lid) for lid in SCOPE_LAYERS[scope])


def _validate_generic_global_layer_keys(keys: Any, label: str) -> Tuple[int, ...]:
    raw_keys = list(keys)
    if not (1 <= len(raw_keys) <= MKKV_MAX_GENERIC_LAYERS):
        raise MongrelKVValidationError(
            f"{label} generic_global n_layers ({len(raw_keys)}) must be in 1..={MKKV_MAX_GENERIC_LAYERS}"
        )
    out: List[int] = []
    for k in raw_keys:
        if isinstance(k, bool) or not isinstance(k, int) or k < 0 or k > 0xFFFF:
            raise MongrelKVValidationError(
                f"{label} generic_global layer_id {k!r} must be an integer in 0..=65535"
            )
        out.append(k)
    sorted_keys = tuple(sorted(out))
    if len(set(sorted_keys)) != len(sorted_keys):
        raise MongrelKVValidationError(f"{label} generic_global contains duplicate layer_id")
    return sorted_keys


def _require_kv_quant(quant: Any) -> KvQuantKind:
    if not isinstance(quant, KvQuantKind):
        raise MongrelKVValidationError(f"Invalid MKKV quant kind {quant!r}")
    return quant


def _expected_mkkv_layer_lengths(
    quant: KvQuantKind, n_tokens: int, n_kv_heads: int, head_dim: int
) -> Tuple[int, int]:
    quant = _require_kv_quant(quant)
    if n_tokens <= 0 or n_kv_heads <= 0 or head_dim <= 0:
        raise MongrelKVValidationError(
            f"Invalid MKKV geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads} head_dim={head_dim}"
        )
    if head_dim > MAX_HEAD_DIM:
        raise MongrelKVValidationError(
            f"Invalid MKKV head_dim {head_dim} (must be in 1..={MAX_HEAD_DIM})"
        )
    n_el = n_tokens * n_kv_heads * head_dim
    if quant == KvQuantKind.BF16:
        return n_el * 2, 0
    if head_dim % 32 != 0:
        raise MongrelKVValidationError(
            f"MKKV {quant.label} head_dim ({head_dim}) must be a multiple of 32"
        )
    scales_len = (n_el // 32) * 2
    if quant == KvQuantKind.INT8_G32:
        return n_el, scales_len
    if quant == KvQuantKind.INT4_G32:
        if n_el % 2 != 0:
            raise MongrelKVValidationError("MKKV int4_g32 element count must be even")
        return n_el // 2, scales_len
    raise MongrelKVValidationError(f"Unsupported MKKV quant kind {quant!r}")


def quantize_mkkv_tensor(arr: np.ndarray, quant: KvQuantKind) -> Tuple[bytes, bytes]:
    """Pack a contiguous FP32 tensor into canonical MKKV `(data, scales_f16)` bytes."""
    quant = _require_kv_quant(quant)
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(f32)):
        raise MongrelKVValidationError(
            "MKKV quantization input contains non-finite value"
        )
    if quant == KvQuantKind.BF16:
        return f32_to_bf16_bytes(f32), b""
    flat = f32.reshape(-1)
    if flat.size % 32 != 0:
        raise MongrelKVValidationError(
            f"MKKV {quant.label} element count {flat.size} must be divisible by 32"
        )
    groups = flat.reshape(-1, 32)
    amax = np.max(np.abs(groups), axis=1)
    qmax = np.float32(127.0 if quant == KvQuantKind.INT8_G32 else 7.0)
    raw_scales = np.where(amax > 0.0, amax / qmax, np.float32(1.0)).astype(np.float32)
    scales_f16 = raw_scales.astype("<f2")
    scales_u16 = scales_f16.view("<u2")
    if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
        raise MongrelKVValidationError("MKKV quantization scale overflowed FP16")
    # Clamp underflowing scale on positive amax to smallest positive FP16 subnormal (0x0001)
    # so valid encoding never emits (s_bits == 0, q != 0).
    underflow = (amax > 0.0) & ((scales_u16 & np.uint16(0x7FFF)) == 0)
    scales_u16 = np.where(underflow, np.uint16(0x0001), scales_u16).astype("<u2")
    scales_f16 = scales_u16.view("<f2")
    eff_scales = scales_f16.astype(np.float32)[:, None]
    eff_scales = np.where(eff_scales > 0.0, eff_scales, np.float32(1.0))
    scaled = np.rint(groups / eff_scales)
    if quant == KvQuantKind.INT8_G32:
        q_i8 = np.clip(scaled, -127.0, 127.0).astype(np.int8)
        return q_i8.tobytes(), scales_f16.tobytes()
    if quant == KvQuantKind.INT4_G32:
        q_i8 = np.clip(scaled, -8.0, 7.0).astype(np.int8).reshape(-1)
        even = q_i8[0::2].astype(np.uint8) & np.uint8(0x0F)
        odd = q_i8[1::2].astype(np.uint8) & np.uint8(0x0F)
        packed = (even | (odd << np.uint8(4))).astype(np.uint8)
        return packed.tobytes(), scales_f16.tobytes()
    raise MongrelKVValidationError(f"Unsupported MKKV quant kind {quant!r}")


def validate_mkkv_tensor_bytes(
    data: Union[bytes, bytearray, memoryview],
    scales_f16: Union[bytes, bytearray, memoryview],
    quant: KvQuantKind,
    shape: Tuple[int, int, int],
) -> None:
    """Validate canonical MKKV wire bytes and numeric invariants without allocating FP32 arrays."""
    quant = _require_kv_quant(quant)
    if len(shape) != 3:
        raise MongrelKVValidationError(
            f"Expected 3D shape (n_tokens, n_kv_heads, head_dim), got {shape}"
        )
    exp_data_len, exp_scales_len = _expected_mkkv_layer_lengths(
        quant, shape[0], shape[1], shape[2]
    )
    if len(data) != exp_data_len or len(scales_f16) != exp_scales_len:
        raise MongrelKVValidationError(
            f"MKKV {quant.label} buffer length mismatch: got ({len(data)}, {len(scales_f16)}), "
            f"expected ({exp_data_len}, {exp_scales_len})"
        )
    if quant == KvQuantKind.BF16:
        u16 = np.frombuffer(data, dtype="<u2")
        if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
            raise MongrelKVValidationError("BF16 payload contains non-finite value")
        return
    scales_u16 = np.frombuffer(scales_f16, dtype="<u2")
    if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
        raise MongrelKVValidationError("MKKV scales contain non-finite FP16 value")
    if quant == KvQuantKind.INT8_G32:
        if np.any((scales_u16 & np.uint16(0x8000)) != 0):
            raise MongrelKVValidationError("MKKV int8_g32 contains negative FP16 scale")
        q_i8 = np.frombuffer(data, dtype=np.int8).reshape(-1, 32)
        if np.any(q_i8 == np.int8(-128)):
            raise MongrelKVValidationError(
                "MKKV int8_g32 contains non-canonical quantized value -128"
            )
        zero_scales = scales_u16 == 0
        if np.any(zero_scales) and np.any(q_i8[zero_scales] != 0):
            raise MongrelKVValidationError(
                "MKKV int8_g32 has zero scale with non-zero quantized element"
            )
    elif quant != KvQuantKind.INT4_G32:
        raise MongrelKVValidationError(f"Unsupported MKKV quant kind {quant!r}")


def dequantize_mkkv_tensor(
    data: Union[bytes, bytearray, memoryview],
    scales_f16: Union[bytes, bytearray, memoryview],
    quant: KvQuantKind,
    shape: Tuple[int, int, int],
) -> np.ndarray:
    """Dequantize canonical MKKV `(data, scales_f16)` bytes to finite FP32 `[T, H_kv, D]`."""
    quant = _require_kv_quant(quant)
    if len(shape) != 3:
        raise MongrelKVValidationError(
            f"Expected 3D shape (n_tokens, n_kv_heads, head_dim), got {shape}"
        )
    exp_data_len, exp_scales_len = _expected_mkkv_layer_lengths(
        quant, shape[0], shape[1], shape[2]
    )
    if len(data) != exp_data_len or len(scales_f16) != exp_scales_len:
        raise MongrelKVValidationError(
            f"MKKV {quant.label} buffer length mismatch: got ({len(data)}, {len(scales_f16)}), "
            f"expected ({exp_data_len}, {exp_scales_len})"
        )
    if quant == KvQuantKind.BF16:
        return bf16_bytes_to_f32(data, shape)
    scales_u16 = np.frombuffer(scales_f16, dtype="<u2")
    if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
        raise MongrelKVValidationError("MKKV scales contain non-finite FP16 value")
    if quant == KvQuantKind.INT8_G32:
        if np.any((scales_u16 & np.uint16(0x8000)) != 0):
            raise MongrelKVValidationError("MKKV int8_g32 contains negative FP16 scale")
        q_i8 = np.frombuffer(data, dtype=np.int8).reshape(-1, 32)
        if np.any(q_i8 == np.int8(-128)):
            raise MongrelKVValidationError(
                "MKKV int8_g32 contains non-canonical quantized value -128"
            )
        zero_scales = scales_u16 == 0
        if np.any(zero_scales) and np.any(q_i8[zero_scales] != 0):
            raise MongrelKVValidationError(
                "MKKV int8_g32 has zero scale with non-zero quantized element"
            )
        scales = scales_u16.view("<f2").astype(np.float32)
        out = (q_i8.astype(np.float32) * scales[:, None]).reshape(shape)
    elif quant == KvQuantKind.INT4_G32:
        scales = scales_u16.view("<f2").astype(np.float32)
        packed = np.frombuffer(data, dtype=np.uint8)
        lo = (packed & np.uint8(0x0F)).astype(np.int8)
        hi = ((packed >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8)
        lo = np.where(lo >= 8, lo - 16, lo)
        hi = np.where(hi >= 8, hi - 16, hi)
        n_el = shape[0] * shape[1] * shape[2]
        q = np.empty(n_el, dtype=np.float32)
        q[0::2] = lo.astype(np.float32)
        q[1::2] = hi.astype(np.float32)
        out = (q.reshape(-1, 32) * scales[:, None]).reshape(shape)
    else:
        raise MongrelKVValidationError(f"Unsupported MKKV quant kind {quant!r}")
    if not np.all(np.isfinite(out)):
        raise MongrelKVValidationError(
            f"MKKV {quant.label} dequantization produced non-finite value"
        )
    return out


@dataclass(frozen=True)
class MongrelKVLayer:
    """One MKKV layer (finite FP32 K/V arrays when `decode_tensors=True`, or raw wire views)."""

    layer_id: int
    head_dim: int
    is_global: bool
    quant: KvQuantKind
    k: Optional[np.ndarray]
    v: Optional[np.ndarray]
    k_data: Optional[Union[bytes, memoryview]] = None
    v_data: Optional[Union[bytes, memoryview]] = None
    k_scales_f16: Optional[Union[bytes, memoryview]] = None
    v_scales_f16: Optional[Union[bytes, memoryview]] = None

    def dequantize(
        self, n_tokens: int, n_kv_heads: int
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Materialize finite FP32 `(k, v)` arrays (`v` is `None` for K-only MLA layers)."""
        if self.k is not None:
            return self.k, self.v
        if self.k_data is None:
            raise MongrelKVValidationError(
                f"MKKV layer {self.layer_id} has neither decoded tensors nor raw wire bytes"
            )
        shape = (n_tokens, n_kv_heads, self.head_dim)
        ks = self.k_scales_f16 if self.k_scales_f16 is not None else b""
        k_arr = dequantize_mkkv_tensor(self.k_data, ks, self.quant, shape)
        if self.v_data is None or len(self.v_data) == 0:
            if self.v_scales_f16 is not None and len(self.v_scales_f16) != 0:
                raise MongrelKVValidationError(
                    f"MKKV layer {self.layer_id} K-only MLA has non-empty v_scales_f16"
                )
            return k_arr, None
        vs = self.v_scales_f16 if self.v_scales_f16 is not None else b""
        return k_arr, dequantize_mkkv_tensor(self.v_data, vs, self.quant, shape)


@dataclass(frozen=True)
class MongrelKVPage:
    """Decoded and validated MKKV v1 or v2 binary page."""

    version: int
    is_mixed_v2: bool
    scope: str
    page_quant: KvQuantKind
    group_size: int
    n_kv_heads: int
    n_tokens: int
    layers: Tuple[MongrelKVLayer, ...]

    @property
    def magic(self) -> bytes:
        return MKKV_MAGIC

    @property
    def is_mla(self) -> bool:
        return self.scope == "generic_mla"

    @property
    def layer_ids(self) -> Tuple[int, ...]:
        return tuple(layer.layer_id for layer in self.layers)

    @property
    def has_local_layers(self) -> bool:
        return any(not layer.is_global for layer in self.layers)

    @property
    def has_decoded_tensors(self) -> bool:
        if self.is_mla:
            return all(layer.k is not None and layer.v is None for layer in self.layers)
        return all(
            layer.k is not None and layer.v is not None for layer in self.layers
        )

    def validate_numeric(self) -> None:
        """Validate canonical wire finiteness/Int8Group32 invariants across all layers."""
        for layer in self.layers:
            shape = (self.n_tokens, self.n_kv_heads, layer.head_dim)
            if self.is_mla:
                if layer.k is not None:
                    if layer.v is not None:
                        raise MongrelKVValidationError(
                            f"MKKV MLA layer {layer.layer_id} must have v=None"
                        )
                    if not np.all(np.isfinite(layer.k)):
                        raise MongrelKVValidationError(
                            f"MKKV MLA layer {layer.layer_id} decoded K contains non-finite value"
                        )
                elif layer.k_data is not None:
                    if (layer.v_data is not None and len(layer.v_data) != 0) or (
                        layer.v_scales_f16 is not None and len(layer.v_scales_f16) != 0
                    ):
                        raise MongrelKVValidationError(
                            f"MKKV MLA layer {layer.layer_id} must have empty V wire bytes"
                        )
                    ks = layer.k_scales_f16 if layer.k_scales_f16 is not None else b""
                    validate_mkkv_tensor_bytes(layer.k_data, ks, layer.quant, shape)
                else:
                    raise MongrelKVValidationError(
                        f"MKKV MLA layer {layer.layer_id} has neither decoded K nor raw wire bytes"
                    )
            elif layer.k is not None and layer.v is not None:
                if not np.all(np.isfinite(layer.k)) or not np.all(np.isfinite(layer.v)):
                    raise MongrelKVValidationError(
                        f"MKKV layer {layer.layer_id} decoded K/V contains non-finite value"
                    )
            elif layer.k_data is not None and layer.v_data is not None:
                ks = layer.k_scales_f16 if layer.k_scales_f16 is not None else b""
                vs = layer.v_scales_f16 if layer.v_scales_f16 is not None else b""
                validate_mkkv_tensor_bytes(layer.k_data, ks, layer.quant, shape)
                validate_mkkv_tensor_bytes(layer.v_data, vs, layer.quant, shape)
            else:
                raise MongrelKVValidationError(
                    f"MKKV layer {layer.layer_id} has neither decoded tensors nor raw wire bytes"
                )


def encode_mkkv_v1(
    *,
    scope: str,
    quant: Union[KvQuantKind, str],
    n_tokens: int,
    layers_kv: Mapping[int, Tuple[np.ndarray, Optional[np.ndarray]]],
    n_kv_heads: int = BOLT_KV_HEADS,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> bytes:
    """Encode layer KV tensors `{layer_id: (k, v)}` (or `(k, None)` for `generic_mla`) into canonical MKKV v1 bytes."""
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    if scope not in SCOPE_TO_WIRE_ID:
        raise MongrelKVValidationError(f"Unknown MKKV scope {scope!r}")
    is_mla = scope == "generic_mla"
    is_generic_global = scope in ("generic_global", "generic_mla")
    planes = 1 if is_mla else 2
    if is_generic_global and strict_bolt_geometry:
        raise MongrelKVValidationError(
            f"MKKV scope {scope!r} (scope_id={SCOPE_TO_WIRE_ID[scope]}) is rejected under strict_bolt_geometry=True"
        )
    qkind = quant if isinstance(quant, KvQuantKind) else KvQuantKind.from_str(quant)
    if n_tokens <= 0 or n_kv_heads <= 0:
        raise MongrelKVValidationError("MKKV n_tokens and n_kv_heads must be >= 1")
    if strict_bolt_geometry and n_kv_heads != BOLT_KV_HEADS:
        raise MongrelKVValidationError(
            f"Bolt E4B requires n_kv_heads={BOLT_KV_HEADS}, got {n_kv_heads}"
        )
    if is_generic_global:
        exp_layers = _validate_generic_global_layer_keys(layers_kv.keys(), "MKKV v1")
    else:
        exp_layers = SCOPE_LAYERS[scope]
        extra = sorted(set(layers_kv.keys()) - set(exp_layers))
        if extra:
            raise MongrelKVValidationError(
                f"MKKV v1 encode received layers outside scope {scope!r}: {extra}"
            )

    # Pass 1: validate ALL layers' geometry and aggregate wire/FP32 budgets BEFORE quantizing or allocating.
    prepared: List[Tuple[int, int, bool, np.ndarray, Optional[np.ndarray]]] = []
    total_decoded_bytes = 0
    total_wire_bytes = MKKV_HEADER_BYTES
    for lid in exp_layers:
        if lid not in layers_kv:
            raise MongrelKVValidationError(f"Missing layer {lid} for scope {scope!r}")
        k_arr, v_arr = layers_kv[lid]
        k_f32 = np.ascontiguousarray(k_arr, dtype=np.float32)
        if is_mla:
            if v_arr is not None:
                raise MongrelKVValidationError(
                    f"MKKV v1 generic_mla layer {lid} requires v=None (K-only MLA)"
                )
            v_f32: Optional[np.ndarray] = None
            if k_f32.ndim != 3:
                raise MongrelKVValidationError(
                    f"Layer {lid} K must be 3D [n_tokens, n_kv_heads, head_dim], got {k_f32.shape}"
                )
        else:
            if v_arr is None:
                raise MongrelKVValidationError(
                    f"MKKV v1 non-MLA layer {lid} requires non-None V tensor"
                )
            v_f32 = np.ascontiguousarray(v_arr, dtype=np.float32)
            if k_f32.ndim != 3 or k_f32.shape != v_f32.shape:
                raise MongrelKVValidationError(
                    f"Layer {lid} K/V shape mismatch: {k_f32.shape} vs {v_f32.shape}"
                )
        if k_f32.shape[0] != n_tokens or k_f32.shape[1] != n_kv_heads:
            raise MongrelKVValidationError(
                f"Layer {lid} shape {k_f32.shape} mismatches ({n_tokens}, {n_kv_heads}, D)"
            )
        hd = int(k_f32.shape[2])
        is_glob = True if is_generic_global else is_global_layer(lid)
        if strict_bolt_geometry:
            exp_hd = BOLT_GLOBAL_HEAD_DIM if is_glob else BOLT_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise MongrelKVValidationError(
                    f"Bolt E4B layer {lid} head_dim {hd} != expected {exp_hd}"
                )
        dlen, slen = _expected_mkkv_layer_lengths(qkind, n_tokens, n_kv_heads, hd)
        total_decoded_bytes += n_tokens * n_kv_heads * hd * planes * 4
        total_wire_bytes += MKKV_V1_LAYER_DESC_BYTES + planes * dlen + planes * slen
        prepared.append((lid, hd, is_glob, k_f32, v_f32))
    if total_decoded_bytes > eff_max_decoded:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV v1 decoded FP32 size {total_decoded_bytes} exceeds {eff_max_decoded} bytes",
                _decoded_limit_override_hint(total_decoded_bytes),
            )
        )
    if total_wire_bytes > eff_max_blob:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV v1 blob size {total_wire_bytes} exceeds {eff_max_blob} bytes",
                _blob_limit_override_hint(total_wire_bytes),
            )
        )

    out = bytearray()
    out.extend(
        struct.pack(
            MKKV_HEADER_FMT,
            MKKV_MAGIC,
            MKKV_VERSION_V1,
            SCOPE_TO_WIRE_ID[scope],
            qkind.as_v1_u8(),
            qkind.group_size,
            n_kv_heads,
            n_tokens,
            len(exp_layers),
            0,
        )
    )
    for lid, hd, is_glob, k_f32, v_f32 in prepared:
        k_data, k_scales = quantize_mkkv_tensor(k_f32, qkind)
        if is_mla:
            v_data, v_scales = b"", b""
        else:
            assert v_f32 is not None
            v_data, v_scales = quantize_mkkv_tensor(v_f32, qkind)
        out.extend(
            struct.pack(
                MKKV_V1_LAYER_DESC_FMT,
                lid,
                hd,
                1 if is_glob else 0,
                0,
                len(k_data),
                len(v_data),
                len(k_scales),
                len(v_scales),
            )
        )
        out.extend(k_data)
        out.extend(v_data)
        out.extend(k_scales)
        out.extend(v_scales)
    return bytes(out)


def encode_mkkv_v2(
    *,
    scope: str,
    n_tokens: int,
    layers_kv: Mapping[int, Tuple[np.ndarray, Optional[np.ndarray]]],
    layer_quants: Mapping[int, Union[KvQuantKind, str]],
    n_kv_heads: int = BOLT_KV_HEADS,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> bytes:
    """Encode mixed per-layer precision KV tensors (or `(k, None)` for `generic_mla`) into canonical MKKV v2 bytes."""
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    if scope not in SCOPE_TO_WIRE_ID:
        raise MongrelKVValidationError(f"Unknown MKKV scope {scope!r}")
    is_mla = scope == "generic_mla"
    is_generic_global = scope in ("generic_global", "generic_mla")
    planes = 1 if is_mla else 2
    if is_generic_global and strict_bolt_geometry:
        raise MongrelKVValidationError(
            f"MKKV scope {scope!r} (scope_id={SCOPE_TO_WIRE_ID[scope]}) is rejected under strict_bolt_geometry=True"
        )
    if n_tokens <= 0 or n_kv_heads <= 0:
        raise MongrelKVValidationError("MKKV v2 n_tokens and n_kv_heads must be >= 1")
    if strict_bolt_geometry and n_kv_heads != BOLT_KV_HEADS:
        raise MongrelKVValidationError(
            f"Bolt E4B requires n_kv_heads={BOLT_KV_HEADS}, got {n_kv_heads}"
        )
    if is_generic_global:
        exp_layers = _validate_generic_global_layer_keys(layers_kv.keys(), "MKKV v2")
        exp_set = set(exp_layers)
        if set(layer_quants.keys()) != exp_set:
            raise MongrelKVValidationError(
                "MKKV v2 generic_global/mla layer_quants keys must match layers_kv keys exactly"
            )
    else:
        exp_layers = SCOPE_LAYERS[scope]
        exp_set = set(exp_layers)
        extra_q = sorted(set(layer_quants.keys()) - exp_set)
        extra_kv = sorted(set(layers_kv.keys()) - exp_set)
        if extra_q or extra_kv:
            raise MongrelKVValidationError(
                f"MKKV v2 layers outside scope {scope!r}: quants={extra_q}, kv={extra_kv}"
            )

    # Pass 1: validate ALL layers' geometry and aggregate wire/FP32 budgets BEFORE quantizing or allocating.
    prepared: List[Tuple[int, int, KvQuantKind, np.ndarray, Optional[np.ndarray]]] = []
    total_decoded_bytes = 0
    total_wire_bytes = MKKV_HEADER_BYTES
    for lid in exp_layers:
        if lid not in layers_kv or lid not in layer_quants:
            raise MongrelKVValidationError(
                f"Missing KV tensors or quant kind for layer {lid} in scope {scope!r}"
            )
        raw_q = layer_quants[lid]
        lq = raw_q if isinstance(raw_q, KvQuantKind) else KvQuantKind.from_str(raw_q)
        k_arr, v_arr = layers_kv[lid]
        k_f32 = np.ascontiguousarray(k_arr, dtype=np.float32)
        if is_mla:
            if v_arr is not None:
                raise MongrelKVValidationError(
                    f"MKKV v2 generic_mla layer {lid} requires v=None (K-only MLA)"
                )
            v_f32: Optional[np.ndarray] = None
            if k_f32.ndim != 3:
                raise MongrelKVValidationError(
                    f"Layer {lid} K must be 3D [n_tokens, n_kv_heads, head_dim], got {k_f32.shape}"
                )
        else:
            if v_arr is None:
                raise MongrelKVValidationError(
                    f"MKKV v2 non-MLA layer {lid} requires non-None V tensor"
                )
            v_f32 = np.ascontiguousarray(v_arr, dtype=np.float32)
            if k_f32.ndim != 3 or k_f32.shape != v_f32.shape:
                raise MongrelKVValidationError(
                    f"Layer {lid} K/V shape mismatch: {k_f32.shape} vs {v_f32.shape}"
                )
        if k_f32.shape[0] != n_tokens or k_f32.shape[1] != n_kv_heads:
            raise MongrelKVValidationError(
                f"Layer {lid} shape {k_f32.shape} mismatches ({n_tokens}, {n_kv_heads}, D)"
            )
        hd = int(k_f32.shape[2])
        is_glob = True if is_generic_global else is_global_layer(lid)
        if strict_bolt_geometry:
            exp_hd = BOLT_GLOBAL_HEAD_DIM if is_glob else BOLT_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise MongrelKVValidationError(
                    f"Bolt E4B layer {lid} head_dim {hd} != expected {exp_hd}"
                )
        dlen, slen = _expected_mkkv_layer_lengths(lq, n_tokens, n_kv_heads, hd)
        total_decoded_bytes += n_tokens * n_kv_heads * hd * planes * 4
        total_wire_bytes += MKKV_V2_LAYER_DESC_BYTES + planes * dlen + planes * slen
        prepared.append((lid, hd, lq, k_f32, v_f32))
    if total_decoded_bytes > eff_max_decoded:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV v2 decoded FP32 size {total_decoded_bytes} exceeds {eff_max_decoded} bytes",
                _decoded_limit_override_hint(total_decoded_bytes),
            )
        )
    if total_wire_bytes > eff_max_blob:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV v2 blob size {total_wire_bytes} exceeds {eff_max_blob} bytes",
                _blob_limit_override_hint(total_wire_bytes),
            )
        )

    out = bytearray()
    out.extend(
        struct.pack(
            MKKV_HEADER_FMT,
            MKKV_MAGIC,
            MKKV_VERSION_V2,
            SCOPE_TO_WIRE_ID[scope],
            MKKV_QUANT_MIXED_V2,
            0,
            n_kv_heads,
            n_tokens,
            len(exp_layers),
            0,
        )
    )
    for lid, hd, lq, k_f32, v_f32 in prepared:
        k_data, k_scales = quantize_mkkv_tensor(k_f32, lq)
        if is_mla:
            v_data, v_scales = b"", b""
        else:
            assert v_f32 is not None
            v_data, v_scales = quantize_mkkv_tensor(v_f32, lq)
        out.extend(
            struct.pack(
                MKKV_V2_LAYER_DESC_FMT,
                lid,
                hd,
                lq.as_v2_u8(),
                lq.group_size,
                0,
                0,
                len(k_data),
                len(v_data),
                len(k_scales),
                len(v_scales),
            )
        )
        out.extend(k_data)
        out.extend(v_data)
        out.extend(k_scales)
        out.extend(v_scales)
    return bytes(out)


def parse_mkkv(
    blob: Union[bytes, bytearray, memoryview],
    *,
    strict_bolt_geometry: bool = False,
    decode_tensors: bool = True,
    validate_numeric: bool = True,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> MongrelKVPage:
    """Strictly parse (and optionally dequantize) an MKKV v1 or v2 binary page (fail closed).

    When `decode_tensors=False`, all header, descriptor, and decompression-bomb
    invariants are strictly validated fail-closed while exposing layer K/V payloads
    as zero-copy `memoryview` slices (`k_data`, `v_data`, `k_scales_f16`,
    `v_scales_f16`) without allocating FP32 NumPy arrays. When `validate_numeric=True`
    (the default), wire finiteness and canonical `Int8Group32` invariants are also
    validated; pass `validate_numeric=False` (with `decode_tensors=False`) only for
    metadata-only inspection or already-validated immutable cache paths.
    """
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MongrelKVValidationError("MKKV payload must be bytes")
    if isinstance(blob, bytes):
        mv = memoryview(blob)
    elif isinstance(blob, memoryview) and blob.readonly:
        mv = blob.cast("B") if (blob.format != "B" or blob.ndim != 1) else blob
    else:
        mv = memoryview(bytes(blob))
    data = mv
    if len(data) > eff_max_blob:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV blob length {len(data)} exceeds {eff_max_blob} bytes",
                _blob_limit_override_hint(len(data)),
            )
        )
    if len(data) < MKKV_HEADER_BYTES:
        raise MongrelKVValidationError(
            f"MKKV blob truncated: {len(data)} < {MKKV_HEADER_BYTES}-byte header"
        )
    (
        magic,
        version,
        scope_id,
        quant_byte,
        group_size,
        n_kv_heads,
        n_tokens,
        n_layers,
        flags,
    ) = struct.unpack_from(MKKV_HEADER_FMT, data, 0)
    if magic != MKKV_MAGIC:
        raise MongrelKVValidationError(
            f"MKKV magic mismatch: got {magic!r}, expected {MKKV_MAGIC!r}"
        )
    if flags != 0:
        raise MongrelKVValidationError(f"Unsupported non-zero MKKV flags 0x{flags:04x}")
    if scope_id not in WIRE_ID_TO_SCOPE:
        raise MongrelKVValidationError(f"Unknown MKKV scope_id {scope_id}")
    scope = WIRE_ID_TO_SCOPE[scope_id]
    is_mla = scope == "generic_mla"
    is_generic_global = scope in ("generic_global", "generic_mla")
    planes = 1 if is_mla else 2
    if is_generic_global:
        if strict_bolt_geometry:
            raise MongrelKVValidationError(
                f"MKKV scope {scope!r} (scope_id={scope_id}) is rejected under strict_bolt_geometry=True"
            )
        if not (1 <= n_layers <= MKKV_MAX_GENERIC_LAYERS):
            raise MongrelKVValidationError(
                f"MKKV {scope} n_layers ({n_layers}) must be in 1..={MKKV_MAX_GENERIC_LAYERS}"
            )
        exp_layers: Optional[Tuple[int, ...]] = None
    else:
        exp_layers = SCOPE_LAYERS[scope]
        if n_layers != len(exp_layers):
            raise MongrelKVValidationError(
                f"MKKV n_layers ({n_layers}) != expected {len(exp_layers)} for scope {scope!r}"
            )
    if n_tokens == 0 or n_kv_heads == 0:
        raise MongrelKVValidationError(
            f"MKKV invalid geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads}"
        )
    if strict_bolt_geometry and n_kv_heads != BOLT_KV_HEADS:
        raise MongrelKVValidationError(
            f"MKKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({BOLT_KV_HEADS})"
        )

    if version == MKKV_VERSION_V1:
        is_mixed_v2 = False
        page_quant = KvQuantKind.from_v1_u8(quant_byte)
        if group_size != page_quant.group_size:
            raise MongrelKVValidationError(
                f"MKKV v1 group_size ({group_size}) != expected {page_quant.group_size}"
            )
        desc_size = MKKV_V1_LAYER_DESC_BYTES
    elif version == MKKV_VERSION_V2:
        is_mixed_v2 = True
        page_quant = KvQuantKind.BF16
        if quant_byte != MKKV_QUANT_MIXED_V2:
            raise MongrelKVValidationError(
                f"MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0xFF"
            )
        if group_size != 0:
            raise MongrelKVValidationError(
                f"MKKV v2 header group_size ({group_size}) must be 0"
            )
        desc_size = MKKV_V2_LAYER_DESC_BYTES
    else:
        raise MongrelKVValidationError(
            f"Unsupported MKKV version {version} (expected 1 or 2)"
        )

    pos = MKKV_HEADER_BYTES
    specs = []
    total_decoded_bytes = 0
    prev_lid: Optional[int] = None
    for idx in range(n_layers):
        if pos + desc_size > len(data):
            raise MongrelKVValidationError(
                f"MKKV truncated layer descriptor at index {idx}"
            )
        if not is_mixed_v2:
            lid, hd, is_glob_b, res, k_len, v_len, ks_len, vs_len = struct.unpack_from(
                MKKV_V1_LAYER_DESC_FMT, data, pos
            )
            if is_glob_b > 1:
                raise MongrelKVValidationError(
                    f"MKKV v1 invalid is_global byte {is_glob_b}"
                )
            if res != 0:
                raise MongrelKVValidationError(
                    f"MKKV v1 layer {lid} non-zero reserved byte 0x{res:02x}"
                )
            lq = page_quant
        else:
            lid, hd, lq_byte, lgs, res0, res1, k_len, v_len, ks_len, vs_len = (
                struct.unpack_from(MKKV_V2_LAYER_DESC_FMT, data, pos)
            )
            is_glob_b = 1
            lq = KvQuantKind.from_v2_u8(lq_byte)
            if lgs != lq.group_size:
                raise MongrelKVValidationError(
                    f"MKKV v2 layer {lid} layer_group_size ({lgs}) != expected {lq.group_size}"
                )
            if res0 != 0 or res1 != 0:
                raise MongrelKVValidationError(
                    f"MKKV v2 layer {lid} non-zero reserved bytes ({res0}, {res1})"
                )
        pos += desc_size

        if is_generic_global:
            if prev_lid is not None and lid <= prev_lid:
                raise MongrelKVValidationError(
                    f"MKKV generic_global layer[{idx}] id ({lid}) must be strictly greater than previous ({prev_lid})"
                )
            prev_lid = lid
            exp_glob = True
        else:
            assert exp_layers is not None
            exp_lid = exp_layers[idx]
            if lid != exp_lid:
                raise MongrelKVValidationError(
                    f"MKKV layer[{idx}] id ({lid}) != expected {exp_lid} for scope {scope!r}"
                )
            exp_glob = is_global_layer(exp_lid)
        if not is_mixed_v2 and (is_glob_b == 1) != exp_glob:
            raise MongrelKVValidationError(
                f"MKKV v1 layer {lid} is_global={is_glob_b == 1} != expected {exp_glob}"
            )
        if strict_bolt_geometry:
            exp_hd = BOLT_GLOBAL_HEAD_DIM if exp_glob else BOLT_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise MongrelKVValidationError(
                    f"MKKV layer {lid} head_dim ({hd}) != expected Bolt E4B {exp_hd}"
                )
        exp_data_len, exp_scales_len = _expected_mkkv_layer_lengths(
            lq, n_tokens, n_kv_heads, hd
        )
        exp_v_data_len = 0 if is_mla else exp_data_len
        exp_v_scales_len = 0 if is_mla else exp_scales_len
        if k_len != exp_data_len or v_len != exp_v_data_len:
            raise MongrelKVValidationError(
                f"MKKV layer {lid} k/v byte lengths ({k_len}/{v_len}) != expected {exp_data_len}/{exp_v_data_len}"
            )
        if ks_len != exp_scales_len or vs_len != exp_v_scales_len:
            raise MongrelKVValidationError(
                f"MKKV layer {lid} scale byte lengths ({ks_len}/{vs_len}) != expected {exp_scales_len}/{exp_v_scales_len}"
            )
        need = k_len + v_len + ks_len + vs_len
        if pos + need > len(data):
            raise MongrelKVValidationError(
                f"MKKV layer {lid} truncated payload: need {need} bytes at offset {pos}"
            )
        layer_decoded = n_tokens * n_kv_heads * hd * planes * 4
        total_decoded_bytes += layer_decoded
        k_start = pos
        v_start = k_start + k_len
        ks_start = v_start + v_len
        vs_start = ks_start + ks_len
        pos = vs_start + vs_len
        specs.append(
            (
                lid,
                hd,
                exp_glob,
                lq,
                k_start,
                k_len,
                v_start,
                v_len,
                ks_start,
                ks_len,
                vs_start,
                vs_len,
            )
        )

    if pos != len(data):
        raise MongrelKVValidationError(
            f"MKKV trailing bytes after payload: {len(data) - pos} unexpected byte(s)"
        )
    if total_decoded_bytes > eff_max_decoded:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV decoded FP32 size {total_decoded_bytes} exceeds {eff_max_decoded} bytes",
                _decoded_limit_override_hint(total_decoded_bytes),
            )
        )

    mv = memoryview(data)
    layers: List[MongrelKVLayer] = []
    for lid, hd, is_glob, lq, ks, kl, vs, vl, kss, ksl, vss, vsl in specs:
        shape = (n_tokens, n_kv_heads, hd)
        k_view = mv[ks : ks + kl]
        v_view = mv[vs : vs + vl]
        ks_view = mv[kss : kss + ksl]
        vs_view = mv[vss : vss + vsl]
        if decode_tensors:
            k_f32 = dequantize_mkkv_tensor(k_view, ks_view, lq, shape)
            v_f32 = None if is_mla else dequantize_mkkv_tensor(v_view, vs_view, lq, shape)
            layers.append(
                MongrelKVLayer(
                    layer_id=lid,
                    head_dim=hd,
                    is_global=is_glob,
                    quant=lq,
                    k=k_f32,
                    v=v_f32,
                )
            )
        else:
            if validate_numeric:
                validate_mkkv_tensor_bytes(k_view, ks_view, lq, shape)
                if not is_mla:
                    validate_mkkv_tensor_bytes(v_view, vs_view, lq, shape)
            layers.append(
                MongrelKVLayer(
                    layer_id=lid,
                    head_dim=hd,
                    is_global=is_glob,
                    quant=lq,
                    k=None,
                    v=None,
                    k_data=k_view,
                    v_data=v_view,
                    k_scales_f16=ks_view,
                    v_scales_f16=vs_view,
                )
            )

    return MongrelKVPage(
        version=version,
        is_mixed_v2=is_mixed_v2,
        scope=scope,
        page_quant=page_quant,
        group_size=group_size,
        n_kv_heads=n_kv_heads,
        n_tokens=n_tokens,
        layers=tuple(layers),
    )
