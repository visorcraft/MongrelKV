# SPDX-License-Identifier: MIT OR Apache-2.0

"""Shared security, integrity, IEEE-754, and hybrid-envelope primitives for MongrelKV."""

from __future__ import annotations

import errno
import hashlib
import hmac
import json
import math
import os
import re
import stat
import struct
import sys
import zlib
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

MAX_MONGREL_KV_BLOB_BYTES = 1 * 1024 * 1024 * 1024
MAX_DECODED_BYTES = 4 * 1024 * 1024 * 1024
_MAX_CONFIGURABLE_BYTE_LIMIT = min(1 << 40, sys.maxsize - 1)
_POSITIVE_INT_RE = re.compile(r"^[0-9]+$")
_BLOB_LIMIT_OVERRIDE_HINT = (
    "set MONGRELKV_MAX_BLOB_BYTES or pass max_blob_bytes=... to override"
)
_DECODED_LIMIT_OVERRIDE_HINT = (
    "set MONGRELKV_MAX_DECODED_BYTES or pass max_decoded_bytes=... to override"
)
MAX_MODEL_SHARD_BYTES = 128 * 1024 * 1024 * 1024
MAX_HEAD_DIM = 65535
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MONGRELKV_SALT_PREFIX = "mongrelkv:"
STANDARD_SALT_ESCAPE_PREFIX = "standard:"

CHSP_MAGIC = b"CHSP"
MHSP_MAGIC = b"MHSP"
HYBRID_STATE_PAGE_VERSION_V1 = 1
HYBRID_STATE_PAGE_VERSION_V2 = 2
HYBRID_STATE_PAGE_VERSION_V3 = 3
MAX_HYBRID_PAGE_BYTES = 1 * 1024 * 1024 * 1024
MAX_HYBRID_DECODED_BYTES = (
    MAX_DECODED_BYTES if sys.maxsize > 0xFFFFFFFF else MAX_HYBRID_PAGE_BYTES
)
HYBRID_ENVELOPE_FMT = "<4sHHIIII32s32s32s32s"
HYBRID_ENVELOPE_BYTES = struct.calcsize(HYBRID_ENVELOPE_FMT)  # 152
_MHSP_V3_ENVELOPE_HEADER_BYTES = 272
HYBRID_FINGERPRINT_BYTES = 32
HYBRID_RECURRENT_GROUP_SIZE = 32

HYBRID_FLAG_ENABLE_THINKING = 0x0001
HYBRID_FLAG_RECURRENT_QUANT_MASK = 0x000E
HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 = 0x0002
HYBRID_FLAG_RECURRENT_QUANT_BF16 = 0x0004

BASE_FINGERPRINT_FILENAME = "mindfall_base_fingerprint.json"
BASE_FINGERPRINT_SCHEMA_V1 = "mindfall.base_vo_fingerprint.v1"
BASE_FINGERPRINT_SCHEMA_V2 = "mindfall.base_vo_fingerprint.v2"
SUPPORTED_BASE_FINGERPRINT_SCHEMAS = (
    BASE_FINGERPRINT_SCHEMA_V1,
    BASE_FINGERPRINT_SCHEMA_V2,
)

_VO_WEIGHT_NAME_RE = re.compile(
    r"(?:^|\.)layers\.(?:5|11|17|23|29|35|41)\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)\.weight$"
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX8_RE = re.compile(r"^(?:0x)?[0-9a-f]{1,8}$")

# Canonical MemoryPageManifest field order matching Mindfall Rust `serde_json::to_vec`.
_MANIFEST_REQUIRED_FIELDS: Tuple[Tuple[str, Any], ...] = (
    ("memory_id", 0),
    ("revision_id", 0),
    ("parent_id", None),
    ("lineage_id", 0),
    ("principal_scope", [0, 0]),
    ("policy_generation", 0),
    ("transaction_generation", 0),
    ("valid_from_ts", 0),
    ("valid_to_ts", 0),
    ("content_hash", ""),
    ("source_byte_ranges", []),
    ("tokenizer_fingerprint", ""),
    ("token_ids", []),
    ("byte_token_map", []),
    ("embedder_fingerprint", ""),
    ("representation_kind", ""),
    ("model_fingerprint", ""),
    ("adapter_fingerprint", None),
    ("layer_set", []),
    ("shape", []),
    ("dtype", ""),
    ("quantization", ""),
    ("position_contract", ""),
    ("payload_reference", ""),
    ("checksum", ""),
)

_MANIFEST_OPTIONAL_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("manifest_schema", "opt"),
    ("ordered_revisions", "ordered_revisions"),
    ("prefix_token_sha256", "opt"),
    ("n_pos", "opt"),
    ("tmax", "opt"),
    ("enable_thinking", "opt"),
    ("separator", "opt"),
    ("family", "opt"),
    ("question_sha256", "opt"),
    ("system_prompt_sha256", "opt"),
    ("chunk_spans", "chunk_spans"),
    ("rank0_chunk_id", "opt"),
    ("chunk_layout_unknown", "bool_true"),
    ("constituent_memory_ids", "nonempty_list"),
    ("captured_token_origin", "opt"),
    ("base_fingerprint", "base_fingerprint"),
)

_BASE_FINGERPRINT_KEYS: Tuple[str, ...] = (
    "schema",
    "base_model_name_or_path",
    "vo_basis_sha256",
    "is_oscar_rv_folded",
    "rotation_kind",
    "rotation_layers",
    "rotation_sha256",
)

_ORDERED_REVISION_KEYS: Tuple[str, ...] = (
    "memory_id",
    "revision_id",
    "lineage_id",
    "content_hash",
    "valid_from_ts",
    "valid_to_ts",
    "repo_id",
)

_CHUNK_SPAN_KEYS: Tuple[str, ...] = ("id", "start", "end")

_MANIFEST_ALL_ALLOWED_KEYS = frozenset(
    {k for k, _ in _MANIFEST_REQUIRED_FIELDS}
    | {k for k, _ in _MANIFEST_OPTIONAL_FIELDS}
    | {"manifest_hmac_hex"}
)
_BASE_FINGERPRINT_ALLOWED_KEYS = frozenset(_BASE_FINGERPRINT_KEYS)
_ORDERED_REVISION_ALLOWED_KEYS = frozenset(_ORDERED_REVISION_KEYS)
_CHUNK_SPAN_ALLOWED_KEYS = frozenset(_CHUNK_SPAN_KEYS)


class MongrelKVError(ValueError):
    """Base fail-closed error for MongrelKV parsing, verification, and hydration."""


class MongrelKVValidationError(MongrelKVError):
    """Malformed binary wire payload, out-of-bounds length, or non-finite value."""


class MongrelKVIntegrityError(MongrelKVError):
    """CRC32, SHA-256, HMAC, or manifest checksum verification failed."""


class MongrelKVSecurityError(MongrelKVError):
    """Path allowlist, fingerprint, HMAC, or system_prompt_sha256 verification failed."""


class MongrelKVCompatibilityError(MongrelKVError):
    """Page geometry, layer type, RoPE contract, or cache state mismatches target."""


def _checked_hybrid_byte_len(
    factors: Sequence[int], what: str, *, limit: Optional[int] = None
) -> int:
    cap = MAX_HYBRID_PAGE_BYTES if limit is None else int(limit)
    total = 1
    for f in factors:
        if f < 0:
            raise MongrelKVValidationError(f"{what} negative factor {f}")
        total *= int(f)
        if total > cap:
            raise MongrelKVValidationError(f"{what} byte size {total} exceeds {cap}")
    return total


class HybridRecurrentQuant(IntEnum):
    """Disk storage layout for MHSP/CHSP recurrent state matrices."""

    FP32 = 0
    INT8_G32 = 1
    BF16 = 2

    @property
    def wire_version(self) -> int:
        return (
            HYBRID_STATE_PAGE_VERSION_V1
            if self == HybridRecurrentQuant.FP32
            else HYBRID_STATE_PAGE_VERSION_V2
        )

    @property
    def wire_flags(self) -> int:
        if self == HybridRecurrentQuant.FP32:
            return 0
        if self == HybridRecurrentQuant.INT8_G32:
            return HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
        return HYBRID_FLAG_RECURRENT_QUANT_BF16

    @property
    def label(self) -> str:
        if self == HybridRecurrentQuant.FP32:
            return "fp32"
        if self == HybridRecurrentQuant.INT8_G32:
            return "int8_g32"
        return "bf16"

    def encoded_byte_len(self, n_elements: int, what: str) -> int:
        if not isinstance(self, HybridRecurrentQuant):
            raise MongrelKVValidationError(f"Unsupported recurrent quant {self!r}")
        if n_elements < 0:
            raise MongrelKVValidationError(
                f"{what} negative element count {n_elements}"
            )
        if self == HybridRecurrentQuant.FP32:
            return _checked_hybrid_byte_len((n_elements, 4), what)
        if self == HybridRecurrentQuant.BF16:
            return _checked_hybrid_byte_len((n_elements, 2), what)
        if self != HybridRecurrentQuant.INT8_G32:
            raise MongrelKVValidationError(f"Unsupported recurrent quant {self!r}")
        n_groups = (
            n_elements + HYBRID_RECURRENT_GROUP_SIZE - 1
        ) // HYBRID_RECURRENT_GROUP_SIZE
        total = n_groups * 2 + n_elements
        if total > MAX_HYBRID_PAGE_BYTES:
            raise MongrelKVValidationError(
                f"{what} byte size {total} exceeds {MAX_HYBRID_PAGE_BYTES}"
            )
        return total


# ---------------------------------------------------------------------------
# Exact IEEE-754 conversions & hybrid quantization primitives
# ---------------------------------------------------------------------------


def f16_u16_to_f32(bits: int) -> float:
    """Exact IEEE-754 binary16 bit pattern to float32."""
    return float(struct.unpack("<e", struct.pack("<H", int(bits) & 0xFFFF))[0])


def f32_to_f16_u16(val: float) -> int:
    """Exact IEEE-754 float32 -> binary16 RNE matching Rust `f32_to_f16`."""
    try:
        raw = struct.pack("<f", float(val))
    except OverflowError:
        return 0xFC00 if float(val) < 0 else 0x7C00
    bits = struct.unpack("<I", raw)[0]
    sign = ((bits >> 31) & 1) << 15
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x007FFFFF
    if exp == 0xFF:
        return sign | (0x7E00 if frac != 0 else 0x7C00)
    unb = exp - 127 + 15
    if unb >= 0x1F:
        return sign | 0x7C00
    if unb <= 0:
        if unb < -10:
            return sign
        mant = frac | 0x00800000
        shift = 14 - unb
        half_lsb = 1 << (shift - 1)
        rem_mask = (1 << shift) - 1
        out = mant >> shift
        rem = mant & rem_mask
        if rem > half_lsb or (rem == half_lsb and (out & 1) == 1):
            out += 1
        return sign | (out & 0xFFFF)
    h_exp = unb
    h_frac = frac >> 13
    rem = frac & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (h_frac & 1) == 1):
        h_frac += 1
        if h_frac == 0x0400:
            h_frac = 0
            h_exp += 1
            if h_exp >= 0x1F:
                return sign | 0x7C00
    return sign | (h_exp << 10) | h_frac


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even FP32 -> BF16 LE bytes, rejecting non-finite or RNE overflow."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(f32)):
        raise MongrelKVValidationError("BF16 input contains non-finite FP32 value")
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    if np.any((bf16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise MongrelKVValidationError("BF16 RNE conversion overflowed to non-finite")
    return bf16.tobytes()


def bf16_bytes_to_f32(
    data: Union[bytes, bytearray, memoryview], shape: Tuple[int, ...]
) -> np.ndarray:
    """Decode BF16 LE bytes into FP32 array, rejecting any NaN/Inf."""
    expected_elems = math.prod(shape)
    validate_raw_wire_buffer(data, expected_elems * 2, "BF16 buffer")
    u16 = np.frombuffer(data, dtype="<u2")
    if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise MongrelKVValidationError("BF16 payload contains non-finite value")
    u32 = u16.astype(np.uint32)
    u32 <<= np.uint32(16)
    return u32.view(np.float32).reshape(shape)


def encode_hybrid_kv_tensor(arr: np.ndarray, kv_type: Union[int, IntEnum]) -> bytes:
    """Encode `[n_pos, n_kv_heads, head_dim]` FP32 KV array into F16 or GGML Q8_0 bytes."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.ndim != 3:
        raise MongrelKVValidationError(
            f"Hybrid KV tensor must be 3D [n_pos, n_kv_heads, head_dim], got {f32.shape}"
        )
    if not np.all(np.isfinite(f32)):
        raise MongrelKVValidationError(
            "Hybrid KV tensor contains non-finite FP32 value"
        )
    head_dim = f32.shape[2]
    if int(kv_type) == 0:  # F16
        f16 = f32.astype("<f2")
        if np.any((f16.view("<u2") & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError("Hybrid F16 KV encode overflowed to Inf/NaN")
        return f16.tobytes()
    if int(kv_type) != 1:
        raise MongrelKVValidationError(f"Unsupported hybrid kv_type {kv_type}")
    if head_dim % 32 != 0:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV head_dim ({head_dim}) must be a multiple of 32"
        )
    blocks = f32.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(
        np.float32
    )
    scales_f16 = scales_f32.astype("<f2")
    scales_u16 = scales_f16.view("<u2")
    if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
        raise MongrelKVValidationError("Hybrid Q8_0 KV scale overflowed FP16")
    underflow = (amax > 0.0) & ((scales_u16 & np.uint16(0x7FFF)) == 0)
    scales_u16 = np.where(underflow, np.uint16(0x0001), scales_u16).astype("<u2")
    scales_eff = scales_u16.view("<f2").astype(np.float32)[:, None]
    scaled = np.zeros_like(blocks, dtype=np.float32)
    np.divide(blocks, scales_eff, out=scaled, where=scales_eff > 0.0)
    q_i8 = np.clip(np.rint(scaled), -127.0, 127.0).astype(np.int8)
    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = (
        scales_u16.astype("<u2", copy=False).view(np.uint8).reshape(n_blocks, 2)
    )
    out[:, 2:] = q_i8.view(np.uint8)
    return out.tobytes()


def validate_raw_wire_buffer(
    raw: Union[bytes, bytearray, memoryview],
    expected_bytes: int,
    what: str = "wire buffer",
) -> None:
    """Validate that `raw` exports a 1D C-contiguous byte buffer of exact byte length `expected_bytes`."""
    try:
        mv = memoryview(raw)
    except (TypeError, ValueError) as exc:
        raise MongrelKVValidationError(
            f"{what} must export an active buffer"
        ) from exc
    try:
        if not mv.c_contiguous:
            raise MongrelKVValidationError(f"{what} buffer must be C-contiguous")
        if mv.ndim != 1 or mv.itemsize != 1:
            raise MongrelKVValidationError(
                f"{what} buffer must be a 1D byte buffer (got ndim={mv.ndim}, itemsize={mv.itemsize})"
            )
        if mv.nbytes != expected_bytes:
            raise MongrelKVValidationError(
                f"{what} length {mv.nbytes} != expected {expected_bytes}"
            )
    finally:
        mv.release()


def snapshot_immutable_wire_chunk(
    part: Union[bytes, bytearray, memoryview],
) -> Tuple[Union[bytes, memoryview], int]:
    """Retain exact `bytes` (or 1D C-contiguous byte views over exact `bytes`) without copying;
    snapshot all other buffer exporters directly via `memoryview.tobytes()` (bypassing custom
    `__bytes__` and `__len__` overrides) and return `(chunk, exact_nbytes)`."""
    if type(part) is bytes:
        return part, len(part)
    if type(part) is memoryview:
        try:
            if (
                type(part.obj) is bytes
                and part.c_contiguous
                and part.ndim == 1
                and part.itemsize == 1
            ):
                return part, part.nbytes
        except ValueError as exc:
            raise MongrelKVValidationError(
                "Wire buffer chunk memoryview has been released"
            ) from exc
    try:
        mv = memoryview(part)
    except (TypeError, ValueError) as exc:
        raise MongrelKVValidationError(
            "Wire buffer chunk must export an active buffer"
        ) from exc
    try:
        if not mv.c_contiguous:
            raise MongrelKVValidationError("Wire buffer chunk must be C-contiguous")
        if mv.ndim != 1 or mv.itemsize != 1:
            raise MongrelKVValidationError(
                f"Wire buffer chunk must be a 1D byte buffer (got ndim={mv.ndim}, itemsize={mv.itemsize})"
            )
        raw_bytes = mv.tobytes()
    finally:
        mv.release()
    return raw_bytes, len(raw_bytes)


def validate_hybrid_kv_bytes(
    raw: Union[bytes, bytearray, memoryview],
    kv_type: Union[int, IntEnum],
    shape: Tuple[int, int, int],
) -> None:
    """Validate MHSP/CHSP F16 or Q8_0 KV bytes without materializing full FP32 arrays."""
    n_pos, n_kv_heads, head_dim = shape
    if n_pos <= 0 or n_kv_heads <= 0 or head_dim <= 0:
        raise MongrelKVValidationError(f"Invalid hybrid KV shape {shape}")
    if isinstance(kv_type, bool) or int(kv_type) not in (0, 1):
        raise MongrelKVValidationError(f"Unsupported hybrid kv_type {kv_type}")
    if int(kv_type) == 0:
        exp_bytes = n_pos * n_kv_heads * head_dim * 2
        validate_raw_wire_buffer(raw, exp_bytes, "Hybrid F16 KV")
        u16 = np.frombuffer(raw, dtype="<u2")
        if np.any((u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError("Hybrid F16 KV contains non-finite value")
        return
    if head_dim % 32 != 0:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV head_dim ({head_dim}) must be a multiple of 32"
        )
    n_blocks = n_pos * n_kv_heads * (head_dim // 32)
    exp_bytes = n_blocks * 34
    validate_raw_wire_buffer(raw, exp_bytes, "Hybrid Q8_0 KV")
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    # In LE IEEE-754 binary16, exponent bits 0x7C00 live exclusively in byte 1.
    if np.any((buf[:, 1] & np.uint8(0x7C)) == np.uint8(0x7C)):
        raise MongrelKVValidationError("Hybrid Q8_0 KV contains non-finite FP16 scale")


def decode_hybrid_kv_tensor(
    raw: Union[bytes, bytearray, memoryview],
    kv_type: Union[int, IntEnum],
    shape: Tuple[int, int, int],
) -> np.ndarray:
    """Decode MHSP/CHSP F16 or Q8_0 KV bytes into finite FP32 `[n_pos, n_kv_heads, head_dim]`."""
    n_pos, n_kv_heads, head_dim = shape
    if n_pos <= 0 or n_kv_heads <= 0 or head_dim <= 0:
        raise MongrelKVValidationError(f"Invalid hybrid KV shape {shape}")
    if int(kv_type) == 0:  # F16
        exp_bytes = n_pos * n_kv_heads * head_dim * 2
        validate_raw_wire_buffer(raw, exp_bytes, "Hybrid F16 KV")
        u16 = np.frombuffer(raw, dtype="<u2")
        if np.any((u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError("Hybrid F16 KV contains non-finite value")
        return u16.view("<f2").astype(np.float32).reshape(shape)
    if int(kv_type) != 1:
        raise MongrelKVValidationError(f"Unsupported hybrid kv_type {kv_type}")
    if head_dim % 32 != 0:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV head_dim ({head_dim}) must be a multiple of 32"
        )
    n_blocks = n_pos * n_kv_heads * (head_dim // 32)
    exp_bytes = n_blocks * 34
    validate_raw_wire_buffer(raw, exp_bytes, "Hybrid Q8_0 KV")
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    scales_u16 = np.ascontiguousarray(buf[:, :2]).view("<u2").reshape(-1)
    if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
        raise MongrelKVValidationError("Hybrid Q8_0 KV contains non-finite FP16 scale")
    scales = scales_u16.view("<f2").astype(np.float32)
    q = buf[:, 2:].view(np.int8).astype(np.float32)
    out = (q * scales[:, None]).reshape(shape)
    if not np.all(np.isfinite(out)):
        raise MongrelKVValidationError(
            "Hybrid Q8_0 KV dequant produced non-finite value"
        )
    return out


def quantize_recurrent_state(
    values: Union[np.ndarray, Sequence[float]],
    quant: HybridRecurrentQuant,
) -> bytes:
    """Disk-only recurrent-state encoder matching Rust `push_recurrent_state` bit-for-bit."""
    if not isinstance(quant, HybridRecurrentQuant):
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")
    arr = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise MongrelKVValidationError("Recurrent state contains non-finite FP32 value")
    if quant == HybridRecurrentQuant.FP32:
        return arr.astype("<f4").tobytes()
    if quant == HybridRecurrentQuant.BF16:
        return f32_to_bf16_bytes(arr)
    if quant != HybridRecurrentQuant.INT8_G32:
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")

    n = int(arr.size)
    if n == 0:
        return b""
    n_full = n // HYBRID_RECURRENT_GROUP_SIZE
    tail = n % HYBRID_RECURRENT_GROUP_SIZE
    out = bytearray(quant.encoded_byte_len(n, "recurrent state"))
    cursor = 0

    if n_full > 0:
        full_blocks = arr[: n_full * HYBRID_RECURRENT_GROUP_SIZE].reshape(
            n_full, HYBRID_RECURRENT_GROUP_SIZE
        )
        amax = np.max(np.abs(full_blocks), axis=1)
        nonzero = amax > 0.0
        raw_scales = np.where(
            nonzero, amax / np.float32(127.0), np.float32(0.0)
        ).astype(np.float32)
        scales_u16 = raw_scales.astype("<f2").view("<u2")
        if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError("Int8Group32 scale overflowed FP16")
        underflow = nonzero & (scales_u16 == 0)
        scales_u16 = np.where(underflow, np.uint16(0x0001), scales_u16).astype("<u2")
        s_eff = scales_u16.view("<f2").astype(np.float32)[:, None]
        scaled = np.zeros_like(full_blocks, dtype=np.float32)
        np.divide(
            full_blocks, s_eff, out=scaled, where=nonzero[:, None] & (s_eff > 0.0)
        )
        q_i8 = np.clip(np.rint(scaled), -127.0, 127.0).astype(np.int8)
        all_zero_q = ~np.any(q_i8 != 0, axis=1)
        scales_u16 = np.where(all_zero_q, np.uint16(0), scales_u16).astype("<u2")
        q_i8 = np.where(all_zero_q[:, None], np.int8(0), q_i8)

        packed = np.empty((n_full, 2 + HYBRID_RECURRENT_GROUP_SIZE), dtype=np.uint8)
        packed[:, :2] = (
            scales_u16.astype("<u2", copy=False).view(np.uint8).reshape(n_full, 2)
        )
        packed[:, 2:] = q_i8.view(np.uint8)
        raw_full = packed.tobytes()
        out[cursor : cursor + len(raw_full)] = raw_full
        cursor += len(raw_full)

    if tail > 0:
        chunk = arr[n_full * HYBRID_RECURRENT_GROUP_SIZE :]
        amax_t = float(np.max(np.abs(chunk)))
        if amax_t == 0.0:
            out[cursor : cursor + 2 + tail] = b"\x00" * (2 + tail)
        else:
            raw_s = float(np.float32(amax_t) / np.float32(127.0))
            s_bits = f32_to_f16_u16(raw_s)
            if (s_bits & 0x7C00) == 0x7C00:
                raise MongrelKVValidationError("Int8Group32 tail scale overflowed FP16")
            if s_bits == 0:
                s_bits = 0x0001
            s_eff_t = np.float32(f16_u16_to_f32(s_bits))
            q_tail = np.clip(np.rint(chunk / s_eff_t), -127.0, 127.0).astype(np.int8)
            if not np.any(q_tail != 0):
                out[cursor : cursor + 2 + tail] = b"\x00" * (2 + tail)
            else:
                struct.pack_into("<H", out, cursor, s_bits)
                out[cursor + 2 : cursor + 2 + tail] = q_tail.tobytes()
    return bytes(out)


def _validate_f32_bytes_finite(
    raw: Union[bytes, bytearray, memoryview],
    n_elements: int,
    what: str = "FP32 payload",
) -> None:
    """Validate LE FP32 bytes contain only finite values with zero FP32 allocation."""
    if n_elements < 0:
        raise MongrelKVValidationError(f"{what} negative element count {n_elements}")
    exp_len = n_elements * 4
    validate_raw_wire_buffer(raw, exp_len, what)
    if n_elements == 0:
        return
    u32 = np.frombuffer(raw, dtype="<u4")
    if np.any((u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)):
        raise MongrelKVValidationError(f"{what} contains non-finite FP32 value")


def validate_recurrent_state_bytes(
    raw: Union[bytes, bytearray, memoryview],
    n_elements: int,
    quant: HybridRecurrentQuant,
    what: str = "recurrent state",
) -> None:
    """Validate MHSP/CHSP recurrent state wire bytes with zero FP32 allocation (fail closed)."""
    if not isinstance(quant, HybridRecurrentQuant):
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")
    exp_len = quant.encoded_byte_len(n_elements, what)
    validate_raw_wire_buffer(raw, exp_len, f"{what} ({quant.label})")
    if n_elements == 0:
        return
    if quant == HybridRecurrentQuant.FP32:
        _validate_f32_bytes_finite(raw, n_elements, what)
        return
    if quant == HybridRecurrentQuant.BF16:
        u16 = np.frombuffer(raw, dtype="<u2")
        if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
            raise MongrelKVValidationError(f"{what} BF16 payload contains non-finite value")
        return
    if quant != HybridRecurrentQuant.INT8_G32:
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")

    n_full = n_elements // HYBRID_RECURRENT_GROUP_SIZE
    tail = n_elements % HYBRID_RECURRENT_GROUP_SIZE
    cursor = 0

    if n_full > 0:
        full_bytes = n_full * (2 + HYBRID_RECURRENT_GROUP_SIZE)
        buf = np.frombuffer(raw, dtype=np.uint8, count=full_bytes, offset=0).reshape(
            n_full, 2 + HYBRID_RECURRENT_GROUP_SIZE
        )
        byte0 = buf[:, 0]
        byte1 = buf[:, 1]
        if np.any((byte1 & np.uint8(0x80)) != 0):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains negative FP16 scale"
            )
        if np.any((byte1 & np.uint8(0x7C)) == np.uint8(0x7C)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-finite FP16 scale"
            )
        q_i8 = buf[:, 2:].view(np.int8)
        if np.any(q_i8 == np.int8(-128)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-canonical quantized value -128"
            )
        zero_scales = (byte0 == 0) & (byte1 == 0)
        if np.any(zero_scales) and np.any(q_i8[zero_scales] != 0):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 has zero scale with non-zero quantized element"
            )
        cursor = full_bytes

    if tail > 0:
        s_bits = struct.unpack_from("<H", raw, cursor)[0]
        if s_bits & 0x8000:
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains negative FP16 scale (0x{s_bits:04x})"
            )
        if (s_bits & 0x7C00) == 0x7C00:
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-finite FP16 scale (0x{s_bits:04x})"
            )
        q_tail = np.frombuffer(raw, dtype=np.int8, count=tail, offset=cursor + 2)
        if np.any(q_tail == np.int8(-128)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-canonical quantized value -128"
            )
        if s_bits == 0 and np.any(q_tail != 0):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 has zero scale with non-zero quantized element"
            )


def dequantize_recurrent_state(
    raw: Union[bytes, bytearray, memoryview],
    n_elements: int,
    quant: HybridRecurrentQuant,
    what: str = "recurrent state",
) -> np.ndarray:
    """Restore disk-quantized MHSP/CHSP recurrent state once to finite FP32."""
    if not isinstance(quant, HybridRecurrentQuant):
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")
    exp_len = quant.encoded_byte_len(n_elements, what)
    validate_raw_wire_buffer(raw, exp_len, f"{what} ({quant.label})")
    if n_elements == 0:
        return np.empty((0,), dtype=np.float32)
    if quant == HybridRecurrentQuant.FP32:
        out = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        if not np.all(np.isfinite(out)):
            raise MongrelKVValidationError(f"{what} contains non-finite FP32 value")
        return out
    if quant == HybridRecurrentQuant.BF16:
        return bf16_bytes_to_f32(raw, (n_elements,))
    if quant != HybridRecurrentQuant.INT8_G32:
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")

    out = np.empty((n_elements,), dtype=np.float32)
    n_full = n_elements // HYBRID_RECURRENT_GROUP_SIZE
    tail = n_elements % HYBRID_RECURRENT_GROUP_SIZE
    cursor = 0

    if n_full > 0:
        full_bytes = n_full * (2 + HYBRID_RECURRENT_GROUP_SIZE)
        buf = np.frombuffer(raw, dtype=np.uint8, count=full_bytes, offset=0).reshape(
            n_full, 2 + HYBRID_RECURRENT_GROUP_SIZE
        )
        scales_u16 = np.ascontiguousarray(buf[:, :2]).view("<u2").reshape(-1)
        if np.any((scales_u16 & np.uint16(0x8000)) != 0):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains negative FP16 scale"
            )
        if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-finite FP16 scale"
            )
        q_i8 = buf[:, 2:].view(np.int8)
        if np.any(q_i8 == np.int8(-128)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-canonical quantized value -128"
            )
        zero_scales = scales_u16 == 0
        if np.any(zero_scales[:, None] & (q_i8 != 0)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 has zero scale with non-zero quantized element"
            )
        scales = scales_u16.view("<f2").astype(np.float32)
        decoded = q_i8.astype(np.float32) * scales[:, None]
        if not np.all(np.isfinite(decoded)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 decoded non-finite FP32 value"
            )
        out[: n_full * HYBRID_RECURRENT_GROUP_SIZE] = decoded.reshape(-1)
        cursor = full_bytes

    if tail > 0:
        s_bits = struct.unpack_from("<H", raw, cursor)[0]
        if s_bits & 0x8000:
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains negative FP16 scale (0x{s_bits:04x})"
            )
        if (s_bits & 0x7C00) == 0x7C00:
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-finite FP16 scale (0x{s_bits:04x})"
            )
        q_tail = np.frombuffer(raw, dtype=np.int8, count=tail, offset=cursor + 2)
        if np.any(q_tail == np.int8(-128)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-canonical quantized value -128"
            )
        if s_bits == 0 and np.any(q_tail != 0):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 has zero scale with non-zero quantized element"
            )
        scale_t = np.float32(f16_u16_to_f32(s_bits))
        dec_tail = q_tail.astype(np.float32) * scale_t
        if not np.all(np.isfinite(dec_tail)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 decoded non-finite FP32 value"
            )
        out[n_full * HYBRID_RECURRENT_GROUP_SIZE :] = dec_tail

    return out


# ---------------------------------------------------------------------------
# Hybrid common 152-byte envelope & binary reader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HybridEnvelope:
    """Common 152-byte envelope shared by CHSP (v1/v2) and MHSP (v1/v2/v3) pages."""

    magic: bytes
    version: int
    flags: int
    header_bytes: int
    payload_bytes: int
    n_pos: int
    tmax: int
    model_fingerprint: bytes
    tokenizer_fingerprint: bytes
    adapter_fingerprint: bytes
    prefix_token_sha256: bytes

    @property
    def recurrent_quant(self) -> HybridRecurrentQuant:
        if self.version == HYBRID_STATE_PAGE_VERSION_V1:
            if self.flags & HYBRID_FLAG_ENABLE_THINKING:
                raise MongrelKVValidationError(
                    "hybrid-state page flags bit 0 (enable_thinking) must be 0"
                )
            if self.flags != 0:
                raise MongrelKVValidationError(
                    f"hybrid-state v1 reserved flag bits must be zero (flags=0x{self.flags:04x})"
                )
            return HybridRecurrentQuant.FP32
        if self.version == HYBRID_STATE_PAGE_VERSION_V2:
            if self.flags & HYBRID_FLAG_ENABLE_THINKING:
                raise MongrelKVValidationError(
                    "hybrid-state page flags bit 0 (enable_thinking) must be 0"
                )
            if self.flags & ~(
                HYBRID_FLAG_ENABLE_THINKING | HYBRID_FLAG_RECURRENT_QUANT_MASK
            ):
                raise MongrelKVValidationError(
                    f"hybrid-state v2 reserved flag bits must be zero (flags=0x{self.flags:04x})"
                )
            qbits = self.flags & HYBRID_FLAG_RECURRENT_QUANT_MASK
            if qbits == HYBRID_FLAG_RECURRENT_QUANT_INT8_G32:
                return HybridRecurrentQuant.INT8_G32
            if qbits == HYBRID_FLAG_RECURRENT_QUANT_BF16:
                return HybridRecurrentQuant.BF16
            raise MongrelKVValidationError(
                f"hybrid-state v2 requires valid recurrent quant flag (got 0x{qbits:04x})"
            )
        if self.version == HYBRID_STATE_PAGE_VERSION_V3:
            if self.magic != MHSP_MAGIC:
                raise MongrelKVValidationError(
                    f"Unsupported hybrid-state page version {self.version} for magic {self.magic!r}"
                )
            if self.flags & HYBRID_FLAG_ENABLE_THINKING:
                raise MongrelKVValidationError(
                    "hybrid-state page flags bit 0 (enable_thinking) must be 0"
                )
            if self.flags & ~(
                HYBRID_FLAG_ENABLE_THINKING | HYBRID_FLAG_RECURRENT_QUANT_MASK
            ):
                raise MongrelKVValidationError(
                    f"hybrid-state v3 reserved flag bits must be zero (flags=0x{self.flags:04x})"
                )
            qbits = self.flags & HYBRID_FLAG_RECURRENT_QUANT_MASK
            if qbits == 0:
                return HybridRecurrentQuant.FP32
            if qbits == HYBRID_FLAG_RECURRENT_QUANT_INT8_G32:
                return HybridRecurrentQuant.INT8_G32
            if qbits == HYBRID_FLAG_RECURRENT_QUANT_BF16:
                return HybridRecurrentQuant.BF16
            raise MongrelKVValidationError(
                f"hybrid-state v3 has invalid recurrent quant flag (got 0x{qbits:04x})"
            )
        raise MongrelKVValidationError(
            f"Unsupported hybrid-state page version {self.version}"
        )

    def validate(self) -> HybridRecurrentQuant:
        if self.magic not in (CHSP_MAGIC, MHSP_MAGIC):
            raise MongrelKVValidationError(
                f"Unknown hybrid-state page magic {self.magic!r}"
            )
        rq = self.recurrent_quant
        if self.header_bytes < HYBRID_ENVELOPE_BYTES:
            raise MongrelKVValidationError(
                f"hybrid-state header_bytes {self.header_bytes} < {HYBRID_ENVELOPE_BYTES}"
            )
        if (
            self.version == HYBRID_STATE_PAGE_VERSION_V3
            and self.header_bytes != _MHSP_V3_ENVELOPE_HEADER_BYTES
        ):
            raise MongrelKVValidationError(
                f"MHSP v3 header_bytes {self.header_bytes} != {_MHSP_V3_ENVELOPE_HEADER_BYTES}"
            )
        if self.n_pos <= 0:
            raise MongrelKVValidationError("hybrid-state page n_pos must be >= 1")
        if self.tmax <= 0:
            raise MongrelKVValidationError("hybrid-state page tmax must be >= 1")
        if self.n_pos > self.tmax:
            raise MongrelKVValidationError(
                f"hybrid-state page n_pos {self.n_pos} exceeds tmax {self.tmax}"
            )
        total = self.header_bytes + self.payload_bytes
        if total > MAX_HYBRID_PAGE_BYTES:
            raise MongrelKVValidationError(
                f"hybrid-state page {total} bytes exceeds {MAX_HYBRID_PAGE_BYTES}"
            )
        for name, fp in (
            ("model_fingerprint", self.model_fingerprint),
            ("tokenizer_fingerprint", self.tokenizer_fingerprint),
            ("adapter_fingerprint", self.adapter_fingerprint),
            ("prefix_token_sha256", self.prefix_token_sha256),
        ):
            if (
                not isinstance(fp, (bytes, bytearray))
                or len(fp) != HYBRID_FINGERPRINT_BYTES
            ):
                raise MongrelKVValidationError(
                    f"hybrid-state {name} must be {HYBRID_FINGERPRINT_BYTES} bytes"
                )
        return rq

    def encode(self) -> bytes:
        self.validate()
        return struct.pack(
            HYBRID_ENVELOPE_FMT,
            self.magic,
            self.version,
            self.flags,
            self.header_bytes,
            self.payload_bytes,
            self.n_pos,
            self.tmax,
            self.model_fingerprint,
            self.tokenizer_fingerprint,
            self.adapter_fingerprint,
            self.prefix_token_sha256,
        )

    @classmethod
    def decode(cls, data: bytes) -> "HybridEnvelope":
        if len(data) < HYBRID_ENVELOPE_BYTES:
            raise MongrelKVValidationError(
                f"hybrid-state page truncated: {len(data)} < {HYBRID_ENVELOPE_BYTES}"
            )
        if len(data) > MAX_HYBRID_PAGE_BYTES:
            raise MongrelKVValidationError(
                f"hybrid-state page {len(data)} exceeds {MAX_HYBRID_PAGE_BYTES}"
            )
        fields = struct.unpack_from(HYBRID_ENVELOPE_FMT, data, 0)
        env = cls(*fields)
        env.validate()
        total = env.header_bytes + env.payload_bytes
        if total != len(data):
            raise MongrelKVValidationError(
                f"hybrid-state page size mismatch: declared {total}, got {len(data)}"
            )
        return env

    def verify_fingerprints(
        self,
        *,
        expected_model: Optional[Union[str, bytes]],
        expected_tokenizer: Optional[Union[str, bytes]] = None,
        expected_adapter: Optional[Union[str, bytes]] = None,
        expected_prefix_token_sha256: Optional[Union[str, bytes]] = None,
    ) -> None:
        """Fail closed unless every supplied fingerprint matches in constant time."""
        if expected_model is not None:
            want_m = _normalize_hex_digest(expected_model, "expected_model")
            if not hmac.compare_digest(self.model_fingerprint.hex(), want_m):
                raise MongrelKVSecurityError(
                    "hybrid-state page model_fingerprint mismatch"
                )
        if expected_tokenizer is not None:
            want_t = _normalize_hex_digest(expected_tokenizer, "expected_tokenizer")
            if not hmac.compare_digest(self.tokenizer_fingerprint.hex(), want_t):
                raise MongrelKVSecurityError(
                    "hybrid-state page tokenizer_fingerprint mismatch"
                )
        if expected_adapter is not None:
            want_a = _normalize_hex_digest(expected_adapter, "expected_adapter")
            if not hmac.compare_digest(self.adapter_fingerprint.hex(), want_a):
                raise MongrelKVSecurityError(
                    "hybrid-state page adapter_fingerprint mismatch"
                )
        if expected_prefix_token_sha256 is not None:
            want_p = _normalize_hex_digest(
                expected_prefix_token_sha256, "expected_prefix_token_sha256"
            )
            if not hmac.compare_digest(self.prefix_token_sha256.hex(), want_p):
                raise MongrelKVSecurityError(
                    "hybrid-state page prefix_token_sha256 mismatch"
                )

    def verify_serving_contract(
        self,
        *,
        expected_model: Union[str, bytes],
        expected_tokenizer: Union[str, bytes],
        expected_adapter: Union[str, bytes],
        expected_prefix_token_sha256: Union[str, bytes],
    ) -> None:
        """Complete 4-digest hybrid serving-contract verification (constant time).

        Pass `b'\\x00' * 32` (or `'0' * 64`) for `expected_adapter` on base-only models.
        """
        for label, val in (
            ("expected_model", expected_model),
            ("expected_tokenizer", expected_tokenizer),
            ("expected_adapter", expected_adapter),
            ("expected_prefix_token_sha256", expected_prefix_token_sha256),
        ):
            if val is None:
                raise MongrelKVSecurityError(
                    f"Hybrid serving contract requires non-None {label}"
                )
        self.verify_fingerprints(
            expected_model=expected_model,
            expected_tokenizer=expected_tokenizer,
            expected_adapter=expected_adapter,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
        )


class _BinaryReader:
    """Bounds-checked little-endian binary reader over untrusted bytes/memoryviews."""

    def __init__(self, data: Union[bytes, bytearray, memoryview]):
        if isinstance(data, bytes):
            mv = memoryview(data)
        elif isinstance(data, memoryview) and data.readonly:
            mv = data.cast("B") if (data.format != "B" or data.ndim != 1) else data
        else:
            mv = memoryview(bytes(data))
        self._data = mv
        self._pos = 0

    @property
    def remaining(self) -> int:
        return len(self._data) - self._pos

    def take_view(self, n: int, what: str) -> memoryview:
        if n < 0 or self._pos + n > len(self._data):
            raise MongrelKVValidationError(
                f"{what} truncated: need {n} bytes, {self.remaining} remain"
            )
        out = self._data[self._pos : self._pos + n]
        self._pos += n
        return out

    def take(self, n: int, what: str) -> bytes:
        return self.take_view(n, what).tobytes()

    def skip(self, n: int, what: str) -> None:
        if n < 0 or self._pos + n > len(self._data):
            raise MongrelKVValidationError(
                f"{what} truncated: need {n} bytes, {self.remaining} remain"
            )
        self._pos += n

    def unpack(self, fmt: str, what: str) -> Tuple[Any, ...]:
        sz = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take_view(sz, what))

    def validate_f32(self, n: int, what: str) -> None:
        view = self.take_view(n * 4, what)
        _validate_f32_bytes_finite(view, n, what)

    def f32_array(self, n: int, what: str) -> np.ndarray:
        raw = self.take_view(n * 4, what)
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        if not np.all(np.isfinite(arr)):
            raise MongrelKVValidationError(f"{what} contains non-finite FP32 value")
        return arr

    def expect_end(self, what: str) -> None:
        if self.remaining != 0:
            raise MongrelKVValidationError(
                f"{what} has {self.remaining} trailing unparsed byte(s)"
            )


def _pack_finite_f32(arr: np.ndarray, what: str) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(f32)):
        raise MongrelKVValidationError(f"{what} contains non-finite FP32 value")
    return f32.astype("<f4").tobytes()


# ---------------------------------------------------------------------------
# Integrity, CRC32, SHA-256, HMAC-SHA256, fingerprints, and path security
# ---------------------------------------------------------------------------


def compute_crc32(data: Union[bytes, bytearray, memoryview]) -> int:
    """Compute unsigned IEEE 802.3 CRC32 over raw page bytes."""
    return zlib.crc32(data) & 0xFFFFFFFF


def _parse_expected_crc32(expected: Union[int, str]) -> int:
    if isinstance(expected, bool):
        raise MongrelKVIntegrityError("expected_crc32 must be an int or hex string")
    if isinstance(expected, int):
        if expected < 0 or expected > 0xFFFFFFFF:
            raise MongrelKVIntegrityError(
                f"expected_crc32 {expected} out of uint32 range"
            )
        return expected
    if isinstance(expected, str):
        norm = expected.strip().lower()
        if not _HEX8_RE.match(norm):
            raise MongrelKVIntegrityError(f"Invalid CRC32 hex string {expected!r}")
        return int(norm, 16)
    raise MongrelKVIntegrityError("expected_crc32 must be an int or hex string")


def verify_crc32(
    data: Union[bytes, bytearray, memoryview],
    expected_crc32: Union[int, str],
    *,
    precomputed_crc32: Optional[Union[int, str]] = None,
) -> int:
    """Verify CRC32 over the full serialized page blob; fail closed on mismatch."""
    want = _parse_expected_crc32(expected_crc32)
    got = (
        _parse_expected_crc32(precomputed_crc32)
        if precomputed_crc32 is not None
        else compute_crc32(data)
    )
    if not hmac.compare_digest(f"{got:08x}", f"{want:08x}"):
        raise MongrelKVIntegrityError(
            f"MongrelKV CRC32 mismatch: got 0x{got:08x}, expected 0x{want:08x}"
        )
    return got


def compute_sha256_hex(data: Union[bytes, bytearray, memoryview]) -> str:
    """Compute lowercase 64-char hex SHA-256."""
    return hashlib.sha256(data).hexdigest()


def verify_blob_digests(
    raw_blob: Union[bytes, bytearray, memoryview],
    *,
    expected_sha256: Optional[str] = None,
    expected_crc32: Optional[Union[int, str]] = None,
    precomputed_sha256: Optional[str] = None,
    precomputed_crc32: Optional[Union[int, str]] = None,
) -> Tuple[str, int]:
    """Compute (or reuse precomputed) SHA-256 and IEEE CRC32 and verify optional pins.

    Allows callers that have already hashed pinned page bytes (for example,
    during digest-keyed verification cache admission) to avoid redundant 2x
    SHA-256 / CRC32 passes while keeping constant-time fail-closed validation.
    """
    blob_sha256 = (
        _normalize_hex_digest(precomputed_sha256, "precomputed_sha256")
        if precomputed_sha256 is not None
        else compute_sha256_hex(raw_blob)
    )
    blob_crc32 = (
        _parse_expected_crc32(precomputed_crc32)
        if precomputed_crc32 is not None
        else compute_crc32(raw_blob)
    )
    if expected_crc32 is not None:
        want_crc = _parse_expected_crc32(expected_crc32)
        if not hmac.compare_digest(f"{blob_crc32:08x}", f"{want_crc:08x}"):
            raise MongrelKVIntegrityError(
                f"MongrelKV CRC32 mismatch: got 0x{blob_crc32:08x}, expected 0x{want_crc:08x}"
            )
    if expected_sha256 is not None:
        want_sha = _normalize_hex_digest(expected_sha256, "expected_sha256")
        if not hmac.compare_digest(blob_sha256, want_sha):
            raise MongrelKVIntegrityError("MongrelKV payload SHA-256 mismatch")
    return blob_sha256, blob_crc32


def pack_tok_hist_le32(tok_hist: Union[np.ndarray, Sequence[int]]) -> bytes:
    """Pack a 1D non-negative int32 token history into exact 4 B/token little-endian bytes."""
    if isinstance(tok_hist, np.ndarray):
        if tok_hist.ndim != 1:
            raise MongrelKVValidationError(
                f"tok_hist must be 1D, got shape {tok_hist.shape}"
            )
        if tok_hist.dtype == np.bool_ or not np.issubdtype(
            tok_hist.dtype, np.integer
        ):
            raise MongrelKVValidationError(
                f"tok_hist dtype must be integer, got {tok_hist.dtype}"
            )
        if tok_hist.size == 0:
            return b""
        if np.issubdtype(tok_hist.dtype, np.unsignedinteger):
            if np.any(tok_hist >= np.uint64(0x80000000)):
                raise MongrelKVValidationError(
                    "tok_hist contains token ID outside [0, 2^31)"
                )
        else:
            tok_i64 = tok_hist.astype(np.int64, copy=False)
            if np.any((tok_i64 < 0) | (tok_i64 >= 0x80000000)):
                raise MongrelKVValidationError(
                    "tok_hist contains token ID outside [0, 2^31)"
                )
        return np.ascontiguousarray(tok_hist, dtype="<i4").tobytes()
    if isinstance(tok_hist, (str, bytes, bytearray, memoryview)):
        raise MongrelKVValidationError("tok_hist must be a sequence of integer token IDs")
    items = list(tok_hist)
    if not items:
        return b""
    checked: List[int] = []
    for tok in items:
        if isinstance(tok, bool) or not isinstance(tok, (int, np.integer)):
            raise MongrelKVValidationError(
                f"tok_hist element must be an integer, got {type(tok).__name__}"
            )
        val = int(tok)
        if val < 0 or val >= 0x80000000:
            raise MongrelKVValidationError(
                f"tok_hist token ID {val} outside [0, 2^31)"
            )
        checked.append(val)
    return np.asarray(checked, dtype="<i4").tobytes()


def match_tok_hist_prefix_le32(
    packed_le32: Union[bytes, bytearray, memoryview],
    prompt_token_ids: Union[np.ndarray, Sequence[int]],
) -> bool:
    """Overflow-safe prefix check matching packed le32 `tok_hist` against `prompt_token_ids`."""
    if not isinstance(packed_le32, (bytes, bytearray, memoryview)):
        raise MongrelKVValidationError("packed_le32 must be bytes-like")
    if len(packed_le32) % 4 != 0:
        raise MongrelKVValidationError(
            f"packed_le32 byte length ({len(packed_le32)}) must be a multiple of 4"
        )
    n_pos = len(packed_le32) // 4
    if n_pos == 0:
        return True
    expected = np.frombuffer(packed_le32, dtype="<i4").astype(np.int64, copy=False)
    if np.any(expected < 0):
        return False
    if isinstance(prompt_token_ids, (str, bytes, bytearray, memoryview)):
        return False
    try:
        if len(prompt_token_ids) < n_pos:
            return False
    except TypeError:
        return False
    prefix = prompt_token_ids[:n_pos]
    if isinstance(prefix, np.ndarray):
        if prefix.ndim != 1 or prefix.dtype == np.bool_ or not np.issubdtype(
            prefix.dtype, np.integer
        ):
            return False
        if np.issubdtype(prefix.dtype, np.unsignedinteger):
            if np.any(prefix >= np.uint64(0x80000000)):
                return False
        got_i64 = prefix.astype(np.int64, copy=False)
        return bool(np.array_equal(got_i64, expected))
    try:
        for tok in prefix:
            if isinstance(tok, bool) or not isinstance(tok, (int, np.integer)):
                return False
        got_i64 = np.asarray(prefix, dtype=np.int64)
    except (OverflowError, TypeError, ValueError):
        return False
    if got_i64.ndim != 1 or got_i64.shape != expected.shape:
        return False
    return bool(np.array_equal(got_i64, expected))


def estimate_parsed_page_expanded_bytes(page: Any) -> int:
    """Return heap bytes retained by decoded NumPy arrays on a parsed MongrelKV page.

    Intended for accurate host cache-admission byte accounting (`F5`):
    - `MongrelKVPage` parsed with `decode_tensors=False` retains 0 extra array bytes
      (layer views alias the pinned blob); `decode_tensors=True` accounts for FP32 K/V arrays.
    - `Qwen4StatePage` accounts for `ple_conv`, `tok_hist`, `last_h_nextn`, indexer rings/pooled
      keys, and decoded GDN conv/state arrays (`decode_tensors=False` retains only `tok_hist`).
    - `CascadeStatePage` accounts for `last_hidden` and decoded Mamba conv/SSM arrays
      (`decode_tensors=False` retains 0 array bytes).
    """
    from .chsp import CascadeStatePage
    from .mhsp import Qwen4StatePage
    from .mkkv import MongrelKVPage

    target = page.page if isinstance(page, LoadedMongrelKVPage) else page
    if isinstance(target, MongrelKVPage):
        total = 0
        for lv in target.layers:
            if lv.k is not None:
                total += int(lv.k.nbytes)
            if lv.v is not None:
                total += int(lv.v.nbytes)
        return total
    if isinstance(target, Qwen4StatePage):
        total = (
            int(target.ple_conv.nbytes)
            + int(target.tok_hist.nbytes)
            + int(target.last_h_nextn.nbytes)
        )
        for layer in target.layers:
            if layer.indexer is not None:
                total += int(layer.indexer.ring.nbytes) + int(
                    layer.indexer.pooled_keys.nbytes
                )
            if layer.gdn is not None:
                if layer.gdn.conv_state is not None:
                    total += int(layer.gdn.conv_state.nbytes)
                if layer.gdn.state is not None:
                    total += int(layer.gdn.state.nbytes)
        return total
    if isinstance(target, CascadeStatePage):
        total = int(target.last_hidden.nbytes)
        for ml in target.mamba_layers:
            total += int(ml.conv_state.nbytes)
            if ml.ssm_state is not None:
                total += int(ml.ssm_state.nbytes)
        return total
    raise MongrelKVValidationError(
        f"Unsupported page type for expanded byte estimate: {type(page).__name__}"
    )


def compute_system_prompt_sha256(system_prompt: Optional[str]) -> str:
    """Compute canonical SHA-256 hex of a system prompt string (empty string when None)."""
    return hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()


def compute_combined_page_checksum(
    raw_bytes: bytes, latent_blob: Optional[bytes]
) -> str:
    """Match Mindfall `MemoryPageStore` combined SHA-256 checksum byte-for-byte."""
    h = hashlib.sha256()
    h.update(raw_bytes)
    if latent_blob is not None:
        h.update(b"\x01")
        h.update(latent_blob)
    else:
        h.update(b"\x00")
    return h.hexdigest()


def _normalize_fingerprint_value(value: Union[str, bytes], label: str) -> str:
    if isinstance(value, (bytes, bytearray)):
        if len(value) != 32:
            raise MongrelKVSecurityError(f"{label} bytes length {len(value)} != 32")
        return bytes(value).hex()
    if not isinstance(value, str) or not value.strip():
        raise MongrelKVSecurityError(f"{label} must be a non-empty string or 32 bytes")
    stripped = value.strip()
    low = stripped.lower()
    return low if _HEX64_RE.match(low) else stripped


def _normalize_hex_digest(value: Union[str, bytes], label: str) -> str:
    if isinstance(value, (bytes, bytearray)):
        if len(value) != 32:
            raise MongrelKVSecurityError(f"{label} bytes length {len(value)} != 32")
        return bytes(value).hex()
    if not isinstance(value, str):
        raise MongrelKVSecurityError(
            f"{label} must be a 64-char hex string or 32 bytes"
        )
    norm = value.strip().lower()
    if not _HEX64_RE.match(norm):
        raise MongrelKVSecurityError(f"{label} must be a 64-char lowercase hex SHA-256")
    return norm


def _strict_object_pairs_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise MongrelKVSecurityError(f"Duplicate JSON object key {k!r}")
        out[k] = v
    return out


def parse_strict_json_object(raw: bytes, label: str = "JSON") -> Dict[str, Any]:
    """Parse UTF-8 JSON object <= 4 MiB rejecting duplicate keys and malformed JSON."""
    if len(raw) > MAX_MANIFEST_BYTES:
        raise MongrelKVSecurityError(
            f"{label} size {len(raw)} exceeds MAX_MANIFEST_BYTES={MAX_MANIFEST_BYTES}"
        )
    try:
        obj = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object_pairs_hook,
            parse_constant=lambda c: (_ for _ in ()).throw(
                MongrelKVSecurityError(f"Non-standard JSON constant {c!r} in {label}")
            ),
        )
    except MongrelKVError:
        raise
    except Exception as exc:
        raise MongrelKVSecurityError(f"Malformed {label}: {exc}") from exc
    if not isinstance(obj, dict):
        raise MongrelKVSecurityError(f"{label} must be a JSON object")
    return obj


def _validate_closed_manifest_keys(manifest: Mapping[str, Any]) -> None:
    if not isinstance(manifest, Mapping):
        raise MongrelKVSecurityError("Manifest must be a JSON object")
    extra = sorted(set(manifest.keys()) - _MANIFEST_ALL_ALLOWED_KEYS)
    if extra:
        raise MongrelKVSecurityError(
            f"Manifest contains unknown / unsigned top-level field(s): {extra}"
        )


def _check_int_range(val: Any, lo: int, hi: int, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise MongrelKVSecurityError(
            f"Manifest field {label} must be integer in [{lo}, {hi}], got {val!r}"
        )
    return val


def _check_i64(val: Any, label: str) -> int:
    return _check_int_range(val, -(1 << 63), (1 << 63) - 1, label)


def _check_u64(val: Any, label: str) -> int:
    return _check_int_range(val, 0, (1 << 64) - 1, label)


def _check_u32(val: Any, label: str) -> int:
    return _check_int_range(val, 0, 0xFFFFFFFF, label)


def _check_u16(val: Any, label: str) -> int:
    return _check_int_range(val, 0, 0xFFFF, label)


def _validate_closed_manifest_schema(manifest: Mapping[str, Any]) -> None:
    """Strictly validate full closed MemoryPageManifest schema (types, bounds, nested keys)."""
    _validate_closed_manifest_keys(manifest)
    missing = [name for name, _ in _MANIFEST_REQUIRED_FIELDS if name not in manifest]
    if missing:
        raise MongrelKVSecurityError(f"Manifest missing required field(s): {missing}")
    _check_i64(manifest["memory_id"], "memory_id")
    _check_i64(manifest["revision_id"], "revision_id")
    if manifest["parent_id"] is not None:
        _check_i64(manifest["parent_id"], "parent_id")
    _check_i64(manifest["lineage_id"], "lineage_id")

    ps = manifest["principal_scope"]
    if not isinstance(ps, (list, tuple)) or len(ps) != 2:
        raise MongrelKVSecurityError(
            f"Manifest field principal_scope must be [i64, i64], got {ps!r}"
        )
    _check_i64(ps[0], "principal_scope[0]")
    _check_i64(ps[1], "principal_scope[1]")

    _check_u64(manifest["policy_generation"], "policy_generation")
    _check_u64(manifest["transaction_generation"], "transaction_generation")
    _check_i64(manifest["valid_from_ts"], "valid_from_ts")
    _check_i64(manifest["valid_to_ts"], "valid_to_ts")

    for sfield in (
        "content_hash",
        "tokenizer_fingerprint",
        "embedder_fingerprint",
        "representation_kind",
        "model_fingerprint",
        "dtype",
        "quantization",
        "position_contract",
        "payload_reference",
        "checksum",
    ):
        if not isinstance(manifest[sfield], str):
            raise MongrelKVSecurityError(
                f"Manifest field {sfield} must be a string, got {manifest[sfield]!r}"
            )
    if manifest["adapter_fingerprint"] is not None and not isinstance(
        manifest["adapter_fingerprint"], str
    ):
        raise MongrelKVSecurityError(
            "Manifest field adapter_fingerprint must be string or null"
        )

    for pair_list_field in ("source_byte_ranges", "byte_token_map"):
        pl = manifest[pair_list_field]
        if not isinstance(pl, list):
            raise MongrelKVSecurityError(
                f"Manifest field {pair_list_field} must be a list of [u64, u64] pairs"
            )
        for idx, item in enumerate(pl):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise MongrelKVSecurityError(
                    f"Manifest field {pair_list_field}[{idx}] must be a 2-element pair"
                )
            _check_u64(item[0], f"{pair_list_field}[{idx}][0]")
            _check_u64(item[1], f"{pair_list_field}[{idx}][1]")

    tids = manifest["token_ids"]
    if not isinstance(tids, list):
        raise MongrelKVSecurityError("Manifest field token_ids must be a list of u32")
    for idx, tok in enumerate(tids):
        _check_u32(tok, f"token_ids[{idx}]")

    lset = manifest["layer_set"]
    if not isinstance(lset, list):
        raise MongrelKVSecurityError("Manifest field layer_set must be a list of u16")
    for idx, lid in enumerate(lset):
        _check_u16(lid, f"layer_set[{idx}]")

    shp = manifest["shape"]
    if not isinstance(shp, list):
        raise MongrelKVSecurityError("Manifest field shape must be a list of u64")
    for idx, dim in enumerate(shp):
        _check_u64(dim, f"shape[{idx}]")

    # Optional fields
    for u32_opt in ("manifest_schema", "n_pos", "tmax", "captured_token_origin"):
        if u32_opt in manifest and manifest[u32_opt] is not None:
            _check_u32(manifest[u32_opt], u32_opt)

    for str_opt in (
        "manifest_hmac_hex",
        "prefix_token_sha256",
        "separator",
        "family",
        "question_sha256",
        "system_prompt_sha256",
        "rank0_chunk_id",
    ):
        if (
            str_opt in manifest
            and manifest[str_opt] is not None
            and not isinstance(manifest[str_opt], str)
        ):
            raise MongrelKVSecurityError(
                f"Manifest field {str_opt} must be string or null"
            )

    for bool_opt in ("enable_thinking", "chunk_layout_unknown"):
        if (
            bool_opt in manifest
            and manifest[bool_opt] is not None
            and not isinstance(manifest[bool_opt], bool)
        ):
            raise MongrelKVSecurityError(
                f"Manifest field {bool_opt} must be boolean or null"
            )

    if (
        "constituent_memory_ids" in manifest
        and manifest["constituent_memory_ids"] is not None
    ):
        cmids = manifest["constituent_memory_ids"]
        if not isinstance(cmids, list):
            raise MongrelKVSecurityError(
                "Manifest field constituent_memory_ids must be a list of i64"
            )
        for idx, cid in enumerate(cmids):
            _check_i64(cid, f"constituent_memory_ids[{idx}]")

    if "ordered_revisions" in manifest and manifest["ordered_revisions"] is not None:
        orevs = manifest["ordered_revisions"]
        if not isinstance(orevs, list):
            raise MongrelKVSecurityError(
                "Manifest field ordered_revisions must be a list"
            )
        for idx, item in enumerate(orevs):
            if not isinstance(item, Mapping):
                raise MongrelKVSecurityError(
                    f"ordered_revisions[{idx}] must be a JSON object"
                )
            extra_r = sorted(set(item.keys()) - _ORDERED_REVISION_ALLOWED_KEYS)
            if extra_r:
                raise MongrelKVSecurityError(
                    f"ordered_revisions[{idx}] has unknown key(s): {extra_r}"
                )
            missing_r = [k for k in _ORDERED_REVISION_KEYS if k not in item]
            if missing_r:
                raise MongrelKVSecurityError(
                    f"ordered_revisions[{idx}] missing required key(s): {missing_r}"
                )
            for rf in (
                "memory_id",
                "revision_id",
                "lineage_id",
                "valid_from_ts",
                "valid_to_ts",
                "repo_id",
            ):
                _check_i64(item[rf], f"ordered_revisions[{idx}].{rf}")
            if not isinstance(item["content_hash"], str):
                raise MongrelKVSecurityError(
                    f"ordered_revisions[{idx}].content_hash must be a string"
                )

    if "chunk_spans" in manifest and manifest["chunk_spans"] is not None:
        cspans = manifest["chunk_spans"]
        if not isinstance(cspans, list):
            raise MongrelKVSecurityError("Manifest field chunk_spans must be a list")
        for idx, item in enumerate(cspans):
            if not isinstance(item, Mapping):
                raise MongrelKVSecurityError(
                    f"chunk_spans[{idx}] must be a JSON object"
                )
            extra_s = sorted(set(item.keys()) - _CHUNK_SPAN_ALLOWED_KEYS)
            if extra_s:
                raise MongrelKVSecurityError(
                    f"chunk_spans[{idx}] has unknown key(s): {extra_s}"
                )
            missing_s = [k for k in _CHUNK_SPAN_KEYS if k not in item]
            if missing_s:
                raise MongrelKVSecurityError(
                    f"chunk_spans[{idx}] missing required key(s): {missing_s}"
                )
            if not isinstance(item["id"], str):
                raise MongrelKVSecurityError(f"chunk_spans[{idx}].id must be a string")
            _check_u32(item["start"], f"chunk_spans[{idx}].start")
            _check_u32(item["end"], f"chunk_spans[{idx}].end")

    if "base_fingerprint" in manifest and manifest["base_fingerprint"] is not None:
        bfp = manifest["base_fingerprint"]
        if not isinstance(bfp, Mapping):
            raise MongrelKVSecurityError(
                "manifest.base_fingerprint must be a JSON object"
            )
        extra_b = sorted(set(bfp.keys()) - _BASE_FINGERPRINT_ALLOWED_KEYS)
        if extra_b:
            raise MongrelKVSecurityError(
                f"manifest.base_fingerprint has unknown key(s): {extra_b}"
            )
        if bfp.get("schema") is not None and (
            not isinstance(bfp["schema"], str)
            or bfp["schema"] not in SUPPORTED_BASE_FINGERPRINT_SCHEMAS
        ):
            raise MongrelKVSecurityError(
                f"manifest.base_fingerprint has unsupported schema {bfp.get('schema')!r}"
            )
        for sf in ("base_model_name_or_path", "rotation_kind"):
            if bfp.get(sf) is not None and not isinstance(bfp[sf], str):
                raise MongrelKVSecurityError(
                    f"manifest.base_fingerprint.{sf} must be a string"
                )
        for hf in ("vo_basis_sha256", "rotation_sha256"):
            if bfp.get(hf) is not None:
                _normalize_hex_digest(bfp[hf], f"manifest.base_fingerprint.{hf}")
        if bfp.get("is_oscar_rv_folded") is not None and not isinstance(
            bfp["is_oscar_rv_folded"], bool
        ):
            raise MongrelKVSecurityError(
                "manifest.base_fingerprint.is_oscar_rv_folded must be a boolean"
            )
        if bfp.get("rotation_layers") is not None:
            rl = bfp["rotation_layers"]
            if not isinstance(rl, list):
                raise MongrelKVSecurityError(
                    "manifest.base_fingerprint.rotation_layers must be a list of u32"
                )
            for idx, lid in enumerate(rl):
                _check_u32(lid, f"manifest.base_fingerprint.rotation_layers[{idx}]")


def canonical_manifest_signing_bytes(manifest: Mapping[str, Any]) -> bytes:
    """Serialize `MemoryPageManifest` matching Mindfall Rust `serde_json::to_vec` byte-for-byte.

    Strictly rejects unknown top-level or nested keys, missing required fields, or
    wrong types so unsigned/malformed fields can never pass signing or verification.
    """
    _validate_closed_manifest_schema(manifest)
    ordered: Dict[str, Any] = {}
    for name, default in _MANIFEST_REQUIRED_FIELDS:
        val = manifest.get(name, default)
        if name == "principal_scope" and isinstance(val, tuple):
            val = list(val)
        ordered[name] = val
    for name, mode in _MANIFEST_OPTIONAL_FIELDS:
        val = manifest.get(name)
        if mode == "opt":
            if val is not None:
                ordered[name] = val
        elif mode == "bool_true":
            if val is True:
                ordered[name] = True
            elif val not in (None, False):
                raise MongrelKVSecurityError(
                    f"Manifest field {name} must be boolean, got {val!r}"
                )
        elif mode == "nonempty_list":
            if val:
                ordered[name] = list(val)
        elif mode == "ordered_revisions":
            if val:
                revs = []
                for item in val:
                    if not isinstance(item, Mapping):
                        raise MongrelKVSecurityError(
                            "ordered_revisions entries must be JSON objects"
                        )
                    extra_r = sorted(set(item.keys()) - _ORDERED_REVISION_ALLOWED_KEYS)
                    if extra_r:
                        raise MongrelKVSecurityError(
                            f"ordered_revisions entry has unknown key(s): {extra_r}"
                        )
                    revs.append({k: item[k] for k in _ORDERED_REVISION_KEYS})
                ordered[name] = revs
        elif mode == "chunk_spans":
            if val:
                spans = []
                for item in val:
                    if not isinstance(item, Mapping):
                        raise MongrelKVSecurityError(
                            "chunk_spans entries must be JSON objects"
                        )
                    extra_s = sorted(set(item.keys()) - _CHUNK_SPAN_ALLOWED_KEYS)
                    if extra_s:
                        raise MongrelKVSecurityError(
                            f"chunk_spans entry has unknown key(s): {extra_s}"
                        )
                    spans.append({k: item[k] for k in _CHUNK_SPAN_KEYS})
                ordered[name] = spans
        elif mode == "base_fingerprint":
            if val is not None:
                if not isinstance(val, Mapping):
                    raise MongrelKVSecurityError(
                        "manifest.base_fingerprint must be a BaseFingerprint JSON object"
                    )
                extra_b = sorted(set(val.keys()) - _BASE_FINGERPRINT_ALLOWED_KEYS)
                if extra_b:
                    raise MongrelKVSecurityError(
                        f"manifest.base_fingerprint has unknown key(s): {extra_b}"
                    )
                bfp: Dict[str, Any] = {}
                for k in _BASE_FINGERPRINT_KEYS:
                    if k in val and val[k] is not None:
                        bfp[k] = val[k]
                ordered[name] = bfp
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def sign_manifest_hmac(manifest: Mapping[str, Any], key: Union[bytes, str]) -> str:
    """Compute lowercase 64-char hex HMAC-SHA256 matching Mindfall `MemoryPageManifest::sign_hmac`."""
    key_bytes = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    if not key_bytes:
        raise MongrelKVValidationError("Manifest HMAC key must not be empty")
    msg = canonical_manifest_signing_bytes(manifest)
    return hmac.new(key_bytes, msg, hashlib.sha256).hexdigest()


def verify_manifest_hmac(manifest: Mapping[str, Any], key: Union[bytes, str]) -> str:
    """Verify `manifest_hmac_hex` in constant time; fail closed if missing or invalid."""
    key_bytes = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    if not key_bytes:
        raise MongrelKVValidationError("Manifest HMAC key must not be empty")
    if not isinstance(manifest, Mapping):
        raise MongrelKVSecurityError("Manifest must be a JSON object")
    tag = manifest.get("manifest_hmac_hex")
    if not isinstance(tag, str) or not tag.strip():
        raise MongrelKVSecurityError("Manifest missing required manifest_hmac_hex")
    tag_norm = _normalize_hex_digest(tag, "manifest.manifest_hmac_hex")
    expected = sign_manifest_hmac(manifest, key_bytes)
    if not hmac.compare_digest(tag_norm, expected):
        raise MongrelKVIntegrityError("Manifest HMAC-SHA256 authentication failed")
    return expected


def compute_base_vo_fingerprint(
    model_dir: Union[str, Path],
    *,
    max_bytes_per_tensor: Optional[int] = None,
) -> Optional[str]:
    """Compute Mindfall V/O basis SHA-256 over global Q/K/V/O weights in a local model dir.

    Opens `model.safetensors.index.json`, `config.json`, and all shard `.safetensors`
    files via descriptor-pinned `O_NOFOLLOW` confined opens, failing closed with
    `MongrelKVSecurityError` on escaping paths, symlinks, or malformed metadata.
    Returns `None` only when `model_dir` is not an existing directory or contains
    neither a safetensors index nor any `*.safetensors` file.
    """
    root = Path(model_dir)
    if not root.is_dir():
        return None
    index_path = root / "model.safetensors.index.json"
    shard_to_tensors: Dict[str, List[str]] = {}
    if _path_exists_no_follow(index_path):
        idx_raw, _ = _read_confined_file(
            root, "model.safetensors.index.json", MAX_MANIFEST_BYTES
        )
        try:
            idx_obj = json.loads(idx_raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise MongrelKVSecurityError(
                f"Malformed model.safetensors.index.json in {root}: {exc}"
            ) from exc
        if not isinstance(idx_obj, dict) or not isinstance(
            idx_obj.get("weight_map"), dict
        ):
            raise MongrelKVSecurityError(
                f"model.safetensors.index.json in {root} missing valid object 'weight_map'"
            )
        wmap = idx_obj["weight_map"]
        if not wmap:
            raise MongrelKVSecurityError(
                f"model.safetensors.index.json in {root} has empty 'weight_map'"
            )
        vo_names = sorted(k for k in wmap if _VO_WEIGHT_NAME_RE.search(str(k)))
        if not vo_names:
            vo_names = sorted(str(k) for k in wmap)[:8]
        for tname in vo_names:
            rel_shard = wmap[tname]
            if not isinstance(rel_shard, str) or not rel_shard:
                raise MongrelKVSecurityError(
                    f"Invalid shard path for tensor {tname!r} in model.safetensors.index.json"
                )
            # Fail closed on traversal / escaping paths without imposing the 256 MiB page-blob cap!
            # Real multi-shard model .safetensors files routinely exceed 4-5 GiB; descriptor-pinned
            # O_NOFOLLOW + S_ISREG confinement is enforced below by _open_confined_regular_fd.
            _validate_confined_rel_parts(rel_shard)
            shard_to_tensors.setdefault(rel_shard, []).append(tname)
    else:
        st_names = sorted(
            entry.name
            for entry in root.iterdir()
            if entry.name.endswith(".safetensors")
        )
        if not st_names:
            return None
        for name in st_names:
            shard_to_tensors[name] = []

    h = hashlib.sha256()
    cfg_path = root / "config.json"
    if _path_exists_no_follow(cfg_path):
        cfg_bytes, _ = _read_confined_file(root, "config.json", MAX_MANIFEST_BYTES)
        h.update(b"config:")
        h.update(cfg_bytes)

    hashed_any = False
    for rel_shard in sorted(shard_to_tensors.keys()):
        fd = _open_confined_regular_fd(root, rel_shard)
        try:
            st_buf = os.fstat(fd)
            file_size = int(st_buf.st_size)
            if file_size > MAX_MODEL_SHARD_BYTES:
                raise MongrelKVSecurityError(
                    f"Model shard {rel_shard!r} size {file_size} exceeds {MAX_MODEL_SHARD_BYTES}-byte ceiling"
                )
            f = os.fdopen(fd, "rb")
        except Exception:
            os.close(fd)
            raise
        with f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise MongrelKVSecurityError(
                    f"Truncated safetensors header length in shard {rel_shard!r}"
                )
            hdr_len = int(struct.unpack("<Q", raw_len)[0])
            if hdr_len <= 0 or hdr_len > 64 * 1024 * 1024 or 8 + hdr_len > file_size:
                raise MongrelKVSecurityError(
                    f"Invalid safetensors header length {hdr_len} in shard {rel_shard!r}"
                )
            hdr_bytes = f.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                raise MongrelKVSecurityError(
                    f"Truncated safetensors JSON header in shard {rel_shard!r}"
                )
            try:
                hdr = json.loads(hdr_bytes.decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                raise MongrelKVSecurityError(
                    f"Malformed safetensors JSON header in shard {rel_shard!r}: {exc}"
                ) from exc
            if not isinstance(hdr, dict):
                raise MongrelKVSecurityError(
                    f"Safetensors header in shard {rel_shard!r} must be a JSON object"
                )
            data_base = 8 + hdr_len
            targets = shard_to_tensors[rel_shard]
            if not targets:
                all_keys = [k for k in hdr.keys() if k != "__metadata__"]
                targets = sorted(
                    k for k in all_keys if _VO_WEIGHT_NAME_RE.search(str(k))
                )
                if not targets:
                    targets = sorted(all_keys)[:8]
            for tname in sorted(targets):
                meta = hdr.get(tname)
                if not isinstance(meta, dict):
                    raise MongrelKVSecurityError(
                        f"Missing or malformed tensor metadata {tname!r} in shard {rel_shard!r}"
                    )
                offs = meta.get("data_offsets")
                if (
                    not isinstance(offs, list)
                    or len(offs) != 2
                    or isinstance(offs[0], bool)
                    or isinstance(offs[1], bool)
                    or not isinstance(offs[0], int)
                    or not isinstance(offs[1], int)
                ):
                    raise MongrelKVSecurityError(
                        f"Malformed data_offsets for tensor {tname!r} in shard {rel_shard!r}"
                    )
                st_off, en_off = offs[0], offs[1]
                if st_off < 0 or en_off < st_off or data_base + en_off > file_size:
                    raise MongrelKVSecurityError(
                        f"Out-of-bounds data_offsets [{st_off}, {en_off}] for tensor {tname!r} in shard {rel_shard!r}"
                    )
                f.seek(data_base + st_off)
                h.update(tname.encode("utf-8"))
                h.update(str(meta.get("dtype", "")).encode("utf-8"))
                h.update(json.dumps(meta.get("shape", [])).encode("utf-8"))
                h.update(struct.pack("<QQ", st_off, en_off))
                total_len = en_off - st_off
                remaining = (
                    min(int(max_bytes_per_tensor), total_len)
                    if max_bytes_per_tensor is not None
                    else total_len
                )
                while remaining > 0:
                    chunk = f.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise MongrelKVSecurityError(
                            f"Unexpected EOF reading tensor {tname!r} in shard {rel_shard!r}"
                        )
                    h.update(chunk)
                    remaining -= len(chunk)
                hashed_any = True
    if not hashed_any:
        raise MongrelKVSecurityError(
            f"Safetensors model directory {root} contained no hashable weight tensors"
        )
    return h.hexdigest()


def _validate_base_fingerprint_obj(
    obj: Any, source: str, *, require_schema: bool = True
) -> Dict[str, Any]:
    """Strictly validate a `mindfall_base_fingerprint.json` or nested `base_fingerprint` object."""
    if not isinstance(obj, Mapping):
        raise MongrelKVSecurityError(f"{source} must be a JSON object")
    extra = sorted(set(obj.keys()) - _BASE_FINGERPRINT_ALLOWED_KEYS)
    if extra:
        raise MongrelKVSecurityError(f"{source} contains unknown field(s): {extra}")
    schema = obj.get("schema")
    if schema is None:
        if require_schema:
            raise MongrelKVSecurityError(f"{source} missing required schema field")
    elif schema not in SUPPORTED_BASE_FINGERPRINT_SCHEMAS:
        raise MongrelKVSecurityError(f"Unsupported {source} schema {schema!r}")
    if "is_oscar_rv_folded" in obj and obj["is_oscar_rv_folded"] is not None:
        if not isinstance(obj["is_oscar_rv_folded"], bool):
            raise MongrelKVSecurityError(
                f"{source}.is_oscar_rv_folded must be a boolean, got {type(obj['is_oscar_rv_folded']).__name__}"
            )
    if obj.get("vo_basis_sha256") is not None:
        _normalize_hex_digest(obj["vo_basis_sha256"], f"{source}.vo_basis_sha256")
    if obj.get("rotation_sha256") is not None:
        _normalize_hex_digest(obj["rotation_sha256"], f"{source}.rotation_sha256")
    if obj.get("rotation_layers") is not None:
        rl = obj["rotation_layers"]
        if not isinstance(rl, list) or any(
            isinstance(x, bool) or not isinstance(x, int) for x in rl
        ):
            raise MongrelKVSecurityError(
                f"{source}.rotation_layers must be a list of integers"
            )
    return dict(obj)


def read_base_fingerprint(model_dir: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Read `mindfall_base_fingerprint.json` from `model_dir`, failing closed if malformed or symlinked."""
    fp_path = Path(model_dir) / BASE_FINGERPRINT_FILENAME
    try:
        st = os.lstat(fp_path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise MongrelKVSecurityError(
            f"Cannot stat {BASE_FINGERPRINT_FILENAME}: {exc}"
        ) from exc
    if stat.S_ISLNK(st.st_mode):
        raise MongrelKVSecurityError(
            f"Refusing symlinked {BASE_FINGERPRINT_FILENAME}: {fp_path}"
        )
    if not stat.S_ISREG(st.st_mode):
        raise MongrelKVSecurityError(
            f"{BASE_FINGERPRINT_FILENAME} is not a regular file: {fp_path}"
        )
    raw = _read_bounded_regular_file(fp_path, MAX_MANIFEST_BYTES)
    obj = parse_strict_json_object(raw, BASE_FINGERPRINT_FILENAME)
    return _validate_base_fingerprint_obj(
        obj, BASE_FINGERPRINT_FILENAME, require_schema=True
    )


def _require_posix_confinement_flags() -> Tuple[int, int, int]:
    o_nofollow = getattr(os, "O_NOFOLLOW", None)
    o_directory = getattr(os, "O_DIRECTORY", None)
    if o_nofollow is None or o_directory is None:
        raise MongrelKVSecurityError(
            "Descriptor-pinned O_NOFOLLOW/O_DIRECTORY confinement is unsupported on this platform"
        )
    o_cloexec = getattr(os, "O_CLOEXEC", 0)
    o_nonblock = getattr(os, "O_NONBLOCK", 0)
    return (
        os.O_RDONLY | o_directory | o_cloexec,
        os.O_RDONLY | o_nofollow | o_directory | o_cloexec,
        os.O_RDONLY | o_nofollow | o_nonblock | o_cloexec,
    )


def _validate_confined_rel_parts(raw_path: str) -> Tuple[str, ...]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise MongrelKVSecurityError("mongrel_kv_page path must be a non-empty string")
    if (
        "\x00" in raw_path
        or "\\" in raw_path
        or raw_path.startswith("~")
        or raw_path.startswith("/")
        or raw_path.endswith("/")
    ):
        raise MongrelKVSecurityError(
            f"mongrel_kv_page must be a safe relative path without '..': {raw_path!r}"
        )
    parts = raw_path.split("/")
    if not parts or any(seg in ("..", ".", "") for seg in parts):
        raise MongrelKVSecurityError(
            f"mongrel_kv_page must be a safe relative path without '..': {raw_path!r}"
        )
    return tuple(parts)


def _resolve_positive_byte_limit(
    explicit: Optional[int],
    env_names: Sequence[str],
    default: int,
    *,
    param_name: str,
) -> int:
    """Resolve a positive byte ceiling from explicit kwarg > env var > default (fail closed)."""
    if explicit is not None:
        if (
            isinstance(explicit, bool)
            or not isinstance(explicit, int)
            or explicit <= 0
            or explicit > _MAX_CONFIGURABLE_BYTE_LIMIT
        ):
            raise MongrelKVValidationError(
                f"{param_name} must be a positive integer <= {_MAX_CONFIGURABLE_BYTE_LIMIT}, "
                f"got {explicit!r}"
            )
        return int(explicit)

    resolved_env: Optional[Tuple[str, int]] = None
    for name in env_names:
        raw = os.environ.get(name)
        if raw is None:
            continue
        if not _POSITIVE_INT_RE.fullmatch(raw):
            raise MongrelKVValidationError(
                f"Invalid {name}={raw!r}: expected a positive integer byte count"
            )
        val = int(raw)
        if val <= 0 or val > _MAX_CONFIGURABLE_BYTE_LIMIT:
            raise MongrelKVValidationError(
                f"Invalid {name}={raw!r}: must be in 1..={_MAX_CONFIGURABLE_BYTE_LIMIT}"
            )
        if resolved_env is not None and resolved_env[1] != val:
            raise MongrelKVValidationError(
                f"Conflicting byte limit env vars {resolved_env[0]}={resolved_env[1]} "
                f"and {name}={val}"
            )
        resolved_env = (name, val)

    if resolved_env is not None:
        return resolved_env[1]

    if (
        isinstance(default, bool)
        or not isinstance(default, int)
        or default <= 0
        or default > _MAX_CONFIGURABLE_BYTE_LIMIT
    ):
        raise MongrelKVValidationError(
            f"{param_name} default must be a positive integer <= {_MAX_CONFIGURABLE_BYTE_LIMIT}, "
            f"got {default!r}"
        )
    return int(default)


def resolve_max_blob_bytes(max_blob_bytes: Optional[int] = None) -> int:
    """Resolve effective MKKV blob byte cap (kwarg > MONGRELKV_MAX_BLOB_BYTES > default)."""
    return _resolve_positive_byte_limit(
        max_blob_bytes,
        ("MONGRELKV_MAX_BLOB_BYTES",),
        MAX_MONGREL_KV_BLOB_BYTES,
        param_name="max_blob_bytes",
    )


def resolve_max_decoded_bytes(max_decoded_bytes: Optional[int] = None) -> int:
    """Resolve effective MKKV decoded FP32 byte cap (kwarg > MONGRELKV_MAX_DECODED_BYTES > default)."""
    return _resolve_positive_byte_limit(
        max_decoded_bytes,
        ("MONGRELKV_MAX_DECODED_BYTES",),
        MAX_DECODED_BYTES,
        param_name="max_decoded_bytes",
    )


def _blob_limit_override_hint(required_bytes: Optional[int] = None) -> str:
    if required_bytes is not None:
        if required_bytes > _MAX_CONFIGURABLE_BYTE_LIMIT:
            return f"exceeds hard maximum {_MAX_CONFIGURABLE_BYTE_LIMIT} bytes"
        return (
            f"set MONGRELKV_MAX_BLOB_BYTES to at least {required_bytes} "
            f"or pass max_blob_bytes={required_bytes} to override"
        )
    return _BLOB_LIMIT_OVERRIDE_HINT


def _decoded_limit_override_hint(required_bytes: Optional[int] = None) -> str:
    if required_bytes is not None:
        if required_bytes > _MAX_CONFIGURABLE_BYTE_LIMIT:
            return f"exceeds hard maximum {_MAX_CONFIGURABLE_BYTE_LIMIT} bytes"
        return (
            f"set MONGRELKV_MAX_DECODED_BYTES to at least {required_bytes} "
            f"or pass max_decoded_bytes={required_bytes} to override"
        )
    return _DECODED_LIMIT_OVERRIDE_HINT


def _format_ceiling_error(
    msg: str,
    override_hint: Optional[Union[str, Any]],
    *,
    required_bytes: Optional[int] = None,
) -> str:
    if override_hint:
        hint = (
            override_hint(required_bytes)
            if callable(override_hint)
            else override_hint
        )
        if hint:
            return f"{msg} ({hint})"
    return msg


def _read_fd_bounded_regular(
    fd: int,
    max_bytes: int,
    label: str,
    *,
    override_hint: Optional[str] = None,
) -> bytes:
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVSecurityError(f"Path is not a regular file: {label}")
        if st.st_size > max_bytes:
            hint = (
                _blob_limit_override_hint(st.st_size)
                if override_hint == _BLOB_LIMIT_OVERRIDE_HINT
                else override_hint
            )
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"File {label} size {st.st_size} exceeds {max_bytes}-byte ceiling",
                    hint,
                    required_bytes=st.st_size,
                )
            )
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"File {label} exceeded {max_bytes}-byte ceiling during read",
                override_hint,
            )
        )
    return data


def _open_confined_parent_dirfd(
    allowed_dir: Union[str, Path], raw_path: str
) -> Tuple[int, str, Path]:
    """Open trusted `allowed_dir` directly and walk intermediate components via openat(O_NOFOLLOW)."""
    root_dir_flags, step_dir_flags, _ = _require_posix_confinement_flags()
    parts = _validate_confined_rel_parts(raw_path)
    try:
        dir_fd = os.open(str(allowed_dir), root_dir_flags)
    except OSError as exc:
        raise MongrelKVSecurityError(
            f"Allowed MongrelKV directory cannot be opened: {allowed_dir}"
        ) from exc
    try:
        st_root = os.fstat(dir_fd)
        if not stat.S_ISDIR(st_root.st_mode):
            raise MongrelKVSecurityError(
                f"Allowed MongrelKV path is not a directory: {allowed_dir}"
            )
        for comp in parts[:-1]:
            try:
                next_fd = os.open(comp, step_dir_flags, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EACCES):
                    raise MongrelKVSecurityError(
                        f"Refusing symlink or non-directory component in path: {raw_path!r}"
                    ) from exc
                raise MongrelKVSecurityError(
                    f"MongrelKV page path component not found: {raw_path!r}"
                ) from exc
            os.close(dir_fd)
            dir_fd = next_fd
        display_path = Path(allowed_dir).resolve() / Path(*parts)
        out_fd = dir_fd
        dir_fd = -1
        return out_fd, parts[-1], display_path
    finally:
        if dir_fd >= 0:
            os.close(dir_fd)


def _read_confined_leaf(
    parent_fd: int,
    leaf_name: str,
    max_bytes: int,
    label: str,
    *,
    optional: bool = False,
    override_hint: Optional[str] = None,
) -> Optional[bytes]:
    _, _, leaf_flags = _require_posix_confinement_flags()
    try:
        fd = os.open(leaf_name, leaf_flags, dir_fd=parent_fd)
    except FileNotFoundError:
        if optional:
            return None
        raise MongrelKVSecurityError(f"MongrelKV file not found: {label}") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {label}"
            ) from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR, errno.EACCES):
            raise MongrelKVSecurityError(
                f"Path is not a readable regular file: {label}"
            ) from exc
        raise MongrelKVValidationError(f"Cannot open {label}: {exc}") from exc
    return _read_fd_bounded_regular(
        fd, max_bytes, label, override_hint=override_hint
    )


def _read_confined_file(
    allowed_dir: Union[str, Path], raw_path: str, max_bytes: int
) -> Tuple[bytes, Path]:
    parent_fd, leaf, display_path = _open_confined_parent_dirfd(allowed_dir, raw_path)
    try:
        data = _read_confined_leaf(parent_fd, leaf, max_bytes, raw_path, optional=False)
        assert data is not None
        return data, display_path
    finally:
        os.close(parent_fd)


def _open_confined_regular_fd(allowed_dir: Union[str, Path], raw_path: str) -> int:
    """Open a regular file inside `allowed_dir` via descriptor-pinned `O_NOFOLLOW` + `fstat(S_ISREG)`."""
    _, _, leaf_flags = _require_posix_confinement_flags()
    parent_fd, leaf, _ = _open_confined_parent_dirfd(allowed_dir, raw_path)
    try:
        try:
            fd = os.open(leaf, leaf_flags, dir_fd=parent_fd)
        except FileNotFoundError:
            raise MongrelKVSecurityError(
                f"MongrelKV file not found: {raw_path!r}"
            ) from None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise MongrelKVSecurityError(
                    f"Refusing to open symlinked file: {raw_path!r}"
                ) from exc
            raise MongrelKVSecurityError(
                f"Path is not a readable regular file: {raw_path!r} ({exc})"
            ) from exc
    finally:
        os.close(parent_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVSecurityError(f"Path is not a regular file: {raw_path!r}")
    except Exception:
        os.close(fd)
        raise
    return fd


def resolve_mongrelkv_page_path(
    raw_path: str,
    allowed_dir: Union[str, Path],
    *,
    max_blob_bytes: Optional[int] = None,
) -> Path:
    """Validate an untrusted HTTP/API page path strictly inside `allowed_dir` via openat (fail closed)."""
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    parent_fd, leaf, display_path = _open_confined_parent_dirfd(allowed_dir, raw_path)
    _, _, leaf_flags = _require_posix_confinement_flags()
    fd = -1
    try:
        try:
            fd = os.open(leaf, leaf_flags, dir_fd=parent_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise MongrelKVSecurityError(
                    f"Refusing symlink in MongrelKV page path: {raw_path!r}"
                ) from exc
            if exc.errno in (errno.ENXIO, errno.EISDIR, errno.EACCES):
                raise MongrelKVSecurityError(
                    f"MongrelKV page path is not a regular file: {raw_path!r}"
                ) from exc
            raise MongrelKVSecurityError(
                f"MongrelKV page file not found: {raw_path!r}"
            ) from exc
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVSecurityError(
                f"MongrelKV page path is not a regular file: {raw_path!r}"
            )
        if st.st_size <= 0 or st.st_size > eff_max_blob:
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"MongrelKV page file size {st.st_size} outside [1, {eff_max_blob}]",
                    _blob_limit_override_hint(st.st_size)
                    if st.st_size > eff_max_blob
                    else None,
                )
            )
        return display_path
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(parent_fd)


def _read_bounded_regular_file(
    path: Path,
    max_bytes: int,
    *,
    override_hint: Optional[str] = None,
) -> bytes:
    """Atomically open with O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC, fstat S_ISREG, and bound read."""
    _, _, leaf_flags = _require_posix_confinement_flags()
    try:
        fd = os.open(str(path), leaf_flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {path}"
            ) from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR):
            raise MongrelKVSecurityError(f"Path is not a regular file: {path}") from exc
        raise MongrelKVValidationError(f"Cannot open {path}: {exc}") from exc
    return _read_fd_bounded_regular(
        fd, max_bytes, str(path), override_hint=override_hint
    )


_LOCAL_MODEL_FP_CACHE: Dict[
    Tuple[str, Tuple[Tuple[str, int, int], ...]], Tuple[Optional[str], Optional[bool]]
] = {}


def _resolve_local_model_provenance(
    model_path: Optional[Union[str, Path]],
) -> Tuple[Optional[str], Optional[bool]]:
    """Return cached `(vo_basis_sha256, is_oscar_rv_folded)` from local model dir."""
    if model_path is None:
        return None, None
    p = Path(model_path)
    if not p.is_dir():
        return None, None
    try:
        root = p.resolve(strict=True)
    except OSError:
        return None, None
    fp_file = root / BASE_FINGERPRINT_FILENAME
    fp_exists = _path_exists_no_follow(fp_file)
    sig_items: List[Tuple[str, int, int]] = []
    if fp_exists:
        st = os.lstat(fp_file)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            # Delegate immediately to read_base_fingerprint so symlinks/FIFOs fail closed.
            read_base_fingerprint(root)
        sig_items.append((BASE_FINGERPRINT_FILENAME, st.st_size, st.st_mtime_ns))
    else:
        cacheable = True
        for name in ("config.json", "model.safetensors.index.json"):
            cand = root / name
            if _path_exists_no_follow(cand):
                st = os.lstat(cand)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    cacheable = False
                    break
                sig_items.append((name, st.st_size, st.st_mtime_ns))
        if cacheable:
            for sf in sorted(
                entry for entry in root.iterdir() if entry.name.endswith(".safetensors")
            ):
                st = os.lstat(sf)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    cacheable = False
                    break
                sig_items.append((sf.name, st.st_size, st.st_mtime_ns))
        if not cacheable:
            # Delegate immediately to compute_base_vo_fingerprint so symlinks fail closed.
            return compute_base_vo_fingerprint(root), None
    cache_key = (str(root), tuple(sig_items))
    if cache_key in _LOCAL_MODEL_FP_CACHE:
        return _LOCAL_MODEL_FP_CACHE[cache_key]

    result_fp: Optional[str] = None
    result_folded: Optional[bool] = None
    if fp_exists:
        obj = read_base_fingerprint(root)
        if obj is not None:
            for key in ("vo_basis_sha256", "base_fingerprint", "model_fingerprint"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    result_fp = _normalize_fingerprint_value(val, key)
                    break
            if result_fp is None:
                raise MongrelKVSecurityError(
                    f"{BASE_FINGERPRINT_FILENAME} missing vo_basis_sha256/base_fingerprint"
                )
            if "is_oscar_rv_folded" in obj and obj["is_oscar_rv_folded"] is not None:
                result_folded = bool(obj["is_oscar_rv_folded"])
    else:
        result_fp = compute_base_vo_fingerprint(root)

    if len(_LOCAL_MODEL_FP_CACHE) >= 32:
        _LOCAL_MODEL_FP_CACHE.pop(next(iter(_LOCAL_MODEL_FP_CACHE)))
    _LOCAL_MODEL_FP_CACHE[cache_key] = (result_fp, result_folded)
    return result_fp, result_folded


def resolve_local_model_base_fingerprint(
    model_path: Optional[Union[str, Path]],
) -> Optional[str]:
    """Return cached local model base/VO fingerprint from `mindfall_base_fingerprint.json` or `.safetensors`."""
    local_fp, _ = _resolve_local_model_provenance(model_path)
    return local_fp


def verify_local_model_base_fingerprint(
    loaded_page: "LoadedMongrelKVPage",
    model_path: Optional[Union[str, Path]],
    *,
    expected_base_fingerprint: Optional[Union[str, bytes]] = None,
    expected_is_oscar_rv_folded: Optional[bool] = None,
    fallback_model_path: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Always enforce local model `mindfall_base_fingerprint.json`/safetensors V/O basis & fold state.

    When the local serving model directory provides a V/O basis fingerprint (companion
    `mindfall_base_fingerprint.json` or `.safetensors` weights), manifest-less pages and
    pages lacking authenticated `manifest.base_fingerprint.vo_basis_sha256` (or mismatching
    `is_oscar_rv_folded`) fail closed with `MongrelKVSecurityError`.
    """
    local_fp, local_folded = _resolve_local_model_provenance(model_path)
    if local_fp is None and fallback_model_path is not None:
        local_fp, local_folded = _resolve_local_model_provenance(fallback_model_path)
    if expected_is_oscar_rv_folded is not None and not isinstance(
        expected_is_oscar_rv_folded, bool
    ):
        raise MongrelKVSecurityError("expected_is_oscar_rv_folded must be a boolean")
    if local_fp is None:
        if expected_is_oscar_rv_folded is not None and (
            loaded_page.is_oscar_rv_folded is not expected_is_oscar_rv_folded
        ):
            raise MongrelKVSecurityError(
                "MongrelKV page is_oscar_rv_folded does not match expected fold state"
            )
        return None
    if expected_base_fingerprint is not None:
        exp_norm = _normalize_hex_digest(
            expected_base_fingerprint, "expected_base_fingerprint"
        )
        if not hmac.compare_digest(exp_norm, local_fp):
            raise MongrelKVSecurityError(
                "Requested/configured base_fingerprint does not match local serving model fingerprint"
            )
    if loaded_page.base_fingerprint is None:
        raise MongrelKVSecurityError(
            "MongrelKV page missing authenticated base_fingerprint required to verify against local serving model"
        )
    page_fp = _normalize_hex_digest(
        loaded_page.base_fingerprint, "page.base_fingerprint"
    )
    if not hmac.compare_digest(page_fp, local_fp):
        raise MongrelKVSecurityError(
            "MongrelKV page base_fingerprint does not match local model fingerprint"
        )
    if local_folded is not None:
        if (
            expected_is_oscar_rv_folded is not None
            and expected_is_oscar_rv_folded is not local_folded
        ):
            raise MongrelKVSecurityError(
                "Requested/configured is_oscar_rv_folded does not match local serving model fold state"
            )
        if (
            loaded_page.is_oscar_rv_folded is None
            or loaded_page.is_oscar_rv_folded is not local_folded
        ):
            raise MongrelKVSecurityError(
                "MongrelKV page base_fingerprint.is_oscar_rv_folded missing or mismatches local serving model"
            )
    elif expected_is_oscar_rv_folded is not None and (
        loaded_page.is_oscar_rv_folded is not expected_is_oscar_rv_folded
    ):
        raise MongrelKVSecurityError(
            "MongrelKV page base_fingerprint.is_oscar_rv_folded mismatches expected fold state"
        )
    return local_fp


def extract_chat_system_prompt(messages: Sequence[Any]) -> str:
    """Extract canonical chat system prompt text (handling OpenAI text fragments; fail closed)."""
    parts: List[str] = []
    for msg in messages:
        if not isinstance(msg, Mapping) or msg.get("role") != "system":
            continue
        content = msg.get("content")
        if content is None:
            parts.append("")
        elif isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            frags: List[str] = []
            for item in content:
                if (
                    not isinstance(item, Mapping)
                    or item.get("type") != "text"
                    or not isinstance(item.get("text"), str)
                ):
                    raise MongrelKVSecurityError(
                        "System message content list must contain only text blocks for MongrelKV verification"
                    )
                frags.append(item["text"])
            parts.append("".join(frags))
        else:
            raise MongrelKVSecurityError(
                "System message content must be a string or list of text blocks"
            )
    return "\n".join(parts)


def verify_effective_system_prompt(
    loaded_page: "LoadedMongrelKVPage",
    system_prompt: Optional[str],
    *,
    expected_system_prompt_sha256: Optional[str] = None,
) -> None:
    """Always verify the effective system prompt SHA-256 against policy and page manifest."""
    effective_sha = compute_system_prompt_sha256(system_prompt)
    if expected_system_prompt_sha256 is not None:
        exp_sha = _normalize_hex_digest(
            expected_system_prompt_sha256, "expected_system_prompt_sha256"
        )
        if not hmac.compare_digest(effective_sha, exp_sha):
            raise MongrelKVSecurityError(
                "Effective system prompt SHA-256 does not match expected system_prompt_sha256"
            )
    if loaded_page.system_prompt_sha256 is not None:
        page_sha = _normalize_hex_digest(
            loaded_page.system_prompt_sha256, "manifest.system_prompt_sha256"
        )
        if not hmac.compare_digest(effective_sha, page_sha):
            raise MongrelKVSecurityError(
                "Effective system prompt SHA-256 does not match MongrelKV page system_prompt_sha256"
            )


def compute_prefix_cache_isolation_salt(
    tenant_id: str,
    page_sha256s: Sequence[str],
    *,
    system_prompt_sha256: Optional[str] = None,
    base_fingerprint: Optional[str] = None,
    pos_offset: int = 0,
) -> str:
    """Compute the exact `spec/SECURITY.md §5` cross-language prefix-cache isolation salt."""
    if not isinstance(tenant_id, str) or "\x00" in tenant_id:
        raise MongrelKVSecurityError(
            "cache salt tenant_id must be a string without NUL bytes"
        )
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
        or pos_offset > 0xFFFFFFFF
    ):
        raise MongrelKVValidationError(
            f"cache salt pos_offset must be uint32 (0..=4294967295), got {pos_offset!r}"
        )
    norm_sys = ""
    if system_prompt_sha256 is not None:
        if not isinstance(system_prompt_sha256, str) or "\x00" in system_prompt_sha256:
            raise MongrelKVSecurityError(
                "cache salt system_prompt_sha256 must be a string without NUL bytes"
            )
        norm_sys = system_prompt_sha256.strip().lower()
    norm_bfp = ""
    if base_fingerprint is not None:
        if not isinstance(base_fingerprint, str) or "\x00" in base_fingerprint:
            raise MongrelKVSecurityError(
                "cache salt base_fingerprint must be a string without NUL bytes"
            )
        norm_bfp = base_fingerprint.strip().lower()
    h = hashlib.sha256()
    h.update(b"mongrelkv:salt_v1:")
    h.update(tenant_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(struct.pack("<I", pos_offset))
    h.update(b"\x00")
    h.update(norm_sys.encode("utf-8"))
    h.update(b"\x00")
    h.update(norm_bfp.encode("utf-8"))
    for sha in page_sha256s:
        if not isinstance(sha, str) or "\x00" in sha:
            raise MongrelKVSecurityError(
                "cache salt page_sha256 must be a string without NUL bytes"
            )
        h.update(b"\x00")
        h.update(sha.strip().lower().encode("utf-8"))
    return f"{MONGRELKV_SALT_PREFIX}{h.hexdigest()}"


def escape_standard_cache_salt(salt: str) -> str:
    """Escape any standard request `cache_salt` attempting to spoof `mongrelkv:`."""
    if salt.startswith(MONGRELKV_SALT_PREFIX):
        return f"{STANDARD_SALT_ESCAPE_PREFIX}{salt}"
    return salt


def compute_mongrelkv_cache_key(
    *,
    model_key: Any,
    page_sha256: str,
    system_prompt_sha256: Optional[str] = None,
    base_fingerprint: Optional[str] = None,
    tenant_id: Optional[str] = None,
    pos_offset: int = 0,
) -> Tuple[Any, str]:
    """Build an isolated cache namespace key using the canonical `spec/SECURITY.md §5` salt."""
    salt = compute_prefix_cache_isolation_salt(
        tenant_id or "",
        [_normalize_hex_digest(page_sha256, "page_sha256")],
        system_prompt_sha256=(
            _normalize_hex_digest(system_prompt_sha256, "system_prompt_sha256")
            if system_prompt_sha256 is not None
            else None
        ),
        base_fingerprint=(
            _normalize_hex_digest(base_fingerprint, "base_fingerprint")
            if base_fingerprint is not None
            else None
        ),
        pos_offset=pos_offset,
    )
    return (model_key, salt)


@dataclass(frozen=True)
class LoadedMongrelKVPage:
    """Verified page loaded from disk along with its digests and optional manifest."""

    page: Any
    sha256: str
    crc32: int
    nbytes: int
    manifest: Optional[Dict[str, Any]] = None
    source_path: Optional[Path] = None

    @property
    def system_prompt_sha256(self) -> Optional[str]:
        if isinstance(self.manifest, Mapping):
            val = self.manifest.get("system_prompt_sha256")
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
        return None

    @property
    def base_fingerprint(self) -> Optional[str]:
        """Authenticated V/O basis digest (`manifest.base_fingerprint.vo_basis_sha256` ONLY)."""
        if isinstance(self.manifest, Mapping):
            bfp_obj = self.manifest.get("base_fingerprint")
            if isinstance(bfp_obj, Mapping):
                vo = bfp_obj.get("vo_basis_sha256")
                if isinstance(vo, str) and vo.strip():
                    return vo.strip().lower()
        return None

    @property
    def is_oscar_rv_folded(self) -> Optional[bool]:
        if isinstance(self.manifest, Mapping):
            bfp_obj = self.manifest.get("base_fingerprint")
            if isinstance(bfp_obj, Mapping):
                val = bfp_obj.get("is_oscar_rv_folded")
                if isinstance(val, bool):
                    return val
        return None

    @property
    def model_fingerprint(self) -> Optional[str]:
        env = getattr(self.page, "envelope", None)
        if isinstance(env, HybridEnvelope):
            return env.model_fingerprint.hex()
        if isinstance(self.manifest, Mapping):
            val = self.manifest.get("model_fingerprint")
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None

    @property
    def captured_token_origin(self) -> int:
        if isinstance(self.manifest, Mapping):
            val = self.manifest.get("captured_token_origin")
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise MongrelKVSecurityError(
                        f"manifest.captured_token_origin must be non-negative int, got {val!r}"
                    )
                return val
        return 0


def verify_page_security(
    raw_blob: Union[bytes, bytearray, memoryview],
    page: Any,
    *,
    manifest: Optional[Mapping[str, Any]] = None,
    raw_sidecar_bytes: Optional[bytes] = None,
    expected_crc32: Optional[Union[int, str]] = None,
    expected_sha256: Optional[str] = None,
    precomputed_sha256: Optional[str] = None,
    precomputed_crc32: Optional[Union[int, str]] = None,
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
    allow_mla_int4: bool = True,
    allow_mla_int4_fwht: Optional[bool] = None,
    allow_kv_int4_fwht: bool = True,
) -> Tuple[str, int]:
    """Enforce fail-closed CRC32, SHA-256, HMAC, manifest, system_prompt, and provenance checks."""
    from .chsp import CascadeStatePage
    from .mhsp import Qwen4StatePage
    from .mkkv import KvQuantKind, MongrelKVPage

    blob_sha256, blob_crc32 = verify_blob_digests(
        raw_blob,
        expected_sha256=expected_sha256,
        expected_crc32=expected_crc32,
        precomputed_sha256=precomputed_sha256,
        precomputed_crc32=precomputed_crc32,
    )

    if isinstance(page, MongrelKVPage):
        if page.is_mla:
            eff_allow_fwht = (
                allow_mla_int4 if allow_mla_int4_fwht is None else allow_mla_int4_fwht
            )
            for lv in page.layers:
                if lv.quant == KvQuantKind.INT4_G32 and not allow_mla_int4:
                    raise MongrelKVSecurityError(
                        f"MongrelKV generic_mla layer {lv.layer_id} uses int4_g32, "
                        "which is rejected by production MLA policy (allow_mla_int4=False)"
                    )
                if (
                    lv.quant
                    in (
                        KvQuantKind.MLA_INT4_G32_FWHT,
                        KvQuantKind.MLA_INT4_G32_FWHT_B512,
                    )
                    and not eff_allow_fwht
                ):
                    raise MongrelKVSecurityError(
                        f"MongrelKV generic_mla layer {lv.layer_id} uses {lv.quant.label}, "
                        "which is rejected by MLA INT4 policy (allow_mla_int4_fwht=False)"
                    )
        elif not allow_kv_int4_fwht:
            for lv in page.layers:
                if lv.quant in (
                    KvQuantKind.K_INT8_V_INT4_G32_FWHT,
                    KvQuantKind.K_INT4_V_INT4_G32_FWHT,
                ):
                    raise MongrelKVSecurityError(
                        f"MongrelKV layer {lv.layer_id} uses {lv.quant.label}, "
                        "which is rejected by KV FWHT policy (allow_kv_int4_fwht=False)"
                    )

    need_manifest_auth = (
        require_manifest
        or hmac_key is not None
        or require_checksum
        or expected_principal_scope is not None
        or min_policy_generation is not None
        or min_transaction_generation is not None
        or current_unix_ts is not None
    )
    if need_manifest_auth and manifest is None:
        raise MongrelKVSecurityError(
            "Sidecar manifest is required by security policy but absent"
        )

    if manifest is not None:
        _validate_closed_manifest_schema(manifest)
        if hmac_key is not None:
            verify_manifest_hmac(manifest, hmac_key)
        if "enable_thinking" in manifest:
            et = manifest["enable_thinking"]
            if et is not None and et is not False:
                raise MongrelKVSecurityError(
                    f"MongrelKV manifest enable_thinking must be false or null, got {et!r}"
                )
        if (
            "captured_token_origin" in manifest
            and manifest["captured_token_origin"] is not None
        ):
            cto = manifest["captured_token_origin"]
            if (
                isinstance(cto, bool)
                or not isinstance(cto, int)
                or cto < 0
                or cto > 0xFFFFFFFF
            ):
                raise MongrelKVSecurityError(
                    f"MongrelKV manifest captured_token_origin must be uint32, got {cto!r}"
                )

        # Mandatory page-digest binding whenever HMAC authentication or require_checksum is active.
        ch_raw = manifest.get("content_hash")
        chk_raw = manifest.get("checksum")
        has_ch = isinstance(ch_raw, str) and bool(ch_raw.strip())
        has_chk = isinstance(chk_raw, str) and bool(chk_raw.strip())
        if ch_raw is not None and not isinstance(ch_raw, str):
            raise MongrelKVSecurityError("manifest.content_hash must be a string")
        if chk_raw is not None and not isinstance(chk_raw, str):
            raise MongrelKVSecurityError("manifest.checksum must be a string")
        if hmac_key is not None or require_checksum:
            if not has_ch or not has_chk:
                raise MongrelKVSecurityError(
                    "Authenticated / checksum-required manifest must bind non-empty content_hash and checksum"
                )
        if has_ch or has_chk:
            want_raw = (
                _normalize_hex_digest(ch_raw, "manifest.content_hash")
                if has_ch
                else None
            )
            want_chk = (
                _normalize_hex_digest(chk_raw, "manifest.checksum")
                if has_chk
                else None
            )
            if raw_sidecar_bytes is None:
                if has_ch:
                    raise MongrelKVIntegrityError(
                        "MongrelKV manifest declares content_hash but sibling .raw payload is missing"
                    )
                raise MongrelKVIntegrityError(
                    "MongrelKV manifest declares combined checksum but sibling .raw payload is missing"
                )
            h_raw = hashlib.sha256(raw_sidecar_bytes)
            if want_raw is not None:
                if not hmac.compare_digest(h_raw.hexdigest(), want_raw):
                    raise MongrelKVIntegrityError(
                        "MongrelKV sibling .raw content_hash mismatch"
                    )
            if want_chk is not None:
                h_raw.update(b"\x01")
                h_raw.update(raw_blob)
                if not hmac.compare_digest(h_raw.hexdigest(), want_chk):
                    raise MongrelKVIntegrityError(
                        "MongrelKV manifest combined checksum mismatch"
                    )

        if manifest.get("base_fingerprint") is not None:
            bfp_val = manifest["base_fingerprint"]
            if not isinstance(bfp_val, Mapping):
                raise MongrelKVSecurityError(
                    "MongrelKV manifest.base_fingerprint must be a BaseFingerprint JSON object"
                )
            _validate_base_fingerprint_obj(
                bfp_val, "manifest.base_fingerprint", require_schema=False
            )

        if expected_principal_scope is not None:
            ps = manifest.get("principal_scope")
            if (
                not isinstance(ps, (list, tuple))
                or len(ps) != 2
                or tuple(ps) != tuple(expected_principal_scope)
            ):
                raise MongrelKVSecurityError(
                    f"Manifest principal_scope {ps!r} does not match authorized scope {expected_principal_scope!r}"
                )
        if min_policy_generation is not None:
            pg = manifest.get("policy_generation", 0)
            if (
                isinstance(pg, bool)
                or not isinstance(pg, int)
                or pg < min_policy_generation
            ):
                raise MongrelKVSecurityError(
                    f"Manifest policy_generation {pg!r} < required {min_policy_generation}"
                )
        if min_transaction_generation is not None:
            tg = manifest.get("transaction_generation", 0)
            if (
                isinstance(tg, bool)
                or not isinstance(tg, int)
                or tg < min_transaction_generation
            ):
                raise MongrelKVSecurityError(
                    f"Manifest transaction_generation {tg!r} < required {min_transaction_generation}"
                )
        if current_unix_ts is not None:
            vf = manifest.get("valid_from_ts", 0)
            vt = manifest.get("valid_to_ts", 0)
            if (
                isinstance(vf, bool)
                or isinstance(vt, bool)
                or not isinstance(vf, int)
                or not isinstance(vt, int)
                or current_unix_ts < vf
                or (vt > 0 and current_unix_ts > vt)
            ):
                raise MongrelKVSecurityError(
                    f"Manifest validity window [{vf}, {vt}] excludes timestamp {current_unix_ts}"
                )

        if isinstance(page, MongrelKVPage):
            rep_k = manifest.get("representation_kind")
            if isinstance(rep_k, str) and rep_k:
                if rep_k != "mongrel_kv":
                    raise MongrelKVSecurityError(
                        f"MongrelKV manifest representation_kind {rep_k!r} != 'mongrel_kv'"
                    )
            raw_ls = manifest.get("layer_set")
            if raw_ls is not None and raw_ls != []:
                if not isinstance(raw_ls, list) or any(
                    isinstance(x, bool) or not isinstance(x, int) for x in raw_ls
                ):
                    raise MongrelKVSecurityError(
                        "MongrelKV manifest layer_set must be a list of integers"
                    )
                if tuple(raw_ls) != page.layer_ids:
                    raise MongrelKVSecurityError(
                        "MongrelKV manifest layer_set does not match binary payload"
                    )
            if page.is_mixed_v2:
                exp_quants, exp_dtype = ("mixed_v2",), "mixed_v2"
            elif page.page_quant == KvQuantKind.BF16:
                exp_quants, exp_dtype = ("none", "bf16"), "bf16"
            elif page.page_quant == KvQuantKind.INT8_G32:
                exp_quants, exp_dtype = ("int8_g32",), "int8"
            else:
                exp_quants, exp_dtype = ("int4_g32",), "int4"
            mq = manifest.get("quantization")
            if isinstance(mq, str) and mq:
                if mq not in exp_quants:
                    raise MongrelKVSecurityError(
                        f"MongrelKV manifest quantization {mq!r} not in {exp_quants!r}"
                    )
            md = manifest.get("dtype")
            if isinstance(md, str) and md:
                if md != exp_dtype:
                    raise MongrelKVSecurityError(
                        f"MongrelKV manifest dtype {md!r} != {exp_dtype!r}"
                    )
            raw_shape = manifest.get("shape")
            if raw_shape is not None and raw_shape != []:
                exp_shape = [len(page.layers), page.n_tokens, page.n_kv_heads]
                if (
                    not isinstance(raw_shape, list)
                    or any(
                        isinstance(x, bool) or not isinstance(x, int) for x in raw_shape
                    )
                    or raw_shape != exp_shape
                ):
                    raise MongrelKVSecurityError(
                        f"MongrelKV manifest shape {raw_shape!r} != {exp_shape!r}"
                    )
        elif isinstance(page, (Qwen4StatePage, CascadeStatePage)):
            if manifest.get("captured_token_origin") not in (None, 0):
                raise MongrelKVSecurityError(
                    f"Hybrid manifest captured_token_origin must be 0, got {manifest.get('captured_token_origin')!r}"
                )
            exp_family = "qwen4" if isinstance(page, Qwen4StatePage) else "cascade"
            exp_rep = (
                "qwen4_hybrid_state"
                if isinstance(page, Qwen4StatePage)
                else "cascade_hybrid_state"
            )
            if manifest.get("family") is not None and manifest["family"] != exp_family:
                raise MongrelKVSecurityError(
                    f"Hybrid manifest family {manifest['family']!r} != {exp_family!r}"
                )
            rep_k = manifest.get("representation_kind")
            if isinstance(rep_k, str) and rep_k and rep_k != exp_rep:
                raise MongrelKVSecurityError(
                    f"Hybrid manifest representation_kind {rep_k!r} != {exp_rep!r}"
                )
            if manifest.get("n_pos") is not None:
                m_npos = manifest["n_pos"]
                if (
                    isinstance(m_npos, bool)
                    or not isinstance(m_npos, int)
                    or m_npos != page.envelope.n_pos
                ):
                    raise MongrelKVSecurityError(
                        f"Hybrid manifest n_pos {m_npos!r} != envelope {page.envelope.n_pos}"
                    )
            if manifest.get("tmax") is not None:
                m_tmax = manifest["tmax"]
                if (
                    isinstance(m_tmax, bool)
                    or not isinstance(m_tmax, int)
                    or m_tmax != page.envelope.tmax
                ):
                    raise MongrelKVSecurityError(
                        f"Hybrid manifest tmax {m_tmax!r} != envelope {page.envelope.tmax}"
                    )
            if manifest.get("prefix_token_sha256") is not None:
                want_pt = _normalize_hex_digest(
                    manifest["prefix_token_sha256"], "manifest.prefix_token_sha256"
                )
                if not hmac.compare_digest(
                    page.envelope.prefix_token_sha256.hex(), want_pt
                ):
                    raise MongrelKVSecurityError(
                        "Hybrid manifest prefix_token_sha256 does not match envelope"
                    )

    # Mandatory manifest provenance for system_prompt_sha256.
    m_sys = (
        manifest.get("system_prompt_sha256") if isinstance(manifest, Mapping) else None
    )
    if m_sys is not None:
        m_sys_norm = _normalize_hex_digest(m_sys, "manifest.system_prompt_sha256")
    else:
        m_sys_norm = None
    if require_system_prompt_sha256 or expected_system_prompt_sha256 is not None:
        if m_sys_norm is None:
            raise MongrelKVSecurityError(
                "MongrelKV page missing required system_prompt_sha256 in manifest"
            )
        if expected_system_prompt_sha256 is not None:
            want_sys = _normalize_hex_digest(
                expected_system_prompt_sha256, "expected_system_prompt_sha256"
            )
            if not hmac.compare_digest(m_sys_norm, want_sys):
                raise MongrelKVSecurityError("MongrelKV system_prompt_sha256 mismatch")

    # Mandatory manifest nested base_fingerprint provenance (NEVER falls back to hybrid envelope or model_fingerprint!).
    need_bfp = (
        require_base_fingerprint
        or expected_base_fingerprint is not None
        or expected_is_oscar_rv_folded is not None
    )
    if need_bfp:
        bfp_obj = (
            manifest.get("base_fingerprint") if isinstance(manifest, Mapping) else None
        )
        if not isinstance(bfp_obj, Mapping):
            raise MongrelKVSecurityError(
                "base_fingerprint verification requires nested manifest.base_fingerprint provenance"
            )
        if require_base_fingerprint or expected_base_fingerprint is not None:
            vo_val = bfp_obj.get("vo_basis_sha256")
            if not isinstance(vo_val, str) or not vo_val.strip():
                raise MongrelKVSecurityError(
                    "manifest.base_fingerprint missing required vo_basis_sha256"
                )
            got_vo = _normalize_hex_digest(
                vo_val, "manifest.base_fingerprint.vo_basis_sha256"
            )
            if expected_base_fingerprint is not None:
                want_base = _normalize_hex_digest(
                    expected_base_fingerprint, "expected_base_fingerprint"
                )
                if not hmac.compare_digest(got_vo, want_base):
                    raise MongrelKVSecurityError(
                        "MongrelKV manifest.base_fingerprint.vo_basis_sha256 does not match expected base_fingerprint"
                    )
        if expected_is_oscar_rv_folded is not None:
            if not isinstance(expected_is_oscar_rv_folded, bool):
                raise MongrelKVSecurityError(
                    "expected_is_oscar_rv_folded must be a boolean"
                )
            if bfp_obj.get("is_oscar_rv_folded") is not expected_is_oscar_rv_folded:
                raise MongrelKVSecurityError(
                    f"manifest.base_fingerprint.is_oscar_rv_folded ({bfp_obj.get('is_oscar_rv_folded')!r}) "
                    f"!= expected {expected_is_oscar_rv_folded!r}"
                )

    # Separate serving-contract verification (model / tokenizer / adapter / prefix_token_sha256).
    is_hybrid = isinstance(page, (Qwen4StatePage, CascadeStatePage))
    if is_hybrid:
        if require_complete_hybrid_contract and (
            expected_model_fingerprint is None
            or expected_tokenizer_fingerprint is None
            or expected_adapter_fingerprint is None
            or expected_prefix_token_sha256 is None
        ):
            raise MongrelKVSecurityError(
                "Complete hybrid serving contract requires expected model, tokenizer, adapter, and prefix_token_sha256"
            )
        page.envelope.verify_fingerprints(
            expected_model=expected_model_fingerprint,
            expected_tokenizer=expected_tokenizer_fingerprint,
            expected_adapter=expected_adapter_fingerprint,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
        )
    else:
        if expected_model_fingerprint is not None:
            want_m = _normalize_fingerprint_value(
                expected_model_fingerprint, "expected_model_fingerprint"
            )
            got_m = (
                manifest.get("model_fingerprint")
                if isinstance(manifest, Mapping)
                else None
            )
            if not isinstance(got_m, str) or not got_m.strip():
                raise MongrelKVSecurityError(
                    "MongrelKV page missing model_fingerprint in manifest"
                )
            if not hmac.compare_digest(
                _normalize_fingerprint_value(got_m, "manifest.model_fingerprint"),
                want_m,
            ):
                raise MongrelKVSecurityError("MongrelKV model_fingerprint mismatch")
        if expected_tokenizer_fingerprint is not None:
            want_tok = _normalize_fingerprint_value(
                expected_tokenizer_fingerprint, "expected_tokenizer_fingerprint"
            )
            got_tok = (
                manifest.get("tokenizer_fingerprint")
                if isinstance(manifest, Mapping)
                else None
            )
            if not isinstance(got_tok, str) or not got_tok.strip():
                raise MongrelKVSecurityError(
                    "MongrelKV page missing tokenizer_fingerprint in manifest"
                )
            if not hmac.compare_digest(
                _normalize_fingerprint_value(got_tok, "manifest.tokenizer_fingerprint"),
                want_tok,
            ):
                raise MongrelKVSecurityError("MongrelKV tokenizer_fingerprint mismatch")
        if expected_adapter_fingerprint is not None:
            want_adp = _normalize_fingerprint_value(
                expected_adapter_fingerprint, "expected_adapter_fingerprint"
            )
            got_adp = (
                manifest.get("adapter_fingerprint")
                if isinstance(manifest, Mapping)
                else None
            )
            if not isinstance(got_adp, str) or not got_adp.strip():
                raise MongrelKVSecurityError(
                    "MongrelKV page missing adapter_fingerprint in manifest"
                )
            if not hmac.compare_digest(
                _normalize_fingerprint_value(got_adp, "manifest.adapter_fingerprint"),
                want_adp,
            ):
                raise MongrelKVSecurityError("MongrelKV adapter_fingerprint mismatch")
        if expected_prefix_token_sha256 is not None:
            want_pre = _normalize_hex_digest(
                expected_prefix_token_sha256, "expected_prefix_token_sha256"
            )
            got_pre = (
                manifest.get("prefix_token_sha256")
                if isinstance(manifest, Mapping)
                else None
            )
            if not isinstance(got_pre, str) or not got_pre.strip():
                raise MongrelKVSecurityError(
                    "MongrelKV page missing prefix_token_sha256 in manifest"
                )
            if not hmac.compare_digest(
                _normalize_hex_digest(got_pre, "manifest.prefix_token_sha256"), want_pre
            ):
                raise MongrelKVSecurityError("MongrelKV prefix_token_sha256 mismatch")

    return blob_sha256, blob_crc32


def _path_exists_no_follow(p: Path) -> bool:
    try:
        os.lstat(p)
        return True
    except OSError:
        return False


def _discover_sidecar_manifest(
    page_path: Path,
) -> Tuple[Optional[Path], Optional[Path]]:
    candidates = [
        page_path.with_suffix(".manifest.json"),
        Path(f"{page_path}.manifest.json"),
    ]
    manifest_path = next((p for p in candidates if _path_exists_no_follow(p)), None)
    raw_path = page_path.with_suffix(".raw")
    return manifest_path, (raw_path if _path_exists_no_follow(raw_path) else None)


def parse_mongrelkv_page(
    blob: Union[bytes, bytearray, memoryview],
    *,
    strict_bolt_geometry: bool = False,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
    validate_numeric: bool = True,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> Any:
    """Dispatch and strictly parse any MKKV v1/v2, MHSP v1/v2, or CHSP v1/v2 page."""
    from .chsp import parse_chsp
    from .mhsp import parse_mhsp
    from .mkkv import MKKV_MAGIC, parse_mkkv

    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MongrelKVValidationError("MongrelKV payload must be bytes")
    if isinstance(blob, bytes):
        mv = memoryview(blob)
    elif isinstance(blob, memoryview) and blob.readonly:
        mv = blob.cast("B") if (blob.format != "B" or blob.ndim != 1) else blob
    else:
        mv = memoryview(bytes(blob))
    if len(mv) < 4:
        raise MongrelKVValidationError(
            f"MongrelKV payload truncated: {len(mv)} < 4 magic bytes"
        )
    magic = mv[:4].tobytes()
    if magic == MKKV_MAGIC:
        return parse_mkkv(
            mv,
            strict_bolt_geometry=strict_bolt_geometry,
            decode_tensors=decode_tensors,
            validate_numeric=validate_numeric,
            max_blob_bytes=max_blob_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
    if magic == MHSP_MAGIC:
        return parse_mhsp(
            mv,
            decode_tensors=decode_tensors,
            decode_recurrent_states=decode_recurrent_states,
            validate_numeric=validate_numeric,
        )
    if magic == CHSP_MAGIC:
        return parse_chsp(
            mv,
            decode_tensors=decode_tensors,
            decode_recurrent_states=decode_recurrent_states,
            validate_numeric=validate_numeric,
        )
    raise MongrelKVValidationError(
        f"Unknown MongrelKV page magic {magic!r} (expected b'MKKV', b'MHSP', or b'CHSP')"
    )


def parse_mongrelkv_page_metadata(
    blob: Union[bytes, bytearray, memoryview],
    *,
    strict_bolt_geometry: bool = False,
    validate_numeric: bool = False,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> Any:
    """Zero-dequant metadata parser covering MKKV v1/v2, MHSP v1/v2, and CHSP v1/v2.

    Validates envelope, headers, layer descriptors/patterns, exact payload framing,
    expanded FP32 decompression-bomb ceiling, and MHSP `tok_hist` SHA-256
    with zero FP32 recurrent or KV tensor allocation. Pass `validate_numeric=True`
    to additionally perform in-place zero-alloc wire finiteness/canonicality checks.
    """
    return parse_mongrelkv_page(
        blob,
        strict_bolt_geometry=strict_bolt_geometry,
        decode_tensors=False,
        decode_recurrent_states=False,
        validate_numeric=validate_numeric,
        max_blob_bytes=max_blob_bytes,
        max_decoded_bytes=max_decoded_bytes,
    )


def load_mongrelkv_page(
    path: Union[str, Path],
    *,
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
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
    validate_numeric: bool = True,
    allow_mla_int4: bool = True,
    allow_mla_int4_fwht: Optional[bool] = None,
    allow_kv_int4_fwht: bool = True,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> LoadedMongrelKVPage:
    """Load, parse, and verify a MongrelKV (`.mkkv`, `MHSP`, or `CHSP`) page from disk.

    When `allowed_dir` is provided, all opens (page, sibling `.manifest.json`, and `.raw`
    sidecar) use descriptor-pinned `openat(..., O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)`
    eliminating intermediate-directory TOCTOU races.
    """
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    manifest_obj: Optional[Dict[str, Any]] = None
    raw_sidecar_bytes: Optional[bytes] = None

    if allowed_dir is not None:
        parent_fd, leaf, resolved = _open_confined_parent_dirfd(allowed_dir, str(path))
        try:
            raw_blob = _read_confined_leaf(
                parent_fd,
                leaf,
                eff_max_blob,
                str(path),
                optional=False,
                override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
            )
            assert raw_blob is not None
            stem = Path(leaf).stem
            raw_sidecar_bytes = _read_confined_leaf(
                parent_fd,
                f"{stem}.raw",
                eff_max_blob,
                f"{stem}.raw",
                optional=True,
                override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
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
                if raw_manifest is not None:
                    manifest_obj = parse_strict_json_object(
                        raw_manifest, f"{stem}.manifest.json"
                    )
        finally:
            os.close(parent_fd)
        if manifest_path is not None:
            raw_manifest, _ = _read_confined_file(
                allowed_dir, str(manifest_path), MAX_MANIFEST_BYTES
            )
            manifest_obj = parse_strict_json_object(raw_manifest, str(manifest_path))
    else:
        resolved = Path(path)
        try:
            st = os.lstat(resolved)
        except OSError as exc:
            raise MongrelKVValidationError(f"MongrelKV page not found: {path}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise MongrelKVSecurityError(f"Refusing to open symlinked file: {path}")
        raw_blob = _read_bounded_regular_file(
            resolved, eff_max_blob, override_hint=_BLOB_LIMIT_OVERRIDE_HINT
        )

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
            manifest_obj = parse_strict_json_object(raw_manifest, str(mpath))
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
                rpath, eff_max_blob, override_hint=_BLOB_LIMIT_OVERRIDE_HINT
            )

    page = parse_mongrelkv_page(
        raw_blob,
        strict_bolt_geometry=strict_bolt_geometry,
        decode_tensors=decode_tensors,
        decode_recurrent_states=decode_recurrent_states,
        validate_numeric=validate_numeric,
        max_blob_bytes=eff_max_blob,
        max_decoded_bytes=eff_max_decoded,
    )
    blob_sha256, blob_crc32 = verify_page_security(
        raw_blob,
        page,
        manifest=manifest_obj,
        raw_sidecar_bytes=raw_sidecar_bytes,
        expected_crc32=expected_crc32,
        expected_sha256=expected_sha256,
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
        allow_mla_int4=allow_mla_int4,
        allow_mla_int4_fwht=allow_mla_int4_fwht,
        allow_kv_int4_fwht=allow_kv_int4_fwht,
    )
    return LoadedMongrelKVPage(
        page=page,
        sha256=blob_sha256,
        crc32=blob_crc32,
        nbytes=len(raw_blob),
        manifest=manifest_obj,
        source_path=resolved,
    )


def load_trusted_local_mongrelkv_page(
    path: Union[str, Path],
    **kwargs: Any,
) -> LoadedMongrelKVPage:
    """Explicitly load an administrator-configured local page path (never for untrusted request paths)."""
    if kwargs.get("allowed_dir") is not None:
        raise MongrelKVSecurityError(
            "Use load_mongrelkv_page(..., allowed_dir=...) for confined untrusted paths"
        )
    return load_mongrelkv_page(path, allowed_dir=None, **kwargs)
