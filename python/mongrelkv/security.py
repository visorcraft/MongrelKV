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
import zlib
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

MAX_MONGREL_KV_BLOB_BYTES = 256 * 1024 * 1024
MAX_DECODED_BYTES = 512 * 1024 * 1024
MAX_HEAD_DIM = 2048

CHSP_MAGIC = b"CHSP"
MHSP_MAGIC = b"MHSP"
HYBRID_STATE_PAGE_VERSION_V1 = 1
HYBRID_STATE_PAGE_VERSION_V2 = 2
MAX_HYBRID_PAGE_BYTES = 256 * 1024 * 1024
HYBRID_ENVELOPE_FMT = "<4sHHIIII32s32s32s32s"
HYBRID_ENVELOPE_BYTES = struct.calcsize(HYBRID_ENVELOPE_FMT)  # 152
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


def _checked_hybrid_byte_len(factors: Sequence[int], what: str) -> int:
    total = 1
    for f in factors:
        if f < 0:
            raise MongrelKVValidationError(f"{what} negative factor {f}")
        total *= int(f)
        if total > MAX_HYBRID_PAGE_BYTES:
            raise MongrelKVValidationError(
                f"{what} byte size {total} exceeds {MAX_HYBRID_PAGE_BYTES}"
            )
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
        if n_elements < 0:
            raise MongrelKVValidationError(
                f"{what} negative element count {n_elements}"
            )
        if self == HybridRecurrentQuant.FP32:
            return _checked_hybrid_byte_len((n_elements, 4), what)
        if self == HybridRecurrentQuant.BF16:
            return _checked_hybrid_byte_len((n_elements, 2), what)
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


def bf16_bytes_to_f32(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode BF16 LE bytes into FP32 array, rejecting any NaN/Inf."""
    expected_elems = math.prod(shape)
    if len(data) != expected_elems * 2:
        raise MongrelKVValidationError(
            f"BF16 buffer length {len(data)} != expected {expected_elems * 2}"
        )
    u16 = np.frombuffer(data, dtype="<u2")
    if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise MongrelKVValidationError("BF16 payload contains non-finite value")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape).copy()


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
    scales_u16 = np.where(underflow, np.uint16(0x0001), scales_u16)
    scales_eff = scales_u16.view("<f2").astype(np.float32)[:, None]
    inv_scale = np.where(
        scales_eff > 0.0, np.float32(1.0) / scales_eff, np.float32(0.0)
    )
    q_i8 = np.clip(np.rint(blocks * inv_scale), -127.0, 127.0).astype(np.int8)
    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = scales_u16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = q_i8.view(np.uint8)
    return out.tobytes()


def decode_hybrid_kv_tensor(
    raw: bytes,
    kv_type: Union[int, IntEnum],
    shape: Tuple[int, int, int],
) -> np.ndarray:
    """Decode MHSP/CHSP F16 or Q8_0 KV bytes into finite FP32 `[n_pos, n_kv_heads, head_dim]`."""
    n_pos, n_kv_heads, head_dim = shape
    if n_pos <= 0 or n_kv_heads <= 0 or head_dim <= 0:
        raise MongrelKVValidationError(f"Invalid hybrid KV shape {shape}")
    if int(kv_type) == 0:  # F16
        exp_bytes = n_pos * n_kv_heads * head_dim * 2
        if len(raw) != exp_bytes:
            raise MongrelKVValidationError(
                f"Hybrid F16 KV length {len(raw)} != expected {exp_bytes}"
            )
        u16 = np.frombuffer(raw, dtype="<u2")
        if np.any((u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError("Hybrid F16 KV contains non-finite value")
        return u16.view("<f2").astype(np.float32).reshape(shape).copy()
    if int(kv_type) != 1:
        raise MongrelKVValidationError(f"Unsupported hybrid kv_type {kv_type}")
    if head_dim % 32 != 0:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV head_dim ({head_dim}) must be a multiple of 32"
        )
    n_blocks = n_pos * n_kv_heads * (head_dim // 32)
    exp_bytes = n_blocks * 34
    if len(raw) != exp_bytes:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV length {len(raw)} != expected {exp_bytes}"
        )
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
        scales_u16 = np.where(underflow, np.uint16(0x0001), scales_u16)
        s_eff = scales_u16.view("<f2").astype(np.float32)[:, None]
        safe_s = np.where(s_eff > 0.0, s_eff, np.float32(1.0))
        q_i8 = np.where(
            nonzero[:, None],
            np.clip(np.rint(full_blocks / safe_s), -127.0, 127.0),
            0.0,
        ).astype(np.int8)
        all_zero_q = ~np.any(q_i8 != 0, axis=1)
        scales_u16 = np.where(all_zero_q, np.uint16(0), scales_u16)
        q_i8 = np.where(all_zero_q[:, None], np.int8(0), q_i8)

        packed = np.empty((n_full, 2 + HYBRID_RECURRENT_GROUP_SIZE), dtype=np.uint8)
        packed[:, :2] = scales_u16.view(np.uint8).reshape(n_full, 2)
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


def dequantize_recurrent_state(
    raw: bytes,
    n_elements: int,
    quant: HybridRecurrentQuant,
    what: str = "recurrent state",
) -> np.ndarray:
    """Restore disk-quantized MHSP/CHSP recurrent state once to finite FP32."""
    exp_len = quant.encoded_byte_len(n_elements, what)
    if len(raw) != exp_len:
        raise MongrelKVValidationError(
            f"{what} length {len(raw)} != expected {exp_len} for {quant.label}"
        )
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
    """Common 152-byte envelope shared by CHSP and MHSP v1/v2 pages."""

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
        if self.flags & HYBRID_FLAG_ENABLE_THINKING:
            raise MongrelKVValidationError(
                "hybrid-state page flags bit 0 (enable_thinking) must be 0"
            )
        if self.version == HYBRID_STATE_PAGE_VERSION_V1:
            if self.flags != 0:
                raise MongrelKVValidationError(
                    f"hybrid-state v1 reserved flag bits must be zero (flags=0x{self.flags:04x})"
                )
            return HybridRecurrentQuant.FP32
        if self.version == HYBRID_STATE_PAGE_VERSION_V2:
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


class _BinaryReader:
    """Bounds-checked little-endian binary reader over untrusted bytes."""

    def __init__(self, data: bytes):
        self._data = data
        self._pos = 0

    @property
    def remaining(self) -> int:
        return len(self._data) - self._pos

    def take(self, n: int, what: str) -> bytes:
        if n < 0 or self._pos + n > len(self._data):
            raise MongrelKVValidationError(
                f"{what} truncated: need {n} bytes, {self.remaining} remain"
            )
        out = self._data[self._pos : self._pos + n]
        self._pos += n
        return out

    def unpack(self, fmt: str, what: str) -> Tuple[Any, ...]:
        sz = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(sz, what))

    def f32_array(self, n: int, what: str) -> np.ndarray:
        raw = self.take(n * 4, what)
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


def compute_crc32(data: bytes) -> int:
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


def verify_crc32(data: bytes, expected_crc32: Union[int, str]) -> int:
    """Verify CRC32 over the full serialized page blob; fail closed on mismatch."""
    want = _parse_expected_crc32(expected_crc32)
    got = compute_crc32(data)
    if not hmac.compare_digest(f"{got:08x}", f"{want:08x}"):
        raise MongrelKVIntegrityError(
            f"MongrelKV CRC32 mismatch: got 0x{got:08x}, expected 0x{want:08x}"
        )
    return got


def compute_sha256_hex(data: bytes) -> str:
    """Compute lowercase 64-char hex SHA-256."""
    return hashlib.sha256(data).hexdigest()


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


def canonical_manifest_signing_bytes(manifest: Mapping[str, Any]) -> bytes:
    """Serialize `MemoryPageManifest` matching Mindfall Rust `serde_json::to_vec` byte-for-byte.

    When `manifest` carries Mindfall `MemoryPageManifest` fields, emits exact Rust struct
    field order with `manifest_hmac_hex` omitted and Rust `skip_serializing_if` rules applied.
    Otherwise falls back to deterministic compact UTF-8 JSON with `manifest_hmac_hex` removed.
    """
    if not isinstance(manifest, Mapping):
        raise MongrelKVSecurityError("Manifest must be a JSON object")

    req_names = {k for k, _ in _MANIFEST_REQUIRED_FIELDS}
    if req_names.issubset(manifest.keys()):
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
                        spans.append({k: item[k] for k in _CHUNK_SPAN_KEYS})
                    ordered[name] = spans
            elif mode == "base_fingerprint":
                if val is not None:
                    if isinstance(val, Mapping):
                        bfp: Dict[str, Any] = {}
                        for k in _BASE_FINGERPRINT_KEYS:
                            if k in val and val[k] is not None:
                                bfp[k] = val[k]
                        for k, v in val.items():
                            if k not in bfp and v is not None:
                                bfp[k] = v
                        ordered[name] = bfp
                    else:
                        ordered[name] = val
        return json.dumps(ordered, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )

    unsigned = {k: v for k, v in manifest.items() if k != "manifest_hmac_hex"}
    return json.dumps(
        unsigned, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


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
    """Compute Mindfall V/O basis SHA-256 over global Q/K/V/O weights in a local model dir."""
    root = Path(model_dir)
    if not root.is_dir():
        return None
    index_path = root / "model.safetensors.index.json"
    shard_to_tensors: Dict[Path, List[str]] = {}
    if index_path.is_file():
        try:
            idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
            wmap = idx_obj.get("weight_map") or {}
        except Exception:
            return None
        vo_names = sorted(k for k in wmap if _VO_WEIGHT_NAME_RE.search(str(k)))
        if not vo_names:
            vo_names = sorted(str(k) for k in wmap)[:8]
        for tname in vo_names:
            shard = root / str(wmap[tname])
            shard_to_tensors.setdefault(shard, []).append(tname)
    else:
        st_files = sorted(root.glob("*.safetensors"))
        if not st_files:
            return None
        for sf in st_files:
            shard_to_tensors[sf] = []

    h = hashlib.sha256()
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        h.update(b"config:")
        h.update(cfg_path.read_bytes())

    hashed_any = False
    for shard_path in sorted(shard_to_tensors.keys()):
        if not shard_path.is_file():
            return None
        with shard_path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                return None
            hdr_len = int(struct.unpack("<Q", raw_len)[0])
            if hdr_len <= 0 or hdr_len > 64 * 1024 * 1024:
                return None
            hdr_bytes = f.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                return None
            hdr = json.loads(hdr_bytes.decode("utf-8"))
            data_base = 8 + hdr_len
            targets = shard_to_tensors[shard_path]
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
                    continue
                offs = meta.get("data_offsets")
                if not isinstance(offs, list) or len(offs) != 2:
                    continue
                st_off, en_off = int(offs[0]), int(offs[1])
                if st_off < 0 or en_off < st_off:
                    continue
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
                        return None
                    h.update(chunk)
                    remaining -= len(chunk)
                hashed_any = True
    return h.hexdigest() if hashed_any else None


def _validate_base_fingerprint_obj(obj: Any, source: str) -> Dict[str, Any]:
    """Strictly validate a `mindfall_base_fingerprint.json` or nested `base_fingerprint` object."""
    if not isinstance(obj, Mapping):
        raise MongrelKVSecurityError(f"{source} must be a JSON object")
    schema = obj.get("schema")
    if schema not in SUPPORTED_BASE_FINGERPRINT_SCHEMAS:
        raise MongrelKVSecurityError(f"Unsupported {source} schema {schema!r}")
    if "is_oscar_rv_folded" in obj and not isinstance(obj["is_oscar_rv_folded"], bool):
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
    try:
        raw = _read_bounded_regular_file(fp_path, 4 * 1024 * 1024)
        obj = json.loads(raw.decode("utf-8"))
    except MongrelKVError:
        raise
    except Exception as exc:
        raise MongrelKVSecurityError(
            f"Malformed {BASE_FINGERPRINT_FILENAME}: {exc}"
        ) from exc
    return _validate_base_fingerprint_obj(obj, BASE_FINGERPRINT_FILENAME)


def resolve_mongrelkv_page_path(
    raw_path: str,
    allowed_dir: Union[str, Path],
) -> Path:
    """Resolve an untrusted HTTP/API page path strictly inside `allowed_dir` (fail closed)."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise MongrelKVSecurityError("mongrel_kv_page path must be a non-empty string")
    if "\x00" in raw_path or "\\" in raw_path:
        raise MongrelKVSecurityError(
            "mongrel_kv_page path contains forbidden characters"
        )
    raw_segments = raw_path.split("/")
    rel = Path(raw_path)
    if (
        rel.is_absolute()
        or not rel.parts
        or any(seg in ("..", ".", "") for seg in raw_segments)
        or any(part in ("..", ".", "") for part in rel.parts)
    ):
        raise MongrelKVSecurityError(
            f"mongrel_kv_page must be a safe relative path without '..': {raw_path!r}"
        )
    try:
        root = Path(allowed_dir).resolve(strict=True)
    except OSError as exc:
        raise MongrelKVSecurityError(
            f"Allowed MongrelKV directory does not exist: {allowed_dir}"
        ) from exc
    if not root.is_dir():
        raise MongrelKVSecurityError(
            f"Allowed MongrelKV path is not a directory: {allowed_dir}"
        )
    cur = root
    leaf_st: Optional[os.stat_result] = None
    for idx, part in enumerate(rel.parts):
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError as exc:
            raise MongrelKVSecurityError(
                f"MongrelKV page file not found: {raw_path!r}"
            ) from exc
        if stat.S_ISLNK(st.st_mode):
            raise MongrelKVSecurityError(
                f"Refusing symlink in MongrelKV page path: {raw_path!r}"
            )
        if idx < len(rel.parts) - 1:
            if not stat.S_ISDIR(st.st_mode):
                raise MongrelKVSecurityError(
                    f"MongrelKV page path component is not a directory: {raw_path!r}"
                )
        else:
            leaf_st = st
    try:
        resolved_check = cur.resolve(strict=True)
    except OSError as exc:
        raise MongrelKVSecurityError(
            f"MongrelKV page file not found: {raw_path!r}"
        ) from exc
    if not resolved_check.is_relative_to(root):
        raise MongrelKVSecurityError(
            f"MongrelKV page path escapes allowed directory: {raw_path!r}"
        )
    assert leaf_st is not None
    if not stat.S_ISREG(leaf_st.st_mode):
        raise MongrelKVSecurityError(
            f"MongrelKV page path is not a regular file: {raw_path!r}"
        )
    if leaf_st.st_size <= 0 or leaf_st.st_size > MAX_MONGREL_KV_BLOB_BYTES:
        raise MongrelKVValidationError(
            f"MongrelKV page file size {leaf_st.st_size} outside [1, {MAX_MONGREL_KV_BLOB_BYTES}]"
        )
    return cur


def _read_bounded_regular_file(path: Path, max_bytes: int) -> bytes:
    """Atomically open with O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC, fstat S_ISREG, and bound read."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {path}"
            ) from exc
        if exc.errno == errno.ENXIO:
            raise MongrelKVSecurityError(f"Path is not a regular file: {path}") from exc
        raise MongrelKVValidationError(f"Cannot open {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVSecurityError(f"Path is not a regular file: {path}")
        if st.st_size > max_bytes:
            raise MongrelKVValidationError(
                f"File {path} size {st.st_size} exceeds {max_bytes}-byte ceiling"
            )
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise MongrelKVValidationError(
            f"File {path} exceeded {max_bytes}-byte ceiling during read"
        )
    return data


_LOCAL_MODEL_FP_CACHE: Dict[
    Tuple[str, Tuple[Tuple[str, int, int], ...]], Optional[str]
] = {}


def resolve_local_model_base_fingerprint(
    model_path: Optional[Union[str, Path]],
) -> Optional[str]:
    """Return cached local model base/VO fingerprint from `mindfall_base_fingerprint.json` or `.safetensors`."""
    if model_path is None:
        return None
    p = Path(model_path)
    if not p.is_dir():
        return None
    try:
        root = p.resolve(strict=True)
    except OSError:
        return None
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
        for name in ("config.json", "model.safetensors.index.json"):
            cand = root / name
            if cand.is_file():
                st = cand.stat()
                sig_items.append((name, st.st_size, st.st_mtime_ns))
        for sf in sorted(root.glob("*.safetensors")):
            if sf.is_file():
                st = sf.stat()
                sig_items.append((sf.name, st.st_size, st.st_mtime_ns))
    cache_key = (str(root), tuple(sig_items))
    if cache_key in _LOCAL_MODEL_FP_CACHE:
        return _LOCAL_MODEL_FP_CACHE[cache_key]

    result: Optional[str] = None
    if fp_exists:
        obj = read_base_fingerprint(root)
        if obj is not None:
            for key in ("vo_basis_sha256", "base_fingerprint", "model_fingerprint"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    result = _normalize_fingerprint_value(val, key)
                    break
            if result is None:
                raise MongrelKVSecurityError(
                    f"{BASE_FINGERPRINT_FILENAME} missing vo_basis_sha256/base_fingerprint"
                )
    else:
        result = compute_base_vo_fingerprint(root)

    if len(_LOCAL_MODEL_FP_CACHE) >= 32:
        _LOCAL_MODEL_FP_CACHE.pop(next(iter(_LOCAL_MODEL_FP_CACHE)))
    _LOCAL_MODEL_FP_CACHE[cache_key] = result
    return result


def verify_local_model_base_fingerprint(
    loaded_page: "LoadedMongrelKVPage",
    model_path: Optional[Union[str, Path]],
    *,
    expected_base_fingerprint: Optional[Union[str, bytes]] = None,
    fallback_model_path: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Enforce local model `mindfall_base_fingerprint.json`/safetensors V/O basis equality when unset."""
    if expected_base_fingerprint is not None:
        return None
    local_fp = resolve_local_model_base_fingerprint(model_path)
    if local_fp is None and fallback_model_path is not None:
        local_fp = resolve_local_model_base_fingerprint(fallback_model_path)
    if local_fp is None or loaded_page.base_fingerprint is None:
        return local_fp
    page_fp = _normalize_fingerprint_value(
        loaded_page.base_fingerprint, "page.base_fingerprint"
    )
    if not hmac.compare_digest(page_fp, local_fp):
        raise MongrelKVSecurityError(
            "MongrelKV page base/model fingerprint does not match local model fingerprint"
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


def compute_mongrelkv_cache_key(
    *,
    model_key: Any,
    page_sha256: str,
    system_prompt_sha256: Optional[str] = None,
    base_fingerprint: Optional[str] = None,
    tenant_id: Optional[str] = None,
    pos_offset: int = 0,
) -> Tuple[Any, str]:
    """Build an isolated cache namespace key that never collides with text-prefix keys."""
    payload = json.dumps(
        {
            "kind": "mongrelkv_v1",
            "page_sha256": _normalize_hex_digest(page_sha256, "page_sha256"),
            "system_prompt_sha256": (
                _normalize_hex_digest(system_prompt_sha256, "system_prompt_sha256")
                if system_prompt_sha256 is not None
                else None
            ),
            "base_fingerprint": (
                _normalize_hex_digest(base_fingerprint, "base_fingerprint")
                if base_fingerprint is not None
                else None
            ),
            "tenant_id": tenant_id,
            "pos_offset": int(pos_offset),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return (model_key, "mongrelkv:" + hashlib.sha256(payload).hexdigest())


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
        if isinstance(self.manifest, Mapping):
            bfp_obj = self.manifest.get("base_fingerprint")
            if isinstance(bfp_obj, Mapping):
                vo = bfp_obj.get("vo_basis_sha256")
                if isinstance(vo, str) and vo.strip():
                    return vo.strip().lower()
            for key in ("base_fingerprint", "vo_basis_sha256", "model_fingerprint"):
                val = self.manifest.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip().lower()
        env = getattr(self.page, "envelope", None)
        if isinstance(env, HybridEnvelope):
            return env.model_fingerprint.hex()
        return None


def verify_page_security(
    raw_blob: bytes,
    page: Any,
    *,
    manifest: Optional[Mapping[str, Any]] = None,
    raw_sidecar_bytes: Optional[bytes] = None,
    expected_crc32: Optional[Union[int, str]] = None,
    expected_sha256: Optional[str] = None,
    expected_system_prompt_sha256: Optional[str] = None,
    expected_base_fingerprint: Optional[Union[str, bytes]] = None,
    expected_tokenizer_fingerprint: Optional[Union[str, bytes]] = None,
    expected_adapter_fingerprint: Optional[Union[str, bytes]] = None,
    hmac_key: Optional[Union[bytes, str]] = None,
) -> Tuple[str, int]:
    """Enforce fail-closed CRC32, SHA-256, HMAC, manifest, system_prompt, and fingerprint checks."""
    from .chsp import CascadeStatePage
    from .mhsp import Qwen4StatePage
    from .mkkv import KvQuantKind, MongrelKVPage

    blob_sha256 = compute_sha256_hex(raw_blob)
    blob_crc32 = compute_crc32(raw_blob)

    if expected_crc32 is not None:
        verify_crc32(raw_blob, expected_crc32)
    if expected_sha256 is not None:
        want_sha = _normalize_hex_digest(expected_sha256, "expected_sha256")
        if not hmac.compare_digest(blob_sha256, want_sha):
            raise MongrelKVIntegrityError("MongrelKV payload SHA-256 mismatch")

    if hmac_key is not None:
        if manifest is None:
            raise MongrelKVSecurityError(
                "Manifest HMAC key supplied but page has no sidecar manifest"
            )
        verify_manifest_hmac(manifest, hmac_key)

    if manifest is not None:
        if not isinstance(manifest, Mapping):
            raise MongrelKVSecurityError("MongrelKV manifest must be a JSON object")
        if "enable_thinking" in manifest:
            et = manifest["enable_thinking"]
            if et is not None and et is not False:
                raise MongrelKVSecurityError(
                    f"MongrelKV manifest enable_thinking must be false or null, got {et!r}"
                )
        for crc_key in ("payload_crc32", "crc32"):
            if manifest.get(crc_key) is not None:
                verify_crc32(raw_blob, manifest[crc_key])
        for sha_key in ("payload_sha256", "sha256"):
            if manifest.get(sha_key) is not None:
                want_msha = _normalize_hex_digest(manifest[sha_key], sha_key)
                if not hmac.compare_digest(blob_sha256, want_msha):
                    raise MongrelKVIntegrityError(
                        f"MongrelKV manifest {sha_key} mismatch"
                    )
        if manifest.get("content_hash") is not None:
            want_raw = _normalize_hex_digest(
                manifest["content_hash"], "manifest.content_hash"
            )
            if raw_sidecar_bytes is None:
                raise MongrelKVIntegrityError(
                    "MongrelKV manifest declares content_hash but sibling .raw payload is missing"
                )
            if not hmac.compare_digest(compute_sha256_hex(raw_sidecar_bytes), want_raw):
                raise MongrelKVIntegrityError(
                    "MongrelKV sibling .raw content_hash mismatch"
                )
        if manifest.get("checksum") is not None:
            want_chk = _normalize_hex_digest(manifest["checksum"], "manifest.checksum")
            if raw_sidecar_bytes is None:
                raise MongrelKVIntegrityError(
                    "MongrelKV manifest declares combined checksum but sibling .raw payload is missing"
                )
            got_chk = compute_combined_page_checksum(raw_sidecar_bytes, raw_blob)
            if not hmac.compare_digest(got_chk, want_chk):
                raise MongrelKVIntegrityError(
                    "MongrelKV manifest combined checksum mismatch"
                )
        if manifest.get("base_fingerprint") is not None:
            bfp_val = manifest["base_fingerprint"]
            if isinstance(bfp_val, Mapping):
                _validate_base_fingerprint_obj(bfp_val, "manifest.base_fingerprint")
            elif isinstance(bfp_val, str):
                _normalize_fingerprint_value(bfp_val, "manifest.base_fingerprint")
            else:
                raise MongrelKVSecurityError(
                    "MongrelKV manifest.base_fingerprint must be a string or BaseFingerprint object"
                )
        if manifest.get("vo_basis_sha256") is not None:
            _normalize_hex_digest(
                manifest["vo_basis_sha256"], "manifest.vo_basis_sha256"
            )
        if (
            "is_oscar_rv_folded" in manifest
            and manifest["is_oscar_rv_folded"] is not None
            and not isinstance(manifest["is_oscar_rv_folded"], bool)
        ):
            raise MongrelKVSecurityError(
                "MongrelKV manifest.is_oscar_rv_folded must be a boolean"
            )
        if isinstance(page, MongrelKVPage):
            if manifest.get("representation_kind") is not None:
                if manifest["representation_kind"] != "mongrel_kv":
                    raise MongrelKVSecurityError(
                        f"MongrelKV manifest representation_kind {manifest['representation_kind']!r} != 'mongrel_kv'"
                    )
            if manifest.get("scope") is not None:
                if manifest["scope"] != page.scope:
                    raise MongrelKVSecurityError(
                        f"MongrelKV manifest scope {manifest['scope']!r} != {page.scope!r}"
                    )
            if manifest.get("layer_set") is not None:
                raw_ls = manifest["layer_set"]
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
            if manifest.get("quantization") is not None:
                if manifest["quantization"] not in exp_quants:
                    raise MongrelKVSecurityError(
                        f"MongrelKV manifest quantization {manifest['quantization']!r} not in {exp_quants!r}"
                    )
            if manifest.get("dtype") is not None:
                if manifest["dtype"] != exp_dtype:
                    raise MongrelKVSecurityError(
                        f"MongrelKV manifest dtype {manifest['dtype']!r} != {exp_dtype!r}"
                    )
            if manifest.get("shape") is not None:
                exp_shape = [len(page.layers), page.n_tokens, page.n_kv_heads]
                raw_shape = manifest["shape"]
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
            if (
                manifest.get("representation_kind") is not None
                and manifest["representation_kind"] != exp_rep
            ):
                raise MongrelKVSecurityError(
                    f"Hybrid manifest representation_kind {manifest['representation_kind']!r} != {exp_rep!r}"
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

    if expected_system_prompt_sha256 is not None:
        want_sys = _normalize_hex_digest(
            expected_system_prompt_sha256, "expected_system_prompt_sha256"
        )
        got_sys = (
            manifest.get("system_prompt_sha256")
            if isinstance(manifest, Mapping)
            else None
        )
        if not isinstance(got_sys, str) or not got_sys.strip():
            raise MongrelKVSecurityError(
                "MongrelKV page missing required system_prompt_sha256 in manifest"
            )
        got_sys_norm = _normalize_hex_digest(got_sys, "manifest.system_prompt_sha256")
        if not hmac.compare_digest(got_sys_norm, want_sys):
            raise MongrelKVSecurityError("MongrelKV system_prompt_sha256 mismatch")

    if expected_base_fingerprint is not None:
        want_base = _normalize_fingerprint_value(
            expected_base_fingerprint, "expected_base_fingerprint"
        )
        checked = False
        if isinstance(page, (Qwen4StatePage, CascadeStatePage)):
            page.envelope.verify_fingerprints(expected_model=want_base)
            checked = True
        if isinstance(manifest, Mapping):
            bfp_obj = manifest.get("base_fingerprint")
            if isinstance(bfp_obj, Mapping):
                schema = bfp_obj.get("schema")
                if (
                    schema is not None
                    and schema not in SUPPORTED_BASE_FINGERPRINT_SCHEMAS
                ):
                    raise MongrelKVSecurityError(
                        f"Unsupported nested manifest base_fingerprint schema {schema!r}"
                    )
                if "is_oscar_rv_folded" in bfp_obj and not isinstance(
                    bfp_obj["is_oscar_rv_folded"], bool
                ):
                    raise MongrelKVSecurityError(
                        "manifest.base_fingerprint.is_oscar_rv_folded must be a boolean"
                    )
                vo_val = bfp_obj.get("vo_basis_sha256")
                if not isinstance(vo_val, str) or not vo_val.strip():
                    raise MongrelKVSecurityError(
                        "manifest.base_fingerprint object missing vo_basis_sha256"
                    )
                got_vo = _normalize_fingerprint_value(
                    vo_val, "manifest.base_fingerprint.vo_basis_sha256"
                )
                if not hmac.compare_digest(got_vo, want_base):
                    raise MongrelKVSecurityError(
                        "MongrelKV manifest.base_fingerprint.vo_basis_sha256 does not match expected base_fingerprint"
                    )
                checked = True
            explicit_keys = [
                key
                for key in ("base_fingerprint", "vo_basis_sha256")
                if isinstance(manifest.get(key), str) and manifest.get(key).strip()
            ]
            keys_to_check = explicit_keys or (
                ["model_fingerprint"]
                if not checked
                and isinstance(manifest.get("model_fingerprint"), str)
                and manifest.get("model_fingerprint").strip()
                else []
            )
            for key in keys_to_check:
                got_norm = _normalize_fingerprint_value(
                    manifest[key], f"manifest.{key}"
                )
                if not hmac.compare_digest(got_norm, want_base):
                    raise MongrelKVSecurityError(
                        f"MongrelKV {key} does not match expected base_fingerprint"
                    )
                checked = True
        if not checked:
            raise MongrelKVSecurityError(
                "MongrelKV page missing base/model fingerprint required by verification policy"
            )

    if expected_tokenizer_fingerprint is not None:
        want_tok = _normalize_fingerprint_value(
            expected_tokenizer_fingerprint, "expected_tokenizer_fingerprint"
        )
        checked_tok = False
        if isinstance(page, (Qwen4StatePage, CascadeStatePage)):
            page.envelope.verify_fingerprints(
                expected_model=None, expected_tokenizer=want_tok
            )
            checked_tok = True
        if isinstance(manifest, Mapping) and manifest.get("tokenizer_fingerprint"):
            got_tok = _normalize_fingerprint_value(
                manifest["tokenizer_fingerprint"], "manifest.tokenizer_fingerprint"
            )
            if not hmac.compare_digest(got_tok, want_tok):
                raise MongrelKVSecurityError("MongrelKV tokenizer_fingerprint mismatch")
            checked_tok = True
        if not checked_tok:
            raise MongrelKVSecurityError(
                "MongrelKV page missing tokenizer_fingerprint required by verification policy"
            )

    if expected_adapter_fingerprint is not None:
        want_adp = _normalize_fingerprint_value(
            expected_adapter_fingerprint, "expected_adapter_fingerprint"
        )
        checked_adp = False
        if isinstance(page, (Qwen4StatePage, CascadeStatePage)):
            page.envelope.verify_fingerprints(
                expected_model=None, expected_adapter=want_adp
            )
            checked_adp = True
        if isinstance(manifest, Mapping) and manifest.get("adapter_fingerprint"):
            got_adp = _normalize_fingerprint_value(
                manifest["adapter_fingerprint"], "manifest.adapter_fingerprint"
            )
            if not hmac.compare_digest(got_adp, want_adp):
                raise MongrelKVSecurityError("MongrelKV adapter_fingerprint mismatch")
            checked_adp = True
        if not checked_adp:
            raise MongrelKVSecurityError(
                "MongrelKV page missing adapter_fingerprint required by verification policy"
            )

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
    blob: bytes,
    *,
    strict_bolt_geometry: bool = False,
) -> Any:
    """Dispatch and strictly parse any MKKV v1/v2, MHSP v1/v2, or CHSP v1/v2 page."""
    from .chsp import parse_chsp
    from .mhsp import parse_mhsp
    from .mkkv import MKKV_MAGIC, parse_mkkv

    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MongrelKVValidationError("MongrelKV payload must be bytes")
    data = bytes(blob)
    if len(data) < 4:
        raise MongrelKVValidationError(
            f"MongrelKV payload truncated: {len(data)} < 4 magic bytes"
        )
    magic = data[:4]
    if magic == MKKV_MAGIC:
        return parse_mkkv(data, strict_bolt_geometry=strict_bolt_geometry)
    if magic == MHSP_MAGIC:
        return parse_mhsp(data)
    if magic == CHSP_MAGIC:
        return parse_chsp(data)
    raise MongrelKVValidationError(
        f"Unknown MongrelKV page magic {magic!r} (expected b'MKKV', b'MHSP', or b'CHSP')"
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
    expected_tokenizer_fingerprint: Optional[Union[str, bytes]] = None,
    expected_adapter_fingerprint: Optional[Union[str, bytes]] = None,
    hmac_key: Optional[Union[bytes, str]] = None,
    strict_bolt_geometry: bool = False,
) -> LoadedMongrelKVPage:
    """Load, parse, and verify a MongrelKV (`.mkkv`, `MHSP`, or `CHSP`) page from disk."""
    if allowed_dir is not None:
        resolved = resolve_mongrelkv_page_path(str(path), allowed_dir)
    else:
        resolved = Path(path)
        try:
            st = os.lstat(resolved)
        except OSError as exc:
            raise MongrelKVValidationError(f"MongrelKV page not found: {path}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise MongrelKVSecurityError(f"Refusing to open symlinked file: {path}")

    raw_blob = _read_bounded_regular_file(resolved, MAX_MONGREL_KV_BLOB_BYTES)
    page = parse_mongrelkv_page(raw_blob, strict_bolt_geometry=strict_bolt_geometry)

    manifest_obj: Optional[Dict[str, Any]] = None
    raw_sidecar_bytes: Optional[bytes] = None
    mpath: Optional[Path] = Path(manifest_path) if manifest_path is not None else None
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
        if allowed_dir is not None:
            allowed_root = Path(allowed_dir).resolve(strict=True)
            mpath_resolved = mpath.resolve(strict=True)
            if not mpath_resolved.is_relative_to(allowed_root):
                raise MongrelKVSecurityError(
                    "Sidecar manifest path escapes allowed MongrelKV directory"
                )
            rel_m = mpath_resolved.relative_to(allowed_root)
            # Also reject any symlink components along the relative path inside allowed_root.
            m_cur = allowed_root
            if mpath.is_absolute():
                raw_rel_m = None
                for base_dir in (allowed_root, Path(allowed_dir)):
                    try:
                        raw_rel_m = mpath.relative_to(base_dir)
                        break
                    except ValueError:
                        continue
                if raw_rel_m is None:
                    raw_rel_m = rel_m
            else:
                raw_rel_m = mpath
            for part in raw_rel_m.parts:
                if part in ("..", ".", ""):
                    raise MongrelKVSecurityError(
                        "Sidecar manifest path contains forbidden traversal component"
                    )
                m_cur = m_cur / part
                if stat.S_ISLNK(os.lstat(m_cur).st_mode):
                    raise MongrelKVSecurityError(
                        f"Refusing symlink component in sidecar manifest path: {mpath}"
                    )
        raw_manifest = _read_bounded_regular_file(mpath, 4 * 1024 * 1024)
        try:
            manifest_obj = json.loads(raw_manifest.decode("utf-8"))
        except Exception as exc:
            raise MongrelKVSecurityError(
                f"Malformed sidecar manifest {mpath}: {exc}"
            ) from exc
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
        if allowed_dir is not None:
            allowed_root = Path(allowed_dir).resolve(strict=True)
            if not rpath.resolve(strict=True).is_relative_to(allowed_root):
                raise MongrelKVSecurityError(
                    "Sidecar .raw path escapes allowed MongrelKV directory"
                )
        raw_sidecar_bytes = _read_bounded_regular_file(rpath, MAX_MONGREL_KV_BLOB_BYTES)

    blob_sha256, blob_crc32 = verify_page_security(
        raw_blob,
        page,
        manifest=manifest_obj,
        raw_sidecar_bytes=raw_sidecar_bytes,
        expected_crc32=expected_crc32,
        expected_sha256=expected_sha256,
        expected_system_prompt_sha256=expected_system_prompt_sha256,
        expected_base_fingerprint=expected_base_fingerprint,
        expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
        expected_adapter_fingerprint=expected_adapter_fingerprint,
        hmac_key=hmac_key,
    )
    return LoadedMongrelKVPage(
        page=page,
        sha256=blob_sha256,
        crc32=blob_crc32,
        nbytes=len(raw_blob),
        manifest=manifest_obj,
        source_path=resolved,
    )
