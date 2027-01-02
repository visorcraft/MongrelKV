# SPDX-License-Identifier: MIT OR Apache-2.0

"""Qwen4 hybrid recurrent-state (MHSP v1/v2/v3) binary codec."""

from __future__ import annotations

import hashlib
import hmac
import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional, Tuple, Union

import numpy as np

from .security import (
    HYBRID_ENVELOPE_BYTES,
    HYBRID_FINGERPRINT_BYTES,
    HYBRID_STATE_PAGE_VERSION_V3,
    MAX_HYBRID_DECODED_BYTES,
    MAX_HYBRID_PAGE_BYTES,
    MHSP_MAGIC,
    HybridEnvelope,
    HybridRecurrentQuant,
    MongrelKVSecurityError,
    MongrelKVValidationError,
    _BinaryReader,
    _checked_hybrid_byte_len,
    _normalize_hex_digest,
    _pack_finite_f32,
    dequantize_recurrent_state,
    quantize_recurrent_state,
    validate_hybrid_kv_bytes,
    validate_recurrent_state_bytes,
)

try:
    from .security import (
        snapshot_immutable_wire_chunk,
        validate_raw_wire_buffer,
    )
except ImportError:  # pragma: no cover - compare_codec.py loads mhsp.py against base security.py

    def validate_raw_wire_buffer(
        raw: Union[bytes, bytearray, memoryview],
        expected_bytes: int,
        what: str = "wire buffer",
    ) -> None:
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

MHSP_FIXED_HEADER_FMT = "<18IBBBB"
MHSP_FIXED_HEADER_BYTES = struct.calcsize(MHSP_FIXED_HEADER_FMT)  # 76
MHSP_MM_EXT_FMT = "<i3HBB32s"
MHSP_MM_EXT_BYTES = struct.calcsize(MHSP_MM_EXT_FMT)  # 44
MHSP_V1_V2_HEADER_BYTES = HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES  # 228
MHSP_V3_HEADER_BYTES = (
    HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES + MHSP_MM_EXT_BYTES
)  # 272
MHSP_LAYER_ROW_FMT = "<HBBIII"
MHSP_LAYER_ROW_BYTES = struct.calcsize(MHSP_LAYER_ROW_FMT)  # 16
MHSP_INDEXER_RING_ENTRIES = 64
MHSP_MAX_PLE_NGRAM = 64
MHSP_MAX_LAYERS_NO_MTP = 65536
MHSP_MAX_LAYERS_WITH_MTP = 65535

MHSP_MM_FLAG_HAS_MEDIA = 0x01
MHSP_MM_FLAG_HAS_CANVAS_MROPE = 0x02
MHSP_MM_FLAGS_KNOWN_MASK = MHSP_MM_FLAG_HAS_MEDIA | MHSP_MM_FLAG_HAS_CANVAS_MROPE
MHSP_MAX_IMAGES = 16

MHSP_PRESENCE_KV = 0b0001
MHSP_PRESENCE_INDEXER = 0b0010
MHSP_PRESENCE_GDN = 0b0100
MHSP_PRESENCE_CONV = 0b1000

MHSP_LAYER_TYPE_GDN = 1
MHSP_LAYER_TYPE_QSA = 2
MHSP_LAYER_TYPE_MTP = 3


class Qwen4KvType(IntEnum):
    """Attention KV layout for MHSP pages."""

    F16 = 0
    Q8_0 = 1

    @classmethod
    def from_u8(cls, value: int) -> "Qwen4KvType":
        if value == 0:
            return cls.F16
        if value == 1:
            return cls.Q8_0
        raise MongrelKVValidationError(f"Unknown MHSP kv_type {value}")

    def head_bytes(self, head_dim: int) -> int:
        if head_dim <= 0:
            raise MongrelKVValidationError(
                f"MHSP head_dim must be >= 1, got {head_dim}"
            )
        if self == Qwen4KvType.F16:
            return _checked_hybrid_byte_len((head_dim, 2), "MHSP FP16 head bytes")
        if head_dim % 32 != 0:
            raise MongrelKVValidationError(
                f"MHSP Q8_0 head_dim ({head_dim}) must be a multiple of 32"
            )
        return _checked_hybrid_byte_len((head_dim // 32, 34), "MHSP Q8_0 head bytes")


@dataclass(frozen=True)
class Qwen4Header:
    hidden: int
    n_layers: int
    n_qsa: int
    n_gdn: int
    n_kv_heads: int
    head_dim: int
    idx_hd: int
    idx_kpool: int
    ple_index: int
    hc: int
    gdn_nk: int
    gdn_nv: int
    gdn_dk: int
    gdn_dv: int
    gdn_dconv: int
    ple_conv_k: int
    ple_ngram: int
    vocab: int
    kv_type: Qwen4KvType
    has_mtp: int = 0
    enable_thinking: int = 0
    reserved: int = 0

    def gdn_c(self) -> int:
        return 2 * self.gdn_nk * self.gdn_dk + self.gdn_nv * self.gdn_dv

    def gdn_conv_elements(self) -> int:
        if self.gdn_dconv == 0:
            raise MongrelKVValidationError("MHSP gdn_dconv must be >= 1")
        return _checked_hybrid_byte_len(
            (self.gdn_dconv - 1, self.gdn_c()), "MHSP GDN conv elements"
        )

    def gdn_state_elements(self) -> int:
        return _checked_hybrid_byte_len(
            (self.gdn_nv, self.gdn_dk, self.gdn_dv),
            "MHSP GDN state elements",
            limit=MAX_HYBRID_DECODED_BYTES // 4,
        )

    def ple_conv_elements(self) -> int:
        if self.ple_conv_k == 0:
            raise MongrelKVValidationError("MHSP ple_conv_k must be >= 1")
        return _checked_hybrid_byte_len(
            (self.ple_conv_k - 1, self.ple_ngram, self.hc, self.hidden),
            "MHSP PLE conv elements",
        )

    def nextn_elements(self) -> int:
        return _checked_hybrid_byte_len((self.hc, self.hidden), "MHSP last_h_nextn")

    def kv_tensor_bytes(self, n_pos: int) -> int:
        return _checked_hybrid_byte_len(
            (n_pos, self.n_kv_heads, self.kv_type.head_bytes(self.head_dim)),
            "MHSP KV tensor bytes",
        )

    def kv_f32_bytes(self, n_pos: int) -> int:
        return _checked_hybrid_byte_len(
            (n_pos, self.n_kv_heads, self.head_dim, 4),
            "MHSP materialized FP32 KV tensor bytes",
            limit=MAX_HYBRID_DECODED_BYTES,
        )

    def indexer_ring_elements(self) -> int:
        return _checked_hybrid_byte_len(
            (MHSP_INDEXER_RING_ENTRIES, self.idx_hd), "MHSP indexer ring elements"
        )

    def validate(self) -> None:
        if self.enable_thinking != 0:
            raise MongrelKVValidationError(
                f"MHSP enable_thinking must be 0 (got {self.enable_thinking})"
            )
        if self.reserved != 0:
            raise MongrelKVValidationError(
                f"MHSP header reserved byte must be 0 (got {self.reserved})"
            )
        if self.has_mtp not in (0, 1):
            raise MongrelKVValidationError(
                f"MHSP has_mtp must be 0 or 1 (got {self.has_mtp})"
            )
        max_layers = (
            MHSP_MAX_LAYERS_WITH_MTP if self.has_mtp == 1 else MHSP_MAX_LAYERS_NO_MTP
        )
        if self.n_layers < 0 or self.n_layers > max_layers:
            raise MongrelKVValidationError(
                f"MHSP n_layers {self.n_layers} exceeds representable u16 limit {max_layers}"
            )
        if (
            self.n_qsa < 0
            or self.n_gdn < 0
            or (self.n_qsa + self.n_gdn) != self.n_layers
        ):
            raise MongrelKVValidationError(
                f"MHSP n_qsa ({self.n_qsa}) + n_gdn ({self.n_gdn}) != n_layers ({self.n_layers})"
            )
        if self.n_layers > 0 and (
            self.ple_index < 0 or self.ple_index >= self.n_layers
        ):
            raise MongrelKVValidationError(
                f"MHSP ple_index ({self.ple_index}) out of range for n_layers ({self.n_layers})"
            )
        if self.ple_ngram < 0 or self.ple_ngram > MHSP_MAX_PLE_NGRAM:
            raise MongrelKVValidationError(
                f"MHSP ple_ngram ({self.ple_ngram}) exceeds maximum {MHSP_MAX_PLE_NGRAM}"
            )
        if (
            self.hidden <= 0
            or self.head_dim <= 0
            or self.n_kv_heads <= 0
            or self.vocab <= 0
        ):
            raise MongrelKVValidationError(
                "MHSP hidden, head_dim, n_kv_heads, and vocab must be >= 1"
            )
        self.kv_type.head_bytes(self.head_dim)
        self.gdn_conv_elements()
        self.gdn_state_elements()
        self.ple_conv_elements()
        self.nextn_elements()

    def encode(self) -> bytes:
        self.validate()
        return struct.pack(
            MHSP_FIXED_HEADER_FMT,
            self.hidden,
            self.n_layers,
            self.n_qsa,
            self.n_gdn,
            self.n_kv_heads,
            self.head_dim,
            self.idx_hd,
            self.idx_kpool,
            self.ple_index,
            self.hc,
            self.gdn_nk,
            self.gdn_nv,
            self.gdn_dk,
            self.gdn_dv,
            self.gdn_dconv,
            self.ple_conv_k,
            self.ple_ngram,
            self.vocab,
            int(self.kv_type),
            self.has_mtp,
            self.enable_thinking,
            self.reserved,
        )

    @classmethod
    def decode(cls, data: bytes) -> "Qwen4Header":
        if len(data) != MHSP_FIXED_HEADER_BYTES:
            raise MongrelKVValidationError(
                f"MHSP family header must be {MHSP_FIXED_HEADER_BYTES} bytes, got {len(data)}"
            )
        vals = struct.unpack(MHSP_FIXED_HEADER_FMT, data)
        hdr = cls(
            hidden=vals[0],
            n_layers=vals[1],
            n_qsa=vals[2],
            n_gdn=vals[3],
            n_kv_heads=vals[4],
            head_dim=vals[5],
            idx_hd=vals[6],
            idx_kpool=vals[7],
            ple_index=vals[8],
            hc=vals[9],
            gdn_nk=vals[10],
            gdn_nv=vals[11],
            gdn_dk=vals[12],
            gdn_dv=vals[13],
            gdn_dconv=vals[14],
            ple_conv_k=vals[15],
            ple_ngram=vals[16],
            vocab=vals[17],
            kv_type=Qwen4KvType.from_u8(vals[18]),
            has_mtp=vals[19],
            enable_thinking=vals[20],
            reserved=vals[21],
        )
        hdr.validate()
        return hdr


@dataclass(frozen=True)
class MhspMultimodalExt:
    """Additive 44-byte MHSP v3 multimodal extension block ([228..272))."""

    mrope_delta: int = 0
    mrope_sec: Tuple[int, int, int] = (0, 0, 0)
    mm_flags: int = 0
    next_image_idx: int = 0
    media_digest: bytes = b"\x00" * HYBRID_FINGERPRINT_BYTES

    @property
    def has_media(self) -> bool:
        return bool(self.mm_flags & MHSP_MM_FLAG_HAS_MEDIA)

    @property
    def has_canvas_mrope(self) -> bool:
        return bool(self.mm_flags & MHSP_MM_FLAG_HAS_CANVAS_MROPE)

    def validate(self, n_pos: int, tmax: int, head_dim: int) -> None:
        for name, val in (
            ("mrope_delta", self.mrope_delta),
            ("mm_flags", self.mm_flags),
            ("next_image_idx", self.next_image_idx),
        ):
            if isinstance(val, bool) or not isinstance(val, int):
                raise MongrelKVValidationError(
                    f"MHSP v3 header {name} must be an integer, got {val!r}"
                )
        if self.mrope_delta < -(1 << 31) or self.mrope_delta > (1 << 31) - 1:
            raise MongrelKVValidationError(
                f"MHSP v3 header mrope_delta {self.mrope_delta} out of int32 range"
            )
        if self.mm_flags < 0 or self.mm_flags > 0xFF:
            raise MongrelKVValidationError(
                f"MHSP v3 mm_flags {self.mm_flags} out of uint8 range"
            )
        if self.mm_flags & ~MHSP_MM_FLAGS_KNOWN_MASK:
            raise MongrelKVValidationError(
                f"MHSP v3 mm_flags has reserved flag bits set (mm_flags=0x{self.mm_flags:02x})"
            )
        if not isinstance(self.mrope_sec, tuple) or len(self.mrope_sec) != 3:
            raise MongrelKVValidationError(
                f"MHSP v3 header mrope_sec must be a 3-tuple of uint16, got {self.mrope_sec!r}"
            )
        for idx, s in enumerate(self.mrope_sec):
            if isinstance(s, bool) or not isinstance(s, int) or s < 0 or s > 0xFFFF:
                raise MongrelKVValidationError(
                    f"MHSP v3 header mrope_sec[{idx}]={s!r} out of uint16 range"
                )
        if self.next_image_idx < 0 or self.next_image_idx > MHSP_MAX_IMAGES:
            raise MongrelKVValidationError(
                f"MHSP v3 header next_image_idx ({self.next_image_idx}) exceeds maximum {MHSP_MAX_IMAGES}"
            )
        if (
            not isinstance(self.media_digest, bytes)
            or len(self.media_digest) != HYBRID_FINGERPRINT_BYTES
        ):
            raise MongrelKVValidationError(
                f"MHSP v3 header media_digest must be {HYBRID_FINGERPRINT_BYTES} raw bytes"
            )

        digest_nonzero = any(b != 0 for b in self.media_digest)
        if self.has_media:
            if self.next_image_idx == 0:
                raise MongrelKVValidationError(
                    "MHSP v3 header HAS_MEDIA requires next_image_idx in 1..=16"
                )
            if not digest_nonzero:
                raise MongrelKVValidationError(
                    "MHSP v3 header HAS_MEDIA requires non-zero media_digest"
                )
        else:
            if self.next_image_idx != 0:
                raise MongrelKVValidationError(
                    f"MHSP v3 header next_image_idx ({self.next_image_idx}) must be 0 when HAS_MEDIA is clear"
                )
            if digest_nonzero:
                raise MongrelKVValidationError(
                    "MHSP v3 header media_digest must be all-zero when HAS_MEDIA is clear"
                )

        if self.has_canvas_mrope:
            if self.mrope_delta < -n_pos or self.mrope_delta > tmax:
                raise MongrelKVValidationError(
                    f"MHSP v3 header mrope_delta ({self.mrope_delta}) outside [{-n_pos}, {tmax}]"
                )
            if any(s <= 0 for s in self.mrope_sec):
                raise MongrelKVValidationError(
                    f"MHSP v3 header HAS_CANVAS_MROPE requires non-zero mrope_sec sections (got {self.mrope_sec!r})"
                )
            if 2 * sum(self.mrope_sec) > head_dim:
                raise MongrelKVValidationError(
                    f"MHSP v3 header 2 * sum(mrope_sec) ({2 * sum(self.mrope_sec)}) exceeds head_dim ({head_dim})"
                )
        else:
            if self.mrope_delta != 0:
                raise MongrelKVValidationError(
                    f"MHSP v3 header mrope_delta ({self.mrope_delta}) must be 0 when HAS_CANVAS_MROPE is clear"
                )
            if self.mrope_sec != (0, 0, 0):
                raise MongrelKVValidationError(
                    f"MHSP v3 header mrope_sec ({self.mrope_sec!r}) must be (0, 0, 0) when HAS_CANVAS_MROPE is clear"
                )

    def encode(self, n_pos: int, tmax: int, head_dim: int) -> bytes:
        self.validate(n_pos, tmax, head_dim)
        return struct.pack(
            MHSP_MM_EXT_FMT,
            self.mrope_delta,
            self.mrope_sec[0],
            self.mrope_sec[1],
            self.mrope_sec[2],
            self.mm_flags,
            self.next_image_idx,
            self.media_digest,
        )

    @classmethod
    def decode(
        cls,
        data: Union[bytes, bytearray, memoryview],
        n_pos: int,
        tmax: int,
        head_dim: int,
    ) -> "MhspMultimodalExt":
        if len(data) != MHSP_MM_EXT_BYTES:
            raise MongrelKVValidationError(
                f"MHSP v3 multimodal extension must be {MHSP_MM_EXT_BYTES} bytes, got {len(data)}"
            )
        delta, s0, s1, s2, mm_flags, next_img, digest = struct.unpack(
            MHSP_MM_EXT_FMT, data
        )
        ext = cls(
            mrope_delta=delta,
            mrope_sec=(s0, s1, s2),
            mm_flags=mm_flags,
            next_image_idx=next_img,
            media_digest=digest,
        )
        ext.validate(n_pos, tmax, head_dim)
        return ext

    def verify_media_digest(self, expected_media_digest: Union[str, bytes]) -> None:
        """Constant-time verification of media_digest; fails closed if HAS_MEDIA is clear."""
        if not self.has_media:
            raise MongrelKVSecurityError(
                "MHSP v3 page does not carry HAS_MEDIA media_digest"
            )
        want = _normalize_hex_digest(expected_media_digest, "expected_media_digest")
        if not hmac.compare_digest(self.media_digest.hex(), want):
            raise MongrelKVSecurityError("MHSP v3 media_digest mismatch")


@dataclass(frozen=True)
class Qwen4LayerRow:
    layer_id: int
    layer_type: int
    presence: int
    pool_stride: int
    n_pool: int
    reserved: int = 0

    def validate(self, n_pos: int) -> None:
        if self.layer_type not in (
            MHSP_LAYER_TYPE_GDN,
            MHSP_LAYER_TYPE_QSA,
            MHSP_LAYER_TYPE_MTP,
        ):
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} unknown layer_type {self.layer_type}"
            )
        if self.reserved != 0:
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} reserved field must be 0"
            )
        if self.presence & ~0b1111:
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} unknown presence bits 0x{self.presence:02x}"
            )
        allowed_presence = (
            (MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN)
            if self.layer_type == MHSP_LAYER_TYPE_GDN
            else (MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER)
            if self.layer_type == MHSP_LAYER_TYPE_QSA
            else MHSP_PRESENCE_KV
        )
        if self.presence & ~allowed_presence:
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} of type {self.layer_type} has forbidden presence 0x{self.presence:02x}"
            )
        if self.pool_stride <= 0:
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} pool_stride must be >= 1"
            )
        if (
            self.presence & MHSP_PRESENCE_INDEXER
            and self.pool_stride > MHSP_INDEXER_RING_ENTRIES
        ):
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} indexer pool_stride {self.pool_stride} exceeds ring capacity {MHSP_INDEXER_RING_ENTRIES}"
            )
        expected_pool = n_pos // self.pool_stride
        if self.n_pool != expected_pool:
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} n_pool {self.n_pool} != n_pos // pool_stride ({expected_pool})"
            )

    def encode(self) -> bytes:
        return struct.pack(
            MHSP_LAYER_ROW_FMT,
            self.layer_id,
            self.layer_type,
            self.presence,
            self.pool_stride,
            self.n_pool,
            self.reserved,
        )


@dataclass(frozen=True)
class Qwen4IndexerState:
    ring: np.ndarray  # [64, idx_hd] FP32
    pooled_keys: np.ndarray  # [n_pool, idx_hd] FP32


@dataclass(frozen=True)
class Qwen4GdnState:
    conv_state: Optional[np.ndarray]  # [gdn_dconv - 1, gdn_c] FP32
    state: Optional[np.ndarray]  # [gdn_nv, gdn_dv, gdn_dk] FP32
    raw_state_bytes: Optional[Union[bytes, memoryview]] = None


@dataclass(frozen=True)
class Qwen4LayerState:
    row: Qwen4LayerRow
    k_bytes: Optional[bytes] = None
    v_bytes: Optional[bytes] = None
    indexer: Optional[Qwen4IndexerState] = None
    gdn: Optional[Qwen4GdnState] = None


@dataclass(frozen=True)
class Qwen4StatePage:
    """Validated MHSP v1/v2/v3 page with GDN recurrent state restored to FP32 or raw wire bytes."""

    envelope: HybridEnvelope
    header: Qwen4Header
    layers: Tuple[Qwen4LayerState, ...]
    ple_conv: np.ndarray  # [ple_conv_k - 1, ple_ngram, hc, hidden] FP32 (empty if tensors_decoded=False)
    tok_hist: np.ndarray  # [n_pos] int32
    last_h_nextn: np.ndarray  # [hc, hidden] FP32 (empty if tensors_decoded=False)
    tensors_decoded: bool = True
    multimodal: Optional[MhspMultimodalExt] = None

    @property
    def magic(self) -> bytes:
        return MHSP_MAGIC

    @property
    def recurrent_quant(self) -> HybridRecurrentQuant:
        return self.envelope.recurrent_quant

    @property
    def has_decoded_tensors(self) -> bool:
        return self.tensors_decoded

    @property
    def has_decoded_recurrent_states(self) -> bool:
        if not self.tensors_decoded:
            return False
        for layer in self.layers:
            if layer.row.presence & MHSP_PRESENCE_GDN:
                if layer.gdn is None or layer.gdn.state is None:
                    return False
        return True

    def validate(self) -> None:
        self._validate_inner(check_header_and_rows=True, check_kv_bytes=True)

    def _validate_inner(
        self, *, check_header_and_rows: bool, check_kv_bytes: bool
    ) -> None:
        if check_header_and_rows:
            self.envelope.validate()
            if self.envelope.magic != MHSP_MAGIC:
                raise MongrelKVValidationError("MHSP envelope magic mismatch")
            self.header.validate()
            if (
                self.envelope.version == HYBRID_STATE_PAGE_VERSION_V3
                and self.multimodal is None
            ):
                raise MongrelKVValidationError(
                    "MHSP v3 header requires multimodal extension block"
                )
            if self.multimodal is not None:
                self.multimodal.validate(
                    self.envelope.n_pos, self.envelope.tmax, self.header.head_dim
                )
        expected_rows = self.header.n_layers + self.header.has_mtp
        if len(self.layers) != expected_rows:
            raise MongrelKVValidationError(
                f"MHSP per-layer table has {len(self.layers)} rows, expected {expected_rows}"
            )
        n_pos = self.envelope.n_pos
        kv_bytes = self.header.kv_tensor_bytes(n_pos)
        rquant = self.envelope.recurrent_quant
        state_el = self.header.gdn_state_elements()
        if check_header_and_rows:
            self.header.indexer_ring_elements()
            self.header.gdn_conv_elements()

        qsa_rows = 0
        gdn_rows = 0
        mtp_rows = 0
        seen_ids = set()
        for layer in self.layers:
            row = layer.row
            if check_header_and_rows:
                row.validate(n_pos)
            p = row.presence
            if check_header_and_rows and (p & MHSP_PRESENCE_INDEXER):
                if self.header.idx_hd < 1:
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} has PRESENCE_INDEXER set but header idx_hd == 0"
                    )
                if row.pool_stride != self.header.idx_kpool:
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} indexer pool_stride {row.pool_stride} != header idx_kpool {self.header.idx_kpool}"
                    )
            if self.tensors_decoded:
                has_kv = bool(p & MHSP_PRESENCE_KV)
                if has_kv != (layer.k_bytes is not None) or has_kv != (
                    layer.v_bytes is not None
                ):
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} KV presence mismatch (orphan K/V buffer forbidden)"
                    )
                if has_kv:
                    assert layer.k_bytes is not None and layer.v_bytes is not None
                    validate_raw_wire_buffer(
                        layer.k_bytes, kv_bytes, f"MHSP layer {row.layer_id} K"
                    )
                    validate_raw_wire_buffer(
                        layer.v_bytes, kv_bytes, f"MHSP layer {row.layer_id} V"
                    )
                    if check_kv_bytes:
                        validate_hybrid_kv_bytes(
                            layer.k_bytes,
                            self.header.kv_type,
                            (n_pos, self.header.n_kv_heads, self.header.head_dim),
                        )
                        validate_hybrid_kv_bytes(
                            layer.v_bytes,
                            self.header.kv_type,
                            (n_pos, self.header.n_kv_heads, self.header.head_dim),
                        )
                if bool(p & MHSP_PRESENCE_INDEXER) != (layer.indexer is not None):
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} indexer presence mismatch"
                    )
                if layer.indexer is not None:
                    exp_ring_shape = (MHSP_INDEXER_RING_ENTRIES, self.header.idx_hd)
                    exp_pool_shape = (row.n_pool, self.header.idx_hd)
                    if layer.indexer.ring.shape != exp_ring_shape:
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} indexer ring shape {layer.indexer.ring.shape} != {exp_ring_shape}"
                        )
                    if layer.indexer.pooled_keys.shape != exp_pool_shape:
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} indexer pooled_keys shape {layer.indexer.pooled_keys.shape} != {exp_pool_shape}"
                        )
                if bool(p & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV)) != (
                    layer.gdn is not None
                ):
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} GDN presence mismatch"
                    )
                if layer.gdn is not None:
                    if bool(p & MHSP_PRESENCE_CONV) != (
                        layer.gdn.conv_state is not None
                    ):
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} conv presence mismatch"
                        )
                    has_gdn_state = (layer.gdn.state is not None) or (
                        layer.gdn.raw_state_bytes is not None
                    )
                    if bool(p & MHSP_PRESENCE_GDN) != has_gdn_state:
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} state presence mismatch"
                        )
                    exp_conv_shape = (self.header.gdn_dconv - 1, self.header.gdn_c())
                    exp_state_shape = (
                        self.header.gdn_nv,
                        self.header.gdn_dv,
                        self.header.gdn_dk,
                    )
                    if (
                        layer.gdn.conv_state is not None
                        and layer.gdn.conv_state.shape != exp_conv_shape
                    ):
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} conv shape {layer.gdn.conv_state.shape} != {exp_conv_shape}"
                        )
                    if (
                        layer.gdn.state is not None
                        and layer.gdn.state.shape != exp_state_shape
                    ):
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} state shape {layer.gdn.state.shape} != canonical {exp_state_shape}"
                        )
                    if (
                        layer.gdn.state is None
                        and layer.gdn.raw_state_bytes is not None
                    ):
                        exp_state_bytes = rquant.encoded_byte_len(
                            state_el, f"MHSP layer {row.layer_id} GDN state"
                        )
                        validate_raw_wire_buffer(
                            layer.gdn.raw_state_bytes,
                            exp_state_bytes,
                            f"MHSP layer {row.layer_id} raw_state_bytes",
                        )
                        if check_kv_bytes:
                            validate_recurrent_state_bytes(
                                layer.gdn.raw_state_bytes,
                                state_el,
                                rquant,
                                f"MHSP layer {row.layer_id} GDN state",
                            )
            else:
                if (
                    layer.k_bytes is not None
                    or layer.v_bytes is not None
                    or layer.indexer is not None
                    or layer.gdn is not None
                ):
                    raise MongrelKVValidationError(
                        f"MHSP metadata-only page layer {row.layer_id} must not retain decoded buffers"
                    )
            if row.layer_type in (MHSP_LAYER_TYPE_QSA, MHSP_LAYER_TYPE_GDN):
                if row.layer_type == MHSP_LAYER_TYPE_QSA:
                    qsa_rows += 1
                else:
                    gdn_rows += 1
                if row.layer_id >= self.header.n_layers:
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} must be < n_layers ({self.header.n_layers})"
                    )
                if row.layer_id in seen_ids:
                    raise MongrelKVValidationError(
                        f"MHSP duplicate layer_id {row.layer_id}"
                    )
                seen_ids.add(row.layer_id)
            else:
                mtp_rows += 1
                if row.layer_id != self.header.n_layers:
                    raise MongrelKVValidationError(
                        f"MHSP MTP layer_id {row.layer_id} must equal n_layers ({self.header.n_layers})"
                    )

        if qsa_rows != self.header.n_qsa:
            raise MongrelKVValidationError(
                f"MHSP QSA row count {qsa_rows} != n_qsa {self.header.n_qsa}"
            )
        if gdn_rows != self.header.n_gdn:
            raise MongrelKVValidationError(
                f"MHSP GDN row count {gdn_rows} != n_gdn {self.header.n_gdn}"
            )
        if mtp_rows != self.header.has_mtp:
            raise MongrelKVValidationError(
                f"MHSP MTP row count {mtp_rows} != has_mtp {self.header.has_mtp}"
            )
        if self.tensors_decoded:
            exp_ple_shape = (
                self.header.ple_conv_k - 1,
                self.header.ple_ngram,
                self.header.hc,
                self.header.hidden,
            )
            if self.ple_conv.shape != exp_ple_shape:
                raise MongrelKVValidationError(
                    f"MHSP PLE conv shape {self.ple_conv.shape} != {exp_ple_shape}"
                )
        elif self.ple_conv.size != 0 or self.last_h_nextn.size != 0:
            raise MongrelKVValidationError(
                "MHSP metadata-only page must not retain ple_conv or last_h_nextn buffers"
            )
        if not isinstance(self.tok_hist, np.ndarray):
            raise MongrelKVValidationError(
                "MHSP tok_hist must be an integer numpy array"
            )
        if self.tok_hist.shape != (n_pos,):
            raise MongrelKVValidationError(
                f"MHSP tok_hist shape {self.tok_hist.shape} != ({n_pos},)"
            )
        if self.tok_hist.dtype == np.bool_ or not np.issubdtype(
            self.tok_hist.dtype, np.integer
        ):
            raise MongrelKVValidationError(
                f"MHSP tok_hist dtype must be exact integer, got {self.tok_hist.dtype}"
            )
        max_tok = min(int(self.header.vocab), 0x80000000)
        if np.issubdtype(self.tok_hist.dtype, np.unsignedinteger):
            if np.any(self.tok_hist >= np.uint64(max_tok)):
                raise MongrelKVValidationError(
                    f"MHSP tok_hist contains token outside [0, {max_tok})"
                )
            tok_u4 = np.ascontiguousarray(self.tok_hist, dtype="<u4")
        else:
            tok_i64 = self.tok_hist.astype(np.int64, copy=False)
            if np.any((tok_i64 < 0) | (tok_i64 >= max_tok)):
                raise MongrelKVValidationError(
                    f"MHSP tok_hist contains token outside [0, {max_tok})"
                )
            tok_u4 = np.ascontiguousarray(tok_i64, dtype="<u4")
        computed_prefix = hashlib.sha256(tok_u4.tobytes()).digest()
        if not hmac.compare_digest(computed_prefix, self.envelope.prefix_token_sha256):
            raise MongrelKVValidationError(
                "MHSP envelope prefix_token_sha256 does not match SHA-256(le32(tok_hist))"
            )
        if self.tensors_decoded:
            exp_nextn_shape = (self.header.hc, self.header.hidden)
            if self.last_h_nextn.shape != exp_nextn_shape:
                raise MongrelKVValidationError(
                    f"MHSP last_h_nextn shape {self.last_h_nextn.shape} != {exp_nextn_shape}"
                )


def encode_mhsp(
    page: Qwen4StatePage,
    quant: HybridRecurrentQuant = HybridRecurrentQuant.FP32,
) -> bytes:
    """Serialize a validated `Qwen4StatePage` to MHSP v1/v2 (`multimodal=None`) or v3 (`multimodal!=None`)."""
    if not page.tensors_decoded:
        raise MongrelKVValidationError(
            "Cannot encode metadata-only MHSP page parsed with decode_tensors=False"
        )
    page.validate()
    family_header = page.header.encode()
    if page.multimodal is not None:
        mm_ext_bytes = page.multimodal.encode(
            page.envelope.n_pos, page.envelope.tmax, page.header.head_dim
        )
        header_bytes = MHSP_V3_HEADER_BYTES
    else:
        mm_ext_bytes = b""
        header_bytes = MHSP_V1_V2_HEADER_BYTES

    # Pre-validate aggregate wire AND expanded FP32 budgets BEFORE allocating payload buffers.
    n_pos = page.envelope.n_pos
    kv_wire_pair = _checked_hybrid_byte_len(
        (2, page.header.kv_tensor_bytes(n_pos)), "MHSP KV wire pair"
    )
    kv_fp32_pair = _checked_hybrid_byte_len(
        (2, page.header.kv_f32_bytes(n_pos)),
        "MHSP KV FP32 pair",
        limit=MAX_HYBRID_DECODED_BYTES,
    )
    ring_b = _checked_hybrid_byte_len(
        (page.header.indexer_ring_elements(), 4), "MHSP indexer ring bytes"
    )
    conv_b = _checked_hybrid_byte_len(
        (page.header.gdn_conv_elements(), 4), "MHSP GDN conv bytes"
    )
    state_el = page.header.gdn_state_elements()
    wire_state_b = quant.encoded_byte_len(state_el, "MHSP GDN state")
    fp32_state_b = _checked_hybrid_byte_len(
        (state_el, 4),
        "MHSP expanded FP32 GDN state",
        limit=MAX_HYBRID_DECODED_BYTES,
    )
    ple_b = _checked_hybrid_byte_len(
        (page.header.ple_conv_elements(), 4), "MHSP PLE conv bytes"
    )
    tok_b = _checked_hybrid_byte_len((n_pos, 4), "MHSP tok_hist bytes")
    nextn_b = _checked_hybrid_byte_len(
        (page.header.nextn_elements(), 4), "MHSP last_h_nextn bytes"
    )
    row_table_b = _checked_hybrid_byte_len(
        (len(page.layers), MHSP_LAYER_ROW_BYTES), "MHSP layer rows"
    )
    wire_body = 0
    expanded_body = 0
    for layer in page.layers:
        p = layer.row.presence
        if p & MHSP_PRESENCE_KV:
            wire_body += kv_wire_pair
            expanded_body += kv_fp32_pair
        if p & MHSP_PRESENCE_INDEXER:
            pool_b = _checked_hybrid_byte_len(
                (layer.row.n_pool, page.header.idx_hd, 4), "MHSP pooled indexer bytes"
            )
            wire_body += ring_b + pool_b
            expanded_body += ring_b + pool_b
        if p & MHSP_PRESENCE_CONV:
            wire_body += conv_b
            expanded_body += conv_b
        if p & MHSP_PRESENCE_GDN:
            wire_body += wire_state_b
            expanded_body += fp32_state_b
    tail_b = ple_b + tok_b + nextn_b
    total = header_bytes + row_table_b + wire_body + tail_b
    if total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKVValidationError(
            f"MHSP page {total} bytes exceeds {MAX_HYBRID_PAGE_BYTES}"
        )
    expanded_total = header_bytes + row_table_b + expanded_body + tail_b
    if expanded_total > MAX_HYBRID_DECODED_BYTES:
        raise MongrelKVValidationError(
            f"MHSP materialized FP32 size {expanded_total} exceeds {MAX_HYBRID_DECODED_BYTES}"
        )

    # Keep exact immutable `bytes` (and 1D C-contiguous byte views over exact `bytes`)
    # until the final join; snapshot all other buffer exporters via the buffer protocol
    # (never via Python-level `bytes()` / `__bytes__` or custom `__len__`).
    expected_payload_bytes = total - header_bytes
    chunks: List[Union[bytes, memoryview]] = []
    payload_bytes = 0

    def add(part: Union[bytes, bytearray, memoryview]) -> None:
        nonlocal payload_bytes
        chunk, chunk_nbytes = snapshot_immutable_wire_chunk(part)
        chunks.append(chunk)
        payload_bytes += chunk_nbytes

    for layer in page.layers:
        add(layer.row.encode())
    for layer in page.layers:
        if layer.k_bytes is not None and layer.v_bytes is not None:
            add(layer.k_bytes)
            add(layer.v_bytes)
    for layer in page.layers:
        if layer.indexer is not None:
            add(_pack_finite_f32(layer.indexer.ring, "MHSP indexer ring"))
            add(
                _pack_finite_f32(layer.indexer.pooled_keys, "MHSP pooled indexer keys")
            )
    for layer in page.layers:
        if layer.gdn is not None:
            if layer.gdn.conv_state is not None:
                add(
                    _pack_finite_f32(layer.gdn.conv_state, "MHSP GDN conv state")
                )
            if layer.gdn.state is not None:
                add(quantize_recurrent_state(layer.gdn.state, quant))
            elif layer.gdn.raw_state_bytes is not None:
                if quant == page.recurrent_quant:
                    add(layer.gdn.raw_state_bytes)
                else:
                    restored = dequantize_recurrent_state(
                        layer.gdn.raw_state_bytes,
                        state_el,
                        page.recurrent_quant,
                        f"MHSP layer {layer.row.layer_id} GDN state",
                    )
                    add(quantize_recurrent_state(restored, quant))
    add(_pack_finite_f32(page.ple_conv, "MHSP PLE conv state"))
    add(np.ascontiguousarray(page.tok_hist, dtype="<i4").tobytes())
    add(_pack_finite_f32(page.last_h_nextn, "MHSP last_h_nextn"))

    if payload_bytes != expected_payload_bytes:
        raise MongrelKVValidationError(
            f"MHSP encoded payload size {payload_bytes} != precomputed geometry {expected_payload_bytes}"
        )

    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        version=(
            HYBRID_STATE_PAGE_VERSION_V3
            if page.multimodal is not None
            else quant.wire_version
        ),
        flags=quant.wire_flags,
        header_bytes=header_bytes,
        payload_bytes=payload_bytes,
        n_pos=page.envelope.n_pos,
        tmax=page.envelope.tmax,
        model_fingerprint=page.envelope.model_fingerprint,
        tokenizer_fingerprint=page.envelope.tokenizer_fingerprint,
        adapter_fingerprint=page.envelope.adapter_fingerprint,
        prefix_token_sha256=page.envelope.prefix_token_sha256,
    )
    if mm_ext_bytes:
        return b"".join((env.encode(), family_header, mm_ext_bytes, *chunks))
    return b"".join((env.encode(), family_header, *chunks))


def parse_mhsp(
    blob: Union[bytes, bytearray, memoryview],
    *,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
    validate_numeric: bool = True,
) -> Qwen4StatePage:
    """Strictly parse an MHSP v1, v2, or v3 page.

    - Default (`decode_tensors=True, decode_recurrent_states=True`): restores GDN
      recurrent states once to FP32 and parses all tensors.
    - `decode_tensors=False`: validates envelope, header, optional v3 multimodal
      extension, layer table, exact payload framing, expanded FP32 decompression-bomb
      ceiling, `tok_hist` range + SHA-256, and (when `validate_numeric=True`) in-place
      zero-alloc wire finiteness across all KV/indexer/GDN/PLE/`last_h_nextn` bytes
      with ZERO FP32 recurrent/KV tensor allocation. Pass `validate_numeric=False` for
      O(1) framing+`tok_hist` metadata admission.
    - `decode_recurrent_states=False` (with `decode_tensors=True`): exposes zero-copy
      `raw_state_bytes` on each `Qwen4GdnState` (validated in-place when
      `validate_numeric=True`) so GPU engines can upload INT8-G32/BF16 recurrent
      state straight to device without CPU FP32 expansion.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MongrelKVValidationError("MHSP payload must be bytes")
    if isinstance(blob, bytes):
        mv = memoryview(blob)
    elif isinstance(blob, memoryview) and blob.readonly:
        mv = blob.cast("B") if (blob.format != "B" or blob.ndim != 1) else blob
    else:
        mv = memoryview(bytes(blob))
    if len(mv) < 4 or mv[:4].tobytes() != MHSP_MAGIC:
        raise MongrelKVValidationError(
            f"Expected MHSP magic, got {mv[:4].tobytes()!r}"
        )
    envelope = HybridEnvelope.decode(mv)
    rquant = envelope.recurrent_quant
    family_header_bytes = mv[HYBRID_ENVELOPE_BYTES : envelope.header_bytes]
    payload_bytes = mv[envelope.header_bytes :]
    if envelope.version == HYBRID_STATE_PAGE_VERSION_V3:
        if len(family_header_bytes) != MHSP_FIXED_HEADER_BYTES + MHSP_MM_EXT_BYTES:
            raise MongrelKVValidationError(
                f"MHSP v3 header block must be {MHSP_FIXED_HEADER_BYTES + MHSP_MM_EXT_BYTES} bytes, got {len(family_header_bytes)}"
            )
        header = Qwen4Header.decode(family_header_bytes[:MHSP_FIXED_HEADER_BYTES])
        multimodal: Optional[MhspMultimodalExt] = MhspMultimodalExt.decode(
            family_header_bytes[MHSP_FIXED_HEADER_BYTES:],
            envelope.n_pos,
            envelope.tmax,
            header.head_dim,
        )
    else:
        header = Qwen4Header.decode(family_header_bytes)
        multimodal = None

    n_pos = envelope.n_pos
    kv_bytes = header.kv_tensor_bytes(n_pos)
    ring_el = header.indexer_ring_elements()
    conv_el = header.gdn_conv_elements()
    state_el = header.gdn_state_elements()
    state_wire_bytes = rquant.encoded_byte_len(state_el, "MHSP GDN state bytes")
    ple_el = header.ple_conv_elements()
    nextn_el = header.nextn_elements()

    r = _BinaryReader(payload_bytes)
    expected_rows = header.n_layers + header.has_mtp
    max_rows = r.remaining // MHSP_LAYER_ROW_BYTES
    if expected_rows > max_rows:
        raise MongrelKVValidationError(
            f"MHSP declares {expected_rows} rows but only {max_rows} fit in remaining payload"
        )
    rows: List[Qwen4LayerRow] = []
    for _ in range(expected_rows):
        row = Qwen4LayerRow(*r.unpack(MHSP_LAYER_ROW_FMT, "MHSP layer row"))
        row.validate(n_pos)
        if row.presence & MHSP_PRESENCE_INDEXER:
            if header.idx_hd < 1:
                raise MongrelKVValidationError(
                    f"MHSP layer {row.layer_id} has PRESENCE_INDEXER set but header idx_hd == 0"
                )
            if row.pool_stride != header.idx_kpool:
                raise MongrelKVValidationError(
                    f"MHSP layer {row.layer_id} indexer pool_stride {row.pool_stride} != header idx_kpool {header.idx_kpool}"
                )
        rows.append(row)

    ple_bytes = _checked_hybrid_byte_len((ple_el, 4), "MHSP PLE conv bytes")
    tok_hist_bytes = _checked_hybrid_byte_len((n_pos, 4), "MHSP tok_hist bytes")
    nextn_bytes = _checked_hybrid_byte_len((nextn_el, 4), "MHSP last_h_nextn bytes")
    kv_f32_bytes = header.kv_f32_bytes(n_pos)
    expected_body = 0
    expanded_body = 0
    for row in rows:
        if row.presence & MHSP_PRESENCE_KV:
            pair = _checked_hybrid_byte_len((2, kv_bytes), "MHSP KV pair bytes")
            pair_f32 = _checked_hybrid_byte_len(
                (2, kv_f32_bytes),
                "MHSP materialized FP32 KV pair bytes",
                limit=MAX_HYBRID_DECODED_BYTES,
            )
            expected_body += pair
            expanded_body += pair_f32
        if row.presence & MHSP_PRESENCE_INDEXER:
            ring_b = _checked_hybrid_byte_len((ring_el, 4), "MHSP indexer ring bytes")
            pool_b = _checked_hybrid_byte_len(
                (row.n_pool, header.idx_hd, 4), "MHSP pooled indexer bytes"
            )
            expected_body += ring_b + pool_b
            expanded_body += ring_b + pool_b
        if row.presence & MHSP_PRESENCE_CONV:
            conv_b = _checked_hybrid_byte_len((conv_el, 4), "MHSP GDN conv bytes")
            expected_body += conv_b
            expanded_body += conv_b
        if row.presence & MHSP_PRESENCE_GDN:
            fp32_b = _checked_hybrid_byte_len(
                (state_el, 4),
                "MHSP expanded FP32 GDN state bytes",
                limit=MAX_HYBRID_DECODED_BYTES,
            )
            expected_body += state_wire_bytes
            expanded_body += fp32_b
    expected_body += ple_bytes + tok_hist_bytes + nextn_bytes
    if expected_body != r.remaining:
        raise MongrelKVValidationError(
            f"MHSP payload body length {r.remaining} != expected {expected_body} (including tok_hist)"
        )
    expanded_total = (
        envelope.header_bytes
        + expected_rows * MHSP_LAYER_ROW_BYTES
        + expanded_body
        + ple_bytes
        + tok_hist_bytes
        + nextn_bytes
    )
    if expanded_total > MAX_HYBRID_DECODED_BYTES:
        raise MongrelKVValidationError(
            f"MHSP expanded FP32 size {expanded_total} exceeds {MAX_HYBRID_DECODED_BYTES}"
        )

    kv_shape = (n_pos, header.n_kv_heads, header.head_dim)
    if not decode_tensors:
        if validate_numeric:
            for idx, row in enumerate(rows):
                if row.presence & MHSP_PRESENCE_KV:
                    k_v = r.take_view(kv_bytes, f"MHSP layer {idx} K")
                    v_v = r.take_view(kv_bytes, f"MHSP layer {idx} V")
                    validate_hybrid_kv_bytes(k_v, header.kv_type, kv_shape)
                    validate_hybrid_kv_bytes(v_v, header.kv_type, kv_shape)
            for idx, row in enumerate(rows):
                if row.presence & MHSP_PRESENCE_INDEXER:
                    r.validate_f32(ring_el, f"MHSP layer {idx} indexer ring")
                    r.validate_f32(
                        row.n_pool * header.idx_hd, f"MHSP layer {idx} pooled keys"
                    )
            for idx, row in enumerate(rows):
                if row.presence & MHSP_PRESENCE_CONV:
                    r.validate_f32(conv_el, f"MHSP layer {idx} GDN conv")
                if row.presence & MHSP_PRESENCE_GDN:
                    s_view = r.take_view(
                        state_wire_bytes, f"MHSP layer {idx} GDN state"
                    )
                    validate_recurrent_state_bytes(
                        s_view, state_el, rquant, f"MHSP layer {idx} GDN state"
                    )
            r.validate_f32(ple_el, "MHSP PLE conv state")
            tok_view = r.take_view(tok_hist_bytes, "MHSP tok_hist")
            tok_hist = np.frombuffer(tok_view, dtype="<i4").astype(np.int32, copy=True)
            r.validate_f32(nextn_el, "MHSP last_h_nextn")
        else:
            r.skip(
                expected_body - tok_hist_bytes - nextn_bytes,
                "MHSP tensor payload",
            )
            tok_view = r.take_view(tok_hist_bytes, "MHSP tok_hist")
            tok_hist = np.frombuffer(tok_view, dtype="<i4").astype(np.int32, copy=True)
            r.skip(nextn_bytes, "MHSP last_h_nextn")
        r.expect_end("MHSP payload")
        meta_layers = tuple(Qwen4LayerState(row=rows[i]) for i in range(expected_rows))
        page = Qwen4StatePage(
            envelope=envelope,
            header=header,
            layers=meta_layers,
            ple_conv=np.empty(0, dtype=np.float32),
            tok_hist=tok_hist,
            last_h_nextn=np.empty(0, dtype=np.float32),
            tensors_decoded=False,
            multimodal=multimodal,
        )
        page._validate_inner(check_header_and_rows=False, check_kv_bytes=False)
        return page

    kv_list: List[Optional[Tuple[bytes, bytes]]] = [None] * expected_rows
    for idx, row in enumerate(rows):
        if row.presence & MHSP_PRESENCE_KV:
            k_b = r.take(kv_bytes, f"MHSP layer {idx} K")
            v_b = r.take(kv_bytes, f"MHSP layer {idx} V")
            if validate_numeric:
                validate_hybrid_kv_bytes(k_b, header.kv_type, kv_shape)
                validate_hybrid_kv_bytes(v_b, header.kv_type, kv_shape)
            kv_list[idx] = (k_b, v_b)

    idx_list: List[Optional[Qwen4IndexerState]] = [None] * expected_rows
    for idx, row in enumerate(rows):
        if row.presence & MHSP_PRESENCE_INDEXER:
            ring = r.f32_array(ring_el, f"MHSP layer {idx} indexer ring").reshape(
                MHSP_INDEXER_RING_ENTRIES, header.idx_hd
            )
            pooled = r.f32_array(
                row.n_pool * header.idx_hd, f"MHSP layer {idx} pooled keys"
            ).reshape(row.n_pool, header.idx_hd)
            idx_list[idx] = Qwen4IndexerState(ring=ring, pooled_keys=pooled)

    gdn_list: List[Optional[Qwen4GdnState]] = [None] * expected_rows
    gdn_c = header.gdn_c()
    for idx, row in enumerate(rows):
        if row.presence & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV):
            conv = None
            state = None
            raw_state: Optional[Union[bytes, memoryview]] = None
            if row.presence & MHSP_PRESENCE_CONV:
                conv = r.f32_array(conv_el, f"MHSP layer {idx} GDN conv").reshape(
                    header.gdn_dconv - 1, gdn_c
                )
            if row.presence & MHSP_PRESENCE_GDN:
                s_view = r.take_view(state_wire_bytes, f"MHSP layer {idx} GDN state")
                if decode_recurrent_states:
                    state = dequantize_recurrent_state(
                        s_view, state_el, rquant, f"MHSP layer {idx} GDN state"
                    ).reshape(header.gdn_nv, header.gdn_dv, header.gdn_dk)
                else:
                    if validate_numeric:
                        validate_recurrent_state_bytes(
                            s_view, state_el, rquant, f"MHSP layer {idx} GDN state"
                        )
                    raw_state = s_view
            gdn_list[idx] = Qwen4GdnState(
                conv_state=conv, state=state, raw_state_bytes=raw_state
            )

    ple_conv = r.f32_array(ple_el, "MHSP PLE conv state").reshape(
        header.ple_conv_k - 1, header.ple_ngram, header.hc, header.hidden
    )
    tok_raw = r.take_view(tok_hist_bytes, "MHSP tok_hist")
    tok_hist = np.frombuffer(tok_raw, dtype="<i4").astype(np.int32, copy=True)
    last_h_nextn = r.f32_array(nextn_el, "MHSP last_h_nextn").reshape(
        header.hc, header.hidden
    )
    r.expect_end("MHSP payload")

    layers = tuple(
        Qwen4LayerState(
            row=rows[i],
            k_bytes=kv_list[i][0] if kv_list[i] is not None else None,
            v_bytes=kv_list[i][1] if kv_list[i] is not None else None,
            indexer=idx_list[i],
            gdn=gdn_list[i],
        )
        for i in range(expected_rows)
    )
    page = Qwen4StatePage(
        envelope=envelope,
        header=header,
        layers=layers,
        ple_conv=ple_conv,
        tok_hist=tok_hist,
        last_h_nextn=last_h_nextn,
        tensors_decoded=True,
        multimodal=multimodal,
    )
    page._validate_inner(check_header_and_rows=False, check_kv_bytes=False)
    return page
