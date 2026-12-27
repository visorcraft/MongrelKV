# SPDX-License-Identifier: MIT OR Apache-2.0

"""Qwen4 hybrid recurrent-state (MHSP v1/v2) binary codec."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional, Tuple

import numpy as np

from .security import (
    HYBRID_ENVELOPE_BYTES,
    MAX_HYBRID_PAGE_BYTES,
    MHSP_MAGIC,
    HybridEnvelope,
    HybridRecurrentQuant,
    MongrelKVValidationError,
    _BinaryReader,
    _checked_hybrid_byte_len,
    _pack_finite_f32,
    decode_hybrid_kv_tensor,
    dequantize_recurrent_state,
    quantize_recurrent_state,
)

MHSP_FIXED_HEADER_FMT = "<18IBBBB"
MHSP_FIXED_HEADER_BYTES = struct.calcsize(MHSP_FIXED_HEADER_FMT)  # 76
MHSP_LAYER_ROW_FMT = "<HBBIII"
MHSP_LAYER_ROW_BYTES = struct.calcsize(MHSP_LAYER_ROW_FMT)  # 16
MHSP_INDEXER_RING_ENTRIES = 64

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
            (self.gdn_nv, self.gdn_dk, self.gdn_dv), "MHSP GDN state elements"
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
        if (self.presence & MHSP_PRESENCE_KV) and self.layer_type not in (
            MHSP_LAYER_TYPE_QSA,
            MHSP_LAYER_TYPE_MTP,
        ):
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} of type {self.layer_type} cannot carry KV"
            )
        if self.pool_stride <= 0:
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} pool_stride must be >= 1"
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


@dataclass(frozen=True)
class Qwen4LayerState:
    row: Qwen4LayerRow
    k_bytes: Optional[bytes] = None
    v_bytes: Optional[bytes] = None
    indexer: Optional[Qwen4IndexerState] = None
    gdn: Optional[Qwen4GdnState] = None


@dataclass(frozen=True)
class Qwen4StatePage:
    """Validated MHSP v1/v2 page with GDN recurrent state always restored to FP32."""

    envelope: HybridEnvelope
    header: Qwen4Header
    layers: Tuple[Qwen4LayerState, ...]
    ple_conv: np.ndarray  # [ple_conv_k - 1, ple_ngram, hc, hidden] FP32
    tok_hist: np.ndarray  # [n_pos] int32
    last_h_nextn: np.ndarray  # [hc, hidden] FP32

    @property
    def magic(self) -> bytes:
        return MHSP_MAGIC

    @property
    def recurrent_quant(self) -> HybridRecurrentQuant:
        return self.envelope.recurrent_quant

    def validate(self) -> None:
        self.envelope.validate()
        if self.envelope.magic != MHSP_MAGIC:
            raise MongrelKVValidationError("MHSP envelope magic mismatch")
        self.header.validate()
        expected_rows = self.header.n_layers + self.header.has_mtp
        if len(self.layers) != expected_rows:
            raise MongrelKVValidationError(
                f"MHSP per-layer table has {len(self.layers)} rows, expected {expected_rows}"
            )
        n_pos = self.envelope.n_pos
        kv_bytes = self.header.kv_tensor_bytes(n_pos)
        ring_el = self.header.indexer_ring_elements()
        conv_el = self.header.gdn_conv_elements()
        state_el = self.header.gdn_state_elements()

        qsa_rows = 0
        gdn_rows = 0
        mtp_rows = 0
        seen_ids = set()
        for layer in self.layers:
            row = layer.row
            row.validate(n_pos)
            p = row.presence
            if bool(p & MHSP_PRESENCE_KV) != (
                layer.k_bytes is not None and layer.v_bytes is not None
            ):
                raise MongrelKVValidationError(
                    f"MHSP layer {row.layer_id} KV presence mismatch"
                )
            if layer.k_bytes is not None and layer.v_bytes is not None:
                if len(layer.k_bytes) != kv_bytes or len(layer.v_bytes) != kv_bytes:
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} K/V byte length mismatch"
                    )
                decode_hybrid_kv_tensor(
                    layer.k_bytes,
                    self.header.kv_type,
                    (n_pos, self.header.n_kv_heads, self.header.head_dim),
                )
                decode_hybrid_kv_tensor(
                    layer.v_bytes,
                    self.header.kv_type,
                    (n_pos, self.header.n_kv_heads, self.header.head_dim),
                )
            if bool(p & MHSP_PRESENCE_INDEXER) != (layer.indexer is not None):
                raise MongrelKVValidationError(
                    f"MHSP layer {row.layer_id} indexer presence mismatch"
                )
            if layer.indexer is not None:
                pooled_el = _checked_hybrid_byte_len(
                    (row.n_pool, self.header.idx_hd), "MHSP pooled indexer keys"
                )
                if (
                    layer.indexer.ring.size != ring_el
                    or layer.indexer.pooled_keys.size != pooled_el
                ):
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} indexer size mismatch"
                    )
            if bool(p & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV)) != (
                layer.gdn is not None
            ):
                raise MongrelKVValidationError(
                    f"MHSP layer {row.layer_id} GDN presence mismatch"
                )
            if layer.gdn is not None:
                if bool(p & MHSP_PRESENCE_CONV) != (layer.gdn.conv_state is not None):
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} conv presence mismatch"
                    )
                if bool(p & MHSP_PRESENCE_GDN) != (layer.gdn.state is not None):
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} state presence mismatch"
                    )
                if (
                    layer.gdn.conv_state is not None
                    and layer.gdn.conv_state.size != conv_el
                ):
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} conv length {layer.gdn.conv_state.size} != {conv_el}"
                    )
                if layer.gdn.state is not None and layer.gdn.state.size != state_el:
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} state length {layer.gdn.state.size} != {state_el}"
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
        if self.ple_conv.size != self.header.ple_conv_elements():
            raise MongrelKVValidationError("MHSP PLE conv element count mismatch")
        if self.tok_hist.size != n_pos:
            raise MongrelKVValidationError(
                f"MHSP tok_hist length {self.tok_hist.size} != n_pos {n_pos}"
            )
        if np.any((self.tok_hist < 0) | (self.tok_hist >= self.header.vocab)):
            raise MongrelKVValidationError(
                f"MHSP tok_hist contains token outside [0, {self.header.vocab})"
            )
        if self.last_h_nextn.size != self.header.nextn_elements():
            raise MongrelKVValidationError("MHSP last_h_nextn element count mismatch")


def encode_mhsp(
    page: Qwen4StatePage,
    quant: HybridRecurrentQuant = HybridRecurrentQuant.FP32,
) -> bytes:
    """Serialize a validated `Qwen4StatePage` to MHSP v1 (`FP32`) or v2 (`INT8_G32`/`BF16`)."""
    page.validate()
    family_header = page.header.encode()
    payload = bytearray()
    for layer in page.layers:
        payload.extend(layer.row.encode())
    for layer in page.layers:
        if layer.k_bytes is not None and layer.v_bytes is not None:
            payload.extend(layer.k_bytes)
            payload.extend(layer.v_bytes)
    for layer in page.layers:
        if layer.indexer is not None:
            payload.extend(_pack_finite_f32(layer.indexer.ring, "MHSP indexer ring"))
            payload.extend(
                _pack_finite_f32(layer.indexer.pooled_keys, "MHSP pooled indexer keys")
            )
    for layer in page.layers:
        if layer.gdn is not None:
            if layer.gdn.conv_state is not None:
                payload.extend(
                    _pack_finite_f32(layer.gdn.conv_state, "MHSP GDN conv state")
                )
            if layer.gdn.state is not None:
                payload.extend(quantize_recurrent_state(layer.gdn.state, quant))
    payload.extend(_pack_finite_f32(page.ple_conv, "MHSP PLE conv state"))
    payload.extend(np.ascontiguousarray(page.tok_hist, dtype="<i4").tobytes())
    payload.extend(_pack_finite_f32(page.last_h_nextn, "MHSP last_h_nextn"))

    header_bytes = HYBRID_ENVELOPE_BYTES + len(family_header)
    total = header_bytes + len(payload)
    if total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKVValidationError(
            f"MHSP page {total} bytes exceeds {MAX_HYBRID_PAGE_BYTES}"
        )
    n_gdn_state_rows = sum(
        1 for layer in page.layers if layer.row.presence & MHSP_PRESENCE_GDN
    )
    if n_gdn_state_rows > 0:
        state_el = page.header.gdn_state_elements()
        fp32_bytes = _checked_hybrid_byte_len(
            (state_el, 4), "MHSP expanded FP32 GDN state"
        )
        wire_bytes = quant.encoded_byte_len(state_el, "MHSP GDN state")
        expanded_total = total + max(0, fp32_bytes - wire_bytes) * n_gdn_state_rows
        if expanded_total > MAX_HYBRID_PAGE_BYTES:
            raise MongrelKVValidationError(
                f"MHSP expanded FP32 size {expanded_total} exceeds {MAX_HYBRID_PAGE_BYTES}"
            )

    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        version=quant.wire_version,
        flags=quant.wire_flags,
        header_bytes=header_bytes,
        payload_bytes=len(payload),
        n_pos=page.envelope.n_pos,
        tmax=page.envelope.tmax,
        model_fingerprint=page.envelope.model_fingerprint,
        tokenizer_fingerprint=page.envelope.tokenizer_fingerprint,
        adapter_fingerprint=page.envelope.adapter_fingerprint,
        prefix_token_sha256=page.envelope.prefix_token_sha256,
    )
    return env.encode() + family_header + bytes(payload)


def parse_mhsp(blob: bytes) -> Qwen4StatePage:
    """Strictly parse an MHSP v1 or v2 page, restoring GDN state once to FP32."""
    data = bytes(blob)
    if len(data) < 4 or data[:4] != MHSP_MAGIC:
        raise MongrelKVValidationError(f"Expected MHSP magic, got {data[:4]!r}")
    envelope = HybridEnvelope.decode(data)
    rquant = envelope.recurrent_quant
    family_header_bytes = data[HYBRID_ENVELOPE_BYTES : envelope.header_bytes]
    payload_bytes = data[envelope.header_bytes :]
    header = Qwen4Header.decode(family_header_bytes)

    n_pos = envelope.n_pos
    kv_bytes = header.kv_tensor_bytes(n_pos)
    ring_el = header.indexer_ring_elements()
    conv_el = header.gdn_conv_elements()
    state_el = header.gdn_state_elements()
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
        rows.append(row)

    ple_bytes = _checked_hybrid_byte_len((ple_el, 4), "MHSP PLE conv bytes")
    tok_hist_bytes = _checked_hybrid_byte_len((n_pos, 4), "MHSP tok_hist bytes")
    nextn_bytes = _checked_hybrid_byte_len((nextn_el, 4), "MHSP last_h_nextn bytes")
    expected_body = 0
    expanded_body = 0
    for row in rows:
        if row.presence & MHSP_PRESENCE_KV:
            pair = _checked_hybrid_byte_len((2, kv_bytes), "MHSP KV pair bytes")
            expected_body += pair
            expanded_body += pair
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
            state_b = rquant.encoded_byte_len(state_el, "MHSP GDN state bytes")
            fp32_b = _checked_hybrid_byte_len(
                (state_el, 4), "MHSP expanded FP32 GDN state bytes"
            )
            expected_body += state_b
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
    if expanded_total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKVValidationError(
            f"MHSP expanded FP32 size {expanded_total} exceeds {MAX_HYBRID_PAGE_BYTES}"
        )

    kv_list: List[Optional[Tuple[bytes, bytes]]] = [None] * expected_rows
    for idx, row in enumerate(rows):
        if row.presence & MHSP_PRESENCE_KV:
            k_b = r.take(kv_bytes, f"MHSP layer {idx} K")
            v_b = r.take(kv_bytes, f"MHSP layer {idx} V")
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
            if row.presence & MHSP_PRESENCE_CONV:
                conv = r.f32_array(conv_el, f"MHSP layer {idx} GDN conv").reshape(
                    header.gdn_dconv - 1, gdn_c
                )
            if row.presence & MHSP_PRESENCE_GDN:
                s_bytes = r.take(
                    rquant.encoded_byte_len(state_el, f"MHSP layer {idx} GDN state"),
                    f"MHSP layer {idx} GDN state",
                )
                state = dequantize_recurrent_state(
                    s_bytes, state_el, rquant, f"MHSP layer {idx} GDN state"
                ).reshape(header.gdn_nv, header.gdn_dv, header.gdn_dk)
            gdn_list[idx] = Qwen4GdnState(conv_state=conv, state=state)

    ple_conv = r.f32_array(ple_el, "MHSP PLE conv state").reshape(
        header.ple_conv_k - 1, header.ple_ngram, header.hc, header.hidden
    )
    tok_raw = r.take(tok_hist_bytes, "MHSP tok_hist")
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
    )
    page.validate()
    return page
