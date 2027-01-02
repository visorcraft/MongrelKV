# SPDX-License-Identifier: MIT OR Apache-2.0

"""Cascade 3 / Nemotron-H hybrid recurrent-state (CHSP v1/v2) binary codec."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional, Tuple, Union

import numpy as np

from .security import (
    CHSP_MAGIC,
    HYBRID_ENVELOPE_BYTES,
    MAX_HYBRID_DECODED_BYTES,
    MAX_HYBRID_PAGE_BYTES,
    HybridEnvelope,
    HybridRecurrentQuant,
    MongrelKVValidationError,
    _BinaryReader,
    _checked_hybrid_byte_len,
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
except ImportError:  # pragma: no cover - compare_codec.py loads chsp.py against base security.py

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

CHSP_FIXED_HEADER_FMT = "<13IBBHH"
CHSP_FIXED_HEADER_BYTES = struct.calcsize(CHSP_FIXED_HEADER_FMT)  # 58
CHSP_MAX_LAYERS = 65536


class CascadeKvType(IntEnum):
    """Attention KV layout for CHSP pages (kv_type=2 F32 is explicitly rejected)."""

    F16 = 0
    Q8_0 = 1

    @classmethod
    def from_u8(cls, value: int) -> "CascadeKvType":
        if value == 0:
            return cls.F16
        if value == 1:
            return cls.Q8_0
        if value == 2:
            raise MongrelKVValidationError(
                "CHSP kv_type 2 (F32) is rejected; served Cascade KV is F16 or Q8_0"
            )
        raise MongrelKVValidationError(f"Unknown CHSP kv_type {value}")

    def head_bytes(self, head_dim: int) -> int:
        if head_dim <= 0:
            raise MongrelKVValidationError(
                f"CHSP head_dim must be >= 1, got {head_dim}"
            )
        if self == CascadeKvType.F16:
            return _checked_hybrid_byte_len((head_dim, 2), "CHSP F16 head bytes")
        if head_dim % 32 != 0:
            raise MongrelKVValidationError(
                f"CHSP Q8_0 head_dim ({head_dim}) must be a multiple of 32"
            )
        return _checked_hybrid_byte_len((head_dim // 32, 34), "CHSP Q8_0 head bytes")


@dataclass(frozen=True)
class CascadeHeader:
    hidden: int
    n_mamba: int
    n_attn: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rope_dim: int
    ssm_conv_kernel: int
    ssm_inner_size: int
    ssm_n_groups: int
    ssm_state_size: int
    ssm_n_heads: int
    ssm_head_dim: int
    kv_type: CascadeKvType
    last_hidden_valid: int = 1
    position_contract: bytes = b""
    layer_pattern: bytes = b""

    def conv_dim(self) -> int:
        return self.ssm_inner_size + 2 * self.ssm_n_groups * self.ssm_state_size

    def conv_elements(self) -> int:
        if self.ssm_conv_kernel == 0:
            raise MongrelKVValidationError("CHSP ssm_conv_kernel must be >= 1")
        return _checked_hybrid_byte_len(
            (self.ssm_conv_kernel - 1, self.conv_dim()), "CHSP conv elements"
        )

    def ssm_elements(self) -> int:
        return _checked_hybrid_byte_len(
            (self.ssm_n_heads, self.ssm_head_dim, self.ssm_state_size),
            "CHSP SSM elements",
            limit=MAX_HYBRID_DECODED_BYTES // 4,
        )

    def attn_tensor_bytes(self, n_pos: int) -> int:
        return _checked_hybrid_byte_len(
            (n_pos, self.n_kv_heads, self.kv_type.head_bytes(self.head_dim)),
            "CHSP attention tensor bytes",
        )

    def attn_f32_tensor_bytes(self, n_pos: int) -> int:
        return _checked_hybrid_byte_len(
            (n_pos, self.n_kv_heads, self.head_dim, 4),
            "CHSP materialized FP32 attention tensor bytes",
            limit=MAX_HYBRID_DECODED_BYTES,
        )

    def validate(self) -> None:
        if self.last_hidden_valid != 1:
            raise MongrelKVValidationError(
                f"CHSP last_hidden_valid must be 1 (got {self.last_hidden_valid})"
            )
        if self.hidden <= 0 or self.head_dim <= 0 or self.n_kv_heads <= 0:
            raise MongrelKVValidationError(
                "CHSP hidden, head_dim, and n_kv_heads must be >= 1"
            )
        if (
            self.n_mamba < 0
            or self.n_attn < 0
            or self.n_mamba > CHSP_MAX_LAYERS
            or self.n_attn > CHSP_MAX_LAYERS
        ):
            raise MongrelKVValidationError(
                f"CHSP layer counts (n_mamba={self.n_mamba}, n_attn={self.n_attn}) exceed limit {CHSP_MAX_LAYERS}"
            )
        if self.rope_dim < 0 or (
            self.rope_dim != 0
            and (self.rope_dim % 2 != 0 or self.rope_dim > self.head_dim)
        ):
            raise MongrelKVValidationError(
                f"CHSP non-zero rope_dim ({self.rope_dim}) must be even and <= head_dim ({self.head_dim})"
            )
        if self.n_mamba > 0:
            if (
                self.ssm_n_heads <= 0
                or self.ssm_head_dim <= 0
                or self.ssm_state_size <= 0
            ):
                raise MongrelKVValidationError(
                    "CHSP with n_mamba > 0 requires ssm_n_heads, ssm_head_dim, and ssm_state_size >= 1"
                )
            if self.ssm_inner_size != self.ssm_n_heads * self.ssm_head_dim:
                raise MongrelKVValidationError(
                    f"CHSP ssm_inner_size ({self.ssm_inner_size}) != ssm_n_heads * ssm_head_dim ({self.ssm_n_heads * self.ssm_head_dim})"
                )
        if len(self.position_contract) > 0xFFFF or len(self.layer_pattern) > 0xFFFF:
            raise MongrelKVValidationError(
                "CHSP position_contract / layer_pattern exceeds u16 length"
            )
        if any(b < 0x20 or b > 0x7E for b in self.position_contract):
            raise MongrelKVValidationError(
                "CHSP position_contract must contain printable ASCII bytes only"
            )
        if self.layer_pattern:
            pat_mamba = 0
            pat_attn = 0
            for b in self.layer_pattern:
                if b == ord("M"):
                    pat_mamba += 1
                elif b in (ord("A"), ord("*")):
                    pat_attn += 1
                elif b in (ord("E"), ord("-")):
                    continue
                else:
                    raise MongrelKVValidationError(
                        f"CHSP layer_pattern contains unsupported byte 0x{b:02x}"
                    )
            if pat_mamba != self.n_mamba or pat_attn != self.n_attn:
                raise MongrelKVValidationError(
                    f"CHSP layer_pattern declares ({pat_mamba} Mamba, {pat_attn} Attn) != header ({self.n_mamba}, {self.n_attn})"
                )
        self.kv_type.head_bytes(self.head_dim)
        self.conv_elements()
        self.ssm_elements()

    def encode(self) -> bytes:
        self.validate()
        return (
            struct.pack(
                CHSP_FIXED_HEADER_FMT,
                self.hidden,
                self.n_mamba,
                self.n_attn,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                self.rope_dim,
                self.ssm_conv_kernel,
                self.ssm_inner_size,
                self.ssm_n_groups,
                self.ssm_state_size,
                self.ssm_n_heads,
                self.ssm_head_dim,
                int(self.kv_type),
                self.last_hidden_valid,
                len(self.position_contract),
                len(self.layer_pattern),
            )
            + self.position_contract
            + self.layer_pattern
        )

    @classmethod
    def decode(cls, data: bytes) -> "CascadeHeader":
        r = _BinaryReader(data)
        vals = r.unpack(CHSP_FIXED_HEADER_FMT, "CHSP fixed header")
        contract_len = vals[15]
        pattern_len = vals[16]
        position_contract = r.take(contract_len, "CHSP position_contract")
        layer_pattern = r.take(pattern_len, "CHSP layer_pattern")
        r.expect_end("CHSP family header")
        hdr = cls(
            hidden=vals[0],
            n_mamba=vals[1],
            n_attn=vals[2],
            n_heads=vals[3],
            n_kv_heads=vals[4],
            head_dim=vals[5],
            rope_dim=vals[6],
            ssm_conv_kernel=vals[7],
            ssm_inner_size=vals[8],
            ssm_n_groups=vals[9],
            ssm_state_size=vals[10],
            ssm_n_heads=vals[11],
            ssm_head_dim=vals[12],
            kv_type=CascadeKvType.from_u8(vals[13]),
            last_hidden_valid=vals[14],
            position_contract=position_contract,
            layer_pattern=layer_pattern,
        )
        hdr.validate()
        return hdr


@dataclass(frozen=True)
class CascadeMambaLayer:
    conv_state: np.ndarray  # [ssm_conv_kernel - 1, conv_dim] FP32
    ssm_state: Optional[np.ndarray]  # [ssm_n_heads, ssm_head_dim, ssm_state_size] FP32
    raw_state_bytes: Optional[Union[bytes, memoryview]] = None


@dataclass(frozen=True)
class CascadeAttnLayer:
    k_bytes: bytes
    v_bytes: bytes


@dataclass(frozen=True)
class CascadeStatePage:
    """Validated CHSP v1/v2 page with Mamba-2 SSM state restored to FP32 or raw wire bytes."""

    envelope: HybridEnvelope
    header: CascadeHeader
    mamba_layers: Tuple[CascadeMambaLayer, ...]
    attn_layers: Tuple[CascadeAttnLayer, ...]
    last_hidden: np.ndarray  # [hidden] FP32 (empty if tensors_decoded=False)
    tensors_decoded: bool = True

    @property
    def magic(self) -> bytes:
        return CHSP_MAGIC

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
        return all(ml.ssm_state is not None for ml in self.mamba_layers)

    def validate(self) -> None:
        self._validate_inner(check_header=True, check_kv_bytes=True)

    def _validate_inner(self, *, check_header: bool, check_kv_bytes: bool) -> None:
        if check_header:
            self.envelope.validate()
            if self.envelope.magic != CHSP_MAGIC:
                raise MongrelKVValidationError("CHSP envelope magic mismatch")
            self.header.validate()
        if not self.tensors_decoded:
            if self.mamba_layers or self.attn_layers or self.last_hidden.size != 0:
                raise MongrelKVValidationError(
                    "CHSP metadata-only page must not retain decoded layer/hidden buffers"
                )
            return
        if len(self.mamba_layers) != self.header.n_mamba:
            raise MongrelKVValidationError(
                f"CHSP mamba layer count {len(self.mamba_layers)} != n_mamba {self.header.n_mamba}"
            )
        if len(self.attn_layers) != self.header.n_attn:
            raise MongrelKVValidationError(
                f"CHSP attn layer count {len(self.attn_layers)} != n_attn {self.header.n_attn}"
            )
        exp_conv_shape = (self.header.ssm_conv_kernel - 1, self.header.conv_dim())
        exp_ssm_shape = (
            self.header.ssm_n_heads,
            self.header.ssm_head_dim,
            self.header.ssm_state_size,
        )
        rquant = self.envelope.recurrent_quant
        ssm_el = self.header.ssm_elements()
        exp_ssm_bytes = rquant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")
        for idx, layer in enumerate(self.mamba_layers):
            if layer.conv_state.shape != exp_conv_shape:
                raise MongrelKVValidationError(
                    f"CHSP mamba layer {idx} conv shape {layer.conv_state.shape} != {exp_conv_shape}"
                )
            if layer.ssm_state is not None:
                if layer.ssm_state.shape != exp_ssm_shape:
                    raise MongrelKVValidationError(
                        f"CHSP mamba layer {idx} ssm shape {layer.ssm_state.shape} != {exp_ssm_shape}"
                    )
            elif layer.raw_state_bytes is not None:
                validate_raw_wire_buffer(
                    layer.raw_state_bytes,
                    exp_ssm_bytes,
                    f"CHSP mamba layer {idx} raw_state_bytes",
                )
                if check_kv_bytes:
                    validate_recurrent_state_bytes(
                        layer.raw_state_bytes,
                        ssm_el,
                        rquant,
                        f"CHSP mamba layer {idx} ssm",
                    )
            else:
                raise MongrelKVValidationError(
                    f"CHSP mamba layer {idx} missing both ssm_state and raw_state_bytes"
                )
        n_pos = self.envelope.n_pos
        tensor_bytes = self.header.attn_tensor_bytes(n_pos)
        for idx, layer in enumerate(self.attn_layers):
            validate_raw_wire_buffer(
                layer.k_bytes, tensor_bytes, f"CHSP attn layer {idx} K"
            )
            validate_raw_wire_buffer(
                layer.v_bytes, tensor_bytes, f"CHSP attn layer {idx} V"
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
        if self.last_hidden.shape != (self.header.hidden,):
            raise MongrelKVValidationError(
                f"CHSP last_hidden shape {self.last_hidden.shape} != ({self.header.hidden},)"
            )


def encode_chsp(
    page: CascadeStatePage,
    quant: HybridRecurrentQuant = HybridRecurrentQuant.FP32,
) -> bytes:
    """Serialize a validated `CascadeStatePage` to CHSP v1 (`FP32`) or v2 (`INT8_G32`/`BF16`)."""
    if not page.tensors_decoded:
        raise MongrelKVValidationError(
            "Cannot encode metadata-only CHSP page parsed with decode_tensors=False"
        )
    page.validate()
    family_header = page.header.encode()
    header_bytes = HYBRID_ENVELOPE_BYTES + len(family_header)

    # Pre-validate aggregate wire AND expanded FP32 budgets BEFORE allocating payload buffers.
    conv_el = page.header.conv_elements()
    ssm_el = page.header.ssm_elements()
    conv_bytes = _checked_hybrid_byte_len((conv_el, 4), "CHSP conv bytes")
    ssm_bytes = quant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")
    total_mamba_wire = _checked_hybrid_byte_len(
        (page.header.n_mamba, conv_bytes + ssm_bytes), "CHSP total mamba wire"
    )
    total_attn_wire = _checked_hybrid_byte_len(
        (page.header.n_attn, 2, page.header.attn_tensor_bytes(page.envelope.n_pos)),
        "CHSP total attn wire",
    )
    last_hidden_bytes = _checked_hybrid_byte_len(
        (page.header.hidden, 4), "CHSP last_hidden"
    )
    total = header_bytes + total_mamba_wire + total_attn_wire + last_hidden_bytes
    if total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKVValidationError(
            f"CHSP page {total} bytes exceeds {MAX_HYBRID_PAGE_BYTES}"
        )
    expanded_mamba_layer = _checked_hybrid_byte_len(
        (conv_el + ssm_el, 4),
        "CHSP expanded FP32 mamba layer",
        limit=MAX_HYBRID_DECODED_BYTES,
    )
    expanded_total = (
        header_bytes
        + _checked_hybrid_byte_len(
            (page.header.n_mamba, expanded_mamba_layer),
            "CHSP expanded FP32 mamba",
            limit=MAX_HYBRID_DECODED_BYTES,
        )
        + _checked_hybrid_byte_len(
            (
                page.header.n_attn,
                2,
                page.header.attn_f32_tensor_bytes(page.envelope.n_pos),
            ),
            "CHSP materialized FP32 attn",
            limit=MAX_HYBRID_DECODED_BYTES,
        )
        + last_hidden_bytes
    )
    if expanded_total > MAX_HYBRID_DECODED_BYTES:
        raise MongrelKVValidationError(
            f"CHSP expanded FP32 size {expanded_total} exceeds {MAX_HYBRID_DECODED_BYTES}"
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

    for idx, layer in enumerate(page.mamba_layers):
        add(_pack_finite_f32(layer.conv_state, "CHSP conv state"))
        if layer.ssm_state is not None:
            add(quantize_recurrent_state(layer.ssm_state, quant))
        else:
            assert layer.raw_state_bytes is not None
            if quant == page.recurrent_quant:
                add(layer.raw_state_bytes)
            else:
                restored = dequantize_recurrent_state(
                    layer.raw_state_bytes,
                    ssm_el,
                    page.recurrent_quant,
                    f"CHSP mamba layer {idx} ssm",
                )
                add(quantize_recurrent_state(restored, quant))
    for layer in page.attn_layers:
        add(layer.k_bytes)
        add(layer.v_bytes)
    add(_pack_finite_f32(page.last_hidden, "CHSP last_hidden"))

    if payload_bytes != expected_payload_bytes:
        raise MongrelKVValidationError(
            f"CHSP encoded payload size {payload_bytes} != precomputed geometry {expected_payload_bytes}"
        )

    env = HybridEnvelope(
        magic=CHSP_MAGIC,
        version=quant.wire_version,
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
    return b"".join((env.encode(), family_header, *chunks))


def parse_chsp(
    blob: Union[bytes, bytearray, memoryview],
    *,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
    validate_numeric: bool = True,
) -> CascadeStatePage:
    """Strictly parse a CHSP v1 or v2 page.

    - Default (`decode_tensors=True, decode_recurrent_states=True`): restores Mamba-2
      SSM state once to FP32.
    - `decode_tensors=False`: validates envelope, header, layer pattern, exact payload
      framing, 256 MiB expanded FP32 decompression-bomb ceiling, and (when
      `validate_numeric=True`) in-place zero-alloc wire finiteness across all Mamba
      conv/SSM, attention KV, and `last_hidden` bytes with ZERO FP32 recurrent/KV
      tensor allocation. Pass `validate_numeric=False` for O(1) framing metadata parse.
    - `decode_recurrent_states=False` (with `decode_tensors=True`): exposes zero-copy
      `raw_state_bytes` on each `CascadeMambaLayer` (validated in-place when
      `validate_numeric=True`) so GPU engines can upload INT8-G32/BF16 recurrent
      state straight to device without CPU FP32 expansion.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MongrelKVValidationError("CHSP payload must be bytes")
    if isinstance(blob, bytes):
        mv = memoryview(blob)
    elif isinstance(blob, memoryview) and blob.readonly:
        mv = blob.cast("B") if (blob.format != "B" or blob.ndim != 1) else blob
    else:
        mv = memoryview(bytes(blob))
    if len(mv) < 4 or mv[:4].tobytes() != CHSP_MAGIC:
        raise MongrelKVValidationError(
            f"Expected CHSP magic, got {mv[:4].tobytes()!r}"
        )
    envelope = HybridEnvelope.decode(mv)
    rquant = envelope.recurrent_quant
    family_header_bytes = mv[HYBRID_ENVELOPE_BYTES : envelope.header_bytes]
    payload_bytes = mv[envelope.header_bytes :]
    header = CascadeHeader.decode(family_header_bytes)

    conv_el = header.conv_elements()
    ssm_el = header.ssm_elements()
    tensor_bytes = header.attn_tensor_bytes(envelope.n_pos)
    conv_bytes = _checked_hybrid_byte_len((conv_el, 4), "CHSP conv bytes")
    ssm_bytes = rquant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")
    total_mamba_bytes = _checked_hybrid_byte_len(
        (header.n_mamba, conv_bytes + ssm_bytes), "CHSP total mamba bytes"
    )
    total_attn_bytes = _checked_hybrid_byte_len(
        (header.n_attn, 2, tensor_bytes), "CHSP total attn bytes"
    )
    last_hidden_bytes = _checked_hybrid_byte_len(
        (header.hidden, 4), "CHSP last_hidden bytes"
    )
    expected_payload = total_mamba_bytes + total_attn_bytes + last_hidden_bytes
    if expected_payload != len(payload_bytes):
        raise MongrelKVValidationError(
            f"CHSP payload length {len(payload_bytes)} does not match header geometry ({expected_payload} expected)"
        )
    expanded_mamba_layer = _checked_hybrid_byte_len(
        (conv_el + ssm_el, 4),
        "CHSP expanded FP32 mamba layer",
        limit=MAX_HYBRID_DECODED_BYTES,
    )
    expanded_attn_bytes = _checked_hybrid_byte_len(
        (header.n_attn, 2, header.attn_f32_tensor_bytes(envelope.n_pos)),
        "CHSP materialized FP32 attn bytes",
        limit=MAX_HYBRID_DECODED_BYTES,
    )
    expanded_total = (
        envelope.header_bytes
        + _checked_hybrid_byte_len(
            (header.n_mamba, expanded_mamba_layer),
            "CHSP expanded FP32 mamba",
            limit=MAX_HYBRID_DECODED_BYTES,
        )
        + expanded_attn_bytes
        + last_hidden_bytes
    )
    if expanded_total > MAX_HYBRID_DECODED_BYTES:
        raise MongrelKVValidationError(
            f"CHSP expanded FP32 size {expanded_total} exceeds {MAX_HYBRID_DECODED_BYTES}"
        )

    r = _BinaryReader(payload_bytes)
    kv_shape = (envelope.n_pos, header.n_kv_heads, header.head_dim)
    if not decode_tensors:
        if validate_numeric:
            for idx in range(header.n_mamba):
                r.validate_f32(conv_el, f"CHSP mamba layer {idx} conv")
                ssm_view = r.take_view(ssm_bytes, f"CHSP mamba layer {idx} ssm")
                validate_recurrent_state_bytes(
                    ssm_view, ssm_el, rquant, f"CHSP mamba layer {idx} ssm"
                )
            for idx in range(header.n_attn):
                k_v = r.take_view(tensor_bytes, f"CHSP attn layer {idx} K")
                v_v = r.take_view(tensor_bytes, f"CHSP attn layer {idx} V")
                validate_hybrid_kv_bytes(k_v, header.kv_type, kv_shape)
                validate_hybrid_kv_bytes(v_v, header.kv_type, kv_shape)
            r.validate_f32(header.hidden, "CHSP last_hidden")
            r.expect_end("CHSP payload")
        page = CascadeStatePage(
            envelope=envelope,
            header=header,
            mamba_layers=(),
            attn_layers=(),
            last_hidden=np.empty(0, dtype=np.float32),
            tensors_decoded=False,
        )
        page._validate_inner(check_header=False, check_kv_bytes=False)
        return page

    conv_dim = header.conv_dim()
    mamba_layers: List[CascadeMambaLayer] = []
    for idx in range(header.n_mamba):
        conv_state = r.f32_array(conv_el, f"CHSP mamba layer {idx} conv").reshape(
            header.ssm_conv_kernel - 1, conv_dim
        )
        ssm_view = r.take_view(ssm_bytes, f"CHSP mamba layer {idx} ssm")
        if decode_recurrent_states:
            ssm_state: Optional[np.ndarray] = dequantize_recurrent_state(
                ssm_view, ssm_el, rquant, f"CHSP mamba layer {idx} ssm"
            ).reshape(header.ssm_n_heads, header.ssm_head_dim, header.ssm_state_size)
            raw_ssm: Optional[Union[bytes, memoryview]] = None
        else:
            if validate_numeric:
                validate_recurrent_state_bytes(
                    ssm_view, ssm_el, rquant, f"CHSP mamba layer {idx} ssm"
                )
            ssm_state = None
            raw_ssm = ssm_view
        mamba_layers.append(
            CascadeMambaLayer(
                conv_state=conv_state,
                ssm_state=ssm_state,
                raw_state_bytes=raw_ssm,
            )
        )
    attn_layers: List[CascadeAttnLayer] = []
    for idx in range(header.n_attn):
        k_b = r.take(tensor_bytes, f"CHSP attn layer {idx} K")
        v_b = r.take(tensor_bytes, f"CHSP attn layer {idx} V")
        if validate_numeric:
            validate_hybrid_kv_bytes(k_b, header.kv_type, kv_shape)
            validate_hybrid_kv_bytes(v_b, header.kv_type, kv_shape)
        attn_layers.append(CascadeAttnLayer(k_bytes=k_b, v_bytes=v_b))
    last_hidden = r.f32_array(header.hidden, "CHSP last_hidden")
    r.expect_end("CHSP payload")

    page = CascadeStatePage(
        envelope=envelope,
        header=header,
        mamba_layers=tuple(mamba_layers),
        attn_layers=tuple(attn_layers),
        last_hidden=last_hidden,
        tensors_decoded=True,
    )
    page._validate_inner(check_header=False, check_kv_bytes=False)
    return page
