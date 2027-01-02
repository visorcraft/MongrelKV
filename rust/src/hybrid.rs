//! Shared hybrid recurrent-state page substrate (`MHSP` v1/v2/v3 and `CHSP` v1/v2):
//! common 152-byte envelope, magic dispatch, bounds-checked cursor, disk-only
//! recurrent-state quantization (`Int8Group32` / `Bf16` restored once to FP32),
//! and FP16 / Q8_0 attention KV validation and dequantization.

use std::mem::MaybeUninit;
use std::sync::Mutex;

use crate::{
    bf16_is_non_finite, bf16_to_f32, f16_is_non_finite, f16_to_f32, f32_to_bf16, f32_to_f16,
    security::constant_time_eq, Error, Result,
};

/// Cascade 3 hybrid-state page magic (`CHSP`).
pub const CHSP_MAGIC: [u8; 4] = *b"CHSP";
/// Qwen4 hybrid-state page magic (`MHSP`).
pub const MHSP_MAGIC: [u8; 4] = *b"MHSP";
/// Wire version 1 (unquantized FP32 recurrent state).
pub const HYBRID_STATE_PAGE_VERSION_V1: u16 = 1;
/// Wire version 2 (disk-only quantized recurrent state, restored to FP32 once on load).
pub const HYBRID_STATE_PAGE_VERSION_V2: u16 = 2;
/// Wire version 3 (MHSP-only additive multimodal extension header, 272 bytes).
pub const HYBRID_STATE_PAGE_VERSION_V3: u16 = 3;
/// Default ceiling on one serialized hybrid-state page (1 GiB wire bytes).
pub const MAX_HYBRID_PAGE_BYTES: usize = 1024 * 1024 * 1024;
/// Default ceiling on materialized FP32 hybrid-state page size (4 GiB on 64-bit, 1 GiB on 32-bit).
#[cfg(target_pointer_width = "64")]
pub const MAX_HYBRID_DECODED_BYTES: usize = 4 * 1024 * 1024 * 1024;
/// Default ceiling on materialized FP32 hybrid-state page size on 32-bit targets (1 GiB).
#[cfg(not(target_pointer_width = "64"))]
pub const MAX_HYBRID_DECODED_BYTES: usize = 1024 * 1024 * 1024;
/// Fixed common-envelope size in bytes.
pub const HYBRID_ENVELOPE_BYTES: usize = 152;
/// Complete MHSP v3 header byte length (`152 + 76 + 44 = 272`).
const MHSP_V3_ENVELOPE_HEADER_BYTES: u32 = 272;
/// Raw SHA-256 fingerprint width in bytes.
pub const HYBRID_FINGERPRINT_BYTES: usize = 32;
/// Group size for `HybridRecurrentQuant::Int8Group32` blocks.
pub const HYBRID_RECURRENT_GROUP_SIZE: usize = 32;
/// Byte size of one Q8_0 block (2-byte FP16 scale + 32 signed int8 elements).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// `flags` bit 0 carries `enable_thinking`, which must always be 0 in v1 and v2.
const FLAG_ENABLE_THINKING: u16 = 0x0001;
/// `flags` bits 1..=3 carry the v2 recurrent-state quantization code (must be 0 in v1).
pub const HYBRID_FLAG_RECURRENT_QUANT_MASK: u16 = 0x000E;
/// v2 recurrent-state quantization code 1: symmetric per-group-32 INT8 with FP16 scale.
pub const HYBRID_FLAG_RECURRENT_QUANT_INT8_G32: u16 = 0x0002;
/// v2 recurrent-state quantization code 2: IEEE-754 BF16.
pub const HYBRID_FLAG_RECURRENT_QUANT_BF16: u16 = 0x0004;

/// Disk storage layout for fixed-size recurrent state matrices (`gdn.state` in `MHSP`,
/// `ssm_state` in `CHSP`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum HybridRecurrentQuant {
    /// Unquantized FP32 recurrent state (`v1`, `flags == 0`).
    #[default]
    Fp32,
    /// Symmetric per-group-32 INT8 with IEEE-754 FP16 scale (`v2`, `34 B / 32` elems,
    /// `2 + rem` bytes for any partial tail group).
    Int8Group32,
    /// IEEE-754 BF16 (`v2`, `2 B / elem`).
    Bf16,
}

impl HybridRecurrentQuant {
    pub const fn wire_version(self) -> u16 {
        match self {
            Self::Fp32 => HYBRID_STATE_PAGE_VERSION_V1,
            Self::Int8Group32 | Self::Bf16 => HYBRID_STATE_PAGE_VERSION_V2,
        }
    }

    pub const fn wire_flags(self) -> u16 {
        match self {
            Self::Fp32 => 0,
            Self::Int8Group32 => HYBRID_FLAG_RECURRENT_QUANT_INT8_G32,
            Self::Bf16 => HYBRID_FLAG_RECURRENT_QUANT_BF16,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Int8Group32 => "int8_g32",
            Self::Bf16 => "bf16",
        }
    }

    /// Exact serialized byte length of a recurrent tensor with `n_elements` FP32 entries.
    pub fn encoded_byte_len(self, n_elements: usize, what: &str) -> Result<usize> {
        let n = n_elements as u64;
        match self {
            Self::Fp32 => checked_byte_len(&[n, 4], what),
            Self::Bf16 => checked_byte_len(&[n, 2], what),
            Self::Int8Group32 => {
                let n_groups = n.div_ceil(HYBRID_RECURRENT_GROUP_SIZE as u64);
                let scale_bytes = n_groups
                    .checked_mul(2)
                    .ok_or_else(|| Error::Validation(format!("{what} byte size overflow")))?;
                let total = scale_bytes
                    .checked_add(n)
                    .ok_or_else(|| Error::Validation(format!("{what} byte size overflow")))?;
                if total > MAX_HYBRID_PAGE_BYTES as u64 {
                    return Err(Error::Validation(format!(
                        "{what} byte size {total} exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
                    )));
                }
                usize::try_from(total)
                    .map_err(|_| Error::Validation(format!("{what} size overflow")))
            }
        }
    }
}

/// Family that owns one hybrid-state page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HybridFamily {
    Cascade,
    Qwen4,
}

impl HybridFamily {
    pub const fn magic(self) -> [u8; 4] {
        match self {
            Self::Cascade => CHSP_MAGIC,
            Self::Qwen4 => MHSP_MAGIC,
        }
    }

    pub fn from_magic(magic: &[u8; 4]) -> Option<Self> {
        match *magic {
            CHSP_MAGIC => Some(Self::Cascade),
            MHSP_MAGIC => Some(Self::Qwen4),
            _ => None,
        }
    }

    pub const fn representation_kind(self) -> &'static str {
        match self {
            Self::Cascade => "cascade_hybrid_state",
            Self::Qwen4 => "qwen4_hybrid_state",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cascade => "cascade",
            Self::Qwen4 => "qwen4",
        }
    }
}

/// Common 152-byte envelope shared by `CHSP` (v1/v2) and `MHSP` (v1/v2/v3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridEnvelope {
    pub magic: [u8; 4],
    pub version: u16,
    pub flags: u16,
    pub header_bytes: u32,
    pub payload_bytes: u32,
    pub n_pos: u32,
    pub tmax: u32,
    pub model_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
    pub tokenizer_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
    pub adapter_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
    pub prefix_token_sha256: [u8; HYBRID_FINGERPRINT_BYTES],
}

impl HybridEnvelope {
    pub fn new(
        family: HybridFamily,
        n_pos: u32,
        tmax: u32,
        model_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        tokenizer_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        adapter_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        prefix_token_sha256: [u8; HYBRID_FINGERPRINT_BYTES],
    ) -> Self {
        Self::new_with_quant(
            family,
            n_pos,
            tmax,
            model_fingerprint,
            tokenizer_fingerprint,
            adapter_fingerprint,
            prefix_token_sha256,
            HybridRecurrentQuant::Fp32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_quant(
        family: HybridFamily,
        n_pos: u32,
        tmax: u32,
        model_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        tokenizer_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        adapter_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        prefix_token_sha256: [u8; HYBRID_FINGERPRINT_BYTES],
        recurrent_quant: HybridRecurrentQuant,
    ) -> Self {
        Self {
            magic: family.magic(),
            version: recurrent_quant.wire_version(),
            flags: recurrent_quant.wire_flags(),
            header_bytes: HYBRID_ENVELOPE_BYTES as u32,
            payload_bytes: 0,
            n_pos,
            tmax,
            model_fingerprint,
            tokenizer_fingerprint,
            adapter_fingerprint,
            prefix_token_sha256,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_v3_with_quant(
        n_pos: u32,
        tmax: u32,
        model_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        tokenizer_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        adapter_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        prefix_token_sha256: [u8; HYBRID_FINGERPRINT_BYTES],
        recurrent_quant: HybridRecurrentQuant,
    ) -> Self {
        Self {
            magic: MHSP_MAGIC,
            version: HYBRID_STATE_PAGE_VERSION_V3,
            flags: recurrent_quant.wire_flags(),
            header_bytes: MHSP_V3_ENVELOPE_HEADER_BYTES,
            payload_bytes: 0,
            n_pos,
            tmax,
            model_fingerprint,
            tokenizer_fingerprint,
            adapter_fingerprint,
            prefix_token_sha256,
        }
    }

    pub fn family(&self) -> Result<HybridFamily> {
        HybridFamily::from_magic(&self.magic).ok_or_else(|| {
            Error::Validation(format!(
                "unknown hybrid-state page magic {:02x?}",
                self.magic
            ))
        })
    }

    pub const fn enable_thinking(&self) -> bool {
        self.flags & FLAG_ENABLE_THINKING != 0
    }

    pub fn recurrent_quant(&self) -> Result<HybridRecurrentQuant> {
        match self.version {
            HYBRID_STATE_PAGE_VERSION_V1 => {
                if self.enable_thinking() {
                    return Err(Error::Validation(
                        "hybrid-state page flags bit 0 (enable_thinking) must be 0".into(),
                    ));
                }
                if self.flags != 0 {
                    return Err(Error::Validation(format!(
                        "hybrid-state page reserved flag bits must be zero (flags=0x{:04x})",
                        self.flags
                    )));
                }
                Ok(HybridRecurrentQuant::Fp32)
            }
            HYBRID_STATE_PAGE_VERSION_V2 => {
                if self.enable_thinking() {
                    return Err(Error::Validation(
                        "hybrid-state page flags bit 0 (enable_thinking) must be 0".into(),
                    ));
                }
                if self.flags & !(FLAG_ENABLE_THINKING | HYBRID_FLAG_RECURRENT_QUANT_MASK) != 0 {
                    return Err(Error::Validation(format!(
                        "hybrid-state v2 page reserved flag bits must be zero (flags=0x{:04x})",
                        self.flags
                    )));
                }
                match self.flags & HYBRID_FLAG_RECURRENT_QUANT_MASK {
                    HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 => Ok(HybridRecurrentQuant::Int8Group32),
                    HYBRID_FLAG_RECURRENT_QUANT_BF16 => Ok(HybridRecurrentQuant::Bf16),
                    other => Err(Error::Validation(format!(
                        "hybrid-state v2 page requires a valid recurrent quantization flag (got 0x{other:04x})"
                    ))),
                }
            }
            HYBRID_STATE_PAGE_VERSION_V3 => {
                if self.magic != MHSP_MAGIC {
                    return Err(Error::Validation(format!(
                        "unsupported hybrid-state page version {} for magic {:02x?}",
                        self.version, self.magic
                    )));
                }
                if self.enable_thinking() {
                    return Err(Error::Validation(
                        "hybrid-state page flags bit 0 (enable_thinking) must be 0".into(),
                    ));
                }
                if self.flags & !(FLAG_ENABLE_THINKING | HYBRID_FLAG_RECURRENT_QUANT_MASK) != 0 {
                    return Err(Error::Validation(format!(
                        "hybrid-state v3 page reserved flag bits must be zero (flags=0x{:04x})",
                        self.flags
                    )));
                }
                match self.flags & HYBRID_FLAG_RECURRENT_QUANT_MASK {
                    0 => Ok(HybridRecurrentQuant::Fp32),
                    HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 => Ok(HybridRecurrentQuant::Int8Group32),
                    HYBRID_FLAG_RECURRENT_QUANT_BF16 => Ok(HybridRecurrentQuant::Bf16),
                    other => Err(Error::Validation(format!(
                        "hybrid-state v3 page has invalid recurrent quantization flag (got 0x{other:04x})"
                    ))),
                }
            }
            other => Err(Error::Validation(format!(
                "unsupported hybrid-state page version {other}"
            ))),
        }
    }

    pub fn declared_total_bytes(&self) -> Result<usize> {
        let total = (self.header_bytes as u64)
            .checked_add(self.payload_bytes as u64)
            .ok_or_else(|| Error::Validation("hybrid page size overflow".into()))?;
        usize::try_from(total).map_err(|_| Error::Validation("hybrid page size overflow".into()))
    }

    pub fn validate(&self) -> Result<()> {
        self.family()?;
        self.recurrent_quant()?;
        if (self.header_bytes as usize) < HYBRID_ENVELOPE_BYTES {
            return Err(Error::Validation(format!(
                "hybrid-state header_bytes {} is smaller than the {} byte envelope",
                self.header_bytes, HYBRID_ENVELOPE_BYTES
            )));
        }
        if self.version == HYBRID_STATE_PAGE_VERSION_V3
            && self.header_bytes != MHSP_V3_ENVELOPE_HEADER_BYTES
        {
            return Err(Error::Validation(format!(
                "MHSP v3 header_bytes {} != expected {MHSP_V3_ENVELOPE_HEADER_BYTES}",
                self.header_bytes
            )));
        }
        if self.n_pos == 0 {
            return Err(Error::Validation(
                "hybrid-state page n_pos must be >= 1".into(),
            ));
        }
        if self.tmax == 0 {
            return Err(Error::Validation(
                "hybrid-state page tmax must be >= 1".into(),
            ));
        }
        if self.n_pos > self.tmax {
            return Err(Error::Validation(format!(
                "hybrid-state page n_pos {} exceeds tmax {}",
                self.n_pos, self.tmax
            )));
        }
        let total = self.declared_total_bytes()?;
        if total > MAX_HYBRID_PAGE_BYTES {
            return Err(Error::Validation(format!(
                "hybrid-state page {total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }
        Ok(())
    }

    pub fn write_direct(&self, dst: &mut [u8]) -> Result<()> {
        self.validate()?;
        if dst.len() != HYBRID_ENVELOPE_BYTES {
            return Err(Error::Validation(format!(
                "hybrid-state envelope destination buffer {} != {HYBRID_ENVELOPE_BYTES}",
                dst.len()
            )));
        }
        dst[0..4].copy_from_slice(&self.magic);
        dst[4..6].copy_from_slice(&self.version.to_le_bytes());
        dst[6..8].copy_from_slice(&self.flags.to_le_bytes());
        dst[8..12].copy_from_slice(&self.header_bytes.to_le_bytes());
        dst[12..16].copy_from_slice(&self.payload_bytes.to_le_bytes());
        dst[16..20].copy_from_slice(&self.n_pos.to_le_bytes());
        dst[20..24].copy_from_slice(&self.tmax.to_le_bytes());
        dst[24..56].copy_from_slice(&self.model_fingerprint);
        dst[56..88].copy_from_slice(&self.tokenizer_fingerprint);
        dst[88..120].copy_from_slice(&self.adapter_fingerprint);
        dst[120..152].copy_from_slice(&self.prefix_token_sha256);
        Ok(())
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<()> {
        let mut buf = [0u8; HYBRID_ENVELOPE_BYTES];
        self.write_direct(&mut buf)?;
        out.extend_from_slice(&buf);
        Ok(())
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HYBRID_ENVELOPE_BYTES {
            return Err(Error::Validation(format!(
                "hybrid-state page truncated: {} bytes < {HYBRID_ENVELOPE_BYTES} byte envelope",
                bytes.len()
            )));
        }
        if bytes.len() > MAX_HYBRID_PAGE_BYTES {
            return Err(Error::Validation(format!(
                "hybrid-state page {} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling",
                bytes.len()
            )));
        }
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&bytes[0..4]);
        let fp = |offset: usize| -> Result<[u8; HYBRID_FINGERPRINT_BYTES]> {
            let mut out = [0u8; HYBRID_FINGERPRINT_BYTES];
            let slice = bytes
                .get(offset..offset + HYBRID_FINGERPRINT_BYTES)
                .ok_or_else(|| {
                    Error::Validation("hybrid-state envelope fingerprint truncated".into())
                })?;
            out.copy_from_slice(slice);
            Ok(out)
        };
        let env = Self {
            magic,
            version: read_u16(bytes, 4)?,
            flags: read_u16(bytes, 6)?,
            header_bytes: read_u32(bytes, 8)?,
            payload_bytes: read_u32(bytes, 12)?,
            n_pos: read_u32(bytes, 16)?,
            tmax: read_u32(bytes, 20)?,
            model_fingerprint: fp(24)?,
            tokenizer_fingerprint: fp(56)?,
            adapter_fingerprint: fp(88)?,
            prefix_token_sha256: fp(120)?,
        };
        env.validate()?;
        let total = env.declared_total_bytes()?;
        if total != bytes.len() {
            return Err(Error::Validation(format!(
                "hybrid-state page size mismatch: declared {total} bytes, got {}",
                bytes.len()
            )));
        }
        Ok(env)
    }

    /// Constant-time fingerprint verification; fails closed if required fingerprints
    /// are unconfigured or do not match.
    pub fn verify_fingerprints(
        &self,
        expected_model: Option<&[u8; HYBRID_FINGERPRINT_BYTES]>,
        expected_tokenizer: Option<&[u8; HYBRID_FINGERPRINT_BYTES]>,
        expected_adapter: Option<&[u8; HYBRID_FINGERPRINT_BYTES]>,
    ) -> Result<()> {
        let Some(model) = expected_model else {
            return Err(Error::Security(
                "missing serving-contract model fingerprint for hybrid-state page".into(),
            ));
        };
        let Some(tok) = expected_tokenizer else {
            return Err(Error::Security(
                "missing serving-contract tokenizer fingerprint for hybrid-state page".into(),
            ));
        };
        if !constant_time_eq(&self.model_fingerprint, model) {
            return Err(Error::Security(
                "hybrid-state page model fingerprint mismatch".into(),
            ));
        }
        if !constant_time_eq(&self.tokenizer_fingerprint, tok) {
            return Err(Error::Security(
                "hybrid-state page tokenizer fingerprint mismatch".into(),
            ));
        }
        if let Some(adapter) = expected_adapter {
            if !constant_time_eq(&self.adapter_fingerprint, adapter) {
                return Err(Error::Security(
                    "hybrid-state page adapter fingerprint mismatch".into(),
                ));
            }
        }
        Ok(())
    }

    /// Complete four-digest hybrid serving-contract verification (constant time).
    ///
    /// Pass `[0u8; 32]` for `expected_adapter` when serving a base-only model so
    /// base-only vs adapter-bound pages are explicitly distinguished.
    pub fn verify_serving_contract(
        &self,
        expected_model: &[u8; HYBRID_FINGERPRINT_BYTES],
        expected_tokenizer: &[u8; HYBRID_FINGERPRINT_BYTES],
        expected_adapter: &[u8; HYBRID_FINGERPRINT_BYTES],
        expected_prefix_token_sha256: &[u8; HYBRID_FINGERPRINT_BYTES],
    ) -> Result<()> {
        if !constant_time_eq(&self.model_fingerprint, expected_model) {
            return Err(Error::Security(
                "hybrid-state page model fingerprint mismatch".into(),
            ));
        }
        if !constant_time_eq(&self.tokenizer_fingerprint, expected_tokenizer) {
            return Err(Error::Security(
                "hybrid-state page tokenizer fingerprint mismatch".into(),
            ));
        }
        if !constant_time_eq(&self.adapter_fingerprint, expected_adapter) {
            return Err(Error::Security(
                "hybrid-state page adapter fingerprint mismatch".into(),
            ));
        }
        if !constant_time_eq(&self.prefix_token_sha256, expected_prefix_token_sha256) {
            return Err(Error::Security(
                "hybrid-state page prefix_token_sha256 mismatch".into(),
            ));
        }
        Ok(())
    }
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| Error::Validation("hybrid-state page truncated".into()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| Error::Validation("hybrid-state page truncated".into()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Detect the owning hybrid family from the leading 4-byte magic.
pub fn detect_hybrid_family(bytes: &[u8]) -> Result<HybridFamily> {
    let Some(magic) = bytes.get(0..4) else {
        return Err(Error::Validation(
            "hybrid-state page is shorter than 4 magic bytes".into(),
        ));
    };
    let mut buf = [0u8; 4];
    buf.copy_from_slice(magic);
    HybridFamily::from_magic(&buf)
        .ok_or_else(|| Error::Validation(format!("unknown hybrid-state page magic {:02x?}", buf)))
}

/// Checked multiplication over `u64` factors bounded by `limit`.
pub fn checked_byte_len_with_limit(factors: &[u64], limit: usize, what: &str) -> Result<usize> {
    let mut total: u64 = 1;
    for &f in factors {
        total = total
            .checked_mul(f)
            .ok_or_else(|| Error::Validation(format!("{what} byte size overflow")))?;
    }
    if total > limit as u64 {
        return Err(Error::Validation(format!(
            "{what} byte size {total} exceeds the {limit} byte ceiling"
        )));
    }
    usize::try_from(total).map_err(|_| Error::Validation(format!("{what} size overflow")))
}

/// Checked multiplication over `u64` factors bounded by `MAX_HYBRID_PAGE_BYTES`.
pub fn checked_byte_len(factors: &[u64], what: &str) -> Result<usize> {
    checked_byte_len_with_limit(factors, MAX_HYBRID_PAGE_BYTES, what)
}

/// Bounds-checked cursor over untrusted hybrid-state bytes.
#[derive(Debug)]
pub(crate) struct HybridReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> HybridReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    pub fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| Error::Validation(format!("{what} length overflow")))?;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| {
            Error::Validation(format!(
                "{what} truncated: need {n} bytes, {} remain",
                self.remaining()
            ))
        })?;
        self.pos = end;
        Ok(slice)
    }

    pub fn u8(&mut self, what: &str) -> Result<u8> {
        Ok(self.take(1, what)?[0])
    }

    pub fn u16(&mut self, what: &str) -> Result<u16> {
        let s = self.take(2, what)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    pub fn u32(&mut self, what: &str) -> Result<u32> {
        let s = self.take(4, what)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    pub fn i32(&mut self, what: &str) -> Result<i32> {
        let s = self.take(4, what)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    pub fn f32_vec(&mut self, n: usize, what: &str) -> Result<Vec<f32>> {
        let bytes = self.take(
            n.checked_mul(4)
                .ok_or_else(|| Error::Validation(format!("{what} length overflow")))?,
            what,
        )?;
        let mut out = Vec::new();
        out.try_reserve_exact(n)
            .map_err(|e| Error::Validation(format!("{what} FP32 allocation failed: {e}")))?;
        for chunk in bytes.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(Error::Validation(format!(
                    "{what} contains a non-finite FP32 value"
                )));
            }
            out.push(v);
        }
        Ok(out)
    }

    pub fn recurrent_state_vec(
        &mut self,
        n: usize,
        quant: HybridRecurrentQuant,
        what: &str,
    ) -> Result<Vec<f32>> {
        match quant {
            HybridRecurrentQuant::Fp32 => self.f32_vec(n, what),
            HybridRecurrentQuant::Bf16 => {
                let nbytes = quant.encoded_byte_len(n, what)?;
                let bytes = self.take(nbytes, what)?;
                let mut out = Vec::new();
                out.try_reserve_exact(n).map_err(|e| {
                    Error::Validation(format!("{what} BF16 allocation failed: {e}"))
                })?;
                for chunk in bytes.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    if bf16_is_non_finite(bits) {
                        return Err(Error::Validation(format!(
                            "{what} contains a non-finite BF16 value (0x{bits:04x})"
                        )));
                    }
                    out.push(bf16_to_f32(bits));
                }
                Ok(out)
            }
            HybridRecurrentQuant::Int8Group32 => {
                let nbytes = quant.encoded_byte_len(n, what)?;
                let bytes = self.take(nbytes, what)?;
                let mut out = Vec::new();
                out.try_reserve_exact(n).map_err(|e| {
                    Error::Validation(format!("{what} Int8Group32 allocation failed: {e}"))
                })?;
                let mut cursor = 0usize;
                let mut remaining = n;
                while remaining > 0 {
                    let group_len = remaining.min(HYBRID_RECURRENT_GROUP_SIZE);
                    let s_bits = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
                    cursor += 2;
                    if (s_bits & 0x8000) != 0 {
                        return Err(Error::Validation(format!(
                            "{what} Int8Group32 contains a negative FP16 scale (0x{s_bits:04x})"
                        )));
                    }
                    if f16_is_non_finite(s_bits) {
                        return Err(Error::Validation(format!(
                            "{what} Int8Group32 contains a non-finite FP16 scale (0x{s_bits:04x})"
                        )));
                    }
                    let scale = f16_to_f32(s_bits);
                    if !scale.is_finite() {
                        return Err(Error::Validation(format!(
                            "{what} Int8Group32 decoded a non-finite scale"
                        )));
                    }
                    for &raw_q in &bytes[cursor..cursor + group_len] {
                        let q = raw_q as i8;
                        if q == i8::MIN {
                            return Err(Error::Validation(format!(
                                "{what} Int8Group32 contains non-canonical quantized value -128"
                            )));
                        }
                        if s_bits == 0 && q != 0 {
                            return Err(Error::Validation(format!(
                                "{what} Int8Group32 has zero scale with non-zero quantized element {q}"
                            )));
                        }
                        let v = (q as f32) * scale;
                        if !v.is_finite() {
                            return Err(Error::Validation(format!(
                                "{what} Int8Group32 decoded a non-finite FP32 value"
                            )));
                        }
                        out.push(v);
                    }
                    cursor += group_len;
                    remaining -= group_len;
                }
                debug_assert_eq!(cursor, bytes.len());
                Ok(out)
            }
        }
    }

    pub fn expect_end(&self, what: &str) -> Result<()> {
        if self.remaining() != 0 {
            return Err(Error::Validation(format!(
                "{what} has {} trailing unparsed bytes",
                self.remaining()
            )));
        }
        Ok(())
    }
}

/// Exact IEEE-754 round-to-nearest-even clamped to `[lo, hi]` without calling libm `rintf`.
#[inline]
pub(crate) fn round_ties_even_clamped_i8(x: f32, lo: i8, hi: i8) -> i8 {
    let lo_f = lo as f32;
    let hi_f = hi as f32;
    if x <= lo_f {
        return lo;
    }
    if x >= hi_f {
        return hi;
    }
    let t = x as i32;
    let frac = x - (t as f32);
    let rounded = if frac > 0.5 {
        t + 1
    } else if frac < -0.5 {
        t - 1
    } else if frac == 0.5 {
        if (t & 1) != 0 {
            t + 1
        } else {
            t
        }
    } else if frac == -0.5 {
        if (t & 1) != 0 {
            t - 1
        } else {
            t
        }
    } else {
        t
    };
    rounded as i8
}

/// Deterministic parallel task runner operating on disjoint pre-allocated output slices.
///
/// `requested_threads == 0` auto-selects parallelism when `tasks.len() >= 4` and
/// `work_bytes >= 256 KiB` (capped at `min(available_parallelism, 16, tasks.len())`).
/// `requested_threads == 1` executes strictly sequentially.
/// `requested_threads > 1` forces up to `min(requested_threads, 32, tasks.len())` threads.
/// Errors are always returned in lowest-task-index deterministic order.
pub(crate) fn run_tasks_parallel<T, F>(
    tasks: Vec<T>,
    requested_threads: usize,
    work_bytes: usize,
    f: F,
) -> Result<()>
where
    T: Send,
    F: Fn(T) -> Result<()> + Sync,
{
    const MIN_TASKS: usize = 4;
    const MIN_WORK_BYTES: usize = 256 * 1024;
    const MAX_AUTO_WORKERS: usize = 16;
    const MAX_WORKERS: usize = 32;

    let n_tasks = tasks.len();
    if n_tasks == 0 {
        return Ok(());
    }
    let workers = if requested_threads == 0 {
        if n_tasks >= MIN_TASKS && work_bytes >= MIN_WORK_BYTES {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, MAX_AUTO_WORKERS)
                .min(n_tasks)
        } else {
            1
        }
    } else if requested_threads > 1 && n_tasks > 1 {
        requested_threads.clamp(1, MAX_WORKERS).min(n_tasks)
    } else {
        1
    };

    if workers <= 1 {
        for task in tasks {
            f(task)?;
        }
        return Ok(());
    }

    let queue = Mutex::new(tasks.into_iter().enumerate());
    let first_err: Mutex<Option<(usize, Error)>> = Mutex::new(None);
    let worker_fn = || {
        let mut local_err: Option<(usize, Error)> = None;
        loop {
            let next = match queue.lock() {
                Ok(mut guard) => guard.next(),
                Err(_) => break,
            };
            let Some((idx, task)) = next else {
                break;
            };
            if let Err(err) = f(task) {
                match &local_err {
                    Some((prev_idx, _)) if *prev_idx <= idx => {}
                    _ => local_err = Some((idx, err)),
                }
            }
        }
        if let Some((idx, err)) = local_err {
            if let Ok(mut guard) = first_err.lock() {
                match guard.as_ref() {
                    Some((prev_idx, _)) if *prev_idx <= idx => {}
                    _ => *guard = Some((idx, err)),
                }
            }
        }
    };

    std::thread::scope(|s| {
        for _ in 0..(workers - 1) {
            s.spawn(worker_fn);
        }
        worker_fn();
    });

    if let Some((_, err)) = first_err.into_inner().ok().flatten() {
        return Err(err);
    }
    Ok(())
}

/// Copy `src` bytes into an equal-length uninitialized byte slice.
#[inline]
pub(crate) fn copy_bytes_to_uninit(dst: &mut [MaybeUninit<u8>], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    // SAFETY: `dst` and `src` are valid, non-overlapping slices of identical length `src.len()`.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
    }
}

/// Zero-fill an uninitialized byte slice.
#[inline]
pub(crate) fn fill_zero_uninit(dst: &mut [MaybeUninit<u8>]) {
    // SAFETY: `dst` is valid for `dst.len()` writable bytes and `0u8` is valid for `u8`.
    unsafe {
        std::ptr::write_bytes(dst.as_mut_ptr(), 0, dst.len());
    }
}

/// Validate finite FP32 values and write little-endian bytes directly into uninitialized `dst`.
pub(crate) fn write_f32_slice_uninit(
    dst: &mut [MaybeUninit<u8>],
    values: &[f32],
    what: &str,
) -> Result<()> {
    let expected = values
        .len()
        .checked_mul(4)
        .ok_or_else(|| Error::Validation(format!("{what} length overflow")))?;
    if dst.len() != expected {
        return Err(Error::Validation(format!(
            "{what} destination slice length {} != expected {expected}",
            dst.len()
        )));
    }
    for &v in values {
        if (v.to_bits() & 0x7F80_0000) == 0x7F80_0000 {
            return Err(Error::Validation(format!(
                "{what} contains a non-finite FP32 value"
            )));
        }
    }
    #[cfg(target_endian = "little")]
    {
        if expected > 0 {
            // SAFETY: `values` is valid for `expected = values.len() * 4` readable bytes on
            // little-endian targets, and `dst` is a disjoint writable slice of `expected` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    values.as_ptr().cast::<u8>(),
                    dst.as_mut_ptr().cast::<u8>(),
                    expected,
                );
            }
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (chunk, &v) in dst.chunks_exact_mut(4).zip(values.iter()) {
            copy_bytes_to_uninit(chunk, &v.to_le_bytes());
        }
    }
    Ok(())
}

/// Write recurrent-state FP32 values directly into pre-allocated uninitialized `dst` under
/// `quant`, initializing every byte of `dst` and matching Mindfall bit-for-bit.
pub(crate) fn write_recurrent_state_uninit(
    dst: &mut [MaybeUninit<u8>],
    values: &[f32],
    quant: HybridRecurrentQuant,
    what: &str,
) -> Result<()> {
    let expected = quant.encoded_byte_len(values.len(), what)?;
    if dst.len() != expected {
        return Err(Error::Validation(format!(
            "{what} destination slice length {} != expected {expected}",
            dst.len()
        )));
    }
    match quant {
        HybridRecurrentQuant::Fp32 => write_f32_slice_uninit(dst, values, what),
        HybridRecurrentQuant::Bf16 => {
            for (chunk, &v) in dst.chunks_exact_mut(2).zip(values.iter()) {
                if (v.to_bits() & 0x7F80_0000) == 0x7F80_0000 {
                    return Err(Error::Validation(format!(
                        "{what} contains a non-finite FP32 value"
                    )));
                }
                let bits = f32_to_bf16(v);
                if bf16_is_non_finite(bits) {
                    return Err(Error::Validation(format!(
                        "{what} BF16 value overflowed to non-finite (value={v})"
                    )));
                }
                copy_bytes_to_uninit(chunk, &bits.to_le_bytes());
            }
            Ok(())
        }
        HybridRecurrentQuant::Int8Group32 => {
            let mut cursor = 0usize;
            let mut blk = [0u8; 2 + HYBRID_RECURRENT_GROUP_SIZE];
            for chunk in values.chunks(HYBRID_RECURRENT_GROUP_SIZE) {
                let group_len = chunk.len();
                let mut amax = 0.0f32;
                for &x in chunk {
                    if (x.to_bits() & 0x7F80_0000) == 0x7F80_0000 {
                        return Err(Error::Validation(format!(
                            "{what} contains a non-finite FP32 value"
                        )));
                    }
                    amax = amax.max(x.abs());
                }
                let out_blk = &mut dst[cursor..cursor + 2 + group_len];
                if amax == 0.0 {
                    fill_zero_uninit(out_blk);
                    cursor += 2 + group_len;
                    continue;
                }
                let raw_scale = amax / 127.0;
                let mut s_bits = f32_to_f16(raw_scale);
                let mut s_eff = f16_to_f32(s_bits);
                if !s_eff.is_finite() {
                    return Err(Error::Validation(format!(
                        "{what} Int8Group32 scale overflowed FP16 (amax={amax})"
                    )));
                }
                if s_eff == 0.0 {
                    s_bits = 0x0001;
                    s_eff = f16_to_f32(s_bits);
                }
                let mut any_nonzero = false;
                for (q_dst, &x) in blk[2..2 + group_len].iter_mut().zip(chunk.iter()) {
                    let q = round_ties_even_clamped_i8(x / s_eff, -127, 127);
                    if q != 0 {
                        any_nonzero = true;
                    }
                    *q_dst = q as u8;
                }
                let scale_wire = if any_nonzero { s_bits } else { 0u16 };
                blk[0..2].copy_from_slice(&scale_wire.to_le_bytes());
                copy_bytes_to_uninit(out_blk, &blk[..2 + group_len]);
                cursor += 2 + group_len;
            }
            debug_assert_eq!(cursor, dst.len());
            Ok(())
        }
    }
}

pub(crate) fn split_header_payload<'a>(
    bytes: &'a [u8],
    env: &HybridEnvelope,
) -> Result<(&'a [u8], &'a [u8])> {
    let header_end = env.header_bytes as usize;
    let header = bytes
        .get(HYBRID_ENVELOPE_BYTES..header_end)
        .ok_or_else(|| Error::Validation("hybrid-state family header is out of bounds".into()))?;
    let payload_end = header_end
        .checked_add(env.payload_bytes as usize)
        .ok_or_else(|| Error::Validation("hybrid-state payload offset overflow".into()))?;
    let payload = bytes
        .get(header_end..payload_end)
        .ok_or_else(|| Error::Validation("hybrid-state payload is out of bounds".into()))?;
    Ok((header, payload))
}

/// Validate that raw FP16 (`is_q8_0=false`) or Q8_0 (`is_q8_0=true`) attention KV
/// bytes contain no non-finite FP16 elements or scales.
pub fn validate_hybrid_kv_bytes(
    data: &[u8],
    is_q8_0: bool,
    n_pos: u32,
    n_kv_heads: u32,
    head_dim: u32,
    what: &str,
) -> Result<()> {
    if !is_q8_0 {
        let expected =
            checked_byte_len(&[n_pos as u64, n_kv_heads as u64, head_dim as u64, 2], what)?;
        if data.len() != expected {
            return Err(Error::Validation(format!(
                "{what} FP16 byte length {} != expected {expected}",
                data.len()
            )));
        }
        for chunk in data.chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            if f16_is_non_finite(bits) {
                return Err(Error::Validation(format!(
                    "{what} contains non-finite FP16 value (0x{bits:04x})"
                )));
            }
        }
    } else {
        if !head_dim.is_multiple_of(32) {
            return Err(Error::Validation(format!(
                "{what} Q8_0 head_dim ({head_dim}) must be a multiple of 32"
            )));
        }
        let expected = checked_byte_len(
            &[
                n_pos as u64,
                n_kv_heads as u64,
                (head_dim / 32) as u64,
                Q8_0_BLOCK_BYTES as u64,
            ],
            what,
        )?;
        if data.len() != expected {
            return Err(Error::Validation(format!(
                "{what} Q8_0 byte length {} != expected {expected}",
                data.len()
            )));
        }
        for blk in data.chunks_exact(Q8_0_BLOCK_BYTES) {
            let s_bits = u16::from_le_bytes([blk[0], blk[1]]);
            if f16_is_non_finite(s_bits) {
                return Err(Error::Validation(format!(
                    "{what} contains non-finite FP16 scale (0x{s_bits:04x})"
                )));
            }
        }
    }
    Ok(())
}

/// Dequantize hybrid attention KV (`is_q8_0=false` for F16, `true` for Q8_0) to finite FP32.
pub fn dequantize_hybrid_kv_to_f32(
    data: &[u8],
    is_q8_0: bool,
    n_pos: u32,
    n_kv_heads: u32,
    head_dim: u32,
    what: &str,
) -> Result<Vec<f32>> {
    validate_hybrid_kv_bytes(data, is_q8_0, n_pos, n_kv_heads, head_dim, what)?;
    let n_el = (n_pos as usize)
        .checked_mul(n_kv_heads as usize)
        .and_then(|v| v.checked_mul(head_dim as usize))
        .ok_or_else(|| Error::Validation(format!("{what} element count overflow")))?;
    let mut out = Vec::with_capacity(n_el);
    if !is_q8_0 {
        for chunk in data.chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            out.push(f16_to_f32(bits));
        }
    } else {
        for blk in data.chunks_exact(Q8_0_BLOCK_BYTES) {
            let s_bits = u16::from_le_bytes([blk[0], blk[1]]);
            let scale = f16_to_f32(s_bits);
            for &raw_q in &blk[2..] {
                let v = (raw_q as i8 as f32) * scale;
                if !v.is_finite() {
                    return Err(Error::Validation(format!(
                        "{what} Q8_0 decoded non-finite FP32 value"
                    )));
                }
                out.push(v);
            }
        }
    }
    Ok(out)
}

/// Encode finite FP32 values into little-endian FP16 bytes (rejecting non-finite values/overflow).
pub fn quantize_f32_to_f16_bytes(values: &[f32], what: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(values.len().saturating_mul(2));
    for &v in values {
        if !v.is_finite() {
            return Err(Error::Validation(format!(
                "{what} contains non-finite FP32 value"
            )));
        }
        let bits = f32_to_f16(v);
        if f16_is_non_finite(bits) {
            return Err(Error::Validation(format!(
                "{what} FP16 overflowed to non-finite (value={v})"
            )));
        }
        out.extend_from_slice(&bits.to_le_bytes());
    }
    Ok(out)
}

/// Encode finite FP32 values (multiple of 32) into Q8_0 blocks (`2 B FP16 scale + 32 i8`).
pub fn quantize_f32_to_q8_0_bytes(values: &[f32], what: &str) -> Result<Vec<u8>> {
    if !values.len().is_multiple_of(32) {
        return Err(Error::Validation(format!(
            "{what} Q8_0 element count {} must be divisible by 32",
            values.len()
        )));
    }
    let n_blocks = values.len() / 32;
    let mut out = Vec::with_capacity(n_blocks * Q8_0_BLOCK_BYTES);
    for blk in values.chunks_exact(32) {
        let mut amax = 0.0f32;
        for &x in blk {
            if !x.is_finite() {
                return Err(Error::Validation(format!(
                    "{what} contains non-finite FP32 value"
                )));
            }
            amax = amax.max(x.abs());
        }
        if amax == 0.0 {
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend(std::iter::repeat_n(0u8, 32));
            continue;
        }
        let raw_scale = amax / 127.0;
        let mut s_bits = f32_to_f16(raw_scale);
        let mut s_eff = f16_to_f32(s_bits);
        if !s_eff.is_finite() {
            return Err(Error::Validation(format!(
                "{what} Q8_0 FP16 scale overflow (amax={amax})"
            )));
        }
        if s_eff == 0.0 {
            s_bits = 0x0001;
            s_eff = f16_to_f32(s_bits);
        }
        out.extend_from_slice(&s_bits.to_le_bytes());
        for &x in blk {
            let q = round_ties_even_clamped_i8(x / s_eff, -127, 127);
            out.push(q as u8);
        }
    }
    Ok(out)
}
