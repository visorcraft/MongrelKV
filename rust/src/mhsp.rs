//! Qwen4 `MHSP` v1 / v2 / v3 self-describing hybrid recurrent-state page codec.
//!
//! `v1` stores GDN recurrent `state` in FP32 (`header_bytes = 228`). `v2` applies
//! disk-only quantization (`Int8Group32` or `Bf16`) to the large GDN recurrent
//! `state` matrices while keeping QSA/MTP KV, indexer state, `conv_state`,
//! `ple_conv`, `tok_hist`, and `last_h_nextn` exact, restoring `gdn.state` once
//! back to FP32 on decode (`header_bytes = 228`). `v3` adds an additive 44-byte
//! multimodal extension block `[228..272)` (`header_bytes = 272`) carrying Canvas
//! M-RoPE continuation state (`mrope_delta`, `mrope_sec`) and full 256-bit
//! `media_digest` binding across `Fp32`, `Int8Group32`, and `Bf16` recurrent modes.

use std::collections::BTreeSet;
use std::mem::MaybeUninit;

use crate::{
    hybrid::{
        checked_byte_len, checked_byte_len_with_limit, copy_bytes_to_uninit, detect_hybrid_family,
        run_tasks_parallel, split_header_payload, validate_hybrid_kv_bytes, write_f32_slice_uninit,
        write_recurrent_state_uninit, HybridEnvelope, HybridFamily, HybridReader,
        HybridRecurrentQuant, HYBRID_ENVELOPE_BYTES, HYBRID_FINGERPRINT_BYTES,
        HYBRID_STATE_PAGE_VERSION_V3, MAX_HYBRID_DECODED_BYTES, MAX_HYBRID_PAGE_BYTES, MHSP_MAGIC,
    },
    security::{constant_time_eq, sha256_bytes},
    Error, Result,
};

/// `kv_type` 0: FP16 QSA/MTP KV.
pub const MHSP_KV_TYPE_F16: u8 = 0;
/// `kv_type` 1: Q8_0 QSA/MTP KV.
pub const MHSP_KV_TYPE_Q8_0: u8 = 1;
/// Fixed MHSP family-header size (18 `u32` geometry fields + 4 trailing bytes).
pub const MHSP_FIXED_HEADER_BYTES: usize = 76;
/// Additive MHSP v3 multimodal extension block size in bytes (`[228..272)`).
pub const MHSP_MM_EXT_BYTES: usize = 44;
/// Complete MHSP v1 / v2 header size (`152 + 76 = 228` bytes).
pub const MHSP_V1_V2_HEADER_BYTES: usize = HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES;
/// Complete MHSP v3 header size (`152 + 76 + 44 = 272` bytes).
pub const MHSP_V3_HEADER_BYTES: usize =
    HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES + MHSP_MM_EXT_BYTES;
/// `mm_flags` bit 0: prefix contains multimodal media bound by `media_digest`.
pub const MHSP_MM_FLAG_HAS_MEDIA: u8 = 0x01;
/// `mm_flags` bit 1: prefix uses 3D Canvas M-RoPE (`mrope_delta` and `mrope_sec` active).
pub const MHSP_MM_FLAG_HAS_CANVAS_MROPE: u8 = 0x02;
/// Mask of all defined `mm_flags` bits in MHSP v3.
pub const MHSP_MM_FLAGS_KNOWN_MASK: u8 = MHSP_MM_FLAG_HAS_MEDIA | MHSP_MM_FLAG_HAS_CANVAS_MROPE;
/// Maximum supported `next_image_idx` value in MHSP v3 (`0..=16`).
pub const MHSP_MAX_IMAGES: u8 = 16;
/// Per-layer table row size in bytes.
pub const MHSP_LAYER_ROW_BYTES: usize = 16;
/// Raw indexer ring entry count.
pub const MHSP_INDEXER_RING_ENTRIES: usize = 64;
/// Maximum supported PLE n-gram factor (bounds adapter staging memory).
pub const MHSP_MAX_PLE_NGRAM: u32 = 64;
/// Maximum representable decoder layers without MTP (`u16` IDs `0..=65535`).
pub const MHSP_MAX_LAYERS_NO_MTP: u32 = 65_536;
/// Maximum representable decoder layers with MTP (`layer_id == n_layers` fits in `u16`).
pub const MHSP_MAX_LAYERS_WITH_MTP: u32 = 65_535;

pub const MHSP_PRESENCE_KV: u8 = 0b0001;
pub const MHSP_PRESENCE_INDEXER: u8 = 0b0010;
pub const MHSP_PRESENCE_GDN: u8 = 0b0100;
pub const MHSP_PRESENCE_CONV: u8 = 0b1000;

pub const MHSP_LAYER_TYPE_GDN: u8 = 1;
pub const MHSP_LAYER_TYPE_QSA: u8 = 2;
pub const MHSP_LAYER_TYPE_MTP: u8 = 3;

/// QSA / MTP KV element layout recorded in an `MHSP` page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Qwen4KvType {
    F16,
    Q8_0,
}

impl Qwen4KvType {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            MHSP_KV_TYPE_F16 => Ok(Self::F16),
            MHSP_KV_TYPE_Q8_0 => Ok(Self::Q8_0),
            other => Err(Error::Validation(format!("unknown MHSP kv_type {other}"))),
        }
    }

    pub const fn as_u8(self) -> u8 {
        match self {
            Self::F16 => MHSP_KV_TYPE_F16,
            Self::Q8_0 => MHSP_KV_TYPE_Q8_0,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }

    pub const fn is_q8_0(self) -> bool {
        matches!(self, Self::Q8_0)
    }

    pub fn head_bytes(self, head_dim: u32) -> Result<usize> {
        let hd = head_dim as u64;
        match self {
            Self::F16 => checked_byte_len(&[hd, 2], "MHSP FP16 head bytes"),
            Self::Q8_0 => {
                if !head_dim.is_multiple_of(32) {
                    return Err(Error::Validation(format!(
                        "MHSP Q8_0 head_dim ({head_dim}) must be a multiple of 32"
                    )));
                }
                checked_byte_len(&[hd / 32, 34], "MHSP Q8_0 head bytes")
            }
        }
    }
}

/// Fixed 76-byte `MHSP` family header following the 152-byte common envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Header {
    pub hidden: u32,
    pub n_layers: u32,
    pub n_qsa: u32,
    pub n_gdn: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub idx_hd: u32,
    pub idx_kpool: u32,
    pub ple_index: u32,
    pub hc: u32,
    pub gdn_nk: u32,
    pub gdn_nv: u32,
    pub gdn_dk: u32,
    pub gdn_dv: u32,
    pub gdn_dconv: u32,
    pub ple_conv_k: u32,
    pub ple_ngram: u32,
    pub vocab: u32,
    pub kv_type: Qwen4KvType,
    pub has_mtp: u8,
    pub enable_thinking: u8,
    pub reserved: u8,
}

impl Qwen4Header {
    /// `gdn_c = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv`.
    pub fn gdn_c(&self) -> Result<u64> {
        let keys = (self.gdn_nk as u64)
            .checked_mul(self.gdn_dk as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Error::Validation("MHSP gdn_c overflow".into()))?;
        let values = (self.gdn_nv as u64)
            .checked_mul(self.gdn_dv as u64)
            .ok_or_else(|| Error::Validation("MHSP gdn_c overflow".into()))?;
        keys.checked_add(values)
            .ok_or_else(|| Error::Validation("MHSP gdn_c overflow".into()))
    }

    pub fn gdn_conv_elements(&self) -> Result<usize> {
        if self.gdn_dconv == 0 {
            return Err(Error::Validation("MHSP gdn_dconv must be >= 1".into()));
        }
        checked_byte_len(
            &[(self.gdn_dconv - 1) as u64, self.gdn_c()?],
            "MHSP GDN conv elements",
        )
    }

    /// Canonical `[NV, DV, DK]` element count of one GDN recurrent state matrix.
    pub fn gdn_state_elements(&self) -> Result<usize> {
        checked_byte_len_with_limit(
            &[self.gdn_nv as u64, self.gdn_dk as u64, self.gdn_dv as u64],
            MAX_HYBRID_DECODED_BYTES / 4,
            "MHSP GDN state elements",
        )
    }

    pub fn ple_conv_elements(&self) -> Result<usize> {
        if self.ple_conv_k == 0 {
            return Err(Error::Validation("MHSP ple_conv_k must be >= 1".into()));
        }
        checked_byte_len(
            &[
                (self.ple_conv_k - 1) as u64,
                self.ple_ngram as u64,
                self.hc as u64,
                self.hidden as u64,
            ],
            "MHSP PLE conv elements",
        )
    }

    pub fn nextn_elements(&self) -> Result<usize> {
        checked_byte_len(&[self.hc as u64, self.hidden as u64], "MHSP last_h_nextn")
    }

    pub fn kv_tensor_bytes(&self, n_pos: u32) -> Result<usize> {
        checked_byte_len(
            &[
                n_pos as u64,
                self.n_kv_heads as u64,
                self.kv_type.head_bytes(self.head_dim)? as u64,
            ],
            "MHSP KV tensor bytes",
        )
    }

    pub fn kv_f32_bytes(&self, n_pos: u32) -> Result<usize> {
        checked_byte_len_with_limit(
            &[
                n_pos as u64,
                self.n_kv_heads as u64,
                self.head_dim as u64,
                4,
            ],
            MAX_HYBRID_DECODED_BYTES,
            "MHSP materialized FP32 KV tensor bytes",
        )
    }

    pub fn indexer_ring_elements(&self) -> Result<usize> {
        checked_byte_len(
            &[MHSP_INDEXER_RING_ENTRIES as u64, self.idx_hd as u64],
            "MHSP indexer ring elements",
        )
    }

    pub fn validate(&self) -> Result<()> {
        if self.enable_thinking != 0 {
            return Err(Error::Validation(format!(
                "MHSP enable_thinking must be 0 (got {})",
                self.enable_thinking
            )));
        }
        if self.reserved != 0 {
            return Err(Error::Validation(format!(
                "MHSP header reserved byte must be 0 (got {})",
                self.reserved
            )));
        }
        if self.has_mtp > 1 {
            return Err(Error::Validation(format!(
                "MHSP has_mtp must be 0 or 1 (got {})",
                self.has_mtp
            )));
        }
        let max_layers = if self.has_mtp == 1 {
            MHSP_MAX_LAYERS_WITH_MTP
        } else {
            MHSP_MAX_LAYERS_NO_MTP
        };
        if self.n_layers > max_layers {
            return Err(Error::Validation(format!(
                "MHSP n_layers {} exceeds maximum representable u16 limit {max_layers} (has_mtp={})",
                self.n_layers, self.has_mtp
            )));
        }
        let typed_layers = self
            .n_qsa
            .checked_add(self.n_gdn)
            .ok_or_else(|| Error::Validation("MHSP n_qsa + n_gdn overflow".into()))?;
        if typed_layers != self.n_layers {
            return Err(Error::Validation(format!(
                "MHSP n_qsa ({}) + n_gdn ({}) != n_layers ({})",
                self.n_qsa, self.n_gdn, self.n_layers
            )));
        }
        if self.n_layers > 0 && self.ple_index >= self.n_layers {
            return Err(Error::Validation(format!(
                "MHSP ple_index ({}) >= n_layers ({})",
                self.ple_index, self.n_layers
            )));
        }
        if self.ple_ngram > MHSP_MAX_PLE_NGRAM {
            return Err(Error::Validation(format!(
                "MHSP ple_ngram ({}) exceeds maximum {MHSP_MAX_PLE_NGRAM}",
                self.ple_ngram
            )));
        }
        if self.hidden == 0 || self.head_dim == 0 || self.n_kv_heads == 0 || self.vocab == 0 {
            return Err(Error::Validation(
                "MHSP hidden, head_dim, n_kv_heads, and vocab must be >= 1".into(),
            ));
        }
        self.kv_type.head_bytes(self.head_dim)?;
        self.gdn_conv_elements()?;
        self.gdn_state_elements()?;
        self.ple_conv_elements()?;
        self.nextn_elements()?;
        Ok(())
    }

    fn write_direct(&self, dst: &mut [u8]) -> Result<()> {
        self.validate()?;
        if dst.len() != MHSP_FIXED_HEADER_BYTES {
            return Err(Error::Validation(format!(
                "MHSP family header destination length {} != {MHSP_FIXED_HEADER_BYTES}",
                dst.len()
            )));
        }
        let u32s = [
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
        ];
        for (i, v) in u32s.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        dst[72] = self.kv_type.as_u8();
        dst[73] = self.has_mtp;
        dst[74] = self.enable_thinking;
        dst[75] = self.reserved;
        Ok(())
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != MHSP_FIXED_HEADER_BYTES {
            return Err(Error::Validation(format!(
                "MHSP family header must be {MHSP_FIXED_HEADER_BYTES} bytes, got {}",
                bytes.len()
            )));
        }
        let mut r = HybridReader::new(bytes);
        let mut u32s = [0u32; 18];
        for (idx, slot) in u32s.iter_mut().enumerate() {
            *slot = r.u32(&format!("MHSP geometry field {idx}"))?;
        }
        let kv_type = Qwen4KvType::from_u8(r.u8("MHSP kv_type")?)?;
        let has_mtp = r.u8("MHSP has_mtp")?;
        let enable_thinking = r.u8("MHSP enable_thinking")?;
        let reserved = r.u8("MHSP reserved")?;
        r.expect_end("MHSP family header")?;
        let header = Self {
            hidden: u32s[0],
            n_layers: u32s[1],
            n_qsa: u32s[2],
            n_gdn: u32s[3],
            n_kv_heads: u32s[4],
            head_dim: u32s[5],
            idx_hd: u32s[6],
            idx_kpool: u32s[7],
            ple_index: u32s[8],
            hc: u32s[9],
            gdn_nk: u32s[10],
            gdn_nv: u32s[11],
            gdn_dk: u32s[12],
            gdn_dv: u32s[13],
            gdn_dconv: u32s[14],
            ple_conv_k: u32s[15],
            ple_ngram: u32s[16],
            vocab: u32s[17],
            kv_type,
            has_mtp,
            enable_thinking,
            reserved,
        };
        header.validate()?;
        Ok(header)
    }
}

/// Additive 44-byte `MHSP v3` multimodal extension block (`[228..272)`),
/// strictly present iff `envelope.version == 3`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MhspMultimodalExt {
    pub mrope_delta: i32,
    pub mrope_sec: [u16; 3],
    pub mm_flags: u8,
    pub next_image_idx: u8,
    pub media_digest: [u8; HYBRID_FINGERPRINT_BYTES],
}

impl MhspMultimodalExt {
    pub const fn has_media(&self) -> bool {
        (self.mm_flags & MHSP_MM_FLAG_HAS_MEDIA) != 0
    }

    pub const fn has_canvas_mrope(&self) -> bool {
        (self.mm_flags & MHSP_MM_FLAG_HAS_CANVAS_MROPE) != 0
    }

    pub fn validate(&self, n_pos: u32, tmax: u32, head_dim: u32) -> Result<()> {
        if (self.mm_flags & !MHSP_MM_FLAGS_KNOWN_MASK) != 0 {
            return Err(Error::Validation(format!(
                "MHSP v3 mm_flags has reserved flag bits set (mm_flags=0x{:02x})",
                self.mm_flags
            )));
        }
        if self.next_image_idx > MHSP_MAX_IMAGES {
            return Err(Error::Validation(format!(
                "MHSP v3 header next_image_idx ({}) exceeds maximum {MHSP_MAX_IMAGES}",
                self.next_image_idx
            )));
        }
        let digest_nonzero = self.media_digest.iter().any(|&b| b != 0);
        if self.has_media() {
            if self.next_image_idx == 0 {
                return Err(Error::Validation(
                    "MHSP v3 header HAS_MEDIA requires next_image_idx in 1..=16".into(),
                ));
            }
            if !digest_nonzero {
                return Err(Error::Validation(
                    "MHSP v3 header HAS_MEDIA requires non-zero media_digest".into(),
                ));
            }
        } else {
            if self.next_image_idx != 0 {
                return Err(Error::Validation(format!(
                    "MHSP v3 header next_image_idx ({}) must be 0 when HAS_MEDIA is clear",
                    self.next_image_idx
                )));
            }
            if digest_nonzero {
                return Err(Error::Validation(
                    "MHSP v3 header media_digest must be all-zero when HAS_MEDIA is clear".into(),
                ));
            }
        }

        if self.has_canvas_mrope() {
            let delta = i64::from(self.mrope_delta);
            let min_delta = -i64::from(n_pos);
            let max_delta = i64::from(tmax);
            if delta < min_delta || delta > max_delta {
                return Err(Error::Validation(format!(
                    "MHSP v3 header mrope_delta ({delta}) outside [{min_delta}, {max_delta}]"
                )));
            }
            if self.mrope_sec[0] == 0 || self.mrope_sec[1] == 0 || self.mrope_sec[2] == 0 {
                return Err(Error::Validation(format!(
                    "MHSP v3 header HAS_CANVAS_MROPE requires non-zero mrope_sec sections (got {:?})",
                    self.mrope_sec
                )));
            }
            let sum_pairs = u64::from(self.mrope_sec[0])
                + u64::from(self.mrope_sec[1])
                + u64::from(self.mrope_sec[2]);
            if sum_pairs.saturating_mul(2) > u64::from(head_dim) {
                return Err(Error::Validation(format!(
                    "MHSP v3 header 2 * sum(mrope_sec) ({}) exceeds head_dim ({head_dim})",
                    sum_pairs.saturating_mul(2)
                )));
            }
        } else {
            if self.mrope_delta != 0 {
                return Err(Error::Validation(format!(
                    "MHSP v3 header mrope_delta ({}) must be 0 when HAS_CANVAS_MROPE is clear",
                    self.mrope_delta
                )));
            }
            if self.mrope_sec != [0, 0, 0] {
                return Err(Error::Validation(format!(
                    "MHSP v3 header mrope_sec ({:?}) must be [0, 0, 0] when HAS_CANVAS_MROPE is clear",
                    self.mrope_sec
                )));
            }
        }
        Ok(())
    }

    pub fn write_direct(&self, dst: &mut [u8], n_pos: u32, tmax: u32, head_dim: u32) -> Result<()> {
        self.validate(n_pos, tmax, head_dim)?;
        if dst.len() != MHSP_MM_EXT_BYTES {
            return Err(Error::Validation(format!(
                "MHSP v3 multimodal extension destination length {} != {MHSP_MM_EXT_BYTES}",
                dst.len()
            )));
        }
        dst[0..4].copy_from_slice(&self.mrope_delta.to_le_bytes());
        dst[4..6].copy_from_slice(&self.mrope_sec[0].to_le_bytes());
        dst[6..8].copy_from_slice(&self.mrope_sec[1].to_le_bytes());
        dst[8..10].copy_from_slice(&self.mrope_sec[2].to_le_bytes());
        dst[10] = self.mm_flags;
        dst[11] = self.next_image_idx;
        dst[12..44].copy_from_slice(&self.media_digest);
        Ok(())
    }

    pub fn decode(bytes: &[u8], n_pos: u32, tmax: u32, head_dim: u32) -> Result<Self> {
        if bytes.len() != MHSP_MM_EXT_BYTES {
            return Err(Error::Validation(format!(
                "MHSP v3 multimodal extension must be {MHSP_MM_EXT_BYTES} bytes, got {}",
                bytes.len()
            )));
        }
        let mut r = HybridReader::new(bytes);
        let mrope_delta = r.i32("MHSP v3 mrope_delta")?;
        let s0 = r.u16("MHSP v3 mrope_sec[0]")?;
        let s1 = r.u16("MHSP v3 mrope_sec[1]")?;
        let s2 = r.u16("MHSP v3 mrope_sec[2]")?;
        let mm_flags = r.u8("MHSP v3 mm_flags")?;
        let next_image_idx = r.u8("MHSP v3 next_image_idx")?;
        let mut media_digest = [0u8; HYBRID_FINGERPRINT_BYTES];
        media_digest.copy_from_slice(r.take(HYBRID_FINGERPRINT_BYTES, "MHSP v3 media_digest")?);
        r.expect_end("MHSP v3 multimodal extension")?;
        let ext = Self {
            mrope_delta,
            mrope_sec: [s0, s1, s2],
            mm_flags,
            next_image_idx,
            media_digest,
        };
        ext.validate(n_pos, tmax, head_dim)?;
        Ok(ext)
    }

    /// Constant-time verification of `media_digest`; fails closed if `HAS_MEDIA` is clear
    /// or the digest does not match.
    pub fn verify_media_digest(
        &self,
        expected_media_digest: &[u8; HYBRID_FINGERPRINT_BYTES],
    ) -> Result<()> {
        if !self.has_media() {
            return Err(Error::Security(
                "MHSP v3 page does not carry HAS_MEDIA media_digest".into(),
            ));
        }
        if !constant_time_eq(&self.media_digest, expected_media_digest) {
            return Err(Error::Security("MHSP v3 media_digest mismatch".into()));
        }
        Ok(())
    }
}

/// One 16-byte per-layer table row in an `MHSP` payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4LayerRow {
    pub layer_id: u16,
    pub layer_type: u8,
    pub presence: u8,
    pub pool_stride: u32,
    pub n_pool: u32,
    pub reserved: u32,
}

impl Qwen4LayerRow {
    pub fn validate(&self, n_pos: u32) -> Result<()> {
        if !matches!(
            self.layer_type,
            MHSP_LAYER_TYPE_GDN | MHSP_LAYER_TYPE_QSA | MHSP_LAYER_TYPE_MTP
        ) {
            return Err(Error::Validation(format!(
                "MHSP layer {} has unknown layer_type {}",
                self.layer_id, self.layer_type
            )));
        }
        if self.reserved != 0 {
            return Err(Error::Validation(format!(
                "MHSP layer {} reserved field must be 0",
                self.layer_id
            )));
        }
        if self.presence & !0b1111 != 0 {
            return Err(Error::Validation(format!(
                "MHSP layer {} has unknown presence bits 0x{:02x}",
                self.layer_id, self.presence
            )));
        }
        let allowed_presence = match self.layer_type {
            MHSP_LAYER_TYPE_GDN => MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
            MHSP_LAYER_TYPE_QSA => MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
            MHSP_LAYER_TYPE_MTP => MHSP_PRESENCE_KV,
            _ => 0,
        };
        if self.presence & !allowed_presence != 0 {
            return Err(Error::Validation(format!(
                "MHSP layer {} of type {} has forbidden presence bits 0x{:02x}",
                self.layer_id, self.layer_type, self.presence
            )));
        }
        if self.pool_stride == 0 {
            return Err(Error::Validation(format!(
                "MHSP layer {} pool_stride must be >= 1",
                self.layer_id
            )));
        }
        if self.presence & MHSP_PRESENCE_INDEXER != 0
            && self.pool_stride > MHSP_INDEXER_RING_ENTRIES as u32
        {
            return Err(Error::Validation(format!(
                "MHSP layer {} indexer pool_stride {} exceeds ring capacity {}",
                self.layer_id, self.pool_stride, MHSP_INDEXER_RING_ENTRIES
            )));
        }
        let expected_pool = n_pos / self.pool_stride;
        if self.n_pool != expected_pool {
            return Err(Error::Validation(format!(
                "MHSP layer {} n_pool {} != n_pos / pool_stride ({expected_pool})",
                self.layer_id, self.n_pool
            )));
        }
        Ok(())
    }

    fn write_direct(&self, dst: &mut [u8]) {
        debug_assert_eq!(dst.len(), MHSP_LAYER_ROW_BYTES);
        dst[0..2].copy_from_slice(&self.layer_id.to_le_bytes());
        dst[2] = self.layer_type;
        dst[3] = self.presence;
        dst[4..8].copy_from_slice(&self.pool_stride.to_le_bytes());
        dst[8..12].copy_from_slice(&self.n_pool.to_le_bytes());
        dst[12..16].copy_from_slice(&self.reserved.to_le_bytes());
    }

    fn decode(r: &mut HybridReader<'_>) -> Result<Self> {
        Ok(Self {
            layer_id: r.u16("MHSP layer_id")?,
            layer_type: r.u8("MHSP layer_type")?,
            presence: r.u8("MHSP presence")?,
            pool_stride: r.u32("MHSP pool_stride")?,
            n_pool: r.u32("MHSP n_pool")?,
            reserved: r.u32("MHSP layer reserved")?,
        })
    }
}

/// Indexer state for one QSA layer: 64-entry raw ring plus pooled keys.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4IndexerState {
    pub ring: Vec<f32>,
    pub pooled_keys: Vec<f32>,
}

/// GDN recurrent state for one layer (`state` layout is `[NV, DV, DK]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4GdnState {
    pub conv_state: Option<Vec<f32>>,
    pub state: Option<Vec<f32>>,
}

/// Decoded state of one layer, gated by its presence bits.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4LayerState {
    pub row: Qwen4LayerRow,
    pub k_bytes: Option<Vec<u8>>,
    pub v_bytes: Option<Vec<u8>>,
    pub indexer: Option<Qwen4IndexerState>,
    pub gdn: Option<Qwen4GdnState>,
}

/// Complete, validated `MHSP` v1/v2/v3 page (always materialized with FP32 recurrent state).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4StatePage {
    pub envelope: HybridEnvelope,
    pub header: Qwen4Header,
    pub multimodal: Option<MhspMultimodalExt>,
    pub layers: Vec<Qwen4LayerState>,
    pub ple_conv: Vec<f32>,
    pub tok_hist: Vec<i32>,
    pub last_h_nextn: Vec<f32>,
}

impl Qwen4StatePage {
    pub fn recurrent_quant(&self) -> Result<HybridRecurrentQuant> {
        self.envelope.recurrent_quant()
    }

    pub fn validate(&self) -> Result<()> {
        self.validate_inner(true)
    }

    fn validate_inner(&self, validate_kv: bool) -> Result<()> {
        self.envelope.validate()?;
        if self.envelope.family()? != HybridFamily::Qwen4 {
            return Err(Error::Validation(
                "MHSP page envelope magic is not MHSP".into(),
            ));
        }
        self.header.validate()?;
        if self.envelope.version == HYBRID_STATE_PAGE_VERSION_V3 && self.multimodal.is_none() {
            return Err(Error::Validation(
                "MHSP v3 header requires multimodal extension block".into(),
            ));
        }
        if let Some(ext) = &self.multimodal {
            ext.validate(
                self.envelope.n_pos,
                self.envelope.tmax,
                self.header.head_dim,
            )?;
        }
        let expected_rows = (self.header.n_layers as usize)
            .checked_add(self.header.has_mtp as usize)
            .ok_or_else(|| Error::Validation("MHSP n_layers + has_mtp overflow".into()))?;
        if self.layers.len() != expected_rows {
            return Err(Error::Validation(format!(
                "MHSP per-layer table has {} rows, expected {expected_rows}",
                self.layers.len()
            )));
        }
        let n_pos = self.envelope.n_pos;
        let kv_bytes = self.header.kv_tensor_bytes(n_pos)?;
        let ring_el = self.header.indexer_ring_elements()?;
        let conv_el = self.header.gdn_conv_elements()?;
        let state_el = self.header.gdn_state_elements()?;

        for layer in &self.layers {
            layer.row.validate(n_pos)?;
            let p = layer.row.presence;
            if p & MHSP_PRESENCE_INDEXER != 0 {
                if self.header.idx_hd == 0 {
                    return Err(Error::Validation(format!(
                        "MHSP layer {} has PRESENCE_INDEXER set but header idx_hd == 0",
                        layer.row.layer_id
                    )));
                }
                if layer.row.pool_stride != self.header.idx_kpool {
                    return Err(Error::Validation(format!(
                        "MHSP layer {} indexer pool_stride {} != header idx_kpool {}",
                        layer.row.layer_id, layer.row.pool_stride, self.header.idx_kpool
                    )));
                }
            }
            if (p & MHSP_PRESENCE_KV != 0) != layer.k_bytes.is_some()
                || (p & MHSP_PRESENCE_KV != 0) != layer.v_bytes.is_some()
            {
                return Err(Error::Validation(format!(
                    "MHSP layer {} KV presence mismatch",
                    layer.row.layer_id
                )));
            }
            if let (Some(k), Some(v)) = (&layer.k_bytes, &layer.v_bytes) {
                if k.len() != kv_bytes || v.len() != kv_bytes {
                    return Err(Error::Validation(format!(
                        "MHSP layer {} K/V length ({}/{}) != {kv_bytes}",
                        layer.row.layer_id,
                        k.len(),
                        v.len()
                    )));
                }
                if validate_kv {
                    validate_hybrid_kv_bytes(
                        k,
                        self.header.kv_type.is_q8_0(),
                        n_pos,
                        self.header.n_kv_heads,
                        self.header.head_dim,
                        &format!("MHSP layer {} K", layer.row.layer_id),
                    )?;
                    validate_hybrid_kv_bytes(
                        v,
                        self.header.kv_type.is_q8_0(),
                        n_pos,
                        self.header.n_kv_heads,
                        self.header.head_dim,
                        &format!("MHSP layer {} V", layer.row.layer_id),
                    )?;
                }
            }
            if (p & MHSP_PRESENCE_INDEXER != 0) != layer.indexer.is_some() {
                return Err(Error::Validation(format!(
                    "MHSP layer {} indexer presence mismatch",
                    layer.row.layer_id
                )));
            }
            if let Some(idx) = &layer.indexer {
                let pooled = checked_byte_len(
                    &[layer.row.n_pool as u64, self.header.idx_hd as u64],
                    "MHSP pooled indexer keys",
                )?;
                if idx.ring.len() != ring_el || idx.pooled_keys.len() != pooled {
                    return Err(Error::Validation(format!(
                        "MHSP layer {} indexer ring/pooled length ({}/{}) != ({ring_el}/{pooled})",
                        layer.row.layer_id,
                        idx.ring.len(),
                        idx.pooled_keys.len()
                    )));
                }
            }
            if (p & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV) != 0) != layer.gdn.is_some() {
                return Err(Error::Validation(format!(
                    "MHSP layer {} GDN presence mismatch",
                    layer.row.layer_id
                )));
            }
            if let Some(gdn) = &layer.gdn {
                if (p & MHSP_PRESENCE_CONV != 0) != gdn.conv_state.is_some()
                    || (p & MHSP_PRESENCE_GDN != 0) != gdn.state.is_some()
                {
                    return Err(Error::Validation(format!(
                        "MHSP layer {} conv/state presence mismatch",
                        layer.row.layer_id
                    )));
                }
                if let Some(c) = &gdn.conv_state {
                    if c.len() != conv_el {
                        return Err(Error::Validation(format!(
                            "MHSP layer {} conv length {} != {conv_el}",
                            layer.row.layer_id,
                            c.len()
                        )));
                    }
                }
                if let Some(s) = &gdn.state {
                    if s.len() != state_el {
                        return Err(Error::Validation(format!(
                            "MHSP layer {} state length {} != {state_el}",
                            layer.row.layer_id,
                            s.len()
                        )));
                    }
                }
            }
        }

        let mut qsa_rows = 0u32;
        let mut gdn_rows = 0u32;
        let mut mtp_rows = 0u32;
        let mut seen_ids = BTreeSet::new();
        for layer in &self.layers {
            match layer.row.layer_type {
                MHSP_LAYER_TYPE_QSA | MHSP_LAYER_TYPE_GDN => {
                    if layer.row.layer_type == MHSP_LAYER_TYPE_QSA {
                        qsa_rows += 1;
                    } else {
                        gdn_rows += 1;
                    }
                    if u32::from(layer.row.layer_id) >= self.header.n_layers {
                        return Err(Error::Validation(format!(
                            "MHSP layer {} must have layer_id < n_layers {}",
                            layer.row.layer_id, self.header.n_layers
                        )));
                    }
                    if !seen_ids.insert(layer.row.layer_id) {
                        return Err(Error::Validation(format!(
                            "MHSP duplicate layer_id {}",
                            layer.row.layer_id
                        )));
                    }
                }
                MHSP_LAYER_TYPE_MTP => mtp_rows += 1,
                other => {
                    return Err(Error::Validation(format!(
                        "MHSP layer {} unknown layer_type {other}",
                        layer.row.layer_id
                    )));
                }
            }
        }
        if qsa_rows != self.header.n_qsa {
            return Err(Error::Validation(format!(
                "MHSP QSA row count {qsa_rows} != n_qsa {}",
                self.header.n_qsa
            )));
        }
        if gdn_rows != self.header.n_gdn {
            return Err(Error::Validation(format!(
                "MHSP GDN row count {gdn_rows} != n_gdn {}",
                self.header.n_gdn
            )));
        }
        if mtp_rows != u32::from(self.header.has_mtp) {
            return Err(Error::Validation(format!(
                "MHSP MTP row count {mtp_rows} != has_mtp {}",
                self.header.has_mtp
            )));
        }
        if let Some(mtp) = self
            .layers
            .iter()
            .find(|l| l.row.layer_type == MHSP_LAYER_TYPE_MTP)
        {
            if u32::from(mtp.row.layer_id) != self.header.n_layers {
                return Err(Error::Validation(format!(
                    "MHSP MTP layer_id {} != n_layers {}",
                    mtp.row.layer_id, self.header.n_layers
                )));
            }
        }
        if self.ple_conv.len() != self.header.ple_conv_elements()? {
            return Err(Error::Validation(format!(
                "MHSP PLE conv length {} != {}",
                self.ple_conv.len(),
                self.header.ple_conv_elements()?
            )));
        }
        if self.tok_hist.len() != n_pos as usize {
            return Err(Error::Validation(format!(
                "MHSP tok_hist length {} != n_pos {n_pos}",
                self.tok_hist.len()
            )));
        }
        let mut tok_le = Vec::with_capacity(self.tok_hist.len().saturating_mul(4));
        for (idx, &tok) in self.tok_hist.iter().enumerate() {
            if tok < 0 || (tok as u64) >= self.header.vocab as u64 {
                return Err(Error::Validation(format!(
                    "MHSP tok_hist[{idx}] = {tok} outside [0, vocab={})",
                    self.header.vocab
                )));
            }
            tok_le.extend_from_slice(&(tok as u32).to_le_bytes());
        }
        let computed_prefix_sha = sha256_bytes(&tok_le);
        if !constant_time_eq(&computed_prefix_sha, &self.envelope.prefix_token_sha256) {
            return Err(Error::Validation(
                "MHSP envelope prefix_token_sha256 does not match SHA-256(le32(tok_hist))".into(),
            ));
        }
        if self.last_h_nextn.len() != self.header.nextn_elements()? {
            return Err(Error::Validation(format!(
                "MHSP last_h_nextn length {} != {}",
                self.last_h_nextn.len(),
                self.header.nextn_elements()?
            )));
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_quant(HybridRecurrentQuant::Fp32)
    }

    pub fn encode_with_quant(&self, quant: HybridRecurrentQuant) -> Result<Vec<u8>> {
        self.encode_with_quant_threads(quant, 0)
    }

    /// Encode this `MHSP` page directly into a single pre-allocated output buffer,
    /// parallelizing across layers deterministically when `n_threads == 0` (auto)
    /// or `n_threads > 1` (`n_threads == 1` forces strictly sequential encoding).
    pub fn encode_with_quant_threads(
        &self,
        quant: HybridRecurrentQuant,
        n_threads: usize,
    ) -> Result<Vec<u8>> {
        // Validate metadata, geometry, lengths, row table, and prefix_token_sha256 upfront;
        // KV finite validation runs in parallel inside the per-layer encode tasks below.
        self.validate_inner(false)?;

        let header_bytes = if self.multimodal.is_some() {
            MHSP_V3_HEADER_BYTES
        } else {
            MHSP_V1_V2_HEADER_BYTES
        };

        // Pre-validate aggregate wire AND expanded FP32 budgets BEFORE allocating the output buffer.
        let n_pos = self.envelope.n_pos;
        let kv_bytes = self.header.kv_tensor_bytes(n_pos)?;
        let kv_wire_pair = checked_byte_len(&[2, kv_bytes as u64], "MHSP KV wire pair bytes")?;
        let kv_f32_pair = checked_byte_len_with_limit(
            &[2, self.header.kv_f32_bytes(n_pos)? as u64],
            MAX_HYBRID_DECODED_BYTES,
            "MHSP KV FP32 pair bytes",
        )?;
        let ring_bytes = checked_byte_len(
            &[self.header.indexer_ring_elements()? as u64, 4],
            "MHSP indexer ring bytes",
        )?;
        let conv_bytes = checked_byte_len(
            &[self.header.gdn_conv_elements()? as u64, 4],
            "MHSP GDN conv bytes",
        )?;
        let state_el = self.header.gdn_state_elements()?;
        let wire_state_bytes = quant.encoded_byte_len(state_el, "MHSP GDN state bytes")?;
        let fp32_state_bytes = checked_byte_len_with_limit(
            &[state_el as u64, 4],
            MAX_HYBRID_DECODED_BYTES,
            "MHSP expanded FP32 GDN state bytes",
        )?;
        let ple_bytes = checked_byte_len(
            &[self.header.ple_conv_elements()? as u64, 4],
            "MHSP PLE conv bytes",
        )?;
        let tok_bytes = checked_byte_len(&[n_pos as u64, 4], "MHSP tok_hist bytes")?;
        let nextn_bytes = checked_byte_len(
            &[self.header.nextn_elements()? as u64, 4],
            "MHSP last_h_nextn bytes",
        )?;
        let row_table_bytes = checked_byte_len(
            &[self.layers.len() as u64, MHSP_LAYER_ROW_BYTES as u64],
            "MHSP layer row table",
        )?;
        let mut wire_kv_total = 0usize;
        let mut wire_idx_total = 0usize;
        let mut wire_gdn_total = 0usize;
        let mut expanded_body = 0usize;
        for layer in &self.layers {
            let p = layer.row.presence;
            if p & MHSP_PRESENCE_KV != 0 {
                wire_kv_total = wire_kv_total
                    .checked_add(kv_wire_pair)
                    .ok_or_else(|| Error::Validation("MHSP wire size overflow".into()))?;
                expanded_body = expanded_body
                    .checked_add(kv_f32_pair)
                    .ok_or_else(|| Error::Validation("MHSP expanded size overflow".into()))?;
            }
            if p & MHSP_PRESENCE_INDEXER != 0 {
                let pool_bytes = checked_byte_len(
                    &[layer.row.n_pool as u64, self.header.idx_hd as u64, 4],
                    "MHSP pooled indexer bytes",
                )?;
                wire_idx_total = wire_idx_total
                    .checked_add(ring_bytes)
                    .and_then(|v| v.checked_add(pool_bytes))
                    .ok_or_else(|| Error::Validation("MHSP wire size overflow".into()))?;
                expanded_body = expanded_body
                    .checked_add(ring_bytes)
                    .and_then(|v| v.checked_add(pool_bytes))
                    .ok_or_else(|| Error::Validation("MHSP expanded size overflow".into()))?;
            }
            if p & MHSP_PRESENCE_CONV != 0 {
                wire_gdn_total = wire_gdn_total
                    .checked_add(conv_bytes)
                    .ok_or_else(|| Error::Validation("MHSP wire size overflow".into()))?;
                expanded_body = expanded_body
                    .checked_add(conv_bytes)
                    .ok_or_else(|| Error::Validation("MHSP expanded size overflow".into()))?;
            }
            if p & MHSP_PRESENCE_GDN != 0 {
                wire_gdn_total = wire_gdn_total
                    .checked_add(wire_state_bytes)
                    .ok_or_else(|| Error::Validation("MHSP wire size overflow".into()))?;
                expanded_body = expanded_body
                    .checked_add(fp32_state_bytes)
                    .ok_or_else(|| Error::Validation("MHSP expanded size overflow".into()))?;
            }
        }
        let wire_body = wire_kv_total
            .checked_add(wire_idx_total)
            .and_then(|v| v.checked_add(wire_gdn_total))
            .ok_or_else(|| Error::Validation("MHSP wire size overflow".into()))?;
        let tail_bytes = ple_bytes
            .checked_add(tok_bytes)
            .and_then(|v| v.checked_add(nextn_bytes))
            .ok_or_else(|| Error::Validation("MHSP tail size overflow".into()))?;
        let payload_len = row_table_bytes
            .checked_add(wire_body)
            .and_then(|v| v.checked_add(tail_bytes))
            .ok_or_else(|| Error::Validation("MHSP payload size overflow".into()))?;
        let total = header_bytes
            .checked_add(payload_len)
            .ok_or_else(|| Error::Validation("MHSP page size overflow".into()))?;
        if total > MAX_HYBRID_PAGE_BYTES {
            return Err(Error::Validation(format!(
                "MHSP page {total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }
        let expanded_total = header_bytes
            .checked_add(row_table_bytes)
            .and_then(|v| v.checked_add(expanded_body))
            .and_then(|v| v.checked_add(tail_bytes))
            .ok_or_else(|| Error::Validation("MHSP expanded FP32 size overflow".into()))?;
        if expanded_total > MAX_HYBRID_DECODED_BYTES {
            return Err(Error::Validation(format!(
                "MHSP materialized FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_DECODED_BYTES} byte ceiling"
            )));
        }

        // Single upfront uninitialized allocation so worker threads page-fault their own
        // disjoint output slices in parallel instead of single-threaded zero-filling.
        let mut out: Vec<u8> = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|e| Error::Validation(format!("MHSP output allocation failed: {e}")))?;

        let mut env = self.envelope;
        env.magic = MHSP_MAGIC;
        env.version = if self.multimodal.is_some() {
            HYBRID_STATE_PAGE_VERSION_V3
        } else {
            quant.wire_version()
        };
        env.flags = quant.wire_flags();
        env.header_bytes = header_bytes as u32;
        env.payload_bytes = payload_len as u32;

        let spare = &mut out.spare_capacity_mut()[..total];
        let (env_dst, rest) = spare.split_at_mut(HYBRID_ENVELOPE_BYTES);
        let mut env_buf = [0u8; HYBRID_ENVELOPE_BYTES];
        env.write_direct(&mut env_buf)?;
        copy_bytes_to_uninit(env_dst, &env_buf);

        let (fh_dst, rest) = rest.split_at_mut(MHSP_FIXED_HEADER_BYTES);
        let mut fh_buf = [0u8; MHSP_FIXED_HEADER_BYTES];
        self.header.write_direct(&mut fh_buf)?;
        copy_bytes_to_uninit(fh_dst, &fh_buf);

        let rest = if let Some(ext) = &self.multimodal {
            let (ext_dst, next_rest) = rest.split_at_mut(MHSP_MM_EXT_BYTES);
            let mut ext_buf = [0u8; MHSP_MM_EXT_BYTES];
            ext.write_direct(&mut ext_buf, n_pos, env.tmax, self.header.head_dim)?;
            copy_bytes_to_uninit(ext_dst, &ext_buf);
            next_rest
        } else {
            rest
        };

        let (row_dst, rest) = rest.split_at_mut(row_table_bytes);
        let mut row_buf = [0u8; MHSP_LAYER_ROW_BYTES];
        for (layer, slot) in self
            .layers
            .iter()
            .zip(row_dst.chunks_exact_mut(MHSP_LAYER_ROW_BYTES))
        {
            layer.row.write_direct(&mut row_buf);
            copy_bytes_to_uninit(slot, &row_buf);
        }

        let (mut kv_rem, rest) = rest.split_at_mut(wire_kv_total);
        let (mut idx_rem, rest) = rest.split_at_mut(wire_idx_total);
        let (mut gdn_rem, tail_dst) = rest.split_at_mut(wire_gdn_total);

        struct IndexerDst<'a> {
            ring: &'a mut [MaybeUninit<u8>],
            pool: &'a mut [MaybeUninit<u8>],
        }

        struct LayerTask<'a> {
            layer: &'a Qwen4LayerState,
            kv_dst: Option<&'a mut [MaybeUninit<u8>]>,
            idx_dst: Option<IndexerDst<'a>>,
            conv_dst: Option<&'a mut [MaybeUninit<u8>]>,
            gdn_dst: Option<&'a mut [MaybeUninit<u8>]>,
        }

        let mut tasks = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let p = layer.row.presence;
            let kv_dst = if p & MHSP_PRESENCE_KV != 0 {
                let (slice, next) = kv_rem.split_at_mut(kv_wire_pair);
                kv_rem = next;
                Some(slice)
            } else {
                None
            };
            let idx_dst = if p & MHSP_PRESENCE_INDEXER != 0 {
                let pool_bytes = (layer.row.n_pool as usize) * (self.header.idx_hd as usize) * 4;
                let (ring_s, next) = idx_rem.split_at_mut(ring_bytes);
                let (pool_s, next) = next.split_at_mut(pool_bytes);
                idx_rem = next;
                Some(IndexerDst {
                    ring: ring_s,
                    pool: pool_s,
                })
            } else {
                None
            };
            let conv_dst = if p & MHSP_PRESENCE_CONV != 0 {
                let (slice, next) = gdn_rem.split_at_mut(conv_bytes);
                gdn_rem = next;
                Some(slice)
            } else {
                None
            };
            let gdn_dst = if p & MHSP_PRESENCE_GDN != 0 {
                let (slice, next) = gdn_rem.split_at_mut(wire_state_bytes);
                gdn_rem = next;
                Some(slice)
            } else {
                None
            };
            tasks.push(LayerTask {
                layer,
                kv_dst,
                idx_dst,
                conv_dst,
                gdn_dst,
            });
        }
        debug_assert!(kv_rem.is_empty() && idx_rem.is_empty() && gdn_rem.is_empty());

        let is_q8_0 = self.header.kv_type.is_q8_0();
        let n_kv_heads = self.header.n_kv_heads;
        let head_dim = self.header.head_dim;

        run_tasks_parallel(tasks, n_threads, wire_body, |task| {
            let lid = task.layer.row.layer_id;
            if let (Some(dst), Some(k), Some(v)) =
                (task.kv_dst, &task.layer.k_bytes, &task.layer.v_bytes)
            {
                validate_hybrid_kv_bytes(
                    k,
                    is_q8_0,
                    n_pos,
                    n_kv_heads,
                    head_dim,
                    &format!("MHSP layer {lid} K"),
                )?;
                validate_hybrid_kv_bytes(
                    v,
                    is_q8_0,
                    n_pos,
                    n_kv_heads,
                    head_dim,
                    &format!("MHSP layer {lid} V"),
                )?;
                let (k_dst, v_dst) = dst.split_at_mut(kv_bytes);
                copy_bytes_to_uninit(k_dst, k);
                copy_bytes_to_uninit(v_dst, v);
            }
            if let (Some(idx_dst), Some(idx)) = (task.idx_dst, &task.layer.indexer) {
                write_f32_slice_uninit(idx_dst.ring, &idx.ring, "MHSP indexer ring")?;
                write_f32_slice_uninit(idx_dst.pool, &idx.pooled_keys, "MHSP pooled indexer keys")?;
            }
            if let Some(gdn) = &task.layer.gdn {
                if let (Some(dst), Some(c)) = (task.conv_dst, &gdn.conv_state) {
                    write_f32_slice_uninit(dst, c, "MHSP GDN conv state")?;
                }
                if let (Some(dst), Some(s)) = (task.gdn_dst, &gdn.state) {
                    write_recurrent_state_uninit(dst, s, quant, "MHSP GDN state")?;
                }
            }
            Ok(())
        })?;

        let (ple_dst, rest) = tail_dst.split_at_mut(ple_bytes);
        let (tok_dst, nextn_dst) = rest.split_at_mut(tok_bytes);
        write_f32_slice_uninit(ple_dst, &self.ple_conv, "MHSP PLE conv state")?;
        for (slot, &tok) in tok_dst.chunks_exact_mut(4).zip(self.tok_hist.iter()) {
            copy_bytes_to_uninit(slot, &tok.to_le_bytes());
        }
        write_f32_slice_uninit(nextn_dst, &self.last_h_nextn, "MHSP last_h_nextn")?;
        // SAFETY: Every byte of `spare[..total]` was initialized across the exact exhaustive
        // partition (envelope + header + rows + KV + indexer + GDN + tail) and all tasks succeeded.
        unsafe {
            out.set_len(total);
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let family = detect_hybrid_family(bytes)?;
        if family != HybridFamily::Qwen4 {
            return Err(Error::Validation(format!(
                "expected an MHSP page, got {} magic",
                family.as_str()
            )));
        }
        let envelope = HybridEnvelope::decode(bytes)?;
        let recurrent_quant = envelope.recurrent_quant()?;
        let (header_bytes, payload_bytes) = split_header_payload(bytes, &envelope)?;
        let (header, multimodal) = if envelope.version == HYBRID_STATE_PAGE_VERSION_V3 {
            let expected_fh = MHSP_FIXED_HEADER_BYTES + MHSP_MM_EXT_BYTES;
            if header_bytes.len() != expected_fh {
                return Err(Error::Validation(format!(
                    "MHSP v3 header block must be {expected_fh} bytes (total header_bytes={MHSP_V3_HEADER_BYTES}), got {}",
                    header_bytes.len()
                )));
            }
            let header = Qwen4Header::decode(&header_bytes[..MHSP_FIXED_HEADER_BYTES])?;
            let ext = MhspMultimodalExt::decode(
                &header_bytes[MHSP_FIXED_HEADER_BYTES..],
                envelope.n_pos,
                envelope.tmax,
                header.head_dim,
            )?;
            (header, Some(ext))
        } else {
            let header = Qwen4Header::decode(header_bytes)?;
            (header, None)
        };

        let n_pos = envelope.n_pos;
        let kv_bytes = header.kv_tensor_bytes(n_pos)?;
        let ring_el = header.indexer_ring_elements()?;
        let conv_el = header.gdn_conv_elements()?;
        let state_el = header.gdn_state_elements()?;

        let mut r = HybridReader::new(payload_bytes);
        let expected_rows = (header.n_layers as usize)
            .checked_add(header.has_mtp as usize)
            .ok_or_else(|| Error::Validation("MHSP n_layers + has_mtp overflow".into()))?;
        let max_rows = r.remaining() / MHSP_LAYER_ROW_BYTES;
        if expected_rows > max_rows {
            return Err(Error::Validation(format!(
                "MHSP per-layer table declares {expected_rows} rows but only {max_rows} fit in {} remaining bytes",
                r.remaining()
            )));
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(expected_rows)
            .map_err(|e| Error::Validation(format!("MHSP row table alloc failed: {e}")))?;
        for _ in 0..expected_rows {
            rows.push(Qwen4LayerRow::decode(&mut r)?);
        }
        for row in &rows {
            row.validate(n_pos)?;
            if row.presence & MHSP_PRESENCE_INDEXER != 0 {
                if header.idx_hd == 0 {
                    return Err(Error::Validation(format!(
                        "MHSP layer {} has PRESENCE_INDEXER set but header idx_hd == 0",
                        row.layer_id
                    )));
                }
                if row.pool_stride != header.idx_kpool {
                    return Err(Error::Validation(format!(
                        "MHSP layer {} indexer pool_stride {} != header idx_kpool {}",
                        row.layer_id, row.pool_stride, header.idx_kpool
                    )));
                }
            }
        }

        let ple_bytes = checked_byte_len(
            &[header.ple_conv_elements()? as u64, 4],
            "MHSP PLE conv bytes",
        )?;
        let tok_hist_bytes = checked_byte_len(&[n_pos as u64, 4], "MHSP tok_hist bytes")?;
        let nextn_bytes = checked_byte_len(
            &[header.nextn_elements()? as u64, 4],
            "MHSP last_h_nextn bytes",
        )?;
        let kv_f32_tensor_bytes = header.kv_f32_bytes(n_pos)?;
        let mut expected_body_bytes = 0usize;
        let mut expanded_body_bytes = 0usize;
        for row in &rows {
            if row.presence & MHSP_PRESENCE_KV != 0 {
                let kv_pair_bytes = checked_byte_len(&[2, kv_bytes as u64], "MHSP KV pair bytes")?;
                let kv_f32_pair_bytes = checked_byte_len_with_limit(
                    &[2, kv_f32_tensor_bytes as u64],
                    MAX_HYBRID_DECODED_BYTES,
                    "MHSP materialized FP32 KV pair bytes",
                )?;
                expected_body_bytes = expected_body_bytes
                    .checked_add(kv_pair_bytes)
                    .ok_or_else(|| Error::Validation("MHSP payload size overflow".into()))?;
                expanded_body_bytes = expanded_body_bytes
                    .checked_add(kv_f32_pair_bytes)
                    .ok_or_else(|| Error::Validation("MHSP expanded size overflow".into()))?;
            }
            if row.presence & MHSP_PRESENCE_INDEXER != 0 {
                let ring_bytes = checked_byte_len(&[ring_el as u64, 4], "MHSP indexer ring bytes")?;
                let pooled_bytes = checked_byte_len(
                    &[row.n_pool as u64, header.idx_hd as u64, 4],
                    "MHSP pooled indexer bytes",
                )?;
                expected_body_bytes = expected_body_bytes
                    .checked_add(ring_bytes)
                    .and_then(|v| v.checked_add(pooled_bytes))
                    .ok_or_else(|| Error::Validation("MHSP payload size overflow".into()))?;
                expanded_body_bytes = expanded_body_bytes
                    .checked_add(ring_bytes)
                    .and_then(|v| v.checked_add(pooled_bytes))
                    .ok_or_else(|| Error::Validation("MHSP expanded size overflow".into()))?;
            }
            if row.presence & MHSP_PRESENCE_CONV != 0 {
                let conv_bytes = checked_byte_len(&[conv_el as u64, 4], "MHSP GDN conv bytes")?;
                expected_body_bytes = expected_body_bytes
                    .checked_add(conv_bytes)
                    .ok_or_else(|| Error::Validation("MHSP payload size overflow".into()))?;
                expanded_body_bytes = expanded_body_bytes
                    .checked_add(conv_bytes)
                    .ok_or_else(|| Error::Validation("MHSP expanded size overflow".into()))?;
            }
            if row.presence & MHSP_PRESENCE_GDN != 0 {
                let state_bytes =
                    recurrent_quant.encoded_byte_len(state_el, "MHSP GDN state bytes")?;
                let fp32_state_bytes = checked_byte_len_with_limit(
                    &[state_el as u64, 4],
                    MAX_HYBRID_DECODED_BYTES,
                    "MHSP expanded FP32 GDN state bytes",
                )?;
                expected_body_bytes = expected_body_bytes
                    .checked_add(state_bytes)
                    .ok_or_else(|| Error::Validation("MHSP payload size overflow".into()))?;
                expanded_body_bytes = expanded_body_bytes
                    .checked_add(fp32_state_bytes)
                    .ok_or_else(|| Error::Validation("MHSP expanded size overflow".into()))?;
            }
        }
        expected_body_bytes = expected_body_bytes
            .checked_add(ple_bytes)
            .and_then(|v| v.checked_add(tok_hist_bytes))
            .and_then(|v| v.checked_add(nextn_bytes))
            .ok_or_else(|| Error::Validation("MHSP payload size overflow".into()))?;
        if expected_body_bytes != r.remaining() {
            return Err(Error::Validation(format!(
                "MHSP payload body length {} != expected {expected_body_bytes}",
                r.remaining()
            )));
        }
        let expanded_total = (envelope.header_bytes as usize)
            .checked_add(expected_rows * MHSP_LAYER_ROW_BYTES)
            .and_then(|v| v.checked_add(expanded_body_bytes))
            .and_then(|v| v.checked_add(ple_bytes))
            .and_then(|v| v.checked_add(tok_hist_bytes))
            .and_then(|v| v.checked_add(nextn_bytes))
            .ok_or_else(|| Error::Validation("MHSP expanded FP32 size overflow".into()))?;
        if expanded_total > MAX_HYBRID_DECODED_BYTES {
            return Err(Error::Validation(format!(
                "MHSP expanded FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_DECODED_BYTES} byte ceiling"
            )));
        }

        let mut layers: Vec<Qwen4LayerState> = rows
            .iter()
            .map(|&row| Qwen4LayerState {
                row,
                k_bytes: None,
                v_bytes: None,
                indexer: None,
                gdn: None,
            })
            .collect();

        for (idx, row) in rows.iter().enumerate() {
            if row.presence & MHSP_PRESENCE_KV != 0 {
                let k = r.take(kv_bytes, &format!("MHSP layer {idx} K"))?.to_vec();
                let v = r.take(kv_bytes, &format!("MHSP layer {idx} V"))?.to_vec();
                validate_hybrid_kv_bytes(
                    &k,
                    header.kv_type.is_q8_0(),
                    n_pos,
                    header.n_kv_heads,
                    header.head_dim,
                    &format!("MHSP layer {idx} K"),
                )?;
                validate_hybrid_kv_bytes(
                    &v,
                    header.kv_type.is_q8_0(),
                    n_pos,
                    header.n_kv_heads,
                    header.head_dim,
                    &format!("MHSP layer {idx} V"),
                )?;
                layers[idx].k_bytes = Some(k);
                layers[idx].v_bytes = Some(v);
            }
        }
        for (idx, row) in rows.iter().enumerate() {
            if row.presence & MHSP_PRESENCE_INDEXER != 0 {
                let ring = r.f32_vec(ring_el, &format!("MHSP layer {idx} indexer ring"))?;
                let pooled_el = checked_byte_len(
                    &[row.n_pool as u64, header.idx_hd as u64],
                    "MHSP pooled indexer keys",
                )?;
                let pooled_keys = r.f32_vec(pooled_el, &format!("MHSP layer {idx} pooled keys"))?;
                layers[idx].indexer = Some(Qwen4IndexerState { ring, pooled_keys });
            }
        }
        for (idx, row) in rows.iter().enumerate() {
            if row.presence & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV) != 0 {
                let conv_state = if row.presence & MHSP_PRESENCE_CONV != 0 {
                    Some(r.f32_vec(conv_el, &format!("MHSP layer {idx} GDN conv"))?)
                } else {
                    None
                };
                let state = if row.presence & MHSP_PRESENCE_GDN != 0 {
                    Some(r.recurrent_state_vec(
                        state_el,
                        recurrent_quant,
                        &format!("MHSP layer {idx} GDN state"),
                    )?)
                } else {
                    None
                };
                layers[idx].gdn = Some(Qwen4GdnState { conv_state, state });
            }
        }

        let ple_conv = r.f32_vec(header.ple_conv_elements()?, "MHSP PLE conv state")?;
        let max_tok_hist = r.remaining() / 4;
        if n_pos as usize > max_tok_hist {
            return Err(Error::Validation(format!(
                "MHSP tok_hist declares {n_pos} tokens but only {max_tok_hist} fit"
            )));
        }
        let mut tok_hist = Vec::new();
        tok_hist
            .try_reserve_exact(n_pos as usize)
            .map_err(|e| Error::Validation(format!("MHSP tok_hist alloc failed: {e}")))?;
        for idx in 0..n_pos {
            let tok = r.i32(&format!("MHSP tok_hist[{idx}]"))?;
            if tok < 0 || (tok as u64) >= header.vocab as u64 {
                return Err(Error::Validation(format!(
                    "MHSP tok_hist[{idx}] = {tok} outside [0, vocab={})",
                    header.vocab
                )));
            }
            tok_hist.push(tok);
        }
        let last_h_nextn = r.f32_vec(header.nextn_elements()?, "MHSP last_h_nextn")?;
        r.expect_end("MHSP payload")?;

        let page = Self {
            envelope,
            header,
            multimodal,
            layers,
            ple_conv,
            tok_hist,
            last_h_nextn,
        };
        page.validate_inner(false)?;
        Ok(page)
    }
}
