//! Reference Rust implementation of the open-standard **MongrelKV** binary
//! page formats:
//!
//! - [`mkkv`]: Sparse global-only and multi-scope attention KV pages (`MKKV` v1/v2,
//!   supporting `bf16`, `int8_g32`, `int4_g32` two's-complement `[-8, 7]`, and
//!   per-layer mixed v2 precision such as `l23q8_restq4`).
//! - [`mhsp`]: Qwen4 hybrid GDN + QSA + PLE recurrent-state pages (`MHSP` v1 FP32,
//!   v2 disk-quantized `Int8Group32` / `Bf16` restored once to FP32, and v3 additive
//!   272-byte multimodal Canvas M-RoPE + `media_digest` extension).
//! - [`chsp`]: Cascade 3 hybrid Mamba-2 + attention/NoPE recurrent-state pages
//!   (`CHSP` v1 FP32 and v2 disk-quantized `Int8Group32` / `Bf16` restored once to FP32).
//! - [`rope`]: FP64-accumulated RoPE position rebasing (`Gemma4Proportional`,
//!   `NeoX`, and `Norm`).
//! - [`security`]: Fail-closed cryptographic verification (IEEE CRC32, SHA-256,
//!   RFC 2104 HMAC-SHA256, combined `.raw`+page checksum, manifest provenance,
//!   `system_prompt_sha256`, `base_fingerprint` / `vo_basis_sha256`, `O_NOFOLLOW`
//!   confined bounded file loading, and prefix-cache isolation salts).

pub mod chsp;
pub mod hybrid;
pub mod mhsp;
pub mod mkkv;
pub mod rope;
pub mod security;

use thiserror::Error;

/// Unified fail-closed error type for all MongrelKV operations.
#[derive(Debug, Error)]
pub enum Error {
    #[error("validation error: {0}")]
    Validation(String),
    #[error("security error: {0}")]
    Security(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Crate result alias.
pub type Result<T> = std::result::Result<T, Error>;

/// High-level page format discriminated by the leading 4-byte wire magic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageFormat {
    Mkkv,
    Mhsp,
    Chsp,
}

impl PageFormat {
    /// Detect the page format from the leading 4-byte wire magic; unknown magic
    /// fails closed.
    pub fn detect(bytes: &[u8]) -> Result<Self> {
        let Some(magic) = bytes.get(0..4) else {
            return Err(Error::Validation(
                "page buffer shorter than 4-byte wire magic".into(),
            ));
        };
        if magic == mkkv::MKKV_MAGIC {
            Ok(Self::Mkkv)
        } else if magic == hybrid::MHSP_MAGIC {
            Ok(Self::Mhsp)
        } else if magic == hybrid::CHSP_MAGIC {
            Ok(Self::Chsp)
        } else {
            Err(Error::Validation(format!(
                "unknown MongrelKV page magic {:02x?}",
                magic
            )))
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mkkv => "MKKV",
            Self::Mhsp => "MHSP",
            Self::Chsp => "CHSP",
        }
    }
}

/// Exact IEEE-754 BF16 -> FP32 widening.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Exact IEEE-754 FP32 -> BF16 round-to-nearest-even narrowing (preserving NaN).
#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    let u = val.to_bits();
    if val.is_nan() {
        return ((u >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x7FFFu32.wrapping_add((u >> 16) & 1);
    (u.wrapping_add(rounding_bias) >> 16) as u16
}

/// Exact IEEE-754 binary16 (FP16) -> FP32 widening.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 0u32;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e += 1;
            }
            f &= 0x03FF;
            sign | ((127 - 15 + 1 - e) << 23) | (f << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Exact IEEE-754 FP32 -> binary16 (FP16) round-to-nearest-even narrowing.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 31) as u16) << 15;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return if frac != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }
    let unb = exp - 127 + 15;
    if unb >= 0x1F {
        return sign | 0x7C00;
    }
    if unb <= 0 {
        if unb < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - unb) as u32;
        let half_lsb = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let mut out = mant >> shift;
        let rem = mant & rem_mask;
        if rem > half_lsb || (rem == half_lsb && (out & 1) == 1) {
            out += 1;
        }
        return sign | (out as u16);
    }
    let mut h_exp = unb as u16;
    let mut h_frac = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) == 1) {
        h_frac += 1;
        if h_frac == 0x0400 {
            h_frac = 0;
            h_exp += 1;
            if h_exp >= 0x1F {
                return sign | 0x7C00;
            }
        }
    }
    sign | (h_exp << 10) | h_frac
}

/// Returns `true` if a binary16 bit pattern encodes NaN or +/-Infinity.
#[inline]
pub const fn f16_is_non_finite(bits: u16) -> bool {
    (bits & 0x7C00) == 0x7C00
}

/// Returns `true` if a BF16 bit pattern encodes NaN or +/-Infinity.
#[inline]
pub const fn bf16_is_non_finite(bits: u16) -> bool {
    (bits & 0x7F80) == 0x7F80
}

pub use chsp::{
    CascadeAttnLayer, CascadeHeader, CascadeKvType, CascadeMambaLayer, CascadeStatePage,
    CHSP_FIXED_HEADER_BYTES, CHSP_KV_TYPE_F16, CHSP_KV_TYPE_F32_REJECTED, CHSP_KV_TYPE_Q8_0,
    CHSP_MAX_LAYERS,
};
pub use hybrid::{
    checked_byte_len, checked_byte_len_with_limit, dequantize_hybrid_kv_to_f32,
    detect_hybrid_family, quantize_f32_to_f16_bytes, quantize_f32_to_q8_0_bytes,
    validate_hybrid_kv_bytes, HybridEnvelope, HybridFamily, HybridRecurrentQuant, CHSP_MAGIC,
    HYBRID_ENVELOPE_BYTES, HYBRID_FINGERPRINT_BYTES, HYBRID_FLAG_RECURRENT_QUANT_BF16,
    HYBRID_FLAG_RECURRENT_QUANT_INT8_G32, HYBRID_FLAG_RECURRENT_QUANT_MASK,
    HYBRID_RECURRENT_GROUP_SIZE, HYBRID_STATE_PAGE_VERSION_V1, HYBRID_STATE_PAGE_VERSION_V2,
    HYBRID_STATE_PAGE_VERSION_V3, MAX_HYBRID_DECODED_BYTES, MAX_HYBRID_PAGE_BYTES, MHSP_MAGIC,
};
pub use mhsp::{
    MhspMultimodalExt, Qwen4GdnState, Qwen4Header, Qwen4IndexerState, Qwen4KvType, Qwen4LayerRow,
    Qwen4LayerState, Qwen4StatePage, MHSP_FIXED_HEADER_BYTES, MHSP_INDEXER_RING_ENTRIES,
    MHSP_KV_TYPE_F16, MHSP_KV_TYPE_Q8_0, MHSP_LAYER_ROW_BYTES, MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_MTP, MHSP_LAYER_TYPE_QSA, MHSP_MAX_IMAGES, MHSP_MAX_LAYERS_NO_MTP,
    MHSP_MAX_LAYERS_WITH_MTP, MHSP_MAX_PLE_NGRAM, MHSP_MM_EXT_BYTES, MHSP_MM_FLAGS_KNOWN_MASK,
    MHSP_MM_FLAG_HAS_CANVAS_MROPE, MHSP_MM_FLAG_HAS_MEDIA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV, MHSP_V1_V2_HEADER_BYTES, MHSP_V3_HEADER_BYTES,
};
pub use mkkv::{
    block_fwht_512_f32_rows, block_fwht_512_f32_rows_in_place, decode_mkkv,
    decode_mkkv_with_limits, decode_mkkv_with_options, dequantize_int4_g32_swar_to_f32,
    dequantize_mkkv_layer_to_bf16, dequantize_mkkv_layer_to_f16, dequantize_mkkv_layer_to_f32,
    dequantize_mkkv_layer_with_scope_to_bf16, dequantize_mkkv_layer_with_scope_to_f16,
    dequantize_mkkv_layer_with_scope_to_f32, dequantize_mkkv_page_to_f32,
    dequantize_mkkv_tensor_to_bf16, dequantize_mkkv_tensor_to_f16, dequantize_mkkv_tensor_to_f32,
    dot_int4_g32_f32, dot_int4_g32_i8_groups, encode_mkkv_v1, encode_mkkv_v1_with_limits,
    encode_mkkv_v1_with_options, encode_mkkv_v2, encode_mkkv_v2_with_limits,
    encode_mkkv_v2_with_options, expected_layer_kv_lengths, expected_layer_lengths, fwht_f32_rows,
    fwht_f32_rows_in_place, prepare_int4_g32_query_i8, quantize_mkkv_layer_kv,
    quantize_mkkv_tensor, resolve_max_mkkv_blob_bytes, resolve_max_mkkv_decoded_bytes,
    unpack_int4_swar_to_i8, BoltKvGeometry, KvQuantKind, MkkvLayer, MkkvPage, MongrelKvScope,
    PreparedInt4G32Query, QuantizedMkkvLayerBytes, BOLT_GLOBAL_HEAD_DIM, BOLT_GLOBAL_ROPE_BASE,
    BOLT_GLOBAL_ROPE_DIM, BOLT_KV_HEADS, BOLT_LOCAL_HEAD_DIM, BOLT_SLIDING_WINDOW_TOKENS,
    HARD_MAX_MKKV_BLOB_BYTES, HARD_MAX_MKKV_DECODED_BYTES, MAX_MKKV_BLOB_BYTES,
    MAX_MKKV_DECODED_BYTES, MKKV_HEADER_BYTES, MKKV_MAGIC, MKKV_MAX_GENERIC_LAYERS,
    MKKV_QUANT_MIXED_V2, MKKV_V1_LAYER_DESC_BYTES, MKKV_V2_LAYER_DESC_BYTES, MKKV_VERSION_V1,
    MKKV_VERSION_V2, MLA_B512_HEAD_DIM, MLA_B512_ROT_DIM,
};
pub use rope::{
    rebase_rope_key, rebase_rope_keys_f32, rebase_rope_keys_f32_in_place, PartialRopeDeltaTable,
    RopeStyle, MAX_ROPE_DELTA_POS,
};
pub use security::{
    compute_combined_page_checksum, compute_prefix_cache_isolation_salt, constant_time_eq,
    crc32_ieee, escape_standard_cache_salt, hmac_sha256_hex, open_confined_regular_file,
    parse_base_fingerprint_json, parse_manifest_json, read_base_fingerprint_file,
    read_bounded_regular_file, read_confined_file, read_confined_page_bundle,
    resolve_confined_path, sha256_bytes, sha256_hex, try_compute_prefix_cache_isolation_salt,
    verify_page_security, BaseFingerprint, ConfinedPageBundle, MemoryPageManifest,
    MongrelKvChunkSpan, OrderedRevision, PageSecurityPolicy, BASE_FINGERPRINT_FILENAME,
    BASE_FINGERPRINT_SCHEMA_V1, BASE_FINGERPRINT_SCHEMA_V2, MAX_MANIFEST_BYTES,
    MONGRELKV_SALT_PREFIX, STANDARD_SALT_ESCAPE_PREFIX,
};
