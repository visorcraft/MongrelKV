//! Canonical `MKKV` v1 / v2 binary sparse attention KV-cache page codec.
//!
//! Wire format (all integers little-endian):
//! - Fixed 20-byte header (`<4sHBBHHIHH`):
//!   `magic="MKKV"`, `version` (`1` or `2`), `scope_id`, `quant_id`,
//!   `group_size`, `n_kv_heads`, `n_tokens`, `n_layers`, `flags` (`0`).
//! - `MKKV` v1 (`version=1`): `quant_id` in `{0=bf16, 1=int8_g32, 2=int4_g32}`;
//!   each layer has a 22-byte descriptor (`<HHBBIIII`: `layer_id`, `head_dim`,
//!   `is_global`, `reserved=0`, `k_len`, `v_len`, `ks_len`, `vs_len`).
//! - `MKKV` v2 (`version=2`, mixed per-layer precision): header `quant_id=0xFF`,
//!   `group_size=0`; each layer has a 24-byte descriptor (`<HHBBBBIIII`:
//!   `layer_id`, `head_dim`, `layer_quant_id` in `{1=bf16, 2=int8_g32, 3=int4_g32,
//!   4=k_int8_v_int4_g32_fwht, 5=k_int4_v_int4_g32_fwht, 6=mla_int4_g32_fwht,
//!   7=mla_int4_g32_fwht_b512}`, `layer_group_size` in `{0, 32}`, `reserved0=0`,
//!   `reserved1=0`, `k_len`, `v_len`, `ks_len`, `vs_len`).
//! - Immediately after each descriptor follow `k_data`, `v_data`, `k_scales_f16`,
//!   and `v_scales_f16`.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{
    bf16_is_non_finite, bf16_to_f32, f16_is_non_finite, f16_to_f32, f32_to_bf16, f32_to_f16, Error,
    Result,
};

/// 4-byte binary header magic for `MKKV` v1/v2 pages.
pub const MKKV_MAGIC: [u8; 4] = *b"MKKV";
/// Wire version 1 (uniform page-level quantization).
pub const MKKV_VERSION_V1: u16 = 1;
/// Wire version 2 (mixed per-layer quantization).
pub const MKKV_VERSION_V2: u16 = 2;
/// Header `quant_id` sentinel for mixed per-layer v2 pages.
pub const MKKV_QUANT_MIXED_V2: u8 = 0xFF;
/// Default ceiling on one encoded or decoded `MKKV` wire blob (1 GiB).
/// Override via `MONGRELKV_MAX_BLOB_BYTES` (bounded by `HARD_MAX_MKKV_BLOB_BYTES`)
/// or `decode_mkkv_with_limits` / `encode_mkkv_*_with_limits`.
pub const MAX_MKKV_BLOB_BYTES: usize = 1024 * 1024 * 1024;
/// Default ceiling on worst-case expanded FP32 decoded K+V bytes (4 GiB on 64-bit).
/// Override via `MONGRELKV_MAX_DECODED_BYTES` (bounded by `HARD_MAX_MKKV_DECODED_BYTES`)
/// or `decode_mkkv_with_limits` / `encode_mkkv_*_with_limits`.
#[cfg(target_pointer_width = "64")]
pub const MAX_MKKV_DECODED_BYTES: usize = 4 * 1024 * 1024 * 1024;
#[cfg(not(target_pointer_width = "64"))]
pub const MAX_MKKV_DECODED_BYTES: usize = 1024 * 1024 * 1024;
/// Hard upper bound for configurable `MKKV` blob limits (4 GiB on 64-bit).
#[cfg(target_pointer_width = "64")]
pub const HARD_MAX_MKKV_BLOB_BYTES: usize = 4 * 1024 * 1024 * 1024;
#[cfg(not(target_pointer_width = "64"))]
pub const HARD_MAX_MKKV_BLOB_BYTES: usize = MAX_MKKV_BLOB_BYTES;
/// Hard upper bound for configurable `MKKV` decoded FP32 limits (16 GiB on 64-bit).
#[cfg(target_pointer_width = "64")]
pub const HARD_MAX_MKKV_DECODED_BYTES: usize = 16 * 1024 * 1024 * 1024;
#[cfg(not(target_pointer_width = "64"))]
pub const HARD_MAX_MKKV_DECODED_BYTES: usize = MAX_MKKV_DECODED_BYTES;

fn resolve_positive_env_byte_limit(
    env_name: &str,
    default_val: usize,
    hard_max: usize,
) -> Result<usize> {
    match std::env::var(env_name) {
        Err(std::env::VarError::NotPresent) => Ok(default_val),
        Err(std::env::VarError::NotUnicode(_)) => Err(Error::Validation(format!(
            "invalid non-UTF8 {env_name}: expected positive integer byte count"
        ))),
        Ok(raw) => {
            if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
                return Err(Error::Validation(format!(
                    "invalid {env_name}={raw:?}: expected positive decimal integer byte count"
                )));
            }
            let val = raw.parse::<usize>().map_err(|_| {
                Error::Validation(format!(
                    "invalid {env_name}={raw:?}: integer overflow (max {hard_max} bytes)"
                ))
            })?;
            if val == 0 || val > hard_max {
                return Err(Error::Validation(format!(
                    "invalid {env_name}={raw:?}: must be in 1..={hard_max} bytes"
                )));
            }
            Ok(val)
        }
    }
}

fn format_blob_ceiling_hint(required_bytes: usize) -> String {
    if required_bytes > HARD_MAX_MKKV_BLOB_BYTES {
        format!("exceeds hard maximum {HARD_MAX_MKKV_BLOB_BYTES} bytes")
    } else {
        format!(
            "set MONGRELKV_MAX_BLOB_BYTES to at least {required_bytes} or pass max_blob_bytes={required_bytes} via *_with_limits to override"
        )
    }
}

fn format_decoded_ceiling_hint(required_bytes: usize) -> String {
    if required_bytes > HARD_MAX_MKKV_DECODED_BYTES {
        format!("exceeds hard maximum {HARD_MAX_MKKV_DECODED_BYTES} bytes")
    } else {
        format!(
            "set MONGRELKV_MAX_DECODED_BYTES to at least {required_bytes} or pass max_decoded_bytes={required_bytes} via *_with_limits to override"
        )
    }
}

/// Resolve the effective `MKKV` blob ceiling (`MONGRELKV_MAX_BLOB_BYTES` > `MAX_MKKV_BLOB_BYTES`, fail closed).
pub fn resolve_max_mkkv_blob_bytes() -> Result<usize> {
    resolve_positive_env_byte_limit(
        "MONGRELKV_MAX_BLOB_BYTES",
        MAX_MKKV_BLOB_BYTES,
        HARD_MAX_MKKV_BLOB_BYTES,
    )
}

/// Resolve the effective `MKKV` expanded FP32 ceiling (`MONGRELKV_MAX_DECODED_BYTES` > `MAX_MKKV_DECODED_BYTES`, fail closed).
pub fn resolve_max_mkkv_decoded_bytes() -> Result<usize> {
    resolve_positive_env_byte_limit(
        "MONGRELKV_MAX_DECODED_BYTES",
        MAX_MKKV_DECODED_BYTES,
        HARD_MAX_MKKV_DECODED_BYTES,
    )
}
/// Fixed header size in bytes (`<4sHBBHHIHH`).
pub const MKKV_HEADER_BYTES: usize = 20;
/// Fixed v1 per-layer descriptor size in bytes (`<HHBBIIII`).
pub const MKKV_V1_LAYER_DESC_BYTES: usize = 22;
/// Fixed v2 per-layer descriptor size in bytes (`<HHBBBBIIII`).
pub const MKKV_V2_LAYER_DESC_BYTES: usize = 24;
/// Maximum number of dynamic global layers permitted in `scope_id = 8` (`generic_global`).
pub const MKKV_MAX_GENERIC_LAYERS: usize = 64;

/// Default Bolt E4B KV-cache geometry constants.
pub const BOLT_KV_HEADS: u16 = 2;
pub const BOLT_LOCAL_HEAD_DIM: u16 = 256;
pub const BOLT_GLOBAL_HEAD_DIM: u16 = 512;
pub const BOLT_SLIDING_WINDOW_TOKENS: usize = 512;
pub const BOLT_GLOBAL_ROPE_DIM: usize = 128;
pub const BOLT_GLOBAL_ROPE_BASE: f64 = 1_000_000.0;
/// Rotated `c_KV` prefix width for `mla_int4_g32_fwht_b512` (`H_512 (+) I_64`).
pub const MLA_B512_ROT_DIM: usize = 512;
/// Required total `head_dim` (`512 c_KV + 64 k_pe`) for `mla_int4_g32_fwht_b512`.
pub const MLA_B512_HEAD_DIM: usize = 576;

/// Quantization layout for `MKKV` v1/v2 K and V tensors.
///
/// NOTE: Wire IDs intentionally differ between v1 headers and v2 layer descriptors:
/// - v1 header `quant_id` (`from_v1_u8` / `try_as_v1_u8`): `0=bf16, 1=int8_g32, 2=int4_g32`.
///   FWHT modes are strictly v2-only and fail closed in v1.
/// - v2 layer `layer_quant_id` (`from_v2_u8` / `as_v2_u8`):
///   `1=bf16, 2=int8_g32, 3=int4_g32, 4=k_int8_v_int4_g32_fwht,
///    5=k_int4_v_int4_g32_fwht, 6=mla_int4_g32_fwht, 7=mla_int4_g32_fwht_b512`
///   (`0` and `>= 8` fail closed in v2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvQuantKind {
    Bf16 = 0,
    Int8Group32 = 1,
    Int4Group32 = 2,
    KInt8VInt4Group32Fwht = 4,
    KInt4VInt4Group32Fwht = 5,
    MlaInt4Group32Fwht = 6,
    MlaInt4Group32FwhtB512 = 7,
}

impl KvQuantKind {
    /// Decode a v1 header `quant_id` (`0=bf16, 1=int8_g32, 2=int4_g32`).
    pub const fn from_v1_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Bf16),
            1 => Some(Self::Int8Group32),
            2 => Some(Self::Int4Group32),
            _ => None,
        }
    }

    /// Returns `true` if this quant kind is supported in MKKV v1 uniform headers.
    pub const fn is_v1_supported(self) -> bool {
        matches!(self, Self::Bf16 | Self::Int8Group32 | Self::Int4Group32)
    }

    /// Returns `true` if this quant kind applies an orthonormal Walsh-Hadamard transform.
    pub const fn is_fwht(self) -> bool {
        matches!(
            self,
            Self::KInt8VInt4Group32Fwht
                | Self::KInt4VInt4Group32Fwht
                | Self::MlaInt4Group32Fwht
                | Self::MlaInt4Group32FwhtB512
        )
    }

    /// Checked encoding of a v1 header `quant_id`; returns `None` for v2-only FWHT kinds.
    pub const fn try_as_v1_u8(self) -> Option<u8> {
        match self {
            Self::Bf16 => Some(0),
            Self::Int8Group32 => Some(1),
            Self::Int4Group32 => Some(2),
            Self::KInt8VInt4Group32Fwht
            | Self::KInt4VInt4Group32Fwht
            | Self::MlaInt4Group32Fwht
            | Self::MlaInt4Group32FwhtB512 => None,
        }
    }

    /// Encode a v1 header `quant_id` (`0=bf16, 1=int8_g32, 2=int4_g32`).
    /// For v2-only FWHT variants returns `MKKV_QUANT_MIXED_V2` (`0xFF`, rejected in v1);
    /// prefer [`Self::try_as_v1_u8`].
    #[deprecated(
        since = "1.2.0",
        note = "use try_as_v1_u8() for fallible v1 wire encoding; returns 0xFF sentinel for v2-only composite/FWHT kinds"
    )]
    pub const fn as_v1_u8(self) -> u8 {
        match self.try_as_v1_u8() {
            Some(v) => v,
            None => MKKV_QUANT_MIXED_V2,
        }
    }

    /// Decode a v2 per-layer `layer_quant_id` (`1..=7`; `0` and `>= 8` fail closed).
    pub const fn from_v2_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Bf16),
            2 => Some(Self::Int8Group32),
            3 => Some(Self::Int4Group32),
            4 => Some(Self::KInt8VInt4Group32Fwht),
            5 => Some(Self::KInt4VInt4Group32Fwht),
            6 => Some(Self::MlaInt4Group32Fwht),
            7 => Some(Self::MlaInt4Group32FwhtB512),
            _ => None,
        }
    }

    /// Encode a v2 per-layer `layer_quant_id` (`1..=7`).
    pub const fn as_v2_u8(self) -> u8 {
        match self {
            Self::Bf16 => 1,
            Self::Int8Group32 => 2,
            Self::Int4Group32 => 3,
            Self::KInt8VInt4Group32Fwht => 4,
            Self::KInt4VInt4Group32Fwht => 5,
            Self::MlaInt4Group32Fwht => 6,
            Self::MlaInt4Group32FwhtB512 => 7,
        }
    }

    /// Underlying single-plane wire storage quant for the K plane.
    pub const fn k_storage_quant(self) -> Self {
        match self {
            Self::Bf16 => Self::Bf16,
            Self::Int8Group32 | Self::KInt8VInt4Group32Fwht => Self::Int8Group32,
            Self::Int4Group32
            | Self::KInt4VInt4Group32Fwht
            | Self::MlaInt4Group32Fwht
            | Self::MlaInt4Group32FwhtB512 => Self::Int4Group32,
        }
    }

    /// Underlying single-plane wire storage quant for the V plane (`None` for MLA-only FWHT kinds).
    pub const fn v_storage_quant(self) -> Option<Self> {
        match self {
            Self::Bf16 => Some(Self::Bf16),
            Self::Int8Group32 => Some(Self::Int8Group32),
            Self::Int4Group32 | Self::KInt8VInt4Group32Fwht | Self::KInt4VInt4Group32Fwht => {
                Some(Self::Int4Group32)
            }
            Self::MlaInt4Group32Fwht | Self::MlaInt4Group32FwhtB512 => None,
        }
    }

    pub const fn group_size(self) -> u16 {
        match self {
            Self::Bf16 => 0,
            Self::Int8Group32
            | Self::Int4Group32
            | Self::KInt8VInt4Group32Fwht
            | Self::KInt4VInt4Group32Fwht
            | Self::MlaInt4Group32Fwht
            | Self::MlaInt4Group32FwhtB512 => 32,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8Group32 => "int8_g32",
            Self::Int4Group32 => "int4_g32",
            Self::KInt8VInt4Group32Fwht => "k_int8_v_int4_g32_fwht",
            Self::KInt4VInt4Group32Fwht => "k_int4_v_int4_g32_fwht",
            Self::MlaInt4Group32Fwht => "mla_int4_g32_fwht",
            Self::MlaInt4Group32FwhtB512 => "mla_int4_g32_fwht_b512",
        }
    }
}

/// Canonical layer-scope presets encoded in the `scope_id` header byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MongrelKvScope {
    #[serde(rename = "full_0_23")]
    Full0To23,
    #[serde(rename = "top_17_23")]
    Top17To23,
    #[serde(rename = "donor_22_23")]
    Donor22To23,
    #[serde(rename = "donor_23_only")]
    Donor23Only,
    #[serde(rename = "fa_5_11_17_23")]
    Fa5To23GlobalOnly,
    #[serde(rename = "fa_plus_22")]
    FaPlus22,
    #[serde(rename = "fa_plus_top17")]
    FaPlusTop17,
    #[serde(rename = "top_11_23")]
    Top11To23,
    #[serde(rename = "generic_global")]
    GenericGlobal,
    #[serde(rename = "generic_mla")]
    GenericMla,
}

impl MongrelKvScope {
    /// Owning decoder layer indices included in this scope, sorted ascending.
    ///
    /// Returns `&[]` for [`Self::GenericGlobal`] and [`Self::GenericMla`] because their
    /// `1..=64` strictly ascending global layer IDs are carried dynamically in the page descriptors.
    pub const fn layer_ids(self) -> &'static [u16] {
        match self {
            Self::Full0To23 => &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23,
            ],
            Self::Top17To23 => &[17, 18, 19, 20, 21, 22, 23],
            Self::Donor22To23 => &[22, 23],
            Self::Donor23Only => &[23],
            Self::Fa5To23GlobalOnly => &[5, 11, 17, 23],
            Self::FaPlus22 => &[5, 11, 17, 22, 23],
            Self::FaPlusTop17 => &[5, 11, 17, 18, 19, 20, 21, 22, 23],
            Self::Top11To23 => &[11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
            Self::GenericGlobal | Self::GenericMla => &[],
        }
    }

    /// Returns `true` for dynamic global scopes (`generic_global` `scope_id = 8`, `generic_mla` `scope_id = 9`).
    pub const fn is_dynamic_layer_set(self) -> bool {
        matches!(self, Self::GenericGlobal | Self::GenericMla)
    }

    /// Returns `true` for K-only 1-plane MLA scopes (`generic_mla`, `scope_id = 9`).
    pub const fn is_k_only_mla(self) -> bool {
        matches!(self, Self::GenericMla)
    }

    /// Returns `true` if this scope includes any local SWA layer.
    pub const fn has_local_layers(self) -> bool {
        match self {
            Self::Donor23Only
            | Self::Fa5To23GlobalOnly
            | Self::GenericGlobal
            | Self::GenericMla => false,
            Self::Full0To23
            | Self::Top17To23
            | Self::Donor22To23
            | Self::FaPlus22
            | Self::FaPlusTop17
            | Self::Top11To23 => true,
        }
    }

    /// Returns `true` for Bolt E4B global full-attention layers.
    pub const fn is_global_layer(layer: u16) -> bool {
        matches!(layer, 5 | 11 | 17 | 23 | 29 | 35 | 41)
    }

    /// Canonical wire `scope_id`.
    pub const fn to_wire_id(self) -> u8 {
        match self {
            Self::Full0To23 => 0,
            Self::Top17To23 => 1,
            Self::Donor22To23 => 2,
            Self::Donor23Only => 3,
            Self::Fa5To23GlobalOnly => 4,
            Self::FaPlus22 => 5,
            Self::FaPlusTop17 => 6,
            Self::Top11To23 => 7,
            Self::GenericGlobal => 8,
            Self::GenericMla => 9,
        }
    }

    /// Decode a wire `scope_id`; unknown IDs fail closed.
    pub fn from_wire_id(id: u8) -> Result<Self> {
        match id {
            0 => Ok(Self::Full0To23),
            1 => Ok(Self::Top17To23),
            2 => Ok(Self::Donor22To23),
            3 => Ok(Self::Donor23Only),
            4 => Ok(Self::Fa5To23GlobalOnly),
            5 => Ok(Self::FaPlus22),
            6 => Ok(Self::FaPlusTop17),
            7 => Ok(Self::Top11To23),
            8 => Ok(Self::GenericGlobal),
            9 => Ok(Self::GenericMla),
            other => Err(Error::Validation(format!("unknown MKKV scope_id {other}"))),
        }
    }

    /// Stable manifest / CLI name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full0To23 => "full_0_23",
            Self::Top17To23 => "top_17_23",
            Self::Donor22To23 => "donor_22_23",
            Self::Donor23Only => "donor_23_only",
            Self::Fa5To23GlobalOnly => "fa_5_11_17_23",
            Self::FaPlus22 => "fa_plus_22",
            Self::FaPlusTop17 => "fa_plus_top17",
            Self::Top11To23 => "top_11_23",
            Self::GenericGlobal => "generic_global",
            Self::GenericMla => "generic_mla",
        }
    }
}

/// KV-cache geometry describing owning local/global attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoltKvGeometry {
    pub local_owning_layers: usize,
    pub global_owning_layers: usize,
    pub local_nkv: usize,
    pub local_head_dim: usize,
    pub global_nkv: usize,
    pub global_head_dim: usize,
    pub sliding_window_tokens: usize,
}

impl BoltKvGeometry {
    pub const fn bolt_e4b() -> Self {
        Self {
            local_owning_layers: 20,
            global_owning_layers: 4,
            local_nkv: BOLT_KV_HEADS as usize,
            local_head_dim: BOLT_LOCAL_HEAD_DIM as usize,
            global_nkv: BOLT_KV_HEADS as usize,
            global_head_dim: BOLT_GLOBAL_HEAD_DIM as usize,
            sliding_window_tokens: BOLT_SLIDING_WINDOW_TOKENS,
        }
    }
}

/// One owning decoder layer's packed K/V payload inside an `MKKV` v1 or v2 page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MkkvLayer {
    pub layer_id: u16,
    pub head_dim: u16,
    pub is_global: bool,
    /// `None` for v1 uniform pages, `Some(layer_quant)` for v2 mixed-precision pages.
    pub quant: Option<KvQuantKind>,
    pub k_data: Vec<u8>,
    pub v_data: Vec<u8>,
    pub k_scales_f16: Vec<u8>,
    pub v_scales_f16: Vec<u8>,
}

impl MkkvLayer {
    /// Effective quantization kind for this layer given the page-level default.
    pub const fn effective_quant(&self, page_quant: KvQuantKind) -> KvQuantKind {
        match self.quant {
            Some(q) => q,
            None => page_quant,
        }
    }
}

/// Decoded and validated `MKKV` v1 or v2 page payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MkkvPage {
    pub scope: MongrelKvScope,
    pub quant: KvQuantKind,
    pub group_size: u16,
    pub n_tokens: u32,
    pub n_kv_heads: u16,
    pub is_mixed_v2: bool,
    pub layers: Vec<MkkvLayer>,
}

impl MkkvPage {
    /// Canonical quantization label (`"mixed_v2"` for v2, otherwise v1 quant name).
    pub const fn effective_quant_str(&self) -> &'static str {
        if self.is_mixed_v2 {
            "mixed_v2"
        } else {
            self.quant.as_str()
        }
    }

    /// Returns `true` if any layer in this page is a local SWA layer (`!is_global`).
    pub fn has_local_layers(&self) -> bool {
        self.layers.iter().any(|l| !l.is_global)
    }

    /// Total byte size if all K (and V for non-MLA) tensors are materialized in FP32.
    pub fn decoded_f32_bytes(&self) -> Result<usize> {
        let plane_bytes = if self.scope.is_k_only_mla() {
            4usize
        } else {
            8usize
        };
        let mut total = 0usize;
        for l in &self.layers {
            let n_el = (self.n_tokens as usize)
                .checked_mul(self.n_kv_heads as usize)
                .and_then(|v| v.checked_mul(l.head_dim as usize))
                .ok_or_else(|| Error::Validation("MKKV element count overflow".into()))?;
            let layer_bytes = n_el
                .checked_mul(plane_bytes)
                .ok_or_else(|| Error::Validation("MKKV FP32 byte size overflow".into()))?;
            total = total
                .checked_add(layer_bytes)
                .ok_or_else(|| Error::Validation("MKKV total FP32 byte size overflow".into()))?;
        }
        Ok(total)
    }
}

/// Decoded `(layers_k_f32, layers_v_f32)` FP32 tensor pair.
pub type DecodedMkkvPage = (Vec<Vec<f32>>, Vec<Vec<f32>>);

/// Validate `(scope, quant, head_dim)` compatibility for FWHT and standard v2 layer quants.
fn validate_layer_quant_scope_and_head_dim(
    scope: MongrelKvScope,
    quant: KvQuantKind,
    head_dim: u16,
) -> Result<()> {
    let is_mla = scope.is_k_only_mla();
    match quant {
        KvQuantKind::Bf16 | KvQuantKind::Int8Group32 | KvQuantKind::Int4Group32 => Ok(()),
        KvQuantKind::KInt8VInt4Group32Fwht | KvQuantKind::KInt4VInt4Group32Fwht => {
            if is_mla {
                return Err(Error::Validation(format!(
                    "MKKV quant '{}' is forbidden on K-only scope 'generic_mla'",
                    quant.as_str()
                )));
            }
            if head_dim < 32 || !head_dim.is_power_of_two() {
                return Err(Error::Validation(format!(
                    "MKKV '{}' head_dim ({head_dim}) must be a power of 2 >= 32",
                    quant.as_str()
                )));
            }
            Ok(())
        }
        KvQuantKind::MlaInt4Group32Fwht => {
            if !is_mla {
                return Err(Error::Validation(format!(
                    "MKKV quant '{}' is restricted to scope 'generic_mla' (got '{}')",
                    quant.as_str(),
                    scope.as_str()
                )));
            }
            if head_dim < 32 || !head_dim.is_power_of_two() {
                return Err(Error::Validation(format!(
                    "MKKV '{}' head_dim ({head_dim}) must be a power of 2 >= 32",
                    quant.as_str()
                )));
            }
            Ok(())
        }
        KvQuantKind::MlaInt4Group32FwhtB512 => {
            if !is_mla {
                return Err(Error::Validation(format!(
                    "MKKV quant '{}' is restricted to scope 'generic_mla' (got '{}')",
                    quant.as_str(),
                    scope.as_str()
                )));
            }
            if (head_dim as usize) != MLA_B512_HEAD_DIM {
                return Err(Error::Validation(format!(
                    "MKKV '{}' requires head_dim={MLA_B512_HEAD_DIM} (got {head_dim})",
                    quant.as_str()
                )));
            }
            Ok(())
        }
    }
}

/// Normative IEEE-754 binary64 `1 / sqrt(d)` constants for all 11 permitted power-of-2
/// FWHT dimensions (`32..=32768`, `spec/MKKV-v2.md` §5.4). Using exact bit patterns removes
/// platform libm `sqrt()` rounding variance across Rust, Python, and C11.
#[inline]
const fn fwht_inv_sqrt_f64(d: usize) -> Option<f64> {
    let bits: u64 = match d {
        32 => 0x3fc6_a09e_667f_3bcc,
        64 => 0x3fc0_0000_0000_0000,
        128 => 0x3fb6_a09e_667f_3bcc,
        256 => 0x3fb0_0000_0000_0000,
        512 => 0x3fa6_a09e_667f_3bcc,
        1024 => 0x3fa0_0000_0000_0000,
        2048 => 0x3f96_a09e_667f_3bcc,
        4096 => 0x3f90_0000_0000_0000,
        8192 => 0x3f86_a09e_667f_3bcc,
        16384 => 0x3f80_0000_0000_0000,
        32768 => 0x3f76_a09e_667f_3bcc,
        _ => return None,
    };
    Some(f64::from_bits(bits))
}

/// Canonical orthonormal Sylvester FWHT on one FP64 row (`d` must be a power of 2 in `32..=32768`).
#[inline]
fn fwht_row_f64(buf: &mut [f64], d: usize, inv_sqrt: f64) {
    let mut h = 1usize;
    while h < d {
        let step = h * 2;
        let mut base = 0usize;
        while base < d {
            for j in 0..h {
                let a = buf[base + j];
                let b = buf[base + j + h];
                buf[base + j] = a + b;
                buf[base + j + h] = a - b;
            }
            base += step;
        }
        h = step;
    }
    for v in buf.iter_mut() {
        *v *= inv_sqrt;
    }
}

/// In-place canonical orthonormal self-inverse Sylvester FWHT across rows of width `head_dim`.
///
/// Requires `head_dim` to be a power of 2 in `32..=32768` and `values.len() % head_dim == 0`.
/// Accumulates butterflies and canonical binary64 `1 / sqrt(head_dim)` scaling in IEEE-754 FP64,
/// validating finiteness and `|y| <= f32::MAX` atomically before mutating `values` on overflow risk.
pub fn fwht_f32_rows_in_place(values: &mut [f32], head_dim: usize) -> Result<()> {
    let Some(inv_sqrt) = fwht_inv_sqrt_f64(head_dim) else {
        return Err(Error::Validation(format!(
            "FWHT head_dim ({head_dim}) must be a power of 2 in 32..=32768"
        )));
    };
    if !values.len().is_multiple_of(head_dim) {
        return Err(Error::Validation(format!(
            "FWHT slice length ({}) must be a multiple of head_dim ({head_dim})",
            values.len()
        )));
    }
    let mut max_abs = 0.0f64;
    for &x in values.iter() {
        if !x.is_finite() {
            return Err(Error::Validation(
                "FWHT input contains non-finite value".into(),
            ));
        }
        let ax = (x as f64).abs();
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if values.is_empty() {
        return Ok(());
    }
    let f32_max = f32::MAX as f64;
    // Exact bound: |y_i| <= sqrt(d) * max_abs. Across log2(d) <= 15 FP64 butterfly stages
    // plus one scale, rounding amplification is O(d * 2^-53) <= 4e-12 for d <= 32768;
    // dividing the exact threshold (f32::MAX * inv_sqrt) by 1.001 leaves >8 orders of
    // magnitude margin before skipping the dry-run overflow preflight.
    let safe_threshold = f32_max * (inv_sqrt / 1.001);
    let mut buf = vec![0.0f64; head_dim];
    if max_abs >= safe_threshold {
        for row in values.chunks_exact(head_dim) {
            for (dst, &src) in buf.iter_mut().zip(row.iter()) {
                *dst = src as f64;
            }
            fwht_row_f64(&mut buf, head_dim, inv_sqrt);
            for &y in &buf {
                if !y.is_finite() || y.abs() > f32_max {
                    return Err(Error::Validation(
                        "FWHT output overflowed IEEE-754 FP32".into(),
                    ));
                }
            }
        }
    }
    for row in values.chunks_exact_mut(head_dim) {
        for (dst, &src) in buf.iter_mut().zip(row.iter()) {
            *dst = src as f64;
        }
        fwht_row_f64(&mut buf, head_dim, inv_sqrt);
        for (dst, &y) in row.iter_mut().zip(buf.iter()) {
            if !y.is_finite() || y.abs() > f32_max {
                return Err(Error::Validation(
                    "FWHT output overflowed IEEE-754 FP32".into(),
                ));
            }
            *dst = y as f32;
        }
    }
    Ok(())
}

/// Out-of-place canonical orthonormal self-inverse Sylvester FWHT across rows of width `head_dim`.
pub fn fwht_f32_rows(input: &[f32], head_dim: usize) -> Result<Vec<f32>> {
    let mut out = input.to_vec();
    fwht_f32_rows_in_place(&mut out, head_dim)?;
    Ok(out)
}

/// In-place RoPE-safe block-diagonal FWHT `H_512 (+) I_64` across rows of width `576`.
///
/// Transforms `[0..512)` with canonical orthonormal `H_512` and preserves `[512..576)`
/// bit-for-bit unchanged (failing closed atomically on non-finite input or FP32 overflow).
pub fn block_fwht_512_f32_rows_in_place(values: &mut [f32]) -> Result<()> {
    if !values.len().is_multiple_of(MLA_B512_HEAD_DIM) {
        return Err(Error::Validation(format!(
            "Block-512 FWHT slice length ({}) must be a multiple of {MLA_B512_HEAD_DIM}",
            values.len()
        )));
    }
    let mut max_rot_abs = 0.0f64;
    for row in values.chunks_exact(MLA_B512_HEAD_DIM) {
        for (idx, &x) in row.iter().enumerate() {
            if !x.is_finite() {
                return Err(Error::Validation(
                    "Block-512 FWHT input contains non-finite value".into(),
                ));
            }
            if idx < MLA_B512_ROT_DIM {
                let ax = (x as f64).abs();
                if ax > max_rot_abs {
                    max_rot_abs = ax;
                }
            }
        }
    }
    if values.is_empty() {
        return Ok(());
    }
    let inv_sqrt = f64::from_bits(0x3fa6_a09e_667f_3bcc); // canonical 1 / sqrt(512)
    let f32_max = f32::MAX as f64;
    // Conservative safety factor (1.001) on exact bound f32::MAX / sqrt(512); FP64
    // rounding across 9 butterfly stages is <= 512 * 2^-53 < 1e-13.
    let safe_threshold = f32_max * (inv_sqrt / 1.001);
    let mut buf = [0.0f64; MLA_B512_ROT_DIM];
    if max_rot_abs >= safe_threshold {
        for row in values.chunks_exact(MLA_B512_HEAD_DIM) {
            for (dst, &src) in buf.iter_mut().zip(row[..MLA_B512_ROT_DIM].iter()) {
                *dst = src as f64;
            }
            fwht_row_f64(&mut buf, MLA_B512_ROT_DIM, inv_sqrt);
            for &y in &buf {
                if !y.is_finite() || y.abs() > f32_max {
                    return Err(Error::Validation(
                        "Block-512 FWHT output overflowed IEEE-754 FP32".into(),
                    ));
                }
            }
        }
    }
    for row in values.chunks_exact_mut(MLA_B512_HEAD_DIM) {
        for (dst, &src) in buf.iter_mut().zip(row[..MLA_B512_ROT_DIM].iter()) {
            *dst = src as f64;
        }
        fwht_row_f64(&mut buf, MLA_B512_ROT_DIM, inv_sqrt);
        for (dst, &y) in row[..MLA_B512_ROT_DIM].iter_mut().zip(buf.iter()) {
            if !y.is_finite() || y.abs() > f32_max {
                return Err(Error::Validation(
                    "Block-512 FWHT output overflowed IEEE-754 FP32".into(),
                ));
            }
            *dst = y as f32;
        }
    }
    Ok(())
}

/// Out-of-place RoPE-safe block-diagonal FWHT `H_512 (+) I_64` across rows of width `576`.
pub fn block_fwht_512_f32_rows(input: &[f32]) -> Result<Vec<f32>> {
    let mut out = input.to_vec();
    block_fwht_512_f32_rows_in_place(&mut out)?;
    Ok(out)
}

/// Exact `(data_len, scales_len)` expected for one single-plane K (or V) tensor
/// (`Bf16`, `Int8Group32`, or `Int4Group32`). For composite/FWHT v2 layer quants, use
/// [`expected_layer_kv_lengths`].
pub fn expected_layer_lengths(
    quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
    head_dim: u16,
) -> Result<(usize, usize)> {
    if n_tokens == 0 {
        return Err(Error::Validation("MKKV n_tokens must be >= 1".into()));
    }
    if n_kv_heads == 0 || head_dim == 0 {
        return Err(Error::Validation(
            "MKKV n_kv_heads and head_dim must be >= 1".into(),
        ));
    }
    let n_el = (n_tokens as usize)
        .checked_mul(n_kv_heads as usize)
        .and_then(|v| v.checked_mul(head_dim as usize))
        .ok_or_else(|| Error::Validation("MKKV element count overflow".into()))?;
    match quant {
        KvQuantKind::Bf16 => {
            let data_len = n_el
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV BF16 byte size overflow".into()))?;
            Ok((data_len, 0))
        }
        KvQuantKind::Int8Group32 => {
            if !head_dim.is_multiple_of(32) {
                return Err(Error::Validation(format!(
                    "MKKV int8_g32 head_dim ({head_dim}) must be a multiple of 32"
                )));
            }
            let scales_len = (n_el / 32)
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV int8_g32 scales size overflow".into()))?;
            Ok((n_el, scales_len))
        }
        KvQuantKind::Int4Group32 => {
            if !head_dim.is_multiple_of(32) {
                return Err(Error::Validation(format!(
                    "MKKV int4_g32 head_dim ({head_dim}) must be a multiple of 32"
                )));
            }
            if !n_el.is_multiple_of(2) {
                return Err(Error::Validation(
                    "MKKV int4_g32 element count must be even".into(),
                ));
            }
            let scales_len = (n_el / 32)
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV int4_g32 scales size overflow".into()))?;
            Ok((n_el / 2, scales_len))
        }
        KvQuantKind::KInt8VInt4Group32Fwht
        | KvQuantKind::KInt4VInt4Group32Fwht
        | KvQuantKind::MlaInt4Group32Fwht
        | KvQuantKind::MlaInt4Group32FwhtB512 => Err(Error::Validation(format!(
            "MKKV quant '{}' requires scope-aware expected_layer_kv_lengths",
            quant.as_str()
        ))),
    }
}

/// Exact `(k_data_len, v_data_len, k_scales_len, v_scales_len)` expected for one layer,
/// validating scope and `head_dim` constraints for all v1 and v2 (including FWHT) quants.
pub fn expected_layer_kv_lengths(
    scope: MongrelKvScope,
    quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
    head_dim: u16,
) -> Result<(usize, usize, usize, usize)> {
    validate_layer_quant_scope_and_head_dim(scope, quant, head_dim)?;
    let (k_dlen, k_slen) =
        expected_layer_lengths(quant.k_storage_quant(), n_tokens, n_kv_heads, head_dim)?;
    if scope.is_k_only_mla() {
        return Ok((k_dlen, 0, k_slen, 0));
    }
    let v_q = quant.v_storage_quant().ok_or_else(|| {
        Error::Validation(format!("MKKV quant '{}' has no V plane", quant.as_str()))
    })?;
    let (v_dlen, v_slen) = expected_layer_lengths(v_q, n_tokens, n_kv_heads, head_dim)?;
    Ok((k_dlen, v_dlen, k_slen, v_slen))
}

/// Quantized `(k_data, v_data, k_scales_f16, v_scales_f16)` wire payload bytes for one MKKV layer.
pub type QuantizedMkkvLayerBytes = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);

/// Quantize one layer's contiguous FP32 `(K, Option<V>)` tensors into canonical
/// `(k_data, v_data, k_scales_f16, v_scales_f16)` bytes, applying FWHT when dictated by `quant`.
pub fn quantize_mkkv_layer_kv(
    k: &[f32],
    v: Option<&[f32]>,
    scope: MongrelKvScope,
    quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
    head_dim: u16,
) -> Result<QuantizedMkkvLayerBytes> {
    if n_tokens == 0 || n_kv_heads == 0 || head_dim == 0 {
        return Err(Error::Validation(
            "MKKV n_tokens, n_kv_heads, and head_dim must be >= 1".into(),
        ));
    }
    validate_layer_quant_scope_and_head_dim(scope, quant, head_dim)?;
    let n_el = (n_tokens as usize)
        .checked_mul(n_kv_heads as usize)
        .and_then(|x| x.checked_mul(head_dim as usize))
        .ok_or_else(|| Error::Validation("MKKV element count overflow".into()))?;
    if k.len() != n_el {
        return Err(Error::Validation(format!(
            "MKKV K length ({}) != expected {n_el}",
            k.len()
        )));
    }
    let is_mla = scope.is_k_only_mla();
    if is_mla {
        if v.is_some() {
            return Err(Error::Validation(
                "MKKV generic_mla requires v=None (K-only MLA)".into(),
            ));
        }
    } else {
        let Some(v_sl) = v else {
            return Err(Error::Validation(format!(
                "MKKV scope '{}' requires non-None V slice",
                scope.as_str()
            )));
        };
        if v_sl.len() != n_el {
            return Err(Error::Validation(format!(
                "MKKV V length ({}) != expected {n_el}",
                v_sl.len()
            )));
        }
    }

    let (k_data, k_scales) = match quant {
        KvQuantKind::MlaInt4Group32Fwht => {
            let rot = fwht_f32_rows(k, head_dim as usize)?;
            quantize_mkkv_tensor(&rot, KvQuantKind::Int4Group32)?
        }
        KvQuantKind::MlaInt4Group32FwhtB512 => {
            let rot = block_fwht_512_f32_rows(k)?;
            quantize_mkkv_tensor(&rot, KvQuantKind::Int4Group32)?
        }
        _ => quantize_mkkv_tensor(k, quant.k_storage_quant())?,
    };

    if is_mla {
        return Ok((k_data, Vec::new(), k_scales, Vec::new()));
    }
    let v_sl = v.ok_or_else(|| Error::Validation("MKKV V slice missing".into()))?;
    let v_q = quant
        .v_storage_quant()
        .ok_or_else(|| Error::Validation("MKKV quant has no V plane".into()))?;
    let (v_data, v_scales) = match quant {
        KvQuantKind::KInt8VInt4Group32Fwht | KvQuantKind::KInt4VInt4Group32Fwht => {
            let rot = fwht_f32_rows(v_sl, head_dim as usize)?;
            quantize_mkkv_tensor(&rot, KvQuantKind::Int4Group32)?
        }
        _ => quantize_mkkv_tensor(v_sl, v_q)?,
    };
    Ok((k_data, v_data, k_scales, v_scales))
}

fn validate_tensor_numeric(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    label: &str,
) -> Result<()> {
    match quant {
        KvQuantKind::Bf16 => {
            for chunk in data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if bf16_is_non_finite(bits) {
                    return Err(Error::Validation(format!(
                        "{label} contains non-finite BF16 value (0x{bits:04x})"
                    )));
                }
            }
        }
        KvQuantKind::Int8Group32 => {
            for (grp, sb) in data.chunks_exact(32).zip(scales_f16.chunks_exact(2)) {
                let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
                if (s_bits & 0x8000) != 0 {
                    return Err(Error::Validation(format!(
                        "{label} int8_g32 contains negative FP16 scale (0x{s_bits:04x})"
                    )));
                }
                if f16_is_non_finite(s_bits) {
                    return Err(Error::Validation(format!(
                        "{label} int8_g32 contains non-finite FP16 scale (0x{s_bits:04x})"
                    )));
                }
                for &raw_q in grp {
                    let q = raw_q as i8;
                    if q == i8::MIN {
                        return Err(Error::Validation(format!(
                            "{label} int8_g32 contains non-canonical quantized value -128"
                        )));
                    }
                    if s_bits == 0 && q != 0 {
                        return Err(Error::Validation(format!(
                            "{label} int8_g32 has zero scale with non-zero quantized element {q}"
                        )));
                    }
                }
            }
        }
        KvQuantKind::Int4Group32 => {
            for chunk in scales_f16.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if f16_is_non_finite(bits) {
                    return Err(Error::Validation(format!(
                        "{label} contains non-finite FP16 scale (0x{bits:04x})"
                    )));
                }
            }
        }
        KvQuantKind::KInt8VInt4Group32Fwht
        | KvQuantKind::KInt4VInt4Group32Fwht
        | KvQuantKind::MlaInt4Group32Fwht
        | KvQuantKind::MlaInt4Group32FwhtB512 => {
            return Err(Error::Validation(format!(
                "{label} composite/FWHT quant '{}' must be validated via per-plane storage quant",
                quant.as_str()
            )));
        }
    }
    Ok(())
}

fn validate_mkkv_page_with_max_decoded(
    page: &MkkvPage,
    strict_bolt_geometry: bool,
    max_decoded_bytes: usize,
) -> Result<()> {
    let geom = BoltKvGeometry::bolt_e4b();
    let is_mla = page.scope.is_k_only_mla();
    let is_generic_global = page.scope.is_dynamic_layer_set();
    if is_generic_global && strict_bolt_geometry {
        return Err(Error::Validation(format!(
            "MKKV scope '{}' (scope_id={}) is rejected under strict_bolt_geometry=true",
            page.scope.as_str(),
            page.scope.to_wire_id()
        )));
    }
    if page.n_tokens == 0 {
        return Err(Error::Validation("MKKV n_tokens must be >= 1".into()));
    }
    if page.n_kv_heads == 0 {
        return Err(Error::Validation("MKKV n_kv_heads must be >= 1".into()));
    }
    if strict_bolt_geometry
        && (page.n_kv_heads as usize != geom.local_nkv
            || page.n_kv_heads as usize != geom.global_nkv)
    {
        return Err(Error::Validation(format!(
            "MKKV n_kv_heads ({}) does not match Bolt E4B ({})",
            page.n_kv_heads, geom.local_nkv
        )));
    }
    if page.is_mixed_v2 {
        if page.group_size != 0 {
            return Err(Error::Validation(format!(
                "MKKV v2 header group_size ({}) must be 0",
                page.group_size
            )));
        }
    } else {
        if !page.quant.is_v1_supported() {
            return Err(Error::Validation(format!(
                "MKKV v1 does not support v2-only FWHT quant '{}'",
                page.quant.as_str()
            )));
        }
        let expected_gs = page.quant.group_size();
        if page.group_size != expected_gs {
            return Err(Error::Validation(format!(
                "MKKV group_size ({}) does not match {} (expected {expected_gs})",
                page.group_size,
                page.quant.as_str()
            )));
        }
    }

    let expected_layers = page.scope.layer_ids();
    if is_generic_global {
        if page.layers.is_empty() || page.layers.len() > MKKV_MAX_GENERIC_LAYERS {
            return Err(Error::Validation(format!(
                "MKKV generic_global layer count ({}) must be in 1..={MKKV_MAX_GENERIC_LAYERS}",
                page.layers.len()
            )));
        }
    } else if page.layers.len() != expected_layers.len() {
        return Err(Error::Validation(format!(
            "MKKV layer count ({}) does not match scope {} ({})",
            page.layers.len(),
            page.scope.as_str(),
            expected_layers.len()
        )));
    }

    let decoded_bytes = page.decoded_f32_bytes()?;
    if decoded_bytes > max_decoded_bytes {
        return Err(Error::Validation(format!(
            "MKKV expanded FP32 size {decoded_bytes} bytes exceeds limit {max_decoded_bytes} ({})",
            format_decoded_ceiling_hint(decoded_bytes)
        )));
    }

    let mut seen = BTreeSet::new();
    let mut prev_id: Option<u16> = None;
    for (idx, layer) in page.layers.iter().enumerate() {
        let lid = layer.layer_id;
        if is_generic_global {
            if let Some(prev) = prev_id {
                if lid <= prev {
                    return Err(Error::Validation(format!(
                        "MKKV generic_global layer[{idx}] id ({lid}) must be strictly greater than previous ({prev})"
                    )));
                }
            }
            prev_id = Some(lid);
        } else {
            let exp_id = expected_layers[idx];
            if lid != exp_id {
                return Err(Error::Validation(format!(
                    "MKKV layer[{idx}] id ({lid}) does not match expected {exp_id} for scope {}",
                    page.scope.as_str()
                )));
            }
        }
        if !seen.insert(lid) {
            return Err(Error::Validation(format!("MKKV duplicate layer_id {lid}")));
        }
        let eff_quant = if page.is_mixed_v2 {
            layer.quant.ok_or_else(|| {
                Error::Validation(format!(
                    "MKKV v2 layer {lid} missing explicit per-layer quant"
                ))
            })?
        } else {
            if let Some(lq) = layer.quant {
                if lq != page.quant {
                    return Err(Error::Validation(format!(
                        "MKKV v1 layer {lid} quant {} conflicts with page quant {}",
                        lq.as_str(),
                        page.quant.as_str()
                    )));
                }
            }
            page.quant
        };

        let exp_global = if is_generic_global {
            true
        } else {
            MongrelKvScope::is_global_layer(lid)
        };
        if layer.is_global != exp_global {
            return Err(Error::Validation(format!(
                "MKKV layer {lid} is_global={} does not match expected {exp_global}",
                layer.is_global
            )));
        }
        if strict_bolt_geometry {
            let exp_head_dim = if exp_global {
                geom.global_head_dim
            } else {
                geom.local_head_dim
            } as u16;
            if layer.head_dim != exp_head_dim {
                return Err(Error::Validation(format!(
                    "MKKV layer {lid} head_dim ({}) does not match expected {exp_head_dim}",
                    layer.head_dim
                )));
            }
        }

        let (exp_k_data_len, exp_v_data_len, exp_k_scales_len, exp_v_scales_len) =
            expected_layer_kv_lengths(
                page.scope,
                eff_quant,
                page.n_tokens,
                page.n_kv_heads,
                layer.head_dim,
            )?;
        if layer.k_data.len() != exp_k_data_len || layer.v_data.len() != exp_v_data_len {
            return Err(Error::Validation(format!(
                "MKKV layer {lid} k/v byte length ({}/{}) != expected {exp_k_data_len}/{exp_v_data_len}",
                layer.k_data.len(),
                layer.v_data.len()
            )));
        }
        if layer.k_scales_f16.len() != exp_k_scales_len
            || layer.v_scales_f16.len() != exp_v_scales_len
        {
            return Err(Error::Validation(format!(
                "MKKV layer {lid} k/v scale byte length ({}/{}) != expected {exp_k_scales_len}/{exp_v_scales_len}",
                layer.k_scales_f16.len(),
                layer.v_scales_f16.len()
            )));
        }
        validate_tensor_numeric(
            &layer.k_data,
            &layer.k_scales_f16,
            eff_quant.k_storage_quant(),
            &format!("MKKV layer {lid} K"),
        )?;
        if !is_mla {
            let v_q = eff_quant.v_storage_quant().ok_or_else(|| {
                Error::Validation(format!(
                    "MKKV layer {lid} quant '{}' has no V plane",
                    eff_quant.as_str()
                ))
            })?;
            validate_tensor_numeric(
                &layer.v_data,
                &layer.v_scales_f16,
                v_q,
                &format!("MKKV layer {lid} V"),
            )?;
        }
    }
    Ok(())
}

/// Pack a contiguous FP32 tensor into canonical `MKKV` `(data, scales_f16)` bytes.
///
/// Rejects any non-finite FP32 input or FP16 scale overflow.
pub fn quantize_mkkv_tensor(values: &[f32], quant: KvQuantKind) -> Result<(Vec<u8>, Vec<u8>)> {
    match quant {
        KvQuantKind::Bf16 => {
            let cap = values
                .len()
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV bf16 byte length overflow".into()))?;
            let mut data = Vec::with_capacity(cap);
            for &v in values {
                if !v.is_finite() {
                    return Err(Error::Validation(
                        "MKKV quantization input contains non-finite value".into(),
                    ));
                }
                let bits = f32_to_bf16(v);
                if bf16_is_non_finite(bits) {
                    return Err(Error::Validation(format!(
                        "MKKV BF16 quantization overflowed to non-finite (value={v})"
                    )));
                }
                data.extend_from_slice(&bits.to_le_bytes());
            }
            Ok((data, Vec::new()))
        }
        KvQuantKind::Int8Group32 | KvQuantKind::Int4Group32 => {
            if !values.len().is_multiple_of(32) {
                return Err(Error::Validation(format!(
                    "MKKV {} element count {} must be divisible by group_size=32",
                    quant.as_str(),
                    values.len()
                )));
            }
            let qmax = if quant == KvQuantKind::Int8Group32 {
                127.0f32
            } else {
                7.0f32
            };
            let n_groups = values.len() / 32;
            let data_cap = if quant == KvQuantKind::Int8Group32 {
                values.len()
            } else {
                values.len() / 2
            };
            let mut data = Vec::with_capacity(data_cap);
            let mut scales = Vec::with_capacity(n_groups * 2);
            for grp in values.chunks_exact(32) {
                let mut amax = 0.0f32;
                for &x in grp {
                    if !x.is_finite() {
                        return Err(Error::Validation(
                            "MKKV quantization input contains non-finite value".into(),
                        ));
                    }
                    amax = amax.max(x.abs());
                }
                let raw_scale = if amax > 0.0 { amax / qmax } else { 1.0 };
                let mut s_bits = f32_to_f16(raw_scale);
                let mut s_eff_raw = f16_to_f32(s_bits);
                if !s_eff_raw.is_finite() {
                    return Err(Error::Validation(format!(
                        "MKKV quantization scale overflowed FP16 (amax={amax})"
                    )));
                }
                if amax > 0.0 && s_eff_raw == 0.0 {
                    // Clamp underflowing scale to smallest positive FP16 subnormal (2^-24)
                    // so valid encoding never emits (s_bits == 0, q != 0).
                    s_bits = 0x0001;
                    s_eff_raw = f16_to_f32(s_bits);
                }
                scales.extend_from_slice(&s_bits.to_le_bytes());
                let s_eff = if s_eff_raw > 0.0 { s_eff_raw } else { 1.0 };
                if quant == KvQuantKind::Int8Group32 {
                    for &x in grp {
                        let q = crate::hybrid::round_ties_even_clamped_i8(x / s_eff, -127, 127);
                        data.push(q as u8);
                    }
                } else {
                    for pair in grp.chunks_exact(2) {
                        let q0 = crate::hybrid::round_ties_even_clamped_i8(pair[0] / s_eff, -8, 7);
                        let q1 = crate::hybrid::round_ties_even_clamped_i8(pair[1] / s_eff, -8, 7);
                        let packed = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
                        data.push(packed);
                    }
                }
            }
            Ok((data, scales))
        }
        KvQuantKind::KInt8VInt4Group32Fwht
        | KvQuantKind::KInt4VInt4Group32Fwht
        | KvQuantKind::MlaInt4Group32Fwht
        | KvQuantKind::MlaInt4Group32FwhtB512 => Err(Error::Validation(format!(
            "MKKV quant '{}' is a composite/FWHT layer quant; use quantize_mkkv_layer_kv",
            quant.as_str()
        ))),
    }
}

/// Largest IEEE-754 binary16 scale (`0x6FFF = 8188.0`) whose product with the minimum
/// canonical signed `int4_g32` code (`-8`) stays finite in binary16 (`8 * 8188 = 65504 = FP16_MAX`;
/// the next representable binary16 `8192.0` yields `-65536.0 -> -Inf`).
const INT4_FP16_MAX_SAFE_SCALE: f32 = 8188.0;

/// Branchless zero-borrow SWAR (`u32 ^ 0x8888_8888`) dequantization of one 32-element
/// `int4_g32` group (16 packed bytes = 4 × 32-bit words, 8 nibbles per word).
///
/// Formally proved equivalent to canonical signed two's-complement nibble unpacking in
/// `proofs/lean4/MongrelKV/Int4Bijection.lean` and `ZeroBorrowDP4A.lean`.
/// Since `scale` is finite binary16 (`|scale| <= 65504.0`) and `q in [-8, 7]`, every product
/// satisfies `|q * scale| <= 524032.0` and is guaranteed finite in binary32 and BF16.
#[inline]
fn dequant_int4_group32_swar_f32(grp: &[u8], scale: f32, dst: &mut [f32]) {
    let (Some(grp), Some(dst)) = (grp.first_chunk::<16>(), dst.first_chunk_mut::<32>()) else {
        return;
    };
    for k in 0..4 {
        let base = k * 4;
        let u = u32::from_le_bytes([grp[base], grp[base + 1], grp[base + 2], grp[base + 3]])
            ^ 0x8888_8888u32;
        let o = k * 8;
        dst[o] = (((u & 0x0F) as i32) - 8) as f32 * scale;
        dst[o + 1] = ((((u >> 4) & 0x0F) as i32) - 8) as f32 * scale;
        dst[o + 2] = ((((u >> 8) & 0x0F) as i32) - 8) as f32 * scale;
        dst[o + 3] = ((((u >> 12) & 0x0F) as i32) - 8) as f32 * scale;
        dst[o + 4] = ((((u >> 16) & 0x0F) as i32) - 8) as f32 * scale;
        dst[o + 5] = ((((u >> 20) & 0x0F) as i32) - 8) as f32 * scale;
        dst[o + 6] = ((((u >> 24) & 0x0F) as i32) - 8) as f32 * scale;
        dst[o + 7] = (((u >> 28) as i32) - 8) as f32 * scale;
    }
}

/// Branchless zero-borrow SWAR (`u32 ^ 0x8888_8888`) unpack of arbitrary-length packed
/// canonical two's-complement `int4` nibbles into signed `i8` values in `[-8, 7]`.
///
/// Supports any `n_elements` (including `0` and odd tail lengths) and accepts either tightly
/// packed (`(n_elements + 1) / 2` bytes) or group-32-padded input slices.
pub fn unpack_int4_swar_to_i8(data: &[u8], n_elements: usize) -> Result<Vec<i8>> {
    let min_bytes = (n_elements / 2) + (n_elements & 1);
    let data_len = data.len();
    if data_len < min_bytes {
        return Err(Error::Validation(format!(
            "int4 packed buffer too short ({data_len} bytes, need at least {min_bytes} for {n_elements} elements)"
        )));
    }
    let mut out = vec![0i8; n_elements];
    let n_words = n_elements / 8;
    for i in 0..n_words {
        let base = i * 4;
        let u = u32::from_le_bytes([data[base], data[base + 1], data[base + 2], data[base + 3]])
            ^ 0x8888_8888u32;
        let o = i * 8;
        out[o] = ((u & 0x0F) as i8) - 8;
        out[o + 1] = (((u >> 4) & 0x0F) as i8) - 8;
        out[o + 2] = (((u >> 8) & 0x0F) as i8) - 8;
        out[o + 3] = (((u >> 12) & 0x0F) as i8) - 8;
        out[o + 4] = (((u >> 16) & 0x0F) as i8) - 8;
        out[o + 5] = (((u >> 20) & 0x0F) as i8) - 8;
        out[o + 6] = (((u >> 24) & 0x0F) as i8) - 8;
        out[o + 7] = ((u >> 28) as i8) - 8;
    }
    let full_bytes = n_elements / 2;
    for i in (n_words * 4)..full_bytes {
        let u = data[i] ^ 0x88u8;
        out[i * 2] = ((u & 0x0F) as i8) - 8;
        out[i * 2 + 1] = ((u >> 4) as i8) - 8;
    }
    if (n_elements & 1) != 0 {
        let u = data[full_bytes] ^ 0x88u8;
        out[n_elements - 1] = ((u & 0x0F) as i8) - 8;
    }
    Ok(out)
}

/// Branchless zero-borrow SWAR (`u32 ^ 0x8888_8888`) dequantization of an arbitrary-length
/// group-32 `int4` tensor (`num_groups = (n_elements + 31) / 32`, supporting non-multiples of 32
/// and odd tail lengths matching `proofs/lean4/MongrelKV/Group32Layout.lean`).
pub fn dequantize_int4_g32_swar_to_f32(
    data: &[u8],
    scales_f16: &[u8],
    n_elements: usize,
) -> Result<Vec<f32>> {
    // full_groups <= usize::MAX / 32, so num_groups * 16 cannot overflow usize.
    let full_groups = n_elements / 32;
    let rem = n_elements % 32;
    let num_groups = full_groups + usize::from(rem != 0);
    let exp_data = num_groups * 16;
    let exp_scales = num_groups * 2;
    let data_len = data.len();
    let scales_len = scales_f16.len();
    if data_len != exp_data || scales_len != exp_scales {
        return Err(Error::Validation(format!(
            "int4_g32 buffer length mismatch (data={data_len}, scales={scales_len}, expected {exp_data}/{exp_scales})"
        )));
    }
    let mut out = vec![0.0f32; n_elements];
    for ((grp, sb), dst) in data[..full_groups * 16]
        .chunks_exact(16)
        .zip(scales_f16[..full_groups * 2].chunks_exact(2))
        .zip(out[..full_groups * 32].chunks_exact_mut(32))
    {
        let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
        if f16_is_non_finite(s_bits) {
            return Err(Error::Validation(format!(
                "MKKV int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
            )));
        }
        let scale = f16_to_f32(s_bits);
        dequant_int4_group32_swar_f32(grp, scale, dst);
    }
    if rem != 0 {
        let sb = &scales_f16[full_groups * 2..full_groups * 2 + 2];
        let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
        if f16_is_non_finite(s_bits) {
            return Err(Error::Validation(format!(
                "MKKV int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
            )));
        }
        let scale = f16_to_f32(s_bits);
        let mut tail = [0.0f32; 32];
        dequant_int4_group32_swar_f32(
            &data[full_groups * 16..full_groups * 16 + 16],
            scale,
            &mut tail,
        );
        out[full_groups * 32..].copy_from_slice(&tail[..rem]);
    }
    Ok(out)
}

/// Validated even/odd-deinterleaved `i8` query vector and paired `8 * sum(q_g)` correction
/// offsets for zero-borrow `int4_g32` dot products.
///
/// Private fields enforce by construction that `q_gsum8[g] == 8 * sum_{j=0..31} q_i8[g*32 + j]`,
/// matching the precondition of `MongrelKV.DP4A.bitvec32_group32_dp4a_exact`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedInt4G32Query {
    q_evod: Vec<i8>,
    q_gsum8: Vec<i32>,
}

impl PreparedInt4G32Query {
    /// Prepare a group-32-aligned `i8` query vector into even/odd layout + `8 * sum(q_g)`.
    pub fn from_i8(q_i8: &[i8]) -> Result<Self> {
        let q_len = q_i8.len();
        if !q_len.is_multiple_of(32) {
            return Err(Error::Validation(format!(
                "int4_g32 query length ({q_len}) must be divisible by 32"
            )));
        }
        let n_groups = q_len / 32;
        let mut q_evod = vec![0i8; q_len];
        let mut q_gsum8 = Vec::with_capacity(n_groups);
        for (src, dst) in q_i8.chunks_exact(32).zip(q_evod.chunks_exact_mut(32)) {
            let mut gsum = 0i32;
            for i in 0..16 {
                let qe = src[i * 2];
                let qo = src[i * 2 + 1];
                dst[i] = qe;
                dst[16 + i] = qo;
                gsum += (qe as i32) + (qo as i32);
            }
            q_gsum8.push(gsum * 8);
        }
        Ok(Self { q_evod, q_gsum8 })
    }

    pub fn n_groups(&self) -> usize {
        self.q_gsum8.len()
    }

    pub fn q_evod(&self) -> &[i8] {
        &self.q_evod
    }

    pub fn q_gsum8(&self) -> &[i32] {
        &self.q_gsum8
    }
}

/// Prepare a group-32-aligned `i8` query vector for zero-borrow `int4_g32` dot products.
pub fn prepare_int4_g32_query_i8(q_i8: &[i8]) -> Result<PreparedInt4G32Query> {
    PreparedInt4G32Query::from_i8(q_i8)
}

#[inline]
fn dot_int4_group32_swar(grp: &[u8], q_evod: &[i8], q_gsum8: i32) -> i32 {
    let (Some(grp), Some(q_evod)) = (grp.first_chunk::<16>(), q_evod.first_chunk::<32>()) else {
        return 0;
    };
    let mut acc = 0i32;
    for j in 0..4 {
        let base = j * 4;
        let u = u32::from_le_bytes([grp[base], grp[base + 1], grp[base + 2], grp[base + 3]])
            ^ 0x8888_8888u32;
        let ev = j * 4;
        let od = 16 + j * 4;
        acc += ((u & 0x0F) as i32) * (q_evod[ev] as i32);
        acc += (((u >> 4) & 0x0F) as i32) * (q_evod[od] as i32);
        acc += (((u >> 8) & 0x0F) as i32) * (q_evod[ev + 1] as i32);
        acc += (((u >> 12) & 0x0F) as i32) * (q_evod[od + 1] as i32);
        acc += (((u >> 16) & 0x0F) as i32) * (q_evod[ev + 2] as i32);
        acc += (((u >> 20) & 0x0F) as i32) * (q_evod[od + 2] as i32);
        acc += (((u >> 24) & 0x0F) as i32) * (q_evod[ev + 3] as i32);
        acc += ((u >> 28) as i32) * (q_evod[od + 3] as i32);
    }
    acc.wrapping_sub(q_gsum8)
}

/// Zero-borrow SWAR (`u32 ^ 0x8888_8888`) exact signed integer dot products for each 32-element
/// `int4_g32` group (`sum_{j=0..31} k_q4[g, j] * q_i8[g, j]`).
pub fn dot_int4_g32_i8_groups(k_data: &[u8], query: &PreparedInt4G32Query) -> Result<Vec<i32>> {
    let n_groups = query.n_groups();
    let exp_k = n_groups * 16;
    let k_len = k_data.len();
    if k_len != exp_k {
        return Err(Error::Validation(format!(
            "int4_g32 dot buffer mismatch (k_data={k_len}, expected {exp_k} for {n_groups} groups)"
        )));
    }
    let mut out = Vec::with_capacity(n_groups);
    for ((grp, qg), &gsum8) in k_data
        .chunks_exact(16)
        .zip(query.q_evod.chunks_exact(32))
        .zip(query.q_gsum8.iter())
    {
        out.push(dot_int4_group32_swar(grp, qg, gsum8));
    }
    Ok(out)
}

/// Zero-borrow SWAR (`u32 ^ 0x8888_8888`) scaled FP32 attention dot product across `int4_g32`
/// groups, failing closed on non-finite scales or output.
pub fn dot_int4_g32_f32(
    k_data: &[u8],
    k_scales_f16: &[u8],
    query: &PreparedInt4G32Query,
    q_scales: &[f32],
) -> Result<f32> {
    let n_groups = query.n_groups();
    let exp_k = n_groups * 16;
    let exp_ks = n_groups * 2;
    if k_data.len() != exp_k || k_scales_f16.len() != exp_ks || q_scales.len() != n_groups {
        return Err(Error::Validation(format!(
            "int4_g32 dot_f32 buffer mismatch for {n_groups} groups"
        )));
    }
    let mut score = 0.0f32;
    for ((((grp, sb), qg), &gsum8), &qs) in k_data
        .chunks_exact(16)
        .zip(k_scales_f16.chunks_exact(2))
        .zip(query.q_evod.chunks_exact(32))
        .zip(query.q_gsum8.iter())
        .zip(q_scales.iter())
    {
        let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
        if f16_is_non_finite(s_bits) || !qs.is_finite() {
            return Err(Error::Validation(
                "int4_g32 dot_f32 contains non-finite scale".into(),
            ));
        }
        let ks = f16_to_f32(s_bits);
        let dot = dot_int4_group32_swar(grp, qg, gsum8);
        score += (dot as f32) * (ks * qs);
    }
    if !score.is_finite() {
        return Err(Error::Validation(
            "int4_g32 dot_f32 accumulated non-finite score".into(),
        ));
    }
    Ok(score)
}

/// Dequantize one packed `MKKV` tensor into finite FP32 values.
pub fn dequantize_mkkv_tensor_to_f32(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    n_elements: usize,
) -> Result<Vec<f32>> {
    match quant {
        KvQuantKind::Bf16 => {
            let exp_bytes = n_elements
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV bf16 size overflow".into()))?;
            if data.len() != exp_bytes || !scales_f16.is_empty() {
                return Err(Error::Validation(format!(
                    "MKKV bf16 buffer length mismatch (data={}, scales={}, expected {exp_bytes}/0)",
                    data.len(),
                    scales_f16.len()
                )));
            }
            let mut out = Vec::with_capacity(n_elements);
            for chunk in data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if bf16_is_non_finite(bits) {
                    return Err(Error::Validation(format!(
                        "MKKV BF16 payload contains non-finite value (0x{bits:04x})"
                    )));
                }
                out.push(bf16_to_f32(bits));
            }
            Ok(out)
        }
        KvQuantKind::Int8Group32 => {
            if !n_elements.is_multiple_of(32) {
                return Err(Error::Validation(
                    "MKKV int8_g32 n_elements must be divisible by 32".into(),
                ));
            }
            let n_groups = n_elements / 32;
            let exp_scales = n_groups
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV int8_g32 scales overflow".into()))?;
            if data.len() != n_elements || scales_f16.len() != exp_scales {
                return Err(Error::Validation(format!(
                    "MKKV int8_g32 buffer length mismatch (data={}, scales={}, expected {n_elements}/{exp_scales})",
                    data.len(),
                    scales_f16.len()
                )));
            }
            let mut out = Vec::with_capacity(n_elements);
            for (grp, sb) in data.chunks_exact(32).zip(scales_f16.chunks_exact(2)) {
                let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
                if (s_bits & 0x8000) != 0 {
                    return Err(Error::Validation(format!(
                        "MKKV int8_g32 scale contains negative FP16 value (0x{s_bits:04x})"
                    )));
                }
                if f16_is_non_finite(s_bits) {
                    return Err(Error::Validation(format!(
                        "MKKV int8_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                    )));
                }
                let scale = f16_to_f32(s_bits);
                for &b in grp {
                    let q = b as i8;
                    if q == i8::MIN {
                        return Err(Error::Validation(
                            "MKKV int8_g32 contains non-canonical quantized value -128".into(),
                        ));
                    }
                    if s_bits == 0 && q != 0 {
                        return Err(Error::Validation(format!(
                            "MKKV int8_g32 has zero scale with non-zero quantized element {q}"
                        )));
                    }
                    let v = (q as f32) * scale;
                    if !v.is_finite() {
                        return Err(Error::Validation(
                            "MKKV int8_g32 dequantized non-finite value".into(),
                        ));
                    }
                    out.push(v);
                }
            }
            Ok(out)
        }
        KvQuantKind::Int4Group32 => {
            if !n_elements.is_multiple_of(32) {
                return Err(Error::Validation(
                    "MKKV int4_g32 n_elements must be divisible by 32".into(),
                ));
            }
            let n_groups = n_elements / 32;
            let exp_scales = n_groups
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV int4_g32 scales overflow".into()))?;
            if data.len() != n_elements / 2 || scales_f16.len() != exp_scales {
                return Err(Error::Validation(format!(
                    "MKKV int4_g32 buffer length mismatch (data={}, scales={}, expected {}/{exp_scales})",
                    data.len(),
                    scales_f16.len(),
                    n_elements / 2
                )));
            }
            let mut out = vec![0.0f32; n_elements];
            for ((grp, sb), dst) in data
                .chunks_exact(16)
                .zip(scales_f16.chunks_exact(2))
                .zip(out.chunks_exact_mut(32))
            {
                let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
                if f16_is_non_finite(s_bits) {
                    return Err(Error::Validation(format!(
                        "MKKV int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                    )));
                }
                let scale = f16_to_f32(s_bits);
                dequant_int4_group32_swar_f32(grp, scale, dst);
            }
            Ok(out)
        }
        KvQuantKind::KInt8VInt4Group32Fwht
        | KvQuantKind::KInt4VInt4Group32Fwht
        | KvQuantKind::MlaInt4Group32Fwht
        | KvQuantKind::MlaInt4Group32FwhtB512 => Err(Error::Validation(format!(
            "MKKV quant '{}' is a composite/FWHT layer quant; use dequantize_mkkv_layer_to_f32",
            quant.as_str()
        ))),
    }
}

/// Encode a uniform-precision `MKKV` v1 page (strict Bolt E4B geometry).
pub fn encode_mkkv_v1(page: &MkkvPage) -> Result<Vec<u8>> {
    encode_mkkv_v1_with_options(page, true)
}

/// Encode a uniform-precision `MKKV` v1 page with optional Bolt E4B geometry enforcement.
pub fn encode_mkkv_v1_with_options(page: &MkkvPage, strict_bolt_geometry: bool) -> Result<Vec<u8>> {
    let max_blob = resolve_max_mkkv_blob_bytes()?;
    let max_decoded = resolve_max_mkkv_decoded_bytes()?;
    encode_mkkv_v1_with_limits(page, strict_bolt_geometry, max_blob, max_decoded)
}

/// Encode a uniform `MKKV` v1 page with explicit blob and expanded-FP32 byte ceilings.
pub fn encode_mkkv_v1_with_limits(
    page: &MkkvPage,
    strict_bolt_geometry: bool,
    max_blob_bytes: usize,
    max_decoded_bytes: usize,
) -> Result<Vec<u8>> {
    if max_blob_bytes == 0 || max_blob_bytes > HARD_MAX_MKKV_BLOB_BYTES {
        return Err(Error::Validation(format!(
            "max_blob_bytes ({max_blob_bytes}) must be in 1..={HARD_MAX_MKKV_BLOB_BYTES}"
        )));
    }
    if max_decoded_bytes == 0 || max_decoded_bytes > HARD_MAX_MKKV_DECODED_BYTES {
        return Err(Error::Validation(format!(
            "max_decoded_bytes ({max_decoded_bytes}) must be in 1..={HARD_MAX_MKKV_DECODED_BYTES}"
        )));
    }
    if page.is_mixed_v2 {
        return Err(Error::Validation(
            "use encode_mkkv_v2 for mixed-precision MKKV v2 pages".into(),
        ));
    }
    validate_mkkv_page_with_max_decoded(page, strict_bolt_geometry, max_decoded_bytes)?;
    let mut total = MKKV_HEADER_BYTES;
    for l in &page.layers {
        total = total
            .checked_add(MKKV_V1_LAYER_DESC_BYTES)
            .and_then(|v| v.checked_add(l.k_data.len()))
            .and_then(|v| v.checked_add(l.v_data.len()))
            .and_then(|v| v.checked_add(l.k_scales_f16.len()))
            .and_then(|v| v.checked_add(l.v_scales_f16.len()))
            .ok_or_else(|| Error::Validation("MKKV v1 encoded size overflow".into()))?;
    }
    if total > max_blob_bytes {
        return Err(Error::Validation(format!(
            "MKKV v1 blob size {total} exceeds limit {max_blob_bytes} ({})",
            format_blob_ceiling_hint(total)
        )));
    }
    let quant_v1_byte = page.quant.try_as_v1_u8().ok_or_else(|| {
        Error::Validation(format!(
            "MKKV v1 does not support v2-only FWHT quant '{}'",
            page.quant.as_str()
        ))
    })?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&MKKV_MAGIC);
    out.extend_from_slice(&MKKV_VERSION_V1.to_le_bytes());
    out.push(page.scope.to_wire_id());
    out.push(quant_v1_byte);
    out.extend_from_slice(&page.group_size.to_le_bytes());
    out.extend_from_slice(&page.n_kv_heads.to_le_bytes());
    out.extend_from_slice(&page.n_tokens.to_le_bytes());
    out.extend_from_slice(&(page.layers.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    for l in &page.layers {
        let k_len = u32::try_from(l.k_data.len())
            .map_err(|_| Error::Validation("MKKV k_data length exceeds u32".into()))?;
        let v_len = u32::try_from(l.v_data.len())
            .map_err(|_| Error::Validation("MKKV v_data length exceeds u32".into()))?;
        let ks_len = u32::try_from(l.k_scales_f16.len())
            .map_err(|_| Error::Validation("MKKV k_scales length exceeds u32".into()))?;
        let vs_len = u32::try_from(l.v_scales_f16.len())
            .map_err(|_| Error::Validation("MKKV v_scales length exceeds u32".into()))?;
        out.extend_from_slice(&l.layer_id.to_le_bytes());
        out.extend_from_slice(&l.head_dim.to_le_bytes());
        out.push(u8::from(l.is_global));
        out.push(0u8);
        out.extend_from_slice(&k_len.to_le_bytes());
        out.extend_from_slice(&v_len.to_le_bytes());
        out.extend_from_slice(&ks_len.to_le_bytes());
        out.extend_from_slice(&vs_len.to_le_bytes());
        out.extend_from_slice(&l.k_data);
        out.extend_from_slice(&l.v_data);
        out.extend_from_slice(&l.k_scales_f16);
        out.extend_from_slice(&l.v_scales_f16);
    }
    Ok(out)
}

/// Encode a mixed-precision `MKKV` v2 page (strict Bolt E4B geometry).
pub fn encode_mkkv_v2(page: &MkkvPage) -> Result<Vec<u8>> {
    encode_mkkv_v2_with_options(page, true)
}

/// Encode a mixed-precision `MKKV` v2 page with optional Bolt E4B geometry enforcement.
pub fn encode_mkkv_v2_with_options(page: &MkkvPage, strict_bolt_geometry: bool) -> Result<Vec<u8>> {
    let max_blob = resolve_max_mkkv_blob_bytes()?;
    let max_decoded = resolve_max_mkkv_decoded_bytes()?;
    encode_mkkv_v2_with_limits(page, strict_bolt_geometry, max_blob, max_decoded)
}

/// Encode a mixed-precision `MKKV` v2 page with explicit blob and expanded-FP32 byte ceilings.
pub fn encode_mkkv_v2_with_limits(
    page: &MkkvPage,
    strict_bolt_geometry: bool,
    max_blob_bytes: usize,
    max_decoded_bytes: usize,
) -> Result<Vec<u8>> {
    if max_blob_bytes == 0 || max_blob_bytes > HARD_MAX_MKKV_BLOB_BYTES {
        return Err(Error::Validation(format!(
            "max_blob_bytes ({max_blob_bytes}) must be in 1..={HARD_MAX_MKKV_BLOB_BYTES}"
        )));
    }
    if max_decoded_bytes == 0 || max_decoded_bytes > HARD_MAX_MKKV_DECODED_BYTES {
        return Err(Error::Validation(format!(
            "max_decoded_bytes ({max_decoded_bytes}) must be in 1..={HARD_MAX_MKKV_DECODED_BYTES}"
        )));
    }
    if !page.is_mixed_v2 {
        return Err(Error::Validation(
            "MKKV v2 page must have is_mixed_v2=true".into(),
        ));
    }
    validate_mkkv_page_with_max_decoded(page, strict_bolt_geometry, max_decoded_bytes)?;
    let mut total = MKKV_HEADER_BYTES;
    for l in &page.layers {
        total = total
            .checked_add(MKKV_V2_LAYER_DESC_BYTES)
            .and_then(|v| v.checked_add(l.k_data.len()))
            .and_then(|v| v.checked_add(l.v_data.len()))
            .and_then(|v| v.checked_add(l.k_scales_f16.len()))
            .and_then(|v| v.checked_add(l.v_scales_f16.len()))
            .ok_or_else(|| Error::Validation("MKKV v2 encoded size overflow".into()))?;
    }
    if total > max_blob_bytes {
        return Err(Error::Validation(format!(
            "MKKV v2 blob size {total} exceeds limit {max_blob_bytes} ({})",
            format_blob_ceiling_hint(total)
        )));
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&MKKV_MAGIC);
    out.extend_from_slice(&MKKV_VERSION_V2.to_le_bytes());
    out.push(page.scope.to_wire_id());
    out.push(MKKV_QUANT_MIXED_V2);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&page.n_kv_heads.to_le_bytes());
    out.extend_from_slice(&page.n_tokens.to_le_bytes());
    out.extend_from_slice(&(page.layers.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    for l in &page.layers {
        let lq = l.quant.ok_or_else(|| {
            Error::Validation(format!("MKKV v2 layer {} missing quant", l.layer_id))
        })?;
        let k_len = u32::try_from(l.k_data.len())
            .map_err(|_| Error::Validation("MKKV v2 k_data length exceeds u32".into()))?;
        let v_len = u32::try_from(l.v_data.len())
            .map_err(|_| Error::Validation("MKKV v2 v_data length exceeds u32".into()))?;
        let ks_len = u32::try_from(l.k_scales_f16.len())
            .map_err(|_| Error::Validation("MKKV v2 k_scales length exceeds u32".into()))?;
        let vs_len = u32::try_from(l.v_scales_f16.len())
            .map_err(|_| Error::Validation("MKKV v2 v_scales length exceeds u32".into()))?;
        out.extend_from_slice(&l.layer_id.to_le_bytes());
        out.extend_from_slice(&l.head_dim.to_le_bytes());
        out.push(lq.as_v2_u8());
        out.push(lq.group_size() as u8);
        out.push(0u8);
        out.push(0u8);
        out.extend_from_slice(&k_len.to_le_bytes());
        out.extend_from_slice(&v_len.to_le_bytes());
        out.extend_from_slice(&ks_len.to_le_bytes());
        out.extend_from_slice(&vs_len.to_le_bytes());
        out.extend_from_slice(&l.k_data);
        out.extend_from_slice(&l.v_data);
        out.extend_from_slice(&l.k_scales_f16);
        out.extend_from_slice(&l.v_scales_f16);
    }
    Ok(out)
}

/// Decode and strictly validate an `MKKV` v1 or v2 binary page (strict Bolt E4B geometry).
pub fn decode_mkkv(bytes: &[u8]) -> Result<MkkvPage> {
    decode_mkkv_with_options(bytes, true)
}

/// Decode and validate an `MKKV` v1 or v2 binary page, with optional Bolt E4B geometry enforcement.
pub fn decode_mkkv_with_options(bytes: &[u8], strict_bolt_geometry: bool) -> Result<MkkvPage> {
    let max_blob = resolve_max_mkkv_blob_bytes()?;
    let max_decoded = resolve_max_mkkv_decoded_bytes()?;
    decode_mkkv_with_limits(bytes, strict_bolt_geometry, max_blob, max_decoded)
}

/// Decode and validate an `MKKV` v1 or v2 binary page with explicit blob and expanded-FP32 ceilings.
pub fn decode_mkkv_with_limits(
    bytes: &[u8],
    strict_bolt_geometry: bool,
    max_blob_bytes: usize,
    max_decoded_bytes: usize,
) -> Result<MkkvPage> {
    if max_blob_bytes == 0 || max_blob_bytes > HARD_MAX_MKKV_BLOB_BYTES {
        return Err(Error::Validation(format!(
            "max_blob_bytes ({max_blob_bytes}) must be in 1..={HARD_MAX_MKKV_BLOB_BYTES}"
        )));
    }
    if max_decoded_bytes == 0 || max_decoded_bytes > HARD_MAX_MKKV_DECODED_BYTES {
        return Err(Error::Validation(format!(
            "max_decoded_bytes ({max_decoded_bytes}) must be in 1..={HARD_MAX_MKKV_DECODED_BYTES}"
        )));
    }
    if bytes.len() > max_blob_bytes {
        return Err(Error::Validation(format!(
            "MKKV blob length {} exceeds limit {max_blob_bytes} ({})",
            bytes.len(),
            format_blob_ceiling_hint(bytes.len())
        )));
    }
    if bytes.len() < MKKV_HEADER_BYTES {
        return Err(Error::Validation(format!(
            "MKKV blob truncated: {} bytes < {MKKV_HEADER_BYTES}-byte header",
            bytes.len()
        )));
    }
    if bytes[0..4] != MKKV_MAGIC {
        return Err(Error::Validation(
            "MKKV magic mismatch (expected 'MKKV')".into(),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let scope = MongrelKvScope::from_wire_id(bytes[6])?;
    let quant_byte = bytes[7];
    let group_size = u16::from_le_bytes([bytes[8], bytes[9]]);
    let n_kv_heads = u16::from_le_bytes([bytes[10], bytes[11]]);
    let n_tokens = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let n_layers = u16::from_le_bytes([bytes[16], bytes[17]]) as usize;
    let flags = u16::from_le_bytes([bytes[18], bytes[19]]);
    if flags != 0 {
        return Err(Error::Validation(format!(
            "unsupported non-zero MKKV flags 0x{flags:04x}"
        )));
    }
    let is_mla = scope.is_k_only_mla();
    let is_generic_global = scope.is_dynamic_layer_set();
    if is_generic_global && strict_bolt_geometry {
        return Err(Error::Validation(format!(
            "MKKV scope '{}' (scope_id={}) is rejected under strict_bolt_geometry=true",
            scope.as_str(),
            scope.to_wire_id()
        )));
    }
    let expected_layers = scope.layer_ids();
    if n_tokens == 0 || n_kv_heads == 0 {
        return Err(Error::Validation(
            "MKKV n_tokens and n_kv_heads must be >= 1".into(),
        ));
    }
    if is_generic_global {
        if n_layers == 0 || n_layers > MKKV_MAX_GENERIC_LAYERS {
            return Err(Error::Validation(format!(
                "MKKV generic_global header n_layers ({n_layers}) must be in 1..={MKKV_MAX_GENERIC_LAYERS}"
            )));
        }
    } else if n_layers != expected_layers.len() {
        return Err(Error::Validation(format!(
            "MKKV header n_layers ({n_layers}) != expected {} for scope {}",
            expected_layers.len(),
            scope.as_str()
        )));
    }
    let geom = BoltKvGeometry::bolt_e4b();
    if strict_bolt_geometry && n_kv_heads as usize != geom.local_nkv {
        return Err(Error::Validation(format!(
            "MKKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({})",
            geom.local_nkv
        )));
    }

    let advance_slice = |cursor: &mut usize, len: usize, label: &str| -> Result<(usize, usize)> {
        let start = *cursor;
        let end = start
            .checked_add(len)
            .ok_or_else(|| Error::Validation("MKKV slice offset overflow".into()))?;
        if end > bytes.len() {
            return Err(Error::Validation(format!(
                "MKKV truncated {label}: need {len} bytes at offset {start}"
            )));
        }
        *cursor = end;
        Ok((start, end))
    };

    let plane_bytes = if is_mla { 4usize } else { 8usize };
    let add_expanded_budget = |expanded_fp32_bytes: &mut usize, head_dim: u16| -> Result<()> {
        let n_el = (n_tokens as usize)
            .checked_mul(n_kv_heads as usize)
            .and_then(|v| v.checked_mul(head_dim as usize))
            .ok_or_else(|| Error::Validation("MKKV element count overflow".into()))?;
        let layer_fp32 = n_el
            .checked_mul(plane_bytes)
            .ok_or_else(|| Error::Validation("MKKV expanded FP32 byte size overflow".into()))?;
        *expanded_fp32_bytes = expanded_fp32_bytes
            .checked_add(layer_fp32)
            .ok_or_else(|| Error::Validation("MKKV total expanded FP32 overflow".into()))?;
        Ok(())
    };
    let enforce_expanded_budget = |expanded_fp32_bytes: usize| -> Result<()> {
        if expanded_fp32_bytes > max_decoded_bytes {
            return Err(Error::Validation(format!(
                "MKKV expanded FP32 size {expanded_fp32_bytes} exceeds limit {max_decoded_bytes} ({})",
                format_decoded_ceiling_hint(expanded_fp32_bytes)
            )));
        }
        Ok(())
    };

    struct LayerSpanSpec {
        layer_id: u16,
        head_dim: u16,
        is_global: bool,
        quant: Option<KvQuantKind>,
        k_span: (usize, usize),
        v_span: (usize, usize),
        ks_span: (usize, usize),
        vs_span: (usize, usize),
    }

    match version {
        MKKV_VERSION_V1 => {
            let quant = KvQuantKind::from_v1_u8(quant_byte).ok_or_else(|| {
                Error::Validation(format!("unknown MKKV v1 quant_id {quant_byte}"))
            })?;
            if group_size != quant.group_size() {
                return Err(Error::Validation(format!(
                    "MKKV group_size ({group_size}) does not match {} (expected {})",
                    quant.as_str(),
                    quant.group_size()
                )));
            }
            // Pass 1: validate ALL layer descriptors & aggregate expanded budget BEFORE copying payload bytes.
            let mut pos = MKKV_HEADER_BYTES;
            let mut expanded_fp32_bytes = 0usize;
            let mut specs = Vec::with_capacity(n_layers);
            let mut prev_lid: Option<u16> = None;
            for idx in 0..n_layers {
                let desc_end = pos
                    .checked_add(MKKV_V1_LAYER_DESC_BYTES)
                    .ok_or_else(|| Error::Validation("MKKV offset overflow".into()))?;
                if desc_end > bytes.len() {
                    return Err(Error::Validation(
                        "MKKV truncated v1 layer descriptor".into(),
                    ));
                }
                let d = &bytes[pos..desc_end];
                let layer_id = u16::from_le_bytes([d[0], d[1]]);
                let head_dim = u16::from_le_bytes([d[2], d[3]]);
                let is_global_byte = d[4];
                if is_generic_global {
                    if let Some(prev) = prev_lid {
                        if layer_id <= prev {
                            return Err(Error::Validation(format!(
                                "MKKV generic_global layer[{idx}] id ({layer_id}) must be strictly greater than previous ({prev})"
                            )));
                        }
                    }
                    prev_lid = Some(layer_id);
                } else {
                    let exp_id = *expected_layers.get(idx).ok_or_else(|| {
                        Error::Validation(format!(
                            "MKKV layer index {idx} out of bounds for scope {}",
                            scope.as_str()
                        ))
                    })?;
                    if layer_id != exp_id {
                        return Err(Error::Validation(format!(
                            "MKKV layer id ({layer_id}) does not match expected {exp_id} for scope {}",
                            scope.as_str()
                        )));
                    }
                }
                if is_global_byte > 1 {
                    return Err(Error::Validation(format!(
                        "MKKV invalid is_global byte {is_global_byte}"
                    )));
                }
                let exp_global = if is_generic_global {
                    true
                } else {
                    MongrelKvScope::is_global_layer(layer_id)
                };
                if (is_global_byte == 1) != exp_global {
                    return Err(Error::Validation(format!(
                        "MKKV layer {layer_id} is_global={} does not match expected {exp_global}",
                        is_global_byte == 1
                    )));
                }
                if d[5] != 0 {
                    return Err(Error::Validation(format!(
                        "MKKV non-zero reserved descriptor byte 0x{:02x}",
                        d[5]
                    )));
                }
                if strict_bolt_geometry {
                    let exp_hd = if exp_global {
                        geom.global_head_dim
                    } else {
                        geom.local_head_dim
                    } as u16;
                    if head_dim != exp_hd {
                        return Err(Error::Validation(format!(
                            "MKKV layer {layer_id} head_dim ({head_dim}) != expected {exp_hd}"
                        )));
                    }
                }
                let k_len = u32::from_le_bytes([d[6], d[7], d[8], d[9]]) as usize;
                let v_len = u32::from_le_bytes([d[10], d[11], d[12], d[13]]) as usize;
                let ks_len = u32::from_le_bytes([d[14], d[15], d[16], d[17]]) as usize;
                let vs_len = u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize;
                let (exp_dlen, exp_slen) =
                    expected_layer_lengths(quant, n_tokens, n_kv_heads, head_dim)?;
                let exp_v_dlen = if is_mla { 0 } else { exp_dlen };
                let exp_v_slen = if is_mla { 0 } else { exp_slen };
                if k_len != exp_dlen
                    || v_len != exp_v_dlen
                    || ks_len != exp_slen
                    || vs_len != exp_v_slen
                {
                    return Err(Error::Validation(format!(
                        "MKKV layer {layer_id} descriptor lengths ({k_len}/{v_len}/{ks_len}/{vs_len}) != expected ({exp_dlen}/{exp_v_dlen}/{exp_slen}/{exp_v_slen})"
                    )));
                }
                add_expanded_budget(&mut expanded_fp32_bytes, head_dim)?;
                pos = desc_end;

                let k_span = advance_slice(&mut pos, k_len, "k_data")?;
                let v_span = advance_slice(&mut pos, v_len, "v_data")?;
                let ks_span = advance_slice(&mut pos, ks_len, "k_scales_f16")?;
                let vs_span = advance_slice(&mut pos, vs_len, "v_scales_f16")?;
                specs.push(LayerSpanSpec {
                    layer_id,
                    head_dim,
                    is_global: exp_global,
                    quant: None,
                    k_span,
                    v_span,
                    ks_span,
                    vs_span,
                });
            }
            if pos != bytes.len() {
                return Err(Error::Validation(format!(
                    "MKKV trailing bytes after payload: {} unexpected byte(s)",
                    bytes.len() - pos
                )));
            }
            enforce_expanded_budget(expanded_fp32_bytes)?;
            // Pass 2: allocate/copy layer payload slices ONLY AFTER aggregate expanded budget passes.
            let mut layers = Vec::with_capacity(n_layers);
            for sp in specs {
                layers.push(MkkvLayer {
                    layer_id: sp.layer_id,
                    head_dim: sp.head_dim,
                    is_global: sp.is_global,
                    quant: sp.quant,
                    k_data: bytes[sp.k_span.0..sp.k_span.1].to_vec(),
                    v_data: bytes[sp.v_span.0..sp.v_span.1].to_vec(),
                    k_scales_f16: bytes[sp.ks_span.0..sp.ks_span.1].to_vec(),
                    v_scales_f16: bytes[sp.vs_span.0..sp.vs_span.1].to_vec(),
                });
            }
            let page = MkkvPage {
                scope,
                quant,
                group_size,
                n_tokens,
                n_kv_heads,
                is_mixed_v2: false,
                layers,
            };
            validate_mkkv_page_with_max_decoded(&page, strict_bolt_geometry, max_decoded_bytes)?;
            Ok(page)
        }
        MKKV_VERSION_V2 => {
            if quant_byte != MKKV_QUANT_MIXED_V2 {
                return Err(Error::Validation(format!(
                    "MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0x{MKKV_QUANT_MIXED_V2:02x}"
                )));
            }
            if group_size != 0 {
                return Err(Error::Validation(format!(
                    "MKKV v2 header group_size ({group_size}) must be 0"
                )));
            }
            // Pass 1: validate ALL layer descriptors & aggregate expanded budget BEFORE copying payload bytes.
            let mut pos = MKKV_HEADER_BYTES;
            let mut expanded_fp32_bytes = 0usize;
            let mut specs = Vec::with_capacity(n_layers);
            let mut prev_lid: Option<u16> = None;
            for idx in 0..n_layers {
                let desc_end = pos
                    .checked_add(MKKV_V2_LAYER_DESC_BYTES)
                    .ok_or_else(|| Error::Validation("MKKV v2 offset overflow".into()))?;
                if desc_end > bytes.len() {
                    return Err(Error::Validation(
                        "MKKV v2 truncated layer descriptor".into(),
                    ));
                }
                let d = &bytes[pos..desc_end];
                let layer_id = u16::from_le_bytes([d[0], d[1]]);
                let head_dim = u16::from_le_bytes([d[2], d[3]]);
                if is_generic_global {
                    if let Some(prev) = prev_lid {
                        if layer_id <= prev {
                            return Err(Error::Validation(format!(
                                "MKKV v2 generic_global layer[{idx}] id ({layer_id}) must be strictly greater than previous ({prev})"
                            )));
                        }
                    }
                    prev_lid = Some(layer_id);
                } else {
                    let exp_id = *expected_layers.get(idx).ok_or_else(|| {
                        Error::Validation(format!(
                            "MKKV v2 layer index {idx} out of bounds for scope {}",
                            scope.as_str()
                        ))
                    })?;
                    if layer_id != exp_id {
                        return Err(Error::Validation(format!(
                            "MKKV v2 layer id ({layer_id}) does not match expected {exp_id} for scope {}",
                            scope.as_str()
                        )));
                    }
                }
                let lq = KvQuantKind::from_v2_u8(d[4]).ok_or_else(|| {
                    Error::Validation(format!(
                        "MKKV v2 layer {layer_id} invalid layer_quant_id {} (expected 1..=7)",
                        d[4]
                    ))
                })?;
                let layer_gs = d[5];
                let exp_gs = lq.group_size() as u8;
                if layer_gs != exp_gs {
                    return Err(Error::Validation(format!(
                        "MKKV v2 layer {layer_id} layer_group_size ({layer_gs}) != expected {exp_gs} for {}",
                        lq.as_str()
                    )));
                }
                if d[6] != 0 || d[7] != 0 {
                    return Err(Error::Validation(format!(
                        "MKKV v2 layer {layer_id} non-zero reserved bytes (0x{:02x}, 0x{:02x})",
                        d[6], d[7]
                    )));
                }
                let exp_global = if is_generic_global {
                    true
                } else {
                    MongrelKvScope::is_global_layer(layer_id)
                };
                if strict_bolt_geometry {
                    let exp_hd = if exp_global {
                        geom.global_head_dim
                    } else {
                        geom.local_head_dim
                    } as u16;
                    if head_dim != exp_hd {
                        return Err(Error::Validation(format!(
                            "MKKV v2 layer {layer_id} head_dim ({head_dim}) != expected {exp_hd}"
                        )));
                    }
                }
                let k_len = u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize;
                let v_len = u32::from_le_bytes([d[12], d[13], d[14], d[15]]) as usize;
                let ks_len = u32::from_le_bytes([d[16], d[17], d[18], d[19]]) as usize;
                let vs_len = u32::from_le_bytes([d[20], d[21], d[22], d[23]]) as usize;
                let (exp_k_dlen, exp_v_dlen, exp_k_slen, exp_v_slen) =
                    expected_layer_kv_lengths(scope, lq, n_tokens, n_kv_heads, head_dim)?;
                if k_len != exp_k_dlen
                    || v_len != exp_v_dlen
                    || ks_len != exp_k_slen
                    || vs_len != exp_v_slen
                {
                    return Err(Error::Validation(format!(
                        "MKKV v2 layer {layer_id} descriptor lengths ({k_len}/{v_len}/{ks_len}/{vs_len}) != expected ({exp_k_dlen}/{exp_v_dlen}/{exp_k_slen}/{exp_v_slen})"
                    )));
                }
                add_expanded_budget(&mut expanded_fp32_bytes, head_dim)?;
                pos = desc_end;

                let k_span = advance_slice(&mut pos, k_len, "k_data")?;
                let v_span = advance_slice(&mut pos, v_len, "v_data")?;
                let ks_span = advance_slice(&mut pos, ks_len, "k_scales_f16")?;
                let vs_span = advance_slice(&mut pos, vs_len, "v_scales_f16")?;
                specs.push(LayerSpanSpec {
                    layer_id,
                    head_dim,
                    is_global: exp_global,
                    quant: Some(lq),
                    k_span,
                    v_span,
                    ks_span,
                    vs_span,
                });
            }
            if pos != bytes.len() {
                return Err(Error::Validation(format!(
                    "MKKV v2 trailing bytes after payload: {} unexpected byte(s)",
                    bytes.len() - pos
                )));
            }
            enforce_expanded_budget(expanded_fp32_bytes)?;
            // Pass 2: allocate/copy layer payload slices ONLY AFTER aggregate expanded budget passes.
            let mut layers = Vec::with_capacity(n_layers);
            for sp in specs {
                layers.push(MkkvLayer {
                    layer_id: sp.layer_id,
                    head_dim: sp.head_dim,
                    is_global: sp.is_global,
                    quant: sp.quant,
                    k_data: bytes[sp.k_span.0..sp.k_span.1].to_vec(),
                    v_data: bytes[sp.v_span.0..sp.v_span.1].to_vec(),
                    k_scales_f16: bytes[sp.ks_span.0..sp.ks_span.1].to_vec(),
                    v_scales_f16: bytes[sp.vs_span.0..sp.vs_span.1].to_vec(),
                });
            }
            let page = MkkvPage {
                scope,
                quant: KvQuantKind::Bf16,
                group_size: 0,
                n_tokens,
                n_kv_heads,
                is_mixed_v2: true,
                layers,
            };
            validate_mkkv_page_with_max_decoded(&page, strict_bolt_geometry, max_decoded_bytes)?;
            Ok(page)
        }
        other => Err(Error::Validation(format!(
            "unsupported MKKV version {other} (expected {MKKV_VERSION_V1} or {MKKV_VERSION_V2})"
        ))),
    }
}

fn infer_standalone_layer_scope(layer: &MkkvLayer, eff_quant: KvQuantKind) -> MongrelKvScope {
    let is_mla_layer =
        matches!(
            eff_quant,
            KvQuantKind::MlaInt4Group32Fwht | KvQuantKind::MlaInt4Group32FwhtB512
        ) || (layer.v_data.is_empty() && layer.v_scales_f16.is_empty() && !eff_quant.is_fwht());
    if is_mla_layer {
        MongrelKvScope::GenericMla
    } else {
        MongrelKvScope::GenericGlobal
    }
}

/// Dequantize a single `MkkvLayer` with explicit `scope` validation into finite FP32 `(K, V)`
/// vectors (`V` is empty for `MongrelKvScope::GenericMla`).
///
/// Validates scope/quant compatibility, `head_dim` constraints, and exact wire lengths
/// (rejecting non-MLA missing V, MLA non-empty V, and cross-scope FWHT misuse) before
/// decoding. Reuses the zero-borrow `u32 ^ 0x8888_8888` SWAR fast unpack for all `int4_g32`
/// planes and applies the canonical self-inverse FP64 Walsh-Hadamard transform for FWHT layers.
pub fn dequantize_mkkv_layer_with_scope_to_f32(
    layer: &MkkvLayer,
    scope: MongrelKvScope,
    page_quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let eff_quant = layer.effective_quant(page_quant);
    let (exp_k_d, exp_v_d, exp_k_s, exp_v_s) =
        expected_layer_kv_lengths(scope, eff_quant, n_tokens, n_kv_heads, layer.head_dim)?;
    if layer.k_data.len() != exp_k_d
        || layer.v_data.len() != exp_v_d
        || layer.k_scales_f16.len() != exp_k_s
        || layer.v_scales_f16.len() != exp_v_s
    {
        return Err(Error::Validation(format!(
            "MKKV layer {} wire length mismatch for scope '{}' quant '{}' (got k={}/{}, v={}/{}, expected k={}/{}, v={}/{})",
            layer.layer_id,
            scope.as_str(),
            eff_quant.as_str(),
            layer.k_data.len(),
            layer.k_scales_f16.len(),
            layer.v_data.len(),
            layer.v_scales_f16.len(),
            exp_k_d,
            exp_k_s,
            exp_v_d,
            exp_v_s,
        )));
    }
    let n_el = (n_tokens as usize)
        .checked_mul(n_kv_heads as usize)
        .and_then(|v| v.checked_mul(layer.head_dim as usize))
        .ok_or_else(|| Error::Validation("MKKV layer element count overflow".into()))?;
    let mut k = dequantize_mkkv_tensor_to_f32(
        &layer.k_data,
        &layer.k_scales_f16,
        eff_quant.k_storage_quant(),
        n_el,
    )?;
    match eff_quant {
        KvQuantKind::MlaInt4Group32Fwht => {
            fwht_f32_rows_in_place(&mut k, layer.head_dim as usize)?;
        }
        KvQuantKind::MlaInt4Group32FwhtB512 => {
            block_fwht_512_f32_rows_in_place(&mut k)?;
        }
        _ => {}
    }
    let v = if scope == MongrelKvScope::GenericMla {
        Vec::new()
    } else {
        let v_q = eff_quant.v_storage_quant().ok_or_else(|| {
            Error::Validation(format!(
                "MKKV layer {} quant '{}' has no V plane",
                layer.layer_id,
                eff_quant.as_str()
            ))
        })?;
        let mut v_out =
            dequantize_mkkv_tensor_to_f32(&layer.v_data, &layer.v_scales_f16, v_q, n_el)?;
        if matches!(
            eff_quant,
            KvQuantKind::KInt8VInt4Group32Fwht | KvQuantKind::KInt4VInt4Group32Fwht
        ) {
            fwht_f32_rows_in_place(&mut v_out, layer.head_dim as usize)?;
        }
        v_out
    };
    Ok((k, v))
}

/// Dequantize a single `MkkvLayer` into finite FP32 `(K, V)` vectors (`V` is empty for K-only MLA layers).
///
/// NOTE: Because this standalone signature takes no [`MongrelKvScope`], it infers `GenericMla`
/// when `eff_quant` is an MLA FWHT quant or when `v_data` and `v_scales_f16` are empty for
/// non-FWHT quants. Callers holding a page or known scope SHOULD use
/// [`dequantize_mkkv_layer_with_scope_to_f32`] or [`dequantize_mkkv_page_to_f32`] to enforce
/// strict scope and missing-V validation.
pub fn dequantize_mkkv_layer_to_f32(
    layer: &MkkvLayer,
    page_quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let eff_quant = layer.effective_quant(page_quant);
    let scope_hint = infer_standalone_layer_scope(layer, eff_quant);
    dequantize_mkkv_layer_with_scope_to_f32(layer, scope_hint, page_quant, n_tokens, n_kv_heads)
}

/// Dequantize one packed `MKKV` tensor directly into finite IEEE-754 BF16 `u16` bits
/// without allocating an intermediate FP32 buffer.
pub fn dequantize_mkkv_tensor_to_bf16(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    n_elements: usize,
) -> Result<Vec<u16>> {
    match quant {
        KvQuantKind::Bf16 => {
            let exp_bytes = n_elements
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV bf16 size overflow".into()))?;
            if data.len() != exp_bytes || !scales_f16.is_empty() {
                return Err(Error::Validation(format!(
                    "MKKV bf16 buffer length mismatch (data={}, scales={}, expected {exp_bytes}/0)",
                    data.len(),
                    scales_f16.len()
                )));
            }
            let mut out = Vec::with_capacity(n_elements);
            for chunk in data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if bf16_is_non_finite(bits) {
                    return Err(Error::Validation(format!(
                        "MKKV BF16 payload contains non-finite value (0x{bits:04x})"
                    )));
                }
                out.push(bits);
            }
            Ok(out)
        }
        KvQuantKind::Int8Group32 => {
            if !n_elements.is_multiple_of(32) {
                return Err(Error::Validation(
                    "MKKV int8_g32 n_elements must be divisible by 32".into(),
                ));
            }
            let n_groups = n_elements / 32;
            let exp_scales = n_groups
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV int8_g32 scales overflow".into()))?;
            if data.len() != n_elements || scales_f16.len() != exp_scales {
                return Err(Error::Validation(format!(
                    "MKKV int8_g32 buffer length mismatch (data={}, scales={}, expected {n_elements}/{exp_scales})",
                    data.len(),
                    scales_f16.len()
                )));
            }
            let mut out = Vec::with_capacity(n_elements);
            for (grp, sb) in data.chunks_exact(32).zip(scales_f16.chunks_exact(2)) {
                let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
                if (s_bits & 0x8000) != 0 {
                    return Err(Error::Validation(format!(
                        "MKKV int8_g32 scale contains negative FP16 value (0x{s_bits:04x})"
                    )));
                }
                if f16_is_non_finite(s_bits) {
                    return Err(Error::Validation(format!(
                        "MKKV int8_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                    )));
                }
                let scale = f16_to_f32(s_bits);
                for &b in grp {
                    let q = b as i8;
                    if q == i8::MIN {
                        return Err(Error::Validation(
                            "MKKV int8_g32 contains non-canonical quantized value -128".into(),
                        ));
                    }
                    if s_bits == 0 && q != 0 {
                        return Err(Error::Validation(format!(
                            "MKKV int8_g32 has zero scale with non-zero quantized element {q}"
                        )));
                    }
                    let v = (q as f32) * scale;
                    if !v.is_finite() {
                        return Err(Error::Validation(
                            "MKKV int8_g32 dequantized non-finite value".into(),
                        ));
                    }
                    let bf = f32_to_bf16(v);
                    if bf16_is_non_finite(bf) {
                        return Err(Error::Validation(
                            "MKKV int8_g32 BF16 conversion overflowed to non-finite".into(),
                        ));
                    }
                    out.push(bf);
                }
            }
            Ok(out)
        }
        KvQuantKind::Int4Group32 => {
            if !n_elements.is_multiple_of(32) {
                return Err(Error::Validation(
                    "MKKV int4_g32 n_elements must be divisible by 32".into(),
                ));
            }
            let n_groups = n_elements / 32;
            let exp_scales = n_groups
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV int4_g32 scales overflow".into()))?;
            if data.len() != n_elements / 2 || scales_f16.len() != exp_scales {
                return Err(Error::Validation(format!(
                    "MKKV int4_g32 buffer length mismatch (data={}, scales={}, expected {}/{exp_scales})",
                    data.len(),
                    scales_f16.len(),
                    n_elements / 2
                )));
            }
            let mut out = vec![0u16; n_elements];
            let mut tmp = [0.0f32; 32];
            for ((grp, sb), dst) in data
                .chunks_exact(16)
                .zip(scales_f16.chunks_exact(2))
                .zip(out.chunks_exact_mut(32))
            {
                let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
                if f16_is_non_finite(s_bits) {
                    return Err(Error::Validation(format!(
                        "MKKV int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                    )));
                }
                let scale = f16_to_f32(s_bits);
                dequant_int4_group32_swar_f32(grp, scale, &mut tmp);
                for (o, &v) in dst.iter_mut().zip(tmp.iter()) {
                    *o = f32_to_bf16(v);
                }
            }
            Ok(out)
        }
        KvQuantKind::KInt8VInt4Group32Fwht
        | KvQuantKind::KInt4VInt4Group32Fwht
        | KvQuantKind::MlaInt4Group32Fwht
        | KvQuantKind::MlaInt4Group32FwhtB512 => Err(Error::Validation(format!(
            "MKKV quant '{}' is a composite/FWHT layer quant; use dequantize_mkkv_layer_to_bf16",
            quant.as_str()
        ))),
    }
}

/// Dequantize one packed `MKKV` tensor directly into finite IEEE-754 binary16 (FP16) `u16` bits
/// without allocating an intermediate FP32 buffer. Fails closed if any value overflows FP16.
pub fn dequantize_mkkv_tensor_to_f16(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    n_elements: usize,
) -> Result<Vec<u16>> {
    match quant {
        KvQuantKind::Bf16 => {
            let exp_bytes = n_elements
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV bf16 size overflow".into()))?;
            if data.len() != exp_bytes || !scales_f16.is_empty() {
                return Err(Error::Validation(format!(
                    "MKKV bf16 buffer length mismatch (data={}, scales={}, expected {exp_bytes}/0)",
                    data.len(),
                    scales_f16.len()
                )));
            }
            let mut out = Vec::with_capacity(n_elements);
            for chunk in data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if bf16_is_non_finite(bits) {
                    return Err(Error::Validation(format!(
                        "MKKV BF16 payload contains non-finite value (0x{bits:04x})"
                    )));
                }
                let h = f32_to_f16(bf16_to_f32(bits));
                if f16_is_non_finite(h) {
                    return Err(Error::Validation(format!(
                        "MKKV BF16 value (0x{bits:04x}) overflowed FP16"
                    )));
                }
                out.push(h);
            }
            Ok(out)
        }
        KvQuantKind::Int8Group32 => {
            if !n_elements.is_multiple_of(32) {
                return Err(Error::Validation(
                    "MKKV int8_g32 n_elements must be divisible by 32".into(),
                ));
            }
            let n_groups = n_elements / 32;
            let exp_scales = n_groups
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV int8_g32 scales overflow".into()))?;
            if data.len() != n_elements || scales_f16.len() != exp_scales {
                return Err(Error::Validation(format!(
                    "MKKV int8_g32 buffer length mismatch (data={}, scales={}, expected {n_elements}/{exp_scales})",
                    data.len(),
                    scales_f16.len()
                )));
            }
            let mut out = Vec::with_capacity(n_elements);
            for (grp, sb) in data.chunks_exact(32).zip(scales_f16.chunks_exact(2)) {
                let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
                if (s_bits & 0x8000) != 0 {
                    return Err(Error::Validation(format!(
                        "MKKV int8_g32 scale contains negative FP16 value (0x{s_bits:04x})"
                    )));
                }
                if f16_is_non_finite(s_bits) {
                    return Err(Error::Validation(format!(
                        "MKKV int8_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                    )));
                }
                let scale = f16_to_f32(s_bits);
                for &b in grp {
                    let q = b as i8;
                    if q == i8::MIN {
                        return Err(Error::Validation(
                            "MKKV int8_g32 contains non-canonical quantized value -128".into(),
                        ));
                    }
                    if s_bits == 0 && q != 0 {
                        return Err(Error::Validation(format!(
                            "MKKV int8_g32 has zero scale with non-zero quantized element {q}"
                        )));
                    }
                    let v = (q as f32) * scale;
                    if !v.is_finite() {
                        return Err(Error::Validation(
                            "MKKV int8_g32 dequantized non-finite value".into(),
                        ));
                    }
                    let h = f32_to_f16(v);
                    if f16_is_non_finite(h) {
                        return Err(Error::Validation(
                            "MKKV int8_g32 FP16 conversion overflowed to non-finite".into(),
                        ));
                    }
                    out.push(h);
                }
            }
            Ok(out)
        }
        KvQuantKind::Int4Group32 => {
            if !n_elements.is_multiple_of(32) {
                return Err(Error::Validation(
                    "MKKV int4_g32 n_elements must be divisible by 32".into(),
                ));
            }
            let n_groups = n_elements / 32;
            let exp_scales = n_groups
                .checked_mul(2)
                .ok_or_else(|| Error::Validation("MKKV int4_g32 scales overflow".into()))?;
            if data.len() != n_elements / 2 || scales_f16.len() != exp_scales {
                return Err(Error::Validation(format!(
                    "MKKV int4_g32 buffer length mismatch (data={}, scales={}, expected {}/{exp_scales})",
                    data.len(),
                    scales_f16.len(),
                    n_elements / 2
                )));
            }
            let mut out = vec![0u16; n_elements];
            let mut tmp = [0.0f32; 32];
            for ((grp, sb), dst) in data
                .chunks_exact(16)
                .zip(scales_f16.chunks_exact(2))
                .zip(out.chunks_exact_mut(32))
            {
                let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
                if f16_is_non_finite(s_bits) {
                    return Err(Error::Validation(format!(
                        "MKKV int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                    )));
                }
                let scale = f16_to_f32(s_bits);
                dequant_int4_group32_swar_f32(grp, scale, &mut tmp);
                if scale.abs() <= INT4_FP16_MAX_SAFE_SCALE {
                    for (o, &v) in dst.iter_mut().zip(tmp.iter()) {
                        *o = f32_to_f16(v);
                    }
                } else {
                    for (o, &v) in dst.iter_mut().zip(tmp.iter()) {
                        let h = f32_to_f16(v);
                        if f16_is_non_finite(h) {
                            return Err(Error::Validation(
                                "MKKV int4_g32 FP16 conversion overflowed to non-finite".into(),
                            ));
                        }
                        *o = h;
                    }
                }
            }
            Ok(out)
        }
        KvQuantKind::KInt8VInt4Group32Fwht
        | KvQuantKind::KInt4VInt4Group32Fwht
        | KvQuantKind::MlaInt4Group32Fwht
        | KvQuantKind::MlaInt4Group32FwhtB512 => Err(Error::Validation(format!(
            "MKKV quant '{}' is a composite/FWHT layer quant; use dequantize_mkkv_layer_to_f16",
            quant.as_str()
        ))),
    }
}

/// Stream row-by-row zero-borrow SWAR `int4_g32` dequant + inverse FP64 FWHT -> finite BF16/FP16.
fn dequantize_int4_fwht_plane_to_u16(
    data: &[u8],
    scales_f16: &[u8],
    n_rows: usize,
    head_dim: usize,
    block_512: bool,
    to_f16: bool,
) -> Result<Vec<u16>> {
    if head_dim == 0 || !head_dim.is_multiple_of(32) {
        return Err(Error::Validation(format!(
            "MKKV FWHT int4_g32 head_dim ({head_dim}) must be a positive multiple of 32"
        )));
    }
    let n_el = n_rows
        .checked_mul(head_dim)
        .ok_or_else(|| Error::Validation("MKKV FWHT element count overflow".into()))?;
    let groups_per_row = head_dim / 32;
    let row_data_bytes = groups_per_row * 16;
    let row_scale_bytes = groups_per_row * 2;
    let exp_data = n_rows
        .checked_mul(row_data_bytes)
        .ok_or_else(|| Error::Validation("MKKV FWHT data size overflow".into()))?;
    let exp_scales = n_rows
        .checked_mul(row_scale_bytes)
        .ok_or_else(|| Error::Validation("MKKV FWHT scale size overflow".into()))?;
    if data.len() != exp_data || scales_f16.len() != exp_scales {
        return Err(Error::Validation(format!(
            "MKKV FWHT int4_g32 buffer length mismatch (data={}, scales={}, expected {exp_data}/{exp_scales})",
            data.len(),
            scales_f16.len()
        )));
    }
    let mut out = vec![0u16; n_el];
    let mut row_f32 = vec![0.0f32; head_dim];
    for r in 0..n_rows {
        let d_off = r * row_data_bytes;
        let s_off = r * row_scale_bytes;
        for g in 0..groups_per_row {
            let sb = &scales_f16[s_off + g * 2..s_off + g * 2 + 2];
            let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
            if f16_is_non_finite(s_bits) {
                return Err(Error::Validation(format!(
                    "MKKV FWHT int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                )));
            }
            let scale = f16_to_f32(s_bits);
            dequant_int4_group32_swar_f32(
                &data[d_off + g * 16..d_off + g * 16 + 16],
                scale,
                &mut row_f32[g * 32..g * 32 + 32],
            );
        }
        if block_512 {
            block_fwht_512_f32_rows_in_place(&mut row_f32)?;
        } else {
            fwht_f32_rows_in_place(&mut row_f32, head_dim)?;
        }
        let dst = &mut out[r * head_dim..(r + 1) * head_dim];
        if to_f16 {
            for (o, &v) in dst.iter_mut().zip(row_f32.iter()) {
                let h = f32_to_f16(v);
                if f16_is_non_finite(h) {
                    return Err(Error::Validation(
                        "MKKV FWHT int4_g32 FP16 conversion overflowed to non-finite".into(),
                    ));
                }
                *o = h;
            }
        } else {
            for (o, &v) in dst.iter_mut().zip(row_f32.iter()) {
                let bf = f32_to_bf16(v);
                if bf16_is_non_finite(bf) {
                    return Err(Error::Validation(
                        "MKKV FWHT int4_g32 BF16 conversion overflowed to non-finite".into(),
                    ));
                }
                *o = bf;
            }
        }
    }
    Ok(out)
}

/// Dequantize a single `MkkvLayer` with explicit `scope` validation directly into finite
/// BF16 `(K, V)` `u16` bit vectors (`V` is empty for `MongrelKvScope::GenericMla`).
pub fn dequantize_mkkv_layer_with_scope_to_bf16(
    layer: &MkkvLayer,
    scope: MongrelKvScope,
    page_quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
) -> Result<(Vec<u16>, Vec<u16>)> {
    let eff_quant = layer.effective_quant(page_quant);
    let (exp_k_d, exp_v_d, exp_k_s, exp_v_s) =
        expected_layer_kv_lengths(scope, eff_quant, n_tokens, n_kv_heads, layer.head_dim)?;
    if layer.k_data.len() != exp_k_d
        || layer.v_data.len() != exp_v_d
        || layer.k_scales_f16.len() != exp_k_s
        || layer.v_scales_f16.len() != exp_v_s
    {
        return Err(Error::Validation(format!(
            "MKKV layer {} wire length mismatch for scope '{}' quant '{}'",
            layer.layer_id,
            scope.as_str(),
            eff_quant.as_str(),
        )));
    }
    let n_rows = (n_tokens as usize)
        .checked_mul(n_kv_heads as usize)
        .ok_or_else(|| Error::Validation("MKKV layer row count overflow".into()))?;
    let n_el = n_rows
        .checked_mul(layer.head_dim as usize)
        .ok_or_else(|| Error::Validation("MKKV layer element count overflow".into()))?;
    let k = match eff_quant {
        KvQuantKind::MlaInt4Group32Fwht => dequantize_int4_fwht_plane_to_u16(
            &layer.k_data,
            &layer.k_scales_f16,
            n_rows,
            layer.head_dim as usize,
            false,
            false,
        )?,
        KvQuantKind::MlaInt4Group32FwhtB512 => dequantize_int4_fwht_plane_to_u16(
            &layer.k_data,
            &layer.k_scales_f16,
            n_rows,
            layer.head_dim as usize,
            true,
            false,
        )?,
        _ => dequantize_mkkv_tensor_to_bf16(
            &layer.k_data,
            &layer.k_scales_f16,
            eff_quant.k_storage_quant(),
            n_el,
        )?,
    };
    let v = if scope == MongrelKvScope::GenericMla {
        Vec::new()
    } else {
        match eff_quant {
            KvQuantKind::KInt8VInt4Group32Fwht | KvQuantKind::KInt4VInt4Group32Fwht => {
                dequantize_int4_fwht_plane_to_u16(
                    &layer.v_data,
                    &layer.v_scales_f16,
                    n_rows,
                    layer.head_dim as usize,
                    false,
                    false,
                )?
            }
            _ => {
                let v_q = eff_quant.v_storage_quant().ok_or_else(|| {
                    Error::Validation(format!(
                        "MKKV layer {} quant '{}' has no V plane",
                        layer.layer_id,
                        eff_quant.as_str()
                    ))
                })?;
                dequantize_mkkv_tensor_to_bf16(&layer.v_data, &layer.v_scales_f16, v_q, n_el)?
            }
        }
    };
    Ok((k, v))
}

/// Dequantize a single `MkkvLayer` directly into finite BF16 `(K, V)` `u16` bit vectors
/// (`V` is empty for K-only MLA layers). Prefer [`dequantize_mkkv_layer_with_scope_to_bf16`]
/// when the enclosing [`MongrelKvScope`] is known.
pub fn dequantize_mkkv_layer_to_bf16(
    layer: &MkkvLayer,
    page_quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
) -> Result<(Vec<u16>, Vec<u16>)> {
    let eff_quant = layer.effective_quant(page_quant);
    let scope_hint = infer_standalone_layer_scope(layer, eff_quant);
    dequantize_mkkv_layer_with_scope_to_bf16(layer, scope_hint, page_quant, n_tokens, n_kv_heads)
}

/// Dequantize a single `MkkvLayer` with explicit `scope` validation directly into finite
/// FP16 `(K, V)` `u16` bit vectors (`V` is empty for `MongrelKvScope::GenericMla`).
pub fn dequantize_mkkv_layer_with_scope_to_f16(
    layer: &MkkvLayer,
    scope: MongrelKvScope,
    page_quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
) -> Result<(Vec<u16>, Vec<u16>)> {
    let eff_quant = layer.effective_quant(page_quant);
    let (exp_k_d, exp_v_d, exp_k_s, exp_v_s) =
        expected_layer_kv_lengths(scope, eff_quant, n_tokens, n_kv_heads, layer.head_dim)?;
    if layer.k_data.len() != exp_k_d
        || layer.v_data.len() != exp_v_d
        || layer.k_scales_f16.len() != exp_k_s
        || layer.v_scales_f16.len() != exp_v_s
    {
        return Err(Error::Validation(format!(
            "MKKV layer {} wire length mismatch for scope '{}' quant '{}'",
            layer.layer_id,
            scope.as_str(),
            eff_quant.as_str(),
        )));
    }
    let n_rows = (n_tokens as usize)
        .checked_mul(n_kv_heads as usize)
        .ok_or_else(|| Error::Validation("MKKV layer row count overflow".into()))?;
    let n_el = n_rows
        .checked_mul(layer.head_dim as usize)
        .ok_or_else(|| Error::Validation("MKKV layer element count overflow".into()))?;
    let k = match eff_quant {
        KvQuantKind::MlaInt4Group32Fwht => dequantize_int4_fwht_plane_to_u16(
            &layer.k_data,
            &layer.k_scales_f16,
            n_rows,
            layer.head_dim as usize,
            false,
            true,
        )?,
        KvQuantKind::MlaInt4Group32FwhtB512 => dequantize_int4_fwht_plane_to_u16(
            &layer.k_data,
            &layer.k_scales_f16,
            n_rows,
            layer.head_dim as usize,
            true,
            true,
        )?,
        _ => dequantize_mkkv_tensor_to_f16(
            &layer.k_data,
            &layer.k_scales_f16,
            eff_quant.k_storage_quant(),
            n_el,
        )?,
    };
    let v = if scope == MongrelKvScope::GenericMla {
        Vec::new()
    } else {
        match eff_quant {
            KvQuantKind::KInt8VInt4Group32Fwht | KvQuantKind::KInt4VInt4Group32Fwht => {
                dequantize_int4_fwht_plane_to_u16(
                    &layer.v_data,
                    &layer.v_scales_f16,
                    n_rows,
                    layer.head_dim as usize,
                    false,
                    true,
                )?
            }
            _ => {
                let v_q = eff_quant.v_storage_quant().ok_or_else(|| {
                    Error::Validation(format!(
                        "MKKV layer {} quant '{}' has no V plane",
                        layer.layer_id,
                        eff_quant.as_str()
                    ))
                })?;
                dequantize_mkkv_tensor_to_f16(&layer.v_data, &layer.v_scales_f16, v_q, n_el)?
            }
        }
    };
    Ok((k, v))
}

/// Dequantize a single `MkkvLayer` directly into finite FP16 `(K, V)` `u16` bit vectors
/// (`V` is empty for K-only MLA layers). Prefer [`dequantize_mkkv_layer_with_scope_to_f16`]
/// when the enclosing [`MongrelKvScope`] is known.
pub fn dequantize_mkkv_layer_to_f16(
    layer: &MkkvLayer,
    page_quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
) -> Result<(Vec<u16>, Vec<u16>)> {
    let eff_quant = layer.effective_quant(page_quant);
    let scope_hint = infer_standalone_layer_scope(layer, eff_quant);
    dequantize_mkkv_layer_with_scope_to_f16(layer, scope_hint, page_quant, n_tokens, n_kv_heads)
}

/// Dequantize all layers in an `MkkvPage` into finite FP32 `(layers_k, layers_v)`.
///
/// Enforces fail-closed `page.scope` validation, v1/v2 `quant` presence, and exact K/V wire
/// lengths (rejecting wrong-scope FWHT, non-MLA missing V, MLA non-empty V, and v2 `quant: None`).
pub fn dequantize_mkkv_page_to_f32(page: &MkkvPage) -> Result<DecodedMkkvPage> {
    if page.n_tokens == 0 || page.n_kv_heads == 0 {
        return Err(Error::Validation(
            "MKKV page n_tokens and n_kv_heads must be >= 1".into(),
        ));
    }
    if !page.is_mixed_v2 && !page.quant.is_v1_supported() {
        return Err(Error::Validation(format!(
            "MKKV v1 page quant '{}' is not supported in v1",
            page.quant.as_str()
        )));
    }
    let mut layers_k = Vec::with_capacity(page.layers.len());
    let mut layers_v = Vec::with_capacity(page.layers.len());
    for l in &page.layers {
        if page.is_mixed_v2 && l.quant.is_none() {
            return Err(Error::Validation(format!(
                "MKKV v2 layer {} is missing per-layer quant",
                l.layer_id
            )));
        }
        if !page.is_mixed_v2 {
            if let Some(lq) = l.quant {
                if lq != page.quant {
                    return Err(Error::Validation(format!(
                        "MKKV v1 layer {} quant '{}' disagrees with page quant '{}'",
                        l.layer_id,
                        lq.as_str(),
                        page.quant.as_str()
                    )));
                }
            }
        }
        let (k, v) = dequantize_mkkv_layer_with_scope_to_f32(
            l,
            page.scope,
            page.quant,
            page.n_tokens,
            page.n_kv_heads,
        )?;
        layers_k.push(k);
        layers_v.push(v);
    }
    Ok((layers_k, layers_v))
}
