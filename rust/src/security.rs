//! Fail-closed cryptographic verification, manifest provenance, path confinement,
//! bounded `O_NOFOLLOW` file loading, and prefix-cache isolation primitives.

use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::{
    hybrid::{HybridEnvelope, HYBRID_FINGERPRINT_BYTES},
    mkkv::{KvQuantKind, MkkvPage, MongrelKvScope, MKKV_MAX_GENERIC_LAYERS},
    Error, Result,
};

/// Upper bound on manifest JSON sidecar size (4 MiB).
pub const MAX_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
/// Canonical filename for base-model V/O basis fingerprint sidecars.
pub const BASE_FINGERPRINT_FILENAME: &str = "mindfall_base_fingerprint.json";
pub const BASE_FINGERPRINT_SCHEMA_V1: &str = "mindfall.base_vo_fingerprint.v1";
pub const BASE_FINGERPRINT_SCHEMA_V2: &str = "mindfall.base_vo_fingerprint.v2";
/// Reserved cache-salt prefix for MongrelKV-isolated prefix-cache entries.
pub const MONGRELKV_SALT_PREFIX: &str = "mongrelkv:";
/// Escape prefix applied to standard requests that attempt to spoof `mongrelkv:`.
pub const STANDARD_SALT_ESCAPE_PREFIX: &str = "standard:";

/// Compute standard IEEE-802.3 CRC32 over `bytes`.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    crc32fast::hash(bytes)
}

/// Compute raw 32-byte SHA-256 digest over `bytes`.
pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Encode bytes as lowercase hexadecimal.
pub fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = Vec::with_capacity(bytes.len() * 2);
    for &b in bytes {
        buf.push(HEX[(b >> 4) as usize]);
        buf.push(HEX[(b & 0x0F) as usize]);
    }
    String::from_utf8(buf).expect("HEX contains only ASCII")
}

/// Compute lowercase hexadecimal SHA-256 over `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    bytes_to_hex(&sha256_bytes(bytes))
}

/// Parse a 64-character hex string into a 32-byte SHA-256 digest.
pub fn parse_hex_32(hex: &str, label: &str) -> Result<[u8; HYBRID_FINGERPRINT_BYTES]> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 {
        return Err(Error::Security(format!(
            "{label} must be 64 hex chars, got {}",
            trimmed.len()
        )));
    }
    let mut out = [0u8; 32];
    let bytes = trimmed.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])
            .ok_or_else(|| Error::Security(format!("{label} contains non-hex char")))?;
        let lo = hex_nibble(bytes[2 * i + 1])
            .ok_or_else(|| Error::Security(format!("{label} contains non-hex char")))?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Constant-time byte-slice equality.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    bool::from(a.ct_eq(b))
}

fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid mutable reference to an initialized `u8`.
        unsafe { std::ptr::write_volatile(b, 0) };
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

/// Compute RFC 2104 HMAC-SHA256 as lowercase hex (rejecting empty keys and
/// zeroizing temporary key blocks/pads after computation).
pub fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> Result<String> {
    if key.is_empty() {
        return Err(Error::Security("HMAC-SHA256 key must not be empty".into()));
    }
    const BLOCK_SIZE: usize = 64;
    let mut k_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let hashed = Sha256::digest(key);
        k_block[..32].copy_from_slice(&hashed);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK_SIZE];
    let mut opad = [0x5Cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let mut inner_digest = [0u8; 32];
    inner_digest.copy_from_slice(&inner.finalize());

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let out = bytes_to_hex(&outer.finalize());

    zeroize_bytes(&mut k_block);
    zeroize_bytes(&mut ipad);
    zeroize_bytes(&mut opad);
    zeroize_bytes(&mut inner_digest);
    Ok(out)
}

/// Validate that a JSON byte slice contains no duplicate object keys at any nesting level
/// (including Unicode-escaped equivalent keys) and no trailing non-whitespace tokens.
fn reject_duplicate_json_keys(raw: &[u8]) -> Result<()> {
    struct NoDupJson;
    impl<'de> Deserialize<'de> for NoDupJson {
        fn deserialize<D: Deserializer<'de>>(
            deserializer: D,
        ) -> std::result::Result<Self, D::Error> {
            struct NoDupVisitor;
            impl<'de> Visitor<'de> for NoDupVisitor {
                type Value = NoDupJson;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("valid JSON value without duplicate object keys")
                }
                fn visit_bool<E>(self, _: bool) -> std::result::Result<Self::Value, E> {
                    Ok(NoDupJson)
                }
                fn visit_i64<E>(self, _: i64) -> std::result::Result<Self::Value, E> {
                    Ok(NoDupJson)
                }
                fn visit_u64<E>(self, _: u64) -> std::result::Result<Self::Value, E> {
                    Ok(NoDupJson)
                }
                fn visit_f64<E>(self, _: f64) -> std::result::Result<Self::Value, E> {
                    Ok(NoDupJson)
                }
                fn visit_str<E>(self, _: &str) -> std::result::Result<Self::Value, E> {
                    Ok(NoDupJson)
                }
                fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                    Ok(NoDupJson)
                }
                fn visit_seq<A: SeqAccess<'de>>(
                    self,
                    mut seq: A,
                ) -> std::result::Result<Self::Value, A::Error> {
                    while seq.next_element::<NoDupJson>()?.is_some() {}
                    Ok(NoDupJson)
                }
                fn visit_map<A: MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> std::result::Result<Self::Value, A::Error> {
                    let mut seen = HashSet::new();
                    while let Some(key) = map.next_key::<String>()? {
                        if !seen.insert(key.clone()) {
                            return Err(de::Error::custom(format!(
                                "duplicate JSON object key '{key}'"
                            )));
                        }
                        let _ = map.next_value::<NoDupJson>()?;
                    }
                    Ok(NoDupJson)
                }
            }
            deserializer.deserialize_any(NoDupVisitor)
        }
    }

    struct RootObjectNoDup;

    impl<'de> Deserialize<'de> for RootObjectNoDup {
        fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            struct RootVisitor;
            impl<'de> Visitor<'de> for RootVisitor {
                type Value = RootObjectNoDup;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a JSON object without duplicate keys")
                }
                fn visit_map<A: MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> std::result::Result<Self::Value, A::Error> {
                    let mut seen = HashSet::new();
                    while let Some(key) = map.next_key::<String>()? {
                        if !seen.insert(key.clone()) {
                            return Err(de::Error::custom(format!(
                                "duplicate JSON object key '{key}'"
                            )));
                        }
                        let _ = map.next_value::<NoDupJson>()?;
                    }
                    Ok(RootObjectNoDup)
                }
            }
            deserializer.deserialize_map(RootVisitor)
        }
    }

    let mut de = serde_json::Deserializer::from_slice(raw);
    RootObjectNoDup::deserialize(&mut de)
        .map_err(|e| Error::Security(format!("invalid JSON: {e}")))?;
    de.end()
        .map_err(|e| Error::Security(format!("trailing JSON bytes: {e}")))?;
    Ok(())
}

/// Compute combined `.raw` + latent page SHA-256 checksum:
/// `SHA256(raw || 0x01 || latent)` when `latent_opt` is `Some`, or `SHA256(raw || 0x00)`.
pub fn compute_combined_page_checksum(raw_bytes: &[u8], latent_opt: Option<&[u8]>) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw_bytes);
    if let Some(latent) = latent_opt {
        hasher.update([0x01]);
        hasher.update(latent);
    } else {
        hasher.update([0x00]);
    }
    bytes_to_hex(&hasher.finalize())
}

/// Immutable base-model V/O projection basis fingerprint (`mindfall_base_fingerprint.json`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaseFingerprint {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_name_or_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vo_basis_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_oscar_rv_folded: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_layers: Option<Vec<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_sha256: Option<String>,
}

impl BaseFingerprint {
    /// Validate `schema` and digest fields fail-closed.
    pub fn validate(&self, require_schema: bool) -> Result<()> {
        match self.schema.as_deref() {
            Some(BASE_FINGERPRINT_SCHEMA_V1 | BASE_FINGERPRINT_SCHEMA_V2) => {}
            Some(other) => {
                return Err(Error::Security(format!(
                    "unsupported base_fingerprint schema '{other}'"
                )));
            }
            None if require_schema => {
                return Err(Error::Security(
                    "base_fingerprint missing required schema field".into(),
                ));
            }
            None => {}
        }
        if let Some(ref vo) = self.vo_basis_sha256 {
            parse_hex_32(vo, "base_fingerprint.vo_basis_sha256")?;
        }
        if let Some(ref rot) = self.rotation_sha256 {
            parse_hex_32(rot, "base_fingerprint.rotation_sha256")?;
        }
        Ok(())
    }
}

/// Strictly parse a `BaseFingerprint` JSON payload (<= `MAX_MANIFEST_BYTES`,
/// no duplicate keys, no unknown fields, valid schema & 64-hex digests).
pub fn parse_base_fingerprint_json(raw: &[u8]) -> Result<BaseFingerprint> {
    if raw.len() > MAX_MANIFEST_BYTES {
        return Err(Error::Security(format!(
            "base_fingerprint JSON {} bytes exceeds MAX_MANIFEST_BYTES={MAX_MANIFEST_BYTES}",
            raw.len()
        )));
    }
    reject_duplicate_json_keys(raw)?;
    let fp: BaseFingerprint = serde_json::from_slice(raw)?;
    fp.validate(true)?;
    Ok(fp)
}

/// Read and validate a `mindfall_base_fingerprint.json` file (or directory containing one).
pub fn read_base_fingerprint_file(path: &Path) -> Result<BaseFingerprint> {
    let target = if path.is_dir() {
        path.join(BASE_FINGERPRINT_FILENAME)
    } else {
        path.to_path_buf()
    };
    let raw = read_bounded_regular_file(&target, MAX_MANIFEST_BYTES)?;
    parse_base_fingerprint_json(&raw)
}

/// Explicit `[mem:<id>]` chunk token span inside a packed `MKKV` page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MongrelKvChunkSpan {
    pub id: String,
    pub start: u32,
    pub end: u32,
}

/// Ordered constituent revision record for schema-2 composite pages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrderedRevision {
    pub memory_id: i64,
    pub revision_id: i64,
    pub lineage_id: i64,
    pub content_hash: String,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub repo_id: i64,
}

/// Canonical versioned page manifest matching Mindfall `MemoryPageManifest` field-for-field
/// so `serde_json::to_vec` produces byte-identical canonical HMAC signing bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryPageManifest {
    pub memory_id: i64,
    pub revision_id: i64,
    pub parent_id: Option<i64>,
    pub lineage_id: i64,
    pub principal_scope: (i64, i64),
    pub policy_generation: u64,
    pub transaction_generation: u64,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub content_hash: String,
    pub source_byte_ranges: Vec<(usize, usize)>,
    pub tokenizer_fingerprint: String,
    pub token_ids: Vec<u32>,
    pub byte_token_map: Vec<(usize, usize)>,
    pub embedder_fingerprint: String,
    pub representation_kind: String,
    pub model_fingerprint: String,
    pub adapter_fingerprint: Option<String>,
    pub layer_set: Vec<u16>,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub quantization: String,
    pub position_contract: String,
    pub payload_reference: String,
    pub checksum: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_hmac_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_schema: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ordered_revisions: Vec<OrderedRevision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_token_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_pos: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tmax: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub separator: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chunk_spans: Vec<MongrelKvChunkSpan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank0_chunk_id: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub chunk_layout_unknown: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constituent_memory_ids: Vec<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub captured_token_origin: Option<u32>,
    /// Optional base-model V/O basis provenance (skipped when `None` so frozen
    /// canonical Mindfall HMAC bytes remain byte-identical).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_fingerprint: Option<BaseFingerprint>,
}

/// Strictly parse a canonical `MemoryPageManifest` from UTF-8 JSON bytes
/// (<= `MAX_MANIFEST_BYTES`, rejecting duplicate JSON keys and unknown fields).
pub fn parse_manifest_json(raw: &[u8]) -> Result<MemoryPageManifest> {
    if raw.len() > MAX_MANIFEST_BYTES {
        return Err(Error::Security(format!(
            "manifest JSON {} bytes exceeds MAX_MANIFEST_BYTES={MAX_MANIFEST_BYTES}",
            raw.len()
        )));
    }
    reject_duplicate_json_keys(raw)?;
    let manifest: MemoryPageManifest = serde_json::from_slice(raw)?;
    if let Some(ref bfp) = manifest.base_fingerprint {
        bfp.validate(false)?;
    }
    Ok(manifest)
}

impl MemoryPageManifest {
    /// Canonical JSON bytes signed by HMAC-SHA256 (identical struct field order
    /// with `manifest_hmac_hex` cleared to `None`).
    pub fn canonical_signing_bytes(&self) -> Result<Vec<u8>> {
        let mut unsigned = self.clone();
        unsigned.manifest_hmac_hex = None;
        Ok(serde_json::to_vec(&unsigned)?)
    }

    /// Sign this manifest in place using RFC 2104 HMAC-SHA256.
    pub fn sign_hmac(&mut self, key: &[u8]) -> Result<()> {
        if key.is_empty() {
            return Err(Error::Security(
                "manifest HMAC key must not be empty".into(),
            ));
        }
        let msg = self.canonical_signing_bytes()?;
        self.manifest_hmac_hex = Some(hmac_sha256_hex(key, &msg)?);
        Ok(())
    }

    /// Verify `manifest_hmac_hex` in constant time; fails closed if absent or invalid.
    pub fn verify_hmac(&self, key: &[u8]) -> Result<()> {
        if key.is_empty() {
            return Err(Error::Security(
                "manifest HMAC key must not be empty".into(),
            ));
        }
        let Some(ref tag) = self.manifest_hmac_hex else {
            return Err(Error::Security(format!(
                "page {} missing required manifest_hmac_hex signature",
                self.payload_reference
            )));
        };
        let msg = self.canonical_signing_bytes()?;
        let expected = hmac_sha256_hex(key, &msg)?;
        let norm_tag = tag.trim().to_ascii_lowercase();
        if !constant_time_eq(norm_tag.as_bytes(), expected.as_bytes()) {
            return Err(Error::Security(format!(
                "page {} manifest HMAC-SHA256 authentication failed",
                self.payload_reference
            )));
        }
        Ok(())
    }

    /// Validate that `layer_set` matches `scope`.
    pub fn validate_mkkv_scope(&self, scope: MongrelKvScope) -> Result<()> {
        if scope.is_dynamic_layer_set() {
            if self.layer_set.is_empty()
                || self.layer_set.len() > MKKV_MAX_GENERIC_LAYERS
                || !self.layer_set.windows(2).all(|w| w[1] > w[0])
            {
                return Err(Error::Validation(format!(
                    "manifest layer_set {:?} is invalid for scope {} (expected 1..={MKKV_MAX_GENERIC_LAYERS} strictly ascending layer IDs)",
                    self.layer_set,
                    scope.as_str()
                )));
            }
            return Ok(());
        }
        let expected = scope.layer_ids();
        if self.layer_set.as_slice() != expected {
            return Err(Error::Validation(format!(
                "manifest layer_set {:?} does not match scope {} ({expected:?})",
                self.layer_set,
                scope.as_str()
            )));
        }
        Ok(())
    }
}

/// Fail-closed security verification policy applied before any page enters live KV caches.
#[derive(Clone, Default)]
pub struct PageSecurityPolicy {
    pub expected_crc32: Option<u32>,
    pub expected_sha256: Option<String>,
    pub expected_system_prompt_sha256: Option<String>,
    pub expected_base_fingerprint: Option<String>,
    pub expected_is_oscar_rv_folded: Option<bool>,
    pub expected_model_fingerprint: Option<String>,
    pub expected_tokenizer_fingerprint: Option<String>,
    pub expected_adapter_fingerprint: Option<String>,
    pub expected_prefix_token_sha256: Option<String>,
    pub manifest_hmac_key: Option<Vec<u8>>,
    pub require_manifest: bool,
    pub require_system_prompt_sha256: bool,
    pub require_base_fingerprint: bool,
    pub require_checksum: bool,
    pub require_complete_hybrid_contract: bool,
    pub expected_principal_scope: Option<(i64, i64)>,
    pub min_policy_generation: Option<u64>,
    pub min_transaction_generation: Option<u64>,
    pub current_unix_ts: Option<i64>,
}

impl fmt::Debug for PageSecurityPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PageSecurityPolicy")
            .field("expected_crc32", &self.expected_crc32)
            .field("expected_sha256", &self.expected_sha256)
            .field(
                "expected_system_prompt_sha256",
                &self.expected_system_prompt_sha256,
            )
            .field("expected_base_fingerprint", &self.expected_base_fingerprint)
            .field(
                "expected_is_oscar_rv_folded",
                &self.expected_is_oscar_rv_folded,
            )
            .field(
                "expected_model_fingerprint",
                &self.expected_model_fingerprint,
            )
            .field(
                "expected_tokenizer_fingerprint",
                &self.expected_tokenizer_fingerprint,
            )
            .field(
                "expected_adapter_fingerprint",
                &self.expected_adapter_fingerprint,
            )
            .field(
                "expected_prefix_token_sha256",
                &self.expected_prefix_token_sha256,
            )
            .field(
                "manifest_hmac_key",
                &self.manifest_hmac_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("require_manifest", &self.require_manifest)
            .field(
                "require_system_prompt_sha256",
                &self.require_system_prompt_sha256,
            )
            .field("require_base_fingerprint", &self.require_base_fingerprint)
            .field("require_checksum", &self.require_checksum)
            .field(
                "require_complete_hybrid_contract",
                &self.require_complete_hybrid_contract,
            )
            .field("expected_principal_scope", &self.expected_principal_scope)
            .field("min_policy_generation", &self.min_policy_generation)
            .field(
                "min_transaction_generation",
                &self.min_transaction_generation,
            )
            .field("current_unix_ts", &self.current_unix_ts)
            .finish()
    }
}

fn eq_hex_ct(actual: &str, expected: &str) -> bool {
    let a = actual.trim().to_ascii_lowercase();
    let e = expected.trim().to_ascii_lowercase();
    constant_time_eq(a.as_bytes(), e.as_bytes())
}

/// Verify raw page bytes, optional manifest, optional `.raw` sidecar, optional hybrid
/// envelope, and optional `MkkvPage` against `policy` (strict fail-closed provenance).
#[allow(clippy::too_many_arguments)]
pub fn verify_page_security(
    blob: &[u8],
    policy: &PageSecurityPolicy,
    manifest: Option<&MemoryPageManifest>,
    raw_sidecar_bytes: Option<&[u8]>,
    mkkv_page: Option<&MkkvPage>,
    hybrid_envelope: Option<&HybridEnvelope>,
    request_system_prompt_sha256: Option<&str>,
    request_base_fingerprint: Option<&str>,
) -> Result<()> {
    if let Some(exp_crc) = policy.expected_crc32 {
        let actual_crc = crc32_ieee(blob);
        if actual_crc != exp_crc {
            return Err(Error::Security(format!(
                "page CRC32 mismatch: actual 0x{actual_crc:08x} != expected 0x{exp_crc:08x}"
            )));
        }
    }
    if let Some(ref exp_sha) = policy.expected_sha256 {
        let actual_sha = sha256_hex(blob);
        if !eq_hex_ct(&actual_sha, exp_sha) {
            return Err(Error::Security("page SHA-256 digest mismatch".into()));
        }
    }

    if policy.require_manifest && manifest.is_none() {
        return Err(Error::Security(
            "page manifest is required by security policy but absent".into(),
        ));
    }

    // Manifest-level cryptographic & provenance checks.
    if let Some(m) = manifest {
        if m.enable_thinking == Some(true) {
            return Err(Error::Security(
                "manifest enable_thinking=true is forbidden (fail-closed)".into(),
            ));
        }
        if let Some(ref bfp) = m.base_fingerprint {
            bfp.validate(false)?;
        }
        let hmac_required = policy.manifest_hmac_key.is_some();
        if let Some(ref key) = policy.manifest_hmac_key {
            m.verify_hmac(key)?;
        }
        let require_page_binding = policy.require_checksum || hmac_required;
        if require_page_binding {
            if m.checksum.is_empty() || m.content_hash.is_empty() {
                return Err(Error::Security(
                    "authenticated / checksum-required manifest must bind non-empty content_hash and checksum to the page"
                        .into(),
                ));
            }
            parse_hex_32(&m.content_hash, "manifest.content_hash")?;
            parse_hex_32(&m.checksum, "manifest.checksum")?;
        }
        if !m.content_hash.is_empty() || !m.checksum.is_empty() {
            let raw = raw_sidecar_bytes.ok_or_else(|| {
                Error::Security(
                    "manifest declares content_hash/checksum but .raw sidecar bytes are missing"
                        .into(),
                )
            })?;
            // Single SHA-256 pass over `.raw`: clone mid-state only when both content_hash and checksum are checked.
            let mut raw_hasher = Sha256::new();
            raw_hasher.update(raw);
            if !m.content_hash.is_empty() {
                parse_hex_32(&m.content_hash, "manifest.content_hash")?;
                let raw_digest = raw_hasher.clone().finalize();
                if !eq_hex_ct(&bytes_to_hex(&raw_digest), &m.content_hash) {
                    return Err(Error::Security(
                        "manifest content_hash does not match .raw sidecar SHA-256".into(),
                    ));
                }
            }
            if !m.checksum.is_empty() {
                parse_hex_32(&m.checksum, "manifest.checksum")?;
                raw_hasher.update([0x01u8]);
                raw_hasher.update(blob);
                let combined_digest = raw_hasher.finalize();
                if !eq_hex_ct(&bytes_to_hex(&combined_digest), &m.checksum) {
                    return Err(Error::Security(
                        "manifest combined checksum does not match SHA256(raw || 0x01 || page)"
                            .into(),
                    ));
                }
            }
        }

        if let Some(exp_scope) = policy.expected_principal_scope {
            if m.principal_scope != exp_scope {
                return Err(Error::Security(format!(
                    "manifest principal_scope {:?} does not match authorized scope {exp_scope:?}",
                    m.principal_scope
                )));
            }
        }
        if let Some(min_pol) = policy.min_policy_generation {
            if m.policy_generation < min_pol {
                return Err(Error::Security(format!(
                    "manifest policy_generation {} < required {min_pol}",
                    m.policy_generation
                )));
            }
        }
        if let Some(min_tx) = policy.min_transaction_generation {
            if m.transaction_generation < min_tx {
                return Err(Error::Security(format!(
                    "manifest transaction_generation {} < required {min_tx}",
                    m.transaction_generation
                )));
            }
        }
        if let Some(now_ts) = policy.current_unix_ts {
            if now_ts < m.valid_from_ts || (m.valid_to_ts > 0 && now_ts > m.valid_to_ts) {
                return Err(Error::Security(format!(
                    "manifest validity window [{}, {}] excludes timestamp {now_ts}",
                    m.valid_from_ts, m.valid_to_ts
                )));
            }
        }

        if let Some(page) = mkkv_page {
            if !m.layer_set.is_empty() {
                m.validate_mkkv_scope(page.scope)?;
                let page_lids: Vec<u16> = page.layers.iter().map(|l| l.layer_id).collect();
                if m.layer_set != page_lids {
                    return Err(Error::Security(format!(
                        "manifest layer_set {:?} does not match binary payload layers {page_lids:?}",
                        m.layer_set
                    )));
                }
            }
            let quant_matches = m.quantization.is_empty()
                || m.quantization == page.effective_quant_str()
                || (m.quantization == "none"
                    && !page.is_mixed_v2
                    && page.quant == KvQuantKind::Bf16);
            if !quant_matches {
                return Err(Error::Security(format!(
                    "manifest quantization '{}' != page '{}'",
                    m.quantization,
                    page.effective_quant_str()
                )));
            }
        }
        if let Some(env) = hybrid_envelope {
            if let Some(origin) = m.captured_token_origin {
                if origin != 0 {
                    return Err(Error::Security(format!(
                        "hybrid manifest captured_token_origin ({origin}) must be 0"
                    )));
                }
            }
            if let Some(n_pos) = m.n_pos {
                if n_pos != env.n_pos {
                    return Err(Error::Security(format!(
                        "manifest n_pos ({n_pos}) != hybrid envelope n_pos ({})",
                        env.n_pos
                    )));
                }
            }
            if let Some(tmax) = m.tmax {
                if tmax != env.tmax {
                    return Err(Error::Security(format!(
                        "manifest tmax ({tmax}) != hybrid envelope tmax ({})",
                        env.tmax
                    )));
                }
            }
            if let Some(ref psha) = m.prefix_token_sha256 {
                let env_psha = bytes_to_hex(&env.prefix_token_sha256);
                if !eq_hex_ct(&env_psha, psha) {
                    return Err(Error::Security(
                        "manifest prefix_token_sha256 != hybrid envelope prefix_token_sha256"
                            .into(),
                    ));
                }
            }
        }
    } else if policy.manifest_hmac_key.is_some()
        || policy.require_checksum
        || policy.expected_principal_scope.is_some()
        || policy.min_policy_generation.is_some()
        || policy.min_transaction_generation.is_some()
        || policy.current_unix_ts.is_some()
    {
        return Err(Error::Security(
            "manifest required for HMAC / checksum / authorization verification but absent".into(),
        ));
    }

    // Mandatory page-manifest provenance for system_prompt_sha256: a caller echoing
    // expected_system_prompt_sha256 without manifest provenance MUST fail closed.
    let need_sys =
        policy.require_system_prompt_sha256 || policy.expected_system_prompt_sha256.is_some();
    let manifest_sys = manifest.and_then(|m| m.system_prompt_sha256.as_deref());
    if let Some(m_sys) = manifest_sys {
        parse_hex_32(m_sys, "manifest.system_prompt_sha256")?;
    }
    if need_sys {
        let Some(m_sys) = manifest_sys else {
            return Err(Error::Security(
                "system_prompt_sha256 verification requires page manifest provenance".into(),
            ));
        };
        if let Some(ref exp) = policy.expected_system_prompt_sha256 {
            parse_hex_32(exp, "expected_system_prompt_sha256")?;
            if !eq_hex_ct(m_sys, exp) {
                return Err(Error::Security(
                    "manifest system_prompt_sha256 does not match policy".into(),
                ));
            }
        }
        if let Some(req_sys) = request_system_prompt_sha256 {
            parse_hex_32(req_sys, "request_system_prompt_sha256")?;
            if !eq_hex_ct(req_sys, m_sys) {
                return Err(Error::Security(
                    "request system_prompt_sha256 does not match manifest".into(),
                ));
            }
        }
    } else if let (Some(req_sys), Some(m_sys)) = (request_system_prompt_sha256, manifest_sys) {
        parse_hex_32(req_sys, "request_system_prompt_sha256")?;
        if !eq_hex_ct(req_sys, m_sys) {
            return Err(Error::Security(
                "request system_prompt_sha256 does not match manifest".into(),
            ));
        }
    }

    // Mandatory page-manifest provenance for base_fingerprint / vo_basis_sha256.
    let need_bfp = policy.require_base_fingerprint
        || policy.expected_base_fingerprint.is_some()
        || policy.expected_is_oscar_rv_folded.is_some();
    let manifest_bfp = manifest.and_then(|m| m.base_fingerprint.as_ref());
    if need_bfp {
        let Some(bfp) = manifest_bfp else {
            return Err(Error::Security(
                "base_fingerprint verification requires page manifest provenance".into(),
            ));
        };
        if policy.require_base_fingerprint || policy.expected_base_fingerprint.is_some() {
            let Some(ref vo) = bfp.vo_basis_sha256 else {
                return Err(Error::Security(
                    "page manifest base_fingerprint missing vo_basis_sha256".into(),
                ));
            };
            parse_hex_32(vo, "manifest.base_fingerprint.vo_basis_sha256")?;
            if let Some(ref exp) = policy.expected_base_fingerprint {
                parse_hex_32(exp, "expected_base_fingerprint")?;
                if !eq_hex_ct(vo, exp) {
                    return Err(Error::Security(
                        "manifest vo_basis_sha256 does not match policy base_fingerprint".into(),
                    ));
                }
            }
            if let Some(req_bfp) = request_base_fingerprint {
                parse_hex_32(req_bfp, "request_base_fingerprint")?;
                if !eq_hex_ct(req_bfp, vo) {
                    return Err(Error::Security(
                        "request base_fingerprint does not match manifest vo_basis_sha256".into(),
                    ));
                }
            }
        }
        if let Some(exp_folded) = policy.expected_is_oscar_rv_folded {
            if bfp.is_oscar_rv_folded != Some(exp_folded) {
                return Err(Error::Security(format!(
                    "manifest is_oscar_rv_folded ({:?}) != expected Some({exp_folded})",
                    bfp.is_oscar_rv_folded
                )));
            }
        }
    } else if let (Some(req_bfp), Some(vo)) = (
        request_base_fingerprint,
        manifest_bfp.and_then(|b| b.vo_basis_sha256.as_deref()),
    ) {
        parse_hex_32(req_bfp, "request_base_fingerprint")?;
        if !eq_hex_ct(req_bfp, vo) {
            return Err(Error::Security(
                "request base_fingerprint does not match manifest vo_basis_sha256".into(),
            ));
        }
    }

    // Hybrid envelope fingerprint checks (model / tokenizer / adapter / prefix_token_sha256).
    if let Some(env) = hybrid_envelope {
        if policy.require_complete_hybrid_contract
            && (policy.expected_model_fingerprint.is_none()
                || policy.expected_tokenizer_fingerprint.is_none()
                || policy.expected_adapter_fingerprint.is_none()
                || policy.expected_prefix_token_sha256.is_none())
        {
            return Err(Error::Security(
                "complete hybrid serving contract requires expected model, tokenizer, adapter, and prefix_token_sha256 digests"
                    .into(),
            ));
        }
        if let Some(ref exp_model) = policy.expected_model_fingerprint {
            let exp_bytes = parse_hex_32(exp_model, "expected_model_fingerprint")?;
            if !constant_time_eq(&env.model_fingerprint, &exp_bytes) {
                return Err(Error::Security(
                    "hybrid envelope model_fingerprint mismatch".into(),
                ));
            }
        }
        if let Some(ref exp_tok) = policy.expected_tokenizer_fingerprint {
            let exp_bytes = parse_hex_32(exp_tok, "expected_tokenizer_fingerprint")?;
            if !constant_time_eq(&env.tokenizer_fingerprint, &exp_bytes) {
                return Err(Error::Security(
                    "hybrid envelope tokenizer_fingerprint mismatch".into(),
                ));
            }
        }
        if let Some(ref exp_adp) = policy.expected_adapter_fingerprint {
            let exp_bytes = parse_hex_32(exp_adp, "expected_adapter_fingerprint")?;
            if !constant_time_eq(&env.adapter_fingerprint, &exp_bytes) {
                return Err(Error::Security(
                    "hybrid envelope adapter_fingerprint mismatch".into(),
                ));
            }
        }
        if let Some(ref exp_pre) = policy.expected_prefix_token_sha256 {
            let exp_bytes = parse_hex_32(exp_pre, "expected_prefix_token_sha256")?;
            if !constant_time_eq(&env.prefix_token_sha256, &exp_bytes) {
                return Err(Error::Security(
                    "hybrid envelope prefix_token_sha256 mismatch".into(),
                ));
            }
        }
    } else if let Some(m) = manifest {
        if let Some(ref exp_model) = policy.expected_model_fingerprint {
            if m.model_fingerprint.is_empty()
                || !constant_time_eq(m.model_fingerprint.as_bytes(), exp_model.as_bytes())
            {
                return Err(Error::Security(
                    "manifest model_fingerprint mismatch".into(),
                ));
            }
        }
        if let Some(ref exp_tok) = policy.expected_tokenizer_fingerprint {
            if m.tokenizer_fingerprint.is_empty()
                || !constant_time_eq(m.tokenizer_fingerprint.as_bytes(), exp_tok.as_bytes())
            {
                return Err(Error::Security(
                    "manifest tokenizer_fingerprint mismatch".into(),
                ));
            }
        }
        if let Some(ref exp_adp) = policy.expected_adapter_fingerprint {
            let Some(ref actual) = m.adapter_fingerprint else {
                return Err(Error::Security(
                    "manifest missing required adapter_fingerprint".into(),
                ));
            };
            if !constant_time_eq(actual.as_bytes(), exp_adp.as_bytes()) {
                return Err(Error::Security(
                    "manifest adapter_fingerprint mismatch".into(),
                ));
            }
        }
        if let Some(ref exp_pre) = policy.expected_prefix_token_sha256 {
            let Some(ref actual) = m.prefix_token_sha256 else {
                return Err(Error::Security(
                    "manifest missing required prefix_token_sha256".into(),
                ));
            };
            if !eq_hex_ct(actual, exp_pre) {
                return Err(Error::Security(
                    "manifest prefix_token_sha256 mismatch".into(),
                ));
            }
        }
    } else if policy.expected_model_fingerprint.is_some()
        || policy.expected_tokenizer_fingerprint.is_some()
        || policy.expected_adapter_fingerprint.is_some()
        || policy.expected_prefix_token_sha256.is_some()
    {
        return Err(Error::Security(
            "model/tokenizer/adapter/prefix fingerprint verification requires a hybrid envelope or page manifest"
                .into(),
        ));
    }

    Ok(())
}

fn validate_relative_components<'a>(rel_str: &'a str, label: &str) -> Result<Vec<&'a str>> {
    if rel_str.is_empty()
        || rel_str.contains('\0')
        || rel_str.contains('\\')
        || rel_str.starts_with('~')
        || rel_str.starts_with('/')
        || rel_str.ends_with('/')
    {
        return Err(Error::Security(format!(
            "invalid confined relative path '{label}'"
        )));
    }
    let mut parts = Vec::new();
    for seg in rel_str.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(Error::Security(format!(
                "disallowed path segment '{seg}' in '{label}'"
            )));
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return Err(Error::Security(format!(
            "confined path '{label}' has no filename"
        )));
    }
    Ok(parts)
}

fn read_open_regular_file(file: File, max_bytes: usize, label: &str) -> Result<Vec<u8>> {
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(Error::Security(format!("'{label}' is not a regular file")));
    }
    if meta.len() > max_bytes as u64 {
        return Err(Error::Security(format!(
            "file '{label}' size {} exceeds max_bytes={max_bytes}",
            meta.len()
        )));
    }
    let limit = (max_bytes as u64).saturating_add(1);
    let mut buf = Vec::with_capacity(meta.len().min(max_bytes as u64) as usize);
    file.take(limit).read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        return Err(Error::Security(format!(
            "file '{label}' exceeded max_bytes={max_bytes} while reading"
        )));
    }
    Ok(buf)
}

#[cfg(unix)]
fn open_confined_parent_in_root(
    root: &Path,
    parts: &[&str],
) -> Result<Option<(std::os::unix::io::OwnedFd, String)>> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd};

    if parts.is_empty() {
        return Ok(None);
    }
    let c_root = CString::new(root.as_os_str().as_bytes())
        .map_err(|_| Error::Security("allowed_dir contains NUL byte".into()))?;
    let dir_flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC;
    // Open trusted root directly (no realpath-then-reopen race on intermediate components).
    let root_fd = unsafe { libc::open(c_root.as_ptr(), dir_flags) };
    if root_fd < 0 {
        return Ok(None);
    }
    let mut cur_fd = unsafe { OwnedFd::from_raw_fd(root_fd) };

    for &part in &parts[..parts.len() - 1] {
        let c_part = CString::new(part.as_bytes())
            .map_err(|_| Error::Security("path component contains NUL byte".into()))?;
        let next_fd = unsafe {
            libc::openat(
                cur_fd.as_raw_fd(),
                c_part.as_ptr(),
                dir_flags | libc::O_NOFOLLOW,
            )
        };
        if next_fd < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOENT) {
                return Ok(None);
            }
            return Err(Error::Security(format!(
                "confined traversal failed at component '{part}': {err}"
            )));
        }
        cur_fd = unsafe { OwnedFd::from_raw_fd(next_fd) };
    }
    Ok(Some((cur_fd, parts[parts.len() - 1].to_string())))
}

#[cfg(unix)]
fn open_leaf_in_dirfd(parent_fd: &std::os::unix::io::OwnedFd, leaf: &str) -> Result<Option<File>> {
    use std::ffi::CString;
    use std::os::unix::io::{AsRawFd, FromRawFd};

    let c_leaf = CString::new(leaf.as_bytes())
        .map_err(|_| Error::Security("leaf filename contains NUL byte".into()))?;
    let leaf_flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
    let leaf_fd = unsafe { libc::openat(parent_fd.as_raw_fd(), c_leaf.as_ptr(), leaf_flags) };
    if leaf_fd < 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOENT) {
            return Ok(None);
        }
        return Err(Error::Security(format!(
            "confined open failed at leaf '{leaf}': {err}"
        )));
    }
    let file = unsafe { File::from_raw_fd(leaf_fd) };
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(Error::Security(format!(
            "confined leaf '{leaf}' is not a regular file"
        )));
    }
    Ok(Some(file))
}

#[cfg(unix)]
fn open_confined_in_root(root: &Path, parts: &[&str]) -> Result<Option<File>> {
    let Some((parent_fd, leaf)) = open_confined_parent_in_root(root, parts)? else {
        return Ok(None);
    };
    open_leaf_in_dirfd(&parent_fd, &leaf)
}

/// Page bytes plus sibling `.manifest.json` and `.raw` sidecars loaded atomically
/// relative to a single descriptor-pinned parent directory `fd` (`spec/SECURITY.md §4`).
#[derive(Debug, Clone)]
pub struct ConfinedPageBundle {
    pub page_bytes: Vec<u8>,
    pub manifest_json: Option<Vec<u8>>,
    pub raw_bytes: Option<Vec<u8>>,
}

#[cfg(unix)]
fn read_bundle_in_root(
    root: &Path,
    parts: &[&str],
    max_page_bytes: usize,
) -> Result<Option<ConfinedPageBundle>> {
    let Some((parent_fd, leaf)) = open_confined_parent_in_root(root, parts)? else {
        return Ok(None);
    };
    let Some(page_file) = open_leaf_in_dirfd(&parent_fd, &leaf)? else {
        return Ok(None);
    };
    let page_bytes = read_open_regular_file(page_file, max_page_bytes, &leaf)?;

    let stem = Path::new(&leaf)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(&leaf);

    let raw_name = format!("{stem}.raw");
    let raw_bytes = match open_leaf_in_dirfd(&parent_fd, &raw_name)? {
        Some(f) => Some(read_open_regular_file(f, max_page_bytes, &raw_name)?),
        None => None,
    };

    let primary_manifest = format!("{stem}.manifest.json");
    let fallback_manifest = format!("{leaf}.manifest.json");
    let manifest_json = match open_leaf_in_dirfd(&parent_fd, &primary_manifest)? {
        Some(f) => Some(read_open_regular_file(
            f,
            MAX_MANIFEST_BYTES,
            &primary_manifest,
        )?),
        None => match open_leaf_in_dirfd(&parent_fd, &fallback_manifest)? {
            Some(f) => Some(read_open_regular_file(
                f,
                MAX_MANIFEST_BYTES,
                &fallback_manifest,
            )?),
            None => None,
        },
    };

    Ok(Some(ConfinedPageBundle {
        page_bytes,
        manifest_json,
        raw_bytes,
    }))
}

/// TOCTOU-free confined page bundle loader reading the page, sibling `.manifest.json`,
/// and `.raw` sidecar relative to a single pinned parent directory `fd` (`spec/SECURITY.md §4`).
pub fn read_confined_page_bundle(
    raw_path: &Path,
    allowed_dirs: &[PathBuf],
    max_page_bytes: usize,
) -> Result<ConfinedPageBundle> {
    if allowed_dirs.is_empty() {
        return Err(Error::Security(
            "disk page loading disabled: allowed_dirs is empty".into(),
        ));
    }
    let path_str = raw_path
        .to_str()
        .ok_or_else(|| Error::Security("path is not valid UTF-8".into()))?;
    if path_str.is_empty()
        || path_str.contains('\0')
        || path_str.contains('\\')
        || path_str.starts_with('~')
        || path_str.ends_with('/')
    {
        return Err(Error::Security(format!(
            "invalid confined path '{path_str}'"
        )));
    }
    #[cfg(unix)]
    {
        if raw_path.is_absolute() {
            for allowed in allowed_dirs {
                let mut candidates = vec![allowed.clone()];
                if let Ok(c) = fs::canonicalize(allowed) {
                    if c != *allowed {
                        candidates.push(c);
                    }
                }
                for root in &candidates {
                    if let Ok(rel) = raw_path.strip_prefix(root) {
                        let rel_s = rel.to_str().ok_or_else(|| {
                            Error::Security("relative path is not valid UTF-8".into())
                        })?;
                        let parts = validate_relative_components(rel_s, path_str)?;
                        if let Some(bundle) = read_bundle_in_root(allowed, &parts, max_page_bytes)?
                        {
                            return Ok(bundle);
                        }
                    }
                }
            }
            return Err(Error::Security(format!(
                "path '{path_str}' escapes or is not found inside allowed_dirs"
            )));
        }

        let parts = validate_relative_components(path_str, path_str)?;
        for allowed in allowed_dirs {
            if let Some(bundle) = read_bundle_in_root(allowed, &parts, max_page_bytes)? {
                return Ok(bundle);
            }
        }
        Err(Error::Security(format!(
            "path '{path_str}' not found inside allowed_dirs"
        )))
    }
    #[cfg(not(unix))]
    {
        let _ = (raw_path, allowed_dirs, max_page_bytes, path_str);
        Err(Error::Security(
            "descriptor-pinned O_NOFOLLOW confinement requires a POSIX platform".into(),
        ))
    }
}

/// TOCTOU-free descriptor-pinned file open strictly inside `allowed_dirs`.
///
/// Opens each trusted root directly (`O_DIRECTORY | O_CLOEXEC`) and walks every
/// component with `openat(..., O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC)` and leaf
/// `openat(..., O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)`, verifying `S_ISREG` via `fstat`.
pub fn open_confined_regular_file(raw_path: &Path, allowed_dirs: &[PathBuf]) -> Result<File> {
    if allowed_dirs.is_empty() {
        return Err(Error::Security(
            "disk page loading disabled: allowed_dirs is empty".into(),
        ));
    }
    let path_str = raw_path
        .to_str()
        .ok_or_else(|| Error::Security("path is not valid UTF-8".into()))?;
    if path_str.is_empty()
        || path_str.contains('\0')
        || path_str.contains('\\')
        || path_str.starts_with('~')
        || path_str.ends_with('/')
    {
        return Err(Error::Security(format!(
            "invalid confined path '{path_str}'"
        )));
    }

    #[cfg(unix)]
    {
        if raw_path.is_absolute() {
            for allowed in allowed_dirs {
                let mut candidates = vec![allowed.clone()];
                if let Ok(c) = fs::canonicalize(allowed) {
                    if c != *allowed {
                        candidates.push(c);
                    }
                }
                for root in &candidates {
                    if let Ok(rel) = raw_path.strip_prefix(root) {
                        let rel_s = rel.to_str().ok_or_else(|| {
                            Error::Security("relative path is not valid UTF-8".into())
                        })?;
                        let parts = validate_relative_components(rel_s, path_str)?;
                        if let Some(f) = open_confined_in_root(allowed, &parts)? {
                            return Ok(f);
                        }
                    }
                }
            }
            return Err(Error::Security(format!(
                "path '{path_str}' escapes or is not found inside allowed_dirs"
            )));
        }

        let parts = validate_relative_components(path_str, path_str)?;
        for allowed in allowed_dirs {
            if let Some(f) = open_confined_in_root(allowed, &parts)? {
                return Ok(f);
            }
        }
        Err(Error::Security(format!(
            "path '{path_str}' not found inside allowed_dirs"
        )))
    }
    #[cfg(not(unix))]
    {
        let _ = (raw_path, allowed_dirs, path_str);
        Err(Error::Security(
            "descriptor-pinned O_NOFOLLOW confinement requires a POSIX platform".into(),
        ))
    }
}

/// TOCTOU-free confined regular file read (bounded to `max_bytes`).
pub fn read_confined_file(
    raw_path: &Path,
    allowed_dirs: &[PathBuf],
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let label = raw_path.display().to_string();
    let file = open_confined_regular_file(raw_path, allowed_dirs)?;
    read_open_regular_file(file, max_bytes, &label)
}

/// Resolve `raw_path` strictly inside one of `allowed_dirs`, rejecting NUL bytes,
/// `..`/`.` components, backslashes, trailing slashes, symlinks, and escaping paths.
///
/// NOTE: Prefer [`open_confined_regular_file`] or [`read_confined_file`] whenever
/// opening untrusted paths to avoid intermediate-directory TOCTOU races.
pub fn resolve_confined_path(raw_path: &Path, allowed_dirs: &[PathBuf]) -> Result<PathBuf> {
    if allowed_dirs.is_empty() {
        return Err(Error::Security(
            "disk page loading disabled: allowed_dirs is empty".into(),
        ));
    }
    let path_str = raw_path
        .to_str()
        .ok_or_else(|| Error::Security("path is not valid UTF-8".into()))?;
    if path_str.is_empty()
        || path_str.contains('\0')
        || path_str.contains('\\')
        || path_str.starts_with('~')
        || path_str.ends_with('/')
    {
        return Err(Error::Security(format!(
            "invalid confined path '{path_str}'"
        )));
    }
    for comp in raw_path.components() {
        if matches!(comp, Component::ParentDir | Component::CurDir) {
            return Err(Error::Security(format!(
                "path traversal/relative segment rejected in '{path_str}'"
            )));
        }
    }

    let mut root_pairs: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(allowed_dirs.len());
    for d in allowed_dirs {
        if let Ok(c) = fs::canonicalize(d) {
            if c.is_dir() {
                root_pairs.push((d.clone(), c));
            }
        }
    }
    if root_pairs.is_empty() {
        return Err(Error::Security(
            "no valid canonical directory in allowed_dirs".into(),
        ));
    }

    let walk_no_symlinks = |root: &Path, rel: &Path| -> Result<Option<PathBuf>> {
        let rel_s = rel
            .to_str()
            .ok_or_else(|| Error::Security("relative path is not valid UTF-8".into()))?;
        let parts = validate_relative_components(rel_s, path_str)?;
        let mut cur = root.to_path_buf();
        for part in parts {
            cur.push(part);
            let Ok(lmeta) = fs::symlink_metadata(&cur) else {
                return Ok(None);
            };
            if lmeta.file_type().is_symlink() {
                return Err(Error::Security(format!(
                    "symlinks are forbidden for confined page path '{path_str}'"
                )));
            }
        }
        let Ok(resolved) = fs::canonicalize(&cur) else {
            return Ok(None);
        };
        if resolved != cur || !resolved.starts_with(root) {
            return Err(Error::Security(format!(
                "resolved path '{}' escapes allowed directories",
                resolved.display()
            )));
        }
        Ok(Some(resolved))
    };

    if raw_path.is_absolute() {
        for (raw_root, canon_root) in &root_pairs {
            if let Ok(rel) = raw_path.strip_prefix(canon_root) {
                if let Some(found) = walk_no_symlinks(canon_root, rel)? {
                    return Ok(found);
                }
            } else if let Ok(rel) = raw_path.strip_prefix(raw_root) {
                if let Some(found) = walk_no_symlinks(canon_root, rel)? {
                    return Ok(found);
                }
            }
        }
        return Err(Error::Security(format!(
            "path '{path_str}' escapes or is not found inside allowed_dirs"
        )));
    }

    for (_, canon_root) in &root_pairs {
        if let Some(found) = walk_no_symlinks(canon_root, raw_path)? {
            return Ok(found);
        }
    }

    Err(Error::Security(format!(
        "path '{path_str}' not found inside allowed_dirs"
    )))
}

/// Open `path` with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` (Unix), verify `S_ISREG`
/// on the open descriptor, and read at most `max_bytes` bytes (failing closed on
/// FIFOs, symlinks, non-regular files, or oversized files without blocking).
pub fn read_bounded_regular_file(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
    }
    let file = opts.open(path).map_err(|e| {
        Error::Security(format!(
            "failed to open regular file '{}': {e}",
            path.display()
        ))
    })?;
    read_open_regular_file(file, max_bytes, &path.display().to_string())
}

/// Compute a cryptographic prefix-cache isolation salt (`mongrelkv:<sha256>`)
/// binding tenant ID, page digests, offsets, `system_prompt_sha256`, and `base_fingerprint`,
/// failing closed if any delimiter-separated field contains an embedded NUL (`\0`).
pub fn try_compute_prefix_cache_isolation_salt(
    tenant_id: &str,
    page_sha256s: &[&str],
    system_prompt_sha256: Option<&str>,
    base_fingerprint: Option<&str>,
    pos_offset: u32,
) -> Result<String> {
    if tenant_id.contains('\0') {
        return Err(Error::Security(
            "cache salt tenant_id must not contain NUL bytes".into(),
        ));
    }
    let norm_sys = match system_prompt_sha256 {
        Some(s) => {
            if s.contains('\0') {
                return Err(Error::Security(
                    "cache salt system_prompt_sha256 must not contain NUL bytes".into(),
                ));
            }
            s.trim().to_ascii_lowercase()
        }
        None => String::new(),
    };
    let norm_bfp = match base_fingerprint {
        Some(s) => {
            if s.contains('\0') {
                return Err(Error::Security(
                    "cache salt base_fingerprint must not contain NUL bytes".into(),
                ));
            }
            s.trim().to_ascii_lowercase()
        }
        None => String::new(),
    };
    let mut hasher = Sha256::new();
    hasher.update(b"mongrelkv:salt_v1:");
    hasher.update(tenant_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(pos_offset.to_le_bytes());
    hasher.update(b"\0");
    hasher.update(norm_sys.as_bytes());
    hasher.update(b"\0");
    hasher.update(norm_bfp.as_bytes());
    for sha in page_sha256s {
        if sha.contains('\0') {
            return Err(Error::Security(
                "cache salt page_sha256 must not contain NUL bytes".into(),
            ));
        }
        hasher.update(b"\0");
        hasher.update(sha.trim().to_ascii_lowercase().as_bytes());
    }
    Ok(format!(
        "{MONGRELKV_SALT_PREFIX}{}",
        bytes_to_hex(&hasher.finalize())
    ))
}

/// Compute a cryptographic prefix-cache isolation salt (`mongrelkv:<sha256>`).
///
/// Panics if any input contains an embedded NUL byte; prefer
/// [`try_compute_prefix_cache_isolation_salt`] for untrusted inputs.
pub fn compute_prefix_cache_isolation_salt(
    tenant_id: &str,
    page_sha256s: &[&str],
    system_prompt_sha256: Option<&str>,
    base_fingerprint: Option<&str>,
    pos_offset: u32,
) -> String {
    try_compute_prefix_cache_isolation_salt(
        tenant_id,
        page_sha256s,
        system_prompt_sha256,
        base_fingerprint,
        pos_offset,
    )
    .expect("prefix-cache isolation salt inputs must not contain NUL bytes")
}

/// Escape any standard request `cache_salt` that attempts to spoof `mongrelkv:`.
pub fn escape_standard_cache_salt(salt: &str) -> String {
    if salt.starts_with(MONGRELKV_SALT_PREFIX) {
        format!("{STANDARD_SALT_ESCAPE_PREFIX}{salt}")
    } else {
        salt.to_string()
    }
}

#[cfg(test)]
mod p1_security_tests {
    use super::*;

    #[test]
    fn reject_top_level_json_array_and_read_single_dirfd_bundle() {
        assert!(parse_manifest_json(b"[1, 2, 3]").is_err());
        assert!(parse_base_fingerprint_json(b"[]").is_err());

        let tmp = std::env::temp_dir().join(format!("mk_bundle_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("sub")).unwrap();
        fs::write(tmp.join("sub/doc.mkkv"), b"PAGE").unwrap();
        fs::write(tmp.join("sub/doc.raw"), b"RAW").unwrap();
        fs::write(tmp.join("sub/doc.manifest.json"), b"{}").unwrap();

        let bundle =
            read_confined_page_bundle(Path::new("sub/doc.mkkv"), std::slice::from_ref(&tmp), 1024)
                .unwrap();
        assert_eq!(bundle.page_bytes, b"PAGE");
        assert_eq!(bundle.raw_bytes.as_deref(), Some(&b"RAW"[..]));
        assert_eq!(bundle.manifest_json.as_deref(), Some(&b"{}"[..]));

        let _ = fs::remove_dir_all(&tmp);
    }
}
