//! Fail-closed cryptographic verification, manifest provenance, path confinement,
//! bounded `O_NOFOLLOW` file loading, and prefix-cache isolation primitives.

use std::fs::{self, OpenOptions};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::{
    hybrid::{HybridEnvelope, HYBRID_FINGERPRINT_BYTES},
    mkkv::{KvQuantKind, MkkvPage, MongrelKvScope},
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

/// Compute RFC 2104 HMAC-SHA256 as lowercase hex (matches Mindfall `ledger::hmac_sha256_hex`).
pub fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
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
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    bytes_to_hex(&outer.finalize())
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

/// Read and validate a `mindfall_base_fingerprint.json` file (or directory containing one).
pub fn read_base_fingerprint_file(path: &Path) -> Result<BaseFingerprint> {
    let target = if path.is_dir() {
        path.join(BASE_FINGERPRINT_FILENAME)
    } else {
        path.to_path_buf()
    };
    let raw = read_bounded_regular_file(&target, MAX_MANIFEST_BYTES)?;
    let fp: BaseFingerprint = serde_json::from_slice(&raw)?;
    if let Some(ref schema) = fp.schema {
        if schema != BASE_FINGERPRINT_SCHEMA_V1 && schema != BASE_FINGERPRINT_SCHEMA_V2 {
            return Err(Error::Security(format!(
                "unsupported base_fingerprint schema '{schema}'"
            )));
        }
    }
    Ok(fp)
}

/// Explicit `[mem:<id>]` chunk token span inside a packed `MKKV` page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MongrelKvChunkSpan {
    pub id: String,
    pub start: u32,
    pub end: u32,
}

/// Ordered constituent revision record for schema-2 composite pages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
        self.manifest_hmac_hex = Some(hmac_sha256_hex(key, &msg));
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
        let expected = hmac_sha256_hex(key, &msg);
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
#[derive(Debug, Clone, Default)]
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
        if let Some(ref key) = policy.manifest_hmac_key {
            m.verify_hmac(key)?;
        }
        if !m.content_hash.is_empty() || !m.checksum.is_empty() {
            let raw = raw_sidecar_bytes.ok_or_else(|| {
                Error::Security(
                    "manifest declares content_hash/checksum but .raw sidecar bytes are missing"
                        .into(),
                )
            })?;
            if !m.content_hash.is_empty() && !eq_hex_ct(&sha256_hex(raw), &m.content_hash) {
                return Err(Error::Security(
                    "manifest content_hash does not match .raw sidecar SHA-256".into(),
                ));
            }
            if !m.checksum.is_empty()
                && !eq_hex_ct(
                    &compute_combined_page_checksum(raw, Some(blob)),
                    &m.checksum,
                )
            {
                return Err(Error::Security(
                    "manifest combined checksum does not match SHA256(raw || 0x01 || page)".into(),
                ));
            }
        } else if policy.require_checksum {
            return Err(Error::Security(
                "security policy requires manifest checksum but manifest.checksum is empty".into(),
            ));
        }

        if let Some(page) = mkkv_page {
            if !m.layer_set.is_empty() {
                m.validate_mkkv_scope(page.scope)?;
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
    } else if policy.manifest_hmac_key.is_some() || policy.require_checksum {
        return Err(Error::Security(
            "manifest required for HMAC / checksum verification but absent".into(),
        ));
    }

    // Mandatory page-manifest provenance for system_prompt_sha256: a caller echoing
    // expected_system_prompt_sha256 without manifest provenance MUST fail closed.
    let need_sys =
        policy.require_system_prompt_sha256 || policy.expected_system_prompt_sha256.is_some();
    let manifest_sys = manifest.and_then(|m| m.system_prompt_sha256.as_deref());
    if need_sys {
        let Some(m_sys) = manifest_sys else {
            return Err(Error::Security(
                "system_prompt_sha256 verification requires page manifest provenance".into(),
            ));
        };
        if let Some(ref exp) = policy.expected_system_prompt_sha256 {
            if !eq_hex_ct(m_sys, exp) {
                return Err(Error::Security(
                    "manifest system_prompt_sha256 does not match policy".into(),
                ));
            }
        }
        if let Some(req_sys) = request_system_prompt_sha256 {
            if !eq_hex_ct(req_sys, m_sys) {
                return Err(Error::Security(
                    "request system_prompt_sha256 does not match manifest".into(),
                ));
            }
        }
    } else if let (Some(req_sys), Some(m_sys)) = (request_system_prompt_sha256, manifest_sys) {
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
            if let Some(ref exp) = policy.expected_base_fingerprint {
                if !eq_hex_ct(vo, exp) {
                    return Err(Error::Security(
                        "manifest vo_basis_sha256 does not match policy base_fingerprint".into(),
                    ));
                }
            }
            if let Some(req_bfp) = request_base_fingerprint {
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
        if !eq_hex_ct(req_bfp, vo) {
            return Err(Error::Security(
                "request base_fingerprint does not match manifest vo_basis_sha256".into(),
            ));
        }
    }

    // Hybrid envelope fingerprint checks (model / tokenizer / adapter / prefix_token_sha256).
    if let Some(env) = hybrid_envelope {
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

/// Resolve `raw_path` strictly inside one of `allowed_dirs`, rejecting NUL bytes,
/// `..` traversal components, symlinks, and escaping paths.
pub fn resolve_confined_path(raw_path: &Path, allowed_dirs: &[PathBuf]) -> Result<PathBuf> {
    if allowed_dirs.is_empty() {
        return Err(Error::Security(
            "disk page loading disabled: allowed_dirs is empty".into(),
        ));
    }
    let path_str = raw_path
        .to_str()
        .ok_or_else(|| Error::Security("path is not valid UTF-8".into()))?;
    if path_str.is_empty() || path_str.contains('\0') {
        return Err(Error::Security(
            "path must be non-empty and contain no NUL bytes".into(),
        ));
    }
    for comp in raw_path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(Error::Security(format!(
                "path traversal ('..') rejected in '{path_str}'"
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
        let mut cur = root.to_path_buf();
        let mut saw_component = false;
        for comp in rel.components() {
            match comp {
                Component::CurDir => continue,
                Component::Normal(part) => {
                    saw_component = true;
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
                _ => {
                    return Err(Error::Security(format!(
                        "disallowed path component in '{path_str}'"
                    )));
                }
            }
        }
        if !saw_component {
            return Err(Error::Security(format!(
                "path '{path_str}' must refer to a file inside allowed_dirs"
            )));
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
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(Error::Security(format!(
            "'{}' is not a regular file",
            path.display()
        )));
    }
    if meta.len() > max_bytes as u64 {
        return Err(Error::Security(format!(
            "file '{}' size {} exceeds max_bytes={max_bytes}",
            path.display(),
            meta.len()
        )));
    }
    let limit = (max_bytes as u64).saturating_add(1);
    let mut buf = Vec::with_capacity(meta.len().min(max_bytes as u64) as usize);
    file.take(limit).read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        return Err(Error::Security(format!(
            "file '{}' exceeded max_bytes={max_bytes} while reading",
            path.display()
        )));
    }
    Ok(buf)
}

/// Compute a cryptographic prefix-cache isolation salt (`mongrelkv:<sha256>`)
/// binding tenant ID, page digests, offsets, `system_prompt_sha256`, and `base_fingerprint`.
pub fn compute_prefix_cache_isolation_salt(
    tenant_id: &str,
    page_sha256s: &[&str],
    system_prompt_sha256: Option<&str>,
    base_fingerprint: Option<&str>,
    pos_offset: u32,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"mongrelkv:salt_v1:");
    hasher.update(tenant_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(pos_offset.to_le_bytes());
    hasher.update(b"\0");
    hasher.update(system_prompt_sha256.unwrap_or("").as_bytes());
    hasher.update(b"\0");
    hasher.update(base_fingerprint.unwrap_or("").as_bytes());
    for sha in page_sha256s {
        hasher.update(b"\0");
        hasher.update(sha.trim().to_ascii_lowercase().as_bytes());
    }
    format!(
        "{MONGRELKV_SALT_PREFIX}{}",
        bytes_to_hex(&hasher.finalize())
    )
}

/// Escape any standard request `cache_salt` that attempts to spoof `mongrelkv:`.
pub fn escape_standard_cache_salt(salt: &str) -> String {
    if salt.starts_with(MONGRELKV_SALT_PREFIX) {
        format!("{STANDARD_SALT_ESCAPE_PREFIX}{salt}")
    } else {
        salt.to_string()
    }
}
