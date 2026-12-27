# MongrelKV Security & Isolation Specification

**Status:** Normative

All conformant MongrelKV readers, connectors, and serving adapters **MUST** treat every page file, manifest, inline payload, and request parameter as untrusted input and **FAIL CLOSED** on any violation of the invariants below.

---

## 1. Cryptographic Integrity Primitives

### 1.1 Wire Integrity (IEEE CRC32 & SHA-256)
- **CRC32:** Standard IEEE-802.3 (`0xEDB88320` reflected polynomial, matching `zlib.crc32` / `crc32fast::hash`) computed over the complete raw page bytes.
- **Page SHA-256:** Lowercase 64-hex SHA-256 over the complete raw page bytes.
- **Combined `.raw` + Latent Checksum:**
  ```text
  combined_checksum = SHA256(raw_bytes || 0x01 || page_bytes)   # when latent page present
  combined_checksum = SHA256(raw_bytes || 0x00)                 # text-only manifest
  ```
  If a manifest declares `content_hash` or `checksum`, the `.raw` sidecar **MUST** be present and verified against `SHA256(raw_bytes)` and `combined_checksum`. Missing `.raw` MUST fail closed.

### 1.2 Manifest HMAC-SHA256 Canonicalization
- Uses RFC 2104 HMAC-SHA256 over canonical compact UTF-8 JSON bytes (`manifest_hmac_hex` omitted/`None`, no extraneous whitespace, exact Mindfall `MemoryPageManifest` struct field order, `ensure_ascii=false`).
- Verification **MUST** use constant-time comparison (`subtle::ConstantTimeEq` / `hmac.compare_digest` / volatile XOR accumulator in C11).
- Empty HMAC keys **MUST** fail closed.
- Official golden vector (`conformance/security/golden_manifest.json`, key `"mindfall-hmac-golden-key"`):
  `4490e62d1234e7f69ac29ee90d171dcf352c6a9051b7de3ba25ccf621174f5d2`.

---

## 2. Mandatory Provenance Verification

### 2.1 `system_prompt_sha256`
- Captures the SHA-256 of the exact system prompt prefix (or of the empty string) under which the page was generated.
- Whenever a policy configures `expected_system_prompt_sha256` or `require_system_prompt_sha256 = true`, the value **MUST** come from a verified page manifest (never solely from an untrusted request parameter echoing the server's expected digest). A manifest-less page **MUST** fail closed.

### 2.2 `base_fingerprint` / `vo_basis_sha256` & `is_oscar_rv_folded`
- Protects against silently injecting KV pages captured under a different base-model V/O projection basis (for example, an unfolded base model vs an OSCAR-R_V folded base model).
- Companion file: `mindfall_base_fingerprint.json` (`schema` in `{"mindfall.base_vo_fingerprint.v1", "mindfall.base_vo_fingerprint.v2"}`) carrying `vo_basis_sha256` and strict boolean `is_oscar_rv_folded` (non-boolean strings such as `"false"` MUST fail closed and never be coerced via truthiness).
- Whenever a policy configures `expected_base_fingerprint`, `require_base_fingerprint = true`, or `expected_is_oscar_rv_folded`, manifest provenance is mandatory; manifest-less bypass attempts MUST fail closed.

### 2.3 Hybrid Envelope Fingerprints & `enable_thinking`
- `MHSP` and `CHSP` pages carry four 32-byte raw SHA-256 digests directly in their 152-byte envelope (`model_fingerprint`, `tokenizer_fingerprint`, `adapter_fingerprint`, `prefix_token_sha256`), verified in constant time against the serving contract.
- `enable_thinking` **MUST** be `0` in binary headers/envelopes and `None`/`false` in manifests. Any truthy or non-boolean value MUST fail closed.

---

## 3. Binary & Numeric Fail-Closed Invariants

1. **Integer Overflow & Allocation Guards:** All element-count and byte-size multiplications/additions MUST use overflow-checked arithmetic. Both wire size and expanded FP32 equivalent size MUST be verified `<= 256 MiB` (`MAX_MKKV_BLOB_BYTES` / `MAX_HYBRID_PAGE_BYTES`) BEFORE allocating large layer buffers.
2. **Exact Framing:** Truncated headers, truncated payloads, mismatched length fields, non-zero reserved/flags fields, unknown magic/versions/scope IDs/quant IDs, and trailing bytes MUST fail closed.
3. **Non-Finite Rejection:** Every FP32, FP16, BF16, Q8_0 FP16 scale, and `Int8Group32` FP16 scale MUST be finite (no NaN, +Inf, or -Inf) at decode and dequantization time.
4. **Canonical `Int8Group32`:** Negative FP16 scales (`s_bits & 0x8000 != 0`), `q == -128`, and `s_bits == 0 && q != 0` MUST fail closed.
5. **Two-Phase Atomic Injection:** Serving adapters MUST validate, decode, and stage ALL layers/pages (including worker-side TOCTOU re-verification of scheduler-pinned SHA-256 and CRC32) before mutating any live GPU KV-cache or recurrent-state tensor.

---

## 4. Filesystem Confinement & Resource Bounds

- **Opt-In Disk Loading:** Disk path loading MUST be disabled unless an explicit `allowed_page_dirs` allowlist is configured.
- **Path Confinement:** Reject empty paths, NUL bytes (`\0`), `..` parent traversal components, symlinks on **any** path component from the allowed root directory to the leaf file (including intermediate directory symlinks and intra-directory symlinks), and any path resolving outside canonicalized `allowed_page_dirs`.
- **`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + Regular File Enforcement:** On POSIX platforms, open files with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` (preventing symlink following and POSIX FIFO `open()` hang DoS before descriptor inspection), verify `S_ISREG` via `fstat` on the open descriptor (never path-based `stat` alone), and cap reads to `max_bytes` (`256 MiB` pages, `4 MiB` manifests) to reject FIFOs, device nodes, and unbounded files.
- **Inline Payloads:** Inline base64/bytes page submission MUST be opt-in (`allow_inline_pages = false` by default) and bounded by `max_inline_bytes`.

---

## 5. Multi-Tenant Prefix-Cache Isolation

- Serving engines with shared prefix caches MUST isolate MongrelKV-injected blocks from standard text requests and across tenants/pages/system prompts/base fingerprints using a cryptographic cache salt:
  ```text
  mongrelkv:<SHA256("mongrelkv:salt_v1:" || tenant_id || "\0" || le32(pos_offset) || "\0" || system_prompt_sha256 || "\0" || base_fingerprint || ("\0" || page_sha256)*)>
  ```
- Any standard (non-MongrelKV) request supplying a caller `cache_salt` beginning with `"mongrelkv:"` **MUST** be escaped to `"standard:" + cache_salt` so untrusted callers cannot probe or poison MongrelKV-isolated prefix blocks.
- When `pos_offset > 0`, blocks in `[0, pos_offset)` may reuse standard warmed system-prompt hashes, while block hashes starting at `pos_offset` MUST be cryptographically chained with the isolation salt. Compacted sparse-skip SWA blocks MUST NEVER be registered into the shared prefix cache.
