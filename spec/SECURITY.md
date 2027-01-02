# MongrelKV™ Security & Isolation Specification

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

### 1.2 Manifest Schema & HMAC-SHA256 Canonicalization
- Manifest files (`<stem>.manifest.json` or `<page_path>.manifest.json`) MUST be valid UTF-8 JSON objects `<= 4 MiB` (`4,194,304` bytes).
- **Closed Schema & Strict JSON Parsing:** Conformant decoders MUST reject duplicate JSON object keys (including Unicode-escaped equivalent keys), malformed escapes/control characters, trailing non-whitespace bytes, and unknown top-level or nested keys. Unsigned top-level aliases (such as top-level `vo_basis_sha256`, `is_oscar_rv_folded`, `payload_crc32`, `payload_sha256`, or `scope`) MUST fail closed and MUST NEVER be consumed or silently dropped during verification.
- **Canonical Signing Form:** RFC 2104 HMAC-SHA256 is computed over the canonical compact UTF-8 JSON re-serialization of the parsed `MemoryPageManifest` struct with `manifest_hmac_hex` omitted (`None`), no extraneous whitespace, exact Mindfall `MemoryPageManifest` field order, `ensure_ascii=false`, optional fields `enable_thinking`, `system_prompt_sha256`, `prefix_token_sha256`, `captured_token_origin`, `ordered_revision`, `base_fingerprint` omitted when `null`/absent, `chunk_layout_unknown` omitted when `false`, and `chunk_spans` omitted when empty. Because verification re-serializes the parsed canonical structure, arbitrary valid JSON whitespace and member ordering verify identically across Rust, Python, and C11.
- **Mandatory Page-Digest Binding:** Whenever HMAC verification (`manifest_hmac_key`) or `require_checksum` is enabled, the authenticated manifest MUST carry non-empty valid 64-hex `content_hash` and `checksum` fields, and the `.raw` sidecar plus page bytes MUST verify against both `SHA256(raw_bytes) == content_hash` and `SHA256(raw_bytes || 0x01 || page_bytes) == checksum`. An HMAC-signed metadata-only manifest with empty `checksum` MUST NOT authenticate an arbitrary page blob.
- Verification **MUST** use constant-time comparison (`subtle::ConstantTimeEq` / `hmac.compare_digest` / volatile XOR accumulator in C11).
- Empty HMAC keys **MUST** fail closed at every public signing and verification entry point. Key material SHOULD be redacted in debug output, wiped from temporary buffers after use, and passed to CLIs via key files or environment variables rather than process-visible command-line arguments.
- Official golden vector (`conformance/security/golden_manifest.json`, key `"mindfall-hmac-golden-key"`):
  `4490e62d1234e7f69ac29ee90d171dcf352c6a9051b7de3ba25ccf621174f5d2`.

---

## 2. Mandatory Provenance & Authorization Verification

### 2.1 `system_prompt_sha256`
- Captures the lowercase 64-hex SHA-256 of the exact system prompt prefix (or of the empty string) under which the page was generated.
- Whenever a policy configures `expected_system_prompt_sha256` or `require_system_prompt_sha256 = true`, the value **MUST** come from a verified page manifest (never solely from an untrusted request parameter echoing the server's expected digest) and **MUST** be a valid 64-hex SHA-256 digest. A manifest-less page **MUST** fail closed.

### 2.2 `base_fingerprint` / `vo_basis_sha256` & `is_oscar_rv_folded`
- Protects against silently injecting KV pages captured under a different base-model V/O projection basis (for example, an unfolded base model vs an OSCAR-R_V folded base model).
- Authoritative local companion file: `mindfall_base_fingerprint.json` (`schema` in `{"mindfall.base_vo_fingerprint.v1", "mindfall.base_vo_fingerprint.v2"}`) carrying a valid 64-hex `vo_basis_sha256` and strict JSON boolean `is_oscar_rv_folded` (non-boolean strings such as `"false"` or integers MUST fail closed and never be coerced via truthiness). Heuristic weight-header hashing is non-authoritative and MUST fail closed if shard paths escape the model directory or metadata is malformed.
- **Strict Identity Separation:** `expected_base_fingerprint` (V/O basis) and `expected_is_oscar_rv_folded` ALWAYS require nested `manifest.base_fingerprint` provenance and MUST NEVER fall back to hybrid envelope `model_fingerprint` or manifest `model_fingerprint`. Full model identity (`expected_model_fingerprint`), V/O basis (`expected_base_fingerprint`), tokenizer (`expected_tokenizer_fingerprint`), adapter (`expected_adapter_fingerprint`), prefix tokens (`expected_prefix_token_sha256`), and fold state (`expected_is_oscar_rv_folded`) are verified independently.
- **No Request Downgrade:** Untrusted request parameters (such as request-supplied `mongrel_kv_base_fingerprint`) may only tighten a server policy; they MUST NEVER suppress or override automatic verification against the serving model's local `mindfall_base_fingerprint.json`.

### 2.3 Hybrid Envelope Fingerprints, `MHSP v3` Multimodal Identity, & `enable_thinking`
- `MHSP` (v1/v2/v3) and `CHSP` (v1/v2) pages carry four 32-byte raw SHA-256 digests directly in their 152-byte envelope (`model_fingerprint`, `tokenizer_fingerprint`, `adapter_fingerprint`, `prefix_token_sha256`).
- A complete hybrid serving-contract check MUST verify all four digests in constant time, explicitly distinguishing base-only pages (`adapter_fingerprint == [0u8; 32]`) from adapter-bound pages.
- For `MHSP` pages carrying `tok_hist`, decoders and encoders MUST additionally enforce internal provenance consistency: `SHA256(le32(tok_hist[0..n_pos])) == envelope.prefix_token_sha256`.
- For `MHSP v3` pages ([`spec/MHSP-v3.md`](MHSP-v3.md)), decoders and encoders MUST enforce all 44-byte `[228..272)` multimodal extension fail-closed invariants (`mm_flags` bits `2..=7 == 0`, `next_image_idx <= 16`, `HAS_MEDIA` <-> non-zero `media_digest` and `next_image_idx in 1..=16`, `HAS_CANVAS_MROPE` <-> bounded `mrope_delta` in `[-n_pos, tmax]` and positive `mrope_sec` with `2 * sum(mrope_sec) <= head_dim`, and strict zeroing when either flag is clear). Multimodal serving runtimes MUST verify `media_digest` in constant time, and text-only adapters MUST fail closed on pages with `HAS_MEDIA` or `HAS_CANVAS_MROPE` set. `CHSP` version `3` MUST fail closed with unsupported version.
- `enable_thinking` **MUST** be `0` in binary headers/envelopes and `None`/`false` in manifests. Any truthy or non-boolean value MUST fail closed.
- Hybrid manifests (`MHSP`/`CHSP`) MUST have `captured_token_origin` equal to `None` or `Some(0)`.

### 2.4 Tenant & Policy Authorization
- Cryptographic manifest authentication establishes integrity and provenance, NOT tenant authorization.
- Multi-tenant servers sharing an `allowed_page_dirs` root MUST authorize the authenticated manifest's `principal_scope`, `policy_generation`, `transaction_generation`, and `[valid_from_ts, valid_to_ts]` window against the caller's trusted security context (either via the library's policy fields or the engine's outer authorization layer) before hydrating any page.

---

## 3. Binary & Numeric Fail-Closed Invariants

1. **Integer Overflow & Configurable Resource Ceilings:** All element-count and byte-size multiplications/additions MUST use overflow-checked arithmetic. Across ALL formats (MongrelKV, `MHSP`, `CHSP`) and ALL languages (Rust, Python, C11), BOTH serialized wire bytes AND expanded FP32 representation bytes MUST be verified against the active decompression-bomb ceilings BEFORE allocating large layer buffers (default `1 GiB` wire / `4 GiB` expanded FP32 on 64-bit, fail-closed configurable up to `4 GiB` / `16 GiB` hard caps via `MONGRELKV_MAX_BLOB_BYTES` / `MONGRELKV_MAX_DECODED_BYTES`, or tightened to `256 MiB` for constrained-memory profiles):
   - MongrelKV: wire `<= max_blob_bytes` AND total expanded FP32 (`sum(2 * n_tokens * n_kv_heads * head_dim * 4)`, or 1 plane for `generic_mla`) `<= max_decoded_bytes`.
   - `MHSP` / `CHSP`: wire `<= max_blob_bytes`, v1-equivalent restored FP32-recurrent size `<= max_decoded_bytes`, AND fully materialized FP32 size (including attention KV expanded to FP32) `<= max_decoded_bytes`.
   - Metadata-driven allocation amplification MUST be bounded (`n_layers <= 65536`, `<= 65535` with MTP; `n_mamba <= 65536`; `n_attn <= 65536`; zero-width Mamba layers forbidden when `n_mamba > 0`; `ple_ngram <= 64`).
2. **Exact Framing:** Truncated headers, truncated payloads, mismatched length fields, non-zero reserved/flags fields, unknown magic/versions/scope IDs/quant IDs, and trailing bytes MUST fail closed.
3. **Non-Finite Rejection:** Every FP32, FP16, BF16, Q8_0 FP16 scale, and `Int8Group32` FP16 scale MUST be finite (no NaN, +Inf, or -Inf) at decode, encode, and dequantization time.
4. **Canonical `Int8Group32` (Unified Across MongrelKV, `MHSP`, `CHSP`):** Negative or negative-zero FP16 scales (`(s_bits & 0x8000) != 0`), non-finite scales (`(s_bits & 0x7C00) == 0x7C00`), `q == -128` (`0x80`), and `s_bits == 0x0000 && q != 0` MUST fail closed in all formats.
5. **Two-Phase Atomic Injection:** Serving adapters MUST validate, decode, and fully stage/evaluate ALL layers/pages (including worker-side TOCTOU re-verification of scheduler-pinned SHA-256 and CRC32) before mutating any live cache or recurrent-state tensor, or build a fresh replacement cache and publish atomically.
6. **Precision & FWHT Policy Gates:** Reference verifiers (`verify_page_security`, `load_mongrelkv_page`) expose explicit policy flags for 4-bit MLA and Hadamard-rotated (FWHT) layers:
   - `allow_mla_int4` (default `True`): when `False`, rejects unrotated `int4_g32` (`layer_quant_id = 3`) on `generic_mla` (`scope_id = 9`), and rejects `mla_int4_g32_fwht` (`6`) / `mla_int4_g32_fwht_b512` (`7`) unless `allow_mla_int4_fwht = True` is explicitly granted.
   - `allow_mla_int4_fwht` (default `None`, inheriting `allow_mla_int4`): allows independent opt-in (`allow_mla_int4=False, allow_mla_int4_fwht=True`) or opt-out (`allow_mla_int4_fwht=False`) for FWHT MLA pages.
   - `allow_kv_int4_fwht` (default `True`): when `False`, rejects non-MLA V-FWHT layers (`layer_quant_id` `4` and `5`) fail-closed.

---

## 4. Filesystem Confinement & Resource Bounds

- **Opt-In Disk Loading:** Untrusted request-controlled disk loading MUST be disabled unless an explicit `allowed_page_dirs` allowlist is configured. Trusted administrator-configured local file paths MUST be kept strictly separate from untrusted request-supplied paths.
- **Unified Relative Path Grammar:** Request-supplied paths MUST be non-empty, contain no NUL bytes (`\0`), no backslashes (`\`), no leading `~`, no empty segments (`//`), no trailing `/`, and no `.` or `..` components.
- **Descriptor-Pinned Component Traversal (TOCTOU-Free):** On POSIX platforms, confined loaders MUST open the trusted allowed root directory descriptor directly (`O_RDONLY | O_DIRECTORY | O_CLOEXEC`) and traverse every intermediate directory component via `openat(dirfd, comp, O_RDONLY | O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC)` and the leaf file via `openat(dirfd, leaf, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)`. Sidecars (`.manifest.json`, `.raw`) MUST be opened from the same pinned parent `dirfd` with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`. Never check a path and reopen it later by pathname.
- **Regular File & Streaming Size Bound:** Verify `S_ISREG` via `fstat` on the open descriptor and enforce `max_bytes` (`256 MiB` pages, `4 MiB` manifests) during the read loop to reject FIFOs, device nodes, and racing file growth. Platforms lacking `O_NOFOLLOW` or `O_DIRECTORY` MUST return an explicit unsupported error rather than silently downgrading.
- **Inline Payloads:** Inline base64/bytes page submission MUST be opt-in (`allow_inline_pages = false` by default) and bounded by `max_inline_bytes`.

---

## 5. Multi-Tenant Prefix-Cache Isolation

- Serving engines with shared prefix caches MUST isolate MongrelKV-injected blocks from standard text requests and across tenants/pages/system prompts/base fingerprints using the exact cross-language binary transcript:
  ```text
  mongrelkv:<lowercase_hex(SHA256(
      "mongrelkv:salt_v1:"
      || tenant_id || "\0"
      || le32(pos_offset) || "\0"
      || norm_lower(system_prompt_sha256) || "\0"
      || norm_lower(base_fingerprint)
      || ("\0" || norm_lower(page_sha256))*
  ))>
  ```
  where missing optional strings serialize as `""`, `norm_lower` trims ASCII whitespace and lowercases ASCII hex, `0 <= pos_offset <= 0xFFFF_FFFF`, and embedded NUL (`\0`) bytes in `tenant_id`, `system_prompt_sha256`, `base_fingerprint`, or any `page_sha256` MUST be rejected fail-closed.
- Any standard (non-MongrelKV) request supplying a caller `cache_salt` beginning with `"mongrelkv:"` **MUST** be escaped to `"standard:" + cache_salt` so untrusted callers cannot probe or poison MongrelKV-isolated prefix blocks.
- When `pos_offset > 0`, blocks in `[0, pos_offset)` may reuse standard warmed system-prompt hashes, while block hashes starting at `pos_offset` MUST be cryptographically chained with the isolation salt. Compacted sparse-skip SWA blocks MUST NEVER be registered into the shared prefix cache.
