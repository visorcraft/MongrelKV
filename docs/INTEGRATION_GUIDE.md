# MongrelKV™ Engine Integration Guide

This guide summarizes the normative requirements for integrating **MongrelKV™** sparse attention KV pages (`"MKKV"` v1/v2) and hybrid recurrent-state pages (`"MHSP"` v1/v2, `"CHSP"` v1/v2) into an LLM inference engine. Every requirement below is fail-closed; see [`spec/SECURITY.md`](../spec/SECURITY.md) for the complete normative contract.

---

## 1. Manifest & Provenance Verification

Before touching any live cache slot, an engine MUST:

1. **Enforce strict JSON parsing:** Reject duplicate JSON object keys, unknown top-level or nested keys, malformed escapes, and manifests exceeding `4 MiB`.
2. **Verify cryptographic binding:** When HMAC authentication or `--require-checksum` is enabled, verify:
   - The sibling `.raw` file exists and `SHA256(raw_bytes) == content_hash`,
   - `SHA256(raw_bytes || 0x01 || page_bytes) == checksum`,
   - RFC 2104 HMAC-SHA256 matches the canonical compact JSON serialization of `MemoryPageManifest` (with `manifest_hmac_hex` omitted).
3. **Check model & prompt provenance:** Enforce exact matches for `system_prompt_sha256`, `base_fingerprint` (`vo_basis_sha256` and `is_oscar_rv_folded`), `enable_thinking == false`, tokenizer/model identity, and layer scope.
4. **Use confined file loading (`O_NOFOLLOW`):** Open both the page file and its sibling `.manifest.json` / `.raw` sidecars via directory-descriptor-pinned `openat(parent_fd, ..., O_NOFOLLOW)` so symlinks and path traversal fail closed.

---

## 2. Resource Ceilings & Numeric Canonicalization

1. **Overflow-checked `256 MiB` ceilings:** Enforce `<= 268,435,456` bytes on serialized wire bytes, restored FP32-recurrent bytes, and fully materialized FP32 bytes **before** allocating layer buffers.
2. **Canonical `Int8Group32` & `Q8_0`:**
   - Reject negative or negative-zero FP16 scales (`(s_bits & 0x8000) != 0`), non-finite scales (`(s_bits & 0x7C00) == 0x7C00`), `q == -128` (`0x80`), and `s_bits == 0x0000 && q != 0`.
   - Use exact direct FP32 division (`grp[j] / sc`) and IEEE-754 round-ties-to-even when encoding `Q8_0` and `Int8Group32` so cross-engine pages match bit-for-bit.
   - Reject any non-finite (`NaN` / `Inf`) value in BF16, F16, or FP32 payloads.

---

## 3. Position Semantics: RoPE Rebasing vs `pos_offset = 0`

- **Sparse Global-Only Attention Pages (`"MKKV"` v1/v2):**
  - When a page captured at `P_orig` (`captured_token_origin`, default `0`) is injected at `pos_offset`, rotate cached Keys by `delta_pos = pos_offset - P_orig` using FP64-accumulated angles (`gemma4_proportional`, `neox`, or `norm`), leaving Values and unrotated dimensions bit-exact.
  - Omit local sliding-window attention (SWA) layers from sparse pages and compact/mask empty SWA slots safely at injection time.
- **Hybrid Recurrent-State Pages (`"MHSP"` v1/v2, `"CHSP"` v1/v2):**
  - Hybrid recurrent states (`GDN`, `Mamba-2`, `PLE`, and QSA pooled indexer keys) are **absolute full-prefix snapshots** — enforce `pos_offset == 0` and `captured_token_origin == 0` fail-closed.
  - **Restore attention and recurrent state atomically:** Preflight every header, geometry, and payload check before mutating live slot state, and roll back atomically on any failure.
  - **Pure-NoPE preservation (`"CHSP"`):** Preserve `rope_dim == 0` attention layers without applying RoPE rotation, and reject `kv_type == 2` (`F32`).
  - **Disk-only recurrent quantization (`v2`):** Dequantize `Int8Group32` / `Bf16` recurrent state once back to FP32 on load so live recurrence executes in full precision.

---

## 4. Multi-Tenant Prefix-Cache Isolation

Never allow requests with different authorized page sets or tenants to alias the same prefix-cache entry:

- Derive the binary prefix-cache isolation salt per [`spec/SECURITY.md`](../spec/SECURITY.md) (`mongrelkv:<64-hex>`), escaping any plain request whose key begins with `mongrelkv:` under `standard:`.
- Disable speculative drafting, prompt saving, and context shifting on injected hybrid slots unless explicitly proven isolated, and clear slot state on release.
- Advertise MongrelKV capabilities on `/props` or `/health` **only** when the loaded model architecture is supported and MongrelKV injection is explicitly enabled.

---

## 5. Conformance Gating

Before claiming **MongrelKV-compatible** or **MongrelKV Conformant** status (see [`TRADEMARKS.md`](../TRADEMARKS.md)), wire your engine's codec and verifier against [`conformance/vectors.json`](../conformance/vectors.json) and verify all **59/59** positive, negative, RoPE, numeric parity, and security vectors pass fail-closed.
