# MongrelKV Official Conformance Suite

This directory contains the deterministic cross-language golden and adversarial test fixtures referenced by [`vectors.json`](vectors.json) (`schema_version: 1`).

## Regenerating Fixtures

```bash
cd ../rust
cargo run --bin mongrelkv_gen_conformance -- ../conformance
```

Every positive fixture uses exact IEEE-754 dyadic FP32 inputs so Rust, Python/NumPy, and C11/C++17 produce identical serialized bytes and identical dequantized/restored little-endian FP32 SHA-256 digests.

## Suite Contents

- **`positive/` (18 files):**
  - `mkkv_v1_bf16.mkkv`, `mkkv_v1_int8_g32.mkkv`, `mkkv_v1_int4_g32.mkkv`, `mkkv_v2_mixed_l23q8_restq4.mkkv` (`fa_5_11_17_23`)
  - `mkkv_v1_fa_plus_22_int4.mkkv` (`fa_plus_22` local + global geometry)
  - `mkkv_v2_fa_k8_v4_fwht.mkkv`, `mkkv_v2_fa_k4_v4_fwht.mkkv` (`fa_5_11_17_23` RoPE-free V Hadamard FWHT `layer_quant_id` 4 & 5)
  - `mkkv_v2_mla_d512_int4_fwht.mkkv`, `mkkv_v2_mla_d576_int4_fwht_b512.mkkv` (`generic_mla` `scope_id=9` full $H_{512}$ & RoPE-safe $H_{512} \oplus I_{64}$ `layer_quant_id` 6 & 7)
  - `mhsp_v1.mhsp`, `mhsp_v2_int8_g32.mhsp`, `mhsp_v2_bf16.mhsp` (consistent `prefix_token_sha256 == SHA256(le32(tok_hist))`, `idx_kpool == pool_stride`, `ple_index` on GDN)
  - `mhsp_v3_mm_fp32.mhsp`, `mhsp_v3_mm_int8_g32.mhsp`, `mhsp_v3_mm_bf16.mhsp` (272-byte `MHSP v3` multimodal extension `[228..272)` with `mrope_delta`, `mrope_sec`, `mm_flags`, `next_image_idx`, and 256-bit `media_digest`)
  - `chsp_v1.chsp`, `chsp_v2_int8_g32.chsp`, `chsp_v2_bf16.chsp` (pure-NoPE `rope_dim = 0`, `ssm_inner_size == ssm_n_heads * ssm_head_dim`)
- **`security/` (9 files):**
  - `golden_manifest.json` & `golden_manifest_pretty.json` (canonical HMAC-SHA256 `4490e62d1234e7f69ac29ee90d171dcf352c6a9051b7de3ba25ccf621174f5d2` under key `"mindfall-hmac-golden-key"`)
  - `bound_page.mkkv`, `bound_page.raw`, `bound_page.manifest.json`, `mindfall_base_fingerprint.json`
  - `unbound_hmac_manifest.json`, `unknown_field_manifest.json`, `duplicate_key_manifest.json` (adversarial manifest security vectors)
- **`rope/` (6 files):**
  - Raw little-endian FP32 `*_in.f32` / `*_out.f32` pairs for `gemma4_proportional` (`head_dim=512, rope_dim=128, delta=+64`), `neox` (`head_dim=64, rope_dim=32, delta=+16`), and `norm` (`head_dim=64, rope_dim=32, delta=-8`).
- **`negative/` (57 files):**
  - 56 malformed/adversarial binary files (`bad_magic`, bad versions, truncations, trailing bytes, non-zero flags, v2 `layer_quant_id=0` / `8`, FWHT non-power-of-2 `head_dim=96`, FWHT MLA/non-MLA scope mismatches, `mla_int4_g32_fwht_b512` bad `head_dim=512`, NaN/Inf BF16/FP16/FP32/Q8_0/Int8Group32, `enable_thinking=1`, `kv_type=F32`, non-canonical `q=-128`, negative scale, `-0.0` scale, zero scale with non-zero quant in both MKKV and hybrid, spoofed `is_global`, MHSP `prefix_token_sha256` mismatch, all 17 `MHSP v3` header/flags/multimodal boundary & invariant violations, `CHSP` v3 rejection, CHSP `ssm_inner_size` mismatch, invalid `layer_pattern`, embedded NUL `position_contract`, `n_pos > tmax`, out-of-range layer) plus `mkkv_corrupt_crc32.mkkv` for CRC32 failure verification.
- **Additional `vectors.json` Golden Parity Sections:**
  - `security.cache_salt_golden`: Cross-language binary prefix-cache isolation salt (`spec/SECURITY.md §5`).
  - `numeric_parity.q8_0_direct_division_boundary`: Exact direct FP32 division boundary vector distinguishing `x / s_eff` from reciprocal multiplication.
  - `hybrid_compression_ratios`: Identical Q8_0 KV v1-vs-v2 fixture byte counts alongside production Qwen4-27B / Cascade-3-30B-A3B reference ratios.
