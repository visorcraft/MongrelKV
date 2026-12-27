# MongrelKV Official Conformance Suite

This directory contains the deterministic cross-language golden and adversarial test fixtures referenced by [`vectors.json`](vectors.json) (`schema_version: 1`).

## Regenerating Fixtures

```bash
cd ../rust
cargo run --bin mongrelkv_gen_conformance -- ../conformance
```

Every positive fixture uses exact IEEE-754 dyadic FP32 inputs so Rust, Python/NumPy, and C11/C++17 produce identical serialized bytes and identical dequantized/restored little-endian FP32 SHA-256 digests.

## Suite Contents

- **`positive/` (11 files):**
  - `mkkv_v1_bf16.mkkv`, `mkkv_v1_int8_g32.mkkv`, `mkkv_v1_int4_g32.mkkv`, `mkkv_v2_mixed_l23q8_restq4.mkkv` (`fa_5_11_17_23`)
  - `mkkv_v1_fa_plus_22_int4.mkkv` (`fa_plus_22` local + global geometry)
  - `mhsp_v1.mhsp`, `mhsp_v2_int8_g32.mhsp`, `mhsp_v2_bf16.mhsp`
  - `chsp_v1.chsp`, `chsp_v2_int8_g32.chsp`, `chsp_v2_bf16.chsp` (pure-NoPE `rope_dim = 0`)
- **`security/` (5 files):**
  - `golden_manifest.json` (canonical HMAC-SHA256 `4490e62d1234e7f69ac29ee90d171dcf352c6a9051b7de3ba25ccf621174f5d2` under key `"mindfall-hmac-golden-key"`)
  - `bound_page.mkkv`, `bound_page.raw`, `bound_page.manifest.json`, `mindfall_base_fingerprint.json`
- **`rope/` (6 files):**
  - Raw little-endian FP32 `*_in.f32` / `*_out.f32` pairs for `gemma4_proportional` (`head_dim=512, rope_dim=128, delta=+64`), `neox` (`head_dim=64, rope_dim=32, delta=+16`), and `norm` (`head_dim=64, rope_dim=32, delta=-8`).
- **`negative/` (25 files):**
  - 24 malformed/adversarial binary files (`bad_magic`, bad versions, truncations, trailing bytes, non-zero flags, v2 `layer_quant_id=0`, NaN/Inf BF16/FP16/FP32/Q8_0/Int8Group32, `enable_thinking=1`, `kv_type=F32`, non-canonical `q=-128`, negative scale, zero scale with non-zero quant, `n_pos > tmax`, out-of-range layer) plus `mkkv_corrupt_crc32.mkkv` for CRC32 failure verification.
