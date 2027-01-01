# MongrelKV C11 / C++17 Single-Header Reference Library (`mongrelkv.h`)

Zero-dependency, fail-closed single-header C11 / C++17 implementation of the
[MongrelKV](https://github.com/VisorCraft/MongrelKV) open binary page standard
(`MKKV` v1/v2, `MHSP` v1/v2, `CHSP` v1/v2), designed for drop-in adoption by
C/C++/CUDA inference engines.

## Quickstart

In **one** C or C++ source file:

```c
#define MONGRELKV_IMPLEMENTATION
#include "mongrelkv.h"
```

In every other source file (declarations only):

```c
#include "mongrelkv.h"
```

Link with `-lm` on POSIX systems. Optionally `#define MONGRELKV_STATIC` before
including to emit all functions with `static` linkage.

### POSIX Feature-Test Macros & Capability Detection

When compiling strict `-std=c11` on POSIX systems and including standard C
library headers (such as `<stdio.h>`) **before** `mongrelkv.h`, define
`-D_XOPEN_SOURCE=700` (or `-D_POSIX_C_SOURCE=200809L`) at the compiler command
line so `<fcntl.h>` exposes `O_NOFOLLOW`, `O_DIRECTORY`, and `openat()`.
Check confined-loader availability at runtime with
`mk_has_confined_posix_loader()` (or `MK_HAS_CONFINED_POSIX_LOADER` in the
implementation translation unit); on platforms lacking `O_NOFOLLOW` or
`O_DIRECTORY`, `mk_read_file_confined()` fails closed with `MK_ERR_UNSUPPORTED`.

### Error-Path Ownership Contract

Every decode, parse, encode, and file-load API resets all non-NULL caller
output pointers/structs to zero/NULL **before** validating other arguments or
platform capabilities, so calling the matching `*_free()` or `mk_free()` after
any error return is always safe.

## Supported Formats & Features

- **`MKKV` v1 / v2** (`mk_mkkv_parse`, `mk_mkkv_dequantize_layer`, `mk_mkkv_encode_v1`, `mk_mkkv_encode_v2`):
  - Uniform v1 (`bf16`, canonical `int8_g32`, `int4_g32` two's-complement signed `[-8, 7]` nibbles) and mixed per-layer v2 (`layer_quant_id` `1..=7`, including Bolt E4B `l23q8_restq4`, RoPE-free V Hadamard FWHT `k_int8_v_int4_g32_fwht` / `k_int4_v_int4_g32_fwht`, and `scope_id=9` MLA FWHT `mla_int4_g32_fwht` / `mla_int4_g32_fwht_b512` $H_{512} \oplus I_{64}$), enforcing the `1 GiB` wire / `4 GiB` expanded FP32 default ceilings (configurable up to `4 GiB` / `16 GiB` hard caps via env overrides).
  - Canonical orthonormal FP64 Sylvester FWHT helpers (`mk_fwht_f32_rows`, `mk_fwht_block512_f32_rows`) plus zero-borrow `w ^ 0x88888888` SWAR + runtime-dispatched x86-64 AVX2 / F16C / AVX-VNNI (`_mm256_dpbusd_epi32`) fast path for `int4_g32` dequantization and `Q · K^T` dot-product helpers (`mk_int4_active_backend`, `mk_int4_unpack_swar_i8`, `mk_int4_g32_dequantize_swar_f32`, `mk_int4_g32_prepare_q_i8`, `mk_int4_g32_dot_i8_groups`, `mk_int4_g32_dot_f32`), with optional CUDA device helpers in [`mongrelkv_cuda.cuh`](mongrelkv_cuda.cuh).
  - Zero-copy parsed views pointing into the caller's byte buffer (`mk_mkkv_page_free` frees only the descriptor table).
- **`MHSP` v1 / v2** (`mk_mhsp_decode`, `mk_mhsp_encode`, `mk_mhsp_page_free`, `mk_hybrid_kv_quantize_q8_0`):
  - Qwen4 hybrid GDN (`[NV, DV, DK]`) + QSA (`F16`/`Q8_0` KV with exact direct FP32 division + 64-entry indexer ring + pooled keys) + PLE conv + `tok_hist` (verified against `prefix_token_sha256`) + `last_h_nextn` + optional MTP layer.
  - Restores v2 disk-quantized `gdn.state` (`Int8Group32` / `Bf16`) once to FP32 on decode and accounts for full materialized FP32 KV within the configured page ceiling.
- **`CHSP` v1 / v2** (`mk_chsp_decode`, `mk_chsp_encode`, `mk_chsp_page_free`):
  - Cascade 3 hybrid Mamba-2 (`conv_state` + `ssm_state`, enforcing `ssm_inner_size == ssm_n_heads * ssm_head_dim`) + attention KV (`F16`/`Q8_0`; rejects `kv_type=2` F32) + pure-NoPE (`rope_dim=0`) + validated printable-ASCII `position_contract` and closed-grammar `layer_pattern` + `last_hidden`.
- **FP64-Accumulated RoPE Position Rebasing** (`mk_rope_rebase_keys_f32_checked`, `mk_rope_rebase_keys_f32`):
  - Supports Gemma4/Bolt proportional partial RoPE, NeoX split-half, interleaved NORM, and pure-NoPE (`MK_ROPE_NONE`), optional per-pair `freq_factors`, `|delta_pos| <= 2^53 - 1`, pre-narrowing `FLT_MAX` validation, and fail-closed post-RoPE K-norm and YaRN `ext_factor` guards.
- **Built-in Crypto, Canonical Manifest Bundle Verification, Cache Salting, & Confined POSIX Loader**:
  - IEEE 802.3 CRC32 (`mk_crc32`), FIPS 180-4 SHA-256 (`mk_sha256`), RFC 2104 HMAC-SHA256 (`mk_hmac_sha256`, `mk_hmac_sha256_verify_hex` with key-pad zeroization), constant-time comparison (`mk_ct_eq`, `mk_ct_eq_hex32`), combined `sha256(raw || 0x01 || page)` checksum (`mk_combined_page_checksum`).
  - Closed-schema RFC 8259 manifest parser & canonical serializer (`mk_manifest_parse`, `mk_manifest_canonical_signing_json`, `mk_base_fingerprint_parse`, `mk_verify_manifest_json_hmac`), complete authenticated-bundle provenance verifier (`mk_verify_manifest_bundle`), full 4-digest hybrid serving-contract verifier (`mk_hybrid_envelope_verify_serving_contract`), cross-language prefix-cache isolation salt (`mk_derive_cache_salt`, `mk_escape_standard_cache_salt`), and descriptor-pinned `mk_read_file_confined()` (`open(O_DIRECTORY)` + component-wise `openat(..., O_NOFOLLOW)` + leaf `O_NONBLOCK` + `fstat(S_ISREG)` + hard byte ceiling).

## Build & Test (ASan + UBSan + Conformance)

```bash
cd c
make test
# Also verify with Clang:
make clean && make CC=clang CXX=clang++ test
# Custom conformance directory (defaults to ../conformance):
./build/test_mongrelkv_c --conformance /path/to/conformance
```

## License

Dual-licensed under **MIT OR Apache-2.0**.
