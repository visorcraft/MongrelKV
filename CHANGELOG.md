# Changelog

All notable changes to **MongrelKV™** are documented in this file.

## [1.1.0] - 2027-01-01

### Performance & Added
- **Parallel Direct-Buffer MKKV / MHSP / CHSP Encoding & Fast Quantization (`c/mongrelkv.h`, `rust/src/{mkkv,mhsp,chsp,hybrid}.rs`):**
  - Added parallel direct-buffer encoders (`mk_mkkv_encode_v1_parallel`, `mk_mkkv_encode_v2_parallel`, `mk_mhsp_encode_parallel`, `mk_chsp_encode_parallel`) and fast direct quantization/envelope writers in the C11/C++17 header, along with parallel quantization and zero-copy direct-buffer encoding (`encode_with_quant_threads`, `write_direct`, `encode_into`) in the Rust reference crate.
  - Added cross-codec roundtrip, parallel equivalence, and conformance test coverage in `c/tests/test_mongrelkv_c.c`, `c/tests/test_mongrelkv_cpp.cpp`, and `rust/tests/conformance_tests.rs`.

### Fixed
- **Portable x86 SHA-NI Detection (`c/mongrelkv.h`):**
  - Replaced `__builtin_cpu_supports` with inline `<cpuid.h>` detection for x86 SHA-NI feature probing.

## [1.0.3] - 2026-12-31

### Added
- **Cross-Language `generic_mla` Scope (`scope_id=9`, `spec/MKKV-v2.md`, `c/`, `rust/`, `python/`):**
  - Standardized `generic_mla` (`scope_id=9`) as a dynamic (`1..=64` strictly ascending) K-only 1-plane MLA latent scope (`v_data_len == 0`, `v_scales_len == 0`, 1-plane FP32 memory accounting, rejected in strict Bolt E4B geometry).
  - Updated C11/C++17 (`c/mongrelkv.h`), Rust (`rust/src/mkkv.rs`), and Python (`python/mongrelkv/mkkv.py`, `python/mongrelkv/__init__.py` exporting `is_mla_scope`) codecs and direct FP32/BF16/FP16 dequantizers to omit V payloads and enforce K-only invariants fail-closed.
  - Added optional `allow_mla_int4` policy flag to Python `verify_page_security` and `load_mongrelkv_page` (`python/mongrelkv/security.py`) to reject `int4_g32` on `generic_mla` pages when production policy requires `bf16` / `int8_g32`.
  - Added roundtrip and negative conformance tests in `c/tests/test_mongrelkv_c.c`, `c/tests/test_mongrelkv_cpp.cpp`, `rust/tests/conformance_tests.rs`, and `python/tests/test_mongrelkv_ref.py`.

## [1.0.2] - 2026-12-31

### Added & Fixed
- **Cross-Language `generic_global` Scope (`scope_id=8`, `spec/MKKV-v2.md`, `c/`, `rust/`, `python/`, `adapters/mlx/`):**
  - Standardized `generic_global` (`scope_id=8`) with mandatory global-layer coverage validation for Gemma 4 30L/60L/E2B across the C11/C++17 header, Rust reference crate, Python SDK, and MLX adapter.
- **Python Codec & Security (`python/`):**
  - Added zero-dequant metadata validation, raw recurrent state paths across MHSP/CHSP, and pure-GQA partial-overlap handling.
- **MLX Adapter (`adapters/mlx/`):**
  - Added page/hydration caching, pure-GQA partial-overlap support, and `scope_id=8` compatibility.

## [1.0.1] - 2026-12-31

### Performance & Fixed
- **C11 / C++17 Single-Header Library (`c/mongrelkv.h`):**
  - Replaced bit-by-bit `mk_crc32` with slicing-by-8 + hardware acceleration (`10.5×–16.3×` faster) and accelerated `mk_sha256` (`3.7×–4.6×` faster) while maintaining strict C11/C++17 zero-dependency compatibility and exact wire conformance.
- **Rust Reference Crate (`rust/`):**
  - Eliminated redundant full-buffer hashing and intermediate FP32 allocations across MKKV, MHSP, CHSP, and RoPE rebasing with zero `clippy -D warnings` issues and full conformance test parity.
- **Python SDK & MLX Adapter (`python/`, `adapters/mlx/`):**
  - Added lazy zero-materialization MKKV wire validation (`265×–319×` faster metadata/integrity validation with zero 256 MiB FP32 scratch allocation) and direct BF16 MLX hydration (`5.14×` faster).

## [1.0.0] - 2026-12-30

### Added
- **Normative Specifications (`spec/`):**
  - [`spec/MKKV-v2.md`](spec/MKKV-v2.md): Sparse global-only attention KV-cache binary page format (magic `"MKKV"`, v1 uniform & v2 mixed per-layer `bf16` / `int8_g32` / `int4_g32`, FP64 RoPE rebasing).
  - [`spec/MHSP-v2.md`](spec/MHSP-v2.md): Qwen4 hybrid recurrent-state binary page format (magic `"MHSP"`, QSA KV + 64-entry indexer ring/pool + GDN `[NV, DV, DK]` with disk-only `Int8Group32`/`Bf16` + PLE + `tok_hist`).
  - [`spec/CHSP-v2.md`](spec/CHSP-v2.md): Cascade 3 hybrid recurrent-state binary page format (magic `"CHSP"`, Mamba-2 conv/SSM with disk-only `Int8Group32`/`Bf16` + `F16`/`Q8_0` attention KV + pure-NoPE preservation + `last_hidden`).
  - [`spec/SECURITY.md`](spec/SECURITY.md): Fail-closed cryptographic integrity (CRC32, SHA-256, combined `.raw`+page checksum, RFC 2104 HMAC-SHA256), `256 MiB` decompression-bomb ceilings, `O_NOFOLLOW` confined file loading, and multi-tenant prefix-cache isolation.
- **Reference Libraries:**
  - Rust crate (`rust/`, `mongrelkv 1.0.0`, `rust-version = "1.87"`).
  - Python package & CLI (`python/`, `mongrelkv 1.0.0`, `mongrelkv-verify`).
  - Single-header C11 / C++17 library (`c/mongrelkv.h`, zero dependencies beyond libc and `<math.h>`).
  - Standalone `mlx-lm` adapter (`adapters/mlx/`).
- **Conformance Suite (`conformance/`):** 59 cross-language vectors (11 positive pages, 33 adversarial negative fixtures, 3 RoPE rebasing references, 1 numeric parity boundary vector, 3 security bundles, and 8 negative security manifests).
- **Documentation & Governance:** VisorCraft documentation index (`docs/README.md`, `docs/QUICKSTART.md`, `docs/INTEGRATION_GUIDE.md`), `TRADEMARKS.md`, `SECURITY.md`, `CONTRIBUTING.md`, and CI workflow (`.github/workflows/ci.yml`).
