# Changelog

All notable changes to **MongrelKV™** are documented in this file.

## [1.2.1] - 2027-01-02

### Added & Performance
- **ARM64 Hardware IEEE-802.3 `__crc32d` Fast Path (`c/mongrelkv.h`, `c/tests/test_mongrelkv_c.c`):**
  - Added little-endian ARM64 hardware CRC32 acceleration (`MK_HAS_ARM64_CRC32` via `<arm_acle.h>` `__crc32b`/`__crc32h`/`__crc32w`/`__crc32d` with unaligned head/tail handling and `MONGRELKV_DISABLE_HW_SIMD` opt-out), compiling out the 8 KiB Slicing-by-8 lookup table when enabled and preserving the Slicing-by-8 fallback elsewhere.
  - Added exhaustive unaligned offset (`0..7`), length (`0..63`), NULL/empty, and incremental streaming parity tests against the bit-by-bit IEEE-802.3 reference in `c/tests/test_mongrelkv_c.c`.
- **MLX Adapter Parity: Stat-Verified Fast Path, 2 GiB Cache, VLM, FWHT, and MLA (`adapters/mlx/`):**
  - Added a TOCTOU-safe stat-verified hydrated-first fast path with `strict_disk_reverify` opt-out, canonical+lexical path-meta and pinned-source invalidation, per-tenant epoch guards, and caller-isolated manifest cloning.
  - Raised the default hydrated MLX cache budget to `2 GiB` and exposed LRU telemetry via `get_cache_stats()`.
  - Added VLM cache class support (`mlx_lm`, `mlx_vlm`, and vendored `rapid_mlx`), quantized `bfloat16` dtype/geometry inference, VLM adapter forwarding, and fail-closed diffusion rejection.
  - Added MKKV v2 FWHT (`layer_quant_id` 4/5) and pure compressed-latent MLA (`scope_id=9`, `layer_quant_id` 1-3 and 6/7) hydration with strict post-RoPE `position_contract` enforcement and pre-prefill supplied-cache validation/rollback.

## [1.2.0] - 2027-01-01

### Added & Performance
- **Zero-Borrow `w ^ 0x88888888` SWAR / AVX2 / F16C / AVX-VNNI / CUDA Fast Path (`c/mongrelkv.h`, `c/mongrelkv_cuda.cuh`, `rust/src/mkkv.rs`):**
  - Accelerated canonical `int4_g32` unpack, FP32/BF16/FP16 dequantization, and INT8-query dot products using branchless zero-borrow offset-8 XOR (`w ^ 0x88888888`) SWAR with runtime-dispatched AVX2/F16C/AVX-VNNI in C11/C++17 (no `-mavx2`/`-mavxvnni` required at compile time), optional CUDA `__dp4a` helpers (`c/mongrelkv_cuda.cuh`, up to `44.1×` FP16 dequant / `4.37×` INT8-query dot speedup), and 100% safe portable SWAR in Rust with `0.0` bit-exact parity across all existing wire blobs.
- **MKKV v2 Hadamard-Rotated (FWHT) `int4_g32` on RoPE-Free `V` & `scope_id=9` MLA (`spec/MKKV-v2.md`, `c/mongrelkv.h`, `rust/src/mkkv.rs`, `python/mongrelkv/`):**
  - Added backwards-compatible v2 `layer_quant_id` values `4=k_int8_v_int4_g32_fwht`, `5=k_int4_v_int4_g32_fwht` (scopes `0..=8`, RoPE-safe unrotated K + orthonormal `H_d`-rotated V), `6=mla_int4_g32_fwht` (`scope_id=9`, power-of-2 `head_dim` in `32..=32768`), and `7=mla_int4_g32_fwht_b512` (`scope_id=9`, `head_dim == 576`, RoPE-safe block-FWHT `H_512 (+) I_64`), cutting `int4_g32` quantization MSE by `-58.6%` to `-60.3%` on outlier-heavy activations.
  - Standardized canonical IEEE-754 binary64 `1 / sqrt(d)` bit constants across C11, Rust, and Python (`spec/MKKV-v2.md` §5.4), added scope-explicit Rust dequantization APIs (`dequantize_mkkv_layer_with_scope_to_{f32,bf16,f16}`) and page-level scope enforcement in `dequantize_mkkv_page_to_f32`, and added Python `allow_mla_int4_fwht` / `allow_kv_int4_fwht` policy controls.
  - Expanded the cross-language conformance suite from `59` to `68` vectors (`68/68`: `+4` positive FWHT vectors, `+5` adversarial negative FWHT vectors; all pre-existing fixtures unchanged) and enforced `expected_error` category checks and unified `strict_bolt_geometry=true` defaults across C, Rust, and Python runners.
- **Machine-Checked Lean 4 Formal Wire, Zero-Borrow, & Walsh-Hadamard Proofs (`proofs/lean4/`):**
  - Added `45/45` machine-checked, 0-`sorry`, zero-Mathlib Lean 4 theorems (`Int4Bijection`, `ZeroBorrowDP4A`, `WireBounds`, `Group32Layout`, `WalshHadamard` including iterative-butterfly equivalence `whtIter_eq_wht`) gated by `#verify_standard_axioms` (`VerifyAxioms.lean`) strictly to `{propext, Classical.choice, Quot.sound}`, wired into GitHub CI.
- **Python MHSP/CHSP Single-Join Encoding (`python/mongrelkv/{mhsp,chsp,security}.py`):**
  - Replaced incremental byte concatenation with immutable buffer collection and single-pass `b"".join(buffers)` with strict buffer-protocol accounting (`2.6×–2.9×` faster encode, `-66%` peak RAM).
- **Raised Default MKKV/MHSP Byte Caps & Exact Minimum-Cap Diagnostics (`c/mongrelkv.h`, `rust/src/mkkv.rs`, `python/mongrelkv/{mkkv,security}.py`):**
  - Raised default wire/decoded ceilings to `1 GiB` / `4 GiB` on 64-bit targets with fail-closed environment overrides (up to `4 GiB` / `16 GiB` hard caps) and exact full-page minimum byte cap hints in MKKV ceiling errors.

### Fixed
- **Rust `decode_mkkv_with_limits` Custom Decoded Ceiling Consistency (`rust/src/mkkv.rs`):**
  - Post-parse validation in `decode_mkkv_with_limits` now enforces the caller-supplied `max_decoded_bytes` consistently with parse-time budget accounting instead of re-reading the process default ceiling.
- **Rust 32-Bit Conformance Test Compatibility (`rust/tests/conformance_tests.rs`):**
  - Guarded 64-bit `MAX_MKKV_DECODED_BYTES` assertions and `HARD_MAX_*` overflow checks for 32-bit targets.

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
