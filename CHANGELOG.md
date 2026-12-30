# Changelog

All notable changes to **MongrelKV™** are documented in this file.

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
