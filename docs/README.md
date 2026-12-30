# MongrelKV™ Documentation Index

Welcome to the documentation for **MongrelKV™**, the open-standard binary wire format and conformance suite for precomputed KV-cache and hybrid recurrent-state memory pages.

## Getting Started

- [Quick Start](QUICKSTART.md) — Runnable Rust, Python, single-header C11/C++17, and `mongrelkv-verify` CLI examples.
- [Engine Integration Guide](INTEGRATION_GUIDE.md) — Normative engine integration contract (manifest authentication, `O_NOFOLLOW`, RoPE rebasing vs `pos_offset = 0`, pure-NoPE preservation, multi-tenant prefix-cache isolation, and conformance gating).
- [Adapters Guide](../adapters/README.md) — Standalone engine adapter packaging (including the in-repo `mlx-lm` plugin).

## Normative Specifications

- [MongrelKV v1 / v2 (`spec/MKKV-v2.md`)](../spec/MKKV-v2.md) — Sparse global-only attention KV-cache binary page format (magic `"MKKV"`).
- [MHSP v1 / v2 (`spec/MHSP-v2.md`)](../spec/MHSP-v2.md) — Qwen4 hybrid recurrent-state binary page format (`QSA + GDN + PLE`, magic `"MHSP"`).
- [CHSP v1 / v2 (`spec/CHSP-v2.md`)](../spec/CHSP-v2.md) — Cascade 3 hybrid recurrent-state binary page format (`Mamba-2 + Attention / NoPE`, magic `"CHSP"`).
- [Security & Isolation (`spec/SECURITY.md`)](../spec/SECURITY.md) — Cryptographic integrity, canonical HMAC-SHA256 manifests, `256 MiB` decompression-bomb ceilings, `O_NOFOLLOW` confinement, and multi-tenant cache isolation.

## Conformance & Reference SDKs

- [Conformance Suite](../conformance/README.md) — Machine-readable index (`conformance/vectors.json`) of all 59 positive, negative, security, RoPE, and numeric parity test vectors.
- **Rust crate (`rust/`):** Minimal-dependency `mongrelkv` crate (`rust-version = "1.87"`).
- **Python package (`python/`):** Lightweight `mongrelkv` package and `mongrelkv-verify` CLI (`Python >= 3.10`).
- **Single-header C11 / C++17 (`c/mongrelkv.h`):** Zero-dependency header-only codec, verifier, and RoPE rebaser.

## Governance & Policies

- [Contributing](../CONTRIBUTING.md)
- [Security Policy](../SECURITY.md)
- [Changelog](../CHANGELOG.md)
- [Trademark Policy](../TRADEMARKS.md)
