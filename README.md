<p align="center">
  <img src="assets/mongrel.png" alt="MongrelKV logo" width="250" />
</p>

<h1 align="center">MongrelKV™</h1>

<p align="center">
  <b>Open-standard binary wire formats, normative specifications, cross-language conformance suite, and zero-bloat reference libraries for portable precomputed KV-cache and hybrid recurrent-state memory pages.</b>
  <br />
  Sparse global-only KV pages (<code>"MKKV"</code> v1/v2) · Qwen4 GDN + QSA + PLE hybrid state (<code>"MHSP"</code> v1/v2/v3 incl. multimodal Canvas M-RoPE) · Cascade 3 Mamba-2 + NoPE hybrid state (<code>"CHSP"</code> v1/v2) · disk-only <code>Int8Group32</code> / <code>Bf16</code> recurrent quantization · FP64 RoPE rebasing · CRC32 / SHA-256 / RFC 2104 HMAC-SHA256 provenance · <code>O_NOFOLLOW</code> confined loading · multi-tenant prefix-cache isolation · Rust, Python, and single-header C11/C++17
</p>

<p align="center">
  <a href="LICENSE-APACHE"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg" alt="License: MIT OR Apache-2.0" /></a>
  <a href="https://github.com/VisorCraft/MongrelKV/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/VisorCraft/MongrelKV/ci.yml?branch=main&amp;label=CI" alt="CI" /></a>
  <img src="https://img.shields.io/badge/codecs-Rust%20%7C%20Python%20%7C%20C11%2FC%2B%2B17-000000" alt="Codecs: Rust | Python | C11/C++17" />
  <a href="conformance/vectors.json"><img src="https://img.shields.io/badge/conformance-89%2F89%20vectors-2ea44f" alt="Conformance: 89/89 vectors" /></a>
  <img src="https://img.shields.io/badge/formats-MKKV%20%7C%20MHSP%20%7C%20CHSP-4B8BBE" alt="Formats: MKKV | MHSP | CHSP" />
  <a href="TRADEMARKS.md"><img src="https://img.shields.io/badge/trademarks-VisorCraft%20Policy-333333" alt="Trademark Policy" /></a>
</p>

---

## What is MongrelKV?

Modern LLM inference engines repeatedly re-prefill identical documents, system prompts, and episodic memory packs across queries and runtimes. **MongrelKV** defines compact, self-describing, cryptographically bound binary page formats that serialize precomputed attention KV caches and hybrid recurrent states once, store them cleanly on disk/RAM/SSD, and inject them directly into any conformant inference engine without re-prefilling raw tokens. **New to MongrelKV? Start with the [Quick Start](docs/QUICKSTART.md) or browse the [Documentation Index](docs/README.md).**

- **Sparse Global-Only KV Pages (MongrelKV v1/v2, magic `"MKKV"`):** For hybrid Global + Sliding-Window Attention (SWA) models (such as Gemma 4 / Bolt E4B), stores only the sparse global full-attention layers (`fa_5_11_17_23`, layers `{5, 11, 17, 23}`) in mixed per-layer precision (`l23q8_restq4`: INT8-G32 on layer 23, signed two's-complement INT4-G32 `[-8, 7]` on layers `{5, 11, 17}`), with FP64-accumulated RoPE position rebasing and safe empty-SWA compaction.
- **Hybrid Recurrent-State Pages (`MHSP` v1/v2/v3 & `CHSP` v1/v2):** Serializes full prefill state for hybrid linear-attention and Mamba-2 architectures with **disk-only recurrent quantization** (`Int8Group32` or `Bf16` restored once to FP32 on load so live recurrence executes in full precision):
  - **Qwen4 GDN + QSA + PLE (`MHSP` v1/v2/v3):** `3.22x`-`3.76x` page compression on Qwen4-35B-A3B geometry, canonical `[NV, DV, DK]` GDN layout, per-component TP conv sharding, plus additive `MHSP v3` (272-byte header with 44-byte `[228..272)` multimodal extension carrying `mrope_delta`, `mrope_sec`, `mm_flags`, `next_image_idx`, and 256-bit `media_digest`).
  - **Cascade 3 Mamba-2 + Attention (`CHSP` v2):** `3.42x` page compression on Cascade 3 30B-A3B geometry, preserving pure-NoPE (`rope_dim = 0`) attention layers.
- **Fail-Closed Security & Provenance:** Every format enforces strict framing, overflow checks, configurable decompression-bomb ceilings (default `1 GiB` wire / `4 GiB` expanded FP32 on 64-bit, up to `4 GiB` / `16 GiB` hard caps), NaN/Inf rejection, IEEE CRC32, SHA-256, combined `.raw`+page checksums, RFC 2104 HMAC-SHA256 manifests, mandatory manifest provenance for `system_prompt_sha256` and `base_fingerprint` (`vo_basis_sha256` + `is_oscar_rv_folded`), `O_NOFOLLOW` confined file loading, and multi-tenant prefix-cache isolation.

---

## Format Summary

| Format | Magic | Versions | Target Architectures | Quantization & Highlights | Specification |
|---|---|---|---|---|---|
| **Sparse Attention KV** | `MKKV` | `v1`, `v2` | Global + SWA Transformers (Bolt E4B / Gemma 4) & MLA (`scope_id=9`, DeepSeek) | v1 uniform `bf16` / `int8_g32` / `int4_g32` (`[-8, 7]`); v2 mixed per-layer (`quant_id=0xFF`, `layer_quant_id` `1..=7`, incl. `l23q8_restq4`, RoPE-free V FWHT, and MLA `H_512` / `H_512 (+) I_64` FWHT); FP64 proportional/NeoX/norm RoPE rebasing | [`spec/MKKV-v2.md`](spec/MKKV-v2.md) |
| **Qwen4 Hybrid State** | `MHSP` | `v1`, `v2`, `v3` | Qwen4 (GDN + QSA + PLE) & Multimodal Canvas M-RoPE VLMs | 152 B common envelope (4x SHA-256 fingerprints) + QSA `F16`/`Q8_0` KV + 64-entry indexer ring/pool + GDN `[NV, DV, DK]` (`v1` FP32; `v2` `Int8Group32` `3.22x`-`3.76x` / `Bf16` -> FP32; `v3` 272 B header adding 44 B multimodal `mrope_delta`/`mrope_sec`/`media_digest` block across FP32/`Int8Group32`/`Bf16`) + PLE `SHORT_CONV` | [`spec/MHSP-v2.md`](spec/MHSP-v2.md), [`spec/MHSP-v3.md`](spec/MHSP-v3.md) |
| **Cascade 3 Hybrid State** | `CHSP` | `v1`, `v2` | Cascade 3 (Mamba-2 + Attention / NoPE) | 152 B common envelope + Mamba-2 conv & SSM (`v1` FP32; `v2` `Int8Group32` `3.42x` / `Bf16` -> FP32) + `F16`/`Q8_0` attention KV (`F32` rejected; pure-NoPE `rope_dim=0` preserved) + `last_hidden` | [`spec/CHSP-v2.md`](spec/CHSP-v2.md) |
| **Security & Provenance** | — | — | All formats | CRC32, SHA-256, combined checksum, HMAC-SHA256, `system_prompt_sha256`, `vo_basis_sha256`, `O_NOFOLLOW`, NaN/Inf rejection, prefix-cache isolation | [`spec/SECURITY.md`](spec/SECURITY.md) |

---

## Quick Start

See [`docs/QUICKSTART.md`](docs/QUICKSTART.md) for full runnable examples across all three languages.

### Rust (`rust/`)

```bash
cd rust
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

### Python (`python/`)

```bash
pip install -e ./python
mongrelkv-verify conformance/positive/mkkv_v2_mixed_l23q8_restq4.mkkv
mongrelkv-verify --conformance conformance/
```

### Single-Header C11 / C++17 (`c/mongrelkv.h`)

Drop `c/mongrelkv.h` into any C11 or C++17 project (zero dependencies beyond libc and `<math.h>`). Define `MONGRELKV_IMPLEMENTATION` in exactly one translation unit:

```bash
cd c
make test
```

---

## Conformance & Security

Any engine or language binding claiming **MongrelKV Conformant** status MUST pass every check in [`conformance/vectors.json`](conformance/vectors.json) (see [`conformance/README.md`](conformance/README.md) and [`spec/SECURITY.md`](spec/SECURITY.md)); the in-repository Rust, Python, and C11/C++17 reference implementations pass all **89/89** vectors:

1. **Positive Fixtures (`18/18`):** Decode every MongrelKV (including v2 Hadamard FWHT on RoPE-free V and MLA `d=512`/`576`), `MHSP` v1/v2/v3 (including multimodal `FP32`/`Int8Group32`/`Bf16`), and `CHSP` v1/v2 file, match exact byte lengths, IEEE 802.3 CRC32, SHA-256, and little-endian FP32 dequantized/restored SHA-256 digests bit-for-bit, and re-encode deterministically.
2. **Security, Canonical Manifest HMAC, & Cache-Salt Parity:** Verify the frozen HMAC-SHA256 golden manifest in both compact and pretty-printed form (`4490e62d1234e7f69ac29ee90d171dcf352c6a9051b7de3ba25ccf621174f5d2`), verify the cross-language binary prefix-cache isolation salt (`security.cache_salt_golden`), verify the complete authenticated bound bundle (`.raw` + `content_hash` + combined `checksum` + `system_prompt_sha256` + `vo_basis_sha256` + `is_oscar_rv_folded` + HMAC), and reject all `8` negative security vectors fail-closed.
3. **RoPE Position Rebasing (`3/3`) & Numeric Parity:** Match `gemma4_proportional`, `neox`, and `norm` reference outputs within `1e-6` while preserving unrotated dimensions bit-for-bit, and match the exact `Q8_0` direct-FP32-division boundary vector (`numeric_parity.q8_0_direct_division_boundary`).
4. **Adversarial Negative Fixtures (`56/56`):** Reject every corrupted, truncated, trailing-byte, bad-magic, bad-version, unknown `layer_quant_id`, FWHT non-power-of-2 / wrong-scope / bad-`head_dim`, `enable_thinking=1`, `kv_type=F32`, non-canonical `Int8Group32`, spoofed `is_global`, MHSP `prefix_token_sha256` mismatch, MHSP v3 header/flags/multimodal constraint violation, `CHSP` v3 rejection, CHSP `ssm_inner_size` mismatch / invalid `layer_pattern` / embedded NUL `position_contract`, and NaN/Inf fixture fail-closed at the designated validation stage.

---

## Ecosystem Integrations

In-repository certification covers the Rust (`rust/`), Python (`python/`), and single-header C11/C++17 (`c/mongrelkv.h`) reference codecs plus the standalone stock `mlx-lm` adapter (`adapters/mlx/`). See [`docs/INTEGRATION_GUIDE.md`](docs/INTEGRATION_GUIDE.md) and [`adapters/README.md`](adapters/README.md) for engine integration rules.

| Engine / Runtime | Language | Integration Path | Supported Formats | Scope |
|---|---|---|---|---|
| **mlx-lm (`adapters/mlx/`)** | Python / MLX | In-repo standalone plugin ([`adapters/mlx/`](adapters/mlx/)) | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | In-repo adapter |
| **llama.cpp** | C++ / C | VisorCraft fork (`feat/mongrelkv-v2-sparse-kv`, `c/mongrelkv.h` compatible) | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | Verified VisorCraft fork |
| **TriPi** | C / Metal / CUDA / NPU | VisorCraft `tripi v2.1.0` (`c/mongrelkv.h` compatible) | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | Verified VisorCraft engine |
| **vLLM (V1)** | Python / Triton | VisorCraft fork (`MongrelKVConnector`) | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | Verified VisorCraft fork |
| **SGLang** | Python / CUDA | VisorCraft fork (`SWAKVPool` & `HybridLinearKVPool`) | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | Verified VisorCraft fork |
| **mlx-lm / oMLX / Rapid-MLX / mlx-serve** | Python / MLX | VisorCraft Apple Silicon forks | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | Verified VisorCraft forks |
| **Tessera / Magnitude / MTPLX / Strata / Oxil / Uzu / Basalt / DankAttn / NanoAttention / TensorFold / tqllm / Splash** | Rust / C++ / CUDA / Metal | VisorCraft forks (`mongrelkv` crate or `c/mongrelkv.h`) | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | Verified VisorCraft forks |
| **Project Maya / Tintero / Yasakani / Sushi / Dunno-Engine / Inferd / Lux** | C++ / Zig / CUDA | VisorCraft forks (`c/mongrelkv.h` consumer) | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | Verified VisorCraft forks |

---

## Repository Layout

```text
.
├── assets/                # Brand logo assets
├── docs/                  # Documentation index, quickstart, and engine integration guide
├── spec/                  # Normative binary wire & security specifications
│   ├── MKKV-v2.md
│   ├── MHSP-v2.md
│   ├── MHSP-v3.md
│   ├── CHSP-v2.md
│   └── SECURITY.md
├── conformance/           # Official cross-language golden & negative fixtures (89/89)
│   ├── vectors.json       # Machine-readable digests, CRC32, HMAC, RoPE, numeric & negative index
│   ├── positive/          # 18 positive binary pages (MongrelKV v1/v2 incl. FWHT, MHSP v1/v2/v3, CHSP)
│   ├── security/          # Golden compact/pretty HMAC manifests, bound bundle, & negative manifests
│   ├── rope/              # FP64-rebased Gemma4 proportional / NeoX / Norm references
│   └── negative/          # 57 adversarial / malformed / CRC-corrupt test fixtures
├── rust/                  # Minimal-dep Rust reference crate (`mongrelkv`)
├── python/                # Lightweight Python reference package (`mongrelkv` + `mongrelkv-verify`)
├── c/                     # Single-header C11 / C++17 reference library (`mongrelkv.h`) + optional CUDA helpers (`mongrelkv_cuda.cuh`)
├── proofs/lean4/          # Machine-checked Lean 4 wire, layout, zero-borrow, & Walsh-Hadamard proofs (45/45, 0 sorry)
├── adapters/              # Standalone engine adapters (stock `mlx-lm` plugin)
├── SECURITY.md            # Vulnerability disclosure policy
├── CONTRIBUTING.md        # Contribution & conformance guidelines
├── CHANGELOG.md           # Release history
└── TRADEMARKS.md          # VisorCraft trademark policy
```

---

## License & Trademarks

Dual-licensed under either of:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.

**Trademarks:** **MongrelKV™** and the MongrelKV logo are trademarks of VisorCraft. The MIT and Apache-2.0 licenses do not grant trademark rights; see [`TRADEMARKS.md`](TRADEMARKS.md) for permitted uses and guidelines.
