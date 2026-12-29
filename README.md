# MongrelKV

**Open-standard binary wire formats, normative specifications, cross-language conformance suite, and zero-bloat reference libraries (Rust, Python, single-header C11/C++17) for portable precomputed KV-cache and hybrid recurrent-state memory pages.**

Repository: [`https://github.com/VisorCraft/MongrelKV`](https://github.com/VisorCraft/MongrelKV)

---

## Why MongrelKV?

Modern LLM inference engines repeatedly re-prefill identical documents, system prompts, and episodic memory packs across queries and runtimes. **MongrelKV** defines compact, self-describing, cryptographically bound binary page formats that serialize precomputed attention KV caches and hybrid recurrent states once, store them cleanly on disk/RAM/SSD, and inject them directly into any conformant inference engine without re-prefilling raw tokens:

- **Sparse Global-Only KV Pages (MongrelKV v1/v2, magic `"MKKV"`):** For hybrid Global + Sliding-Window Attention (SWA) models (such as Gemma 4 / Bolt E4B), stores only the sparse global full-attention layers (`fa_5_11_17_23`, layers `{5, 11, 17, 23}`) in mixed per-layer precision (`l23q8_restq4`: INT8-G32 on layer 23, signed two's-complement INT4-G32 `[-8, 7]` on layers `{5, 11, 17}`), with FP64-accumulated RoPE position rebasing and safe empty-SWA compaction.
- **Hybrid Recurrent-State Pages (`MHSP` v1/v2 & `CHSP` v1/v2):** Serializes full prefill state for hybrid linear-attention and Mamba-2 architectures with **disk-only recurrent quantization** (`Int8Group32` or `Bf16` restored once to FP32 on load so live recurrence executes in full precision):
  - **Qwen4 GDN + QSA + PLE (`MHSP` v2):** `3.22x` page compression on Qwen4-27B geometry, canonical `[NV, DV, DK]` GDN layout, per-component TP conv sharding.
  - **Cascade 3 Mamba-2 + Attention (`CHSP` v2):** `3.42x` page compression on Cascade 3 30B-A3B geometry, preserving pure-NoPE (`rope_dim = 0`) attention layers.
- **Fail-Closed Security & Provenance:** Every format enforces strict framing, overflow checks, decompression-bomb ceilings (`256 MiB`), NaN/Inf rejection, IEEE CRC32, SHA-256, combined `.raw`+page checksums, RFC 2104 HMAC-SHA256 manifests, mandatory manifest provenance for `system_prompt_sha256` and `base_fingerprint` (`vo_basis_sha256` + `is_oscar_rv_folded`), `O_NOFOLLOW` confined file loading, and multi-tenant prefix-cache isolation.

---

## Format Summary

| Format | Magic | Versions | Target Architectures | Quantization & Highlights | Specification |
|---|---|---|---|---|---|
| **Sparse Attention KV** | `MKKV` | `v1`, `v2` | Global + SWA Transformers (e.g., Bolt E4B / Gemma 4) | v1 uniform `bf16` / `int8_g32` / `int4_g32` (`[-8, 7]`); v2 mixed per-layer (`quant_id=0xFF`, e.g., `l23q8_restq4`); FP64 proportional/NeoX/norm RoPE rebasing | [`spec/MKKV-v2.md`](spec/MKKV-v2.md) |
| **Qwen4 Hybrid State** | `MHSP` | `v1`, `v2` | Qwen4 (GDN + QSA + PLE) | 152 B common envelope (4x SHA-256 fingerprints) + QSA `F16`/`Q8_0` KV + 64-entry indexer ring/pool + GDN `[NV, DV, DK]` (`v1` FP32; `v2` `Int8Group32` `3.22x` / `Bf16` -> FP32) + PLE `SHORT_CONV` | [`spec/MHSP-v2.md`](spec/MHSP-v2.md) |
| **Cascade 3 Hybrid State** | `CHSP` | `v1`, `v2` | Cascade 3 (Mamba-2 + Attention / NoPE) | 152 B common envelope + Mamba-2 conv & SSM (`v1` FP32; `v2` `Int8Group32` `3.42x` / `Bf16` -> FP32) + `F16`/`Q8_0` attention KV (`F32` rejected; pure-NoPE `rope_dim=0` preserved) + `last_hidden` | [`spec/CHSP-v2.md`](spec/CHSP-v2.md) |
| **Security & Provenance** | — | — | All formats | CRC32, SHA-256, combined checksum, HMAC-SHA256, `system_prompt_sha256`, `vo_basis_sha256`, `O_NOFOLLOW`, NaN/Inf rejection, prefix-cache isolation | [`spec/SECURITY.md`](spec/SECURITY.md) |

---

## Repository Layout

```text
.
├── spec/                  # Normative binary wire & security specifications
│   ├── MKKV-v2.md
│   ├── MHSP-v2.md
│   ├── CHSP-v2.md
│   └── SECURITY.md
├── conformance/           # Official cross-language golden & negative fixtures
│   ├── vectors.json       # Machine-readable digests, CRC32, HMAC, RoPE, numeric & negative index
│   ├── positive/          # 11 positive binary pages (MongrelKV/MHSP/CHSP v1 & v2)
│   ├── security/          # Golden compact/pretty HMAC manifests, bound bundle, & negative manifests
│   ├── rope/              # FP64-rebased Gemma4 proportional / NeoX / Norm references
│   └── negative/          # 34 adversarial / malformed / CRC-corrupt test fixtures
├── rust/                  # Minimal-dep Rust reference crate (`mongrelkv`)
├── python/                # Lightweight Python reference package (`mongrelkv` + `mongrelkv-verify`)
├── c/                     # Single-header C11 / C++17 reference library (`mongrelkv.h`)
└── adapters/              # Standalone engine adapters (stock `mlx-lm` plugin)
```

---

## Quickstarts

### Rust (`rust/`)

Run from the repository root (so `conformance/positive/...` resolves cleanly):

```rust
use mongrelkv::{
    decode_mkkv, dequantize_mkkv_page_to_f32, rebase_rope_keys_f32,
    BOLT_GLOBAL_ROPE_BASE, BOLT_GLOBAL_ROPE_DIM, Result, RopeStyle,
};

fn main() -> Result<()> {
    let wire = std::fs::read("conformance/positive/mkkv_v2_mixed_l23q8_restq4.mkkv")?;
    let page = decode_mkkv(&wire)?;
    let (layers_k, _layers_v) = dequantize_mkkv_page_to_f32(&page)?;
    let _rebased_k0 = rebase_rope_keys_f32(
        &layers_k[0],
        page.layers[0].head_dim as usize,
        64,
        BOLT_GLOBAL_ROPE_DIM,
        BOLT_GLOBAL_ROPE_BASE,
        RopeStyle::Gemma4Proportional,
        1.0,
        None,
        false,
        0.0,
    )?;
    Ok(())
}
```

Run Rust conformance tests, clippy, and formatting checks:

```bash
cd rust
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

### Python (`python/`)

Run from the repository root:

```bash
pip install -e ./python
mongrelkv-verify conformance/positive/mkkv_v2_mixed_l23q8_restq4.mkkv
mongrelkv-verify --conformance conformance/
```

```python
from pathlib import Path
from mongrelkv import parse_mkkv

page = parse_mkkv(Path("conformance/positive/mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes())
k_f32, v_f32 = page.layers[0].k, page.layers[0].v  # finite FP32 [T, H_kv, D]
```

### Single-Header C11 / C++17 (`c/mongrelkv.h`)

Drop `c/mongrelkv.h` into any C11 or C++17 project (zero dependencies beyond libc and `<math.h>`).
Define `MONGRELKV_IMPLEMENTATION` in **one** translation unit and include `mongrelkv.h` without it everywhere else.
When compiling strict `-std=c11` on POSIX systems with standard headers included before `mongrelkv.h`, pass `-D_XOPEN_SOURCE=700` (or `-D_POSIX_C_SOURCE=200809L`) so `O_NOFOLLOW`/`O_DIRECTORY`/`openat()` are available (`mk_has_confined_posix_loader() == 1`):

```c
#define MONGRELKV_IMPLEMENTATION
#include "mongrelkv.h"
```

```bash
cd c
make test
```

---

## Conformance Verification

Any engine or language binding claiming **MongrelKV Conformant** status MUST pass every check in [`conformance/vectors.json`](conformance/vectors.json) (see [`conformance/README.md`](conformance/README.md)); the in-repository Rust, Python, and C11/C++17 reference implementations are verified against all categories below:

1. **Positive Fixtures (`11/11`):** Decode every MongrelKV, `MHSP`, and `CHSP` v1/v2 file, match exact byte lengths, IEEE 802.3 CRC32, SHA-256, and little-endian FP32 dequantized/restored SHA-256 digests bit-for-bit, and re-encode deterministically.
2. **Security, Canonical Manifest HMAC, & Cache-Salt Parity:** Verify the frozen HMAC-SHA256 golden manifest in both compact and pretty-printed form (`4490e62d1234e7f69ac29ee90d171dcf352c6a9051b7de3ba25ccf621174f5d2`), verify the cross-language binary prefix-cache isolation salt (`security.cache_salt_golden`), verify the complete authenticated bound bundle (`.raw` + `content_hash` + combined `checksum` + `system_prompt_sha256` + `vo_basis_sha256` + `is_oscar_rv_folded` + HMAC), and reject all `8` negative security vectors (corrupt CRC32, wrong HMAC key, prompt mismatch, base-fingerprint mismatch, manifest-less provenance bypass, unbound HMAC manifest, unknown manifest field, and duplicate manifest key).
3. **RoPE Position Rebasing (`3/3`) & Numeric Parity:** Match `gemma4_proportional`, `neox`, and `norm` reference outputs within `1e-6` while preserving unrotated dimensions bit-for-bit, and match the exact `Q8_0` direct-FP32-division boundary vector (`numeric_parity.q8_0_direct_division_boundary`).
4. **Adversarial Negative Fixtures (`33/33`):** Reject every corrupted, truncated, trailing-byte, bad-magic, bad-version, `enable_thinking=1`, `kv_type=F32`, non-canonical `Int8Group32` (both MongrelKV and hybrid), spoofed `is_global`, MHSP `prefix_token_sha256` mismatch, CHSP `ssm_inner_size` mismatch / invalid `layer_pattern` / embedded NUL `position_contract`, and NaN/Inf fixture fail-closed at the designated validation stage.

---

## Ecosystem & Engine Integration Targets

In-repository certification covers the Rust (`rust/`), Python (`python/`), and single-header C11/C++17 (`c/mongrelkv.h`) reference codecs plus the standalone stock `mlx-lm` adapter (`adapters/mlx/`). External inference engines maintain their own integrations independently against this specification and conformance suite:

| Engine / Runtime | Language | Integration Path | Supported Formats | Scope |
|---|---|---|---|---|
| **mlx-lm (`adapters/mlx/`)** | Python / MLX | In-repo standalone plugin ([`adapters/mlx/`](adapters/mlx/)) | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | In-repo adapter |
| **llama.cpp** | C++ / C | External engine integration (`c/mongrelkv.h` compatible) | MongrelKV v1/v2 | External ecosystem |
| **vLLM (V1)** | Python / Triton | External engine integration (`MongrelKVConnector`) | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | External ecosystem |
| **SGLang** | Python / CUDA | External engine integration (`SWAKVPool` & `HybridLinearKVPool`) | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | External ecosystem |
| **TriPi** | C / Metal / CUDA | External engine integration (`c/mongrelkv.h` compatible) | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | External ecosystem |
| **oMLX** | Python / MLX | External Apple Silicon server integration | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | External ecosystem |
| **Tessera / mistral.rs / Magnitude** | Rust | External Rust consumers of the `mongrelkv` crate | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | Target ecosystem |
| **Project Maya** | C++ / CUDA | External single-header [`c/mongrelkv.h`](c/mongrelkv.h) consumer | MongrelKV v1/v2, `MHSP` v1/v2, `CHSP` v1/v2 | Target ecosystem |

See [`adapters/README.md`](adapters/README.md) for integration guidelines across runtimes.

---

## License

Dual-licensed under either of:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.
