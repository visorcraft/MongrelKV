# MongrelKV Engine Adapters

The [MongrelKV](https://github.com/VisorCraft/MongrelKV) open standard separates the engine-agnostic wire format (`spec/`, `conformance/`, `rust/`, `python/`, `c/`) from runtime-specific KV and recurrent-state hydration.

## Official Adapter in This Repository

- **[`adapters/mlx/`](mlx/)** (`mongrelkv-mlx`): Standalone Apple Silicon adapter that consumes the canonical `mongrelkv` Python package (zero duplicated codec code) and hydrates `.mkkv` v1/v2, `MHSP` v1/v2, and `CHSP` v1/v2 pages directly into **stock unmodified `mlx-lm`** caches (`KVCache`, untouched `RotatingKVCache`, `CacheList(KVCache, KVCache)` with `QSAIndexer`, and FP32 `ArraysCache`).

## Inference Engine Adoption Matrix

| Engine | Language / Binding | Consumes From `MongrelKV` | Supported Formats & Notes |
| --- | --- | --- | --- |
| **`mlx-lm`** | Python (`adapters/mlx/` or upstream `mlx_lm.models.mongrelkv`) | `python/` (`mongrelkv`) | `.mkkv` v1/v2 sparse `fa_5_11_17_23` + RoPE rebase, `MHSP` v1/v2 (Qwen4 GDN/QSA/PLE), `CHSP` v1/v2 (Cascade 3 Mamba-2 + NoPE) |
| **`vLLM` (V1)** | Python (`MongrelKVConnector`) | `python/` (`mongrelkv`) | HMA group-scoped global KV injection, SWA isolation, `MHSP`/`CHSP` TP-sharded `MambaSpec` injection, `pos_offset` prefix caching |
| **`SGLang`** | Python (`sglang.srt.mem_cache.mongrelkv`) | `python/` (`mongrelkv`) | `SWAKVPool` & NHD/HND `MHATokenToKVPool`, `HybridReqToTokenPool`/`MambaPool`/`QSATokenToKVPool`, unforgeable `RadixCache` salting |
| **`llama.cpp`** | C11 / C++17 (`server-mongrelkv`) | `c/mongrelkv.h` | Single-header zero-dep C11/C++17 codec, bounded tenant-isolated page cache, partial RoPE delta rebasing |
| **`tripi`** | C11 (`tripi_qwen4_mhsp.h`, `tripi_nemotron_h.h`) | `c/mongrelkv.h` | Native Qwen4 `MHSP` (`[NV, DV, DK]` FP32 GDN + QSA + PLE) and Cascade 3 `CHSP` (Mamba-2 + NoPE) execution |
| **`oMLX`** *(planned)* | Python / MLX | `python/` + `adapters/mlx/` | Native Apple Silicon continuous-batching server hydration via `mongrelkv-mlx` |
| **`Project Maya`** *(planned)* | C++17 / CUDA | `c/mongrelkv.h` | Direct `#include "mongrelkv.h"` zero-dep page decode, HMAC verify, and FP64 RoPE rebase |
| **`mistral.rs`** *(planned)* | Rust | `rust/` (`mongrelkv` crate) | Native Rust zero-copy decode, dequant, HMAC verification, and paged-attention hydration |
| **`Tessera`** *(planned)* | Rust | `rust/` (`mongrelkv` crate) | Multi-platform Rust engine consuming the zero-dep `mongrelkv` crate directly |
| **`Magnitude`** *(planned)* | Local GPU / RAM / SSD | `rust/` / `c/mongrelkv.h` | GPU/RAM/SSD tiered spilling local engine leveraging `MKKV` v2, `MHSP` v2 (`3.22x`), and `CHSP` v2 (`3.42x`) disk-quant pages |
