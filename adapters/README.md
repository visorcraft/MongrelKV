# MongrelKV Engine Adapters

The [MongrelKV](https://github.com/VisorCraft/MongrelKV) open standard separates the engine-agnostic wire format (`spec/`, `conformance/`, `rust/`, `python/`, `c/`) from runtime-specific KV and recurrent-state hydration.

## Official Adapter in This Repository

- **[`adapters/mlx/`](mlx/)** (`mongrelkv-mlx`): Standalone Apple Silicon adapter that consumes the canonical `mongrelkv` Python package (zero duplicated codec code) and hydrates `.mkkv` v1/v2, `MHSP` v1/v2, and `CHSP` v1/v2 pages directly into **stock unmodified `mlx-lm`** caches (`KVCache`, untouched `RotatingKVCache`, `CacheList(KVCache, KVCache)` with `QSAIndexer`, and FP32 `ArraysCache`).

## Inference Engine Integration Matrix

In-repository testing covers `adapters/mlx/` on stock `mlx-lm` plus the Rust, Python, and single-header C11/C++17 reference codecs. External engines listed below maintain their own integrations independently in their respective repositories:

| Engine | Language / Binding | Consumes From `MongrelKV` | Supported Formats & Notes |
| --- | --- | --- | --- |
| **`mlx-lm`** *(in-repo)* | Python (`adapters/mlx/`) | `python/` (`mongrelkv`) | `.mkkv` v1/v2 sparse `fa_5_11_17_23` + signed `P_orig` RoPE rebase, `MHSP` v1/v2 (Qwen4 GDN/QSA/PLE), `CHSP` v1/v2 (Cascade 3 Mamba-2 + NoPE) |
| **`vLLM` (V1)** *(external)* | Python (`MongrelKVConnector`) | `python/` (`mongrelkv`) | HMA group-scoped global KV injection, SWA isolation, `MHSP`/`CHSP` TP-sharded `MambaSpec` injection, `pos_offset` prefix caching |
| **`SGLang`** *(external)* | Python (`sglang.srt.mem_cache.mongrelkv`) | `python/` (`mongrelkv`) | `SWAKVPool` & NHD/HND `MHATokenToKVPool`, `HybridReqToTokenPool`/`MambaPool`/`QSATokenToKVPool`, unforgeable `RadixCache` salting |
| **`llama.cpp`** *(external)* | C11 / C++17 (`server-mongrelkv`) | `c/mongrelkv.h` | Single-header zero-dep C11/C++17 codec, bounded tenant-isolated page cache, partial RoPE delta rebasing |
| **`tripi`** *(external)* | C11 (`tripi_qwen4_mhsp.h`, `tripi_nemotron_h.h`) | `c/mongrelkv.h` | Native Qwen4 `MHSP` (`[NV, DV, DK]` FP32 GDN + QSA + PLE) and Cascade 3 `CHSP` (Mamba-2 + NoPE) execution |
| **`oMLX`** *(external)* | Python / MLX | `python/` (`mongrelkv`) | Native Apple Silicon continuous-batching server hydration |
| **`Project Maya`** *(target)* | C++17 / CUDA | `c/mongrelkv.h` | Direct `#include "mongrelkv.h"` zero-dep page decode, HMAC verify, and FP64 RoPE rebase |
| **`mistral.rs`** *(target)* | Rust | `rust/` (`mongrelkv` crate) | Native Rust validated decode, dequant, HMAC verification, and paged-attention hydration (minimal crypto/serde deps) |
| **`Tessera`** *(target)* | Rust | `rust/` (`mongrelkv` crate) | Multi-platform Rust engine consuming the validated `mongrelkv` crate directly |
| **`Magnitude`** *(target)* | Local GPU / RAM / SSD | `rust/` / `c/mongrelkv.h` | GPU/RAM/SSD tiered spilling local engine leveraging `MKKV` v2, `MHSP` v2 (`3.22x`), and `CHSP` v2 (`3.42x`) disk-quant pages |
