# MongrelKV C11 / C++17 Single-Header Reference Library (`mongrelkv.h`)

Zero-dependency, fail-closed single-header C11 / C++17 implementation of the
[MongrelKV](https://github.com/VisorCraft/MongrelKV) open binary page standard
(`MKKV` v1/v2, `MHSP` v1/v2, `CHSP` v1/v2), designed for drop-in adoption by
C/C++/CUDA inference engines (`llama.cpp`, `tripi`, `Project Maya`, etc.).

## Quickstart

In **one** C or C++ source file:

```c
#define MONGRELKV_IMPLEMENTATION
#include "mongrelkv.h"
```

In every other source file:

```c
#include "mongrelkv.h"
```

Link with `-lm` on POSIX systems. Optionally `#define MONGRELKV_STATIC` before
including to emit all functions with `static` linkage.

## Supported Formats & Features

- **`MKKV` v1 / v2** (`mk_mkkv_parse`, `mk_mkkv_dequantize_layer`, `mk_mkkv_encode_v1`, `mk_mkkv_encode_v2`):
  - Uniform v1 (`bf16`, `int8_g32`, `int4_g32` two's-complement signed `[-8, 7]` nibbles) and mixed per-layer v2 (e.g. Bolt E4B `fa_5_11_17_23` with `l23q8_restq4`).
  - Zero-copy parsed views pointing into the caller's byte buffer (`mk_mkkv_page_free` frees only the descriptor table).
- **`MHSP` v1 / v2** (`mk_mhsp_decode`, `mk_mhsp_encode`, `mk_mhsp_page_free`):
  - Qwen4 hybrid GDN (`[NV, DV, DK]`) + QSA (`F16`/`Q8_0` KV + 64-entry indexer ring + pooled keys) + PLE conv + `tok_hist` + `last_h_nextn` + optional MTP layer.
  - Restores v2 disk-quantized `gdn.state` (`Int8Group32` / `Bf16`, `3.22x` disk reduction) once to FP32 on decode.
- **`CHSP` v1 / v2** (`mk_chsp_decode`, `mk_chsp_encode`, `mk_chsp_page_free`):
  - Cascade 3 hybrid Mamba-2 (`conv_state` + `ssm_state`) + attention KV (`F16`/`Q8_0`; rejects `kv_type=2` F32) + pure-NoPE (`rope_dim=0`) + `last_hidden`.
  - Restores v2 disk-quantized `ssm_state` (`Int8Group32` / `Bf16`, `3.42x` disk reduction) once to FP32 on decode.
- **FP64-Accumulated RoPE Position Rebasing** (`mk_rope_rebase_keys_f32`):
  - Supports Gemma4/Bolt proportional partial RoPE, NeoX split-half, interleaved NORM, and pure-NoPE (`MK_ROPE_NONE`), with fail-closed post-RoPE K-norm guard.
- **Built-in Crypto & Confined POSIX File Loader**:
  - IEEE-754 CRC32 (`mk_crc32`), FIPS 180-4 SHA-256 (`mk_sha256`), RFC 2104 HMAC-SHA256 (`mk_hmac_sha256`, `mk_hmac_sha256_verify_hex`, `mk_verify_manifest_json_hmac` with key-pad zeroization), constant-time comparison (`mk_ct_eq`, `mk_ct_eq_hex32`), combined `sha256(raw || 0x01 || page)` checksum, and `mk_read_file_confined()` (`openat(..., O_NOFOLLOW | O_NONBLOCK)` + `fstat(S_ISREG)` + hard byte ceiling).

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
