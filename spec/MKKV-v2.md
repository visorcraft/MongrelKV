# MongrelKV™ v1 / v2 — Sparse Attention KV-Cache Binary Page Specification

**Status:** Normative (v1 / v2)
**Magic:** `0x4D 0x4B 0x4B 0x56` (`"MKKV"`)
**Endianness:** Little-endian for all multi-byte integers and IEEE-754 floats.
**Size Ceilings:** Default `MAX_MKKV_BLOB_BYTES = 1,073,741,824` bytes (`1 GiB`) wire and `MAX_MKKV_DECODED_BYTES = 4,294,967,296` bytes (`4 GiB` on 64-bit; `1 GiB` on 32-bit) expanded FP32 (configurable fail-closed via `MONGRELKV_MAX_BLOB_BYTES` / `MONGRELKV_MAX_DECODED_BYTES` up to `4 GiB` / `16 GiB` hard caps, or tightened to the `256 MiB` strict baseline profile), enforced BEFORE allocating payload buffers.

---

## 1. Overview

MongrelKV is a compact, self-describing binary page format for storing precomputed transformer attention Key/Value (`K`, `V`) tensors across a declared subset of decoder layers ("layer scope").

- **MongrelKV v1 (`version = 1`)** stores all layers in the page using a single uniform quantization format (`bf16`, `int8_g32`, or `int4_g32`).
- **MongrelKV v2 (`version = 2`)** stores mixed per-layer quantization formats (for example, Bolt E4B `l23q8_restq4`: global layers `{5, 11, 17}` in `int4_g32` and layer `23` in `int8_g32`), enabling sparse global-only memory pages where local sliding-window attention (SWA) layers are omitted from disk and left unpopulated/compacted at injection time.

All readers **MUST** validate every header field, descriptor, length, numeric scale/payload, and trailing-byte boundary before mutating any live inference cache.

---

## 2. File Header (20 Bytes, `<4sHBBHHIHH`)

| Offset | Size | Type | Field | Normative Requirement |
|---:|---:|---|---|---|
| `0` | 4 | `[u8; 4]` | `magic` | MUST equal ASCII `"MKKV"` (`4D 4B 4B 56`). |
| `4` | 2 | `u16` | `version` | MUST be `1` (MongrelKV v1) or `2` (MongrelKV v2). |
| `6` | 1 | `u8` | `scope_id` | Canonical layer scope ID in `0..=9` (Section 3). |
| `7` | 1 | `u8` | `quant_id` | v1: `0=bf16`, `1=int8_g32`, `2=int4_g32`. v2: MUST be `0xFF` (`MKKV_QUANT_MIXED_V2`). |
| `8` | 2 | `u16` | `group_size` | v1: `0` for `bf16`, `32` for `int8_g32`/`int4_g32`. v2: MUST be `0`. |
| `10` | 2 | `u16` | `n_kv_heads` | MUST be `>= 1` (`2` under strict Bolt E4B geometry). |
| `12` | 4 | `u32` | `n_tokens` | MUST be `>= 1`. |
| `16` | 2 | `u16` | `n_layers` | For legacy Bolt scopes `0..=7`: MUST equal `len(scope.layer_ids())`. For `scope_id = 8` (`generic_global`) and `scope_id = 9` (`generic_mla`): MUST be in `1..=64`. |
| `18` | 2 | `u16` | `flags` | Reserved; MUST be `0x0000`. Non-zero fails closed. |

---

## 3. Canonical Layer Scopes (`scope_id`)

Layer IDs in the file MUST appear in strictly ascending order matching the scope table below:

| `scope_id` | Canonical Name | Layer IDs | Notes |
|---:|---|---|---|
| `0` | `full_0_23` | `0..=23` (24 layers) | All owning layers (`0..23`) |
| `1` | `top_17_23` | `17, 18, 19, 20, 21, 22, 23` | Upper 7 owning layers |
| `2` | `donor_22_23` | `22, 23` | Top local + global donor pair |
| `3` | `donor_23_only` | `23` | Top global donor layer only |
| `4` | `fa_5_11_17_23` | `5, 11, 17, 23` | **Sparse global-only** (4 full-attention layers; SWA omitted) |
| `5` | `fa_plus_22` | `5, 11, 17, 22, 23` | Global layers + local layer 22 |
| `6` | `fa_plus_top17` | `5, 11, 17, 18, 19, 20, 21, 22, 23` | Global layers + upper local layers |
| `7` | `top_11_23` | `11..=23` (13 layers) | Mid-to-top owning layers |
| `8` | `generic_global` | Dynamic `1..=64` strictly ascending `u16` layer IDs (`layer_id[i] > layer_id[i-1]`) | Arbitrary global full-attention layer set (Gemma 4 30L `[5,11,17,23,29]`, Gemma 4 60L `[5,11,17,23,29,35,41,47,53,59]`, Gemma 4 E2B `[4,9,14]`, pure-GQA models). Every layer is unconditionally global (`is_global = true`, `has_local_layers = false`, RoPE rebasing allowed). |
| `9` | `generic_mla` | Dynamic `1..=64` strictly ascending `u16` layer IDs (`layer_id[i] > layer_id[i-1]`) | Generic K-only 1-plane compressed MLA latent (e.g. DeepSeek-V2-Lite / DeepSeek-V3/V4 27L–61L, `n_kv_heads = 1`, `head_dim = 512` RoPE-free `c_KV` or `head_dim = 576 = 512 c_KV + 64 k_pe`). Every layer is global (`is_global = true`, `has_local_layers = false`) and stores K only (`v_data_len == 0`, `v_scales_len == 0`; expanded FP32 budget accounts for 1 plane `N * 4` bytes). Canonical production precision is uniform `int8_g32` (explicit `bf16` for reference) or policy-gated v2 Hadamard-rotated `mla_int4_g32_fwht` (`layer_quant_id = 6`, power-of-2 `head_dim >= 32`) / `mla_int4_g32_fwht_b512` (`layer_quant_id = 7`, RoPE-safe $H_{512} \oplus I_{64}$ on `head_dim = 576`), controllable via `allow_mla_int4` / `allow_mla_int4_fwht` (`spec/SECURITY.md`). |

Canonical global vs local layer classification:
- **Legacy Bolt E4B scopes (`scope_id` in `0..=7`):** Enforced in **BOTH** strict and relaxed geometry modes so `has_local_layers` cannot be spoofed:
  - Global full-attention layers: `{5, 11, 17, 23, 29, 35, 41}`.
  - Local SWA layers: all other indices.
- **Generic global & MLA scopes (`scope_id = 8` `generic_global`, `scope_id = 9` `generic_mla`):**
  - Header `n_layers` MUST be in `1..=64` (`0` or `> 64` MUST fail closed).
  - Layer IDs MUST be strictly ascending (`layer_id[i] > layer_id[i-1]` for all `i >= 1`); duplicate or unsorted layer IDs MUST fail closed.
  - Every layer in `scope_id = 8` or `scope_id = 9` is unconditionally a global full-attention layer (`is_global = true`, `has_local_layers = false`).
  - For `scope_id = 9` (`generic_mla`), layers are K-only 1-plane MLA latents: `v_data_len` and `v_scales_len` MUST both be `0` (non-zero fails closed), V payloads are omitted, and expanded FP32 memory accounting uses 1 plane (`sum_l N_l * 4` bytes).

Geometry profiles:
- **Strict Bolt E4B geometry (`strict_bolt_geometry = true`):** Exclusively for 24-owning-layer Bolt E4B scopes `0..=7`: `n_kv_heads == 2`, global `head_dim == 512`, local `head_dim == 256` (sliding window `512`). **MUST reject `scope_id = 8` (`generic_global`) and `scope_id = 9` (`generic_mla`).**
- **Generic / relaxed geometry (`strict_bolt_geometry = false`):** Supports scopes `0..=9`, `1 <= n_kv_heads <= 65535`, `1 <= head_dim <= 65535` (for `bf16`, any positive `head_dim` including odd widths is permitted; `int8_g32` and `int4_g32` require `head_dim % 32 == 0`). For legacy scopes `0..=7`, `is_global` MUST still equal `is_global_layer(layer_id)`; for `scope_id = 8` and `scope_id = 9`, `is_global` MUST be `true` (`1` in v1 descriptors).

---

## 4. Per-Layer Descriptors & Payload Layout

Immediately following the 20-byte file header, `n_layers` layer records appear sequentially. Each layer record consists of its descriptor followed immediately by four contiguous byte slices: `k_data`, `v_data`, `k_scales_f16`, `v_scales_f16`.

### 4.1 MongrelKV v1 Layer Descriptor (22 Bytes, `<HHBBIIII`)

| Offset | Size | Type | Field | Normative Requirement |
|---:|---:|---|---|---|
| `0` | 2 | `u16` | `layer_id` | For `scope_id` in `0..=7`: MUST equal `scope.layer_ids()[i]`. For `scope_id = 8`: strictly ascending (`layer_id[i] > layer_id[i-1]`); duplicates or unsorted IDs fail closed. |
| `2` | 2 | `u16` | `head_dim` | MUST be `>= 1` (`512` global / `256` local under strict Bolt geometry). |
| `4` | 1 | `u8` | `is_global` | For `scope_id` in `0..=7`: MUST be `0` or `1` and MUST equal `is_global_layer(layer_id)`. For `scope_id = 8` (`generic_global`): MUST equal `1` (`0` or `> 1` fails closed). |
| `5` | 1 | `u8` | `reserved` | MUST be `0x00`. |
| `6` | 4 | `u32` | `k_data_len` | Byte length of `k_data`. |
| `10` | 4 | `u32` | `v_data_len` | Byte length of `v_data` (MUST equal `k_data_len` for scopes `0..=8`; MUST be `0` for `scope_id = 9` `generic_mla`). |
| `14` | 4 | `u32` | `k_scales_len` | Byte length of `k_scales_f16`. |
| `18` | 4 | `u32` | `v_scales_len` | Byte length of `v_scales_f16` (MUST equal `k_scales_len` for scopes `0..=8`; MUST be `0` for `scope_id = 9` `generic_mla`). |

### 4.2 MongrelKV v2 Layer Descriptor (24 Bytes, `<HHBBBBIIII`)

| Offset | Size | Type | Field | Normative Requirement |
|---:|---:|---|---|---|
| `0` | 2 | `u16` | `layer_id` | For `scope_id` in `0..=7`: MUST equal `scope.layer_ids()[i]`. For `scope_id` in `{8, 9}`: strictly ascending (`layer_id[i] > layer_id[i-1]`, unconditionally `is_global = true`); duplicates or unsorted IDs fail closed. |
| `2` | 2 | `u16` | `head_dim` | MUST be `>= 1` (see Section 4.3 for per-quant alignment/power-of-2 constraints). |
| `4` | 1 | `u8` | `layer_quant_id` | **`1=bf16`, `2=int8_g32`, `3=int4_g32`, `4=k_int8_v_int4_g32_fwht`, `5=k_int4_v_int4_g32_fwht`, `6=mla_int4_g32_fwht`, `7=mla_int4_g32_fwht_b512`**. **`0` and `>= 8` MUST fail closed.** |
| `5` | 1 | `u8` | `layer_group_size` | MUST be `0` for `bf16`, `32` for `layer_quant_id` in `2..=7`. |
| `6` | 1 | `u8` | `reserved0` | MUST be `0x00`. |
| `7` | 1 | `u8` | `reserved1` | MUST be `0x00`. |
| `8` | 4 | `u32` | `k_data_len` | Byte length of `k_data` (Section 4.3). |
| `12` | 4 | `u32` | `v_data_len` | Byte length of `v_data` (Section 4.3: equals `k_data_len` for uniform non-MLA modes `{1, 2, 3, 5}`; equals `N / 2` for asymmetric `4=k_int8_v_int4_g32_fwht`; MUST be `0` for `scope_id = 9` `generic_mla`). |
| `16` | 4 | `u32` | `k_scales_len` | Byte length of `k_scales_f16` (Section 4.3). |
| `20` | 4 | `u32` | `v_scales_len` | Byte length of `v_scales_f16` (MUST equal `k_scales_len` for scopes `0..=8`; MUST be `0` for `scope_id = 9` `generic_mla`). |

> **Important Wire-ID Distinction:** MongrelKV v1 header `quant_id` remains strictly `{0, 1, 2}` (`bf16`, `int8_g32`, `int4_g32`). MongrelKV v2 per-layer `layer_quant_id` intentionally starts at `1` (`{1..=7}`) so an uninitialized `0` byte in a v2 descriptor always fails closed. Hadamard-rotated FWHT modes (`4..=7`) are strictly v2-only and MUST be rejected in v1 headers.

### 4.3 Exact Payload Byte Lengths & Tensor Shape

Each K and V tensor is stored in row-major `[n_tokens, n_kv_heads, head_dim]` order with `N = n_tokens * n_kv_heads * head_dim` elements (checked for overflow):

| v2 `layer_quant_id` | Canonical Name | Allowed Scopes | `head_dim` Requirement | `k_data_len` | `v_data_len` | `k_scales_len` | `v_scales_len` |
|---:|---|---|---|---|---|---|---|
| `1` | `bf16` | `0..=9` | `>= 1` | `2 * N` | `2 * N` (`0` on MLA `9`) | `0` | `0` |
| `2` | `int8_g32` | `0..=9` | `head_dim % 32 == 0` | `N` | `N` (`0` on MLA `9`) | `2 * (N / 32)` | `2 * (N / 32)` (`0` on MLA `9`) |
| `3` | `int4_g32` | `0..=9` | `head_dim % 32 == 0` | `N / 2` | `N / 2` (`0` on MLA `9`) | `2 * (N / 32)` | `2 * (N / 32)` (`0` on MLA `9`) |
| `4` | `k_int8_v_int4_g32_fwht` | `0..=8` ONLY | Power of 2 `>= 32` | `N` | `N / 2` | `2 * (N / 32)` | `2 * (N / 32)` |
| `5` | `k_int4_v_int4_g32_fwht` | `0..=8` ONLY | Power of 2 `>= 32` | `N / 2` | `N / 2` | `2 * (N / 32)` | `2 * (N / 32)` |
| `6` | `mla_int4_g32_fwht` | `9` (`generic_mla`) ONLY | Power of 2 `>= 32` | `N / 2` | `0` | `2 * (N / 32)` | `0` |
| `7` | `mla_int4_g32_fwht_b512` | `9` (`generic_mla`) ONLY | Strictly `head_dim == 576` | `N / 2` | `0` | `2 * (N / 32)` | `0` |

Scope/quant mismatches (e.g. IDs `4` or `5` on `scope_id = 9`, or IDs `6` or `7` on `scope_id` in `0..=8`) and violated `head_dim` constraints (non-power-of-2 `head_dim` or `head_dim < 32` on IDs `4, 5, 6`; `head_dim != 576` on ID `7`) **MUST fail closed**.

No trailing bytes are permitted after the final layer's `v_scales_f16`. Both total wire bytes AND total expanded FP32 K+V bytes (`sum_l 2 * N_l * 4`, or `sum_l N_l * 4` for K-only `generic_mla`) MUST be `<=` the configured ceilings (default `1 GiB` wire / `4 GiB` expanded FP32 on 64-bit; hard caps `4 GiB` / `16 GiB`; optional `256 MiB` strict baseline profile).

---

## 5. Quantization & Dequantization Mathematics

### 5.1 `bf16`
- **Encode:** IEEE-754 FP32 -> BF16 round-to-nearest-even (`rounding_bias = 0x7FFF + ((u >> 16) & 1)`). Non-finite inputs or BF16 overflow MUST fail closed.
- **Decode:** `f32::from_bits((bits as u32) << 16)`. Any BF16 value with `(bits & 0x7F80) == 0x7F80` (NaN or +/-Inf) MUST fail closed.

### 5.2 `int8_g32` (Canonical Symmetric Per-Group-32 INT8)
- Partition the flattened `[n_tokens, n_kv_heads, head_dim]` tensor into contiguous groups of `32` elements.
- **Encode:**
  1. Reject any non-finite input. Let `amax = max(|x_i|)` over the group.
  2. If `amax == 0.0`, emit `s_bits = 0x3C00` (`1.0`) and 32 zero bytes (`q_i = 0`).
  3. Otherwise compute `raw_scale = amax / 127.0`, round to IEEE-754 binary16 (`s_bits = f32_to_f16(raw_scale)`), and widen back (`s_eff = f16_to_f32(s_bits)`). Fail closed if non-finite.
  4. **Subnormal clamp:** If `s_eff == 0.0` (underflow on tiny positive `amax`), clamp `s_bits = 0x0001` (`2^-24`, smallest positive FP16 subnormal) and `s_eff = f16_to_f32(0x0001)` so a valid encoder never emits `(s_bits == 0, q != 0)`.
  5. For each element `x_i`: `q_i = clamp(round_ties_even(x_i / s_eff), -127, 127) as i8`.
  6. Store `q_i` as raw `i8` bytes in `data` and `s_bits` (LE `u16`) in `scales_f16`.
- **Decode (strict canonical fail-closed — identical to `MHSP`/`CHSP`):**
  1. For each group `g`: read `s_bits` from `scales_f16[2*g..2*g+2]`.
  2. Reject negative or negative-zero FP16 scale: `(s_bits & 0x8000) != 0` MUST fail closed.
  3. Reject non-finite FP16 scale: `(s_bits & 0x7C00) == 0x7C00` MUST fail closed.
  4. Reject non-canonical `q_i == -128` (`0x80`) MUST fail closed.
  5. Reject zero scale with non-zero quantized element: `s_bits == 0x0000 && q_i != 0` MUST fail closed.
  6. `scale = f16_to_f32(s_bits)`, `x_i = (q_i as i8 as f32) * scale`. Reject non-finite results.

### 5.3 `int4_g32` (Symmetric Per-Group-32 Signed Two's-Complement INT4 `[-8, 7]`)
- Partition the flattened tensor into contiguous groups of `32` elements (`16` packed bytes + `2` scale bytes per group).
- **Encode:**
  1. Reject any non-finite input. Let `amax = max(|x_i|)`; if `amax == 0.0`, emit `s_bits = 0x3C00` (`1.0`) and 16 zero bytes.
  2. Otherwise compute `raw_scale = amax / 7.0`, round to IEEE-754 binary16 (`s_bits = f32_to_f16(raw_scale)`), and widen back (`s_eff = f16_to_f32(s_bits)`). Reject non-finite scales.
  3. **Subnormal clamp:** If `s_eff == 0.0` (underflow on tiny positive `amax`), clamp `s_bits = 0x0001` (`2^-24`, smallest positive FP16 subnormal) and `s_eff = f16_to_f32(0x0001)` so a valid encoder never emits `(s_bits == 0, q != 0)`.
  4. For each adjacent pair `(x_{2k}, x_{2k+1})`:
     - `q0 = clamp(round_ties_even(x_{2k} / s_eff), -8, 7) as i8`
     - `q1 = clamp(round_ties_even(x_{2k+1} / s_eff), -8, 7) as i8`
     - `packed = (q0 as u8 & 0x0F) | ((q1 as u8 & 0x0F) << 4)` (low nibble = even element, high nibble = odd element).
- **Decode:**
  1. Validate `s_bits` is finite FP16; `scale = f16_to_f32(s_bits)`.
  2. Sign-extend each two's-complement 4-bit nibble into `[-8, 7]`:
     - `lo = ((packed as i8) << 4) >> 4` (equivalently `(packed & 0x0F) - 16` if `>= 8`)
     - `hi = (packed as i8) >> 4` (equivalently `(packed >> 4) - 16` if `>= 8`)
  3. `x_{2k} = (lo as f32) * scale`, `x_{2k+1} = (hi as f32) * scale`. Reject non-finite results.
  - **Zero-borrow fast unpack equivalence:** Because `packed ^ 0x88` (or `packed_u32 ^ 0x88888888`) maps every two's-complement nibble `q ∈ [-8, 7]` bijectively to unsigned `q + 8 ∈ [0, 15]` without inter-lane borrow (`proofs/lean4/MongrelKV/Int4Bijection.lean`, `ZeroBorrowDP4A.lean`), decoders MAY unpack via `(packed ^ 0x88)` offset-8 SWAR/SIMD/DP4A instructions with `0.0` bit-exact parity.

### 5.4 Hadamard-Rotated (FWHT) `int4_g32` (`layer_quant_id` `4, 5, 6, 7`)

Hadamard-rotated `int4_g32` spreads heavy-tailed channel outliers uniformly across groups of 32 before canonical `int4_g32` quantization while keeping RoPE-bearing Key coordinates untouched for exact position rebasing:

- **Canonical Orthonormal Sylvester FWHT (`H_d`, power-of-2 `d` in `32..=32768`):**
  Applied independently to each contiguous row `x[0..d]` of `[n_tokens * n_kv_heads, head_dim]` under IEEE-754 binary64/binary32 default round-to-nearest-ties-to-even (`FE_TONEAREST`, with no `-ffast-math` or FMA contraction):
  1. Reject any non-finite FP32 input. Widen row `x[0..d]` to IEEE-754 binary64 (`buf[0..d]`).
  2. Perform iterative Sylvester butterflies in strictly ascending half-stride order `h = 1, 2, 4, ..., d / 2`:
     for `base = 0, 2*h, 4*h, ..., d - 2*h` and `j = 0 .. h - 1`:
     `a = buf[base + j]`, `b = buf[base + j + h]`, `buf[base + j] = a + b`, `buf[base + j + h] = a - b`.
  3. Multiply every element by the normative canonical IEEE-754 binary64 `inv_sqrt_d` bit constant from the table below (eliminating cross-platform `libm` `sqrt()` variance):

     | `d` | Binary64 Hex Bits (`u64`) | Exact Hex Float | `d` | Binary64 Hex Bits (`u64`) | Exact Hex Float |
     |---:|---|---|---:|---|---|
     | `32` | `0x3fc6a09e667f3bcc` | `0x1.6a09e667f3bccp-3` | `2048` | `0x3f96a09e667f3bcc` | `0x1.6a09e667f3bccp-6` |
     | `64` | `0x3fc0000000000000` | `0x1.0p-3` (`0.125`) | `4096` | `0x3f90000000000000` | `0x1.0p-6` (`0.015625`) |
     | `128` | `0x3fb6a09e667f3bcc` | `0x1.6a09e667f3bccp-4` | `8192` | `0x3f86a09e667f3bcc` | `0x1.6a09e667f3bccp-7` |
     | `256` | `0x3fb0000000000000` | `0x1.0p-4` (`0.0625`) | `16384` | `0x3f80000000000000` | `0x1.0p-7` (`0.0078125`) |
     | `512` | `0x3fa6a09e667f3bcc` | `0x1.6a09e667f3bccp-5` | `32768` | `0x3f76a09e667f3bcc` | `0x1.6a09e667f3bccp-8` |
     | `1024` | `0x3fa0000000000000` | `0x1.0p-5` (`0.03125`) | | | |

  4. Narrow each `y = buf[i] * inv_sqrt_d` to IEEE-754 binary32 (round-ties-to-even); reject any non-finite result (`|y| > FLT_MAX`).
  - Because `H_d` is symmetric and orthogonal (`H_d^T H_d = H_d^2 = I_d`), the inverse transform on decode is identical to the forward transform (`FWHT^{-1} = FWHT`). The exact integer unnormalized identities (`wht k (wht k v) = 2^k · v`, `⟨wht u, wht v⟩ = 2^k · ⟨u, v⟩`, symmetry, iterative-butterfly equivalence `whtIter = wht`, and `blockWht576` RoPE-tail invariance) are formally proved in `proofs/lean4/MongrelKV/WalshHadamard.lean`; the orthonormal identity follows in real arithmetic upon scaling by `1/sqrt(2^k)`, while IEEE-754 FP64 rounding and cross-language FP32 bit parity on conformant `FE_TONEAREST` IEEE-754 platforms are verified by the conformance suite (`conformance/vectors.json`).
- **RoPE-Safe Block-FWHT (`H_512 ⊕ I_64`, strictly `head_dim == 576`):**
  Applies canonical orthonormal `H_512` to `row[0..512]` (the compressed `c_KV` latent) and copies `row[512..576]` (the decoupled `k_pe` RoPE tail) **bit-for-bit unchanged**, verifying finiteness of all 576 coordinates.
- **Per-ID Plane Contract:**
  - `4 = k_int8_v_int4_g32_fwht` (scopes `0..=8` only, power-of-2 `head_dim >= 32`; policy-gated via `allow_kv_int4_fwht` in `spec/SECURITY.md`):
    - **K:** unrotated canonical `int8_g32` (§5.2) — 100% RoPE-rebase-safe.
    - **V:** `H_d` -> canonical `int4_g32` (§5.3) on encode; canonical `int4_g32` dequant -> `H_d` on decode.
  - `5 = k_int4_v_int4_g32_fwht` (scopes `0..=8` only, power-of-2 `head_dim >= 32`; policy-gated via `allow_kv_int4_fwht` in `spec/SECURITY.md`):
    - **K:** unrotated canonical `int4_g32` (§5.3) — 100% RoPE-rebase-safe.
    - **V:** `H_d` -> canonical `int4_g32` (§5.3) on encode; canonical `int4_g32` dequant -> `H_d` on decode.
  - `6 = mla_int4_g32_fwht` (`scope_id = 9` `generic_mla` only, power-of-2 `head_dim >= 32`):
    - **K (MLA latent):** `H_d` -> canonical `int4_g32` on encode; canonical `int4_g32` dequant -> `H_d` on decode. **V:** omitted (`0` bytes).
  - `7 = mla_int4_g32_fwht_b512` (`scope_id = 9` `generic_mla` only, strictly `head_dim == 576`):
    - **K (MLA `c_KV || k_pe`):** `(H_512 ⊕ I_64)` -> canonical `int4_g32` on encode; canonical `int4_g32` dequant -> `(H_512 ⊕ I_64)` on decode. **V:** omitted (`0` bytes). `[512..576)` stays unrotated for exact RoPE rebasing.
- **Validation at Parse Time:** Each stored plane is validated under its underlying storage format (`int8_g32` strict canonical checks for K on `layer_quant_id = 4`; finite FP16 scales for every `int4_g32` plane).

---

## 6. RoPE Position Rebasing

When a MongrelKV page captured at origin `P_orig` (`manifest.captured_token_origin`, default `0`) is injected at logical position `pos_offset`, cached Keys are rotated by the signed delta `delta_pos = pos_offset - P_orig` (supporting negative, zero, and positive deltas) while Values remain unchanged:

- **Legal Delta Domain & Precision Contract:**
  - `|delta_pos| <= 2^53 - 1` (`9,007,199,254,740,991`, exact IEEE-754 FP64 integer representability) across Rust, Python, and C11. Values outside this range MUST fail closed.
  - Angles are computed in IEEE-754 FP64 using the exact operation order:
    `theta_j = ((delta_pos as f64) * freq_scale) * (rope_base ** (-(2 * j) / denom)) / freq_factor[j]`
    where `freq_scale` is a finite positive multiplier (`> 0.0`), `rope_base` is finite `> 1.0`, and each optional `freq_factor[j]` is finite `> 0.0`.
  - Rotated FP64 outputs `y0 = x0 * cos(theta_j) - x1 * sin(theta_j)` and `y1 = x0 * sin(theta_j) + x1 * cos(theta_j)` MUST be validated `isfinite(y) && fabs(y) <= FLT_MAX` BEFORE narrowing to IEEE-754 FP32 so out-of-range narrowing never causes UB or silent `Inf`.
  - Conformance tolerance for small-delta reference vectors is `<= 1e-6` absolute error; unrotated coordinates MUST be preserved **bit-for-bit** (including `-0.0`).
- **Proportional Split-Half (`gemma4_proportional` — default for Bolt E4B):**
  - Pairs `(j, j + head_dim / 2)` for `j in 0..(rope_dim / 2)`, denominator `denom = head_dim`.
  - Unrotated coordinates `[rope_dim/2, head_dim/2)` and `[head_dim/2 + rope_dim/2, head_dim)` MUST be preserved bit-for-bit.
- **Split-Half (`neox`):** pairs `(j, j + rope_dim / 2)`, denominator `denom = rope_dim`; unrotated `[rope_dim, head_dim)` preserved bit-for-bit.
- **Interleaved (`norm`):** pairs `(2 * j, 2 * j + 1)`, denominator `denom = rope_dim`; unrotated `[rope_dim, head_dim)` preserved bit-for-bit.
- **Pure NoPE (`none` / `rope_dim = 0`):** validates parameters and input finiteness and leaves all coordinates bit-identical.
- **Fail-Closed Restrictions:** All parameter checks (`head_dim`, `rope_dim`, `rope_base`, `freq_scale`, `freq_factors`, `has_k_norm_after_rope`, `ext_factor`) MUST run consistently (never bypassed by an early NoPE return). Non-zero `delta_pos` **MUST** fail closed if:
  1. the page contains local SWA layers,
  2. K-norm is applied after RoPE (`has_k_norm_after_rope == true`),
  3. YaRN `ext_factor != 0.0`, or
  4. the adapter cannot establish the model's supported rotation semantics.

---

## 7. Sparse Global-Only SWA Semantics & Global-Layer Coverage

When a sparse MongrelKV page (e.g., `fa_5_11_17_23` or `generic_global`) populates only global full-attention layers and omits SWA layers:
- **Mandatory 100% KV-Owning Global-Layer Coverage:** Engines injecting an MKKV page **MUST** fail closed if any KV-owning global full-attention layer of the loaded model is uncovered by the page. Engines **MUST NEVER** silently zero, skip, or leave unpopulated upper global full-attention layers (for example, layer `29` on Gemma 4 26B-A4B 30L or layers `29..59` on Gemma 4 31B 60L when presented with a 4-layer Bolt E4B `fa_5_11_17_23` page).
- Inference engines **MUST NOT** leave recycled prior-tenant data, stale reused SWA cache contents, or uninitialized NaN in SWA blocks read by continuation tokens. Untouched SWA slots in caller-supplied caches MUST be verified empty (`offset == 0`) or explicitly proven to hold only the authorized `[0, pos_offset)` prefix for the current tenant/request; unverifiable reused caches MUST fail closed.
- Inference engines **MUST NOT** dilute SWA attention denominators with phantom zero-key slots for the unpopulated `[pos_offset, pos_offset + n_tokens)` span (either compact/skip the unpopulated prefix span in SWA layers or reject via explicit policy).

---

## 8. Companion Manifest Schema

Sidecar manifests (`<stem>.manifest.json` or `<page_path>.manifest.json`) bind the page to its provenance, tenant/policy scope, `.raw` source text, `system_prompt_sha256`, `base_fingerprint`, `captured_token_origin`, and optional `manifest_hmac_hex`. See [`SECURITY.md`](SECURITY.md) for normative signing and verification rules.
