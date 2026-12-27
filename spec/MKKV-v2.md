# MKKV v1 / v2 — Sparse Attention KV-Cache Binary Page Specification

**Status:** Normative (v1 / v2)
**Magic:** `0x4D 0x4B 0x4B 0x56` (`"MKKV"`)
**Endianness:** Little-endian for all multi-byte integers and IEEE-754 floats.
**Size Ceiling:** `MAX_MKKV_BLOB_BYTES = 268,435,456` bytes (`256 MiB`).

---

## 1. Overview

`MKKV` is a compact, self-describing binary page format for storing precomputed transformer attention Key/Value (`K`, `V`) tensors across a declared subset of decoder layers ("layer scope").

- **`MKKV` v1 (`version = 1`)** stores all layers in the page using a single uniform quantization format (`bf16`, `int8_g32`, or `int4_g32`).
- **`MKKV` v2 (`version = 2`)** stores mixed per-layer quantization formats (for example, Bolt E4B `l23q8_restq4`: global layers `{5, 11, 17}` in `int4_g32` and layer `23` in `int8_g32`), enabling sparse global-only memory pages where local sliding-window attention (SWA) layers are omitted from disk and left unpopulated/compacted at injection time.

All readers **MUST** validate every header field, descriptor, length, numeric scale/payload, and trailing-byte boundary before mutating any live inference cache.

---

## 2. File Header (20 Bytes, `<4sHBBHHIHH`)

| Offset | Size | Type | Field | Normative Requirement |
|---:|---:|---|---|---|
| `0` | 4 | `[u8; 4]` | `magic` | MUST equal ASCII `"MKKV"` (`4D 4B 4B 56`). |
| `4` | 2 | `u16` | `version` | MUST be `1` (`MKKV` v1) or `2` (`MKKV` v2). |
| `6` | 1 | `u8` | `scope_id` | Canonical layer scope ID in `0..=7` (Section 3). |
| `7` | 1 | `u8` | `quant_id` | v1: `0=bf16`, `1=int8_g32`, `2=int4_g32`. v2: MUST be `0xFF` (`MKKV_QUANT_MIXED_V2`). |
| `8` | 2 | `u16` | `group_size` | v1: `0` for `bf16`, `32` for `int8_g32`/`int4_g32`. v2: MUST be `0`. |
| `10` | 2 | `u16` | `n_kv_heads` | MUST be `>= 1` (`2` under strict Bolt E4B geometry). |
| `12` | 4 | `u32` | `n_tokens` | MUST be `>= 1`. |
| `16` | 2 | `u16` | `n_layers` | MUST equal `len(scope.layer_ids())`. |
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

Under strict Bolt E4B geometry:
- Global full-attention layers: `{5, 11, 17, 23, 29, 35, 41}` (`head_dim = 512`, `n_kv_heads = 2`).
- Local SWA layers: all other indices (`head_dim = 256`, `n_kv_heads = 2`, sliding window `512`).

---

## 4. Per-Layer Descriptors & Payload Layout

Immediately following the 20-byte file header, `n_layers` layer records appear sequentially. Each layer record consists of its descriptor followed immediately by four contiguous byte slices: `k_data`, `v_data`, `k_scales_f16`, `v_scales_f16`.

### 4.1 `MKKV` v1 Layer Descriptor (22 Bytes, `<HHBBIIII`)

| Offset | Size | Type | Field | Normative Requirement |
|---:|---:|---|---|---|
| `0` | 2 | `u16` | `layer_id` | MUST equal `scope.layer_ids()[i]`. |
| `2` | 2 | `u16` | `head_dim` | MUST be `>= 1` (`512` global / `256` local under strict Bolt geometry). |
| `4` | 1 | `u8` | `is_global` | MUST be `0` or `1` (values `> 1` fail closed). |
| `5` | 1 | `u8` | `reserved` | MUST be `0x00`. |
| `6` | 4 | `u32` | `k_data_len` | Byte length of `k_data`. |
| `10` | 4 | `u32` | `v_data_len` | Byte length of `v_data` (MUST equal `k_data_len`). |
| `14` | 4 | `u32` | `k_scales_len` | Byte length of `k_scales_f16`. |
| `18` | 4 | `u32` | `v_scales_len` | Byte length of `v_scales_f16` (MUST equal `k_scales_len`). |

### 4.2 `MKKV` v2 Layer Descriptor (24 Bytes, `<HHBBBBIIII`)

| Offset | Size | Type | Field | Normative Requirement |
|---:|---:|---|---|---|
| `0` | 2 | `u16` | `layer_id` | MUST equal `scope.layer_ids()[i]`. |
| `2` | 2 | `u16` | `head_dim` | MUST be `>= 1`. |
| `4` | 1 | `u8` | `layer_quant_id` | **`1=bf16`, `2=int8_g32`, `3=int4_g32`**. **`0` MUST fail closed.** |
| `5` | 1 | `u8` | `layer_group_size` | MUST be `0` for `bf16`, `32` for `int8_g32`/`int4_g32`. |
| `6` | 1 | `u8` | `reserved0` | MUST be `0x00`. |
| `7` | 1 | `u8` | `reserved1` | MUST be `0x00`. |
| `8` | 4 | `u32` | `k_data_len` | Byte length of `k_data`. |
| `12` | 4 | `u32` | `v_data_len` | Byte length of `v_data` (MUST equal `k_data_len`). |
| `16` | 4 | `u32` | `k_scales_len` | Byte length of `k_scales_f16`. |
| `20` | 4 | `u32` | `v_scales_len` | Byte length of `v_scales_f16` (MUST equal `k_scales_len`). |

> **Important Wire-ID Distinction:** `MKKV` v1 header `quant_id` uses `{0, 1, 2}` while `MKKV` v2 per-layer `layer_quant_id` intentionally shifts to `{1, 2, 3}` so an uninitialized `0` byte in a v2 descriptor always fails closed.

### 4.3 Exact Payload Byte Lengths & Tensor Shape

Each K and V tensor is stored in row-major `[n_tokens, n_kv_heads, head_dim]` order with `N = n_tokens * n_kv_heads * head_dim` elements (checked for overflow):

| Quant Kind | Requirement | `data_len` (bytes) | `scales_len` (bytes) |
|---|---|---|---|
| `bf16` | — | `2 * N` | `0` |
| `int8_g32` | `head_dim % 32 == 0` | `N` | `2 * (N / 32)` |
| `int4_g32` | `head_dim % 32 == 0` and `N % 2 == 0` | `N / 2` | `2 * (N / 32)` |

No trailing bytes are permitted after the final layer's `v_scales_f16`.

---

## 5. Quantization & Dequantization Mathematics

### 5.1 `bf16`
- **Encode:** IEEE-754 FP32 -> BF16 round-to-nearest-even (`rounding_bias = 0x7FFF + ((u >> 16) & 1)`). Non-finite inputs or BF16 overflow MUST fail closed.
- **Decode:** `f32::from_bits((bits as u32) << 16)`. Any BF16 value with `(bits & 0x7F80) == 0x7F80` (NaN or +/-Inf) MUST fail closed.

### 5.2 `int8_g32` (Symmetric Per-Group-32 INT8)
- Partition the flattened `[n_tokens, n_kv_heads, head_dim]` tensor into contiguous groups of `32` elements.
- **Encode:**
  1. Reject any non-finite input. Let `amax = max(|x_i|)` over the group.
  2. `raw_scale = (amax / 127.0)` if `amax > 0.0` else `1.0`.
  3. Round `raw_scale` to IEEE-754 binary16 (`s_bits = f32_to_f16(raw_scale)`), widen back (`s_eff_raw = f16_to_f32(s_bits)`). Fail closed if non-finite.
  4. `s_eff = s_eff_raw` if `s_eff_raw > 0.0` else `1.0`.
  5. For each element `x_i`: `q_i = clamp(round_ties_even(x_i / s_eff), -127, 127) as i8`.
  6. Store `q_i` as raw `i8` bytes in `data` and `s_bits` (LE `u16`) in `scales_f16`.
- **Decode:**
  1. For each group `g`: read `s_bits` from `scales_f16[2*g..2*g+2]`. Reject if `(s_bits & 0x7C00) == 0x7C00` (FP16 NaN/Inf).
  2. `scale = f16_to_f32(s_bits)`.
  3. `x_i = (q_i as i8 as f32) * scale`. Reject non-finite results.

### 5.3 `int4_g32` (Symmetric Per-Group-32 Signed Two's-Complement INT4 `[-8, 7]`)
- Partition the flattened tensor into contiguous groups of `32` elements (`16` packed bytes + `2` scale bytes per group).
- **Encode:**
  1. Reject any non-finite input. Let `amax = max(|x_i|)`; `raw_scale = (amax / 7.0)` if `amax > 0.0` else `1.0`.
  2. Compute `s_bits = f32_to_f16(raw_scale)`, `s_eff = f16_to_f32(s_bits)` (or `1.0` if `0.0`); reject non-finite scales.
  3. For each adjacent pair `(x_{2k}, x_{2k+1})`:
     - `q0 = clamp(round_ties_even(x_{2k} / s_eff), -8, 7) as i8`
     - `q1 = clamp(round_ties_even(x_{2k+1} / s_eff), -8, 7) as i8`
     - `packed = (q0 as u8 & 0x0F) | ((q1 as u8 & 0x0F) << 4)` (low nibble = even element, high nibble = odd element).
- **Decode:**
  1. Validate `s_bits` is finite FP16; `scale = f16_to_f32(s_bits)`.
  2. Sign-extend each two's-complement 4-bit nibble into `[-8, 7]`:
     - `lo = ((packed as i8) << 4) >> 4` (equivalently `(packed & 0x0F) - 16` if `>= 8`)
     - `hi = (packed as i8) >> 4` (equivalently `(packed >> 4) - 16` if `>= 8`)
  3. `x_{2k} = (lo as f32) * scale`, `x_{2k+1} = (hi as f32) * scale`. Reject non-finite results.

---

## 6. RoPE Position Rebasing

When an `MKKV` page captured at origin `P_orig` (`captured_token_origin`, default `0`) is injected at logical position `pos_offset`, cached Keys are rotated by `delta_pos = pos_offset - P_orig` while Values remain unchanged:

- **Proportional Split-Half (`gemma4_proportional` — default for Bolt E4B):**
  - Pairs `(j, j + head_dim / 2)` for `j in 0..(rope_dim / 2)`.
  - Angle `theta_j = delta_pos * (rope_base ** (-(2 * j) / head_dim)) * freq_scale / freq_factor[j]` (full `head_dim` denominator; computed in IEEE-754 FP64).
  - Rotation: `k'[j] = (k[j] * cos(theta_j) - k[j + half] * sin(theta_j)) as f32`, `k'[j + half] = (k[j] * sin(theta_j) + k[j + half] * cos(theta_j)) as f32`.
  - Unrotated coordinates `[rope_dim/2, head_dim/2)` and `[head_dim/2 + rope_dim/2, head_dim)` **MUST** be preserved bit-for-bit.
- **Split-Half (`neox`):** pairs `(j, j + rope_dim / 2)` with denominator `rope_dim`.
- **Interleaved (`norm`):** pairs `(2 * j, 2 * j + 1)` with denominator `rope_dim`.
- **Fail-Closed Restrictions:** Non-zero `delta_pos` **MUST** fail closed if:
  1. the page contains local SWA layers,
  2. K-norm is applied after RoPE (`has_k_norm_after_rope == true`), or
  3. YaRN `ext_factor != 0.0`.

---

## 7. Sparse Global-Only SWA Semantics

When a sparse `MKKV` page (e.g., `fa_5_11_17_23`) populates only global full-attention layers and omits SWA layers:
- Inference engines **MUST NOT** leave recycled prior-tenant data or uninitialized NaN in SWA blocks read by continuation tokens.
- Inference engines **MUST NOT** dilute SWA attention denominators with phantom zero-key slots for the unpopulated `[pos_offset, pos_offset + n_tokens)` span (either compact/skip the unpopulated prefix span in SWA layers or reject via explicit policy).

---

## 8. Companion Manifest Schema

Sidecar manifests (`<stem>.manifest.json` or `<page_path>.manifest.json`) bind the page to its provenance, tenant/policy scope, `.raw` source text, `system_prompt_sha256`, `base_fingerprint`, `captured_token_origin`, and optional `manifest_hmac_hex`. See [`SECURITY.md`](SECURITY.md) for normative signing and verification rules.
