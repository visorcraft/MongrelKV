# CHSP v1 / v2 — MongrelKV™ Cascade 3 Hybrid Recurrent-State Binary Page Specification

**Status:** Normative (v1 / v2)
**Magic:** `0x43 0x48 0x53 0x50` (`"CHSP"`)
**Endianness:** Little-endian for all multi-byte integers and IEEE-754 floats.
**Size Ceiling:** `MAX_HYBRID_PAGE_BYTES = 268,435,456` bytes (`256 MiB`, enforced on wire bytes, restored FP32-recurrent v1-equivalent bytes, AND fully materialized FP32 bytes including expanded attention KV).

---

## 1. Overview

`CHSP` serializes the complete prefill state of a Cascade 3 hybrid Mamba-2 + Attention architecture:
1. **Mamba-2 SSM layers** with exact FP32 depthwise convolution states (`conv_state`) and state-space matrices (`ssm_state`),
2. **Attention layers** with `F16` or `Q8_0` KV caches (`kv_type = 2` / FP32 is explicitly **REJECTED**), including **pure-NoPE** attention layers where `rope_dim = 0`,
3. **Final hidden state** (`last_hidden`, required valid).

- **`CHSP` v1 (`version = 1`, `flags = 0x0000`)** stores `ssm_state` in exact FP32.
- **`CHSP` v2 (`version = 2`)** applies **disk-only quantization** (`Int8Group32` or `Bf16`) strictly to `ssm_state` while keeping `conv_state`, attention KV, and `last_hidden` exact. On full Cascade 3 30B-A3B production geometry (Q8_0 KV, `n_pos=512`), `Int8Group32` achieves ~`3.42x` page compression and restores `ssm_state` once back to FP32 on load. (Small conformance fixtures verify exact codec parity and record their own explicit `fixture_q8_0_v1_bytes` vs `fixture_q8_0_v2_int8_g32_bytes`.)

`CHSP` pages are full-prefix state snapshots (`pos_offset = 0`, `captured_token_origin = 0`).

---

## 2. Common Hybrid Envelope (152 Bytes)

Identical to [`MHSP-v2.md`](MHSP-v2.md) Section 2 with:
- `magic = "CHSP"` (`43 48 53 50`),
- `version = 1` (`flags = 0x0000`) or `version = 2` (`flags` in `{0x0002 [Int8Group32], 0x0004 [Bf16]}`),
- `header_bytes = 152 + 58 + position_contract_len + layer_pattern_len`,
- `header_bytes + payload_bytes == total_file_bytes <= 256 MiB`,
- `1 <= n_pos <= tmax`,
- 4 x 32-byte raw SHA-256 fingerprints (`model_fingerprint`, `tokenizer_fingerprint`, `adapter_fingerprint`, `prefix_token_sha256`).

---

## 3. Variable-Length `CHSP` Family Header (Offset `152..header_bytes`)

Fixed 58-byte prefix (13 LE `u32` fields + 2 `u8` + 2 `u16`) followed by two variable-length byte strings:

| Offset (rel) | Type | Field | Constraints |
|---:|---|---|---|
| `0` | `u32` | `hidden` | `>= 1` |
| `4` | `u32` | `n_mamba` | Mamba-2 layer count (`<= 65536`; when `n_mamba > 0`, Mamba dimensions MUST yield non-zero `ssm_elements` to prevent zero-width allocation amplification) |
| `8` | `u32` | `n_attn` | Attention layer count (`<= 65536`) |
| `12` | `u32` | `n_heads` | Attention query head count |
| `16` | `u32` | `n_kv_heads` | Attention KV head count (`>= 1`) |
| `20` | `u32` | `head_dim` | Attention head dimension (`>= 1`; multiple of `32` if `kv_type == Q8_0`) |
| `24` | `u32` | `rope_dim` | Rotary dimension; **`0` is valid and denotes pure-NoPE** (MUST NOT be coalesced with defaults!). If non-zero, MUST be even (`rope_dim % 2 == 0`) and `<= head_dim`. |
| `28` | `u32` | `ssm_conv_kernel` | Mamba-2 conv kernel width (`>= 1`) |
| `32` | `u32` | `ssm_inner_size` | Mamba-2 inner projection width `d_inner`; when `n_mamba > 0`, MUST equal `ssm_n_heads * ssm_head_dim` (and be `>= 1`) |
| `36` | `u32` | `ssm_n_groups` | Mamba-2 B/C group count |
| `40` | `u32` | `ssm_state_size` | `d_state` (`>= 1` when `n_mamba > 0`) |
| `44` | `u32` | `ssm_n_heads` | Mamba-2 head count (`>= 1` when `n_mamba > 0`) |
| `48` | `u32` | `ssm_head_dim` | Mamba-2 head dimension (`>= 1` when `n_mamba > 0`) |
| `52` | `u8` | `kv_type` | `0 = F16`, `1 = Q8_0`. **`2` (`F32`) and all other values MUST fail closed.** |
| `53` | `u8` | `last_hidden_valid` | MUST be `1`. |
| `54` | `u16` | `position_contract_len` | Byte length of `position_contract` |
| `56` | `u16` | `layer_pattern_len` | Byte length of `layer_pattern` |
| `58` | `[u8]` | `position_contract` | Printable ASCII only (`0x20..=0x7E`, no embedded NUL or control chars; e.g., `"pure_nope"`, `"engine_post_rope"`) |
| `58 + contract_len` | `[u8]` | `layer_pattern` | Closed ASCII grammar over `{'M', 'A', '*', 'E', '-'}` (no embedded NUL or unknown chars; `'M'` = Mamba-2, `'A'`/`'*'` = Attention, `'E'`/`'-'` = MoE/MLP non-stateful). When non-empty, count(`'M'`) MUST equal `n_mamba` and count(`'A'`) + count(`'*'`) MUST equal `n_attn`. |

The family header MUST consume exactly `header_bytes - 152` bytes (no trailing bytes inside the header).

Derived counts (checked for overflow):
- `conv_dim = ssm_inner_size + 2 * ssm_n_groups * ssm_state_size`
- `conv_elements = (ssm_conv_kernel - 1) * conv_dim` (layout `[ssm_conv_kernel - 1, x | B | C]`)
- `ssm_elements = ssm_n_heads * ssm_head_dim * ssm_state_size`
- `attn_head_bytes = head_dim * 2` (`F16`) or `(head_dim / 32) * 34` (`Q8_0`)
- `attn_tensor_bytes = n_pos * n_kv_heads * attn_head_bytes`

---

## 4. Payload Layout (Offset `header_bytes..`)

Readers MUST pre-validate the exact wire payload length, the v1-equivalent restored FP32-recurrent size, AND the fully materialized FP32 size (`<= 256 MiB`) before allocating layer vectors.

Sections appear in exact order:

1. **Mamba-2 Section** (`for i in 0..n_mamba`):
   - `conv_state`: `conv_elements` finite LE FP32 values (always exact FP32).
   - `ssm_state`: `ssm_elements` values encoded using the envelope's `recurrent_quant` (FP32 in v1; `Int8Group32` or `Bf16` in v2 using the exact specification in [`MHSP-v2.md`](MHSP-v2.md) Section 5).
2. **Attention KV Section** (`for i in 0..n_attn`):
   - `K` (`attn_tensor_bytes`), then `V` (`attn_tensor_bytes`), in `[n_pos, n_kv_heads, head_dim]` order.
   - `F16` elements and `Q8_0` FP16 scales MUST be finite (no NaN/Inf). Q8_0 uses the exact direct-FP32-division packing formula defined in [`MHSP-v2.md`](MHSP-v2.md) Section 4.2.
3. **Final Hidden State (`last_hidden`):** `hidden` finite LE FP32 values.

No trailing bytes are permitted after `last_hidden`.

---

## 5. Tensor-Parallel Sharding Contract

For engines running with `TP > 1`:
- `ssm_state` (`[ssm_n_heads, ssm_head_dim, ssm_state_size]`) shards along `ssm_n_heads` (`ssm_n_heads % TP == 0`).
- `conv_state` (`[ssm_conv_kernel - 1, x | B | C]`) MUST be sharded **per-component**:
  - `x` (`ssm_inner_size`) shards evenly across `TP` (`ssm_inner_size % TP == 0`).
  - `B` and `C` (each `ssm_n_groups * ssm_state_size`):
    - If `ssm_n_groups % TP == 0`: shard evenly across `TP`.
    - If `ssm_n_groups == 1`: replicate `B` and `C` identically to every TP rank (matching Mamba-2 `extra_groups_for_head_shards`).
    - Otherwise: fail closed.
