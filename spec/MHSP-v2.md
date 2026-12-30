# MHSP v1 / v2 — MongrelKV™ Qwen4 Hybrid Recurrent-State Binary Page Specification

**Status:** Normative (v1 / v2)
**Magic:** `0x4D 0x48 0x53 0x50` (`"MHSP"`)
**Endianness:** Little-endian for all multi-byte integers and IEEE-754 floats.
**Size Ceiling:** `MAX_HYBRID_PAGE_BYTES = 268,435,456` bytes (`256 MiB`, enforced on wire bytes, restored FP32-recurrent v1-equivalent bytes, AND fully materialized FP32 bytes including expanded attention KV to prevent decompression bombs).

---

## 1. Overview

`MHSP` serializes the complete prefill state of a Qwen4 hybrid architecture combining:
1. **QSA (Quadratic / Sparse Attention) layers** with `F16` or `Q8_0` KV caches and 64-entry indexer rings + pooled indexer keys,
2. **GDN (Gated DeltaNet) linear-attention layers** with FP32 depthwise convolution states (`conv_state`) and recurrent state matrices (`state` in canonical `[NV, DV, DK]` layout),
3. **PLE (Per-Layer Embedding) short-convolution state** (`ple_conv`),
4. **Token history** (`tok_hist`) and **Next-N / MTP hidden state** (`last_h_nextn`, plus optional MTP attention layer row).

- **`MHSP` v1 (`version = 1`, `flags = 0x0000`)** stores `gdn.state` in exact FP32.
- **`MHSP` v2 (`version = 2`)** applies **disk-only quantization** (`Int8Group32` or `Bf16`) strictly to the large `gdn.state` matrices while keeping QSA/MTP KV, indexer rings/pools, `conv_state`, `ple_conv`, `tok_hist`, and `last_h_nextn` exact. On Qwen4-35B-A3B production geometry (`Q8_0` KV, `Int8Group32` GDN recurrent states), `Int8Group32` achieves ~`3.22x`–`3.76x` recurrent/page compression and restores `gdn.state` once back to FP32 on load so live recurrence executes in full precision. (Small conformance fixtures verify exact codec parity and record their own explicit `fixture_q8_0_v1_bytes` vs `fixture_q8_0_v2_int8_g32_bytes`.)

`MHSP` pages are full-prefix state snapshots (`pos_offset = 0`, `captured_token_origin = 0`).

---

## 2. Common Hybrid Envelope (152 Bytes)

Shared verbatim with [`CHSP-v2.md`](CHSP-v2.md):

| Offset | Size | Type | Field | Normative Requirement |
|---:|---:|---|---|---|
| `0` | 4 | `[u8; 4]` | `magic` | MUST be `"MHSP"` (`4D 48 53 50`). |
| `4` | 2 | `u16` | `version` | `1` (FP32 recurrent) or `2` (disk-quantized recurrent). |
| `6` | 2 | `u16` | `flags` | Bit 0 (`0x0001`, `enable_thinking`) MUST be `0`. v1: MUST be `0x0000`. v2: bits `1..=3` (`0x000E`) MUST be `0x0002` (`Int8Group32`) or `0x0004` (`Bf16`); all other bits MUST be `0`. |
| `8` | 4 | `u32` | `header_bytes` | MUST equal `152 + 76 = 228`. |
| `12` | 4 | `u32` | `payload_bytes` | MUST satisfy `header_bytes + payload_bytes == total_file_bytes <= 256 MiB`. |
| `16` | 4 | `u32` | `n_pos` | Prefix token count; MUST satisfy `1 <= n_pos <= tmax`. |
| `20` | 4 | `u32` | `tmax` | Serving maximum context length; MUST be `>= 1`. |
| `24` | 32 | `[u8; 32]` | `model_fingerprint` | Raw SHA-256 serving model digest. |
| `56` | 32 | `[u8; 32]` | `tokenizer_fingerprint` | Raw SHA-256 tokenizer digest. |
| `88` | 32 | `[u8; 32]` | `adapter_fingerprint` | Raw SHA-256 adapter digest (all-zero when base-only). |
| `120` | 32 | `[u8; 32]` | `prefix_token_sha256` | SHA-256 of little-endian `u32` prefix token IDs; decoders and encoders MUST enforce `prefix_token_sha256 == SHA256(le32(tok_hist[0..n_pos]))`. |

---

## 3. Fixed `MHSP` Family Header (76 Bytes, Offset `152..228`)

Consists of eighteen little-endian `u32` geometry fields followed by four `u8` fields:

| Offset (rel) | Type | Field | Constraints |
|---:|---|---|---|
| `0` | `u32` | `hidden` | `>= 1` |
| `4` | `u32` | `n_layers` | Decoder layer count: MUST equal `n_qsa + n_gdn`, and MUST satisfy `n_layers <= 65536` (`<= 65535` when `has_mtp == 1`), validated BEFORE allocating layer tables |
| `8` | `u32` | `n_qsa` | Must equal count of `QSA` rows in layer table |
| `12` | `u32` | `n_gdn` | Must equal count of `GDN` rows in layer table |
| `16` | `u32` | `n_kv_heads` | `>= 1` |
| `20` | `u32` | `head_dim` | `>= 1` (multiple of `32` if `kv_type == Q8_0`) |
| `24` | `u32` | `idx_hd` | Indexer head dimension (`>= 1` whenever any layer sets `PRESENCE_INDEXER`) |
| `28` | `u32` | `idx_kpool` | Indexer pool kernel size (`1..=64` when indexer is present; MUST match QSA `pool_stride` when `PRESENCE_INDEXER` is set) |
| `32` | `u32` | `ple_index` | PLE attachment layer index (`< n_layers` when `n_layers > 0`) |
| `36` | `u32` | `hc` | Hyper-connection / stream width |
| `40` | `u32` | `gdn_nk` | GDN key head count |
| `44` | `u32` | `gdn_nv` | GDN value head count |
| `48` | `u32` | `gdn_dk` | GDN key head dimension |
| `52` | `u32` | `gdn_dv` | GDN value head dimension |
| `56` | `u32` | `gdn_dconv` | GDN conv kernel width (`>= 1`) |
| `60` | `u32` | `ple_conv_k` | PLE conv kernel width (`>= 1`) |
| `64` | `u32` | `ple_ngram` | PLE n-gram factor (`<= 64` to bound staging memory) |
| `68` | `u32` | `vocab` | Vocabulary size (`>= 1`) |
| `72` | `u8` | `kv_type` | `0 = F16`, `1 = Q8_0`. Any other value fails closed. |
| `73` | `u8` | `has_mtp` | `0` or `1`. Any other value fails closed. |
| `74` | `u8` | `enable_thinking` | MUST be `0`. |
| `75` | `u8` | `reserved` | MUST be `0`. |

Derived element counts (all computed with overflow checks):
- `gdn_c = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv`
- `gdn_conv_elements = (gdn_dconv - 1) * gdn_c` (layout `[gdn_dconv - 1, Q | K | V]`)
- `gdn_state_elements = gdn_nv * gdn_dv * gdn_dk` (canonical layout **`[NV, DV, DK]`**)
- `ple_conv_elements = (ple_conv_k - 1) * ple_ngram * hc * hidden`
- `nextn_elements = hc * hidden`
- `indexer_ring_elements = 64 * idx_hd` (`MHSP_INDEXER_RING_ENTRIES = 64`)
- `kv_head_bytes = head_dim * 2` (`F16`) or `(head_dim / 32) * 34` (`Q8_0`)
- `kv_tensor_bytes = n_pos * n_kv_heads * kv_head_bytes`

---

## 4. Payload Layout (Offset `228..`)

Sections appear in exact order with zero inter-section padding:

### 4.1 Per-Layer Table (`(n_layers + has_mtp) * 16` Bytes)

Each 16-byte row (`<HBBIII`):

| Offset | Size | Type | Field | Constraints |
|---:|---:|---|---|---|
| `0` | 2 | `u16` | `layer_id` | Unique `< n_layers` for `GDN`/`QSA`; MUST equal `n_layers` for `MTP`. |
| `2` | 1 | `u8` | `layer_type` | `1 = GDN`, `2 = QSA`, `3 = MTP`. |
| `3` | 1 | `u8` | `presence` | Bitmask: `0x01 = KV`, `0x02 = INDEXER`, `0x04 = GDN`, `0x08 = CONV`. Bits `4..=7` MUST be `0`. Allowed combinations by `layer_type`: `GDN` (`1`) may ONLY set bits in `{CONV, GDN}`; `QSA` (`2`) may ONLY set bits in `{KV, INDEXER}`; `MTP` (`3`) may ONLY set `{KV}`. |
| `4` | 4 | `u32` | `pool_stride` | MUST be `>= 1`. When `PRESENCE_INDEXER` is set, MUST satisfy `1 <= pool_stride <= 64` and `pool_stride == header.idx_kpool`. |
| `8` | 4 | `u32` | `n_pool` | MUST equal `floor(n_pos / pool_stride)`. |
| `12` | 4 | `u32` | `reserved` | MUST be `0`. |

Readers MUST validate `n_layers` representability BEFORE allocating the layer table, and MUST pre-validate the exact aggregate wire payload size, the v1-equivalent restored FP32-recurrent size, AND the fully materialized FP32 size (`<= 256 MiB`) across all rows before allocating per-layer payload buffers.

### 4.2 Section Order & Live-Cache Reconstruction Semantics

1. **Attention KV Section:** For each row in table order with `(presence & 0x01) != 0`:
   - `K` (`kv_tensor_bytes`), then `V` (`kv_tensor_bytes`), in `[n_pos, n_kv_heads, head_dim]` order.
   - `F16` values and `Q8_0` FP16 scales MUST be finite (no NaN/Inf).
   - **Q8_0 Exact Packing Formula:** Partition each `[n_pos, n_kv_heads, head_dim]` tensor into 32-element blocks (`2 B` LE FP16 scale + `32` signed `i8` values). If `amax == 0.0`, emit `s_bits = 0x0000` and 32 zero bytes; otherwise `s_bits = f32_to_f16(amax / 127.0)` (clamped to `0x0001` if `f16_to_f32(s_bits) == 0.0`), and quantize with **exact direct FP32 division** `q_i = clamp(round_ties_even(x_i / s_eff), -127, 127) as i8` (never multiply by reciprocal `1.0 / s_eff`).
2. **Indexer Section:** For each row in table order with `(presence & 0x02) != 0`:
   - `ring`: `64 * idx_hd` finite LE FP32 values. Entry `p & 63` stores the raw pre-norm indexer key for position `p` over the trailing window `p in max(0, n_pos - 64)..n_pos`; unused ring slots (`p >= n_pos` when `n_pos < 64`) are zeroed.
   - `pooled_keys`: `n_pool * idx_hd` finite LE FP32 values. Block `b in 0..n_pool` summarizes positions `[b * pool_stride, (b + 1) * pool_stride - 1]` and hydrates into logical position `(b + 1) * pool_stride - 1`.
3. **GDN Recurrent Section:** For each row in table order with `(presence & (0x04 | 0x08)) != 0`:
   - If `(presence & 0x08) != 0`: `conv_state` (`gdn_conv_elements` finite LE FP32 values; always exact FP32).
   - If `(presence & 0x04) != 0`: `state` (`gdn_state_elements` values in `[NV, DV, DK]` order, encoded using the envelope's `recurrent_quant`: FP32 in v1, `Int8Group32` or `Bf16` in v2).
4. **PLE Conv State:** `ple_conv_elements` finite LE FP32 values in `[ple_conv_k - 1, ple_ngram, hc, hidden]` order, attached to layer `ple_index`. When reconstructing PLE n-gram token history (`ple_ngram > 1`), take the trailing `min(n_pos, ple_ngram - 1)` entries of `tok_hist`, left-pad with the model's `eos_token_id` to length `ple_ngram - 1`, and XOR each entry with `eos_token_id`.
5. **Token History (`tok_hist`):** `n_pos` LE `i32` values; every token MUST be an exact integer in `0 <= tok < min(vocab, 2^31)` and `SHA256(le32(tok_hist))` MUST equal `envelope.prefix_token_sha256`.
6. **Next-N Hidden State (`last_h_nextn`):** `hc * hidden` finite LE FP32 values.
7. **MTP Support:** When `has_mtp == 1`, row `layer_id == n_layers` (`layer_type == 3`) carries speculative next-token KV; engines without speculative MTP execution MAY record its presence and skip hydrating the MTP layer or fail closed according to engine contract.

No trailing bytes are permitted after `last_h_nextn`.

---

## 5. Disk-Only Recurrent Quantization (v2)

Applies exclusively to `gdn.state` (and `ssm_state` in `CHSP`):

### 5.1 `Int8Group32` (`flags & 0x000E == 0x0002`)
- Contiguous groups of up to `32` elements (final group may have `rem = n % 32` elements if `n` is not divisible by 32).
- Each group occupies `2 + group_len` bytes: 1 LE IEEE-754 FP16 scale `s_bits` followed by `group_len` signed `i8` values.
- **Encode:**
  1. Reject non-finite inputs. If `amax == 0.0`, emit `s_bits = 0x0000` and `group_len` zero bytes.
  2. Otherwise `s_bits = f32_to_f16(amax / 127.0)`. Reject if non-finite.
  3. **Subnormal clamp:** If `f16_to_f32(s_bits) == 0.0`, clamp `s_bits = 0x0001` (`2^-24`, smallest positive FP16 subnormal) rather than falling back to `1.0`.
  4. `q_i = clamp(round_ties_even(x_i / s_eff), -127, 127) as i8`.
  5. If all `q_i == 0`, emit canonical zero block (`s_bits = 0x0000`, all `q_i = 0`).
- **Decode (strict canonical fail-closed):**
  1. Reject negative scale `(s_bits & 0x8000) != 0`.
  2. Reject non-finite scale `(s_bits & 0x7C00) == 0x7C00`.
  3. Reject `q_i == -128` (`i8::MIN`).
  4. Reject `s_bits == 0x0000 && q_i != 0`.
  5. Restore FP32: `x_i = (q_i as f32) * f16_to_f32(s_bits)`. Reject non-finite results.

### 5.2 `Bf16` (`flags & 0x000E == 0x0004`)
- `2 * n_elements` LE BF16 bytes; round-to-nearest-even on encode, exact shift `<< 16` on decode; reject any non-finite BF16 bit pattern `(bits & 0x7F80) == 0x7F80`.

---

## 6. Tensor-Parallel Sharding Contract

For engines running with `TP > 1`:
- `gdn.state` (`[NV, DV, DK]`) shards along the value-head axis `NV` (`NV % TP == 0`).
- `gdn.conv_state` (`[dconv - 1, Q | K | V]`) MUST be sharded **per-component**: slice `Q` (`nk * dk`), `K` (`nk * dk`), and `V` (`nv * dv`) independently per rank, then concatenate `[Q_rank, K_rank, V_rank]`. Naive contiguous channel slicing corrupts `Q`/`K`/`V` boundaries.
- `ple_conv` is `tp_replicated` (copied identically to every TP rank).
