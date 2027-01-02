# MHSP v3 - MongrelKV(TM) Multimodal Hybrid Recurrent-State Binary Page Specification

**Status:** Normative (additive v3 extension over [`MHSP-v2.md`](MHSP-v2.md))
**Magic:** `0x4D 0x48 0x53 0x50` (`"MHSP"` only; `"CHSP"` v3 is NOT defined and MUST fail closed with unsupported version)
**Endianness:** Little-endian for all multi-byte integers and IEEE-754 floats.
**Size Ceilings:** Default `1 GiB` (`1,073,741,824` bytes) wire page ceiling (`MAX_HYBRID_PAGE_BYTES`) and `4 GiB` (`4,294,967,296` bytes on 64-bit; `1 GiB` on 32-bit) materialized FP32 ceiling (`MAX_HYBRID_DECODED_BYTES`), enforced BEFORE allocating large layer buffers per [`SECURITY.md`](SECURITY.md) Section 3.

---

## 1. Overview & Compatibility Freeze

`MHSP v3` is a strictly additive, self-describing wire extension to [`MHSP-v2.md`](MHSP-v2.md) for persisting reusable multimodal hybrid-state prefixes (such as Vision-Language models combining Vision Encoders, 3D Canvas M-RoPE full-attention layers, and Gated DeltaNet recurrent layers).

- **100% v1/v2 Freeze:** Existing `MHSP v1` (`version = 1, header_bytes = 228`), `MHSP v2` (`version = 2, header_bytes = 228`), and `CHSP v1/v2` wire formats, encodings, and golden fixtures remain bit-for-bit identical.
- **Self-Describing Fail-Closed Upgrade:** `MHSP v3` uses `version = 3` and `header_bytes = 272` (`152 + 76 + 44`), appending a fixed 44-byte multimodal extension block at offsets `[228..272)`. Any legacy `MHSP v1/v2`-only reader automatically rejects `version = 3` and `header_bytes = 272` fail-closed, preventing silent restoration with `mrope_delta = 0` or unchecked media identity.
- **No `CHSP` v3:** Version `3` is valid exclusively for magic `"MHSP"`. Any `"CHSP"` page carrying `version = 3` MUST fail closed with an unsupported-version error.

---

## 2. Common Hybrid Envelope (`[0..152)`)

Identical layout to [`MHSP-v2.md`](MHSP-v2.md) Section 2, with v3 version, flags, and header-length rules:

| Offset | Size | Type | Field | Normative Requirement for `MHSP v3` |
|---:|---:|---|---|---|
| `0` | 4 | `[u8; 4]` | `magic` | MUST be `"MHSP"` (`4D 48 53 50`). |
| `4` | 2 | `u16` | `version` | MUST be `3`. |
| `6` | 2 | `u16` | `flags` | Bit `0` (`0x0001`, `enable_thinking`) MUST be `0`. Bits `1..=3` (`0x000E`) select `gdn.state` quantization: `0x0000` (`FP32`), `0x0002` (`Int8Group32`), or `0x0004` (`Bf16`); any other value in bits `1..=3` (such as `0x0006`) MUST fail closed. Bits `4..=15` (`0xFFF0`) MUST be `0`. |
| `8` | 4 | `u32` | `header_bytes` | MUST equal `272` (`152 + 76 + 44`). |
| `12` | 4 | `u32` | `payload_bytes` | MUST satisfy `header_bytes + payload_bytes == total_file_bytes <= MAX_HYBRID_PAGE_BYTES`. |
| `16` | 4 | `u32` | `n_pos` | Prefix token count; MUST satisfy `1 <= n_pos <= tmax`. |
| `20` | 4 | `u32` | `tmax` | Serving maximum context length; MUST be `>= 1`. |
| `24` | 32 | `[u8; 32]` | `model_fingerprint` | Raw SHA-256 serving model digest. |
| `56` | 32 | `[u8; 32]` | `tokenizer_fingerprint` | Raw SHA-256 tokenizer digest. |
| `88` | 32 | `[u8; 32]` | `adapter_fingerprint` | Raw SHA-256 adapter digest (all-zero when base-only). |
| `120` | 32 | `[u8; 32]` | `prefix_token_sha256` | SHA-256 of little-endian `u32` prefix token IDs; MUST equal `SHA256(le32(tok_hist[0..n_pos]))`. |

Unlike `MHSP v1` (FP32 only) and `MHSP v2` (`Int8Group32`/`Bf16` only), `MHSP v3` supports all three recurrent quantization modes (`FP32`, `Int8Group32`, and `Bf16`) within `version = 3` via `flags` bits `1..=3`.

---

## 3. Fixed Family Header (`[152..228)`)

Identical 76-byte `MHSP` geometry block defined in [`MHSP-v2.md`](MHSP-v2.md) Section 3 (`18 * u32` followed by `kv_type`, `has_mtp`, `enable_thinking = 0`, `reserved = 0`).

---

## 4. Multimodal Extension Block (`[228..272)`, 44 Bytes)

Strictly present iff `envelope.version == 3`. Fixed little-endian binary layout (`<i3HBB32s`):

| Offset (abs) | Offset (rel) | Size | Type | Field | Normative Constraint |
|---:|---:|---:|---|---|---|
| `228` | `0` | 4 | `i32` (LE) | `mrope_delta` | Signed positional continuation delta for 1D suffix tokens (`p_1d = pos + mrope_delta`). When `HAS_CANVAS_MROPE` (`0x02`) is set, MUST satisfy `-(int64_t)n_pos <= (int64_t)mrope_delta <= (int64_t)tmax`. When `HAS_CANVAS_MROPE` is clear, MUST be `0`. |
| `232` | `4` | 6 | `[u16; 3]` (LE) | `mrope_sec` | 3-axis M-RoPE rotary pair counts `[t, h, w]` (for example `[11, 11, 10]`). When `HAS_CANVAS_MROPE` (`0x02`) is set, every section MUST be `> 0` and `2 * (mrope_sec[0] + mrope_sec[1] + mrope_sec[2]) <= head_dim`. When `HAS_CANVAS_MROPE` is clear, MUST be `[0, 0, 0]`. |
| `238` | `10` | 1 | `u8` | `mm_flags` | Bit `0` (`0x01`): `HAS_MEDIA`. Bit `1` (`0x02`): `HAS_CANVAS_MROPE`. Bits `2..=7` (`0xFC`) MUST be `0`. |
| `239` | `11` | 1 | `u8` | `next_image_idx` | Count of visual items already encoded in this prefix (`0..=16`, `MHSP_MAX_IMAGES = 16`). Enables exact sequential multi-image extension. When `HAS_MEDIA` (`0x01`) is set, MUST be in `1..=16`. When `HAS_MEDIA` is clear, MUST be `0`. |
| `240` | `12` | 32 | `[u8; 32]` | `media_digest` | Full 256-bit SHA-256 canonical media identity digest. When `HAS_MEDIA` (`0x01`) is set, MUST NOT be all-zero (`[0u8; 32]`). When `HAS_MEDIA` is clear, MUST be all-zero (`[0u8; 32]`). |

### 4.1 Complete Fail-Closed Validation Matrix

All conformant decoders and encoders MUST validate the `[228..272)` extension block using overflow-safe integer arithmetic (`i64`/`u64`) and fail closed on any violation:

1. **Reserved `mm_flags`:** `(mm_flags & 0xFC) != 0` -> reject.
2. **Image count ceiling:** `next_image_idx > 16` -> reject.
3. **`HAS_MEDIA` (`0x01`) set:**
   - `next_image_idx == 0` -> reject.
   - `media_digest == [0u8; 32]` -> reject.
4. **`HAS_MEDIA` (`0x01`) clear:**
   - `next_image_idx != 0` -> reject.
   - `media_digest != [0u8; 32]` -> reject.
5. **`HAS_CANVAS_MROPE` (`0x02`) set:**
   - `(int64_t)mrope_delta < -(int64_t)n_pos` or `(int64_t)mrope_delta > (int64_t)tmax` -> reject.
   - Any `mrope_sec[i] == 0` (`i in 0..3`) -> reject.
   - `2 * ((uint64_t)mrope_sec[0] + mrope_sec[1] + mrope_sec[2]) > (uint64_t)head_dim` -> reject.
6. **`HAS_CANVAS_MROPE` (`0x02`) clear:**
   - `mrope_delta != 0` -> reject.
   - `mrope_sec != [0, 0, 0]` -> reject.

All four combinations of known `mm_flags` bits (`0x00`, `0x01`, `0x02`, `0x03`) are permitted when their corresponding field invariants hold.

---

## 5. Payload Layout (`[272..)`)

The payload begins strictly at offset `envelope.header_bytes` (`272` for `MHSP v3`; `228` for `MHSP v1/v2`). Decoders and engine presence validators MUST read the payload start offset from `envelope.header_bytes` rather than hardcoding `228`.

All payload sections, ordering, Q8_0 / F16 KV validation, `Int8Group32` / `Bf16` disk-only recurrent quantization rules, `prefix_token_sha256 == SHA256(le32(tok_hist))` enforcement, and zero-trailing-bytes framing are identical to [`MHSP-v2.md`](MHSP-v2.md) Sections 4 and 5.

---

## 6. Cryptographic `media_digest` & Serving Safety Contract

Because two distinct images of the same resolution can expand to identical placeholder token sequences (for example repeated `<|image_pad|>` tokens), `prefix_token_sha256` alone cannot distinguish different visual inputs.

1. **Full 256-Bit Canonical `media_digest`:** Multimodal producers binding vision prefixes into `MHSP v3` SHOULD compute `media_digest` as a domain-separated, length-delimited SHA-256 over the full 32-byte vision projector (`mmproj`) SHA-256, vision architecture and preprocessing parameters (`vis_arch`, `default_vision_size`, `max_slice_nums`, `patch_size`, `n_merge`, IEEE-754 LE32 `mean[0..3]` and `std[0..3]`), and every ordered media item's raw encoded bytes digest, decoded RGB8 pixel digest, dimensions, and tile/slice grid layout (`"TRIPI-MM-MHSP-V3|..."`). Any 1-byte file change, 1-pixel change, image reorder, or projector change produces a distinct 256-bit digest.
2. **Constant-Time Verification:** Serving runtimes restoring a `HAS_MEDIA` page MUST verify `media_digest` in constant time (`subtle::ConstantTimeEq`, `hmac.compare_digest`, or C11 volatile XOR accumulator) alongside the four envelope digests (`model_fingerprint`, `tokenizer_fingerprint`, `adapter_fingerprint`, `prefix_token_sha256`) and MUST validate `mrope_sec` against the served model's rotary dimension sections when `HAS_CANVAS_MROPE` is set.
3. **Text-Only Adapter Rejection:** Any text-only serving adapter that does not implement Canvas M-RoPE positional continuation or multimodal media verification MUST fail closed if given an `MHSP v3` page with `HAS_MEDIA` or `HAS_CANVAS_MROPE` set.
4. **Canonical Suffix Continuation:** When restoring a `HAS_CANVAS_MROPE` page, suffix tokens starting at `pos = n_pos` continue with 1D RoPE position `p_1d = pos + mrope_delta` (or explicit 3D coordinates initialized from `start_logical_pos = n_pos + mrope_delta` and `start_image_local_idx = next_image_idx` for sequential multi-image extension).

---

## 7. Conformance Vectors

Conformant `MHSP v3` implementations MUST pass all `MHSP v3` vectors in [`conformance/vectors.json`](../conformance/vectors.json):
- **Positive (`3`):** `mhsp_v3_mm_fp32.mhsp`, `mhsp_v3_mm_int8_g32.mhsp`, `mhsp_v3_mm_bf16.mhsp` (deterministic byte/CRC32/SHA-256/restored-FP32 parity across Rust, Python, and C11/C++17).
- **Negative (`18`):** `mhsp_v3_header_bytes_228`, `mhsp_v3_truncated_header`, `mhsp_v3_bad_quant_flags`, `mhsp_v3_reserved_flags`, `mhsp_v3_enable_thinking_set`, `mhsp_v3_reserved_mm_flags`, `mhsp_v3_delta_without_mrope`, `mhsp_v3_sec_without_mrope`, `mhsp_v3_delta_below_neg_npos`, `mhsp_v3_delta_above_tmax`, `mhsp_v3_mrope_zero_sec`, `mhsp_v3_mrope_sec_exceeds_hd`, `mhsp_v3_media_zero_digest`, `mhsp_v3_digest_without_media`, `mhsp_v3_media_zero_img_idx`, `mhsp_v3_img_idx_without_media`, `mhsp_v3_img_idx_over_max`, and `chsp_v3_rejected`.
