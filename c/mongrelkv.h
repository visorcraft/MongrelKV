/*
 * mongrelkv.h — Single-header C11 / C++17 reference library for MongrelKV
 * (Mindfall Approach 2 binary memory pages: MKKV v1/v2, MHSP v1/v2, CHSP v1/v2).
 *
 * Repository: https://github.com/VisorCraft/MongrelKV
 * SPDX-License-Identifier: MIT OR Apache-2.0
 *
 * Usage:
 *   In exactly ONE C or C++ translation unit:
 *       #define MONGRELKV_IMPLEMENTATION
 *       #include "mongrelkv.h"
 *
 *   In all other translation units:
 *       #include "mongrelkv.h"
 *
 *   Optionally define MONGRELKV_STATIC before including to give all functions
 *   internal (static) linkage.
 *
 * Dependencies:
 *   - C11 libc + <math.h> (link with -lm on Unix)
 *   - POSIX.1-2008 (<fcntl.h>, <sys/stat.h>, <unistd.h>) for mk_read_file_confined()
 *
 * Security & correctness invariants:
 *   - Fail closed on bad magic, version, flags, reserved bytes, truncation,
 *     trailing bytes, size/element overflow, >256 MiB wire or expanded FP32
 *     decompression-bomb ceiling, and non-finite FP32/FP16/BF16 values.
 *   - Constant-time digest & HMAC-SHA256 verification with key-pad zeroization.
 *   - Component-wise openat(..., O_NOFOLLOW | O_NONBLOCK) + fstat(S_ISREG)
 *     confined file loading preventing traversal, symlink escape, and FIFO hangs.
 *   - Zero external library dependencies; compiles cleanly under:
 *       cc  -std=c11   -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined
 *       c++ -std=c++17 -Wall -Wextra -Werror           -fsanitize=address,undefined
 */

#ifndef MONGRELKV_H_INCLUDED
#define MONGRELKV_H_INCLUDED

#if !defined(_WIN32) && !defined(_XOPEN_SOURCE) && !defined(_GNU_SOURCE) && \
    !defined(__APPLE__)
#define _XOPEN_SOURCE 700
#endif

#include <stddef.h>
#include <stdint.h>

#ifdef MONGRELKV_STATIC
#if defined(__GNUC__) || defined(__clang__)
#define MK_API static __attribute__((unused))
#else
#define MK_API static
#endif
#else
#define MK_API extern
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants
 * ========================================================================== */

#define MK_MAX_PAGE_BYTES           ((size_t)(256u * 1024u * 1024u))
#define MK_FINGERPRINT_BYTES        ((size_t)32u)
#define MK_SHA256_BYTES             ((size_t)32u)
#define MK_SHA256_HEX_LEN           ((size_t)64u)

/* MKKV (sparse global / mixed attention KV page) */
#define MK_MKKV_VERSION_V1          ((uint16_t)1u)
#define MK_MKKV_VERSION_V2          ((uint16_t)2u)
#define MK_MKKV_QUANT_MIXED_V2      ((uint8_t)0xFFu)
#define MK_MKKV_HEADER_BYTES        ((size_t)20u)
#define MK_MKKV_V1_LAYER_DESC_BYTES ((size_t)22u)
#define MK_MKKV_V2_LAYER_DESC_BYTES ((size_t)24u)
#define MK_MKKV_GROUP_SIZE          ((uint16_t)32u)

/* Bolt E4B canonical geometry */
#define MK_BOLT_N_KV_HEADS          ((uint16_t)2u)
#define MK_BOLT_LOCAL_HEAD_DIM      ((uint16_t)256u)
#define MK_BOLT_GLOBAL_HEAD_DIM     ((uint16_t)512u)

/* Shared Hybrid Envelope (MHSP / CHSP) */
#define MK_HYBRID_VERSION_V1        ((uint16_t)1u)
#define MK_HYBRID_VERSION_V2        ((uint16_t)2u)
#define MK_HYBRID_ENVELOPE_BYTES    ((size_t)152u)
#define MK_HYBRID_GROUP_SIZE        ((size_t)32u)

#define MK_HYBRID_FLAG_ENABLE_THINKING     ((uint16_t)0x0001u)
#define MK_HYBRID_FLAG_RECURRENT_MASK      ((uint16_t)0x000Eu)
#define MK_HYBRID_FLAG_RECURRENT_INT8_G32  ((uint16_t)0x0002u)
#define MK_HYBRID_FLAG_RECURRENT_BF16      ((uint16_t)0x0004u)

#define MK_HYBRID_KV_F16            ((uint8_t)0u)
#define MK_HYBRID_KV_Q8_0           ((uint8_t)1u)
#define MK_CHSP_KV_F32_REJECTED     ((uint8_t)2u)

/* MHSP (Qwen4 hybrid GDN + QSA + PLE state page) */
#define MK_MHSP_FIXED_HEADER_BYTES  ((size_t)76u)
#define MK_MHSP_LAYER_ROW_BYTES     ((size_t)16u)
#define MK_MHSP_INDEXER_RING_ENTRIES ((size_t)64u)

#define MK_MHSP_PRESENCE_KV         ((uint8_t)0x01u)
#define MK_MHSP_PRESENCE_INDEXER    ((uint8_t)0x02u)
#define MK_MHSP_PRESENCE_GDN        ((uint8_t)0x04u)
#define MK_MHSP_PRESENCE_CONV       ((uint8_t)0x08u)

#define MK_MHSP_LAYER_TYPE_GDN      ((uint8_t)1u)
#define MK_MHSP_LAYER_TYPE_QSA      ((uint8_t)2u)
#define MK_MHSP_LAYER_TYPE_MTP      ((uint8_t)3u)

/* CHSP (Cascade 3 hybrid Mamba-2 + attention/NoPE state page) */
#define MK_CHSP_FIXED_HEADER_BYTES  ((size_t)58u)

/* ============================================================================
 * Status & Enumerations
 * ========================================================================== */

typedef enum mk_status {
    MK_OK                      =   0,
    MK_ERR_INVALID_ARG         =  -1,
    MK_ERR_TRUNCATED           =  -2,
    MK_ERR_TRAILING_BYTES      =  -3,
    MK_ERR_BAD_MAGIC           =  -4,
    MK_ERR_UNSUPPORTED_VERSION =  -5,
    MK_ERR_BAD_FLAGS           =  -6,
    MK_ERR_BAD_HEADER          =  -7,
    MK_ERR_OVERFLOW            =  -8,
    MK_ERR_SIZE_LIMIT          =  -9,
    MK_ERR_NON_FINITE          = -10,
    MK_ERR_BAD_QUANT           = -11,
    MK_ERR_CRC_MISMATCH        = -12,
    MK_ERR_DIGEST_MISMATCH     = -13,
    MK_ERR_HMAC_MISMATCH       = -14,
    MK_ERR_SECURITY            = -15,
    MK_ERR_IO                  = -16,
    MK_ERR_ALLOC               = -17,
    MK_ERR_BUFFER_TOO_SMALL    = -18,
    MK_ERR_UNSUPPORTED         = -19
} mk_status_t;

typedef enum mk_format {
    MK_FORMAT_UNKNOWN = 0,
    MK_FORMAT_MKKV    = 1,
    MK_FORMAT_MHSP    = 2,
    MK_FORMAT_CHSP    = 3
} mk_format_t;

typedef enum mk_mkkv_scope {
    MK_SCOPE_FULL_0_23         = 0,
    MK_SCOPE_TOP_17_23         = 1,
    MK_SCOPE_DONOR_22_23       = 2,
    MK_SCOPE_DONOR_23_ONLY     = 3,
    MK_SCOPE_FA_5_11_17_23     = 4,
    MK_SCOPE_FA_PLUS_22        = 5,
    MK_SCOPE_FA_PLUS_TOP17     = 6,
    MK_SCOPE_TOP_11_23         = 7
} mk_mkkv_scope_t;

typedef enum mk_mkkv_quant {
    MK_MKKV_QUANT_BF16     = 0,
    MK_MKKV_QUANT_INT8_G32 = 1,
    MK_MKKV_QUANT_INT4_G32 = 2
} mk_mkkv_quant_t;

typedef enum mk_hybrid_recurrent_quant {
    MK_RECURRENT_FP32     = 0,
    MK_RECURRENT_INT8_G32 = 1,
    MK_RECURRENT_BF16     = 2
} mk_hybrid_recurrent_quant_t;

typedef enum mk_rope_style {
    MK_ROPE_PROPORTIONAL = 0, /* Gemma4 / Bolt: pairs (j, j + head_dim/2), base^(-2j / head_dim) */
    MK_ROPE_NEOX         = 1, /* NeoX split-half: pairs (j, j + rope_dim/2), base^(-2j / rope_dim) */
    MK_ROPE_NORM         = 2, /* Interleaved NORM: pairs (2j, 2j + 1), base^(-2j / rope_dim) */
    MK_ROPE_NONE         = 3  /* Pure NoPE (e.g. Cascade 3 rope_dim == 0): no-op */
} mk_rope_style_t;

/* ============================================================================
 * Data Structures
 * ========================================================================== */

typedef struct mk_sha256_ctx {
    uint32_t state[8];
    uint64_t total_bits;
    uint8_t  buf[64];
    size_t   buf_len;
} mk_sha256_ctx_t;

/* Zero-copy view of one layer inside a parsed MKKV v1/v2 buffer. */
typedef struct mk_mkkv_layer_view {
    uint16_t        layer_id;
    uint16_t        head_dim;
    uint8_t         is_global;
    mk_mkkv_quant_t quant;
    const uint8_t  *k_data;
    size_t          k_data_len;
    const uint8_t  *v_data;
    size_t          v_data_len;
    const uint8_t  *k_scales_f16;
    size_t          k_scales_len;
    const uint8_t  *v_scales_f16;
    size_t          v_scales_len;
} mk_mkkv_layer_view_t;

typedef struct mk_mkkv_page {
    uint16_t              version;
    mk_mkkv_scope_t       scope;
    mk_mkkv_quant_t       page_quant;
    uint16_t              group_size;
    uint16_t              n_kv_heads;
    uint32_t              n_tokens;
    uint16_t              n_layers;
    uint8_t               is_mixed_v2;
    mk_mkkv_layer_view_t *layers;
} mk_mkkv_page_t;

/* Owned input description for encoding an MKKV v1 or v2 page from FP32 K/V. */
typedef struct mk_mkkv_layer_input {
    uint16_t        layer_id;
    uint16_t        head_dim;
    uint8_t         is_global;
    mk_mkkv_quant_t quant; /* used per-layer in v2; must match page quant in v1 */
    const float    *k_f32; /* [n_tokens * n_kv_heads * head_dim] */
    const float    *v_f32; /* [n_tokens * n_kv_heads * head_dim] */
} mk_mkkv_layer_input_t;

/* Shared 152-byte envelope for MHSP and CHSP. */
typedef struct mk_hybrid_envelope {
    uint8_t                     magic[4];
    uint16_t                    version;
    uint16_t                    flags;
    uint32_t                    header_bytes;
    uint32_t                    payload_bytes;
    uint32_t                    n_pos;
    uint32_t                    tmax;
    uint8_t                     model_fingerprint[MK_FINGERPRINT_BYTES];
    uint8_t                     tokenizer_fingerprint[MK_FINGERPRINT_BYTES];
    uint8_t                     adapter_fingerprint[MK_FINGERPRINT_BYTES];
    uint8_t                     prefix_token_sha256[MK_FINGERPRINT_BYTES];
    mk_hybrid_recurrent_quant_t recurrent_quant;
} mk_hybrid_envelope_t;

/* MHSP (Qwen4) fixed family header (76 bytes). */
typedef struct mk_mhsp_header {
    uint32_t hidden;
    uint32_t n_layers;
    uint32_t n_qsa;
    uint32_t n_gdn;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t idx_hd;
    uint32_t idx_kpool;
    uint32_t ple_index;
    uint32_t hc;
    uint32_t gdn_nk;
    uint32_t gdn_nv;
    uint32_t gdn_dk;
    uint32_t gdn_dv;
    uint32_t gdn_dconv;
    uint32_t ple_conv_k;
    uint32_t ple_ngram;
    uint32_t vocab;
    uint8_t  kv_type;
    uint8_t  has_mtp;
    uint8_t  enable_thinking;
    uint8_t  reserved;
} mk_mhsp_header_t;

typedef struct mk_mhsp_layer_row {
    uint16_t layer_id;
    uint8_t  layer_type;
    uint8_t  presence;
    uint32_t pool_stride;
    uint32_t n_pool;
    uint32_t reserved;
} mk_mhsp_layer_row_t;

typedef struct mk_mhsp_layer {
    mk_mhsp_layer_row_t row;
    uint8_t            *k_bytes;
    uint8_t            *v_bytes;
    size_t              kv_bytes_len;
    float              *indexer_ring;        /* [64 * idx_hd] if MK_MHSP_PRESENCE_INDEXER */
    size_t              indexer_ring_len;
    float              *indexer_pooled_keys; /* [n_pool * idx_hd] */
    size_t              indexer_pooled_len;
    float              *gdn_conv_state;      /* [(gdn_dconv-1) * gdn_c] if MK_MHSP_PRESENCE_CONV */
    size_t              gdn_conv_len;
    float              *gdn_state;           /* [gdn_nv * gdn_dv * gdn_dk] FP32 restored if MK_MHSP_PRESENCE_GDN */
    size_t              gdn_state_len;
} mk_mhsp_layer_t;

typedef struct mk_mhsp_page {
    mk_hybrid_envelope_t envelope;
    mk_mhsp_header_t     header;
    mk_mhsp_layer_t     *layers;
    size_t               n_layer_rows;
    float               *ple_conv;     /* [(ple_conv_k-1) * ple_ngram * hc * hidden] */
    size_t               ple_conv_len;
    int32_t             *tok_hist;     /* [n_pos] */
    size_t               tok_hist_len;
    float               *last_h_nextn; /* [hc * hidden] */
    size_t               last_h_nextn_len;
} mk_mhsp_page_t;

/* CHSP (Cascade 3) family header (58 fixed + variable position_contract & layer_pattern). */
typedef struct mk_chsp_header {
    uint32_t hidden;
    uint32_t n_mamba;
    uint32_t n_attn;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t ssm_conv_kernel;
    uint32_t ssm_inner_size;
    uint32_t ssm_n_groups;
    uint32_t ssm_state_size;
    uint32_t ssm_n_heads;
    uint32_t ssm_head_dim;
    uint8_t  kv_type;
    uint8_t  last_hidden_valid;
    uint8_t *position_contract;
    uint16_t position_contract_len;
    uint8_t *layer_pattern;
    uint16_t layer_pattern_len;
} mk_chsp_header_t;

typedef struct mk_chsp_mamba_layer {
    float *conv_state; /* [(ssm_conv_kernel-1) * conv_dim] */
    size_t conv_len;
    float *ssm_state;  /* [ssm_n_heads * ssm_head_dim * ssm_state_size] FP32 restored */
    size_t ssm_len;
} mk_chsp_mamba_layer_t;

typedef struct mk_chsp_attn_layer {
    uint8_t *k_bytes;
    uint8_t *v_bytes;
    size_t   kv_bytes_len;
} mk_chsp_attn_layer_t;

typedef struct mk_chsp_page {
    mk_hybrid_envelope_t   envelope;
    mk_chsp_header_t       header;
    mk_chsp_mamba_layer_t *mamba_layers;
    size_t                 n_mamba_layers;
    mk_chsp_attn_layer_t  *attn_layers;
    size_t                 n_attn_layers;
    float                 *last_hidden; /* [hidden] */
    size_t                 last_hidden_len;
} mk_chsp_page_t;

/* RoPE position rebasing parameters. */
typedef struct mk_rope_params {
    mk_rope_style_t style;
    size_t          head_dim;
    size_t          rope_dim;
    double          rope_base;
    double          freq_scale; /* 1.0 for standard RoPE; must be finite and > 0.0 */
    int             has_k_norm_after_rope; /* non-zero fails closed when delta_pos != 0 */
} mk_rope_params_t;

/* Optional security expectations for mk_verify_page_security(). */
typedef struct mk_security_expectations {
    int         check_crc32;
    uint32_t    expected_crc32;
    const char *expected_sha256_hex;            /* NULL to skip */
    const char *expected_system_prompt_sha256;  /* NULL to skip */
    const char *observed_system_prompt_sha256;  /* required when expected != NULL */
    const char *expected_base_fingerprint_hex;  /* NULL to skip (vo_basis_sha256 / digest) */
    const char *observed_base_fingerprint_hex;  /* required when expected != NULL */
} mk_security_expectations_t;

/* ============================================================================
 * Public Function Declarations
 * ========================================================================== */

/* Status & format utilities */
MK_API const char *mk_status_str(mk_status_t st);
MK_API mk_format_t mk_detect_format(const uint8_t *data, size_t len);
MK_API void        mk_free(void *ptr);

/* CRC32, SHA-256, HMAC-SHA256, constant-time comparison */
MK_API uint32_t    mk_crc32_update(uint32_t crc, const uint8_t *data, size_t len);
MK_API uint32_t    mk_crc32(const uint8_t *data, size_t len);

MK_API void        mk_sha256_init(mk_sha256_ctx_t *ctx);
MK_API void        mk_sha256_update(mk_sha256_ctx_t *ctx, const uint8_t *data, size_t len);
MK_API void        mk_sha256_final(mk_sha256_ctx_t *ctx, uint8_t out_digest[MK_SHA256_BYTES]);
MK_API void        mk_sha256(const uint8_t *data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]);
MK_API void        mk_hex_encode(const uint8_t *bytes, size_t len, char *out_hex);
MK_API mk_status_t mk_hex_decode_32(const char *hex, uint8_t out_digest[MK_SHA256_BYTES]);

MK_API mk_status_t mk_hmac_sha256(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    uint8_t out_mac[MK_SHA256_BYTES]);
MK_API mk_status_t mk_hmac_sha256_verify_hex(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    const char *expected_hex);
MK_API mk_status_t mk_verify_manifest_json_hmac(
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *key, size_t key_len);

MK_API int         mk_ct_eq(const void *a, const void *b, size_t len);
MK_API int         mk_ct_eq_hex32(const char *hex_a, const char *hex_b);
MK_API mk_status_t mk_combined_page_checksum(
    const uint8_t *raw, size_t raw_len,
    const uint8_t *page, size_t page_len,
    uint8_t out_digest[MK_SHA256_BYTES]);
MK_API mk_status_t mk_verify_page_security(
    const uint8_t *page_bytes, size_t page_len,
    const mk_security_expectations_t *exp);

/* IEEE-754 FP16 / BF16 <-> FP32 conversion */
MK_API float       mk_bf16_to_f32(uint16_t bits);
MK_API mk_status_t mk_bf16_to_f32_finite(uint16_t bits, float *out);
MK_API mk_status_t mk_f32_to_bf16_finite(float val, uint16_t *out);
MK_API float       mk_f16_to_f32(uint16_t bits);
MK_API mk_status_t mk_f16_to_f32_finite(uint16_t bits, float *out);
MK_API mk_status_t mk_f32_to_f16_finite(float val, uint16_t *out);

/* MKKV v1 / v2 codec */
MK_API int         mk_mkkv_is_global_layer(uint16_t layer_id);
MK_API mk_status_t mk_mkkv_scope_layers(
    mk_mkkv_scope_t scope, const uint16_t **out_layers, size_t *out_count);
MK_API mk_status_t mk_mkkv_parse(
    const uint8_t *data, size_t len, int strict_bolt_geometry, mk_mkkv_page_t *out);
MK_API void        mk_mkkv_page_free(mk_mkkv_page_t *page);
MK_API mk_status_t mk_mkkv_dequantize_tensor(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elements, float *out_f32);
MK_API mk_status_t mk_mkkv_dequantize_layer(
    const mk_mkkv_page_t *page, size_t layer_idx,
    float *out_k, float *out_v, size_t out_elems);
MK_API mk_status_t mk_mkkv_quantize_tensor(
    const float *values, size_t n_elements, mk_mkkv_quant_t quant,
    uint8_t **out_data, size_t *out_data_len,
    uint8_t **out_scales, size_t *out_scales_len);
MK_API mk_status_t mk_mkkv_encode_v1(
    mk_mkkv_scope_t scope, mk_mkkv_quant_t quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len);
MK_API mk_status_t mk_mkkv_encode_v2(
    mk_mkkv_scope_t scope,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len);

/* Shared hybrid envelope, recurrent-state, and attention KV helpers */
MK_API mk_status_t mk_hybrid_envelope_decode(
    const uint8_t *data, size_t len, mk_hybrid_envelope_t *out);
MK_API mk_status_t mk_hybrid_envelope_verify_fingerprints(
    const mk_hybrid_envelope_t *env,
    const uint8_t *expected_model,
    const uint8_t *expected_tokenizer,
    const uint8_t *expected_adapter);
MK_API mk_status_t mk_hybrid_recurrent_encoded_len(
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, size_t *out_bytes);
MK_API mk_status_t mk_hybrid_recurrent_decode(
    const uint8_t *data, size_t data_len,
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, float *out_f32);
MK_API mk_status_t mk_hybrid_recurrent_encode(
    const float *values, size_t n_elements, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len);
MK_API mk_status_t mk_hybrid_kv_validate_finite(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim);
MK_API mk_status_t mk_hybrid_kv_dequantize(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim,
    float *out_f32, size_t out_elems);

/* MHSP v1 / v2 (Qwen4) codec */
MK_API mk_status_t mk_mhsp_decode(
    const uint8_t *data, size_t len, mk_mhsp_page_t *out);
MK_API mk_status_t mk_mhsp_encode(
    const mk_mhsp_page_t *page, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len);
MK_API void        mk_mhsp_page_free(mk_mhsp_page_t *page);

/* CHSP v1 / v2 (Cascade 3) codec */
MK_API mk_status_t mk_chsp_decode(
    const uint8_t *data, size_t len, mk_chsp_page_t *out);
MK_API mk_status_t mk_chsp_encode(
    const mk_chsp_page_t *page, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len);
MK_API void        mk_chsp_page_free(mk_chsp_page_t *page);

/* FP64-accumulated RoPE position rebasing */
MK_API mk_status_t mk_rope_rebase_keys_f32(
    float *keys, size_t n_vecs, int64_t delta_pos, const mk_rope_params_t *params);

/* Confined POSIX file loader (O_NOFOLLOW + O_NONBLOCK + fstat S_ISREG + ceiling) */
MK_API mk_status_t mk_read_file_confined(
    const char *allowed_dir, const char *req_path, size_t max_bytes,
    uint8_t **out_data, size_t *out_len);

#ifdef __cplusplus
}
#endif

/* ============================================================================
 * Implementation
 * ========================================================================== */
#ifdef MONGRELKV_IMPLEMENTATION

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ----------------------------------------------------------------------------
 * Internal overflow-checked arithmetic & endian helpers
 * -------------------------------------------------------------------------- */

static int mk_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int mk_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int mk_add_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static mk_status_t mk_checked_byte_len(
    const uint64_t *factors, size_t n_factors, size_t max_bytes, size_t *out) {
    uint64_t total = 1u;
    size_t i;
    for (i = 0u; i < n_factors; ++i) {
        if (!mk_mul_u64(total, factors[i], &total)) {
            return MK_ERR_OVERFLOW;
        }
    }
    if (total > (uint64_t)max_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (total > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    *out = (size_t)total;
    return MK_OK;
}

static uint16_t mk_read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

static uint32_t mk_read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static int32_t mk_read_i32_le(const uint8_t *p) {
    uint32_t u = mk_read_u32_le(p);
    int32_t s = 0;
    memcpy(&s, &u, sizeof(s));
    return s;
}

static float mk_read_f32_le(const uint8_t *p) {
    uint32_t u = mk_read_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void mk_write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
}

static void mk_write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static void mk_write_i32_le(uint8_t *p, int32_t v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    mk_write_u32_le(p, u);
}

static void mk_write_f32_le(uint8_t *p, float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    mk_write_u32_le(p, u);
}

static void mk_secure_zero(void *ptr, size_t len) {
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    size_t i;
    for (i = 0u; i < len; ++i) {
        p[i] = 0u;
    }
}

typedef struct mk_buf {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} mk_buf_t;

static mk_status_t mk_buf_reserve(mk_buf_t *b, size_t add) {
    size_t need = 0u;
    size_t new_cap;
    uint8_t *p;
    if (!mk_add_size(b->len, add, &need)) {
        return MK_ERR_OVERFLOW;
    }
    if (need > MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (need <= b->cap) {
        return MK_OK;
    }
    new_cap = (b->cap == 0u) ? 256u : b->cap;
    while (new_cap < need) {
        if (new_cap > MK_MAX_PAGE_BYTES / 2u) {
            new_cap = need;
            break;
        }
        new_cap *= 2u;
    }
    p = (uint8_t *)realloc(b->data, new_cap);
    if (p == NULL) {
        return MK_ERR_ALLOC;
    }
    b->data = p;
    b->cap = new_cap;
    return MK_OK;
}

static mk_status_t mk_buf_push_bytes(mk_buf_t *b, const void *src, size_t n) {
    mk_status_t st;
    if (n == 0u) {
        return MK_OK;
    }
    st = mk_buf_reserve(b, n);
    if (st != MK_OK) {
        return st;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return MK_OK;
}

static mk_status_t mk_buf_push_u8(mk_buf_t *b, uint8_t v) {
    return mk_buf_push_bytes(b, &v, 1u);
}

static mk_status_t mk_buf_push_u16(mk_buf_t *b, uint16_t v) {
    uint8_t tmp[2];
    mk_write_u16_le(tmp, v);
    return mk_buf_push_bytes(b, tmp, 2u);
}

static mk_status_t mk_buf_push_u32(mk_buf_t *b, uint32_t v) {
    uint8_t tmp[4];
    mk_write_u32_le(tmp, v);
    return mk_buf_push_bytes(b, tmp, 4u);
}

static mk_status_t mk_buf_push_i32(mk_buf_t *b, int32_t v) {
    uint8_t tmp[4];
    mk_write_i32_le(tmp, v);
    return mk_buf_push_bytes(b, tmp, 4u);
}

static mk_status_t mk_buf_push_f32_slice(mk_buf_t *b, const float *vals, size_t n) {
    mk_status_t st;
    size_t nbytes = 0u;
    size_t i;
    if (n == 0u) {
        return MK_OK;
    }
    if (vals == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (n > MK_MAX_PAGE_BYTES / 4u) {
        return MK_ERR_SIZE_LIMIT;
    }
    nbytes = n * 4u;
    st = mk_buf_reserve(b, nbytes);
    if (st != MK_OK) {
        return st;
    }
    for (i = 0u; i < n; ++i) {
        if (!isfinite(vals[i])) {
            return MK_ERR_NON_FINITE;
        }
        mk_write_f32_le(b->data + b->len + i * 4u, vals[i]);
    }
    b->len += nbytes;
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * Status & Format Utilities
 * -------------------------------------------------------------------------- */

MK_API const char *mk_status_str(mk_status_t st) {
    switch (st) {
        case MK_OK:                      return "ok";
        case MK_ERR_INVALID_ARG:         return "invalid argument";
        case MK_ERR_TRUNCATED:           return "truncated buffer";
        case MK_ERR_TRAILING_BYTES:      return "trailing unparsed bytes";
        case MK_ERR_BAD_MAGIC:           return "unknown or mismatched magic";
        case MK_ERR_UNSUPPORTED_VERSION: return "unsupported wire version";
        case MK_ERR_BAD_FLAGS:           return "invalid or non-zero reserved flags";
        case MK_ERR_BAD_HEADER:          return "invalid header geometry or field";
        case MK_ERR_OVERFLOW:            return "integer size overflow";
        case MK_ERR_SIZE_LIMIT:          return "page or expanded size exceeds 256 MiB ceiling";
        case MK_ERR_NON_FINITE:          return "non-finite floating-point value (NaN/Inf)";
        case MK_ERR_BAD_QUANT:           return "invalid quantization code or non-canonical block";
        case MK_ERR_CRC_MISMATCH:        return "CRC32 mismatch";
        case MK_ERR_DIGEST_MISMATCH:     return "SHA-256 or fingerprint mismatch";
        case MK_ERR_HMAC_MISMATCH:       return "HMAC-SHA256 verification failed";
        case MK_ERR_SECURITY:            return "security policy violation";
        case MK_ERR_IO:                  return "I/O error";
        case MK_ERR_ALLOC:               return "out of memory";
        case MK_ERR_BUFFER_TOO_SMALL:    return "output buffer too small";
        case MK_ERR_UNSUPPORTED:         return "unsupported operation";
    }
    return "unknown error";
}

MK_API mk_format_t mk_detect_format(const uint8_t *data, size_t len) {
    if (data == NULL || len < 4u) {
        return MK_FORMAT_UNKNOWN;
    }
    if (memcmp(data, "MKKV", 4u) == 0) {
        return MK_FORMAT_MKKV;
    }
    if (memcmp(data, "MHSP", 4u) == 0) {
        return MK_FORMAT_MHSP;
    }
    if (memcmp(data, "CHSP", 4u) == 0) {
        return MK_FORMAT_CHSP;
    }
    return MK_FORMAT_UNKNOWN;
}

MK_API void mk_free(void *ptr) {
    free(ptr);
}

/* ----------------------------------------------------------------------------
 * IEEE-754 / ISO 3309 CRC32
 * -------------------------------------------------------------------------- */

MK_API uint32_t mk_crc32_update(uint32_t crc, const uint8_t *data, size_t len) {
    uint32_t c = crc ^ 0xFFFFFFFFu;
    size_t i;
    if (data == NULL || len == 0u) {
        return crc;
    }
    for (i = 0u; i < len; ++i) {
        unsigned int bit;
        c ^= (uint32_t)data[i];
        for (bit = 0u; bit < 8u; ++bit) {
            uint32_t mask = (uint32_t)(-(int32_t)(c & 1u));
            c = (c >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

MK_API uint32_t mk_crc32(const uint8_t *data, size_t len) {
    return mk_crc32_update(0u, data, len);
}

/* ----------------------------------------------------------------------------
 * FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256
 * -------------------------------------------------------------------------- */

static const uint32_t MK_SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t mk_rotr32(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32u - n));
}

static void mk_sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;
    unsigned int i;

    for (i = 0u; i < 16u; ++i) {
        w[i] = ((uint32_t)block[i * 4u] << 24u) |
               ((uint32_t)block[i * 4u + 1u] << 16u) |
               ((uint32_t)block[i * 4u + 2u] << 8u) |
               ((uint32_t)block[i * 4u + 3u]);
    }
    for (i = 16u; i < 64u; ++i) {
        uint32_t s0 = mk_rotr32(w[i - 15u], 7u) ^ mk_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        uint32_t s1 = mk_rotr32(w[i - 2u], 17u) ^ mk_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    a = state[0];
    b = state[1];
    c = state[2];
    d = state[3];
    e = state[4];
    f = state[5];
    g = state[6];
    h = state[7];

    for (i = 0u; i < 64u; ++i) {
        uint32_t S1 = mk_rotr32(e, 6u) ^ mk_rotr32(e, 11u) ^ mk_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + MK_SHA256_K[i] + w[i];
        uint32_t S0 = mk_rotr32(a, 2u) ^ mk_rotr32(a, 13u) ^ mk_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

MK_API void mk_sha256_init(mk_sha256_ctx_t *ctx) {
    if (ctx == NULL) {
        return;
    }
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
    ctx->total_bits = 0u;
    ctx->buf_len = 0u;
}

MK_API void mk_sha256_update(mk_sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    size_t offset = 0u;
    if (ctx == NULL || data == NULL || len == 0u) {
        return;
    }
    ctx->total_bits += ((uint64_t)len) * 8u;
    if (ctx->buf_len > 0u) {
        size_t need = 64u - ctx->buf_len;
        size_t take = (len < need) ? len : need;
        memcpy(ctx->buf + ctx->buf_len, data, take);
        ctx->buf_len += take;
        offset += take;
        if (ctx->buf_len == 64u) {
            mk_sha256_transform(ctx->state, ctx->buf);
            ctx->buf_len = 0u;
        }
    }
    while (offset + 64u <= len) {
        mk_sha256_transform(ctx->state, data + offset);
        offset += 64u;
    }
    if (offset < len) {
        ctx->buf_len = len - offset;
        memcpy(ctx->buf, data + offset, ctx->buf_len);
    }
}

MK_API void mk_sha256_final(mk_sha256_ctx_t *ctx, uint8_t out_digest[MK_SHA256_BYTES]) {
    unsigned int i;
    if (ctx == NULL || out_digest == NULL) {
        return;
    }
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        memset(ctx->buf + ctx->buf_len, 0, 64u - ctx->buf_len);
        mk_sha256_transform(ctx->state, ctx->buf);
        ctx->buf_len = 0u;
    }
    memset(ctx->buf + ctx->buf_len, 0, 56u - ctx->buf_len);
    for (i = 0u; i < 8u; ++i) {
        ctx->buf[56u + i] = (uint8_t)((ctx->total_bits >> ((7u - i) * 8u)) & 0xFFu);
    }
    mk_sha256_transform(ctx->state, ctx->buf);
    for (i = 0u; i < 8u; ++i) {
        out_digest[i * 4u]      = (uint8_t)((ctx->state[i] >> 24u) & 0xFFu);
        out_digest[i * 4u + 1u] = (uint8_t)((ctx->state[i] >> 16u) & 0xFFu);
        out_digest[i * 4u + 2u] = (uint8_t)((ctx->state[i] >> 8u) & 0xFFu);
        out_digest[i * 4u + 3u] = (uint8_t)(ctx->state[i] & 0xFFu);
    }
    mk_secure_zero(ctx, sizeof(*ctx));
}

MK_API void mk_sha256(const uint8_t *data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) {
    mk_sha256_ctx_t ctx;
    mk_sha256_init(&ctx);
    mk_sha256_update(&ctx, data, len);
    mk_sha256_final(&ctx, out_digest);
}

MK_API void mk_hex_encode(const uint8_t *bytes, size_t len, char *out_hex) {
    static const char HEX[16] = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
    };
    size_t i;
    if (out_hex == NULL) {
        return;
    }
    if (bytes != NULL) {
        for (i = 0u; i < len; ++i) {
            out_hex[i * 2u]      = HEX[(bytes[i] >> 4u) & 0x0Fu];
            out_hex[i * 2u + 1u] = HEX[bytes[i] & 0x0Fu];
        }
    }
    out_hex[len * 2u] = '\0';
}

static int mk_hex_nibble(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

MK_API mk_status_t mk_hex_decode_32(const char *hex, uint8_t out_digest[MK_SHA256_BYTES]) {
    size_t i;
    if (hex == NULL || out_digest == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (strlen(hex) != MK_SHA256_HEX_LEN) {
        return MK_ERR_INVALID_ARG;
    }
    for (i = 0u; i < MK_SHA256_BYTES; ++i) {
        int hi = mk_hex_nibble(hex[i * 2u]);
        int lo = mk_hex_nibble(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) {
            return MK_ERR_INVALID_ARG;
        }
        out_digest[i] = (uint8_t)(((unsigned int)hi << 4u) | (unsigned int)lo);
    }
    return MK_OK;
}

MK_API int mk_ct_eq(const void *a, const void *b, size_t len) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    volatile uint8_t diff = 0u;
    size_t i;
    if (a == NULL || b == NULL) {
        return 0;
    }
    for (i = 0u; i < len; ++i) {
        diff = (uint8_t)(diff | (uint8_t)(pa[i] ^ pb[i]));
    }
    return (diff == 0u) ? 1 : 0;
}

MK_API int mk_ct_eq_hex32(const char *hex_a, const char *hex_b) {
    uint8_t da[MK_SHA256_BYTES];
    uint8_t db[MK_SHA256_BYTES];
    if (mk_hex_decode_32(hex_a, da) != MK_OK || mk_hex_decode_32(hex_b, db) != MK_OK) {
        return 0;
    }
    return mk_ct_eq(da, db, MK_SHA256_BYTES);
}

MK_API mk_status_t mk_hmac_sha256(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    uint8_t out_mac[MK_SHA256_BYTES]) {
    uint8_t k_block[64];
    uint8_t ipad[64];
    uint8_t opad[64];
    uint8_t inner_digest[MK_SHA256_BYTES];
    mk_sha256_ctx_t ctx;
    size_t i;

    if (key == NULL || key_len == 0u || out_mac == NULL || (msg == NULL && msg_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    memset(k_block, 0, sizeof(k_block));
    if (key_len > 64u) {
        mk_sha256(key, key_len, k_block);
    } else {
        memcpy(k_block, key, key_len);
    }
    for (i = 0u; i < 64u; ++i) {
        ipad[i] = (uint8_t)(k_block[i] ^ 0x36u);
        opad[i] = (uint8_t)(k_block[i] ^ 0x5Cu);
    }

    mk_sha256_init(&ctx);
    mk_sha256_update(&ctx, ipad, sizeof(ipad));
    if (msg_len > 0u) {
        mk_sha256_update(&ctx, msg, msg_len);
    }
    mk_sha256_final(&ctx, inner_digest);

    mk_sha256_init(&ctx);
    mk_sha256_update(&ctx, opad, sizeof(opad));
    mk_sha256_update(&ctx, inner_digest, sizeof(inner_digest));
    mk_sha256_final(&ctx, out_mac);

    mk_secure_zero(k_block, sizeof(k_block));
    mk_secure_zero(ipad, sizeof(ipad));
    mk_secure_zero(opad, sizeof(opad));
    mk_secure_zero(inner_digest, sizeof(inner_digest));
    return MK_OK;
}

MK_API mk_status_t mk_hmac_sha256_verify_hex(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    const char *expected_hex) {
    uint8_t expected[MK_SHA256_BYTES];
    uint8_t actual[MK_SHA256_BYTES];
    mk_status_t st;
    if (expected_hex == NULL || mk_hex_decode_32(expected_hex, expected) != MK_OK) {
        return MK_ERR_HMAC_MISMATCH;
    }
    st = mk_hmac_sha256(key, key_len, msg, msg_len, actual);
    if (st != MK_OK) {
        return st;
    }
    st = mk_ct_eq(actual, expected, MK_SHA256_BYTES) ? MK_OK : MK_ERR_HMAC_MISMATCH;
    mk_secure_zero(actual, sizeof(actual));
    mk_secure_zero(expected, sizeof(expected));
    return st;
}

static int mk_json_is_ws(uint8_t c) {
    return (c == ' ' || c == '\t' || c == '\r' || c == '\n') ? 1 : 0;
}

static int mk_json_skip_string(const uint8_t *s, size_t len, size_t *pos) {
    size_t i = *pos;
    if (i >= len || s[i] != '"') {
        return 0;
    }
    i += 1u;
    while (i < len) {
        if (s[i] == '\\') {
            if (i + 1u >= len) {
                return 0;
            }
            i += 2u;
        } else if (s[i] == '"') {
            *pos = i + 1u;
            return 1;
        } else {
            i += 1u;
        }
    }
    return 0;
}

MK_API mk_status_t mk_verify_manifest_json_hmac(
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *key, size_t key_len) {
    size_t i = 0u;
    size_t obj_start = 0u, obj_end = 0u;
    size_t depth = 0u;
    int found = 0;
    size_t strip_start = 0u, strip_end = 0u;
    char tag_hex[MK_SHA256_HEX_LEN + 1u];
    uint8_t *unsigned_buf;
    size_t prefix_len, suffix_len, unsigned_len;
    mk_status_t st;

    if (manifest_json == NULL || manifest_len == 0u || key == NULL || key_len == 0u) {
        return MK_ERR_INVALID_ARG;
    }
    if (manifest_len > MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }
    while (i < manifest_len && mk_json_is_ws(manifest_json[i])) {
        ++i;
    }
    if (i >= manifest_len || manifest_json[i] != '{') {
        return MK_ERR_BAD_HEADER;
    }

    obj_start = i;
    depth = 1u;
    ++i;
    while (i < manifest_len && depth > 0u) {
        size_t comma_pos = SIZE_MAX;
        while (i < manifest_len && mk_json_is_ws(manifest_json[i])) {
            ++i;
        }
        if (i >= manifest_len) {
            return MK_ERR_TRUNCATED;
        }
        if (depth == 1u && manifest_json[i] == ',') {
            comma_pos = i;
            ++i;
            while (i < manifest_len && mk_json_is_ws(manifest_json[i])) {
                ++i;
            }
            if (i >= manifest_len) {
                return MK_ERR_TRUNCATED;
            }
        }
        if (depth == 1u && manifest_json[i] == '"') {
            size_t key_start = i;
            size_t key_end = i;
            size_t klen;
            if (!mk_json_skip_string(manifest_json, manifest_len, &key_end)) {
                return MK_ERR_BAD_HEADER;
            }
            klen = (key_end - key_start) - 2u;
            i = key_end;
            while (i < manifest_len && mk_json_is_ws(manifest_json[i])) {
                ++i;
            }
            if (i >= manifest_len || manifest_json[i] != ':') {
                return MK_ERR_BAD_HEADER;
            }
            ++i;
            while (i < manifest_len && mk_json_is_ws(manifest_json[i])) {
                ++i;
            }
            if (i >= manifest_len) {
                return MK_ERR_TRUNCATED;
            }
            if (klen == 17u && memcmp(manifest_json + key_start + 1u, "manifest_hmac_hex", 17u) == 0) {
                size_t val_start = i;
                size_t val_end = i;
                if (found) {
                    return MK_ERR_SECURITY;
                }
                if (manifest_json[val_start] != '"') {
                    return MK_ERR_HMAC_MISMATCH;
                }
                if (!mk_json_skip_string(manifest_json, manifest_len, &val_end)) {
                    return MK_ERR_BAD_HEADER;
                }
                if ((val_end - val_start) != MK_SHA256_HEX_LEN + 2u) {
                    return MK_ERR_HMAC_MISMATCH;
                }
                memcpy(tag_hex, manifest_json + val_start + 1u, MK_SHA256_HEX_LEN);
                tag_hex[MK_SHA256_HEX_LEN] = '\0';
                found = 1;
                i = val_end;
                if (comma_pos != SIZE_MAX) {
                    strip_start = comma_pos;
                    strip_end = val_end;
                } else {
                    size_t after = val_end;
                    while (after < manifest_len && mk_json_is_ws(manifest_json[after])) {
                        ++after;
                    }
                    strip_start = key_start;
                    if (after < manifest_len && manifest_json[after] == ',') {
                        strip_end = after + 1u;
                    } else {
                        strip_end = val_end;
                    }
                }
                continue;
            }
            /* Skip any other top-level member value cleanly. */
            if (manifest_json[i] == '"') {
                if (!mk_json_skip_string(manifest_json, manifest_len, &i)) {
                    return MK_ERR_BAD_HEADER;
                }
            } else if (manifest_json[i] == '{' || manifest_json[i] == '[') {
                depth += 1u;
                ++i;
            } else {
                while (i < manifest_len && manifest_json[i] != ',' && manifest_json[i] != '}') {
                    ++i;
                }
            }
            continue;
        }
        if (manifest_json[i] == '"') {
            if (!mk_json_skip_string(manifest_json, manifest_len, &i)) {
                return MK_ERR_BAD_HEADER;
            }
        } else if (manifest_json[i] == '{' || manifest_json[i] == '[') {
            depth += 1u;
            ++i;
        } else if (manifest_json[i] == '}' || manifest_json[i] == ']') {
            depth -= 1u;
            ++i;
        } else {
            ++i;
        }
    }

    if (depth != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    obj_end = i;
    while (i < manifest_len && mk_json_is_ws(manifest_json[i])) {
        ++i;
    }
    if (i != manifest_len) {
        return MK_ERR_TRAILING_BYTES;
    }
    if (!found) {
        return MK_ERR_HMAC_MISMATCH;
    }

    prefix_len = strip_start - obj_start;
    suffix_len = obj_end - strip_end;
    unsigned_len = prefix_len + suffix_len;
    unsigned_buf = (uint8_t *)malloc(unsigned_len > 0u ? unsigned_len : 1u);
    if (unsigned_buf == NULL) {
        return MK_ERR_ALLOC;
    }
    memcpy(unsigned_buf, manifest_json + obj_start, prefix_len);
    memcpy(unsigned_buf + prefix_len, manifest_json + strip_end, suffix_len);
    st = mk_hmac_sha256_verify_hex(key, key_len, unsigned_buf, unsigned_len, tag_hex);
    free(unsigned_buf);
    return st;
}

MK_API mk_status_t mk_combined_page_checksum(
    const uint8_t *raw, size_t raw_len,
    const uint8_t *page, size_t page_len,
    uint8_t out_digest[MK_SHA256_BYTES]) {
    mk_sha256_ctx_t ctx;
    uint8_t sep;
    if (out_digest == NULL ||
        (raw == NULL && raw_len > 0u) ||
        (page == NULL && page_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    sep = (page != NULL) ? 0x01u : 0x00u;
    mk_sha256_init(&ctx);
    if (raw != NULL && raw_len > 0u) {
        mk_sha256_update(&ctx, raw, raw_len);
    }
    mk_sha256_update(&ctx, &sep, 1u);
    if (page != NULL && page_len > 0u) {
        mk_sha256_update(&ctx, page, page_len);
    }
    mk_sha256_final(&ctx, out_digest);
    return MK_OK;
}

MK_API mk_status_t mk_verify_page_security(
    const uint8_t *page_bytes, size_t page_len,
    const mk_security_expectations_t *exp) {
    if (page_bytes == NULL || exp == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (exp->check_crc32) {
        uint32_t actual_crc = mk_crc32(page_bytes, page_len);
        if (actual_crc != exp->expected_crc32) {
            return MK_ERR_CRC_MISMATCH;
        }
    }
    if (exp->expected_sha256_hex != NULL) {
        uint8_t expected[MK_SHA256_BYTES];
        uint8_t actual[MK_SHA256_BYTES];
        if (mk_hex_decode_32(exp->expected_sha256_hex, expected) != MK_OK) {
            return MK_ERR_DIGEST_MISMATCH;
        }
        mk_sha256(page_bytes, page_len, actual);
        if (!mk_ct_eq(actual, expected, MK_SHA256_BYTES)) {
            return MK_ERR_DIGEST_MISMATCH;
        }
    }
    if (exp->expected_system_prompt_sha256 != NULL) {
        if (exp->observed_system_prompt_sha256 == NULL ||
            !mk_ct_eq_hex32(exp->expected_system_prompt_sha256,
                           exp->observed_system_prompt_sha256)) {
            return MK_ERR_SECURITY;
        }
    }
    if (exp->expected_base_fingerprint_hex != NULL) {
        if (exp->observed_base_fingerprint_hex == NULL ||
            !mk_ct_eq_hex32(exp->expected_base_fingerprint_hex,
                           exp->observed_base_fingerprint_hex)) {
            return MK_ERR_SECURITY;
        }
    }
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * IEEE-754 FP16 / BF16 <-> FP32 & Round-Ties-Even
 * -------------------------------------------------------------------------- */

static float mk_round_ties_even_f32(float x) {
    float f, diff, half_f;
    if (fabsf(x) >= 8388608.0f) {
        return x;
    }
    f = floorf(x);
    diff = x - f;
    if (diff > 0.5f) {
        return f + 1.0f;
    }
    if (diff < 0.5f) {
        return f;
    }
    half_f = f * 0.5f;
    if (floorf(half_f) == half_f) {
        return f;
    }
    return f + 1.0f;
}

MK_API float mk_bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

MK_API mk_status_t mk_bf16_to_f32_finite(uint16_t bits, float *out) {
    if (out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if ((bits & 0x7F80u) == 0x7F80u) {
        return MK_ERR_NON_FINITE;
    }
    *out = mk_bf16_to_f32(bits);
    return MK_OK;
}

MK_API mk_status_t mk_f32_to_bf16_finite(float val, uint16_t *out) {
    uint32_t u = 0u;
    uint32_t rounding_bias;
    uint16_t bits;
    if (out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (!isfinite(val)) {
        return MK_ERR_NON_FINITE;
    }
    memcpy(&u, &val, sizeof(u));
    rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
    bits = (uint16_t)((u + rounding_bias) >> 16u);
    if ((bits & 0x7F80u) == 0x7F80u) {
        return MK_ERR_NON_FINITE;
    }
    *out = bits;
    return MK_OK;
}

MK_API float mk_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15u)) << 31u;
    uint32_t exp  = ((uint32_t)(h >> 10u)) & 0x1Fu;
    uint32_t frac = ((uint32_t)h) & 0x03FFu;
    uint32_t bits;
    float f = 0.0f;

    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t e = 0u;
            uint32_t fl = frac;
            while ((fl & 0x0400u) == 0u) {
                fl <<= 1u;
                e += 1u;
            }
            fl &= 0x03FFu;
            bits = sign | ((127u - 15u + 1u - e) << 23u) | (fl << 13u);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (frac << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
    }
    memcpy(&f, &bits, sizeof(f));
    return f;
}

MK_API mk_status_t mk_f16_to_f32_finite(uint16_t bits, float *out) {
    float v;
    if (out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if ((bits & 0x7C00u) == 0x7C00u) {
        return MK_ERR_NON_FINITE;
    }
    v = mk_f16_to_f32(bits);
    if (!isfinite(v)) {
        return MK_ERR_NON_FINITE;
    }
    *out = v;
    return MK_OK;
}

MK_API mk_status_t mk_f32_to_f16_finite(float val, uint16_t *out) {
    uint32_t bits = 0u;
    uint16_t sign;
    int32_t exp;
    uint32_t frac;
    int32_t unb;
    uint16_t h_exp;
    uint16_t h_frac;
    uint32_t rem;

    if (out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (!isfinite(val)) {
        return MK_ERR_NON_FINITE;
    }
    memcpy(&bits, &val, sizeof(bits));
    sign = (uint16_t)(((bits >> 31u) & 1u) << 15u);
    exp  = (int32_t)((bits >> 23u) & 0xFFu);
    frac = bits & 0x007FFFFFu;

    unb = exp - 127 + 15;
    if (unb >= 0x1F) {
        return MK_ERR_NON_FINITE;
    }
    if (unb <= 0) {
        uint32_t mant;
        unsigned int shift;
        uint32_t half_lsb;
        uint32_t rem_mask;
        uint32_t out_mant;
        if (unb < -10) {
            *out = sign;
            return MK_OK;
        }
        mant = frac | 0x00800000u;
        shift = (unsigned int)(14 - unb);
        half_lsb = 1u << (shift - 1u);
        rem_mask = (1u << shift) - 1u;
        out_mant = mant >> shift;
        rem = mant & rem_mask;
        if (rem > half_lsb || (rem == half_lsb && (out_mant & 1u) == 1u)) {
            out_mant += 1u;
        }
        *out = (uint16_t)(sign | (uint16_t)out_mant);
        return MK_OK;
    }
    h_exp = (uint16_t)unb;
    h_frac = (uint16_t)(frac >> 13u);
    rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u) == 1u)) {
        h_frac = (uint16_t)(h_frac + 1u);
        if (h_frac == 0x0400u) {
            h_frac = 0u;
            h_exp = (uint16_t)(h_exp + 1u);
            if (h_exp >= 0x1Fu) {
                return MK_ERR_NON_FINITE;
            }
        }
    }
    *out = (uint16_t)(sign | (uint16_t)(h_exp << 10u) | h_frac);
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * MKKV v1 / v2 Codec
 * -------------------------------------------------------------------------- */

static const uint16_t MK_SCOPE_LAYERS_FULL_0_23[24] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
};
static const uint16_t MK_SCOPE_LAYERS_TOP_17_23[7]     = { 17, 18, 19, 20, 21, 22, 23 };
static const uint16_t MK_SCOPE_LAYERS_DONOR_22_23[2]   = { 22, 23 };
static const uint16_t MK_SCOPE_LAYERS_DONOR_23_ONLY[1] = { 23 };
static const uint16_t MK_SCOPE_LAYERS_FA_5_11_17_23[4] = { 5, 11, 17, 23 };
static const uint16_t MK_SCOPE_LAYERS_FA_PLUS_22[5]    = { 5, 11, 17, 22, 23 };
static const uint16_t MK_SCOPE_LAYERS_FA_PLUS_TOP17[9] = { 5, 11, 17, 18, 19, 20, 21, 22, 23 };
static const uint16_t MK_SCOPE_LAYERS_TOP_11_23[13]    = {
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
};

MK_API int mk_mkkv_is_global_layer(uint16_t layer_id) {
    return (layer_id == 5u || layer_id == 11u || layer_id == 17u || layer_id == 23u ||
            layer_id == 29u || layer_id == 35u || layer_id == 41u) ? 1 : 0;
}

MK_API mk_status_t mk_mkkv_scope_layers(
    mk_mkkv_scope_t scope, const uint16_t **out_layers, size_t *out_count) {
    if (out_layers == NULL || out_count == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    switch (scope) {
        case MK_SCOPE_FULL_0_23:
            *out_layers = MK_SCOPE_LAYERS_FULL_0_23;
            *out_count = 24u;
            return MK_OK;
        case MK_SCOPE_TOP_17_23:
            *out_layers = MK_SCOPE_LAYERS_TOP_17_23;
            *out_count = 7u;
            return MK_OK;
        case MK_SCOPE_DONOR_22_23:
            *out_layers = MK_SCOPE_LAYERS_DONOR_22_23;
            *out_count = 2u;
            return MK_OK;
        case MK_SCOPE_DONOR_23_ONLY:
            *out_layers = MK_SCOPE_LAYERS_DONOR_23_ONLY;
            *out_count = 1u;
            return MK_OK;
        case MK_SCOPE_FA_5_11_17_23:
            *out_layers = MK_SCOPE_LAYERS_FA_5_11_17_23;
            *out_count = 4u;
            return MK_OK;
        case MK_SCOPE_FA_PLUS_22:
            *out_layers = MK_SCOPE_LAYERS_FA_PLUS_22;
            *out_count = 5u;
            return MK_OK;
        case MK_SCOPE_FA_PLUS_TOP17:
            *out_layers = MK_SCOPE_LAYERS_FA_PLUS_TOP17;
            *out_count = 9u;
            return MK_OK;
        case MK_SCOPE_TOP_11_23:
            *out_layers = MK_SCOPE_LAYERS_TOP_11_23;
            *out_count = 13u;
            return MK_OK;
    }
    return MK_ERR_BAD_HEADER;
}

static uint16_t mk_mkkv_quant_group_size(mk_mkkv_quant_t q) {
    return (q == MK_MKKV_QUANT_BF16) ? 0u : MK_MKKV_GROUP_SIZE;
}

static mk_status_t mk_mkkv_quant_from_v1_u8(uint8_t v, mk_mkkv_quant_t *out) {
    if (v == 0u) { *out = MK_MKKV_QUANT_BF16; return MK_OK; }
    if (v == 1u) { *out = MK_MKKV_QUANT_INT8_G32; return MK_OK; }
    if (v == 2u) { *out = MK_MKKV_QUANT_INT4_G32; return MK_OK; }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_mkkv_quant_from_v2_u8(uint8_t v, mk_mkkv_quant_t *out) {
    if (v == 1u) { *out = MK_MKKV_QUANT_BF16; return MK_OK; }
    if (v == 2u) { *out = MK_MKKV_QUANT_INT8_G32; return MK_OK; }
    if (v == 3u) { *out = MK_MKKV_QUANT_INT4_G32; return MK_OK; }
    return MK_ERR_BAD_QUANT;
}

static uint8_t mk_mkkv_quant_to_v2_u8(mk_mkkv_quant_t q) {
    if (q == MK_MKKV_QUANT_BF16) { return 1u; }
    if (q == MK_MKKV_QUANT_INT8_G32) { return 2u; }
    return 3u;
}

static mk_status_t mk_mkkv_expected_layer_lens(
    mk_mkkv_quant_t quant, uint32_t n_tokens, uint16_t n_kv_heads, uint16_t head_dim,
    size_t *out_n_el, size_t *out_data_len, size_t *out_scales_len) {
    uint64_t n_el = 0u;
    uint64_t tmp = 0u;
    if (n_tokens == 0u || n_kv_heads == 0u || head_dim == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)n_tokens, (uint64_t)n_kv_heads, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)head_dim, &n_el) ||
        n_el > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    *out_n_el = (size_t)n_el;
    if (quant == MK_MKKV_QUANT_BF16) {
        uint64_t dlen = 0u;
        if (!mk_mul_u64(n_el, 2u, &dlen) || dlen > (uint64_t)MK_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        *out_data_len = (size_t)dlen;
        *out_scales_len = 0u;
        return MK_OK;
    }
    if ((head_dim % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        uint64_t slen = 0u;
        if (!mk_mul_u64(n_el / 32u, 2u, &slen) ||
            n_el > (uint64_t)MK_MAX_PAGE_BYTES ||
            slen > (uint64_t)MK_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        *out_data_len = (size_t)n_el;
        *out_scales_len = (size_t)slen;
        return MK_OK;
    }
    if (quant == MK_MKKV_QUANT_INT4_G32) {
        uint64_t slen = 0u;
        uint64_t dlen = n_el / 2u;
        if ((n_el % 2u) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        if (!mk_mul_u64(n_el / 32u, 2u, &slen) ||
            dlen > (uint64_t)MK_MAX_PAGE_BYTES ||
            slen > (uint64_t)MK_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        *out_data_len = (size_t)dlen;
        *out_scales_len = (size_t)slen;
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_mkkv_validate_finite_tensor(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant) {
    size_t i;
    if (quant == MK_MKKV_QUANT_BF16) {
        for (i = 0u; i < data_len; i += 2u) {
            uint16_t bits = mk_read_u16_le(data + i);
            if ((bits & 0x7F80u) == 0x7F80u) {
                return MK_ERR_NON_FINITE;
            }
        }
        return MK_OK;
    }
    for (i = 0u; i < scales_len; i += 2u) {
        uint16_t s_bits = mk_read_u16_le(scales_f16 + i);
        if ((s_bits & 0x7C00u) == 0x7C00u) {
            return MK_ERR_NON_FINITE;
        }
    }
    return MK_OK;
}

MK_API void mk_mkkv_page_free(mk_mkkv_page_t *page) {
    if (page == NULL) {
        return;
    }
    free(page->layers);
    memset(page, 0, sizeof(*page));
}

MK_API mk_status_t mk_mkkv_parse(
    const uint8_t *data, size_t len, int strict_bolt_geometry, mk_mkkv_page_t *out) {
    uint16_t version, group_size, n_kv_heads, n_layers, flags;
    uint8_t scope_byte, quant_byte;
    uint32_t n_tokens;
    mk_mkkv_scope_t scope;
    const uint16_t *exp_layers = NULL;
    size_t exp_count = 0u;
    mk_mkkv_quant_t page_quant = MK_MKKV_QUANT_BF16;
    mk_mkkv_layer_view_t *layers = NULL;
    size_t pos = MK_MKKV_HEADER_BYTES;
    uint64_t expanded_fp32_bytes = 0u;
    size_t i;
    mk_status_t st;

    if (data == NULL || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    if (len > MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < MK_MKKV_HEADER_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MKKV", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }

    version    = mk_read_u16_le(data + 4u);
    scope_byte = data[6u];
    quant_byte = data[7u];
    group_size = mk_read_u16_le(data + 8u);
    n_kv_heads = mk_read_u16_le(data + 10u);
    n_tokens   = mk_read_u32_le(data + 12u);
    n_layers   = mk_read_u16_le(data + 16u);
    flags      = mk_read_u16_le(data + 18u);

    if (flags != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (scope_byte > (uint8_t)MK_SCOPE_TOP_11_23) {
        return MK_ERR_BAD_HEADER;
    }
    scope = (mk_mkkv_scope_t)scope_byte;
    st = mk_mkkv_scope_layers(scope, &exp_layers, &exp_count);
    if (st != MK_OK) {
        return st;
    }
    if (n_tokens == 0u || n_kv_heads == 0u || (size_t)n_layers != exp_count) {
        return MK_ERR_BAD_HEADER;
    }
    if (strict_bolt_geometry && n_kv_heads != MK_BOLT_N_KV_HEADS) {
        return MK_ERR_BAD_HEADER;
    }

    if (version == MK_MKKV_VERSION_V1) {
        st = mk_mkkv_quant_from_v1_u8(quant_byte, &page_quant);
        if (st != MK_OK) {
            return st;
        }
        if (group_size != mk_mkkv_quant_group_size(page_quant)) {
            return MK_ERR_BAD_HEADER;
        }
    } else if (version == MK_MKKV_VERSION_V2) {
        if (quant_byte != MK_MKKV_QUANT_MIXED_V2) {
            return MK_ERR_BAD_QUANT;
        }
        if (group_size != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        return MK_ERR_UNSUPPORTED_VERSION;
    }

    layers = (mk_mkkv_layer_view_t *)calloc(exp_count, sizeof(mk_mkkv_layer_view_t));
    if (layers == NULL) {
        return MK_ERR_ALLOC;
    }

    for (i = 0u; i < exp_count; ++i) {
        size_t desc_bytes = (version == MK_MKKV_VERSION_V1)
                                ? MK_MKKV_V1_LAYER_DESC_BYTES
                                : MK_MKKV_V2_LAYER_DESC_BYTES;
        size_t desc_end = 0u;
        const uint8_t *d;
        uint16_t lid, head_dim;
        uint8_t is_global;
        mk_mkkv_quant_t lq;
        uint32_t k_len, v_len, ks_len, vs_len;
        size_t n_el = 0u, exp_dlen = 0u, exp_slen = 0u;
        size_t end_off = 0u;
        uint64_t layer_fp32 = 0u;

        if (!mk_add_size(pos, desc_bytes, &desc_end) || desc_end > len) {
            free(layers);
            return MK_ERR_TRUNCATED;
        }
        d = data + pos;
        pos = desc_end;

        lid = mk_read_u16_le(d + 0u);
        head_dim = mk_read_u16_le(d + 2u);
        if (lid != exp_layers[i]) {
            free(layers);
            return MK_ERR_BAD_HEADER;
        }

        if (version == MK_MKKV_VERSION_V1) {
            if (d[4u] > 1u) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            if (d[5u] != 0u) {
                free(layers);
                return MK_ERR_BAD_FLAGS;
            }
            is_global = d[4u];
            lq = page_quant;
            k_len  = mk_read_u32_le(d + 6u);
            v_len  = mk_read_u32_le(d + 10u);
            ks_len = mk_read_u32_le(d + 14u);
            vs_len = mk_read_u32_le(d + 18u);
        } else {
            uint8_t layer_gs;
            st = mk_mkkv_quant_from_v2_u8(d[4u], &lq);
            if (st != MK_OK) {
                free(layers);
                return st;
            }
            layer_gs = d[5u];
            if ((uint16_t)layer_gs != mk_mkkv_quant_group_size(lq)) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            if (d[6u] != 0u || d[7u] != 0u) {
                free(layers);
                return MK_ERR_BAD_FLAGS;
            }
            is_global = (uint8_t)mk_mkkv_is_global_layer(lid);
            k_len  = mk_read_u32_le(d + 8u);
            v_len  = mk_read_u32_le(d + 12u);
            ks_len = mk_read_u32_le(d + 16u);
            vs_len = mk_read_u32_le(d + 20u);
        }

        if ((int)is_global != mk_mkkv_is_global_layer(lid)) {
            free(layers);
            return MK_ERR_BAD_HEADER;
        }
        if (strict_bolt_geometry) {
            uint16_t exp_hd = is_global ? MK_BOLT_GLOBAL_HEAD_DIM : MK_BOLT_LOCAL_HEAD_DIM;
            if (head_dim != exp_hd) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
        }

        st = mk_mkkv_expected_layer_lens(lq, n_tokens, n_kv_heads, head_dim,
                                         &n_el, &exp_dlen, &exp_slen);
        if (st != MK_OK) {
            free(layers);
            return st;
        }
        if ((size_t)k_len != exp_dlen || (size_t)v_len != exp_dlen ||
            (size_t)ks_len != exp_slen || (size_t)vs_len != exp_slen) {
            free(layers);
            return MK_ERR_BAD_HEADER;
        }

        /* Decompression-bomb guard: cap expanded FP32 K+V <= 4 * MK_MAX_PAGE_BYTES (1 GiB). */
        if (!mk_mul_u64((uint64_t)n_el, 8u, &layer_fp32) ||
            !mk_add_u64(expanded_fp32_bytes, layer_fp32, &expanded_fp32_bytes) ||
            expanded_fp32_bytes > (uint64_t)MK_MAX_PAGE_BYTES * 4u) {
            free(layers);
            return MK_ERR_SIZE_LIMIT;
        }

        layers[i].layer_id = lid;
        layers[i].head_dim = head_dim;
        layers[i].is_global = is_global;
        layers[i].quant = lq;

        if (!mk_add_size(pos, exp_dlen, &end_off) || end_off > len) {
            free(layers);
            return MK_ERR_TRUNCATED;
        }
        layers[i].k_data = data + pos;
        layers[i].k_data_len = exp_dlen;
        pos = end_off;

        if (!mk_add_size(pos, exp_dlen, &end_off) || end_off > len) {
            free(layers);
            return MK_ERR_TRUNCATED;
        }
        layers[i].v_data = data + pos;
        layers[i].v_data_len = exp_dlen;
        pos = end_off;

        if (!mk_add_size(pos, exp_slen, &end_off) || end_off > len) {
            free(layers);
            return MK_ERR_TRUNCATED;
        }
        layers[i].k_scales_f16 = (exp_slen > 0u) ? (data + pos) : NULL;
        layers[i].k_scales_len = exp_slen;
        pos = end_off;

        if (!mk_add_size(pos, exp_slen, &end_off) || end_off > len) {
            free(layers);
            return MK_ERR_TRUNCATED;
        }
        layers[i].v_scales_f16 = (exp_slen > 0u) ? (data + pos) : NULL;
        layers[i].v_scales_len = exp_slen;
        pos = end_off;

        st = mk_mkkv_validate_finite_tensor(layers[i].k_data, layers[i].k_data_len,
                                            layers[i].k_scales_f16, layers[i].k_scales_len, lq);
        if (st != MK_OK) {
            free(layers);
            return st;
        }
        st = mk_mkkv_validate_finite_tensor(layers[i].v_data, layers[i].v_data_len,
                                            layers[i].v_scales_f16, layers[i].v_scales_len, lq);
        if (st != MK_OK) {
            free(layers);
            return st;
        }
    }

    if (pos != len) {
        free(layers);
        return MK_ERR_TRAILING_BYTES;
    }

    out->version = version;
    out->scope = scope;
    out->page_quant = page_quant;
    out->group_size = group_size;
    out->n_kv_heads = n_kv_heads;
    out->n_tokens = n_tokens;
    out->n_layers = n_layers;
    out->is_mixed_v2 = (version == MK_MKKV_VERSION_V2) ? 1u : 0u;
    out->layers = layers;
    return MK_OK;
}

MK_API mk_status_t mk_mkkv_dequantize_tensor(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elements, float *out_f32) {
    size_t i;

    if (out_f32 == NULL || (data == NULL && data_len > 0u) ||
        (scales_f16 == NULL && scales_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }

    if (quant == MK_MKKV_QUANT_BF16) {
        size_t exp_bytes = 0u;
        if (n_elements > SIZE_MAX / 2u) {
            return MK_ERR_OVERFLOW;
        }
        exp_bytes = n_elements * 2u;
        if (data_len != exp_bytes || scales_len != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = mk_read_u16_le(data + i * 2u);
            mk_status_t st = mk_bf16_to_f32_finite(bits, &out_f32[i]);
            if (st != MK_OK) {
                return st;
            }
        }
        return MK_OK;
    }

    if ((n_elements % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    {
        size_t n_groups = n_elements / 32u;
        size_t exp_scales = n_groups * 2u;
        size_t g;

        if (quant == MK_MKKV_QUANT_INT8_G32) {
            if (data_len != n_elements || scales_len != exp_scales) {
                return MK_ERR_BAD_HEADER;
            }
            for (g = 0u; g < n_groups; ++g) {
                float scale = 0.0f;
                mk_status_t st = mk_f16_to_f32_finite(
                    mk_read_u16_le(scales_f16 + g * 2u), &scale);
                size_t j;
                if (st != MK_OK) {
                    return st;
                }
                for (j = 0u; j < 32u; ++j) {
                    int8_t q = (int8_t)data[g * 32u + j];
                    float v = (float)q * scale;
                    if (!isfinite(v)) {
                        return MK_ERR_NON_FINITE;
                    }
                    out_f32[g * 32u + j] = v;
                }
            }
            return MK_OK;
        }

        if (quant == MK_MKKV_QUANT_INT4_G32) {
            if (data_len != n_elements / 2u || scales_len != exp_scales) {
                return MK_ERR_BAD_HEADER;
            }
            for (g = 0u; g < n_groups; ++g) {
                float scale = 0.0f;
                mk_status_t st = mk_f16_to_f32_finite(
                    mk_read_u16_le(scales_f16 + g * 2u), &scale);
                size_t b;
                if (st != MK_OK) {
                    return st;
                }
                for (b = 0u; b < 16u; ++b) {
                    uint8_t packed = data[g * 16u + b];
                    /* UB-free two's-complement 4-bit sign extension into [-8, 7]. */
                    int lo = (int)(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0);
                    int hi = (int)(packed >> 4u)   - (((packed & 0x80u) != 0u) ? 16 : 0);
                    float v0 = (float)lo * scale;
                    float v1 = (float)hi * scale;
                    if (!isfinite(v0) || !isfinite(v1)) {
                        return MK_ERR_NON_FINITE;
                    }
                    out_f32[g * 32u + b * 2u]      = v0;
                    out_f32[g * 32u + b * 2u + 1u] = v1;
                }
            }
            return MK_OK;
        }
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_mkkv_dequantize_layer(
    const mk_mkkv_page_t *page, size_t layer_idx,
    float *out_k, float *out_v, size_t out_elems) {
    const mk_mkkv_layer_view_t *lv;
    uint64_t n_el = 0u, tmp = 0u;
    mk_status_t st;

    if (page == NULL || page->layers == NULL || layer_idx >= (size_t)page->n_layers ||
        out_k == NULL || out_v == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    lv = &page->layers[layer_idx];
    if (!mk_mul_u64((uint64_t)page->n_tokens, (uint64_t)page->n_kv_heads, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)lv->head_dim, &n_el) ||
        n_el > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    if (out_elems < (size_t)n_el) {
        return MK_ERR_BUFFER_TOO_SMALL;
    }
    st = mk_mkkv_dequantize_tensor(lv->k_data, lv->k_data_len,
                                   lv->k_scales_f16, lv->k_scales_len,
                                   lv->quant, (size_t)n_el, out_k);
    if (st != MK_OK) {
        return st;
    }
    return mk_mkkv_dequantize_tensor(lv->v_data, lv->v_data_len,
                                     lv->v_scales_f16, lv->v_scales_len,
                                     lv->quant, (size_t)n_el, out_v);
}

MK_API mk_status_t mk_mkkv_quantize_tensor(
    const float *values, size_t n_elements, mk_mkkv_quant_t quant,
    uint8_t **out_data, size_t *out_data_len,
    uint8_t **out_scales, size_t *out_scales_len) {
    if (values == NULL || out_data == NULL || out_data_len == NULL ||
        out_scales == NULL || out_scales_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    *out_data = NULL;
    *out_data_len = 0u;
    *out_scales = NULL;
    *out_scales_len = 0u;

    if (quant == MK_MKKV_QUANT_BF16) {
        size_t dlen;
        uint8_t *buf;
        size_t i;
        if (n_elements > MK_MAX_PAGE_BYTES / 2u) {
            return MK_ERR_SIZE_LIMIT;
        }
        dlen = n_elements * 2u;
        buf = (uint8_t *)malloc(dlen > 0u ? dlen : 1u);
        if (buf == NULL) {
            return MK_ERR_ALLOC;
        }
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = 0u;
            mk_status_t st = mk_f32_to_bf16_finite(values[i], &bits);
            if (st != MK_OK) {
                free(buf);
                return st;
            }
            mk_write_u16_le(buf + i * 2u, bits);
        }
        *out_data = buf;
        *out_data_len = dlen;
        return MK_OK;
    }

    if (quant != MK_MKKV_QUANT_INT8_G32 && quant != MK_MKKV_QUANT_INT4_G32) {
        return MK_ERR_BAD_QUANT;
    }
    if ((n_elements % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    {
        size_t n_groups = n_elements / 32u;
        size_t dlen = (quant == MK_MKKV_QUANT_INT8_G32) ? n_elements : (n_elements / 2u);
        size_t slen = n_groups * 2u;
        uint8_t *dbuf;
        uint8_t *sbuf;
        float qmax = (quant == MK_MKKV_QUANT_INT8_G32) ? 127.0f : 7.0f;
        size_t g;

        if (dlen > MK_MAX_PAGE_BYTES || slen > MK_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        dbuf = (uint8_t *)malloc(dlen > 0u ? dlen : 1u);
        sbuf = (uint8_t *)malloc(slen > 0u ? slen : 1u);
        if (dbuf == NULL || sbuf == NULL) {
            free(dbuf);
            free(sbuf);
            return MK_ERR_ALLOC;
        }
        for (g = 0u; g < n_groups; ++g) {
            const float *grp = values + g * 32u;
            float amax = 0.0f;
            float raw_scale, s_eff_raw, s_eff;
            uint16_t s_bits = 0u;
            mk_status_t st;
            size_t j;

            for (j = 0u; j < 32u; ++j) {
                float ax;
                if (!isfinite(grp[j])) {
                    free(dbuf);
                    free(sbuf);
                    return MK_ERR_NON_FINITE;
                }
                ax = fabsf(grp[j]);
                if (ax > amax) {
                    amax = ax;
                }
            }
            raw_scale = (amax > 0.0f) ? (amax / qmax) : 1.0f;
            st = mk_f32_to_f16_finite(raw_scale, &s_bits);
            if (st != MK_OK) {
                free(dbuf);
                free(sbuf);
                return st;
            }
            st = mk_f16_to_f32_finite(s_bits, &s_eff_raw);
            if (st != MK_OK) {
                free(dbuf);
                free(sbuf);
                return st;
            }
            mk_write_u16_le(sbuf + g * 2u, s_bits);
            s_eff = (s_eff_raw > 0.0f) ? s_eff_raw : 1.0f;

            if (quant == MK_MKKV_QUANT_INT8_G32) {
                for (j = 0u; j < 32u; ++j) {
                    float r = mk_round_ties_even_f32(grp[j] / s_eff);
                    int qi;
                    if (r < -127.0f) { r = -127.0f; }
                    if (r >  127.0f) { r =  127.0f; }
                    qi = (int)r;
                    dbuf[g * 32u + j] = (uint8_t)(int8_t)qi;
                }
            } else {
                for (j = 0u; j < 16u; ++j) {
                    float r0 = mk_round_ties_even_f32(grp[j * 2u] / s_eff);
                    float r1 = mk_round_ties_even_f32(grp[j * 2u + 1u] / s_eff);
                    int q0, q1;
                    if (r0 < -8.0f) { r0 = -8.0f; }
                    if (r0 >  7.0f) { r0 =  7.0f; }
                    if (r1 < -8.0f) { r1 = -8.0f; }
                    if (r1 >  7.0f) { r1 =  7.0f; }
                    q0 = (int)r0;
                    q1 = (int)r1;
                    dbuf[g * 16u + j] = (uint8_t)((((unsigned int)q0) & 0x0Fu) |
                                                  ((((unsigned int)q1) & 0x0Fu) << 4u));
                }
            }
        }
        *out_data = dbuf;
        *out_data_len = dlen;
        *out_scales = sbuf;
        *out_scales_len = slen;
        return MK_OK;
    }
}

static mk_status_t mk_mkkv_encode_impl(
    uint16_t version, mk_mkkv_scope_t scope, mk_mkkv_quant_t page_quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len) {
    const uint16_t *exp_layers = NULL;
    size_t exp_count = 0u;
    mk_buf_t out;
    size_t i;
    mk_status_t st;

    if (layers == NULL || out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    *out_bytes = NULL;
    *out_len = 0u;

    st = mk_mkkv_scope_layers(scope, &exp_layers, &exp_count);
    if (st != MK_OK) {
        return st;
    }
    if (n_tokens == 0u || n_kv_heads == 0u || n_layers != exp_count) {
        return MK_ERR_BAD_HEADER;
    }
    if (strict_bolt_geometry && n_kv_heads != MK_BOLT_N_KV_HEADS) {
        return MK_ERR_BAD_HEADER;
    }

    memset(&out, 0, sizeof(out));
    st = mk_buf_push_bytes(&out, "MKKV", 4u);
    if (st == MK_OK) st = mk_buf_push_u16(&out, version);
    if (st == MK_OK) st = mk_buf_push_u8(&out, (uint8_t)scope);
    if (st == MK_OK) st = mk_buf_push_u8(&out, (version == MK_MKKV_VERSION_V1)
                                                   ? (uint8_t)page_quant
                                                   : MK_MKKV_QUANT_MIXED_V2);
    if (st == MK_OK) st = mk_buf_push_u16(&out, (version == MK_MKKV_VERSION_V1)
                                                    ? mk_mkkv_quant_group_size(page_quant)
                                                    : 0u);
    if (st == MK_OK) st = mk_buf_push_u16(&out, n_kv_heads);
    if (st == MK_OK) st = mk_buf_push_u32(&out, n_tokens);
    if (st == MK_OK) st = mk_buf_push_u16(&out, (uint16_t)n_layers);
    if (st == MK_OK) st = mk_buf_push_u16(&out, 0u);
    if (st != MK_OK) {
        free(out.data);
        return st;
    }

    for (i = 0u; i < n_layers; ++i) {
        const mk_mkkv_layer_input_t *li = &layers[i];
        mk_mkkv_quant_t lq = (version == MK_MKKV_VERSION_V1) ? page_quant : li->quant;
        size_t n_el = 0u, exp_dlen = 0u, exp_slen = 0u;
        uint8_t *kd = NULL, *vd = NULL, *ks = NULL, *vs = NULL;
        size_t kd_len = 0u, vd_len = 0u, ks_len = 0u, vs_len = 0u;

        if (li->layer_id != exp_layers[i] ||
            (int)li->is_global != mk_mkkv_is_global_layer(li->layer_id) ||
            li->k_f32 == NULL || li->v_f32 == NULL) {
            free(out.data);
            return MK_ERR_BAD_HEADER;
        }
        if (version == MK_MKKV_VERSION_V1 && li->quant != page_quant) {
            free(out.data);
            return MK_ERR_BAD_QUANT;
        }
        if (strict_bolt_geometry) {
            uint16_t exp_hd = li->is_global ? MK_BOLT_GLOBAL_HEAD_DIM : MK_BOLT_LOCAL_HEAD_DIM;
            if (li->head_dim != exp_hd) {
                free(out.data);
                return MK_ERR_BAD_HEADER;
            }
        }
        st = mk_mkkv_expected_layer_lens(lq, n_tokens, n_kv_heads, li->head_dim,
                                         &n_el, &exp_dlen, &exp_slen);
        if (st != MK_OK) {
            free(out.data);
            return st;
        }
        st = mk_mkkv_quantize_tensor(li->k_f32, n_el, lq, &kd, &kd_len, &ks, &ks_len);
        if (st == MK_OK) {
            st = mk_mkkv_quantize_tensor(li->v_f32, n_el, lq, &vd, &vd_len, &vs, &vs_len);
        }
        if (st == MK_OK) {
            st = mk_buf_push_u16(&out, li->layer_id);
        }
        if (st == MK_OK) st = mk_buf_push_u16(&out, li->head_dim);
        if (version == MK_MKKV_VERSION_V1) {
            if (st == MK_OK) st = mk_buf_push_u8(&out, li->is_global ? 1u : 0u);
            if (st == MK_OK) st = mk_buf_push_u8(&out, 0u);
        } else {
            if (st == MK_OK) st = mk_buf_push_u8(&out, mk_mkkv_quant_to_v2_u8(lq));
            if (st == MK_OK) st = mk_buf_push_u8(&out, (uint8_t)mk_mkkv_quant_group_size(lq));
            if (st == MK_OK) st = mk_buf_push_u8(&out, 0u);
            if (st == MK_OK) st = mk_buf_push_u8(&out, 0u);
        }
        if (st == MK_OK) st = mk_buf_push_u32(&out, (uint32_t)kd_len);
        if (st == MK_OK) st = mk_buf_push_u32(&out, (uint32_t)vd_len);
        if (st == MK_OK) st = mk_buf_push_u32(&out, (uint32_t)ks_len);
        if (st == MK_OK) st = mk_buf_push_u32(&out, (uint32_t)vs_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, kd, kd_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, vd, vd_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, ks, ks_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, vs, vs_len);

        free(kd);
        free(vd);
        free(ks);
        free(vs);
        if (st != MK_OK) {
            free(out.data);
            return st;
        }
    }

    *out_bytes = out.data;
    *out_len = out.len;
    return MK_OK;
}

MK_API mk_status_t mk_mkkv_encode_v1(
    mk_mkkv_scope_t scope, mk_mkkv_quant_t quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len) {
    return mk_mkkv_encode_impl(MK_MKKV_VERSION_V1, scope, quant, n_tokens, n_kv_heads,
                               layers, n_layers, strict_bolt_geometry, out_bytes, out_len);
}

MK_API mk_status_t mk_mkkv_encode_v2(
    mk_mkkv_scope_t scope,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len) {
    return mk_mkkv_encode_impl(MK_MKKV_VERSION_V2, scope, MK_MKKV_QUANT_BF16, n_tokens, n_kv_heads,
                               layers, n_layers, strict_bolt_geometry, out_bytes, out_len);
}

/* ----------------------------------------------------------------------------
 * Shared Hybrid Envelope, Recurrent-State Codec, & Hybrid KV Helpers
 * -------------------------------------------------------------------------- */

static uint16_t mk_hybrid_quant_version(mk_hybrid_recurrent_quant_t q) {
    return (q == MK_RECURRENT_FP32) ? MK_HYBRID_VERSION_V1 : MK_HYBRID_VERSION_V2;
}

static uint16_t mk_hybrid_quant_flags(mk_hybrid_recurrent_quant_t q) {
    if (q == MK_RECURRENT_INT8_G32) {
        return MK_HYBRID_FLAG_RECURRENT_INT8_G32;
    }
    if (q == MK_RECURRENT_BF16) {
        return MK_HYBRID_FLAG_RECURRENT_BF16;
    }
    return 0u;
}

static mk_status_t mk_hybrid_resolve_quant(
    uint16_t version, uint16_t flags, mk_hybrid_recurrent_quant_t *out) {
    if ((flags & MK_HYBRID_FLAG_ENABLE_THINKING) != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (version == MK_HYBRID_VERSION_V1) {
        if (flags != 0u) {
            return MK_ERR_BAD_FLAGS;
        }
        *out = MK_RECURRENT_FP32;
        return MK_OK;
    }
    if (version == MK_HYBRID_VERSION_V2) {
        uint16_t known = (uint16_t)(MK_HYBRID_FLAG_ENABLE_THINKING | MK_HYBRID_FLAG_RECURRENT_MASK);
        uint16_t qbits;
        if ((flags & (uint16_t)(~known)) != 0u) {
            return MK_ERR_BAD_FLAGS;
        }
        qbits = (uint16_t)(flags & MK_HYBRID_FLAG_RECURRENT_MASK);
        if (qbits == MK_HYBRID_FLAG_RECURRENT_INT8_G32) {
            *out = MK_RECURRENT_INT8_G32;
            return MK_OK;
        }
        if (qbits == MK_HYBRID_FLAG_RECURRENT_BF16) {
            *out = MK_RECURRENT_BF16;
            return MK_OK;
        }
        return MK_ERR_BAD_QUANT;
    }
    return MK_ERR_UNSUPPORTED_VERSION;
}

MK_API mk_status_t mk_hybrid_envelope_decode(
    const uint8_t *data, size_t len, mk_hybrid_envelope_t *out) {
    mk_status_t st;
    uint64_t total = 0u;

    if (data == NULL || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    if (len > MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < MK_HYBRID_ENVELOPE_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MHSP", 4u) != 0 && memcmp(data, "CHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    memcpy(out->magic, data, 4u);
    out->version       = mk_read_u16_le(data + 4u);
    out->flags         = mk_read_u16_le(data + 6u);
    out->header_bytes  = mk_read_u32_le(data + 8u);
    out->payload_bytes = mk_read_u32_le(data + 12u);
    out->n_pos         = mk_read_u32_le(data + 16u);
    out->tmax          = mk_read_u32_le(data + 20u);
    memcpy(out->model_fingerprint,     data + 24u,  MK_FINGERPRINT_BYTES);
    memcpy(out->tokenizer_fingerprint, data + 56u,  MK_FINGERPRINT_BYTES);
    memcpy(out->adapter_fingerprint,   data + 88u,  MK_FINGERPRINT_BYTES);
    memcpy(out->prefix_token_sha256,   data + 120u, MK_FINGERPRINT_BYTES);

    st = mk_hybrid_resolve_quant(out->version, out->flags, &out->recurrent_quant);
    if (st != MK_OK) {
        return st;
    }
    if ((size_t)out->header_bytes < MK_HYBRID_ENVELOPE_BYTES) {
        return MK_ERR_BAD_HEADER;
    }
    if (out->n_pos == 0u || out->tmax == 0u || out->n_pos > out->tmax) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_add_u64((uint64_t)out->header_bytes, (uint64_t)out->payload_bytes, &total)) {
        return MK_ERR_OVERFLOW;
    }
    if (total > (uint64_t)MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (total != (uint64_t)len) {
        return (total > (uint64_t)len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    return MK_OK;
}

static mk_status_t mk_hybrid_envelope_encode_into(
    const mk_hybrid_envelope_t *env, mk_buf_t *out) {
    mk_status_t st;
    st = mk_buf_push_bytes(out, env->magic, 4u);
    if (st == MK_OK) st = mk_buf_push_u16(out, env->version);
    if (st == MK_OK) st = mk_buf_push_u16(out, env->flags);
    if (st == MK_OK) st = mk_buf_push_u32(out, env->header_bytes);
    if (st == MK_OK) st = mk_buf_push_u32(out, env->payload_bytes);
    if (st == MK_OK) st = mk_buf_push_u32(out, env->n_pos);
    if (st == MK_OK) st = mk_buf_push_u32(out, env->tmax);
    if (st == MK_OK) st = mk_buf_push_bytes(out, env->model_fingerprint, MK_FINGERPRINT_BYTES);
    if (st == MK_OK) st = mk_buf_push_bytes(out, env->tokenizer_fingerprint, MK_FINGERPRINT_BYTES);
    if (st == MK_OK) st = mk_buf_push_bytes(out, env->adapter_fingerprint, MK_FINGERPRINT_BYTES);
    if (st == MK_OK) st = mk_buf_push_bytes(out, env->prefix_token_sha256, MK_FINGERPRINT_BYTES);
    return st;
}

MK_API mk_status_t mk_hybrid_envelope_verify_fingerprints(
    const mk_hybrid_envelope_t *env,
    const uint8_t *expected_model,
    const uint8_t *expected_tokenizer,
    const uint8_t *expected_adapter) {
    if (env == NULL || expected_model == NULL || expected_tokenizer == NULL) {
        return MK_ERR_SECURITY;
    }
    if (!mk_ct_eq(env->model_fingerprint, expected_model, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    if (!mk_ct_eq(env->tokenizer_fingerprint, expected_tokenizer, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    if (expected_adapter != NULL &&
        !mk_ct_eq(env->adapter_fingerprint, expected_adapter, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    return MK_OK;
}

MK_API mk_status_t mk_hybrid_recurrent_encoded_len(
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, size_t *out_bytes) {
    uint64_t n = (uint64_t)n_elements;
    if (out_bytes == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (quant == MK_RECURRENT_FP32) {
        uint64_t f[2];
        f[0] = n;
        f[1] = 4u;
        return mk_checked_byte_len(f, 2u, MK_MAX_PAGE_BYTES, out_bytes);
    }
    if (quant == MK_RECURRENT_BF16) {
        uint64_t f[2];
        f[0] = n;
        f[1] = 2u;
        return mk_checked_byte_len(f, 2u, MK_MAX_PAGE_BYTES, out_bytes);
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        uint64_t n_groups = (n == 0u) ? 0u : ((n - 1u) / MK_HYBRID_GROUP_SIZE + 1u);
        uint64_t scale_bytes = 0u, total = 0u;
        if (!mk_mul_u64(n_groups, 2u, &scale_bytes) ||
            !mk_add_u64(scale_bytes, n, &total)) {
            return MK_ERR_OVERFLOW;
        }
        if (total > (uint64_t)MK_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        *out_bytes = (size_t)total;
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_hybrid_recurrent_decode(
    const uint8_t *data, size_t data_len,
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, float *out_f32) {
    size_t exp_len = 0u;
    mk_status_t st;
    size_t i;

    if ((data == NULL && data_len > 0u) || (out_f32 == NULL && n_elements > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_recurrent_encoded_len(n_elements, quant, &exp_len);
    if (st != MK_OK) {
        return st;
    }
    if (data_len != exp_len) {
        return (data_len < exp_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }

    if (quant == MK_RECURRENT_FP32) {
        for (i = 0u; i < n_elements; ++i) {
            float v = mk_read_f32_le(data + i * 4u);
            if (!isfinite(v)) {
                return MK_ERR_NON_FINITE;
            }
            out_f32[i] = v;
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_BF16) {
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = mk_read_u16_le(data + i * 2u);
            st = mk_bf16_to_f32_finite(bits, &out_f32[i]);
            if (st != MK_OK) {
                return st;
            }
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        size_t cursor = 0u;
        size_t out_pos = 0u;
        size_t remaining = n_elements;
        while (remaining > 0u) {
            size_t group_len = (remaining < MK_HYBRID_GROUP_SIZE) ? remaining : MK_HYBRID_GROUP_SIZE;
            uint16_t s_bits = mk_read_u16_le(data + cursor);
            float scale = 0.0f;
            size_t j;
            cursor += 2u;
            if ((s_bits & 0x8000u) != 0u) {
                return MK_ERR_BAD_QUANT;
            }
            st = mk_f16_to_f32_finite(s_bits, &scale);
            if (st != MK_OK) {
                return st;
            }
            for (j = 0u; j < group_len; ++j) {
                int8_t q = (int8_t)data[cursor + j];
                float v;
                if (q == INT8_MIN) {
                    return MK_ERR_BAD_QUANT;
                }
                if (s_bits == 0u && q != 0) {
                    return MK_ERR_BAD_QUANT;
                }
                v = (float)q * scale;
                if (!isfinite(v)) {
                    return MK_ERR_NON_FINITE;
                }
                out_f32[out_pos + j] = v;
            }
            cursor += group_len;
            out_pos += group_len;
            remaining -= group_len;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_buf_push_recurrent(
    mk_buf_t *out, const float *values, size_t n_elements, mk_hybrid_recurrent_quant_t quant) {
    size_t exp_len = 0u;
    mk_status_t st;

    if (values == NULL && n_elements > 0u) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_recurrent_encoded_len(n_elements, quant, &exp_len);
    if (st != MK_OK) {
        return st;
    }
    if (quant == MK_RECURRENT_FP32) {
        return mk_buf_push_f32_slice(out, values, n_elements);
    }
    st = mk_buf_reserve(out, exp_len);
    if (st != MK_OK) {
        return st;
    }
    if (quant == MK_RECURRENT_BF16) {
        size_t i;
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = 0u;
            st = mk_f32_to_bf16_finite(values[i], &bits);
            if (st != MK_OK) {
                return st;
            }
            mk_write_u16_le(out->data + out->len, bits);
            out->len += 2u;
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        size_t pos = 0u;
        while (pos < n_elements) {
            size_t group_len = ((n_elements - pos) < MK_HYBRID_GROUP_SIZE)
                                   ? (n_elements - pos)
                                   : MK_HYBRID_GROUP_SIZE;
            const float *chunk = values + pos;
            uint8_t q_buf[MK_HYBRID_GROUP_SIZE];
            float amax = 0.0f;
            float raw_scale, s_eff = 0.0f;
            uint16_t s_bits = 0u;
            int any_nonzero = 0;
            size_t j;

            for (j = 0u; j < group_len; ++j) {
                float ax;
                if (!isfinite(chunk[j])) {
                    return MK_ERR_NON_FINITE;
                }
                ax = fabsf(chunk[j]);
                if (ax > amax) {
                    amax = ax;
                }
            }
            if (amax == 0.0f) {
                mk_write_u16_le(out->data + out->len, 0u);
                out->len += 2u;
                memset(out->data + out->len, 0, group_len);
                out->len += group_len;
                pos += group_len;
                continue;
            }
            raw_scale = amax / 127.0f;
            st = mk_f32_to_f16_finite(raw_scale, &s_bits);
            if (st != MK_OK) {
                return st;
            }
            st = mk_f16_to_f32_finite(s_bits, &s_eff);
            if (st != MK_OK) {
                return st;
            }
            if (s_eff == 0.0f) {
                /* Clamp underflowing scale to smallest positive FP16 subnormal (2^-24). */
                s_bits = 0x0001u;
                s_eff = mk_f16_to_f32(s_bits);
            }
            for (j = 0u; j < group_len; ++j) {
                float r = mk_round_ties_even_f32(chunk[j] / s_eff);
                int qi;
                if (r < -127.0f) { r = -127.0f; }
                if (r >  127.0f) { r =  127.0f; }
                qi = (int)r;
                if (qi != 0) {
                    any_nonzero = 1;
                }
                q_buf[j] = (uint8_t)(int8_t)qi;
            }
            if (!any_nonzero) {
                mk_write_u16_le(out->data + out->len, 0u);
                out->len += 2u;
                memset(out->data + out->len, 0, group_len);
                out->len += group_len;
            } else {
                mk_write_u16_le(out->data + out->len, s_bits);
                out->len += 2u;
                memcpy(out->data + out->len, q_buf, group_len);
                out->len += group_len;
            }
            pos += group_len;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_hybrid_recurrent_encode(
    const float *values, size_t n_elements, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len) {
    mk_buf_t b;
    mk_status_t st;
    if (out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    *out_bytes = NULL;
    *out_len = 0u;
    memset(&b, 0, sizeof(b));
    st = mk_buf_push_recurrent(&b, values, n_elements, quant);
    if (st != MK_OK) {
        free(b.data);
        return st;
    }
    *out_bytes = b.data;
    *out_len = b.len;
    return MK_OK;
}

static mk_status_t mk_hybrid_kv_head_bytes(uint8_t kv_type, uint32_t head_dim, size_t *out) {
    uint64_t f[2];
    if (head_dim == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (kv_type == MK_HYBRID_KV_F16) {
        f[0] = (uint64_t)head_dim;
        f[1] = 2u;
        return mk_checked_byte_len(f, 2u, MK_MAX_PAGE_BYTES, out);
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        if ((head_dim % 32u) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        f[0] = (uint64_t)(head_dim / 32u);
        f[1] = 34u;
        return mk_checked_byte_len(f, 2u, MK_MAX_PAGE_BYTES, out);
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_hybrid_kv_tensor_bytes(
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim, size_t *out) {
    size_t hb = 0u;
    uint64_t f[3];
    mk_status_t st = mk_hybrid_kv_head_bytes(kv_type, head_dim, &hb);
    if (st != MK_OK) {
        return st;
    }
    f[0] = (uint64_t)n_pos;
    f[1] = (uint64_t)n_kv_heads;
    f[2] = (uint64_t)hb;
    return mk_checked_byte_len(f, 3u, MK_MAX_PAGE_BYTES, out);
}

MK_API mk_status_t mk_hybrid_kv_validate_finite(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim) {
    size_t exp_bytes = 0u;
    mk_status_t st;
    size_t i;

    if (data == NULL && data_len > 0u) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_kv_tensor_bytes(kv_type, n_pos, n_kv_heads, head_dim, &exp_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (data_len != exp_bytes) {
        return MK_ERR_BAD_HEADER;
    }
    if (kv_type == MK_HYBRID_KV_F16) {
        for (i = 0u; i < data_len; i += 2u) {
            uint16_t bits = mk_read_u16_le(data + i);
            if ((bits & 0x7C00u) == 0x7C00u) {
                return MK_ERR_NON_FINITE;
            }
        }
        return MK_OK;
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        for (i = 0u; i < data_len; i += 34u) {
            float scale = 0.0f;
            size_t j;
            st = mk_f16_to_f32_finite(mk_read_u16_le(data + i), &scale);
            if (st != MK_OK) {
                return st;
            }
            for (j = 0u; j < 32u; ++j) {
                int8_t q = (int8_t)data[i + 2u + j];
                if (!isfinite((float)q * scale)) {
                    return MK_ERR_NON_FINITE;
                }
            }
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_hybrid_kv_dequantize(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim,
    float *out_f32, size_t out_elems) {
    size_t exp_bytes = 0u;
    uint64_t n_el = 0u, tmp = 0u;
    mk_status_t st;
    size_t i;

    if ((data == NULL && data_len > 0u) || out_f32 == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_kv_tensor_bytes(kv_type, n_pos, n_kv_heads, head_dim, &exp_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (data_len != exp_bytes) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)n_pos, (uint64_t)n_kv_heads, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)head_dim, &n_el) ||
        n_el > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    if (out_elems < (size_t)n_el) {
        return MK_ERR_BUFFER_TOO_SMALL;
    }

    if (kv_type == MK_HYBRID_KV_F16) {
        for (i = 0u; i < (size_t)n_el; ++i) {
            st = mk_f16_to_f32_finite(mk_read_u16_le(data + i * 2u), &out_f32[i]);
            if (st != MK_OK) {
                return st;
            }
        }
        return MK_OK;
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        size_t n_blocks = (size_t)n_el / 32u;
        for (i = 0u; i < n_blocks; ++i) {
            float scale = 0.0f;
            size_t j;
            st = mk_f16_to_f32_finite(mk_read_u16_le(data + i * 34u), &scale);
            if (st != MK_OK) {
                return st;
            }
            for (j = 0u; j < 32u; ++j) {
                int8_t q = (int8_t)data[i * 34u + 2u + j];
                float v = (float)q * scale;
                if (!isfinite(v)) {
                    return MK_ERR_NON_FINITE;
                }
                out_f32[i * 32u + j] = v;
            }
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

/* ----------------------------------------------------------------------------
 * MHSP v1 / v2 (Qwen4) Codec
 * -------------------------------------------------------------------------- */

static mk_status_t mk_mhsp_geometry(
    const mk_mhsp_header_t *h, uint32_t n_pos,
    size_t *out_kv_bytes, size_t *out_ring_el,
    size_t *out_conv_el, size_t *out_state_el,
    size_t *out_ple_el, size_t *out_nextn_el) {
    uint64_t gdn_keys = 0u, gdn_vals = 0u, gdn_c = 0u;
    uint64_t f4[4];
    mk_status_t st;

    if (h->enable_thinking != 0u || h->reserved != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (h->has_mtp > 1u || h->hidden == 0u || h->head_dim == 0u ||
        h->n_kv_heads == 0u || h->vocab == 0u || h->gdn_dconv == 0u || h->ple_conv_k == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->kv_type != MK_HYBRID_KV_F16 && h->kv_type != MK_HYBRID_KV_Q8_0) {
        return MK_ERR_BAD_QUANT;
    }
    st = mk_hybrid_kv_tensor_bytes(h->kv_type, n_pos, h->n_kv_heads, h->head_dim, out_kv_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (!mk_mul_u64((uint64_t)h->gdn_nk, (uint64_t)h->gdn_dk, &gdn_keys) ||
        !mk_mul_u64(gdn_keys, 2u, &gdn_keys) ||
        !mk_mul_u64((uint64_t)h->gdn_nv, (uint64_t)h->gdn_dv, &gdn_vals) ||
        !mk_add_u64(gdn_keys, gdn_vals, &gdn_c)) {
        return MK_ERR_OVERFLOW;
    }
    f4[0] = (uint64_t)(h->gdn_dconv - 1u);
    f4[1] = gdn_c;
    st = mk_checked_byte_len(f4, 2u, MK_MAX_PAGE_BYTES, out_conv_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)h->gdn_nv;
    f4[1] = (uint64_t)h->gdn_dk;
    f4[2] = (uint64_t)h->gdn_dv;
    st = mk_checked_byte_len(f4, 3u, MK_MAX_PAGE_BYTES, out_state_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)(h->ple_conv_k - 1u);
    f4[1] = (uint64_t)h->ple_ngram;
    f4[2] = (uint64_t)h->hc;
    f4[3] = (uint64_t)h->hidden;
    st = mk_checked_byte_len(f4, 4u, MK_MAX_PAGE_BYTES, out_ple_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)h->hc;
    f4[1] = (uint64_t)h->hidden;
    st = mk_checked_byte_len(f4, 2u, MK_MAX_PAGE_BYTES, out_nextn_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)MK_MHSP_INDEXER_RING_ENTRIES;
    f4[1] = (uint64_t)h->idx_hd;
    return mk_checked_byte_len(f4, 2u, MK_MAX_PAGE_BYTES, out_ring_el);
}

static mk_status_t mk_mhsp_validate_row(const mk_mhsp_layer_row_t *row, uint32_t n_pos) {
    if (row->layer_type != MK_MHSP_LAYER_TYPE_GDN &&
        row->layer_type != MK_MHSP_LAYER_TYPE_QSA &&
        row->layer_type != MK_MHSP_LAYER_TYPE_MTP) {
        return MK_ERR_BAD_HEADER;
    }
    if (row->reserved != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if ((row->presence & (uint8_t)(~0x0Fu)) != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if ((row->presence & MK_MHSP_PRESENCE_KV) != 0u &&
        row->layer_type != MK_MHSP_LAYER_TYPE_QSA &&
        row->layer_type != MK_MHSP_LAYER_TYPE_MTP) {
        return MK_ERR_BAD_HEADER;
    }
    if (row->pool_stride == 0u || row->n_pool != (n_pos / row->pool_stride)) {
        return MK_ERR_BAD_HEADER;
    }
    return MK_OK;
}

static mk_status_t mk_mhsp_validate_table(
    const mk_mhsp_header_t *h, const mk_mhsp_layer_row_t *rows, size_t n_rows) {
    uint32_t qsa_rows = 0u, gdn_rows = 0u, mtp_rows = 0u;
    uint8_t *seen = NULL;
    size_t i;

    if (h->n_layers > 65536u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->n_layers > 0u) {
        seen = (uint8_t *)calloc((size_t)h->n_layers, 1u);
        if (seen == NULL) {
            return MK_ERR_ALLOC;
        }
    }
    for (i = 0u; i < n_rows; ++i) {
        const mk_mhsp_layer_row_t *r = &rows[i];
        if (r->layer_type == MK_MHSP_LAYER_TYPE_QSA || r->layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            if (r->layer_type == MK_MHSP_LAYER_TYPE_QSA) {
                qsa_rows += 1u;
            } else {
                gdn_rows += 1u;
            }
            if ((uint32_t)r->layer_id >= h->n_layers || seen == NULL || seen[r->layer_id] != 0u) {
                free(seen);
                return MK_ERR_BAD_HEADER;
            }
            seen[r->layer_id] = 1u;
        } else if (r->layer_type == MK_MHSP_LAYER_TYPE_MTP) {
            mtp_rows += 1u;
            if ((uint32_t)r->layer_id != h->n_layers) {
                free(seen);
                return MK_ERR_BAD_HEADER;
            }
        } else {
            free(seen);
            return MK_ERR_BAD_HEADER;
        }
    }
    free(seen);
    if (qsa_rows != h->n_qsa || gdn_rows != h->n_gdn || mtp_rows != (uint32_t)h->has_mtp) {
        return MK_ERR_BAD_HEADER;
    }
    return MK_OK;
}

MK_API void mk_mhsp_page_free(mk_mhsp_page_t *page) {
    size_t i;
    if (page == NULL) {
        return;
    }
    if (page->layers != NULL) {
        for (i = 0u; i < page->n_layer_rows; ++i) {
            free(page->layers[i].k_bytes);
            free(page->layers[i].v_bytes);
            free(page->layers[i].indexer_ring);
            free(page->layers[i].indexer_pooled_keys);
            free(page->layers[i].gdn_conv_state);
            free(page->layers[i].gdn_state);
        }
        free(page->layers);
    }
    free(page->ple_conv);
    free(page->tok_hist);
    free(page->last_h_nextn);
    memset(page, 0, sizeof(*page));
}

static mk_status_t mk_read_f32_alloc(
    const uint8_t *buf, size_t buf_len, size_t *pos, size_t n_el, float **out) {
    size_t nbytes = 0u, end = 0u, i;
    float *arr;
    if (n_el > MK_MAX_PAGE_BYTES / 4u) {
        return MK_ERR_SIZE_LIMIT;
    }
    nbytes = n_el * 4u;
    if (!mk_add_size(*pos, nbytes, &end) || end > buf_len) {
        return MK_ERR_TRUNCATED;
    }
    arr = (float *)malloc((n_el > 0u ? n_el : 1u) * sizeof(float));
    if (arr == NULL) {
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < n_el; ++i) {
        float v = mk_read_f32_le(buf + *pos + i * 4u);
        if (!isfinite(v)) {
            free(arr);
            return MK_ERR_NON_FINITE;
        }
        arr[i] = v;
    }
    *pos = end;
    *out = arr;
    return MK_OK;
}

MK_API mk_status_t mk_mhsp_decode(const uint8_t *data, size_t len, mk_mhsp_page_t *out) {
    mk_hybrid_envelope_t env;
    mk_mhsp_header_t h;
    const uint8_t *fh;
    const uint8_t *payload;
    size_t fh_len, payload_len;
    size_t kv_bytes = 0u, ring_el = 0u, conv_el = 0u, state_el = 0u, ple_el = 0u, nextn_el = 0u;
    uint64_t expected_rows_u64 = 0u;
    size_t expected_rows = 0u;
    size_t pos = 0u;
    mk_mhsp_layer_row_t *rows = NULL;
    size_t ple_bytes = 0u, tok_hist_bytes = 0u, nextn_bytes = 0u;
    size_t expected_body = 0u, expanded_body = 0u, expanded_total = 0u;
    uint64_t f3[3];
    size_t i;
    mk_status_t st;

    if (data == NULL || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    if (len < 4u) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    st = mk_hybrid_envelope_decode(data, len, &env);
    if (st != MK_OK) {
        return st;
    }
    fh_len = (size_t)env.header_bytes - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len != MK_MHSP_FIXED_HEADER_BYTES) {
        return MK_ERR_BAD_HEADER;
    }
    fh = data + MK_HYBRID_ENVELOPE_BYTES;
    payload = data + env.header_bytes;
    payload_len = (size_t)env.payload_bytes;

    memset(&h, 0, sizeof(h));
    h.hidden          = mk_read_u32_le(fh + 0u);
    h.n_layers        = mk_read_u32_le(fh + 4u);
    h.n_qsa           = mk_read_u32_le(fh + 8u);
    h.n_gdn           = mk_read_u32_le(fh + 12u);
    h.n_kv_heads      = mk_read_u32_le(fh + 16u);
    h.head_dim        = mk_read_u32_le(fh + 20u);
    h.idx_hd          = mk_read_u32_le(fh + 24u);
    h.idx_kpool       = mk_read_u32_le(fh + 28u);
    h.ple_index       = mk_read_u32_le(fh + 32u);
    h.hc              = mk_read_u32_le(fh + 36u);
    h.gdn_nk          = mk_read_u32_le(fh + 40u);
    h.gdn_nv          = mk_read_u32_le(fh + 44u);
    h.gdn_dk          = mk_read_u32_le(fh + 48u);
    h.gdn_dv          = mk_read_u32_le(fh + 52u);
    h.gdn_dconv       = mk_read_u32_le(fh + 56u);
    h.ple_conv_k      = mk_read_u32_le(fh + 60u);
    h.ple_ngram       = mk_read_u32_le(fh + 64u);
    h.vocab           = mk_read_u32_le(fh + 68u);
    h.kv_type         = fh[72u];
    h.has_mtp         = fh[73u];
    h.enable_thinking = fh[74u];
    h.reserved        = fh[75u];

    st = mk_mhsp_geometry(&h, env.n_pos, &kv_bytes, &ring_el,
                          &conv_el, &state_el, &ple_el, &nextn_el);
    if (st != MK_OK) {
        return st;
    }

    if (!mk_add_u64((uint64_t)h.n_layers, (uint64_t)h.has_mtp, &expected_rows_u64) ||
        expected_rows_u64 > (uint64_t)(payload_len / MK_MHSP_LAYER_ROW_BYTES)) {
        return MK_ERR_TRUNCATED;
    }
    expected_rows = (size_t)expected_rows_u64;

    rows = (mk_mhsp_layer_row_t *)calloc(expected_rows > 0u ? expected_rows : 1u,
                                         sizeof(mk_mhsp_layer_row_t));
    if (rows == NULL) {
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < expected_rows; ++i) {
        const uint8_t *rp = payload + pos;
        rows[i].layer_id    = mk_read_u16_le(rp + 0u);
        rows[i].layer_type  = rp[2u];
        rows[i].presence    = rp[3u];
        rows[i].pool_stride = mk_read_u32_le(rp + 4u);
        rows[i].n_pool      = mk_read_u32_le(rp + 8u);
        rows[i].reserved    = mk_read_u32_le(rp + 12u);
        pos += MK_MHSP_LAYER_ROW_BYTES;
        st = mk_mhsp_validate_row(&rows[i], env.n_pos);
        if (st != MK_OK) {
            free(rows);
            return st;
        }
    }
    st = mk_mhsp_validate_table(&h, rows, expected_rows);
    if (st != MK_OK) {
        free(rows);
        return st;
    }

    /* Pre-validate exact wire body bytes AND expanded FP32 ceiling before allocating. */
    f3[0] = (uint64_t)ple_el;   f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ple_bytes);
    if (st == MK_OK) {
        f3[0] = (uint64_t)env.n_pos; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &tok_hist_bytes);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)nextn_el; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &nextn_bytes);
    }
    if (st != MK_OK) {
        free(rows);
        return st;
    }

    for (i = 0u; i < expected_rows; ++i) {
        uint8_t p = rows[i].presence;
        if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
            size_t kv_pair = 0u;
            f3[0] = 2u; f3[1] = (uint64_t)kv_bytes;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &kv_pair);
            if (st != MK_OK || !mk_add_size(expected_body, kv_pair, &expected_body) ||
                !mk_add_size(expanded_body, kv_pair, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            size_t ring_b = 0u, pooled_b = 0u;
            f3[0] = (uint64_t)ring_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ring_b);
            if (st == MK_OK) {
                f3[0] = (uint64_t)rows[i].n_pool; f3[1] = (uint64_t)h.idx_hd; f3[2] = 4u;
                st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &pooled_b);
            }
            if (st != MK_OK ||
                !mk_add_size(expected_body, ring_b, &expected_body) ||
                !mk_add_size(expected_body, pooled_b, &expected_body) ||
                !mk_add_size(expanded_body, ring_b, &expanded_body) ||
                !mk_add_size(expanded_body, pooled_b, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            size_t conv_b = 0u;
            f3[0] = (uint64_t)conv_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_b);
            if (st != MK_OK || !mk_add_size(expected_body, conv_b, &expected_body) ||
                !mk_add_size(expanded_body, conv_b, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            size_t wire_sb = 0u, fp32_sb = 0u;
            st = mk_hybrid_recurrent_encoded_len(state_el, env.recurrent_quant, &wire_sb);
            if (st == MK_OK) {
                f3[0] = (uint64_t)state_el; f3[1] = 4u;
                st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &fp32_sb);
            }
            if (st != MK_OK || !mk_add_size(expected_body, wire_sb, &expected_body) ||
                !mk_add_size(expanded_body, fp32_sb, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
    }
    if (!mk_add_size(expected_body, ple_bytes, &expected_body) ||
        !mk_add_size(expected_body, tok_hist_bytes, &expected_body) ||
        !mk_add_size(expected_body, nextn_bytes, &expected_body)) {
        free(rows);
        return MK_ERR_OVERFLOW;
    }
    if (expected_body != (payload_len - pos)) {
        free(rows);
        return (expected_body > (payload_len - pos)) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    if (!mk_add_size((size_t)env.header_bytes, expected_rows * MK_MHSP_LAYER_ROW_BYTES, &expanded_total) ||
        !mk_add_size(expanded_total, expanded_body, &expanded_total) ||
        !mk_add_size(expanded_total, ple_bytes, &expanded_total) ||
        !mk_add_size(expanded_total, tok_hist_bytes, &expanded_total) ||
        !mk_add_size(expanded_total, nextn_bytes, &expanded_total)) {
        free(rows);
        return MK_ERR_OVERFLOW;
    }
    if (expanded_total > MK_MAX_PAGE_BYTES) {
        free(rows);
        return MK_ERR_SIZE_LIMIT;
    }

    out->envelope = env;
    out->header = h;
    out->n_layer_rows = expected_rows;
    out->layers = (mk_mhsp_layer_t *)calloc(expected_rows > 0u ? expected_rows : 1u,
                                            sizeof(mk_mhsp_layer_t));
    if (out->layers == NULL) {
        free(rows);
        memset(out, 0, sizeof(*out));
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < expected_rows; ++i) {
        out->layers[i].row = rows[i];
    }
    free(rows);

    /* Section 1: QSA / MTP KV (K then V per layer) */
    for (i = 0u; i < expected_rows; ++i) {
        if ((out->layers[i].row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
            uint8_t *kb = (uint8_t *)malloc(kv_bytes > 0u ? kv_bytes : 1u);
            uint8_t *vb = (uint8_t *)malloc(kv_bytes > 0u ? kv_bytes : 1u);
            if (kb == NULL || vb == NULL) {
                free(kb);
                free(vb);
                mk_mhsp_page_free(out);
                return MK_ERR_ALLOC;
            }
            memcpy(kb, payload + pos, kv_bytes);
            pos += kv_bytes;
            memcpy(vb, payload + pos, kv_bytes);
            pos += kv_bytes;
            out->layers[i].k_bytes = kb;
            out->layers[i].v_bytes = vb;
            out->layers[i].kv_bytes_len = kv_bytes;

            st = mk_hybrid_kv_validate_finite(kb, kv_bytes, h.kv_type,
                                              env.n_pos, h.n_kv_heads, h.head_dim);
            if (st == MK_OK) {
                st = mk_hybrid_kv_validate_finite(vb, kv_bytes, h.kv_type,
                                                  env.n_pos, h.n_kv_heads, h.head_dim);
            }
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
        }
    }

    /* Section 2: Indexer state (64-entry ring + pooled keys) */
    for (i = 0u; i < expected_rows; ++i) {
        if ((out->layers[i].row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            size_t pooled_el = 0u;
            f3[0] = (uint64_t)out->layers[i].row.n_pool;
            f3[1] = (uint64_t)h.idx_hd;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &pooled_el);
            if (st == MK_OK) {
                st = mk_read_f32_alloc(payload, payload_len, &pos, ring_el,
                                       &out->layers[i].indexer_ring);
            }
            if (st == MK_OK) {
                out->layers[i].indexer_ring_len = ring_el;
                st = mk_read_f32_alloc(payload, payload_len, &pos, pooled_el,
                                       &out->layers[i].indexer_pooled_keys);
            }
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
            out->layers[i].indexer_pooled_len = pooled_el;
        }
    }

    /* Section 3: GDN conv_state (FP32) + gdn_state (v1 FP32 / v2 disk-quant -> FP32) */
    for (i = 0u; i < expected_rows; ++i) {
        uint8_t p = out->layers[i].row.presence;
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            st = mk_read_f32_alloc(payload, payload_len, &pos, conv_el,
                                   &out->layers[i].gdn_conv_state);
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
            out->layers[i].gdn_conv_len = conv_el;
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            size_t wire_sb = 0u;
            float *s_f32;
            st = mk_hybrid_recurrent_encoded_len(state_el, env.recurrent_quant, &wire_sb);
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
            s_f32 = (float *)malloc((state_el > 0u ? state_el : 1u) * sizeof(float));
            if (s_f32 == NULL) {
                mk_mhsp_page_free(out);
                return MK_ERR_ALLOC;
            }
            st = mk_hybrid_recurrent_decode(payload + pos, wire_sb, state_el,
                                            env.recurrent_quant, s_f32);
            if (st != MK_OK) {
                free(s_f32);
                mk_mhsp_page_free(out);
                return st;
            }
            pos += wire_sb;
            out->layers[i].gdn_state = s_f32;
            out->layers[i].gdn_state_len = state_el;
        }
    }

    /* Section 4: PLE conv_state, tok_hist, last_h_nextn */
    st = mk_read_f32_alloc(payload, payload_len, &pos, ple_el, &out->ple_conv);
    if (st != MK_OK) {
        mk_mhsp_page_free(out);
        return st;
    }
    out->ple_conv_len = ple_el;

    out->tok_hist = (int32_t *)malloc((size_t)env.n_pos * sizeof(int32_t));
    if (out->tok_hist == NULL) {
        mk_mhsp_page_free(out);
        return MK_ERR_ALLOC;
    }
    out->tok_hist_len = (size_t)env.n_pos;
    for (i = 0u; i < (size_t)env.n_pos; ++i) {
        int32_t tok = mk_read_i32_le(payload + pos);
        pos += 4u;
        if (tok < 0 || (uint64_t)(uint32_t)tok >= (uint64_t)h.vocab) {
            mk_mhsp_page_free(out);
            return MK_ERR_BAD_HEADER;
        }
        out->tok_hist[i] = tok;
    }

    st = mk_read_f32_alloc(payload, payload_len, &pos, nextn_el, &out->last_h_nextn);
    if (st != MK_OK) {
        mk_mhsp_page_free(out);
        return st;
    }
    out->last_h_nextn_len = nextn_el;

    if (pos != payload_len) {
        mk_mhsp_page_free(out);
        return MK_ERR_TRAILING_BYTES;
    }
    return MK_OK;
}

MK_API mk_status_t mk_mhsp_encode(
    const mk_mhsp_page_t *page, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len) {
    size_t kv_bytes = 0u, ring_el = 0u, conv_el = 0u, state_el = 0u, ple_el = 0u, nextn_el = 0u;
    uint64_t exp_rows_u64 = 0u;
    mk_mhsp_layer_row_t *rows = NULL;
    mk_buf_t fh, payload, out;
    mk_hybrid_envelope_t env;
    size_t header_bytes = 0u, total = 0u, n_gdn_rows = 0u, expanded_total = 0u;
    size_t i;
    mk_status_t st;

    if (page == NULL || out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    *out_bytes = NULL;
    *out_len = 0u;

    if (page->envelope.n_pos == 0u || page->envelope.tmax == 0u ||
        page->envelope.n_pos > page->envelope.tmax) {
        return MK_ERR_BAD_HEADER;
    }
    st = mk_mhsp_geometry(&page->header, page->envelope.n_pos, &kv_bytes, &ring_el,
                          &conv_el, &state_el, &ple_el, &nextn_el);
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_u64((uint64_t)page->header.n_layers, (uint64_t)page->header.has_mtp, &exp_rows_u64) ||
        (uint64_t)page->n_layer_rows != exp_rows_u64) {
        return MK_ERR_BAD_HEADER;
    }
    if ((page->n_layer_rows > 0u && page->layers == NULL) ||
        (ple_el > 0u && page->ple_conv == NULL) ||
        (page->tok_hist == NULL) ||
        (nextn_el > 0u && page->last_h_nextn == NULL)) {
        return MK_ERR_INVALID_ARG;
    }
    if (page->ple_conv_len != ple_el || page->tok_hist_len != (size_t)page->envelope.n_pos ||
        page->last_h_nextn_len != nextn_el) {
        return MK_ERR_BAD_HEADER;
    }

    rows = (mk_mhsp_layer_row_t *)calloc(page->n_layer_rows > 0u ? page->n_layer_rows : 1u,
                                         sizeof(mk_mhsp_layer_row_t));
    if (rows == NULL) {
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < page->n_layer_rows; ++i) {
        const mk_mhsp_layer_t *l = &page->layers[i];
        uint8_t p = l->row.presence;
        rows[i] = l->row;
        st = mk_mhsp_validate_row(&rows[i], page->envelope.n_pos);
        if (st != MK_OK) {
            free(rows);
            return st;
        }
        if (((p & MK_MHSP_PRESENCE_KV) != 0u) != (l->k_bytes != NULL && l->v_bytes != NULL) ||
            ((p & MK_MHSP_PRESENCE_KV) != 0u && l->kv_bytes_len != kv_bytes) ||
            ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) != (l->indexer_ring != NULL) ||
            ((p & MK_MHSP_PRESENCE_CONV) != 0u) != (l->gdn_conv_state != NULL) ||
            ((p & MK_MHSP_PRESENCE_GDN) != 0u) != (l->gdn_state != NULL)) {
            free(rows);
            return MK_ERR_BAD_HEADER;
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            if (l->gdn_state_len != state_el) {
                free(rows);
                return MK_ERR_BAD_HEADER;
            }
            n_gdn_rows += 1u;
        }
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u && l->gdn_conv_len != conv_el) {
            free(rows);
            return MK_ERR_BAD_HEADER;
        }
        if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            uint64_t f2[2];
            size_t pooled_el = 0u;
            f2[0] = (uint64_t)l->row.n_pool;
            f2[1] = (uint64_t)page->header.idx_hd;
            st = mk_checked_byte_len(f2, 2u, MK_MAX_PAGE_BYTES, &pooled_el);
            if (st != MK_OK || l->indexer_ring_len != ring_el ||
                l->indexer_pooled_len != pooled_el ||
                (pooled_el > 0u && l->indexer_pooled_keys == NULL)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_BAD_HEADER;
            }
        }
    }
    st = mk_mhsp_validate_table(&page->header, rows, page->n_layer_rows);
    free(rows);
    if (st != MK_OK) {
        return st;
    }

    memset(&fh, 0, sizeof(fh));
    memset(&payload, 0, sizeof(payload));
    memset(&out, 0, sizeof(out));

    {
        const mk_mhsp_header_t *h = &page->header;
        uint32_t u32s[18];
        u32s[0]  = h->hidden;     u32s[1]  = h->n_layers;  u32s[2]  = h->n_qsa;
        u32s[3]  = h->n_gdn;      u32s[4]  = h->n_kv_heads; u32s[5] = h->head_dim;
        u32s[6]  = h->idx_hd;     u32s[7]  = h->idx_kpool; u32s[8]  = h->ple_index;
        u32s[9]  = h->hc;         u32s[10] = h->gdn_nk;    u32s[11] = h->gdn_nv;
        u32s[12] = h->gdn_dk;     u32s[13] = h->gdn_dv;    u32s[14] = h->gdn_dconv;
        u32s[15] = h->ple_conv_k; u32s[16] = h->ple_ngram; u32s[17] = h->vocab;
        for (i = 0u; i < 18u && st == MK_OK; ++i) {
            st = mk_buf_push_u32(&fh, u32s[i]);
        }
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->kv_type);
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->has_mtp);
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->enable_thinking);
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->reserved);
    }

    for (i = 0u; i < page->n_layer_rows && st == MK_OK; ++i) {
        const mk_mhsp_layer_row_t *r = &page->layers[i].row;
        st = mk_buf_push_u16(&payload, r->layer_id);
        if (st == MK_OK) st = mk_buf_push_u8(&payload, r->layer_type);
        if (st == MK_OK) st = mk_buf_push_u8(&payload, r->presence);
        if (st == MK_OK) st = mk_buf_push_u32(&payload, r->pool_stride);
        if (st == MK_OK) st = mk_buf_push_u32(&payload, r->n_pool);
        if (st == MK_OK) st = mk_buf_push_u32(&payload, r->reserved);
    }
    for (i = 0u; i < page->n_layer_rows && st == MK_OK; ++i) {
        const mk_mhsp_layer_t *l = &page->layers[i];
        if ((l->row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
            st = mk_hybrid_kv_validate_finite(l->k_bytes, kv_bytes, page->header.kv_type,
                                              page->envelope.n_pos, page->header.n_kv_heads,
                                              page->header.head_dim);
            if (st == MK_OK) {
                st = mk_hybrid_kv_validate_finite(l->v_bytes, kv_bytes, page->header.kv_type,
                                                  page->envelope.n_pos, page->header.n_kv_heads,
                                                  page->header.head_dim);
            }
            if (st == MK_OK) st = mk_buf_push_bytes(&payload, l->k_bytes, kv_bytes);
            if (st == MK_OK) st = mk_buf_push_bytes(&payload, l->v_bytes, kv_bytes);
        }
    }
    for (i = 0u; i < page->n_layer_rows && st == MK_OK; ++i) {
        const mk_mhsp_layer_t *l = &page->layers[i];
        if ((l->row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            st = mk_buf_push_f32_slice(&payload, l->indexer_ring, l->indexer_ring_len);
            if (st == MK_OK) {
                st = mk_buf_push_f32_slice(&payload, l->indexer_pooled_keys, l->indexer_pooled_len);
            }
        }
    }
    for (i = 0u; i < page->n_layer_rows && st == MK_OK; ++i) {
        const mk_mhsp_layer_t *l = &page->layers[i];
        if ((l->row.presence & MK_MHSP_PRESENCE_CONV) != 0u) {
            st = mk_buf_push_f32_slice(&payload, l->gdn_conv_state, l->gdn_conv_len);
        }
        if (st == MK_OK && (l->row.presence & MK_MHSP_PRESENCE_GDN) != 0u) {
            st = mk_buf_push_recurrent(&payload, l->gdn_state, l->gdn_state_len, quant);
        }
    }
    if (st == MK_OK) st = mk_buf_push_f32_slice(&payload, page->ple_conv, page->ple_conv_len);
    for (i = 0u; i < page->tok_hist_len && st == MK_OK; ++i) {
        int32_t tok = page->tok_hist[i];
        if (tok < 0 || (uint64_t)(uint32_t)tok >= (uint64_t)page->header.vocab) {
            st = MK_ERR_BAD_HEADER;
            break;
        }
        st = mk_buf_push_i32(&payload, tok);
    }
    if (st == MK_OK) st = mk_buf_push_f32_slice(&payload, page->last_h_nextn, page->last_h_nextn_len);

    if (st == MK_OK) {
        if (!mk_add_size(MK_HYBRID_ENVELOPE_BYTES, fh.len, &header_bytes) ||
            !mk_add_size(header_bytes, payload.len, &total)) {
            st = MK_ERR_OVERFLOW;
        } else if (total > MK_MAX_PAGE_BYTES) {
            st = MK_ERR_SIZE_LIMIT;
        }
    }
    if (st == MK_OK && n_gdn_rows > 0u) {
        size_t fp32_sb = 0u, wire_sb = 0u;
        uint64_t f2[2];
        f2[0] = (uint64_t)state_el; f2[1] = 4u;
        st = mk_checked_byte_len(f2, 2u, MK_MAX_PAGE_BYTES, &fp32_sb);
        if (st == MK_OK) st = mk_hybrid_recurrent_encoded_len(state_el, quant, &wire_sb);
        if (st == MK_OK) {
            size_t delta = (fp32_sb > wire_sb) ? (fp32_sb - wire_sb) : 0u;
            uint64_t extra = 0u, exp_t = 0u;
            if (!mk_mul_u64((uint64_t)delta, (uint64_t)n_gdn_rows, &extra) ||
                !mk_add_u64((uint64_t)total, extra, &exp_t)) {
                st = MK_ERR_OVERFLOW;
            } else if (exp_t > (uint64_t)MK_MAX_PAGE_BYTES) {
                st = MK_ERR_SIZE_LIMIT;
            } else {
                expanded_total = (size_t)exp_t;
                (void)expanded_total;
            }
        }
    }
    if (st == MK_OK) {
        env = page->envelope;
        memcpy(env.magic, "MHSP", 4u);
        env.version = mk_hybrid_quant_version(quant);
        env.flags = mk_hybrid_quant_flags(quant);
        env.header_bytes = (uint32_t)header_bytes;
        env.payload_bytes = (uint32_t)payload.len;
        st = mk_hybrid_envelope_encode_into(&env, &out);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, fh.data, fh.len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, payload.data, payload.len);
    }

    free(fh.data);
    free(payload.data);
    if (st != MK_OK) {
        free(out.data);
        return st;
    }
    *out_bytes = out.data;
    *out_len = out.len;
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * CHSP v1 / v2 (Cascade 3) Codec
 * -------------------------------------------------------------------------- */

static mk_status_t mk_chsp_geometry(
    const mk_chsp_header_t *h, uint32_t n_pos,
    size_t *out_conv_el, size_t *out_ssm_el, size_t *out_attn_tensor_bytes) {
    uint64_t groups = 0u, conv_dim = 0u;
    uint64_t f3[3];
    mk_status_t st;

    if (h->last_hidden_valid != 1u || h->hidden == 0u || h->head_dim == 0u ||
        h->n_kv_heads == 0u || h->ssm_conv_kernel == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->kv_type != MK_HYBRID_KV_F16 && h->kv_type != MK_HYBRID_KV_Q8_0) {
        return MK_ERR_BAD_QUANT;
    }
    st = mk_hybrid_kv_tensor_bytes(h->kv_type, n_pos, h->n_kv_heads, h->head_dim,
                                   out_attn_tensor_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (!mk_mul_u64((uint64_t)h->ssm_n_groups, (uint64_t)h->ssm_state_size, &groups) ||
        !mk_mul_u64(groups, 2u, &groups) ||
        !mk_add_u64((uint64_t)h->ssm_inner_size, groups, &conv_dim)) {
        return MK_ERR_OVERFLOW;
    }
    f3[0] = (uint64_t)(h->ssm_conv_kernel - 1u);
    f3[1] = conv_dim;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, out_conv_el);
    if (st != MK_OK) {
        return st;
    }
    f3[0] = (uint64_t)h->ssm_n_heads;
    f3[1] = (uint64_t)h->ssm_head_dim;
    f3[2] = (uint64_t)h->ssm_state_size;
    return mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, out_ssm_el);
}

MK_API void mk_chsp_page_free(mk_chsp_page_t *page) {
    size_t i;
    if (page == NULL) {
        return;
    }
    free(page->header.position_contract);
    free(page->header.layer_pattern);
    if (page->mamba_layers != NULL) {
        for (i = 0u; i < page->n_mamba_layers; ++i) {
            free(page->mamba_layers[i].conv_state);
            free(page->mamba_layers[i].ssm_state);
        }
        free(page->mamba_layers);
    }
    if (page->attn_layers != NULL) {
        for (i = 0u; i < page->n_attn_layers; ++i) {
            free(page->attn_layers[i].k_bytes);
            free(page->attn_layers[i].v_bytes);
        }
        free(page->attn_layers);
    }
    free(page->last_hidden);
    memset(page, 0, sizeof(*page));
}

MK_API mk_status_t mk_chsp_decode(const uint8_t *data, size_t len, mk_chsp_page_t *out) {
    mk_hybrid_envelope_t env;
    mk_chsp_header_t h;
    const uint8_t *fh;
    const uint8_t *payload;
    size_t fh_len, payload_len;
    size_t conv_el = 0u, ssm_el = 0u, attn_bytes = 0u;
    size_t conv_bytes = 0u, ssm_bytes = 0u, mamba_layer_b = 0u;
    size_t total_mamba = 0u, total_attn = 0u, last_hidden_b = 0u, exp_payload = 0u;
    size_t exp_mamba_el = 0u, exp_mamba_layer = 0u, exp_total_mamba = 0u, exp_total = 0u;
    uint64_t f3[3];
    size_t pos = 0u;
    size_t i;
    mk_status_t st;

    if (data == NULL || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    if (len < 4u) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "CHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    st = mk_hybrid_envelope_decode(data, len, &env);
    if (st != MK_OK) {
        return st;
    }
    fh_len = (size_t)env.header_bytes - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len < MK_CHSP_FIXED_HEADER_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    fh = data + MK_HYBRID_ENVELOPE_BYTES;
    payload = data + env.header_bytes;
    payload_len = (size_t)env.payload_bytes;

    memset(&h, 0, sizeof(h));
    h.hidden                = mk_read_u32_le(fh + 0u);
    h.n_mamba               = mk_read_u32_le(fh + 4u);
    h.n_attn                = mk_read_u32_le(fh + 8u);
    h.n_heads               = mk_read_u32_le(fh + 12u);
    h.n_kv_heads            = mk_read_u32_le(fh + 16u);
    h.head_dim              = mk_read_u32_le(fh + 20u);
    h.rope_dim              = mk_read_u32_le(fh + 24u);
    h.ssm_conv_kernel       = mk_read_u32_le(fh + 28u);
    h.ssm_inner_size        = mk_read_u32_le(fh + 32u);
    h.ssm_n_groups          = mk_read_u32_le(fh + 36u);
    h.ssm_state_size        = mk_read_u32_le(fh + 40u);
    h.ssm_n_heads           = mk_read_u32_le(fh + 44u);
    h.ssm_head_dim          = mk_read_u32_le(fh + 48u);
    h.kv_type               = fh[52u];
    h.last_hidden_valid     = fh[53u];
    h.position_contract_len = mk_read_u16_le(fh + 54u);
    h.layer_pattern_len     = mk_read_u16_le(fh + 56u);

    {
        size_t need_fh = MK_CHSP_FIXED_HEADER_BYTES +
                         (size_t)h.position_contract_len +
                         (size_t)h.layer_pattern_len;
        if (need_fh != fh_len) {
            return (need_fh > fh_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
        }
    }
    st = mk_chsp_geometry(&h, env.n_pos, &conv_el, &ssm_el, &attn_bytes);
    if (st != MK_OK) {
        return st;
    }

    /* Validate exact wire payload length AND expanded FP32 decompression-bomb ceiling. */
    f3[0] = (uint64_t)conv_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_bytes);
    if (st == MK_OK) st = mk_hybrid_recurrent_encoded_len(ssm_el, env.recurrent_quant, &ssm_bytes);
    if (st == MK_OK && !mk_add_size(conv_bytes, ssm_bytes, &mamba_layer_b)) {
        st = MK_ERR_OVERFLOW;
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_mamba; f3[1] = (uint64_t)mamba_layer_b;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &total_mamba);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_attn; f3[1] = 2u; f3[2] = (uint64_t)attn_bytes;
        st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &total_attn);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.hidden; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &last_hidden_b);
    }
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_size(total_mamba, total_attn, &exp_payload) ||
        !mk_add_size(exp_payload, last_hidden_b, &exp_payload)) {
        return MK_ERR_OVERFLOW;
    }
    if (exp_payload != payload_len) {
        return (exp_payload > payload_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }

    if (!mk_add_size(conv_el, ssm_el, &exp_mamba_el)) {
        return MK_ERR_OVERFLOW;
    }
    f3[0] = (uint64_t)exp_mamba_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_mamba_layer);
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_mamba; f3[1] = (uint64_t)exp_mamba_layer;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_mamba);
    }
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_size((size_t)env.header_bytes, exp_total_mamba, &exp_total) ||
        !mk_add_size(exp_total, total_attn, &exp_total) ||
        !mk_add_size(exp_total, last_hidden_b, &exp_total)) {
        return MK_ERR_OVERFLOW;
    }
    if (exp_total > MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }

    out->envelope = env;
    out->header = h;
    if (h.position_contract_len > 0u) {
        out->header.position_contract = (uint8_t *)malloc((size_t)h.position_contract_len + 1u);
        if (out->header.position_contract == NULL) {
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        memcpy(out->header.position_contract, fh + MK_CHSP_FIXED_HEADER_BYTES,
               h.position_contract_len);
        out->header.position_contract[h.position_contract_len] = 0u;
    }
    if (h.layer_pattern_len > 0u) {
        out->header.layer_pattern = (uint8_t *)malloc((size_t)h.layer_pattern_len + 1u);
        if (out->header.layer_pattern == NULL) {
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        memcpy(out->header.layer_pattern,
               fh + MK_CHSP_FIXED_HEADER_BYTES + h.position_contract_len,
               h.layer_pattern_len);
        out->header.layer_pattern[h.layer_pattern_len] = 0u;
    }

    out->n_mamba_layers = (size_t)h.n_mamba;
    out->mamba_layers = (mk_chsp_mamba_layer_t *)calloc(
        out->n_mamba_layers > 0u ? out->n_mamba_layers : 1u, sizeof(mk_chsp_mamba_layer_t));
    out->n_attn_layers = (size_t)h.n_attn;
    out->attn_layers = (mk_chsp_attn_layer_t *)calloc(
        out->n_attn_layers > 0u ? out->n_attn_layers : 1u, sizeof(mk_chsp_attn_layer_t));
    if (out->mamba_layers == NULL || out->attn_layers == NULL) {
        mk_chsp_page_free(out);
        return MK_ERR_ALLOC;
    }

    for (i = 0u; i < out->n_mamba_layers; ++i) {
        float *ssm_f32;
        st = mk_read_f32_alloc(payload, payload_len, &pos, conv_el,
                               &out->mamba_layers[i].conv_state);
        if (st != MK_OK) {
            mk_chsp_page_free(out);
            return st;
        }
        out->mamba_layers[i].conv_len = conv_el;

        ssm_f32 = (float *)malloc((ssm_el > 0u ? ssm_el : 1u) * sizeof(float));
        if (ssm_f32 == NULL) {
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        st = mk_hybrid_recurrent_decode(payload + pos, ssm_bytes, ssm_el,
                                        env.recurrent_quant, ssm_f32);
        if (st != MK_OK) {
            free(ssm_f32);
            mk_chsp_page_free(out);
            return st;
        }
        pos += ssm_bytes;
        out->mamba_layers[i].ssm_state = ssm_f32;
        out->mamba_layers[i].ssm_len = ssm_el;
    }

    for (i = 0u; i < out->n_attn_layers; ++i) {
        uint8_t *kb = (uint8_t *)malloc(attn_bytes > 0u ? attn_bytes : 1u);
        uint8_t *vb = (uint8_t *)malloc(attn_bytes > 0u ? attn_bytes : 1u);
        if (kb == NULL || vb == NULL) {
            free(kb);
            free(vb);
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        memcpy(kb, payload + pos, attn_bytes);
        pos += attn_bytes;
        memcpy(vb, payload + pos, attn_bytes);
        pos += attn_bytes;
        out->attn_layers[i].k_bytes = kb;
        out->attn_layers[i].v_bytes = vb;
        out->attn_layers[i].kv_bytes_len = attn_bytes;

        st = mk_hybrid_kv_validate_finite(kb, attn_bytes, h.kv_type,
                                          env.n_pos, h.n_kv_heads, h.head_dim);
        if (st == MK_OK) {
            st = mk_hybrid_kv_validate_finite(vb, attn_bytes, h.kv_type,
                                              env.n_pos, h.n_kv_heads, h.head_dim);
        }
        if (st != MK_OK) {
            mk_chsp_page_free(out);
            return st;
        }
    }

    st = mk_read_f32_alloc(payload, payload_len, &pos, (size_t)h.hidden, &out->last_hidden);
    if (st != MK_OK) {
        mk_chsp_page_free(out);
        return st;
    }
    out->last_hidden_len = (size_t)h.hidden;

    if (pos != payload_len) {
        mk_chsp_page_free(out);
        return MK_ERR_TRAILING_BYTES;
    }
    return MK_OK;
}

MK_API mk_status_t mk_chsp_encode(
    const mk_chsp_page_t *page, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len) {
    size_t conv_el = 0u, ssm_el = 0u, attn_bytes = 0u;
    mk_buf_t fh, payload, out;
    mk_hybrid_envelope_t env;
    size_t header_bytes = 0u, total = 0u;
    size_t exp_mamba_el = 0u, exp_mamba_layer = 0u, exp_total_mamba = 0u;
    size_t total_attn = 0u, last_hidden_b = 0u, exp_total = 0u;
    uint64_t f3[3];
    size_t i;
    mk_status_t st;

    if (page == NULL || out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    *out_bytes = NULL;
    *out_len = 0u;

    if (page->envelope.n_pos == 0u || page->envelope.tmax == 0u ||
        page->envelope.n_pos > page->envelope.tmax) {
        return MK_ERR_BAD_HEADER;
    }
    st = mk_chsp_geometry(&page->header, page->envelope.n_pos, &conv_el, &ssm_el, &attn_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (page->n_mamba_layers != (size_t)page->header.n_mamba ||
        page->n_attn_layers != (size_t)page->header.n_attn ||
        page->last_hidden_len != (size_t)page->header.hidden) {
        return MK_ERR_BAD_HEADER;
    }
    if ((page->n_mamba_layers > 0u && page->mamba_layers == NULL) ||
        (page->n_attn_layers > 0u && page->attn_layers == NULL) ||
        (page->last_hidden == NULL) ||
        (page->header.position_contract_len > 0u && page->header.position_contract == NULL) ||
        (page->header.layer_pattern_len > 0u && page->header.layer_pattern == NULL)) {
        return MK_ERR_INVALID_ARG;
    }

    memset(&fh, 0, sizeof(fh));
    memset(&payload, 0, sizeof(payload));
    memset(&out, 0, sizeof(out));

    {
        const mk_chsp_header_t *h = &page->header;
        uint32_t u32s[13];
        u32s[0]  = h->hidden;          u32s[1]  = h->n_mamba;
        u32s[2]  = h->n_attn;          u32s[3]  = h->n_heads;
        u32s[4]  = h->n_kv_heads;      u32s[5]  = h->head_dim;
        u32s[6]  = h->rope_dim;        u32s[7]  = h->ssm_conv_kernel;
        u32s[8]  = h->ssm_inner_size;  u32s[9]  = h->ssm_n_groups;
        u32s[10] = h->ssm_state_size;  u32s[11] = h->ssm_n_heads;
        u32s[12] = h->ssm_head_dim;
        for (i = 0u; i < 13u && st == MK_OK; ++i) {
            st = mk_buf_push_u32(&fh, u32s[i]);
        }
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->kv_type);
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->last_hidden_valid);
        if (st == MK_OK) st = mk_buf_push_u16(&fh, h->position_contract_len);
        if (st == MK_OK) st = mk_buf_push_u16(&fh, h->layer_pattern_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&fh, h->position_contract, h->position_contract_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&fh, h->layer_pattern, h->layer_pattern_len);
    }

    for (i = 0u; i < page->n_mamba_layers && st == MK_OK; ++i) {
        const mk_chsp_mamba_layer_t *ml = &page->mamba_layers[i];
        if (ml->conv_len != conv_el || ml->ssm_len != ssm_el) {
            st = MK_ERR_BAD_HEADER;
            break;
        }
        st = mk_buf_push_f32_slice(&payload, ml->conv_state, conv_el);
        if (st == MK_OK) {
            st = mk_buf_push_recurrent(&payload, ml->ssm_state, ssm_el, quant);
        }
    }
    for (i = 0u; i < page->n_attn_layers && st == MK_OK; ++i) {
        const mk_chsp_attn_layer_t *al = &page->attn_layers[i];
        if (al->kv_bytes_len != attn_bytes || al->k_bytes == NULL || al->v_bytes == NULL) {
            st = MK_ERR_BAD_HEADER;
            break;
        }
        st = mk_hybrid_kv_validate_finite(al->k_bytes, attn_bytes, page->header.kv_type,
                                          page->envelope.n_pos, page->header.n_kv_heads,
                                          page->header.head_dim);
        if (st == MK_OK) {
            st = mk_hybrid_kv_validate_finite(al->v_bytes, attn_bytes, page->header.kv_type,
                                              page->envelope.n_pos, page->header.n_kv_heads,
                                              page->header.head_dim);
        }
        if (st == MK_OK) st = mk_buf_push_bytes(&payload, al->k_bytes, attn_bytes);
        if (st == MK_OK) st = mk_buf_push_bytes(&payload, al->v_bytes, attn_bytes);
    }
    if (st == MK_OK) {
        st = mk_buf_push_f32_slice(&payload, page->last_hidden, page->last_hidden_len);
    }

    if (st == MK_OK) {
        if (!mk_add_size(MK_HYBRID_ENVELOPE_BYTES, fh.len, &header_bytes) ||
            !mk_add_size(header_bytes, payload.len, &total)) {
            st = MK_ERR_OVERFLOW;
        } else if (total > MK_MAX_PAGE_BYTES) {
            st = MK_ERR_SIZE_LIMIT;
        }
    }
    if (st == MK_OK) {
        if (!mk_add_size(conv_el, ssm_el, &exp_mamba_el)) {
            st = MK_ERR_OVERFLOW;
        }
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)exp_mamba_el; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_mamba_layer);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)page->header.n_mamba; f3[1] = (uint64_t)exp_mamba_layer;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_mamba);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)page->header.n_attn; f3[1] = 2u; f3[2] = (uint64_t)attn_bytes;
        st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &total_attn);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)page->header.hidden; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &last_hidden_b);
    }
    if (st == MK_OK) {
        if (!mk_add_size(header_bytes, exp_total_mamba, &exp_total) ||
            !mk_add_size(exp_total, total_attn, &exp_total) ||
            !mk_add_size(exp_total, last_hidden_b, &exp_total)) {
            st = MK_ERR_OVERFLOW;
        } else if (exp_total > MK_MAX_PAGE_BYTES) {
            st = MK_ERR_SIZE_LIMIT;
        }
    }

    if (st == MK_OK) {
        env = page->envelope;
        memcpy(env.magic, "CHSP", 4u);
        env.version = mk_hybrid_quant_version(quant);
        env.flags = mk_hybrid_quant_flags(quant);
        env.header_bytes = (uint32_t)header_bytes;
        env.payload_bytes = (uint32_t)payload.len;
        st = mk_hybrid_envelope_encode_into(&env, &out);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, fh.data, fh.len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, payload.data, payload.len);
    }

    free(fh.data);
    free(payload.data);
    if (st != MK_OK) {
        free(out.data);
        return st;
    }
    *out_bytes = out.data;
    *out_len = out.len;
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * FP64-Accumulated RoPE Position Rebasing
 * -------------------------------------------------------------------------- */

MK_API mk_status_t mk_rope_rebase_keys_f32(
    float *keys, size_t n_vecs, int64_t delta_pos, const mk_rope_params_t *params) {
    size_t head_dim, rope_dim, pairs, v, j;
    double denom, dp;
    double *cos_tbl;
    double *sin_tbl;

    if (params == NULL || (keys == NULL && n_vecs > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    head_dim = params->head_dim;
    rope_dim = params->rope_dim;

    if (head_dim == 0u || (head_dim % 2u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (params->style == MK_ROPE_NONE || rope_dim == 0u) {
        /* Validate finiteness even on NoPE layers (overflow-free nested loop). */
        for (v = 0u; v < n_vecs; ++v) {
            const float *vec = keys + v * head_dim;
            for (j = 0u; j < head_dim; ++j) {
                if (!isfinite(vec[j])) {
                    return MK_ERR_NON_FINITE;
                }
            }
        }
        return MK_OK;
    }
    if ((rope_dim % 2u) != 0u || rope_dim > head_dim) {
        return MK_ERR_BAD_HEADER;
    }
    if (!isfinite(params->rope_base) || params->rope_base <= 1.0) {
        return MK_ERR_BAD_HEADER;
    }
    if (!isfinite(params->freq_scale) || params->freq_scale <= 0.0) {
        return MK_ERR_BAD_HEADER;
    }
    if (delta_pos != 0 && params->has_k_norm_after_rope != 0) {
        return MK_ERR_UNSUPPORTED;
    }

    /* Validate finiteness across all vectors BEFORE mutating any element. */
    for (v = 0u; v < n_vecs; ++v) {
        const float *vec = keys + v * head_dim;
        for (j = 0u; j < head_dim; ++j) {
            if (!isfinite(vec[j])) {
                return MK_ERR_NON_FINITE;
            }
        }
    }
    if (delta_pos == 0 || n_vecs == 0u) {
        return MK_OK;
    }

    pairs = rope_dim / 2u;
    if (params->style == MK_ROPE_PROPORTIONAL) {
        denom = (double)head_dim;
    } else if (params->style == MK_ROPE_NEOX || params->style == MK_ROPE_NORM) {
        denom = (double)rope_dim;
    } else {
        return MK_ERR_INVALID_ARG;
    }

    cos_tbl = (double *)malloc(pairs * sizeof(double));
    sin_tbl = (double *)malloc(pairs * sizeof(double));
    if (cos_tbl == NULL || sin_tbl == NULL) {
        free(cos_tbl);
        free(sin_tbl);
        return MK_ERR_ALLOC;
    }
    dp = (double)delta_pos * params->freq_scale;
    for (j = 0u; j < pairs; ++j) {
        double exponent = -(2.0 * (double)j) / denom;
        double theta = dp * pow(params->rope_base, exponent);
        double c = cos(theta);
        double s = sin(theta);
        if (!isfinite(theta) || !isfinite(c) || !isfinite(s)) {
            free(cos_tbl);
            free(sin_tbl);
            return MK_ERR_NON_FINITE;
        }
        cos_tbl[j] = c;
        sin_tbl[j] = s;
    }

    /* Phase 1: Validate every rotated FP32 pair is finite BEFORE mutating keys (atomic). */
    for (v = 0u; v < n_vecs; ++v) {
        const float *vec = keys + v * head_dim;
        for (j = 0u; j < pairs; ++j) {
            size_t i0, i1;
            double x0, x1;
            float y0, y1;
            if (params->style == MK_ROPE_PROPORTIONAL) {
                i0 = j;
                i1 = j + (head_dim / 2u);
            } else if (params->style == MK_ROPE_NEOX) {
                i0 = j;
                i1 = j + (rope_dim / 2u);
            } else {
                i0 = 2u * j;
                i1 = 2u * j + 1u;
            }
            x0 = (double)vec[i0];
            x1 = (double)vec[i1];
            y0 = (float)(x0 * cos_tbl[j] - x1 * sin_tbl[j]);
            y1 = (float)(x0 * sin_tbl[j] + x1 * cos_tbl[j]);
            if (!isfinite(y0) || !isfinite(y1)) {
                free(cos_tbl);
                free(sin_tbl);
                return MK_ERR_NON_FINITE;
            }
        }
    }

    /* Phase 2: All outputs verified finite -> commit rotations in-place. */
    for (v = 0u; v < n_vecs; ++v) {
        float *vec = keys + v * head_dim;
        for (j = 0u; j < pairs; ++j) {
            size_t i0, i1;
            double x0, x1;
            if (params->style == MK_ROPE_PROPORTIONAL) {
                i0 = j;
                i1 = j + (head_dim / 2u);
            } else if (params->style == MK_ROPE_NEOX) {
                i0 = j;
                i1 = j + (rope_dim / 2u);
            } else {
                i0 = 2u * j;
                i1 = 2u * j + 1u;
            }
            x0 = (double)vec[i0];
            x1 = (double)vec[i1];
            vec[i0] = (float)(x0 * cos_tbl[j] - x1 * sin_tbl[j]);
            vec[i1] = (float)(x0 * sin_tbl[j] + x1 * cos_tbl[j]);
        }
    }

    free(cos_tbl);
    free(sin_tbl);
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * POSIX Confined File Loader (openat + O_NOFOLLOW + O_NONBLOCK + fstat)
 * -------------------------------------------------------------------------- */

MK_API mk_status_t mk_read_file_confined(
    const char *allowed_dir, const char *req_path, size_t max_bytes,
    uint8_t **out_data, size_t *out_len) {
#if defined(_WIN32) || !defined(O_NOFOLLOW)
    (void)allowed_dir;
    (void)req_path;
    (void)max_bytes;
    (void)out_data;
    (void)out_len;
    return MK_ERR_UNSUPPORTED;
#else
    char *canon_dir = NULL;
    size_t canon_len;
    const char *rel = NULL;
    int dir_fd = -1;
    int leaf_fd = -1;
    int dir_flags = O_RDONLY;
    int leaf_flags = O_RDONLY | O_NOFOLLOW;
    struct stat st_buf;
    uint8_t *buf = NULL;
    size_t cap = 0u, total = 0u;
    const char *p;
    mk_status_t status = MK_OK;

#ifdef O_DIRECTORY
    dir_flags |= O_DIRECTORY;
#endif
#ifdef O_CLOEXEC
    dir_flags |= O_CLOEXEC;
    leaf_flags |= O_CLOEXEC;
#endif
#ifdef O_NONBLOCK
    leaf_flags |= O_NONBLOCK;
#endif

    if (allowed_dir == NULL || req_path == NULL || out_data == NULL || out_len == NULL ||
        allowed_dir[0] == '\0' || req_path[0] == '\0' ||
        max_bytes == 0u || max_bytes > MK_MAX_PAGE_BYTES) {
        return MK_ERR_INVALID_ARG;
    }
    *out_data = NULL;
    *out_len = 0u;

    /* Reject tilde expansion and control characters. */
    if (req_path[0] == '~') {
        return MK_ERR_SECURITY;
    }

    canon_dir = realpath(allowed_dir, NULL);
    if (canon_dir == NULL) {
        return MK_ERR_SECURITY;
    }
    canon_len = strlen(canon_dir);
    /* Trim trailing slashes on root except "/" itself. */
    while (canon_len > 1u && canon_dir[canon_len - 1u] == '/') {
        canon_dir[--canon_len] = '\0';
    }

    if (req_path[0] == '/') {
        if (canon_len == 1u && canon_dir[0] == '/') {
            rel = req_path + 1u;
        } else if (strncmp(req_path, canon_dir, canon_len) == 0 &&
                   req_path[canon_len] == '/') {
            rel = req_path + canon_len + 1u;
        } else {
            free(canon_dir);
            return MK_ERR_SECURITY;
        }
    } else {
        rel = req_path;
    }
    if (rel[0] == '\0') {
        free(canon_dir);
        return MK_ERR_SECURITY;
    }

    dir_fd = open(canon_dir, dir_flags);
    free(canon_dir);
    if (dir_fd < 0) {
        return (errno == ENOTDIR || errno == EACCES || errno == ELOOP)
                   ? MK_ERR_SECURITY
                   : MK_ERR_IO;
    }
    if (fstat(dir_fd, &st_buf) != 0 || !S_ISDIR(st_buf.st_mode)) {
        close(dir_fd);
        return MK_ERR_SECURITY;
    }

    /* Walk components relative to dir_fd with O_NOFOLLOW at every hop. */
    p = rel;
    while (*p != '\0') {
        const char *slash = strchr(p, '/');
        size_t comp_len = (slash != NULL) ? (size_t)(slash - p) : strlen(p);
        char comp[256];
        int is_last = (slash == NULL);

        if (comp_len == 0u || comp_len >= sizeof(comp)) {
            status = MK_ERR_SECURITY;
            goto cleanup;
        }
        if ((comp_len == 1u && p[0] == '.') ||
            (comp_len == 2u && p[0] == '.' && p[1] == '.')) {
            status = MK_ERR_SECURITY;
            goto cleanup;
        }
        memcpy(comp, p, comp_len);
        comp[comp_len] = '\0';

        if (!is_last) {
            int next_fd = openat(dir_fd, comp, dir_flags | O_NOFOLLOW);
            if (next_fd < 0) {
                status = (errno == ELOOP || errno == ENOTDIR || errno == EACCES)
                             ? MK_ERR_SECURITY
                             : MK_ERR_IO;
                goto cleanup;
            }
            close(dir_fd);
            dir_fd = next_fd;
            p = slash + 1u;
            if (*p == '\0') {
                /* Trailing slash refers to a directory, not a regular file. */
                status = MK_ERR_SECURITY;
                goto cleanup;
            }
        } else {
            leaf_fd = openat(dir_fd, comp, leaf_flags);
            if (leaf_fd < 0) {
                status = (errno == ELOOP || errno == EACCES || errno == EISDIR)
                             ? MK_ERR_SECURITY
                             : MK_ERR_IO;
                goto cleanup;
            }
            break;
        }
    }

    if (leaf_fd < 0) {
        status = MK_ERR_SECURITY;
        goto cleanup;
    }
    if (fstat(leaf_fd, &st_buf) != 0) {
        status = MK_ERR_IO;
        goto cleanup;
    }
    if (!S_ISREG(st_buf.st_mode)) {
        status = MK_ERR_SECURITY;
        goto cleanup;
    }
    if (st_buf.st_size < 0 || (uint64_t)st_buf.st_size > (uint64_t)max_bytes) {
        status = MK_ERR_SIZE_LIMIT;
        goto cleanup;
    }

    cap = (size_t)st_buf.st_size;
    if (cap == 0u) {
        cap = 64u;
    }
    buf = (uint8_t *)malloc(cap);
    if (buf == NULL) {
        status = MK_ERR_ALLOC;
        goto cleanup;
    }

    for (;;) {
        uint8_t chunk[16384];
        ssize_t n = read(leaf_fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            status = MK_ERR_IO;
            goto cleanup;
        }
        if (n == 0) {
            break;
        }
        if ((size_t)n > max_bytes - total) {
            status = MK_ERR_SIZE_LIMIT;
            goto cleanup;
        }
        if (total + (size_t)n > cap) {
            size_t new_cap = cap * 2u;
            uint8_t *nb;
            if (new_cap < total + (size_t)n) {
                new_cap = total + (size_t)n;
            }
            if (new_cap > max_bytes) {
                new_cap = max_bytes;
            }
            nb = (uint8_t *)realloc(buf, new_cap);
            if (nb == NULL) {
                status = MK_ERR_ALLOC;
                goto cleanup;
            }
            buf = nb;
            cap = new_cap;
        }
        memcpy(buf + total, chunk, (size_t)n);
        total += (size_t)n;
    }

    *out_data = buf;
    *out_len = total;
    buf = NULL;
    status = MK_OK;

cleanup:
    free(buf);
    if (leaf_fd >= 0) {
        close(leaf_fd);
    }
    if (dir_fd >= 0) {
        close(dir_fd);
    }
    return status;
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* MONGRELKV_IMPLEMENTATION */
#endif /* MONGRELKV_H_INCLUDED */
