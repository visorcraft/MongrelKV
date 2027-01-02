/*
 * test_mongrelkv_c.c — C11 + ASan/UBSan test & conformance suite for mongrelkv.h
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#define _XOPEN_SOURCE 700

#define MONGRELKV_IMPLEMENTATION
#include "../mongrelkv.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_tests_run = 0;
static int g_tests_failed = 0;

#define MK_ASSERT(cond) do {                                                 \
    if (!(cond)) {                                                           \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
        g_tests_failed++;                                                    \
        return;                                                              \
    }                                                                        \
} while (0)

#define MK_ASSERT_EQ_U32(a, b) do {                                          \
    uint32_t _a = (a), _b = (b);                                             \
    if (_a != _b) {                                                          \
        fprintf(stderr, "FAIL %s:%d: 0x%08x != 0x%08x (%s vs %s)\n",         \
                __FILE__, __LINE__, _a, _b, #a, #b);                         \
        g_tests_failed++;                                                    \
        return;                                                              \
    }                                                                        \
} while (0)

#define MK_ASSERT_STATUS(actual, expected) do {                              \
    mk_status_t _a = (actual), _e = (expected);                              \
    if (_a != _e) {                                                          \
        fprintf(stderr, "FAIL %s:%d: status %d (%s) != expected %d (%s)\n",  \
                __FILE__, __LINE__, (int)_a, mk_status_str(_a),              \
                (int)_e, mk_status_str(_e));                                 \
        g_tests_failed++;                                                    \
        return;                                                              \
    }                                                                        \
} while (0)

#define RUN_TEST(fn) do {                                                    \
    int _before = g_tests_failed;                                            \
    g_tests_run++;                                                           \
    fn();                                                                    \
    if (g_tests_failed == _before) {                                         \
        printf("  [PASS] %s\n", #fn);                                        \
    } else {                                                                 \
        printf("  [FAIL] %s\n", #fn);                                        \
    }                                                                        \
} while (0)

/* Deterministic LCG helper for reproducible synthetic tensors. */
static float mk_det_val(uint32_t *state, float scale) {
    *state = (*state * 1664525u) + 1013904223u;
    int32_t centered = (int32_t)((*state >> 8u) & 0xFFFFu) - 32768;
    return ((float)centered / 32768.0f) * scale;
}

static void test_crypto_crc_sha_hmac_and_security(void) {
    /* CRC32 standard check value ("123456789" -> 0xCBF43926). */
    const uint8_t check_msg[] = "123456789";
    uint32_t c1 = mk_crc32(check_msg, 9u);
    uint32_t c2 = mk_crc32_update(mk_crc32(check_msg, 4u), check_msg + 4u, 5u);
    MK_ASSERT_EQ_U32(c1, 0xCBF43926u);
    MK_ASSERT_EQ_U32(c2, 0xCBF43926u);
    MK_ASSERT_EQ_U32(mk_crc32(NULL, 0u), 0u);
    MK_ASSERT_EQ_U32(mk_crc32_update(0x12345678u, NULL, 0u), 0x12345678u);

    /* Exhaustive unaligned offset (0..7), length (0..63), and streaming parity vs bit-by-bit IEEE-802.3 reference. */
    {
        uint8_t buf[128];
        size_t off, len, i;
        for (i = 0u; i < sizeof(buf); ++i) {
            buf[i] = (uint8_t)((i * 73u + 19u) ^ (i >> 2u));
        }
        for (off = 0u; off < 8u; ++off) {
            for (len = 0u; len <= 63u; ++len) {
                uint32_t ref = 0xFFFFFFFFu;
                size_t k;
                for (k = 0u; k < len; ++k) {
                    int b;
                    ref ^= (uint32_t)buf[off + k];
                    for (b = 0; b < 8; ++b) {
                        ref = (ref & 1u) ? (0xEDB88320u ^ (ref >> 1u)) : (ref >> 1u);
                    }
                }
                ref ^= 0xFFFFFFFFu;
                MK_ASSERT_EQ_U32(mk_crc32(buf + off, len), ref);
                if (len > 1u) {
                    size_t split = (len * 3u) / 7u;
                    uint32_t inc = mk_crc32_update(0u, buf + off, split);
                    inc = mk_crc32_update(inc, buf + off + split, len - split);
                    MK_ASSERT_EQ_U32(inc, ref);
                }
            }
        }
    }

    /* SHA-256 NIST vectors: "" and "abc". */
    uint8_t digest[32];
    char hex[65];
    mk_sha256((const uint8_t *)"", 0u, digest);
    mk_hex_encode(digest, 32u, hex);
    MK_ASSERT(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);

    mk_sha256((const uint8_t *)"abc", 3u, digest);
    mk_hex_encode(digest, 32u, hex);
    MK_ASSERT(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);

    /* Streaming SHA-256 across 64-byte boundary. */
    {
        uint8_t big[197];
        uint8_t d_one[32], d_stream[32];
        mk_sha256_ctx_t ctx;
        size_t i;
        for (i = 0u; i < sizeof(big); ++i) {
            big[i] = (uint8_t)(i * 37u + 13u);
        }
        mk_sha256(big, sizeof(big), d_one);
        mk_sha256_init(&ctx);
        mk_sha256_update(&ctx, big, 17u);
        mk_sha256_update(&ctx, big + 17u, 64u);
        mk_sha256_update(&ctx, big + 81u, sizeof(big) - 81u);
        mk_sha256_final(&ctx, d_stream);
        MK_ASSERT(mk_ct_eq(d_one, d_stream, 32u) == 1);
    }

    /* RFC 4231 Test Case 2: key="Jefe", data="what do ya want for nothing?" */
    {
        const uint8_t key[] = "Jefe";
        const uint8_t msg[] = "what do ya want for nothing?";
        const char *expected = "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843";
        uint8_t mac[32];
        MK_ASSERT_STATUS(mk_hmac_sha256(key, 4u, msg, 28u, mac), MK_OK);
        mk_hex_encode(mac, 32u, hex);
        MK_ASSERT(strcmp(hex, expected) == 0);
        MK_ASSERT_STATUS(mk_hmac_sha256_verify_hex(key, 4u, msg, 28u, expected), MK_OK);
        /* Case-insensitive hex verification works; tampered nibble fails closed. */
        MK_ASSERT_STATUS(
            mk_hmac_sha256_verify_hex(key, 4u, msg, 28u,
                "5BDCC146BF60754E6A042426089575C75A003F089D2739839DEC58B964EC3843"),
            MK_OK);
        MK_ASSERT_STATUS(
            mk_hmac_sha256_verify_hex(key, 4u, msg, 28u,
                "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3842"),
            MK_ERR_HMAC_MISMATCH);
        /* Empty key fails closed. */
        MK_ASSERT_STATUS(mk_hmac_sha256(key, 0u, msg, 28u, mac), MK_ERR_INVALID_ARG);
    }

    /* RFC 4231 Test Case 6 (> 64-byte key hashed before padding). */
    {
        uint8_t long_key[131];
        const uint8_t msg[] = "Test Using Larger Than Block-Size Key - Hash Key First";
        const char *expected = "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54";
        memset(long_key, 0xAA, sizeof(long_key));
        MK_ASSERT_STATUS(
            mk_hmac_sha256_verify_hex(long_key, sizeof(long_key), msg, sizeof(msg) - 1u, expected),
            MK_OK);
    }

    /* Combined page checksum: sha256(raw || 0x01 || page) when page != NULL,
     * sha256(raw || 0x00) when page == NULL, and fail closed on (page == NULL && page_len > 0). */
    {
        const uint8_t raw[] = "hello";
        const uint8_t page[] = "world";
        const uint8_t joined_present[] = {'h','e','l','l','o', 0x01, 'w','o','r','l','d'};
        const uint8_t joined_empty[]   = {'h','e','l','l','o', 0x01};
        const uint8_t joined_absent[]  = {'h','e','l','l','o', 0x00};
        uint8_t d1[32], d2[32];
        MK_ASSERT_STATUS(mk_combined_page_checksum(raw, 5u, page, 5u, d1), MK_OK);
        mk_sha256(joined_present, sizeof(joined_present), d2);
        MK_ASSERT(mk_ct_eq(d1, d2, 32u) == 1);

        MK_ASSERT_STATUS(mk_combined_page_checksum(raw, 5u, page, 0u, d1), MK_OK);
        mk_sha256(joined_empty, sizeof(joined_empty), d2);
        MK_ASSERT(mk_ct_eq(d1, d2, 32u) == 1);

        MK_ASSERT_STATUS(mk_combined_page_checksum(raw, 5u, NULL, 0u, d1), MK_OK);
        mk_sha256(joined_absent, sizeof(joined_absent), d2);
        MK_ASSERT(mk_ct_eq(d1, d2, 32u) == 1);

        MK_ASSERT_STATUS(mk_combined_page_checksum(raw, 5u, NULL, 5u, d1), MK_ERR_INVALID_ARG);
        MK_ASSERT_STATUS(mk_combined_page_checksum(NULL, 5u, NULL, 0u, d1), MK_ERR_INVALID_ARG);
    }

    /* mk_verify_page_security positive & fail-closed negative checks. */
    {
        const uint8_t payload[] = "mongrelkv-security-payload";
        uint8_t d[32];
        char sha_hex[65];
        char sys_hex[65];
        char fp_hex[65];
        mk_security_expectations_t exp;
        mk_sha256(payload, sizeof(payload) - 1u, d);
        mk_hex_encode(d, 32u, sha_hex);
        mk_sha256((const uint8_t *)"system prompt", 13u, d);
        mk_hex_encode(d, 32u, sys_hex);
        mk_sha256((const uint8_t *)"vo-basis-v1", 11u, d);
        mk_hex_encode(d, 32u, fp_hex);

        memset(&exp, 0, sizeof(exp));
        exp.check_crc32 = 1;
        exp.expected_crc32 = mk_crc32(payload, sizeof(payload) - 1u);
        exp.expected_sha256_hex = sha_hex;
        exp.expected_system_prompt_sha256 = sys_hex;
        exp.observed_system_prompt_sha256 = sys_hex;
        exp.expected_base_fingerprint_hex = fp_hex;
        exp.observed_base_fingerprint_hex = fp_hex;
        MK_ASSERT_STATUS(mk_verify_page_security(payload, sizeof(payload) - 1u, &exp), MK_OK);

        exp.expected_crc32 ^= 1u;
        MK_ASSERT_STATUS(mk_verify_page_security(payload, sizeof(payload) - 1u, &exp), MK_ERR_CRC_MISMATCH);
        exp.expected_crc32 ^= 1u;

        exp.observed_system_prompt_sha256 = NULL;
        MK_ASSERT_STATUS(mk_verify_page_security(payload, sizeof(payload) - 1u, &exp), MK_ERR_SECURITY);
        exp.observed_system_prompt_sha256 = sys_hex;

        exp.observed_base_fingerprint_hex = sha_hex;
        MK_ASSERT_STATUS(mk_verify_page_security(payload, sizeof(payload) - 1u, &exp), MK_ERR_SECURITY);
    }
}

static void test_fp16_bf16_and_nan_inf_rejection(void) {
    float v = 0.0f;
    uint16_t bits = 0u;

    /* Smallest positive FP16 subnormal 0x0001 == 2^-24. */
    MK_ASSERT_STATUS(mk_f16_to_f32_finite(0x0001u, &v), MK_OK);
    MK_ASSERT(fabsf(v - ldexpf(1.0f, -24)) == 0.0f);
    MK_ASSERT_STATUS(mk_f32_to_f16_finite(v, &bits), MK_OK);
    MK_ASSERT(bits == 0x0001u);

    /* FP16 1.0 == 0x3C00, -2.5 == 0xC100. */
    MK_ASSERT_STATUS(mk_f32_to_f16_finite(1.0f, &bits), MK_OK);
    MK_ASSERT(bits == 0x3C00u);
    MK_ASSERT_STATUS(mk_f32_to_f16_finite(-2.5f, &bits), MK_OK);
    MK_ASSERT(bits == 0xC100u);

    /* Reject FP16 Inf/NaN and overflow. */
    MK_ASSERT_STATUS(mk_f16_to_f32_finite(0x7C00u, &v), MK_ERR_NON_FINITE);
    MK_ASSERT_STATUS(mk_f16_to_f32_finite(0xFC00u, &v), MK_ERR_NON_FINITE);
    MK_ASSERT_STATUS(mk_f16_to_f32_finite(0x7E00u, &v), MK_ERR_NON_FINITE);
    MK_ASSERT_STATUS(mk_f32_to_f16_finite(70000.0f, &bits), MK_ERR_NON_FINITE);
    MK_ASSERT_STATUS(mk_f32_to_f16_finite((float)NAN, &bits), MK_ERR_NON_FINITE);
    MK_ASSERT_STATUS(mk_f32_to_f16_finite((float)INFINITY, &bits), MK_ERR_NON_FINITE);

    /* BF16 exact roundtrip & NaN/Inf rejection. */
    MK_ASSERT_STATUS(mk_f32_to_bf16_finite(1.5f, &bits), MK_OK);
    MK_ASSERT(bits == 0x3FC0u);
    MK_ASSERT_STATUS(mk_bf16_to_f32_finite(0x3FC0u, &v), MK_OK);
    MK_ASSERT(v == 1.5f);
    MK_ASSERT_STATUS(mk_bf16_to_f32_finite(0x7F80u, &v), MK_ERR_NON_FINITE);
    MK_ASSERT_STATUS(mk_bf16_to_f32_finite(0xFF80u, &v), MK_ERR_NON_FINITE);
    MK_ASSERT_STATUS(mk_bf16_to_f32_finite(0x7FC0u, &v), MK_ERR_NON_FINITE);
    MK_ASSERT_STATUS(mk_f32_to_bf16_finite((float)NAN, &bits), MK_ERR_NON_FINITE);
}

static void test_mkkv_v1_and_v2_roundtrip_and_signed_int4_nibbles(void) {
    /* 1. Exact two's-complement int4 [-8, 7] nibble packing (low=even, high=odd). */
    {
        float vals[32];
        uint8_t *qdata = NULL, *qscales = NULL;
        size_t qd_len = 0u, qs_len = 0u;
        float out[32];
        size_t i;
        for (i = 0u; i < 32u; ++i) {
            int q = (int)(i % 16u) - 8; /* covers -8 .. +7 */
            vals[i] = (float)q;
        }
        /* Override max to 7.0 so scale == 1.0 (amax/7 == 8/7 otherwise); test exact [-7..7] + -8! */
        vals[0] = -8.0f;
        /* Direct hand-crafted scale=1.0 (0x3C00), nibbles [-8, +7, -1, +0, ...] */
        {
            uint8_t raw_packed[16];
            uint8_t raw_scale[2] = {0x00u, 0x3Cu}; /* 1.0 in FP16 LE */
            memset(raw_packed, 0, sizeof(raw_packed));
            /* byte 0: lo = -8 (0x8), hi = +7 (0x7) -> 0x78 */
            raw_packed[0] = 0x78u;
            /* byte 1: lo = -1 (0xF), hi = -2 (0xE) -> 0xEF */
            raw_packed[1] = 0xEFu;
            MK_ASSERT_STATUS(
                mk_mkkv_dequantize_tensor(raw_packed, 16u, raw_scale, 2u,
                                          MK_MKKV_QUANT_INT4_G32, 32u, out),
                MK_OK);
            MK_ASSERT(out[0] == -8.0f);
            MK_ASSERT(out[1] == 7.0f);
            MK_ASSERT(out[2] == -1.0f);
            MK_ASSERT(out[3] == -2.0f);
            MK_ASSERT(out[4] == 0.0f);
        }
        MK_ASSERT_STATUS(
            mk_mkkv_quantize_tensor(vals, 32u, MK_MKKV_QUANT_INT4_G32,
                                    &qdata, &qd_len, &qscales, &qs_len),
            MK_OK);
        MK_ASSERT(qd_len == 16u && qs_len == 2u);
        MK_ASSERT_STATUS(
            mk_mkkv_dequantize_tensor(qdata, qd_len, qscales, qs_len,
                                      MK_MKKV_QUANT_INT4_G32, 32u, out),
            MK_OK);
        mk_free(qdata);
        mk_free(qscales);
    }

    /* 2. Full Bolt E4B fa_5_11_17_23 roundtrip for v1 (bf16/int8_g32/int4_g32) & v2 (l23q8_restq4). */
    {
        const uint16_t lids[4] = {5u, 11u, 17u, 23u};
        const uint32_t n_tokens = 3u;
        const uint16_t n_kv_heads = 2u;
        const uint16_t head_dim = 512u;
        const size_t n_el = (size_t)n_tokens * (size_t)n_kv_heads * (size_t)head_dim;
        float *k_arr[4];
        float *v_arr[4];
        mk_mkkv_layer_input_t inputs[4];
        uint32_t rng = 12345u;
        size_t i, j;

        for (i = 0u; i < 4u; ++i) {
            k_arr[i] = (float *)malloc(n_el * sizeof(float));
            v_arr[i] = (float *)malloc(n_el * sizeof(float));
            MK_ASSERT(k_arr[i] != NULL && v_arr[i] != NULL);
            for (j = 0u; j < n_el; ++j) {
                k_arr[i][j] = mk_det_val(&rng, 2.0f);
                v_arr[i][j] = mk_det_val(&rng, 2.0f);
            }
            inputs[i].layer_id = lids[i];
            inputs[i].head_dim = head_dim;
            inputs[i].is_global = 1u;
            inputs[i].quant = MK_MKKV_QUANT_BF16;
            inputs[i].k_f32 = k_arr[i];
            inputs[i].v_f32 = v_arr[i];
        }

        /* v1: bf16, int8_g32, int4_g32 */
        {
            const mk_mkkv_quant_t quants[3] = {
                MK_MKKV_QUANT_BF16, MK_MKKV_QUANT_INT8_G32, MK_MKKV_QUANT_INT4_G32
            };
            const float tols[3] = {0.02f, 0.03f, 0.35f};
            size_t qi;
            for (qi = 0u; qi < 3u; ++qi) {
                uint8_t *blob = NULL;
                size_t blob_len = 0u;
                mk_mkkv_page_t parsed;
                float *dk = (float *)malloc(n_el * sizeof(float));
                float *dv = (float *)malloc(n_el * sizeof(float));
                MK_ASSERT(dk != NULL && dv != NULL);
                for (i = 0u; i < 4u; ++i) {
                    inputs[i].quant = quants[qi];
                }
                MK_ASSERT_STATUS(
                    mk_mkkv_encode_v1(MK_SCOPE_FA_5_11_17_23, quants[qi],
                                      n_tokens, n_kv_heads, inputs, 4u, 1, &blob, &blob_len),
                    MK_OK);
                MK_ASSERT(mk_detect_format(blob, blob_len) == MK_FORMAT_MKKV);
                MK_ASSERT_STATUS(mk_mkkv_parse(blob, blob_len, 1, &parsed), MK_OK);
                MK_ASSERT(parsed.version == MK_MKKV_VERSION_V1);
                MK_ASSERT(parsed.is_mixed_v2 == 0u);
                MK_ASSERT(parsed.n_layers == 4u);
                for (i = 0u; i < 4u; ++i) {
                    MK_ASSERT_STATUS(mk_mkkv_dequantize_layer(&parsed, i, dk, dv, n_el), MK_OK);
                    for (j = 0u; j < n_el; ++j) {
                        MK_ASSERT(fabsf(dk[j] - k_arr[i][j]) <= tols[qi]);
                        MK_ASSERT(fabsf(dv[j] - v_arr[i][j]) <= tols[qi]);
                    }
                }
                mk_mkkv_page_free(&parsed);
                mk_free(blob);
                free(dk);
                free(dv);
            }
        }

        /* v2 mixed l23q8_restq4: layers 5,11,17 = int4_g32; layer 23 = int8_g32 */
        {
            uint8_t *blob = NULL;
            size_t blob_len = 0u;
            mk_mkkv_page_t parsed;
            float *dk = (float *)malloc(n_el * sizeof(float));
            float *dv = (float *)malloc(n_el * sizeof(float));
            MK_ASSERT(dk != NULL && dv != NULL);
            inputs[0].quant = MK_MKKV_QUANT_INT4_G32;
            inputs[1].quant = MK_MKKV_QUANT_INT4_G32;
            inputs[2].quant = MK_MKKV_QUANT_INT4_G32;
            inputs[3].quant = MK_MKKV_QUANT_INT8_G32;
            MK_ASSERT_STATUS(
                mk_mkkv_encode_v2(MK_SCOPE_FA_5_11_17_23,
                                  n_tokens, n_kv_heads, inputs, 4u, 1, &blob, &blob_len),
                MK_OK);
            MK_ASSERT_STATUS(mk_mkkv_parse(blob, blob_len, 1, &parsed), MK_OK);
            MK_ASSERT(parsed.version == MK_MKKV_VERSION_V2);
            MK_ASSERT(parsed.is_mixed_v2 == 1u);
            MK_ASSERT(parsed.group_size == 0u);
            MK_ASSERT(parsed.layers[0].quant == MK_MKKV_QUANT_INT4_G32);
            MK_ASSERT(parsed.layers[3].quant == MK_MKKV_QUANT_INT8_G32);
            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer(&parsed, 3u, dk, dv, n_el), MK_OK);
            for (j = 0u; j < n_el; ++j) {
                MK_ASSERT(fabsf(dk[j] - k_arr[3][j]) <= 0.03f);
            }
            mk_mkkv_page_free(&parsed);
            mk_free(blob);
            free(dk);
            free(dv);
        }

        for (i = 0u; i < 4u; ++i) {
            free(k_arr[i]);
            free(v_arr[i]);
        }
    }
}

static void test_mhsp_v1_v2_and_subnormal_tail_quant(void) {
    /* 1. Recurrent Int8Group32 tail group (< 32), subnormal clamp (0x0001), zero canonicalization. */
    {
        float vals[37];
        uint8_t *enc = NULL;
        size_t enc_len = 0u;
        float dec[37];
        size_t i;
        /* Group 0 (32 elements): weak values ~ 2^-20 -> raw_scale = 2^-20/127 < 2^-24 -> clamps to 0x0001! */
        for (i = 0u; i < 32u; ++i) {
            vals[i] = (i == 0u) ? ldexpf(1.0f, -20) : 0.0f;
        }
        /* Group 1 (5 tail elements): all < 2^-25 -> canonical zero block (scale=0, q=0). */
        for (i = 32u; i < 37u; ++i) {
            vals[i] = ldexpf(1.0f, -27);
        }
        MK_ASSERT_STATUS(
            mk_hybrid_recurrent_encode(vals, 37u, MK_RECURRENT_INT8_G32, &enc, &enc_len),
            MK_OK);
        /* 2 groups: (2 + 32) + (2 + 5) = 41 bytes */
        MK_ASSERT(enc_len == 41u);
        MK_ASSERT(enc[0] == 0x01u && enc[1] == 0x00u); /* 0x0001 subnormal clamp */
        MK_ASSERT(enc[34] == 0x00u && enc[35] == 0x00u); /* canonical zero tail block */
        MK_ASSERT_STATUS(
            mk_hybrid_recurrent_decode(enc, enc_len, 37u, MK_RECURRENT_INT8_G32, dec),
            MK_OK);
        MK_ASSERT(dec[0] > 0.0f && fabsf(dec[0] - ldexpf(1.0f, -20)) < ldexpf(1.0f, -23));
        for (i = 32u; i < 37u; ++i) {
            MK_ASSERT(dec[i] == 0.0f);
        }

        /* Adversarial Int8Group32 corruptions must fail closed: */
        /* (a) negative scale */
        enc[1] = 0x80u;
        MK_ASSERT_STATUS(
            mk_hybrid_recurrent_decode(enc, enc_len, 37u, MK_RECURRENT_INT8_G32, dec),
            MK_ERR_BAD_QUANT);
        enc[1] = 0x00u;
        /* (b) q == -128 (0x80) */
        enc[2] = 0x80u;
        MK_ASSERT_STATUS(
            mk_hybrid_recurrent_decode(enc, enc_len, 37u, MK_RECURRENT_INT8_G32, dec),
            MK_ERR_BAD_QUANT);
        enc[2] = 0x10u;
        /* (c) scale == 0 with non-zero q */
        enc[36] = 0x01u;
        MK_ASSERT_STATUS(
            mk_hybrid_recurrent_decode(enc, enc_len, 37u, MK_RECURRENT_INT8_G32, dec),
            MK_ERR_BAD_QUANT);
        mk_free(enc);
    }

    /* 2. Full MHSP v1 (FP32) & v2 (Int8Group32, BF16) roundtrip with QSA + GDN + PLE + MTP. */
    {
        mk_mhsp_page_t page;
        mk_mhsp_layer_t layers[3];
        uint8_t k_f16[4u * 2u * 64u * 2u];
        uint8_t v_f16[4u * 2u * 64u * 2u];
        float idx_ring[64u * 8u];
        float idx_pool[1u * 8u];
        float gdn_conv[2u * (2u * 2u * 4u + 2u * 8u)];
        float gdn_state[2u * 8u * 4u];
        float ple_conv[2u * 2u * 2u * 16u];
        int32_t tok_hist[4] = {10, 20, 30, 40};
        float nextn[2u * 16u];
        uint32_t rng = 999u;
        size_t i;

        memset(&page, 0, sizeof(page));
        memset(layers, 0, sizeof(layers));
        memcpy(page.envelope.magic, "MHSP", 4u);
        page.envelope.n_pos = 4u;
        page.envelope.tmax = 64u;
        memset(page.envelope.model_fingerprint, 0x11, 32u);
        memset(page.envelope.tokenizer_fingerprint, 0x22, 32u);
        memset(page.envelope.adapter_fingerprint, 0x33, 32u);
        {
            uint8_t tok_le[16];
            size_t ti;
            for (ti = 0u; ti < 4u; ++ti) {
                uint32_t tu = (uint32_t)tok_hist[ti];
                tok_le[ti * 4u + 0u] = (uint8_t)(tu & 0xFFu);
                tok_le[ti * 4u + 1u] = (uint8_t)((tu >> 8u) & 0xFFu);
                tok_le[ti * 4u + 2u] = (uint8_t)((tu >> 16u) & 0xFFu);
                tok_le[ti * 4u + 3u] = (uint8_t)((tu >> 24u) & 0xFFu);
            }
            mk_sha256(tok_le, sizeof(tok_le), page.envelope.prefix_token_sha256);
        }

        page.header.hidden = 16u;
        page.header.n_layers = 2u;
        page.header.n_qsa = 1u;
        page.header.n_gdn = 1u;
        page.header.n_kv_heads = 2u;
        page.header.head_dim = 64u;
        page.header.idx_hd = 8u;
        page.header.idx_kpool = 4u;
        page.header.ple_index = 0u;
        page.header.hc = 2u;
        page.header.gdn_nk = 2u;
        page.header.gdn_nv = 2u;
        page.header.gdn_dk = 4u;
        page.header.gdn_dv = 8u; /* non-square DK != DV verifying [NV, DV, DK] */
        page.header.gdn_dconv = 3u;
        page.header.ple_conv_k = 3u;
        page.header.ple_ngram = 2u;
        page.header.vocab = 1024u;
        page.header.kv_type = MK_HYBRID_KV_F16;
        page.header.has_mtp = 1u;
        page.header.enable_thinking = 0u;
        page.header.reserved = 0u;

        for (i = 0u; i < sizeof(k_f16) / 2u; ++i) {
            uint16_t b = 0u;
            MK_ASSERT_STATUS(mk_f32_to_f16_finite(mk_det_val(&rng, 1.0f), &b), MK_OK);
            k_f16[i * 2u] = (uint8_t)(b & 0xFFu);
            k_f16[i * 2u + 1u] = (uint8_t)(b >> 8u);
            MK_ASSERT_STATUS(mk_f32_to_f16_finite(mk_det_val(&rng, 1.0f), &b), MK_OK);
            v_f16[i * 2u] = (uint8_t)(b & 0xFFu);
            v_f16[i * 2u + 1u] = (uint8_t)(b >> 8u);
        }
        for (i = 0u; i < 64u * 8u; ++i) idx_ring[i] = mk_det_val(&rng, 1.0f);
        for (i = 0u; i < 8u; ++i) idx_pool[i] = mk_det_val(&rng, 1.0f);
        for (i = 0u; i < sizeof(gdn_conv) / sizeof(float); ++i) gdn_conv[i] = mk_det_val(&rng, 1.0f);
        for (i = 0u; i < sizeof(gdn_state) / sizeof(float); ++i) gdn_state[i] = mk_det_val(&rng, 2.0f);
        for (i = 0u; i < sizeof(ple_conv) / sizeof(float); ++i) ple_conv[i] = mk_det_val(&rng, 1.0f);
        for (i = 0u; i < sizeof(nextn) / sizeof(float); ++i) nextn[i] = mk_det_val(&rng, 1.0f);

        /* Row 0: QSA layer 0 */
        layers[0].row.layer_id = 0u;
        layers[0].row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
        layers[0].row.presence = MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER;
        layers[0].row.pool_stride = 4u;
        layers[0].row.n_pool = 1u;
        layers[0].k_bytes = k_f16;
        layers[0].v_bytes = v_f16;
        layers[0].kv_bytes_len = sizeof(k_f16);
        layers[0].indexer_ring = idx_ring;
        layers[0].indexer_ring_len = 64u * 8u;
        layers[0].indexer_pooled_keys = idx_pool;
        layers[0].indexer_pooled_len = 8u;

        /* Row 1: GDN layer 1 */
        layers[1].row.layer_id = 1u;
        layers[1].row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
        layers[1].row.presence = MK_MHSP_PRESENCE_CONV | MK_MHSP_PRESENCE_GDN;
        layers[1].row.pool_stride = 4u;
        layers[1].row.n_pool = 1u;
        layers[1].gdn_conv_state = gdn_conv;
        layers[1].gdn_conv_len = sizeof(gdn_conv) / sizeof(float);
        layers[1].gdn_state = gdn_state;
        layers[1].gdn_state_len = sizeof(gdn_state) / sizeof(float);

        /* Row 2: MTP layer (layer_id == n_layers == 2) */
        layers[2].row.layer_id = 2u;
        layers[2].row.layer_type = MK_MHSP_LAYER_TYPE_MTP;
        layers[2].row.presence = MK_MHSP_PRESENCE_KV;
        layers[2].row.pool_stride = 4u;
        layers[2].row.n_pool = 1u;
        layers[2].k_bytes = k_f16;
        layers[2].v_bytes = v_f16;
        layers[2].kv_bytes_len = sizeof(k_f16);

        page.layers = layers;
        page.n_layer_rows = 3u;
        page.ple_conv = ple_conv;
        page.ple_conv_len = sizeof(ple_conv) / sizeof(float);
        page.tok_hist = tok_hist;
        page.tok_hist_len = 4u;
        page.last_h_nextn = nextn;
        page.last_h_nextn_len = sizeof(nextn) / sizeof(float);

        {
            const mk_hybrid_recurrent_quant_t qs[3] = {
                MK_RECURRENT_FP32, MK_RECURRENT_INT8_G32, MK_RECURRENT_BF16
            };
            size_t qi;
            size_t len_v1 = 0u, len_v2 = 0u;
            for (qi = 0u; qi < 3u; ++qi) {
                uint8_t *bytes = NULL;
                size_t blen = 0u;
                mk_mhsp_page_t dec;
                MK_ASSERT_STATUS(mk_mhsp_encode(&page, qs[qi], &bytes, &blen), MK_OK);
                if (qi == 0u) len_v1 = blen;
                if (qi == 1u) len_v2 = blen;
                MK_ASSERT(mk_detect_format(bytes, blen) == MK_FORMAT_MHSP);
                MK_ASSERT_STATUS(mk_mhsp_decode(bytes, blen, &dec), MK_OK);
                MK_ASSERT(dec.envelope.recurrent_quant == qs[qi]);
                MK_ASSERT(dec.n_layer_rows == 3u);
                MK_ASSERT(memcmp(dec.layers[0].k_bytes, k_f16, sizeof(k_f16)) == 0);
                MK_ASSERT(memcmp(dec.ple_conv, ple_conv, sizeof(ple_conv)) == 0);
                MK_ASSERT(memcmp(dec.tok_hist, tok_hist, sizeof(tok_hist)) == 0);
                MK_ASSERT(memcmp(dec.last_h_nextn, nextn, sizeof(nextn)) == 0);
                for (i = 0u; i < dec.layers[1].gdn_state_len; ++i) {
                    float tol = (qs[qi] == MK_RECURRENT_FP32) ? 0.0f : 0.025f;
                    MK_ASSERT(fabsf(dec.layers[1].gdn_state[i] - gdn_state[i]) <= tol);
                }
                /* Envelope fingerprint & full 4-digest serving-contract verification */
                MK_ASSERT_STATUS(
                    mk_hybrid_envelope_verify_fingerprints(
                        &dec.envelope, page.envelope.model_fingerprint,
                        page.envelope.tokenizer_fingerprint, page.envelope.adapter_fingerprint),
                    MK_OK);
                MK_ASSERT_STATUS(
                    mk_hybrid_envelope_verify_serving_contract(
                        &dec.envelope, page.envelope.model_fingerprint,
                        page.envelope.tokenizer_fingerprint, page.envelope.adapter_fingerprint,
                        page.envelope.prefix_token_sha256),
                    MK_OK);
                MK_ASSERT_STATUS(
                    mk_hybrid_envelope_verify_serving_contract(
                        &dec.envelope, page.envelope.model_fingerprint,
                        page.envelope.tokenizer_fingerprint, page.envelope.adapter_fingerprint,
                        page.envelope.model_fingerprint),
                    MK_ERR_DIGEST_MISMATCH);
                MK_ASSERT_STATUS(
                    mk_hybrid_envelope_verify_serving_contract(
                        &dec.envelope, page.envelope.model_fingerprint,
                        page.envelope.tokenizer_fingerprint, NULL,
                        page.envelope.prefix_token_sha256),
                    MK_ERR_SECURITY);
                MK_ASSERT_STATUS(
                    mk_hybrid_envelope_verify_fingerprints(
                        &dec.envelope, page.envelope.tokenizer_fingerprint,
                        page.envelope.tokenizer_fingerprint, NULL),
                    MK_ERR_DIGEST_MISMATCH);
                mk_mhsp_page_free(&dec);
                mk_free(bytes);
            }
            MK_ASSERT(len_v2 < len_v1);

            /* Encoder fail-closed checks: invalid quant enum & orphan K/V buffer. */
            {
                uint8_t *bad_b = NULL;
                size_t bad_l = 0u;
                MK_ASSERT_STATUS(
                    mk_mhsp_encode(&page, (mk_hybrid_recurrent_quant_t)99, &bad_b, &bad_l),
                    MK_ERR_BAD_QUANT);
                MK_ASSERT(bad_b == NULL && bad_l == 0u);

                /* Orphan K pointer on a layer whose presence bit is clear MUST fail closed! */
                layers[1].k_bytes = k_f16;
                MK_ASSERT_STATUS(
                    mk_mhsp_encode(&page, MK_RECURRENT_FP32, &bad_b, &bad_l),
                    MK_ERR_BAD_HEADER);
                layers[1].k_bytes = NULL;

                /* MTP row with INDEXER presence bit is forbidden (spec/MHSP-v2.md §4.1). */
                layers[2].row.presence = MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER;
                layers[2].indexer_ring = idx_ring;
                layers[2].indexer_ring_len = 64u * 8u;
                layers[2].indexer_pooled_keys = idx_pool;
                layers[2].indexer_pooled_len = 8u;
                MK_ASSERT_STATUS(
                    mk_mhsp_encode(&page, MK_RECURRENT_FP32, &bad_b, &bad_l),
                    MK_ERR_BAD_HEADER);
                layers[2].row.presence = MK_MHSP_PRESENCE_KV;
                layers[2].indexer_ring = NULL;
                layers[2].indexer_ring_len = 0u;
                layers[2].indexer_pooled_keys = NULL;
                layers[2].indexer_pooled_len = 0u;

                /* GDN row with pool_stride > 64 (and INDEXER bit clear) MUST be accepted. */
                layers[1].row.pool_stride = 128u;
                layers[1].row.n_pool = 0u;
                {
                    uint8_t *ok_b = NULL;
                    size_t ok_l = 0u;
                    mk_mhsp_page_t ok_dec;
                    MK_ASSERT_STATUS(mk_mhsp_encode(&page, MK_RECURRENT_FP32, &ok_b, &ok_l), MK_OK);
                    MK_ASSERT_STATUS(mk_mhsp_decode(ok_b, ok_l, &ok_dec), MK_OK);
                    MK_ASSERT(ok_dec.layers[1].row.pool_stride == 128u);
                    mk_mhsp_page_free(&ok_dec);
                    mk_free(ok_b);
                }
                layers[1].row.pool_stride = 4u;
                layers[1].row.n_pool = 1u;
            }
        }
    }
}

static void test_chsp_v1_v2_roundtrip_and_pure_nope(void) {
    mk_chsp_page_t page;
    mk_chsp_mamba_layer_t mamba[2];
    mk_chsp_attn_layer_t attn[1];
    float conv0[2u * (8u + 2u * 1u * 4u)];
    float conv1[2u * (8u + 2u * 1u * 4u)];
    float ssm0[2u * 4u * 4u];
    float ssm1[2u * 4u * 4u];
    /* Q8_0: head_dim=64 -> 2 blocks/head * 34 bytes = 68 B/head; 4 pos * 2 heads = 544 B */
    uint8_t k_q8[4u * 2u * 68u];
    uint8_t v_q8[4u * 2u * 68u];
    float last_h[16];
    uint8_t contract[] = "engine_post_rope";
    uint8_t pattern[] = "MMA";
    uint32_t rng = 777u;
    size_t i;

    memset(&page, 0, sizeof(page));
    memset(mamba, 0, sizeof(mamba));
    memset(attn, 0, sizeof(attn));
    memcpy(page.envelope.magic, "CHSP", 4u);
    page.envelope.n_pos = 4u;
    page.envelope.tmax = 128u;
    memset(page.envelope.model_fingerprint, 0xA1, 32u);
    memset(page.envelope.tokenizer_fingerprint, 0xB2, 32u);
    memset(page.envelope.adapter_fingerprint, 0xC3, 32u);
    memset(page.envelope.prefix_token_sha256, 0xD4, 32u);

    page.header.hidden = 16u;
    page.header.n_mamba = 2u;
    page.header.n_attn = 1u;
    page.header.n_heads = 4u;
    page.header.n_kv_heads = 2u;
    page.header.head_dim = 64u;
    page.header.rope_dim = 0u; /* Pure NoPE (Cascade 3)! */
    page.header.ssm_conv_kernel = 3u;
    page.header.ssm_inner_size = 8u;
    page.header.ssm_n_groups = 1u;
    page.header.ssm_state_size = 4u;
    page.header.ssm_n_heads = 2u;
    page.header.ssm_head_dim = 4u;
    page.header.kv_type = MK_HYBRID_KV_Q8_0;
    page.header.last_hidden_valid = 1u;
    page.header.position_contract = contract;
    page.header.position_contract_len = (uint16_t)(sizeof(contract) - 1u);
    page.header.layer_pattern = pattern;
    page.header.layer_pattern_len = (uint16_t)(sizeof(pattern) - 1u);

    for (i = 0u; i < sizeof(conv0) / sizeof(float); ++i) {
        conv0[i] = mk_det_val(&rng, 1.0f);
        conv1[i] = mk_det_val(&rng, 1.0f);
    }
    for (i = 0u; i < sizeof(ssm0) / sizeof(float); ++i) {
        ssm0[i] = mk_det_val(&rng, 2.0f);
        ssm1[i] = mk_det_val(&rng, 2.0f);
    }
    for (i = 0u; i < sizeof(k_q8); i += 34u) {
        k_q8[i] = 0x00u; k_q8[i + 1u] = 0x38u; /* 0.5 in FP16 LE */
        v_q8[i] = 0x00u; v_q8[i + 1u] = 0x38u;
        memset(k_q8 + i + 2u, 3, 32u);
        memset(v_q8 + i + 2u, (uint8_t)(int8_t)-2, 32u);
    }
    for (i = 0u; i < 16u; ++i) last_h[i] = mk_det_val(&rng, 1.0f);

    mamba[0].conv_state = conv0; mamba[0].conv_len = sizeof(conv0) / sizeof(float);
    mamba[0].ssm_state  = ssm0;  mamba[0].ssm_len  = sizeof(ssm0) / sizeof(float);
    mamba[1].conv_state = conv1; mamba[1].conv_len = sizeof(conv1) / sizeof(float);
    mamba[1].ssm_state  = ssm1;  mamba[1].ssm_len  = sizeof(ssm1) / sizeof(float);
    attn[0].k_bytes = k_q8; attn[0].v_bytes = v_q8; attn[0].kv_bytes_len = sizeof(k_q8);

    page.mamba_layers = mamba;
    page.n_mamba_layers = 2u;
    page.attn_layers = attn;
    page.n_attn_layers = 1u;
    page.last_hidden = last_h;
    page.last_hidden_len = 16u;

    {
        uint8_t *v1 = NULL, *v2 = NULL;
        size_t v1_len = 0u, v2_len = 0u;
        mk_chsp_page_t dec1, dec2;
        float dq_k[4u * 2u * 64u];

        MK_ASSERT_STATUS(mk_chsp_encode(&page, MK_RECURRENT_FP32, &v1, &v1_len), MK_OK);
        MK_ASSERT_STATUS(mk_chsp_encode(&page, MK_RECURRENT_INT8_G32, &v2, &v2_len), MK_OK);
        MK_ASSERT(v2_len < v1_len);
        MK_ASSERT(mk_detect_format(v2, v2_len) == MK_FORMAT_CHSP);

        MK_ASSERT_STATUS(mk_chsp_decode(v1, v1_len, &dec1), MK_OK);
        MK_ASSERT_STATUS(mk_chsp_decode(v2, v2_len, &dec2), MK_OK);
        MK_ASSERT(dec2.header.rope_dim == 0u);
        MK_ASSERT(dec2.header.layer_pattern_len == 3u);
        MK_ASSERT(memcmp(dec2.header.layer_pattern, "MMA", 3u) == 0);
        MK_ASSERT(memcmp(dec1.mamba_layers[0].ssm_state, ssm0, sizeof(ssm0)) == 0);
        for (i = 0u; i < dec2.mamba_layers[0].ssm_len; ++i) {
            MK_ASSERT(fabsf(dec2.mamba_layers[0].ssm_state[i] - ssm0[i]) <= 0.025f);
        }
        /* Q8_0 attention KV dequant: 3 * 0.5 == 1.5 */
        MK_ASSERT_STATUS(
            mk_hybrid_kv_dequantize(dec2.attn_layers[0].k_bytes, dec2.attn_layers[0].kv_bytes_len,
                                    dec2.header.kv_type, dec2.envelope.n_pos,
                                    dec2.header.n_kv_heads, dec2.header.head_dim,
                                    dq_k, sizeof(dq_k) / sizeof(float)),
            MK_OK);
        MK_ASSERT(dq_k[0] == 1.5f && dq_k[511] == 1.5f);

        /* Reject kv_type == 2 (F32) in CHSP */
        v2[MK_HYBRID_ENVELOPE_BYTES + 52u] = MK_CHSP_KV_F32_REJECTED;
        {
            mk_chsp_page_t bad;
            MK_ASSERT_STATUS(mk_chsp_decode(v2, v2_len, &bad), MK_ERR_BAD_QUANT);
        }

        mk_chsp_page_free(&dec1);
        mk_chsp_page_free(&dec2);
        mk_free(v1);
        mk_free(v2);
    }
}

static void test_rope_rebasing_all_styles_and_guards(void) {
    /* 1. Proportional partial RoPE (Gemma4/Bolt: head_dim=512, rope_dim=128, base=1e6). */
    {
        float orig[512], cur[512], direct[512];
        mk_rope_params_t p;
        uint32_t rng = 42u;
        size_t i;
        for (i = 0u; i < 512u; ++i) {
            orig[i] = mk_det_val(&rng, 2.0f);
        }
        memcpy(cur, orig, sizeof(orig));
        memcpy(direct, orig, sizeof(orig));

        memset(&p, 0, sizeof(p));
        p.style = MK_ROPE_PROPORTIONAL;
        p.head_dim = 512u;
        p.rope_dim = 128u;
        p.rope_base = 1000000.0;
        p.freq_scale = 1.0;

        /* Group composition: R(+17) then R(+29) == R(+46) */
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(cur, 1u, 17, &p), MK_OK);
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(cur, 1u, 29, &p), MK_OK);
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(direct, 1u, 46, &p), MK_OK);
        for (i = 0u; i < 512u; ++i) {
            MK_ASSERT(fabsf(cur[i] - direct[i]) < 1e-5f);
        }
        /* Unrotated dimensions [64..255] and [320..511] are bit-identical! */
        for (i = 64u; i < 256u; ++i) {
            MK_ASSERT(memcmp(&direct[i], &orig[i], sizeof(float)) == 0);
            MK_ASSERT(memcmp(&direct[256u + i], &orig[256u + i], sizeof(float)) == 0);
        }
        /* Inverse R(-46) returns to orig */
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(direct, 1u, -46, &p), MK_OK);
        for (i = 0u; i < 512u; ++i) {
            MK_ASSERT(fabsf(direct[i] - orig[i]) < 1e-5f);
        }
        /* Post-RoPE K-norm guard fails closed on delta != 0, allows delta == 0 */
        p.has_k_norm_after_rope = 1;
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(direct, 1u, 0, &p), MK_OK);
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(direct, 1u, 5, &p), MK_ERR_UNSUPPORTED);
    }

    /* 2. NeoX, NORM, and pure NoPE styles + NaN rejection */
    {
        float v[64], v_copy[64];
        mk_rope_params_t p;
        size_t i;
        for (i = 0u; i < 64u; ++i) v[i] = (float)(i + 1u) * 0.1f;

        memset(&p, 0, sizeof(p));
        p.head_dim = 64u; p.rope_dim = 32u; p.rope_base = 10000.0; p.freq_scale = 1.0;

        p.style = MK_ROPE_NEOX;
        memcpy(v_copy, v, sizeof(v));
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(v_copy, 1u, 11, &p), MK_OK);
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(v_copy, 1u, -11, &p), MK_OK);
        for (i = 0u; i < 64u; ++i) MK_ASSERT(fabsf(v_copy[i] - v[i]) < 1e-5f);

        p.style = MK_ROPE_NORM;
        memcpy(v_copy, v, sizeof(v));
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(v_copy, 1u, 13, &p), MK_OK);
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(v_copy, 1u, -13, &p), MK_OK);
        for (i = 0u; i < 64u; ++i) MK_ASSERT(fabsf(v_copy[i] - v[i]) < 1e-5f);

        p.style = MK_ROPE_NONE;
        p.rope_dim = 0u;
        memcpy(v_copy, v, sizeof(v));
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(v_copy, 1u, 99, &p), MK_OK);
        MK_ASSERT(memcmp(v_copy, v, sizeof(v)) == 0);

        v_copy[7] = (float)NAN;
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(v_copy, 1u, 0, &p), MK_ERR_NON_FINITE);
    }

    /* 3. Post-rotation FP32 overflow to Inf must fail closed atomically (no partial writes!). */
    {
        /* Vector 0 is normal; Vector 1 rotates (3e38, 3e38) by delta=1 -> > FLT_MAX (Inf). */
        float keys[8] = {
            1.0f, 2.0f, 3.0f, 4.0f,
            3.0e38f, 0.0f, 3.0e38f, 0.0f
        };
        float orig[8];
        mk_rope_params_t p;
        memcpy(orig, keys, sizeof(orig));
        memset(&p, 0, sizeof(p));
        p.style = MK_ROPE_PROPORTIONAL;
        p.head_dim = 4u;
        p.rope_dim = 4u;
        p.rope_base = 10000.0;
        p.freq_scale = 1.0;

        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32(keys, 2u, 1, &p), MK_ERR_NON_FINITE);
        /* Vector 0 AND Vector 1 must remain 100% untouched! */
        MK_ASSERT(memcmp(keys, orig, sizeof(orig)) == 0);

        /* Checked buffer bounds, YaRN ext_factor, per-pair freq_factors, and 2^53-1 delta ceiling. */
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32_checked(keys, 7u, 2u, 1, &p), MK_ERR_BUFFER_TOO_SMALL);
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32_checked(keys, 8u, 2u, MK_ROPE_MAX_DELTA_POS + 1, &p), MK_ERR_BAD_HEADER);
        p.ext_factor = 1.0;
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32_checked(keys, 8u, 2u, 1, &p), MK_ERR_UNSUPPORTED);
        p.ext_factor = 0.0;
        {
            double ff[2] = {2.0, 4.0};
            float v_ff[4] = {1.0f, -0.5f, 0.25f, 0.75f};
            float v_ff_orig[4];
            memcpy(v_ff_orig, v_ff, sizeof(v_ff));
            p.freq_factors = ff;
            p.freq_factors_len = 2u;
            MK_ASSERT_STATUS(mk_rope_rebase_keys_f32_checked(v_ff, 4u, 1u, 7, &p), MK_OK);
            MK_ASSERT_STATUS(mk_rope_rebase_keys_f32_checked(v_ff, 4u, 1u, -7, &p), MK_OK);
            MK_ASSERT(fabsf(v_ff[0] - v_ff_orig[0]) < 1e-5f);
            p.freq_factors_len = 1u; /* wrong length fails closed */
            MK_ASSERT_STATUS(mk_rope_rebase_keys_f32_checked(v_ff, 4u, 1u, 7, &p), MK_ERR_BAD_HEADER);
        }
        /* NoPE / rope_dim == 0 MUST still validate rope_base, freq_scale, k_norm, and ext_factor! */
        memset(&p, 0, sizeof(p));
        p.style = MK_ROPE_NONE;
        p.head_dim = 4u;
        p.rope_dim = 2u;
        p.rope_base = 10000.0;
        p.freq_scale = 1.0;
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32_checked(keys, 8u, 2u, 0, &p), MK_ERR_BAD_HEADER);

        p.rope_dim = 0u;
        p.rope_base = 0.5;
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32_checked(keys, 8u, 2u, 8, &p), MK_ERR_BAD_HEADER);
        p.rope_base = 10000.0;
        p.freq_scale = -1.0;
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32_checked(keys, 8u, 2u, 8, &p), MK_ERR_BAD_HEADER);
        p.freq_scale = 1.0;
        p.has_k_norm_after_rope = 1;
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32_checked(keys, 8u, 2u, 8, &p), MK_ERR_UNSUPPORTED);
        p.has_k_norm_after_rope = 0;
        p.ext_factor = 1.0;
        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32_checked(keys, 8u, 2u, 8, &p), MK_ERR_UNSUPPORTED);
    }
}

static void test_adversarial_negatives_fail_closed(void) {
    mk_mkkv_page_t mpage;
    mk_mhsp_page_t hpage;
    mk_chsp_page_t cpage;
    uint8_t buf[256];

    /* Error-path output zeroing: stale pointers are reset even on NULL input args. */
    memset(&mpage, 0xA5, sizeof(mpage));
    MK_ASSERT_STATUS(mk_mkkv_parse(NULL, 0u, 1, &mpage), MK_ERR_INVALID_ARG);
    MK_ASSERT(mpage.layers == NULL && mpage.n_layers == 0u);
    mk_mkkv_page_free(&mpage);

    memset(&hpage, 0xA5, sizeof(hpage));
    MK_ASSERT_STATUS(mk_mhsp_decode(NULL, 0u, &hpage), MK_ERR_INVALID_ARG);
    MK_ASSERT(hpage.layers == NULL && hpage.tok_hist == NULL);
    mk_mhsp_page_free(&hpage);

    memset(&cpage, 0xA5, sizeof(cpage));
    MK_ASSERT_STATUS(mk_chsp_decode(NULL, 0u, &cpage), MK_ERR_INVALID_ARG);
    MK_ASSERT(cpage.mamba_layers == NULL && cpage.last_hidden == NULL);
    mk_chsp_page_free(&cpage);

    {
        uint8_t *stale_ptr = buf;
        size_t stale_len = 999u;
        MK_ASSERT_STATUS(mk_read_file_confined(NULL, "x", 16u, &stale_ptr, &stale_len), MK_ERR_INVALID_ARG);
        MK_ASSERT(stale_ptr == NULL && stale_len == 0u);
    }

    /* Bad magic, truncated header, bad version, non-zero flags */
    memset(buf, 0, sizeof(buf));
    MK_ASSERT_STATUS(mk_mkkv_parse(buf, 4u, 1, &mpage), MK_ERR_TRUNCATED);
    MK_ASSERT_STATUS(mk_mkkv_parse(buf, 20u, 1, &mpage), MK_ERR_BAD_MAGIC);
    memcpy(buf, "MKKV", 4u);
    buf[4] = 99u; /* bad version */
    buf[6] = (uint8_t)MK_SCOPE_DONOR_23_ONLY;
    buf[10] = 2u; buf[12] = 1u; buf[16] = 1u;
    MK_ASSERT_STATUS(mk_mkkv_parse(buf, 20u, 1, &mpage), MK_ERR_UNSUPPORTED_VERSION);
    buf[4] = 1u; buf[18] = 1u; /* non-zero flags */
    MK_ASSERT_STATUS(mk_mkkv_parse(buf, 20u, 1, &mpage), MK_ERR_BAD_FLAGS);

    /* MKKV v2 with quant_id != 0xFF rejected */
    buf[4] = 2u; buf[7] = 1u; buf[18] = 0u;
    MK_ASSERT_STATUS(mk_mkkv_parse(buf, 20u, 1, &mpage), MK_ERR_BAD_QUANT);

    /* Hybrid envelope: enable_thinking=1 fails closed */
    memset(buf, 0, sizeof(buf));
    memcpy(buf, "MHSP", 4u);
    buf[4] = 1u; /* v1 */
    buf[6] = 1u; /* enable_thinking = 1 */
    buf[8] = (uint8_t)(MK_HYBRID_ENVELOPE_BYTES + MK_MHSP_FIXED_HEADER_BYTES);
    buf[16] = 1u; buf[20] = 1u;
    MK_ASSERT_STATUS(mk_mhsp_decode(buf, sizeof(buf), &hpage), MK_ERR_BAD_FLAGS);

    /* CHSP v2 without recurrent quant flag fails closed */
    memcpy(buf, "CHSP", 4u);
    buf[4] = 2u; /* v2 */
    buf[6] = 0u; /* missing quant flag */
    MK_ASSERT_STATUS(mk_chsp_decode(buf, sizeof(buf), &cpage), MK_ERR_BAD_QUANT);

    /* MKKV BF16 NaN inside valid page rejected on parse! */
    {
        float zeros[512u * 2u];
        mk_mkkv_layer_input_t in;
        uint8_t *blob = NULL;
        size_t blen = 0u;
        memset(zeros, 0, sizeof(zeros));
        in.layer_id = 23u; in.head_dim = 512u; in.is_global = 1u;
        in.quant = MK_MKKV_QUANT_BF16; in.k_f32 = zeros; in.v_f32 = zeros;
        MK_ASSERT_STATUS(
            mk_mkkv_encode_v1(MK_SCOPE_DONOR_23_ONLY, MK_MKKV_QUANT_BF16,
                              1u, 2u, &in, 1u, 1, &blob, &blen),
            MK_OK);
        /* Inject BF16 qNaN (0x7FC0) into first K element */
        blob[MK_MKKV_HEADER_BYTES + MK_MKKV_V1_LAYER_DESC_BYTES + 0u] = 0xC0u;
        blob[MK_MKKV_HEADER_BYTES + MK_MKKV_V1_LAYER_DESC_BYTES + 1u] = 0x7Fu;
        MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 1, &mpage), MK_ERR_NON_FINITE);
        /* Trailing byte rejected */
        blob[MK_MKKV_HEADER_BYTES + MK_MKKV_V1_LAYER_DESC_BYTES + 0u] = 0x00u;
        blob[MK_MKKV_HEADER_BYTES + MK_MKKV_V1_LAYER_DESC_BYTES + 1u] = 0x00u;
        {
            uint8_t *extended = (uint8_t *)malloc(blen + 1u);
            MK_ASSERT(extended != NULL);
            memcpy(extended, blob, blen);
            extended[blen] = 0x00u;
            MK_ASSERT_STATUS(mk_mkkv_parse(extended, blen + 1u, 1, &mpage), MK_ERR_TRAILING_BYTES);
            free(extended);
        }
        mk_free(blob);
    }
}

static void test_confined_posix_loader(void) {
    char tmpl[] = "/tmp/mongrelkv-c-test-XXXXXX";
    char *root = mkdtemp(tmpl);
    char allowed[512], outside[512], subdir[512], good_file[512], out_file[512];
    char link_file[512], link_dir[512], fifo_path[512];
    uint8_t *data = NULL;
    size_t len = 0u;
    FILE *fp;

    MK_ASSERT(root != NULL);
    MK_ASSERT(snprintf(allowed, sizeof(allowed), "%s/allowed", root) < (int)sizeof(allowed));
    MK_ASSERT(snprintf(outside, sizeof(outside), "%s/outside", root) < (int)sizeof(outside));
    MK_ASSERT(snprintf(subdir, sizeof(subdir), "%s/allowed/sub", root) < (int)sizeof(subdir));
    MK_ASSERT(snprintf(good_file, sizeof(good_file), "%s/allowed/sub/page.mkkv", root) < (int)sizeof(good_file));
    MK_ASSERT(snprintf(out_file, sizeof(out_file), "%s/outside/secret.mkkv", root) < (int)sizeof(out_file));
    MK_ASSERT(snprintf(link_file, sizeof(link_file), "%s/allowed/escape.mkkv", root) < (int)sizeof(link_file));
    MK_ASSERT(snprintf(link_dir, sizeof(link_dir), "%s/allowed/dirlink", root) < (int)sizeof(link_dir));
    MK_ASSERT(snprintf(fifo_path, sizeof(fifo_path), "%s/allowed/pipe.mkkv", root) < (int)sizeof(fifo_path));

    MK_ASSERT(mkdir(allowed, 0700) == 0);
    MK_ASSERT(mkdir(outside, 0700) == 0);
    MK_ASSERT(mkdir(subdir, 0700) == 0);

    fp = fopen(good_file, "wb");
    MK_ASSERT(fp != NULL);
    fwrite("MKKVtest1234", 1u, 12u, fp);
    fclose(fp);

    fp = fopen(out_file, "wb");
    MK_ASSERT(fp != NULL);
    fwrite("TOPSECRET", 1u, 9u, fp);
    fclose(fp);

    MK_ASSERT(symlink(out_file, link_file) == 0);
    MK_ASSERT(symlink(outside, link_dir) == 0);
    MK_ASSERT(mkfifo(fifo_path, 0600) == 0);

    /* 1. Valid relative & confined absolute reads succeed */
    MK_ASSERT_STATUS(mk_read_file_confined(allowed, "sub/page.mkkv", 1024u, &data, &len), MK_OK);
    MK_ASSERT(len == 12u && memcmp(data, "MKKVtest1234", 12u) == 0);
    mk_free(data);

    MK_ASSERT_STATUS(mk_read_file_confined(allowed, good_file, 1024u, &data, &len), MK_OK);
    MK_ASSERT(len == 12u);
    mk_free(data);

    /* 2. Ceiling exceeded fails closed */
    MK_ASSERT_STATUS(mk_read_file_confined(allowed, "sub/page.mkkv", 8u, &data, &len), MK_ERR_SIZE_LIMIT);

    /* 3. Traversal, symlink leaf escape, symlink intermediate dir escape, outside abs, tilde, backslash, dir, FIFO */
    MK_ASSERT(mk_has_confined_posix_loader() == 1);
    MK_ASSERT_STATUS(mk_read_file_confined(allowed, "../outside/secret.mkkv", 1024u, &data, &len), MK_ERR_SECURITY);
    MK_ASSERT_STATUS(mk_read_file_confined(allowed, "sub/../../outside/secret.mkkv", 1024u, &data, &len), MK_ERR_SECURITY);
    MK_ASSERT_STATUS(mk_read_file_confined(allowed, "escape.mkkv", 1024u, &data, &len), MK_ERR_SECURITY);
    MK_ASSERT_STATUS(mk_read_file_confined(allowed, "dirlink/secret.mkkv", 1024u, &data, &len), MK_ERR_SECURITY);
    MK_ASSERT_STATUS(mk_read_file_confined(allowed, out_file, 1024u, &data, &len), MK_ERR_SECURITY);
    MK_ASSERT_STATUS(mk_read_file_confined(allowed, "~/secret.mkkv", 1024u, &data, &len), MK_ERR_SECURITY);
    MK_ASSERT_STATUS(mk_read_file_confined(allowed, "sub\\page.mkkv", 1024u, &data, &len), MK_ERR_SECURITY);
    MK_ASSERT_STATUS(mk_read_file_confined(allowed, "sub/", 1024u, &data, &len), MK_ERR_SECURITY);
    MK_ASSERT_STATUS(mk_read_file_confined(allowed, "sub", 1024u, &data, &len), MK_ERR_SECURITY);
    MK_ASSERT_STATUS(mk_read_file_confined(allowed, "pipe.mkkv", 1024u, &data, &len), MK_ERR_SECURITY);

    /* Cleanup temp tree */
    unlink(fifo_path);
    unlink(link_dir);
    unlink(link_file);
    unlink(out_file);
    unlink(good_file);
    rmdir(subdir);
    rmdir(outside);
    rmdir(allowed);
    rmdir(root);
}

/* ============================================================================
 * Official Conformance Suite Parity Runner (reads conformance/vectors.json)
 * ========================================================================== */

static const char *g_conformance_dir = "../conformance";

static int json_find_key_in_span(
    const char *s, size_t start, size_t end, const char *key, size_t *val_start) {
    size_t klen = strlen(key);
    size_t i = start;
    int depth = 0;
    while (i < end) {
        if (s[i] == '"') {
            size_t ks = i + 1u;
            size_t ke = ks;
            while (ke < end) {
                if (s[ke] == '\\') { ke += 2u; }
                else if (s[ke] == '"') { break; }
                else { ke += 1u; }
            }
            if (ke >= end) { return 0; }
            i = ke + 1u;
            if (depth == 1 && (ke - ks) == klen && memcmp(s + ks, key, klen) == 0) {
                while (i < end && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) {
                    ++i;
                }
                if (i < end && s[i] == ':') {
                    ++i;
                    while (i < end && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) {
                        ++i;
                    }
                    *val_start = i;
                    return 1;
                }
            }
            continue;
        }
        if (s[i] == '{' || s[i] == '[') { depth++; }
        else if (s[i] == '}' || s[i] == ']') { depth--; }
        ++i;
    }
    return 0;
}

static int json_get_string(
    const char *s, size_t start, size_t end, const char *key, char *out, size_t out_cap) {
    size_t vs = 0u, i, o = 0u;
    if (!json_find_key_in_span(s, start, end, key, &vs)) { return 0; }
    if (vs >= end || s[vs] != '"') { return 0; }
    i = vs + 1u;
    while (i < end && s[i] != '"') {
        if (s[i] == '\\' && i + 1u < end) { ++i; }
        if (o + 1u >= out_cap) { return 0; }
        out[o++] = s[i++];
    }
    if (i >= end || s[i] != '"') { return 0; }
    out[o] = '\0';
    return 1;
}

static int json_get_i64(
    const char *s, size_t start, size_t end, const char *key, int64_t *out) {
    size_t vs = 0u;
    char *endp = NULL;
    long long v;
    if (!json_find_key_in_span(s, start, end, key, &vs) || vs >= end) { return 0; }
    errno = 0;
    v = strtoll(s + vs, &endp, 10);
    if (errno != 0 || endp == s + vs || (size_t)(endp - s) > end) { return 0; }
    if (endp < s + end && *endp != ',' && *endp != '}' && *endp != ']' &&
        *endp != ' ' && *endp != '\t' && *endp != '\r' && *endp != '\n') {
        return 0;
    }
    *out = (int64_t)v;
    return 1;
}

static int json_get_f64(
    const char *s, size_t start, size_t end, const char *key, double *out) {
    size_t vs = 0u;
    char *endp = NULL;
    double v;
    if (!json_find_key_in_span(s, start, end, key, &vs) || vs >= end) { return 0; }
    errno = 0;
    v = strtod(s + vs, &endp);
    if (errno != 0 || !isfinite(v) || endp == s + vs || (size_t)(endp - s) > end) { return 0; }
    *out = v;
    return 1;
}

static int json_find_container_span(
    const char *s, size_t start, size_t end, const char *key,
    char open_ch, char close_ch, size_t *out_s, size_t *out_e) {
    size_t vs = 0u, i;
    int depth = 0;
    if (!json_find_key_in_span(s, start, end, key, &vs)) { return 0; }
    if (vs >= end || s[vs] != open_ch) { return 0; }
    *out_s = vs;
    for (i = vs; i < end; ++i) {
        if (s[i] == '"') {
            ++i;
            while (i < end && s[i] != '"') {
                if (s[i] == '\\') { ++i; }
                ++i;
            }
            continue;
        }
        if (s[i] == open_ch) { depth++; }
        else if (s[i] == close_ch) {
            depth--;
            if (depth == 0) {
                *out_e = i + 1u;
                return 1;
            }
        }
    }
    return 0;
}

static int json_get_u16_triple(
    const char *s, size_t start, size_t end, const char *key, uint16_t out[3]) {
    size_t as = 0u, ae = 0u, inner_end, p;
    size_t idx;
    if (!json_find_container_span(s, start, end, key, '[', ']', &as, &ae)) {
        return 0;
    }
    if (ae <= as + 1u || s[ae - 1u] != ']') {
        return 0;
    }
    inner_end = ae - 1u;
    p = as + 1u;
    for (idx = 0u; idx < 3u; ++idx) {
        char *endp = NULL;
        unsigned long v;
        while (p < inner_end &&
               (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) {
            ++p;
        }
        if (p >= inner_end || s[p] == '-') {
            return 0;
        }
        errno = 0;
        v = strtoul(s + p, &endp, 10);
        if (errno != 0 || endp == s + p || (size_t)(endp - s) > inner_end || v > 65535ul) {
            return 0;
        }
        out[idx] = (uint16_t)v;
        p = (size_t)(endp - s);
        while (p < inner_end &&
               (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) {
            ++p;
        }
        if (idx < 2u) {
            if (p >= inner_end || s[p] != ',') {
                return 0;
            }
            ++p;
        }
    }
    while (p < inner_end &&
           (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) {
        ++p;
    }
    return (p == inner_end) ? 1 : 0;
}

static int json_next_array_obj(
    const char *s, size_t arr_end, size_t *cursor, size_t *obj_s, size_t *obj_e) {
    size_t i = *cursor;
    int depth = 0;
    while (i < arr_end && s[i] != '{') { ++i; }
    if (i >= arr_end) { return 0; }
    *obj_s = i;
    for (; i < arr_end; ++i) {
        if (s[i] == '"') {
            ++i;
            while (i < arr_end && s[i] != '"') {
                if (s[i] == '\\') { ++i; }
                ++i;
            }
            continue;
        }
        if (s[i] == '{') { depth++; }
        else if (s[i] == '}') {
            depth--;
            if (depth == 0) {
                *obj_e = i + 1u;
                *cursor = i + 1u;
                return 1;
            }
        }
    }
    return 0;
}

static int json_get_bool_default(
    const char *s, size_t start, size_t end, const char *key, int default_val) {
    size_t vs = 0u;
    if (!json_find_key_in_span(s, start, end, key, &vs) || vs >= end) {
        return default_val;
    }
    if (vs + 4u <= end && memcmp(s + vs, "true", 4u) == 0) {
        return 1;
    }
    if (vs + 5u <= end && memcmp(s + vs, "false", 5u) == 0) {
        return 0;
    }
    return default_val;
}

static void sha256_f32_update(mk_sha256_ctx_t *ctx, const float *vals, size_t n) {
    size_t i;
    uint8_t le[4];
    for (i = 0u; i < n; ++i) {
        uint32_t u = 0u;
        memcpy(&u, &vals[i], sizeof(u));
        le[0] = (uint8_t)(u & 0xFFu);
        le[1] = (uint8_t)((u >> 8u) & 0xFFu);
        le[2] = (uint8_t)((u >> 16u) & 0xFFu);
        le[3] = (uint8_t)((u >> 24u) & 0xFFu);
        mk_sha256_update(ctx, le, 4u);
    }
}

static void test_official_conformance_suite(void) {
    uint8_t *vjson_bytes = NULL;
    size_t vjson_len = 0u;
    const char *vj;
    size_t arr_s = 0u, arr_e = 0u, cur, os, oe;
    int n_pos = 0, n_neg = 0, n_rope = 0, n_sec = 0;

    if (mk_read_file_confined(g_conformance_dir, "vectors.json", 4u * 1024u * 1024u,
                              &vjson_bytes, &vjson_len) != MK_OK) {
        fprintf(stderr, "FAIL: could not load %s/vectors.json\n", g_conformance_dir);
        g_tests_failed++;
        return;
    }
    vj = (const char *)vjson_bytes;

    /* 1. ALL positive binary fixtures (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2) */
    MK_ASSERT(json_find_container_span(vj, 0u, vjson_len, "positive", '[', ']', &arr_s, &arr_e));
    cur = arr_s + 1u;
    while (json_next_array_obj(vj, arr_e, &cur, &os, &oe)) {
        char id[128], fmt[32], rel[256], exp_sha[80];
        int64_t exp_len = 0, exp_crc = 0, exp_ver = 0;
        uint8_t *raw = NULL;
        size_t raw_len = 0u;
        uint8_t dig[32];
        char got_sha[65];

        MK_ASSERT(json_get_string(vj, os, oe, "id", id, sizeof(id)));
        MK_ASSERT(json_get_string(vj, os, oe, "format", fmt, sizeof(fmt)));
        MK_ASSERT(json_get_string(vj, os, oe, "path", rel, sizeof(rel)));
        MK_ASSERT(json_get_string(vj, os, oe, "sha256", exp_sha, sizeof(exp_sha)));
        MK_ASSERT(json_get_i64(vj, os, oe, "byte_len", &exp_len));
        MK_ASSERT(json_get_i64(vj, os, oe, "crc32", &exp_crc));
        MK_ASSERT(json_get_i64(vj, os, oe, "version", &exp_ver));

        MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, rel, MK_MAX_PAGE_BYTES, &raw, &raw_len), MK_OK);
        MK_ASSERT(raw_len == (size_t)exp_len);
        MK_ASSERT_EQ_U32(mk_crc32(raw, raw_len), (uint32_t)exp_crc);
        mk_sha256(raw, raw_len, dig);
        mk_hex_encode(dig, 32u, got_sha);
        MK_ASSERT(strcmp(got_sha, exp_sha) == 0);

        if (strcmp(fmt, "MKKV") == 0) {
            mk_mkkv_page_t page;
            char exp_deq_sha[80];
            mk_sha256_ctx_t sctx;
            int strict_bolt = json_get_bool_default(vj, os, oe, "strict_bolt_geometry", 1);
            int is_mla;
            size_t li;
            MK_ASSERT(json_get_string(vj, os, oe, "dequant_f32_le_sha256", exp_deq_sha, sizeof(exp_deq_sha)));
            MK_ASSERT(mk_detect_format(raw, raw_len) == MK_FORMAT_MKKV);
            MK_ASSERT_STATUS(mk_mkkv_parse(raw, raw_len, strict_bolt, &page), MK_OK);
            MK_ASSERT(page.version == (uint16_t)exp_ver);
            is_mla = (page.scope == MK_SCOPE_GENERIC_MLA) ? 1 : 0;

            mk_sha256_init(&sctx);
            {
                mk_mkkv_layer_input_t *re_inputs =
                    (mk_mkkv_layer_input_t *)calloc((size_t)page.n_layers, sizeof(mk_mkkv_layer_input_t));
                float **re_ks = (float **)calloc((size_t)page.n_layers, sizeof(float *));
                float **re_vs = (float **)calloc((size_t)page.n_layers, sizeof(float *));
                MK_ASSERT(re_inputs != NULL && re_ks != NULL && re_vs != NULL);
                for (li = 0u; li < (size_t)page.n_layers; ++li) {
                    size_t n_el = (size_t)page.n_tokens * (size_t)page.n_kv_heads * (size_t)page.layers[li].head_dim;
                    re_ks[li] = (float *)malloc(n_el * sizeof(float));
                    re_vs[li] = is_mla ? NULL : (float *)malloc(n_el * sizeof(float));
                    MK_ASSERT(re_ks[li] != NULL && (is_mla || re_vs[li] != NULL));
                    MK_ASSERT_STATUS(mk_mkkv_dequantize_layer(&page, li, re_ks[li], re_vs[li], n_el), MK_OK);
                    sha256_f32_update(&sctx, re_ks[li], n_el);
                    if (!is_mla) {
                        sha256_f32_update(&sctx, re_vs[li], n_el);
                    }
                    re_inputs[li].layer_id  = page.layers[li].layer_id;
                    re_inputs[li].head_dim  = page.layers[li].head_dim;
                    re_inputs[li].is_global = page.layers[li].is_global;
                    re_inputs[li].quant     = page.layers[li].quant;
                    re_inputs[li].k_f32     = re_ks[li];
                    re_inputs[li].v_f32     = re_vs[li];
                }
                mk_sha256_final(&sctx, dig);
                mk_hex_encode(dig, 32u, got_sha);
                MK_ASSERT(strcmp(got_sha, exp_deq_sha) == 0);

                /* Verify bit-exact re-encode parity across ALL positive MKKV fixtures (incl. FWHT!) */
                {
                    uint8_t *reenc = NULL;
                    size_t reenc_len = 0u;
                    mk_mkkv_page_t reparsed;
                    if (page.is_mixed_v2) {
                        MK_ASSERT_STATUS(
                            mk_mkkv_encode_v2(page.scope, page.n_tokens, page.n_kv_heads,
                                              re_inputs, (size_t)page.n_layers, strict_bolt, &reenc, &reenc_len),
                            MK_OK);
                    } else {
                        MK_ASSERT_STATUS(
                            mk_mkkv_encode_v1(page.scope, page.page_quant, page.n_tokens, page.n_kv_heads,
                                              re_inputs, (size_t)page.n_layers, strict_bolt, &reenc, &reenc_len),
                            MK_OK);
                    }
                    MK_ASSERT(reenc_len == raw_len);
                    MK_ASSERT(memcmp(reenc, raw, raw_len) == 0);
                    MK_ASSERT_STATUS(mk_mkkv_parse(reenc, reenc_len, strict_bolt, &reparsed), MK_OK);
                    mk_mkkv_page_free(&reparsed);
                    mk_free(reenc);
                }
                for (li = 0u; li < (size_t)page.n_layers; ++li) {
                    free(re_ks[li]);
                    free(re_vs[li]);
                }
                free(re_ks);
                free(re_vs);
                free(re_inputs);
            }
            mk_mkkv_page_free(&page);
        } else if (strcmp(fmt, "MHSP") == 0) {
            mk_mhsp_page_t page;
            char exp_state_sha[80], exp_kv_sha[80], exp_ple_sha[80];
            mk_sha256_ctx_t s_ctx, kv_ctx, ple_ctx;
            uint8_t *reenc = NULL;
            size_t reenc_len = 0u;
            size_t li;
            MK_ASSERT(json_get_string(vj, os, oe, "decoded_state_f32_le_sha256", exp_state_sha, sizeof(exp_state_sha)));
            MK_ASSERT(json_get_string(vj, os, oe, "decoded_kv_f32_le_sha256", exp_kv_sha, sizeof(exp_kv_sha)));
            MK_ASSERT(json_get_string(vj, os, oe, "ple_conv_f32_le_sha256", exp_ple_sha, sizeof(exp_ple_sha)));

            MK_ASSERT(mk_detect_format(raw, raw_len) == MK_FORMAT_MHSP);
            MK_ASSERT_STATUS(mk_mhsp_decode(raw, raw_len, &page), MK_OK);
            MK_ASSERT(page.envelope.version == (uint16_t)exp_ver);

            mk_sha256_init(&s_ctx);
            mk_sha256_init(&kv_ctx);
            mk_sha256_init(&ple_ctx);
            for (li = 0u; li < page.n_layer_rows; ++li) {
                const mk_mhsp_layer_t *l = &page.layers[li];
                if (l->gdn_state != NULL) {
                    sha256_f32_update(&s_ctx, l->gdn_state, l->gdn_state_len);
                }
                if (l->k_bytes != NULL && l->v_bytes != NULL) {
                    size_t n_el = (size_t)page.envelope.n_pos * (size_t)page.header.n_kv_heads * (size_t)page.header.head_dim;
                    float *dk = (float *)malloc(n_el * sizeof(float));
                    float *dv = (float *)malloc(n_el * sizeof(float));
                    MK_ASSERT(dk != NULL && dv != NULL);
                    MK_ASSERT_STATUS(mk_hybrid_kv_dequantize(l->k_bytes, l->kv_bytes_len, page.header.kv_type,
                                                             page.envelope.n_pos, page.header.n_kv_heads,
                                                             page.header.head_dim, dk, n_el), MK_OK);
                    MK_ASSERT_STATUS(mk_hybrid_kv_dequantize(l->v_bytes, l->kv_bytes_len, page.header.kv_type,
                                                             page.envelope.n_pos, page.header.n_kv_heads,
                                                             page.header.head_dim, dv, n_el), MK_OK);
                    sha256_f32_update(&kv_ctx, dk, n_el);
                    sha256_f32_update(&kv_ctx, dv, n_el);
                    free(dk);
                    free(dv);
                }
            }
            sha256_f32_update(&ple_ctx, page.ple_conv, page.ple_conv_len);

            mk_sha256_final(&s_ctx, dig); mk_hex_encode(dig, 32u, got_sha);
            MK_ASSERT(strcmp(got_sha, exp_state_sha) == 0);
            mk_sha256_final(&kv_ctx, dig); mk_hex_encode(dig, 32u, got_sha);
            MK_ASSERT(strcmp(got_sha, exp_kv_sha) == 0);
            mk_sha256_final(&ple_ctx, dig); mk_hex_encode(dig, 32u, got_sha);
            MK_ASSERT(strcmp(got_sha, exp_ple_sha) == 0);

            /* Verify MHSP v3 multimodal metadata when present */
            if (page.envelope.version == MK_HYBRID_VERSION_V3) {
                int64_t exp_hdr = 0, exp_mmf = 0, exp_delta = 0, exp_nimg = 0;
                uint16_t exp_sec[3] = {0u, 0u, 0u};
                char exp_md[80], got_md[65];
                MK_ASSERT(page.has_multimodal == 1);
                MK_ASSERT(json_get_i64(vj, os, oe, "header_bytes", &exp_hdr));
                MK_ASSERT(json_get_i64(vj, os, oe, "mm_flags", &exp_mmf));
                MK_ASSERT(json_get_i64(vj, os, oe, "mrope_delta", &exp_delta));
                MK_ASSERT(json_get_u16_triple(vj, os, oe, "mrope_sec", exp_sec));
                MK_ASSERT(json_get_i64(vj, os, oe, "next_image_idx", &exp_nimg));
                MK_ASSERT(json_get_string(vj, os, oe, "media_digest", exp_md, sizeof(exp_md)));
                MK_ASSERT(page.envelope.header_bytes == (uint32_t)exp_hdr);
                MK_ASSERT(page.multimodal.mm_flags == (uint8_t)exp_mmf);
                MK_ASSERT(page.multimodal.mrope_delta == (int32_t)exp_delta);
                MK_ASSERT(page.multimodal.mrope_sec[0] == exp_sec[0] &&
                          page.multimodal.mrope_sec[1] == exp_sec[1] &&
                          page.multimodal.mrope_sec[2] == exp_sec[2]);
                MK_ASSERT(page.multimodal.next_image_idx == (uint8_t)exp_nimg);
                mk_hex_encode(page.multimodal.media_digest, MK_FINGERPRINT_BYTES, got_md);
                MK_ASSERT(strcmp(got_md, exp_md) == 0);
            } else {
                MK_ASSERT(page.has_multimodal == 0);
            }

            /* Byte-exact re-encode parity for v1 FP32, v2 BF16 / Int8Group32, & v3! */
            MK_ASSERT_STATUS(mk_mhsp_encode(&page, page.envelope.recurrent_quant, &reenc, &reenc_len), MK_OK);
            MK_ASSERT(reenc_len == raw_len && memcmp(reenc, raw, raw_len) == 0);
            mk_free(reenc);
            mk_mhsp_page_free(&page);
        } else if (strcmp(fmt, "CHSP") == 0) {
            mk_chsp_page_t page;
            char exp_ssm_sha[80], exp_kv_sha[80], exp_lh_sha[80];
            mk_sha256_ctx_t ssm_ctx, kv_ctx, lh_ctx;
            uint8_t *reenc = NULL;
            size_t reenc_len = 0u;
            size_t li;
            MK_ASSERT(json_get_string(vj, os, oe, "decoded_ssm_f32_le_sha256", exp_ssm_sha, sizeof(exp_ssm_sha)));
            MK_ASSERT(json_get_string(vj, os, oe, "decoded_kv_f32_le_sha256", exp_kv_sha, sizeof(exp_kv_sha)));
            MK_ASSERT(json_get_string(vj, os, oe, "last_hidden_f32_le_sha256", exp_lh_sha, sizeof(exp_lh_sha)));

            MK_ASSERT(mk_detect_format(raw, raw_len) == MK_FORMAT_CHSP);
            MK_ASSERT_STATUS(mk_chsp_decode(raw, raw_len, &page), MK_OK);
            MK_ASSERT(page.envelope.version == (uint16_t)exp_ver);

            mk_sha256_init(&ssm_ctx);
            mk_sha256_init(&kv_ctx);
            mk_sha256_init(&lh_ctx);
            for (li = 0u; li < page.n_mamba_layers; ++li) {
                sha256_f32_update(&ssm_ctx, page.mamba_layers[li].ssm_state, page.mamba_layers[li].ssm_len);
            }
            for (li = 0u; li < page.n_attn_layers; ++li) {
                size_t n_el = (size_t)page.envelope.n_pos * (size_t)page.header.n_kv_heads * (size_t)page.header.head_dim;
                float *dk = (float *)malloc(n_el * sizeof(float));
                float *dv = (float *)malloc(n_el * sizeof(float));
                MK_ASSERT(dk != NULL && dv != NULL);
                MK_ASSERT_STATUS(mk_hybrid_kv_dequantize(page.attn_layers[li].k_bytes, page.attn_layers[li].kv_bytes_len,
                                                         page.header.kv_type, page.envelope.n_pos,
                                                         page.header.n_kv_heads, page.header.head_dim, dk, n_el), MK_OK);
                MK_ASSERT_STATUS(mk_hybrid_kv_dequantize(page.attn_layers[li].v_bytes, page.attn_layers[li].kv_bytes_len,
                                                         page.header.kv_type, page.envelope.n_pos,
                                                         page.header.n_kv_heads, page.header.head_dim, dv, n_el), MK_OK);
                sha256_f32_update(&kv_ctx, dk, n_el);
                sha256_f32_update(&kv_ctx, dv, n_el);
                free(dk);
                free(dv);
            }
            sha256_f32_update(&lh_ctx, page.last_hidden, page.last_hidden_len);

            mk_sha256_final(&ssm_ctx, dig); mk_hex_encode(dig, 32u, got_sha);
            MK_ASSERT(strcmp(got_sha, exp_ssm_sha) == 0);
            mk_sha256_final(&kv_ctx, dig); mk_hex_encode(dig, 32u, got_sha);
            MK_ASSERT(strcmp(got_sha, exp_kv_sha) == 0);
            mk_sha256_final(&lh_ctx, dig); mk_hex_encode(dig, 32u, got_sha);
            MK_ASSERT(strcmp(got_sha, exp_lh_sha) == 0);

            /* Byte-exact re-encode parity for v1 FP32 & v2 BF16 / Int8Group32! */
            MK_ASSERT_STATUS(mk_chsp_encode(&page, page.envelope.recurrent_quant, &reenc, &reenc_len), MK_OK);
            MK_ASSERT(reenc_len == raw_len && memcmp(reenc, raw, raw_len) == 0);
            mk_free(reenc);
            mk_chsp_page_free(&page);
        } else {
            MK_ASSERT(0);
        }

        mk_free(raw);
        n_pos++;
    }
    MK_ASSERT(n_pos == 18);

    /* 2. ALL 56 adversarial negative binary fixtures must fail closed with EXACT status! */
    MK_ASSERT(json_find_container_span(vj, 0u, vjson_len, "negative", '[', ']', &arr_s, &arr_e));
    cur = arr_s + 1u;
    while (json_next_array_obj(vj, arr_e, &cur, &os, &oe)) {
        char fmt[32], rel[256], exp_err[64];
        int64_t exp_len = 0;
        uint8_t *raw = NULL;
        size_t raw_len = 0u;
        mk_status_t st = MK_OK;
        mk_status_t want = MK_ERR_BAD_HEADER;
        mk_mkkv_page_t mp;
        mk_mhsp_page_t hp;
        mk_chsp_page_t cp;

        MK_ASSERT(json_get_string(vj, os, oe, "format", fmt, sizeof(fmt)));
        MK_ASSERT(json_get_string(vj, os, oe, "path", rel, sizeof(rel)));
        MK_ASSERT(json_get_string(vj, os, oe, "expected_error", exp_err, sizeof(exp_err)));
        MK_ASSERT(json_get_i64(vj, os, oe, "byte_len", &exp_len));
        MK_ASSERT(exp_len >= 0 && (uint64_t)exp_len <= (uint64_t)MK_MAX_PAGE_BYTES);
        MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, rel, MK_MAX_PAGE_BYTES, &raw, &raw_len), MK_OK);
        MK_ASSERT(raw_len == (size_t)exp_len);

        if (strcmp(exp_err, "bad_magic") == 0) want = MK_ERR_BAD_MAGIC;
        else if (strcmp(exp_err, "bad_version") == 0) want = MK_ERR_UNSUPPORTED_VERSION;
        else if (strcmp(exp_err, "truncated") == 0) want = MK_ERR_TRUNCATED;
        else if (strcmp(exp_err, "trailing_bytes") == 0) want = MK_ERR_TRAILING_BYTES;
        else if (strcmp(exp_err, "nonzero_flags") == 0 ||
                 strcmp(exp_err, "enable_thinking_forbidden") == 0) want = MK_ERR_BAD_FLAGS;
        else if (strcmp(exp_err, "invalid_quant_id") == 0 ||
                 strcmp(exp_err, "unsupported_kv_type") == 0 ||
                 strcmp(exp_err, "non_canonical_int8") == 0 ||
                 strcmp(exp_err, "negative_scale") == 0 ||
                 strcmp(exp_err, "non_canonical_zero_scale") == 0) want = MK_ERR_BAD_QUANT;
        else if (strcmp(exp_err, "non_finite") == 0) want = MK_ERR_NON_FINITE;
        else if (strcmp(exp_err, "prefix_sha_mismatch") == 0) want = MK_ERR_DIGEST_MISMATCH;
        else if (strcmp(exp_err, "invalid_layer_id") == 0 ||
                 strcmp(exp_err, "n_pos_exceeds_tmax") == 0 ||
                 strcmp(exp_err, "invalid_header") == 0) want = MK_ERR_BAD_HEADER;
        else MK_ASSERT(0);

        if (strcmp(fmt, "MKKV") == 0) {
            int strict_bolt = json_get_bool_default(vj, os, oe, "strict_bolt_geometry", 1);
            st = mk_mkkv_parse(raw, raw_len, strict_bolt, &mp);
            MK_ASSERT_STATUS(st, want);
        } else if (strcmp(fmt, "MHSP") == 0) {
            st = mk_mhsp_decode(raw, raw_len, &hp);
            MK_ASSERT_STATUS(st, want);
        } else if (strcmp(fmt, "CHSP") == 0) {
            st = mk_chsp_decode(raw, raw_len, &cp);
            MK_ASSERT_STATUS(st, want);
        } else {
            MK_ASSERT(mk_detect_format(raw, raw_len) == MK_FORMAT_UNKNOWN);
            MK_ASSERT_STATUS(mk_mkkv_parse(raw, raw_len, 1, &mp), want);
            MK_ASSERT_STATUS(mk_mhsp_decode(raw, raw_len, &hp), want);
            MK_ASSERT_STATUS(mk_chsp_decode(raw, raw_len, &cp), want);
        }
        mk_free(raw);
        n_neg++;
    }
    MK_ASSERT(n_neg == 56);

    /* 3. ALL 3 RoPE reference vectors (with checked dimension & allocation arithmetic) */
    MK_ASSERT(json_find_container_span(vj, 0u, vjson_len, "rope", '[', ']', &arr_s, &arr_e));
    cur = arr_s + 1u;
    while (json_next_array_obj(vj, arr_e, &cur, &os, &oe)) {
        char style_s[64], in_rel[256], out_rel[256], in_sha[80], out_sha[80];
        int64_t delta_pos = 0, hd = 0, rd = 0, n_vecs = 0;
        double base = 0.0, fscale = 0.0, tol = 1e-6;
        uint8_t *in_b = NULL, *out_b = NULL;
        size_t in_len = 0u, out_len = 0u;
        uint8_t dig[32];
        char got_sha[65];
        size_t n_el = 0u, n_bytes = 0u, idx;
        uint64_t f2[2];
        float *work, *orig, *exp_f;
        mk_rope_params_t rp;

        MK_ASSERT(json_get_string(vj, os, oe, "style", style_s, sizeof(style_s)));
        MK_ASSERT(json_get_string(vj, os, oe, "input_f32_path", in_rel, sizeof(in_rel)));
        MK_ASSERT(json_get_string(vj, os, oe, "expected_f32_path", out_rel, sizeof(out_rel)));
        MK_ASSERT(json_get_string(vj, os, oe, "input_sha256", in_sha, sizeof(in_sha)));
        MK_ASSERT(json_get_string(vj, os, oe, "expected_sha256", out_sha, sizeof(out_sha)));
        MK_ASSERT(json_get_i64(vj, os, oe, "delta_pos", &delta_pos));
        MK_ASSERT(json_get_i64(vj, os, oe, "head_dim", &hd));
        MK_ASSERT(json_get_i64(vj, os, oe, "rope_dim", &rd));
        MK_ASSERT(json_get_i64(vj, os, oe, "n_vectors", &n_vecs));
        MK_ASSERT(json_get_f64(vj, os, oe, "rope_base", &base));
        MK_ASSERT(json_get_f64(vj, os, oe, "freq_scale", &fscale));
        MK_ASSERT(json_get_f64(vj, os, oe, "max_abs_tol", &tol));

        /* Untrusted manifest geometry validation BEFORE any multiplication or allocation. */
        MK_ASSERT(n_vecs > 0 && hd > 0 && hd <= (int64_t)MK_ROPE_MAX_HEAD_DIM && rd >= 0 && rd <= hd);
        f2[0] = (uint64_t)n_vecs;
        f2[1] = (uint64_t)hd;
        MK_ASSERT_STATUS(mk_checked_byte_len(f2, 2u, MK_MAX_PAGE_BYTES / sizeof(float), &n_el), MK_OK);
        f2[0] = (uint64_t)n_el;
        f2[1] = 4u;
        MK_ASSERT_STATUS(mk_checked_byte_len(f2, 2u, MK_MAX_PAGE_BYTES, &n_bytes), MK_OK);

        MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, in_rel, MK_MAX_PAGE_BYTES, &in_b, &in_len), MK_OK);
        MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, out_rel, MK_MAX_PAGE_BYTES, &out_b, &out_len), MK_OK);
        mk_sha256(in_b, in_len, dig); mk_hex_encode(dig, 32u, got_sha);
        MK_ASSERT(strcmp(got_sha, in_sha) == 0);
        mk_sha256(out_b, out_len, dig); mk_hex_encode(dig, 32u, got_sha);
        MK_ASSERT(strcmp(got_sha, out_sha) == 0);

        MK_ASSERT(in_len == n_bytes && out_len == n_bytes);
        work = (float *)malloc(n_el * sizeof(float));
        orig = (float *)malloc(n_el * sizeof(float));
        exp_f = (float *)malloc(n_el * sizeof(float));
        MK_ASSERT(work != NULL && orig != NULL && exp_f != NULL);
        for (idx = 0u; idx < n_el; ++idx) {
            orig[idx] = mk_read_f32_le(in_b + idx * 4u);
            work[idx] = orig[idx];
            exp_f[idx] = mk_read_f32_le(out_b + idx * 4u);
        }

        memset(&rp, 0, sizeof(rp));
        if (strcmp(style_s, "gemma4_proportional") == 0) rp.style = MK_ROPE_PROPORTIONAL;
        else if (strcmp(style_s, "neox") == 0) rp.style = MK_ROPE_NEOX;
        else if (strcmp(style_s, "norm") == 0) rp.style = MK_ROPE_NORM;
        else MK_ASSERT(0);
        rp.head_dim = (size_t)hd;
        rp.rope_dim = (size_t)rd;
        rp.rope_base = base;
        rp.freq_scale = fscale;

        MK_ASSERT_STATUS(mk_rope_rebase_keys_f32_checked(work, n_el, (size_t)n_vecs, delta_pos, &rp), MK_OK);
        for (idx = 0u; idx < n_el; ++idx) {
            MK_ASSERT(fabs((double)work[idx] - (double)exp_f[idx]) <= tol);
        }
        /* Verify bit-identical unrotated dims! */
        if (rp.style == MK_ROPE_PROPORTIONAL) {
            size_t v_i;
            for (v_i = 0u; v_i < (size_t)n_vecs; ++v_i) {
                for (idx = (size_t)rd / 2u; idx < (size_t)hd / 2u; ++idx) {
                    MK_ASSERT(memcmp(&work[v_i * (size_t)hd + idx],
                                     &orig[v_i * (size_t)hd + idx], 4u) == 0);
                    MK_ASSERT(memcmp(&work[v_i * (size_t)hd + (size_t)hd / 2u + idx],
                                     &orig[v_i * (size_t)hd + (size_t)hd / 2u + idx], 4u) == 0);
                }
            }
        } else {
            size_t v_i;
            for (v_i = 0u; v_i < (size_t)n_vecs; ++v_i) {
                for (idx = (size_t)rd; idx < (size_t)hd; ++idx) {
                    MK_ASSERT(memcmp(&work[v_i * (size_t)hd + idx],
                                     &orig[v_i * (size_t)hd + idx], 4u) == 0);
                }
            }
        }
        free(work); free(orig); free(exp_f);
        mk_free(in_b); mk_free(out_b);
        n_rope++;
    }
    MK_ASSERT(n_rope == 3);

    /* 4. Numeric parity: Q8_0 direct FP32 division boundary vector */
    {
        size_t np_s = 0u, np_e = 0u, qb_s = 0u, qb_e = 0u;
        char exp_q8_hex[80];
        float vals[32];
        uint8_t *q8_out = NULL;
        size_t q8_len = 0u;
        char got_q8_hex[69];
        memset(vals, 0, sizeof(vals));
        vals[0] = 173990.0f / 1024.0f; /* 169.912109375 */
        vals[1] = 2055.0f / 1024.0f;   /* 2.0068359375 */
        vals[2] = -2055.0f / 1024.0f;  /* -2.0068359375 */

        MK_ASSERT(json_find_container_span(vj, 0u, vjson_len, "numeric_parity", '{', '}', &np_s, &np_e));
        MK_ASSERT(json_find_container_span(vj, np_s, np_e, "q8_0_direct_division_boundary", '{', '}', &qb_s, &qb_e));
        MK_ASSERT(json_get_string(vj, qb_s, qb_e, "expected_q8_0_hex", exp_q8_hex, sizeof(exp_q8_hex)));

        MK_ASSERT_STATUS(mk_hybrid_kv_quantize_q8_0(vals, 32u, &q8_out, &q8_len), MK_OK);
        MK_ASSERT(q8_len == 34u);
        mk_hex_encode(q8_out, 34u, got_q8_hex);
        MK_ASSERT(strcmp(got_q8_hex, exp_q8_hex) == 0);
        mk_free(q8_out);
    }

    /* 5. Security / HMAC golden (compact + pretty) + cache_salt_golden + bound bundle + ALL 8 negative_security */
    {
        size_t sec_s = 0u, sec_e = 0u, hg_s = 0u, hg_e = 0u, bb_s = 0u, bb_e = 0u, cs_s = 0u, cs_e = 0u;
        char mpath[256], pmpath[256], key_s[128], ppath[256], rpath[256], fppath[256];
        char exp_comb[80], exp_psha[80], exp_rsha[80], exp_sys[80], exp_vob[80];
        int64_t exp_crc = 0;
        uint8_t *mb = NULL, *pmb = NULL, *pb = NULL, *rb = NULL, *fpb = NULL;
        size_t ml = 0u, pml = 0u, pl = 0u, rl = 0u, fpl = 0u;
        uint8_t dig[32];
        char got_hex[65];
        mk_base_fingerprint_t parsed_bfp;
        mk_manifest_t verified_manifest;
        mk_bundle_policy_t pol;

        MK_ASSERT(json_find_container_span(vj, 0u, vjson_len, "security", '{', '}', &sec_s, &sec_e));
        MK_ASSERT(json_find_container_span(vj, sec_s, sec_e, "hmac_golden", '{', '}', &hg_s, &hg_e));
        MK_ASSERT(json_get_string(vj, hg_s, hg_e, "manifest_path", mpath, sizeof(mpath)));
        MK_ASSERT(json_get_string(vj, hg_s, hg_e, "pretty_manifest_path", pmpath, sizeof(pmpath)));
        MK_ASSERT(json_get_string(vj, hg_s, hg_e, "hmac_key_utf8", key_s, sizeof(key_s)));
        MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, mpath, MK_MAX_MANIFEST_BYTES, &mb, &ml), MK_OK);
        MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, pmpath, MK_MAX_MANIFEST_BYTES, &pmb, &pml), MK_OK);

        /* Both compact AND pretty-printed manifests verify identically via canonicalization! */
        MK_ASSERT_STATUS(mk_verify_manifest_json_hmac(mb, ml, (const uint8_t *)key_s, strlen(key_s)), MK_OK);
        MK_ASSERT_STATUS(mk_verify_manifest_json_hmac(pmb, pml, (const uint8_t *)key_s, strlen(key_s)), MK_OK);
        mk_free(pmb);

        /* Compact JSON manifest with trailing newline passes; trailing garbage fails closed */
        {
            uint8_t *mb_nl = (uint8_t *)malloc(ml + 2u);
            MK_ASSERT(mb_nl != NULL);
            memcpy(mb_nl, mb, ml);
            mb_nl[ml] = '\n';
            mb_nl[ml + 1u] = '\0';
            MK_ASSERT_STATUS(
                mk_verify_manifest_json_hmac(mb_nl, ml + 1u, (const uint8_t *)key_s, strlen(key_s)),
                MK_OK);
            mb_nl[ml] = 'X';
            MK_ASSERT_STATUS(
                mk_verify_manifest_json_hmac(mb_nl, ml + 1u, (const uint8_t *)key_s, strlen(key_s)),
                MK_ERR_TRAILING_BYTES);
            free(mb_nl);
        }
        /* Negative: wrong_hmac_key must fail closed */
        MK_ASSERT_STATUS(mk_verify_manifest_json_hmac(mb, ml, (const uint8_t *)"wrong-hmac-key", 14u), MK_ERR_HMAC_MISMATCH);
        mk_free(mb);
        n_sec++;

        /* Cross-language prefix-cache isolation salt golden vector + spoofing escape */
        {
            char tenant_s[128], cs_sys[80], cs_bfp[80], exp_salt[96];
            int64_t pos_off = 0;
            const char *pages[2] = {
                "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746",
                "0101010101010101010101010101010101010101010101010101010101010101"
            };
            char got_salt[MK_CACHE_SALT_BUF_LEN];
            char escaped[128];
            size_t esc_len = 0u;
            MK_ASSERT(json_find_container_span(vj, sec_s, sec_e, "cache_salt_golden", '{', '}', &cs_s, &cs_e));
            MK_ASSERT(json_get_string(vj, cs_s, cs_e, "tenant_id", tenant_s, sizeof(tenant_s)));
            MK_ASSERT(json_get_i64(vj, cs_s, cs_e, "pos_offset", &pos_off));
            MK_ASSERT(json_get_string(vj, cs_s, cs_e, "system_prompt_sha256", cs_sys, sizeof(cs_sys)));
            MK_ASSERT(json_get_string(vj, cs_s, cs_e, "base_fingerprint", cs_bfp, sizeof(cs_bfp)));
            MK_ASSERT(json_get_string(vj, cs_s, cs_e, "expected_salt", exp_salt, sizeof(exp_salt)));
            MK_ASSERT(pos_off >= 0 && pos_off <= UINT32_MAX);
            MK_ASSERT_STATUS(
                mk_derive_cache_salt(tenant_s, (uint32_t)pos_off, cs_sys, cs_bfp, pages, 2u, got_salt),
                MK_OK);
            MK_ASSERT(strcmp(got_salt, exp_salt) == 0);
            MK_ASSERT_STATUS(mk_escape_standard_cache_salt("mongrelkv:spoof", escaped, sizeof(escaped), &esc_len), MK_OK);
            MK_ASSERT(strcmp(escaped, "standard:mongrelkv:spoof") == 0 && esc_len == 24u);
            MK_ASSERT_STATUS(mk_escape_standard_cache_salt("normal-salt", escaped, sizeof(escaped), &esc_len), MK_OK);
            MK_ASSERT(strcmp(escaped, "normal-salt") == 0 && esc_len == 11u);
        }
        n_sec++;

        /* Complete authenticated bound bundle verification (NON-tautological: parsed from manifest!) */
        MK_ASSERT(json_find_container_span(vj, sec_s, sec_e, "bound_bundle", '{', '}', &bb_s, &bb_e));
        MK_ASSERT(json_get_string(vj, bb_s, bb_e, "manifest_path", mpath, sizeof(mpath)));
        MK_ASSERT(json_get_string(vj, bb_s, bb_e, "page_path", ppath, sizeof(ppath)));
        MK_ASSERT(json_get_string(vj, bb_s, bb_e, "raw_path", rpath, sizeof(rpath)));
        MK_ASSERT(json_get_string(vj, bb_s, bb_e, "base_fingerprint_path", fppath, sizeof(fppath)));
        MK_ASSERT(json_get_string(vj, bb_s, bb_e, "hmac_key_utf8", key_s, sizeof(key_s)));
        MK_ASSERT(json_get_string(vj, bb_s, bb_e, "expected_combined_checksum", exp_comb, sizeof(exp_comb)));
        MK_ASSERT(json_get_string(vj, bb_s, bb_e, "expected_page_sha256", exp_psha, sizeof(exp_psha)));
        MK_ASSERT(json_get_string(vj, bb_s, bb_e, "expected_raw_sha256", exp_rsha, sizeof(exp_rsha)));
        MK_ASSERT(json_get_string(vj, bb_s, bb_e, "expected_system_prompt_sha256", exp_sys, sizeof(exp_sys)));
        MK_ASSERT(json_get_string(vj, bb_s, bb_e, "expected_vo_basis_sha256", exp_vob, sizeof(exp_vob)));
        MK_ASSERT(json_get_i64(vj, bb_s, bb_e, "expected_crc32", &exp_crc));

        MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, mpath, MK_MAX_MANIFEST_BYTES, &mb, &ml), MK_OK);
        MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, ppath, MK_MAX_PAGE_BYTES, &pb, &pl), MK_OK);
        MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, rpath, MK_MAX_MANIFEST_BYTES, &rb, &rl), MK_OK);
        MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, fppath, MK_MAX_MANIFEST_BYTES, &fpb, &fpl), MK_OK);

        /* Parse companion mindfall_base_fingerprint.json with strict schema validation */
        MK_ASSERT_STATUS(mk_base_fingerprint_parse(fpb, fpl, 1, &parsed_bfp), MK_OK);
        MK_ASSERT(parsed_bfp.has_vo_basis_sha256 && parsed_bfp.has_is_oscar_rv_folded &&
                  parsed_bfp.is_oscar_rv_folded == 1u);
        MK_ASSERT(strcmp(parsed_bfp.vo_basis_sha256.ptr, exp_vob) == 0);

        /* Verify raw SHA-256 & combined checksum sha256(raw || 0x01 || page) */
        mk_sha256(rb, rl, dig); mk_hex_encode(dig, 32u, got_hex);
        MK_ASSERT(strcmp(got_hex, exp_rsha) == 0);
        MK_ASSERT_STATUS(mk_combined_page_checksum(rb, rl, pb, pl, dig), MK_OK);
        mk_hex_encode(dig, 32u, got_hex);
        MK_ASSERT(strcmp(got_hex, exp_comb) == 0);

        /* Verify full authenticated bundle via mk_verify_manifest_bundle (extracting ALL fields from manifest!). */
        memset(&pol, 0, sizeof(pol));
        pol.check_crc32 = 1;
        pol.expected_crc32 = (uint32_t)exp_crc;
        pol.expected_page_sha256 = exp_psha;
        pol.hmac_key = (const uint8_t *)key_s;
        pol.hmac_key_len = strlen(key_s);
        pol.require_manifest = 1;
        pol.require_checksum = 1;
        pol.require_system_prompt_sha256 = 1;
        pol.expected_system_prompt_sha256 = exp_sys;
        pol.require_base_fingerprint = 1;
        pol.expected_vo_basis_sha256 = parsed_bfp.vo_basis_sha256.ptr;
        pol.check_is_oscar_rv_folded = 1;
        pol.expected_is_oscar_rv_folded = 1;
        pol.check_principal_scope = 1;
        pol.expected_principal_scope[0] = 1;
        pol.expected_principal_scope[1] = 1;
        pol.check_valid_ts = 1;
        pol.current_unix_ts = 1750000000;

        MK_ASSERT_STATUS(
            mk_verify_manifest_bundle(pb, pl, mb, ml, rb, rl, 1, &pol, &verified_manifest),
            MK_OK);
        MK_ASSERT(verified_manifest.has_system_prompt_sha256 &&
                  strcmp(verified_manifest.system_prompt_sha256.ptr, exp_sys) == 0);
        MK_ASSERT(verified_manifest.has_base_fingerprint &&
                  verified_manifest.base_fingerprint.has_vo_basis_sha256 &&
                  strcmp(verified_manifest.base_fingerprint.vo_basis_sha256.ptr, exp_vob) == 0);
        mk_manifest_free(&verified_manifest);

        /* Negative security #1: corrupt_crc32 */
        {
            uint8_t *cb = NULL;
            size_t cl = 0u;
            MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, "negative/mkkv_corrupt_crc32.mkkv",
                                                   MK_MAX_PAGE_BYTES, &cb, &cl), MK_OK);
            MK_ASSERT_STATUS(mk_verify_manifest_bundle(cb, cl, mb, ml, rb, rl, 1, &pol, NULL), MK_ERR_CRC_MISMATCH);
            mk_free(cb);
        }
        /* Negative security #2: system_prompt_sha256_mismatch */
        pol.expected_system_prompt_sha256 = "0000000000000000000000000000000000000000000000000000000000000000";
        MK_ASSERT_STATUS(mk_verify_manifest_bundle(pb, pl, mb, ml, rb, rl, 1, &pol, NULL), MK_ERR_SECURITY);
        pol.expected_system_prompt_sha256 = exp_sys;

        /* Negative security #3: base_fingerprint_mismatch & fold mismatch */
        pol.expected_vo_basis_sha256 = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        MK_ASSERT_STATUS(mk_verify_manifest_bundle(pb, pl, mb, ml, rb, rl, 1, &pol, NULL), MK_ERR_SECURITY);
        pol.expected_vo_basis_sha256 = exp_vob;
        pol.expected_is_oscar_rv_folded = 0;
        MK_ASSERT_STATUS(mk_verify_manifest_bundle(pb, pl, mb, ml, rb, rl, 1, &pol, NULL), MK_ERR_SECURITY);
        pol.expected_is_oscar_rv_folded = 1;

        /* Negative security #4: manifest_less_provenance_bypass */
        MK_ASSERT_STATUS(mk_verify_manifest_bundle(pb, pl, NULL, 0u, NULL, 0u, 0, &pol, NULL), MK_ERR_SECURITY);

        /* Negative security #4b: missing .raw sidecar when manifest declares content_hash/checksum
         * MUST fail closed even when hmac_key == NULL && require_checksum == 0 (spec/SECURITY.md §1.1). */
        {
            mk_bundle_policy_t bare_pol;
            memset(&bare_pol, 0, sizeof(bare_pol));
            MK_ASSERT_STATUS(mk_verify_manifest_bundle(pb, pl, mb, ml, NULL, 0u, 0, &bare_pol, NULL), MK_ERR_SECURITY);
        }

        /* Positive parity: valid_to_ts == 0 denotes an unbounded validity window (matches Rust & Python). */
        {
            const char *needle = "\"valid_to_ts\":1900000000";
            size_t needle_len = strlen(needle);
            size_t pos_off = 0u;
            int found_needle = 0;
            for (size_t idx = 0u; idx + needle_len <= ml; ++idx) {
                if (memcmp(mb + idx, needle, needle_len) == 0) {
                    pos_off = idx;
                    found_needle = 1;
                    break;
                }
            }
            MK_ASSERT(found_needle);
            {
                size_t pref = pos_off;
                const char *repl = "\"valid_to_ts\":0";
                size_t repl_len = strlen(repl);
                size_t suf = ml - pref - needle_len;
                uint8_t *ub_mb = (uint8_t *)malloc(pref + repl_len + suf);
                mk_bundle_policy_t ub_pol;
                MK_ASSERT(ub_mb != NULL);
                memcpy(ub_mb, mb, pref);
                memcpy(ub_mb + pref, repl, repl_len);
                memcpy(ub_mb + pref + repl_len, mb + pref + needle_len, suf);
                memset(&ub_pol, 0, sizeof(ub_pol));
                ub_pol.check_valid_ts = 1;
                ub_pol.current_unix_ts = 1750000000;
                MK_ASSERT_STATUS(
                    mk_verify_manifest_bundle(pb, pl, ub_mb, pref + repl_len + suf, rb, rl, 1, &ub_pol, NULL),
                    MK_OK);
                free(ub_mb);
            }
        }

        /* Negative security #5: tenant principal_scope mismatch & expired validity window */
        pol.expected_principal_scope[0] = 999;
        MK_ASSERT_STATUS(mk_verify_manifest_bundle(pb, pl, mb, ml, rb, rl, 1, &pol, NULL), MK_ERR_SECURITY);
        pol.expected_principal_scope[0] = 1;
        pol.current_unix_ts = 2000000000;
        MK_ASSERT_STATUS(mk_verify_manifest_bundle(pb, pl, mb, ml, rb, rl, 1, &pol, NULL), MK_ERR_SECURITY);
        pol.current_unix_ts = 1750000000;

        /* Negative security #6: unbound_hmac_manifest (valid HMAC, empty content_hash/checksum) */
        {
            uint8_t *umb = NULL;
            size_t uml = 0u;
            mk_bundle_policy_t upol;
            memset(&upol, 0, sizeof(upol));
            upol.hmac_key = (const uint8_t *)key_s;
            upol.hmac_key_len = strlen(key_s);
            upol.require_checksum = 1;
            MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, "security/unbound_hmac_manifest.json",
                                                   MK_MAX_MANIFEST_BYTES, &umb, &uml), MK_OK);
            MK_ASSERT_STATUS(mk_verify_manifest_bundle(pb, pl, umb, uml, rb, rl, 1, &upol, NULL), MK_ERR_SECURITY);
            mk_free(umb);
        }

        /* Negative security #7 & #8: unknown_field_manifest & duplicate_key_manifest */
        {
            uint8_t *badm = NULL;
            size_t badl = 0u;
            const char *gkey = "mindfall-hmac-golden-key";
            MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, "security/unknown_field_manifest.json",
                                                   MK_MAX_MANIFEST_BYTES, &badm, &badl), MK_OK);
            MK_ASSERT_STATUS(mk_verify_manifest_json_hmac(badm, badl, (const uint8_t *)gkey, strlen(gkey)), MK_ERR_SECURITY);
            mk_free(badm);

            MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, "security/duplicate_key_manifest.json",
                                                   MK_MAX_MANIFEST_BYTES, &badm, &badl), MK_OK);
            MK_ASSERT_STATUS(mk_verify_manifest_json_hmac(badm, badl, (const uint8_t *)gkey, strlen(gkey)), MK_ERR_SECURITY);
            mk_free(badm);
        }

        /* P1.6: Single-pinned-parent-dirfd confined bundle loader parity! */
        {
            mk_confined_bundle_t cb;
            MK_ASSERT_STATUS(
                mk_read_confined_bundle(g_conformance_dir, ppath, MK_MAX_PAGE_BYTES, &cb),
                MK_OK);
            MK_ASSERT(cb.page_bytes != NULL && cb.page_len == pl);
            MK_ASSERT(memcmp(cb.page_bytes, pb, pl) == 0);
            MK_ASSERT(cb.has_manifest && cb.manifest_len == ml);
            MK_ASSERT(cb.has_raw && cb.raw_len == rl);
            MK_ASSERT_STATUS(
                mk_verify_manifest_bundle(cb.page_bytes, cb.page_len, cb.manifest_json,
                                          cb.manifest_len, cb.raw_bytes, cb.raw_len,
                                          cb.has_raw, &pol, NULL),
                MK_OK);
            mk_confined_bundle_free(&cb);
        }

        /* P1.2: Binary hybrid envelope agreement inside mk_verify_manifest_bundle! */
        {
            uint8_t *hpb = NULL;
            size_t hpl = 0u;
            mk_hybrid_envelope_t henv;
            char hex_mf[65], hex_tf[65], hex_af[65], hex_ps[65];
            mk_bundle_policy_t hpol;
            MK_ASSERT_STATUS(
                mk_read_file_confined(g_conformance_dir, "positive/mhsp_v1.mhsp",
                                      MK_MAX_PAGE_BYTES, &hpb, &hpl),
                MK_OK);
            MK_ASSERT_STATUS(mk_hybrid_envelope_decode(hpb, hpl, &henv), MK_OK);
            mk_hex_encode(henv.model_fingerprint, 32u, hex_mf);
            mk_hex_encode(henv.tokenizer_fingerprint, 32u, hex_tf);
            mk_hex_encode(henv.adapter_fingerprint, 32u, hex_af);
            mk_hex_encode(henv.prefix_token_sha256, 32u, hex_ps);
            memset(&hpol, 0, sizeof(hpol));
            hpol.is_hybrid_page = 1;
            hpol.expected_model_fingerprint = hex_mf;
            hpol.expected_tokenizer_fingerprint = hex_tf;
            hpol.expected_adapter_fingerprint = hex_af;
            hpol.expected_prefix_token_sha256 = hex_ps;
            /* Matching policy passes on manifest-less hybrid page */
            MK_ASSERT_STATUS(
                mk_verify_manifest_bundle(hpb, hpl, NULL, 0u, NULL, 0u, 0, &hpol, NULL),
                MK_OK);
            /* Flipping a byte inside binary envelope model_fingerprint (offset 24) MUST fail closed! */
            hpb[24] ^= 0xFFu;
            MK_ASSERT_STATUS(
                mk_verify_manifest_bundle(hpb, hpl, NULL, 0u, NULL, 0u, 0, &hpol, NULL),
                MK_ERR_SECURITY);
            mk_free(hpb);
        }

        mk_base_fingerprint_free(&parsed_bfp);
        mk_free(mb); mk_free(pb); mk_free(rb); mk_free(fpb);
        n_sec++;
    }
    MK_ASSERT(n_sec == 3);

    mk_free(vjson_bytes);
    printf("    conformance parity verified: %d positive, %d negative, %d RoPE, %d security bundles\n",
           n_pos, n_neg, n_rope, n_sec);
}

static uint32_t ref_crc32_bitbybit(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;
    int bit;
    for (i = 0u; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (bit = 0; bit < 8; ++bit) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static void ref_sha256_scalar_only(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t tail[128];
    size_t full_blocks = len / 64u;
    size_t rem = len % 64u;
    size_t bi, pad_len;
    uint64_t total_bits = (uint64_t)len * 8u;
    unsigned int i;

    for (bi = 0u; bi < full_blocks; ++bi) {
        mk_sha256_transform_scalar(st, data + bi * 64u);
    }
    memset(tail, 0, sizeof(tail));
    if (rem > 0u) {
        memcpy(tail, data + full_blocks * 64u, rem);
    }
    tail[rem] = 0x80u;
    pad_len = (rem < 56u) ? 64u : 128u;
    for (i = 0u; i < 8u; ++i) {
        tail[pad_len - 8u + i] = (uint8_t)((total_bits >> (56u - i * 8u)) & 0xFFu);
    }
    mk_sha256_transform_scalar(st, tail);
    if (pad_len == 128u) {
        mk_sha256_transform_scalar(st, tail + 64u);
    }
    for (i = 0u; i < 8u; ++i) {
        out[i * 4u]      = (uint8_t)((st[i] >> 24u) & 0xFFu);
        out[i * 4u + 1u] = (uint8_t)((st[i] >> 16u) & 0xFFu);
        out[i * 4u + 2u] = (uint8_t)((st[i] >> 8u)  & 0xFFu);
        out[i * 4u + 3u] = (uint8_t)(st[i] & 0xFFu);
    }
}

static void test_hw_hash_slicing_crc32_and_direct_bf16_f16_dequant(void) {
    /* 1. Slicing-by-8 CRC32 bit-exact parity vs bit-by-bit reference across all
     *    lengths 0..130, unaligned offsets +0..+7, split chunks, and 2 MiB buffer. */
    {
        const size_t big_len = 2u * 1024u * 1024u + 37u;
        uint8_t *buf = (uint8_t *)malloc(big_len);
        size_t i, len, off;
        uint32_t rng = 0xC0FFEE42u;
        MK_ASSERT(buf != NULL);
        for (i = 0u; i < big_len; ++i) {
            rng = rng * 1664525u + 1013904223u;
            buf[i] = (uint8_t)(rng >> 24u);
        }
        for (len = 0u; len <= 130u; ++len) {
            uint32_t exp_crc = ref_crc32_bitbybit(buf, len);
            MK_ASSERT_EQ_U32(mk_crc32(buf, len), exp_crc);
            if (len >= 8u) {
                for (off = 1u; off < 8u; ++off) {
                    MK_ASSERT_EQ_U32(
                        mk_crc32(buf + off, len - off),
                        ref_crc32_bitbybit(buf + off, len - off));
                }
            }
        }
        /* Chunked CRC32 update parity (mk_crc32_update takes & returns finalized CRC32 seeded with 0u) */
        {
            uint32_t c_full = mk_crc32(buf, big_len);
            uint32_t c_ref  = ref_crc32_bitbybit(buf, big_len);
            uint32_t c_st   = 0u;
            MK_ASSERT_EQ_U32(c_full, c_ref);
            c_st = mk_crc32_update(c_st, buf, 1u);
            c_st = mk_crc32_update(c_st, buf + 1u, 7u);
            c_st = mk_crc32_update(c_st, buf + 8u, 119u);
            c_st = mk_crc32_update(c_st, buf + 127u, big_len - 127u);
            MK_ASSERT_EQ_U32(c_st, c_ref);
        }

        /* 2. Hardware SHA-256 (SHA-NI / ARM64 SHA2) vs scalar C11 bit-exact parity
         *    across empty, boundary block sizes, multi-block, 2 MiB, and streaming splits. */
        {
            const size_t test_lens[] = {
                0u, 1u, 2u, 55u, 56u, 57u, 63u, 64u, 65u, 127u, 128u, 129u,
                197u, 4096u, 65537u, big_len
            };
            size_t ti;
            for (ti = 0u; ti < sizeof(test_lens) / sizeof(test_lens[0]); ++ti) {
                uint8_t got[32], exp[32];
                size_t tl = test_lens[ti];
                mk_sha256(buf, tl, got);
                ref_sha256_scalar_only(buf, tl, exp);
                MK_ASSERT(memcmp(got, exp, 32u) == 0);
            }
            /* Multi-chunk streaming SHA-256 parity */
            {
                mk_sha256_ctx_t ctx;
                uint8_t got[32], exp[32];
                mk_sha256_init(&ctx);
                mk_sha256_update(&ctx, buf, 1u);
                mk_sha256_update(&ctx, buf + 1u, 63u);
                mk_sha256_update(&ctx, buf + 64u, 129u);
                mk_sha256_update(&ctx, buf + 193u, 4096u);
                mk_sha256_update(&ctx, buf + 4289u, big_len - 4289u);
                mk_sha256_final(&ctx, got);
                ref_sha256_scalar_only(buf, big_len, exp);
                MK_ASSERT(memcmp(got, exp, 32u) == 0);
            }
        }
        free(buf);
    }

    /* 3. Direct BF16 & F16 MKKV dequantization helpers: bit-exact parity vs FP32+round
     *    and strict fail-closed rejection on FP16 overflow & BF16 NaN. */
    {
        float k0[2u * 2u * 512u], v0[2u * 2u * 512u];
        float k1[2u * 2u * 512u], v1[2u * 2u * 512u];
        float k2[2u * 2u * 512u], v2[2u * 2u * 512u];
        float k3[2u * 2u * 512u], v3[2u * 2u * 512u];
        mk_mkkv_layer_input_t inputs[4];
        uint32_t rng = 9991u;
        size_t i, n_el = 2u * 2u * 512u;
        uint8_t *blob = NULL;
        size_t blen = 0u;
        mk_mkkv_page_t page;

        for (i = 0u; i < n_el; ++i) {
            k0[i] = mk_det_val(&rng, 2.0f); v0[i] = mk_det_val(&rng, 2.0f);
            k1[i] = mk_det_val(&rng, 2.0f); v1[i] = mk_det_val(&rng, 2.0f);
            k2[i] = mk_det_val(&rng, 2.0f); v2[i] = mk_det_val(&rng, 2.0f);
            k3[i] = mk_det_val(&rng, 2.0f); v3[i] = mk_det_val(&rng, 2.0f);
        }
        inputs[0].layer_id = 5u;  inputs[0].head_dim = 512u; inputs[0].is_global = 1u;
        inputs[0].quant = MK_MKKV_QUANT_BF16;     inputs[0].k_f32 = k0; inputs[0].v_f32 = v0;
        inputs[1].layer_id = 11u; inputs[1].head_dim = 512u; inputs[1].is_global = 1u;
        inputs[1].quant = MK_MKKV_QUANT_INT8_G32; inputs[1].k_f32 = k1; inputs[1].v_f32 = v1;
        inputs[2].layer_id = 17u; inputs[2].head_dim = 512u; inputs[2].is_global = 1u;
        inputs[2].quant = MK_MKKV_QUANT_INT4_G32; inputs[2].k_f32 = k2; inputs[2].v_f32 = v2;
        inputs[3].layer_id = 23u; inputs[3].head_dim = 512u; inputs[3].is_global = 1u;
        inputs[3].quant = MK_MKKV_QUANT_INT8_G32; inputs[3].k_f32 = k3; inputs[3].v_f32 = v3;

        MK_ASSERT_STATUS(
            mk_mkkv_encode_v2(MK_SCOPE_FA_5_11_17_23, 2u, 2u, inputs, 4u, 1, &blob, &blen),
            MK_OK);
        MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 1, &page), MK_OK);

        for (i = 0u; i < 4u; ++i) {
            float ref_k[2u * 2u * 512u], ref_v[2u * 2u * 512u];
            uint16_t got_k_bf16[2u * 2u * 512u], got_v_bf16[2u * 2u * 512u];
            uint16_t got_k_f16[2u * 2u * 512u],  got_v_f16[2u * 2u * 512u];
            size_t j;

            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer(&page, i, ref_k, ref_v, n_el), MK_OK);
            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer_to_bf16(&page, i, got_k_bf16, got_v_bf16, n_el), MK_OK);
            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer_to_f16(&page, i, got_k_f16, got_v_f16, n_el), MK_OK);
            for (j = 0u; j < n_el; ++j) {
                uint16_t exp_bf_k = 0u, exp_bf_v = 0u, exp_f16_k = 0u, exp_f16_v = 0u;
                MK_ASSERT_STATUS(mk_f32_to_bf16_finite(ref_k[j], &exp_bf_k), MK_OK);
                MK_ASSERT_STATUS(mk_f32_to_bf16_finite(ref_v[j], &exp_bf_v), MK_OK);
                MK_ASSERT_STATUS(mk_f32_to_f16_finite(ref_k[j], &exp_f16_k), MK_OK);
                MK_ASSERT_STATUS(mk_f32_to_f16_finite(ref_v[j], &exp_f16_v), MK_OK);
                MK_ASSERT(got_k_bf16[j] == exp_bf_k);
                MK_ASSERT(got_v_bf16[j] == exp_bf_v);
                MK_ASSERT(got_k_f16[j]  == exp_f16_k);
                MK_ASSERT(got_v_f16[j]  == exp_f16_v);
            }
        }

        /* Buffer too small fails closed */
        {
            uint16_t tiny[4];
            MK_ASSERT_STATUS(
                mk_mkkv_dequantize_layer_to_bf16(&page, 0u, tiny, tiny, 4u),
                MK_ERR_BUFFER_TOO_SMALL);
            MK_ASSERT_STATUS(
                mk_mkkv_dequantize_layer_to_f16(&page, 0u, tiny, tiny, 4u),
                MK_ERR_BUFFER_TOO_SMALL);
        }

        /* FP16 overflow (> 65504.0f) fails closed on _to_f16 while _to_bf16 succeeds! */
        {
            uint16_t big_bf16 = 0u;
            uint8_t raw_bf16[2];
            uint16_t out_bf16 = 0u, out_f16 = 0u;
            MK_ASSERT_STATUS(mk_f32_to_bf16_finite(100000.0f, &big_bf16), MK_OK);
            raw_bf16[0] = (uint8_t)(big_bf16 & 0xFFu);
            raw_bf16[1] = (uint8_t)((big_bf16 >> 8u) & 0xFFu);
            MK_ASSERT_STATUS(
                mk_mkkv_dequantize_tensor_to_bf16(raw_bf16, 2u, NULL, 0u, MK_MKKV_QUANT_BF16, 1u, &out_bf16),
                MK_OK);
            MK_ASSERT(out_bf16 == big_bf16);
            MK_ASSERT_STATUS(
                mk_mkkv_dequantize_tensor_to_f16(raw_bf16, 2u, NULL, 0u, MK_MKKV_QUANT_BF16, 1u, &out_f16),
                MK_ERR_NON_FINITE);

            /* BF16 NaN rejected by both */
            raw_bf16[0] = 0xC0u;
            raw_bf16[1] = 0x7Fu;
            MK_ASSERT_STATUS(
                mk_mkkv_dequantize_tensor_to_bf16(raw_bf16, 2u, NULL, 0u, MK_MKKV_QUANT_BF16, 1u, &out_bf16),
                MK_ERR_NON_FINITE);
            MK_ASSERT_STATUS(
                mk_mkkv_dequantize_tensor_to_f16(raw_bf16, 2u, NULL, 0u, MK_MKKV_QUANT_BF16, 1u, &out_f16),
                MK_ERR_NON_FINITE);
        }

        mk_mkkv_page_free(&page);
        mk_free(blob);
    }

    /* 4. mk_verify_manifest_bundle_prehashed positive & mismatching prehashed CRC32/SHA-256. */
    {
        uint8_t *pb = NULL, *mb = NULL, *rb = NULL;
        size_t pl = 0u, ml = 0u, rl = 0u;
        uint32_t crc;
        uint8_t sha[32], bad_sha[32];
        char sha_hex[65];
        mk_bundle_policy_t pol;

        MK_ASSERT_STATUS(
            mk_read_file_confined(g_conformance_dir, "security/bound_page.mkkv",
                                  MK_MAX_PAGE_BYTES, &pb, &pl),
            MK_OK);
        MK_ASSERT_STATUS(
            mk_read_file_confined(g_conformance_dir, "security/bound_page.manifest.json",
                                  MK_MAX_MANIFEST_BYTES, &mb, &ml),
            MK_OK);
        MK_ASSERT_STATUS(
            mk_read_file_confined(g_conformance_dir, "security/bound_page.raw",
                                  MK_MAX_MANIFEST_BYTES, &rb, &rl),
            MK_OK);

        crc = mk_crc32(pb, pl);
        mk_sha256(pb, pl, sha);
        mk_hex_encode(sha, 32u, sha_hex);

        memset(&pol, 0, sizeof(pol));
        pol.check_crc32 = 1;
        pol.expected_crc32 = crc;
        pol.expected_page_sha256 = sha_hex;
        pol.require_manifest = 1;
        pol.require_checksum = 1;

        MK_ASSERT_STATUS(
            mk_verify_manifest_bundle_prehashed(pb, pl, 1, crc, sha, mb, ml, rb, rl, 1, &pol, NULL),
            MK_OK);
        /* Mismatching prehashed CRC32 fails closed */
        MK_ASSERT_STATUS(
            mk_verify_manifest_bundle_prehashed(pb, pl, 1, crc ^ 1u, sha, mb, ml, rb, rl, 1, &pol, NULL),
            MK_ERR_CRC_MISMATCH);
        /* Mismatching prehashed SHA-256 fails closed */
        memcpy(bad_sha, sha, 32u);
        bad_sha[0] ^= 0xFFu;
        MK_ASSERT_STATUS(
            mk_verify_manifest_bundle_prehashed(pb, pl, 1, crc, bad_sha, mb, ml, rb, rl, 1, &pol, NULL),
            MK_ERR_DIGEST_MISMATCH);

        mk_free(pb);
        mk_free(mb);
        mk_free(rb);
    }
}

static void test_mkkv_generic_global_scope8(void) {
    /* 1. Gemma 4 30L (gemma-4-26B-A4B): global [5,11,17,23,29], 2 KV heads, 512 head_dim. */
    {
        static const uint16_t lids30[5] = { 5u, 11u, 17u, 23u, 29u };
        const uint32_t n_tokens = 2u;
        const uint16_t n_kv_heads = 2u;
        const uint16_t head_dim = 512u;
        const size_t n_el = (size_t)n_tokens * (size_t)n_kv_heads * (size_t)head_dim;
        float *ks[5], *vs[5];
        mk_mkkv_layer_input_t inputs[5];
        const uint16_t *sl = NULL;
        size_t sc = 99u;
        size_t i, j;

        MK_ASSERT_STATUS(mk_mkkv_scope_layers(MK_SCOPE_GENERIC_GLOBAL, &sl, &sc), MK_OK);
        MK_ASSERT(sl == NULL && sc == 0u);
        MK_ASSERT_STATUS(mk_mkkv_scope_layers((mk_mkkv_scope_t)99, &sl, &sc), MK_ERR_BAD_HEADER);
        MK_ASSERT(sl == NULL && sc == 0u);

        for (i = 0u; i < 5u; ++i) {
            ks[i] = (float *)malloc(n_el * sizeof(float));
            vs[i] = (float *)malloc(n_el * sizeof(float));
            MK_ASSERT(ks[i] != NULL && vs[i] != NULL);
            for (j = 0u; j < n_el; ++j) {
                ks[i][j] = (float)(((int)((j + i * 7u) % 21u) - 10) * 0.125);
                vs[i][j] = (float)(((int)((j + i * 11u) % 19u) - 9) * 0.0625);
            }
            inputs[i].layer_id = lids30[i];
            inputs[i].head_dim = head_dim;
            inputs[i].is_global = 1u;
            inputs[i].quant = (i == 4u) ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_INT4_G32;
            inputs[i].k_f32 = ks[i];
            inputs[i].v_f32 = vs[i];
        }

        /* strict_bolt_geometry=1 MUST reject scope_id=8 on encode! */
        {
            uint8_t *bad_b = NULL;
            size_t bad_l = 0u;
            MK_ASSERT_STATUS(
                mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tokens, n_kv_heads,
                                  inputs, 5u, 1, &bad_b, &bad_l),
                MK_ERR_BAD_HEADER);
            MK_ASSERT(bad_b == NULL && bad_l == 0u);
        }

        /* MKKV v2 mixed roundtrip (L29 Q8, rest Q4) */
        {
            uint8_t *blob = NULL;
            size_t blen = 0u;
            mk_mkkv_page_t parsed;
            float *dk = (float *)malloc(n_el * sizeof(float));
            float *dv = (float *)malloc(n_el * sizeof(float));
            MK_ASSERT(dk != NULL && dv != NULL);

            MK_ASSERT_STATUS(
                mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tokens, n_kv_heads,
                                  inputs, 5u, 0, &blob, &blen),
                MK_OK);
            MK_ASSERT(blob[6] == (uint8_t)MK_SCOPE_GENERIC_GLOBAL);
            /* strict_bolt_geometry=1 MUST reject scope_id=8 on parse! */
            MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 1, &parsed), MK_ERR_BAD_HEADER);
            /* Relaxed parse succeeds */
            MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 0, &parsed), MK_OK);
            MK_ASSERT(parsed.version == MK_MKKV_VERSION_V2);
            MK_ASSERT(parsed.scope == MK_SCOPE_GENERIC_GLOBAL);
            MK_ASSERT(parsed.n_layers == 5u && parsed.n_kv_heads == 2u && parsed.n_tokens == 2u);
            for (i = 0u; i < 5u; ++i) {
                MK_ASSERT(parsed.layers[i].layer_id == lids30[i]);
                MK_ASSERT(parsed.layers[i].head_dim == 512u);
                MK_ASSERT(parsed.layers[i].is_global == 1u);
                MK_ASSERT(parsed.layers[i].quant == inputs[i].quant);
                MK_ASSERT_STATUS(mk_mkkv_dequantize_layer(&parsed, i, dk, dv, n_el), MK_OK);
            }
            mk_mkkv_page_free(&parsed);

            /* Negative wire checks on v2: unsorted layer IDs, duplicate layer IDs, unknown scope 99/255, n_layers=0, n_layers=65 */
            {
                uint8_t *mut = (uint8_t *)malloc(blen);
                size_t l1_off;
                MK_ASSERT(mut != NULL);
                memcpy(mut, blob, blen);
                /* Corrupt header scope_id=99 and 255 */
                mut[6] = 99u;
                MK_ASSERT_STATUS(mk_mkkv_parse(mut, blen, 0, &parsed), MK_ERR_BAD_HEADER);
                mut[6] = 255u;
                MK_ASSERT_STATUS(mk_mkkv_parse(mut, blen, 0, &parsed), MK_ERR_BAD_HEADER);
                mut[6] = (uint8_t)MK_SCOPE_GENERIC_GLOBAL;
                /* n_layers=0 */
                mut[16] = 0u; mut[17] = 0u;
                MK_ASSERT_STATUS(mk_mkkv_parse(mut, blen, 0, &parsed), MK_ERR_BAD_HEADER);
                /* n_layers=65 (>64) */
                mut[16] = 65u; mut[17] = 0u;
                MK_ASSERT_STATUS(mk_mkkv_parse(mut, blen, 0, &parsed), MK_ERR_BAD_HEADER);
                mut[16] = 5u; mut[17] = 0u;
                /* Duplicate layer_id: set layer[1].layer_id = 5 */
                l1_off = MK_MKKV_HEADER_BYTES + MK_MKKV_V2_LAYER_DESC_BYTES +
                         2u * (n_el / 2u) + 2u * ((n_el / 32u) * 2u);
                mut[l1_off + 0u] = 5u; mut[l1_off + 1u] = 0u;
                MK_ASSERT_STATUS(mk_mkkv_parse(mut, blen, 0, &parsed), MK_ERR_BAD_HEADER);
                /* Unsorted layer_id: set layer[1].layer_id = 4 (< 5) */
                mut[l1_off + 0u] = 4u; mut[l1_off + 1u] = 0u;
                MK_ASSERT_STATUS(mk_mkkv_parse(mut, blen, 0, &parsed), MK_ERR_BAD_HEADER);
                free(mut);
            }
            free(dk);
            free(dv);
            mk_free(blob);
        }

        /* MKKV v1 BF16 roundtrip + v1 is_global=0 negative */
        {
            uint8_t *blob = NULL;
            size_t blen = 0u;
            mk_mkkv_page_t parsed;
            for (i = 0u; i < 5u; ++i) {
                inputs[i].quant = MK_MKKV_QUANT_BF16;
            }
            MK_ASSERT_STATUS(
                mk_mkkv_encode_v1(MK_SCOPE_GENERIC_GLOBAL, MK_MKKV_QUANT_BF16,
                                  n_tokens, n_kv_heads, inputs, 5u, 1, &blob, &blen),
                MK_ERR_BAD_HEADER);
            MK_ASSERT_STATUS(
                mk_mkkv_encode_v1(MK_SCOPE_GENERIC_GLOBAL, MK_MKKV_QUANT_BF16,
                                  n_tokens, n_kv_heads, inputs, 5u, 0, &blob, &blen),
                MK_OK);
            MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 1, &parsed), MK_ERR_BAD_HEADER);
            MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 0, &parsed), MK_OK);
            MK_ASSERT(parsed.version == MK_MKKV_VERSION_V1 && parsed.n_layers == 5u);
            for (i = 0u; i < 5u; ++i) {
                MK_ASSERT(parsed.layers[i].layer_id == lids30[i]);
                MK_ASSERT(parsed.layers[i].is_global == 1u);
            }
            mk_mkkv_page_free(&parsed);

            /* Flip v1 layer[0] is_global=0 and is_global=2 -> MUST fail closed */
            blob[MK_MKKV_HEADER_BYTES + 4u] = 0u;
            MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 0, &parsed), MK_ERR_BAD_HEADER);
            blob[MK_MKKV_HEADER_BYTES + 4u] = 2u;
            MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 0, &parsed), MK_ERR_BAD_HEADER);
            mk_free(blob);
        }

        /* Encode negatives: unsorted, duplicate, is_global=0, n_layers=0, n_layers=65 */
        {
            uint8_t *bad_b = NULL;
            size_t bad_l = 0u;
            mk_mkkv_layer_input_t bad_in[5];
            memcpy(bad_in, inputs, sizeof(bad_in));
            /* Unsorted */
            bad_in[1].layer_id = 17u; bad_in[2].layer_id = 11u;
            MK_ASSERT_STATUS(
                mk_mkkv_encode_v1(MK_SCOPE_GENERIC_GLOBAL, MK_MKKV_QUANT_BF16,
                                  n_tokens, n_kv_heads, bad_in, 5u, 0, &bad_b, &bad_l),
                MK_ERR_BAD_HEADER);
            /* Duplicate */
            memcpy(bad_in, inputs, sizeof(bad_in));
            bad_in[2].layer_id = 11u;
            MK_ASSERT_STATUS(
                mk_mkkv_encode_v1(MK_SCOPE_GENERIC_GLOBAL, MK_MKKV_QUANT_BF16,
                                  n_tokens, n_kv_heads, bad_in, 5u, 0, &bad_b, &bad_l),
                MK_ERR_BAD_HEADER);
            /* is_global=0 */
            memcpy(bad_in, inputs, sizeof(bad_in));
            bad_in[0].is_global = 0u;
            MK_ASSERT_STATUS(
                mk_mkkv_encode_v1(MK_SCOPE_GENERIC_GLOBAL, MK_MKKV_QUANT_BF16,
                                  n_tokens, n_kv_heads, bad_in, 5u, 0, &bad_b, &bad_l),
                MK_ERR_BAD_HEADER);
            /* n_layers=0 */
            MK_ASSERT_STATUS(
                mk_mkkv_encode_v1(MK_SCOPE_GENERIC_GLOBAL, MK_MKKV_QUANT_BF16,
                                  n_tokens, n_kv_heads, inputs, 0u, 0, &bad_b, &bad_l),
                MK_ERR_BAD_HEADER);
            /* n_layers=65 */
            {
                mk_mkkv_layer_input_t too_many[65];
                for (i = 0u; i < 65u; ++i) {
                    too_many[i].layer_id = (uint16_t)i;
                    too_many[i].head_dim = 32u;
                    too_many[i].is_global = 1u;
                    too_many[i].quant = MK_MKKV_QUANT_BF16;
                    too_many[i].k_f32 = ks[0];
                    too_many[i].v_f32 = vs[0];
                }
                MK_ASSERT_STATUS(
                    mk_mkkv_encode_v1(MK_SCOPE_GENERIC_GLOBAL, MK_MKKV_QUANT_BF16,
                                      1u, 1u, too_many, 65u, 0, &bad_b, &bad_l),
                    MK_ERR_BAD_HEADER);
            }
        }

        for (i = 0u; i < 5u; ++i) {
            free(ks[i]);
            free(vs[i]);
        }
    }

    /* 2. Gemma 4 60L (gemma-4-31B): global [5,11,17,23,29,35,41,47,53,59], 4 KV heads, 512 head_dim. */
    {
        static const uint16_t lids60[10] = { 5u, 11u, 17u, 23u, 29u, 35u, 41u, 47u, 53u, 59u };
        const uint32_t n_tokens = 2u;
        const uint16_t n_kv_heads = 4u;
        const uint16_t head_dim = 512u;
        const size_t n_el = (size_t)n_tokens * (size_t)n_kv_heads * (size_t)head_dim;
        float *kbuf = (float *)malloc(n_el * sizeof(float));
        float *vbuf = (float *)malloc(n_el * sizeof(float));
        float *dk = (float *)malloc(n_el * sizeof(float));
        float *dv = (float *)malloc(n_el * sizeof(float));
        mk_mkkv_layer_input_t inputs[10];
        uint8_t *blob = NULL;
        size_t blen = 0u;
        mk_mkkv_page_t parsed;
        size_t i, j;

        MK_ASSERT(kbuf != NULL && vbuf != NULL && dk != NULL && dv != NULL);
        for (j = 0u; j < n_el; ++j) {
            kbuf[j] = (float)(((int)(j % 17u) - 8) * 0.125);
            vbuf[j] = (float)(((int)(j % 13u) - 6) * 0.125);
        }
        for (i = 0u; i < 10u; ++i) {
            inputs[i].layer_id = lids60[i];
            inputs[i].head_dim = head_dim;
            inputs[i].is_global = 1u;
            inputs[i].quant = (i == 9u) ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_INT4_G32;
            inputs[i].k_f32 = kbuf;
            inputs[i].v_f32 = vbuf;
        }
        MK_ASSERT_STATUS(
            mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tokens, n_kv_heads,
                              inputs, 10u, 0, &blob, &blen),
            MK_OK);
        MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 1, &parsed), MK_ERR_BAD_HEADER);
        MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 0, &parsed), MK_OK);
        MK_ASSERT(parsed.scope == MK_SCOPE_GENERIC_GLOBAL);
        MK_ASSERT(parsed.n_layers == 10u && parsed.n_kv_heads == 4u && parsed.n_tokens == 2u);
        for (i = 0u; i < 10u; ++i) {
            MK_ASSERT(parsed.layers[i].layer_id == lids60[i]);
            MK_ASSERT(parsed.layers[i].head_dim == 512u);
            MK_ASSERT(parsed.layers[i].is_global == 1u);
            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer(&parsed, i, dk, dv, n_el), MK_OK);
        }
        mk_mkkv_page_free(&parsed);
        mk_free(blob);
        free(kbuf);
        free(vbuf);
        free(dk);
        free(dv);
    }

    /* 3. Gemma 4 E2B ([4,9,14]) + pure-GQA (64 layers max boundary [0..63]) positive checks. */
    {
        static const uint16_t lids_e2b[3] = { 4u, 9u, 14u };
        float vals[64];
        mk_mkkv_layer_input_t in3[3];
        mk_mkkv_layer_input_t in64[64];
        uint8_t *blob = NULL;
        size_t blen = 0u;
        mk_mkkv_page_t parsed;
        size_t i;

        for (i = 0u; i < 64u; ++i) {
            vals[i] = (float)(((int)(i % 15u) - 7) * 0.125);
        }
        for (i = 0u; i < 3u; ++i) {
            in3[i].layer_id = lids_e2b[i];
            in3[i].head_dim = 64u;
            in3[i].is_global = 1u;
            in3[i].quant = MK_MKKV_QUANT_INT8_G32;
            in3[i].k_f32 = vals;
            in3[i].v_f32 = vals;
        }
        MK_ASSERT_STATUS(
            mk_mkkv_encode_v1(MK_SCOPE_GENERIC_GLOBAL, MK_MKKV_QUANT_INT8_G32,
                              1u, 1u, in3, 3u, 0, &blob, &blen),
            MK_OK);
        MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 0, &parsed), MK_OK);
        MK_ASSERT(parsed.n_layers == 3u && parsed.layers[0].layer_id == 4u &&
                  parsed.layers[1].layer_id == 9u && parsed.layers[2].layer_id == 14u);
        mk_mkkv_page_free(&parsed);
        mk_free(blob);

        for (i = 0u; i < 64u; ++i) {
            in64[i].layer_id = (uint16_t)i;
            in64[i].head_dim = 32u;
            in64[i].is_global = 1u;
            in64[i].quant = MK_MKKV_QUANT_INT4_G32;
            in64[i].k_f32 = vals;
            in64[i].v_f32 = vals;
        }
        MK_ASSERT_STATUS(
            mk_mkkv_encode_v1(MK_SCOPE_GENERIC_GLOBAL, MK_MKKV_QUANT_INT4_G32,
                              1u, 1u, in64, 64u, 0, &blob, &blen),
            MK_OK);
        MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 0, &parsed), MK_OK);
        MK_ASSERT(parsed.n_layers == 64u && parsed.layers[0].layer_id == 0u &&
                  parsed.layers[63].layer_id == 63u);
        mk_mkkv_page_free(&parsed);
        mk_free(blob);
    }
}

static void test_mkkv_generic_mla_scope9(void) {
    /* DeepSeek-V2-Lite / MLA geometry: 27 layers [0..26], 1 compressed KV head, 576 head_dim (K-only 1-plane). */
    const uint16_t n_layers = 27u;
    const uint32_t n_tokens = 2u;
    const uint16_t n_kv_heads = 1u;
    const uint16_t head_dim = 576u;
    const size_t n_el = (size_t)n_tokens * (size_t)n_kv_heads * (size_t)head_dim;
    const uint16_t *sl = NULL;
    size_t sc = 123u;
    float *ks[27];
    float *dk = NULL;
    uint16_t *dk_bf16 = NULL;
    uint16_t *dk_f16 = NULL;
    mk_mkkv_layer_input_t inputs[27];
    uint32_t rng = 54321u;
    size_t i, j;

    MK_ASSERT_STATUS(mk_mkkv_scope_layers(MK_SCOPE_GENERIC_MLA, &sl, &sc), MK_OK);
    MK_ASSERT(sl == NULL && sc == 0u);
    MK_ASSERT_STATUS(mk_mkkv_scope_layers((mk_mkkv_scope_t)10, &sl, &sc), MK_ERR_BAD_HEADER);

    dk = (float *)malloc(n_el * sizeof(float));
    dk_bf16 = (uint16_t *)malloc(n_el * sizeof(uint16_t));
    dk_f16 = (uint16_t *)malloc(n_el * sizeof(uint16_t));
    MK_ASSERT(dk != NULL && dk_bf16 != NULL && dk_f16 != NULL);

    for (i = 0u; i < n_layers; ++i) {
        ks[i] = (float *)malloc(n_el * sizeof(float));
        MK_ASSERT(ks[i] != NULL);
        for (j = 0u; j < n_el; ++j) {
            ks[i][j] = mk_det_val(&rng, 1.5f);
        }
        inputs[i].layer_id = (uint16_t)i;
        inputs[i].head_dim = head_dim;
        inputs[i].is_global = 1u;
        inputs[i].quant = MK_MKKV_QUANT_INT8_G32;
        inputs[i].k_f32 = ks[i];
        inputs[i].v_f32 = NULL; /* K-only MLA MUST have v_f32 == NULL */
    }

    /* 1. v2 canonical INT8_G32, BF16, and historical INT4_G32 roundtrip + direct BF16/F16 dequant */
    {
        const mk_mkkv_quant_t quants[3] = {
            MK_MKKV_QUANT_INT8_G32, MK_MKKV_QUANT_BF16, MK_MKKV_QUANT_INT4_G32
        };
        const float tols[3] = { 0.025f, 0.02f, 0.30f };
        size_t qi;
        for (qi = 0u; qi < 3u; ++qi) {
            uint8_t *blob = NULL;
            size_t blen = 0u;
            mk_mkkv_page_t parsed;
            for (i = 0u; i < n_layers; ++i) {
                inputs[i].quant = quants[qi];
            }
            /* strict_bolt_geometry=1 MUST reject scope_id=9 */
            MK_ASSERT_STATUS(
                mk_mkkv_encode_v2(MK_SCOPE_GENERIC_MLA, n_tokens, n_kv_heads,
                                  inputs, n_layers, 1, &blob, &blen),
                MK_ERR_BAD_HEADER);
            MK_ASSERT_STATUS(
                mk_mkkv_encode_v2(MK_SCOPE_GENERIC_MLA, n_tokens, n_kv_heads,
                                  inputs, n_layers, 0, &blob, &blen),
                MK_OK);
            MK_ASSERT(blob[6] == (uint8_t)MK_SCOPE_GENERIC_MLA);
            MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 1, &parsed), MK_ERR_BAD_HEADER);
            MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 0, &parsed), MK_OK);
            MK_ASSERT(parsed.version == MK_MKKV_VERSION_V2);
            MK_ASSERT(parsed.scope == MK_SCOPE_GENERIC_MLA);
            MK_ASSERT(parsed.n_layers == n_layers && parsed.n_kv_heads == 1u && parsed.n_tokens == n_tokens);
            for (i = 0u; i < n_layers; ++i) {
                MK_ASSERT(parsed.layers[i].layer_id == (uint16_t)i);
                MK_ASSERT(parsed.layers[i].head_dim == head_dim);
                MK_ASSERT(parsed.layers[i].is_global == 1u);
                MK_ASSERT(parsed.layers[i].quant == quants[qi]);
                MK_ASSERT(parsed.layers[i].v_data_len == 0u && parsed.layers[i].v_scales_len == 0u);
                MK_ASSERT(parsed.layers[i].v_data == NULL && parsed.layers[i].v_scales_f16 == NULL);
            }
            /* Passing non-NULL out_v MUST fail closed for MLA */
            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer(&parsed, 0u, dk, dk, n_el), MK_ERR_INVALID_ARG);
            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer_to_bf16(&parsed, 0u, dk_bf16, dk_bf16, n_el), MK_ERR_INVALID_ARG);
            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer_to_f16(&parsed, 0u, dk_f16, dk_f16, n_el), MK_ERR_INVALID_ARG);

            /* Passing NULL out_v succeeds and matches input within quant tolerance */
            for (i = 0u; i < n_layers; ++i) {
                MK_ASSERT_STATUS(mk_mkkv_dequantize_layer(&parsed, i, dk, NULL, n_el), MK_OK);
                for (j = 0u; j < n_el; ++j) {
                    MK_ASSERT(fabsf(dk[j] - ks[i][j]) <= tols[qi]);
                }
            }
            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer_to_bf16(&parsed, 0u, dk_bf16, NULL, n_el), MK_OK);
            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer_to_f16(&parsed, 0u, dk_f16, NULL, n_el), MK_OK);
            mk_mkkv_page_free(&parsed);
            mk_free(blob);
        }
    }

    /* 2. v1 INT8_G32 roundtrip + exact 1-plane byte length + non-zero v_bytes wire corruption rejection */
    {
        uint8_t *blob = NULL;
        size_t blen = 0u;
        mk_mkkv_page_t parsed;
        const size_t exp_v1_len = MK_MKKV_HEADER_BYTES +
            (size_t)n_layers * (MK_MKKV_V1_LAYER_DESC_BYTES + n_el + (n_el / 32u) * 2u);
        for (i = 0u; i < n_layers; ++i) {
            inputs[i].quant = MK_MKKV_QUANT_INT8_G32;
        }
        MK_ASSERT_STATUS(
            mk_mkkv_encode_v1(MK_SCOPE_GENERIC_MLA, MK_MKKV_QUANT_INT8_G32,
                              n_tokens, n_kv_heads, inputs, n_layers, 0, &blob, &blen),
            MK_OK);
        MK_ASSERT(blen == exp_v1_len);
        MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 0, &parsed), MK_OK);
        MK_ASSERT(parsed.version == MK_MKKV_VERSION_V1 && parsed.scope == MK_SCOPE_GENERIC_MLA);
        MK_ASSERT(parsed.layers[0].v_data_len == 0u && parsed.layers[0].v_scales_len == 0u);
        MK_ASSERT_STATUS(mk_mkkv_dequantize_layer(&parsed, 26u, dk, NULL, n_el), MK_OK);
        mk_mkkv_page_free(&parsed);

        /* Corrupt layer[0].v_bytes to non-zero -> MUST fail closed */
        blob[MK_MKKV_HEADER_BYTES + 10u] = 1u;
        MK_ASSERT_STATUS(mk_mkkv_parse(blob, blen, 0, &parsed), MK_ERR_BAD_HEADER);
        mk_free(blob);
    }

    /* 3. Encode negative: non-NULL v_f32 on MK_SCOPE_GENERIC_MLA MUST fail closed */
    {
        uint8_t *bad_b = NULL;
        size_t bad_l = 0u;
        inputs[0].v_f32 = ks[0];
        MK_ASSERT_STATUS(
            mk_mkkv_encode_v2(MK_SCOPE_GENERIC_MLA, n_tokens, n_kv_heads,
                              inputs, n_layers, 0, &bad_b, &bad_l),
            MK_ERR_BAD_HEADER);
        MK_ASSERT_STATUS(
            mk_mkkv_encode_v1(MK_SCOPE_GENERIC_MLA, MK_MKKV_QUANT_INT8_G32,
                              n_tokens, n_kv_heads, inputs, n_layers, 0, &bad_b, &bad_l),
            MK_ERR_BAD_HEADER);
        inputs[0].v_f32 = NULL;
    }

    for (i = 0u; i < n_layers; ++i) {
        free(ks[i]);
    }
    free(dk);
    free(dk_bf16);
    free(dk_f16);
}

static void test_parallel_direct_buffer_encode_determinism_and_rounding(void) {
    /* 1. Exhaustive round-ties-even clamped i8 parity across half-integers & boundary ULPs. */
    {
        int k;
        for (k = -128; k <= 128; ++k) {
            float half = (float)k + 0.5f;
            int got = mk_round_ties_even_clamped_i8(half, -127, 127);
            int exp = ((k % 2) != 0) ? (k + 1) : k;
            if (exp < -127) { exp = -127; }
            if (exp >  127) { exp =  127; }
            MK_ASSERT(got == exp);
            /* Also check int4 [-8, 7] range */
            {
                int got4 = mk_round_ties_even_clamped_i8(half, -8, 7);
                int exp4 = ((k % 2) != 0) ? (k + 1) : k;
                if (exp4 < -8) { exp4 = -8; }
                if (exp4 >  7) { exp4 =  7; }
                MK_ASSERT(got4 == exp4);
            }
            /* Slightly above and below half-integer */
            {
                float above = half + 1e-4f;
                float below = half - 1e-4f;
                int exp_a = k + 1;
                int exp_b = k;
                if (exp_a < -127) { exp_a = -127; }
                if (exp_a >  127) { exp_a =  127; }
                if (exp_b < -127) { exp_b = -127; }
                if (exp_b >  127) { exp_b =  127; }
                MK_ASSERT(mk_round_ties_even_clamped_i8(above, -127, 127) == exp_a);
                MK_ASSERT(mk_round_ties_even_clamped_i8(below, -127, 127) == exp_b);
            }
        }
        MK_ASSERT(mk_round_ties_even_clamped_i8(-0.0f, -127, 127) == 0);
        MK_ASSERT(mk_round_ties_even_clamped_i8( 0.0f, -127, 127) == 0);
        MK_ASSERT(mk_round_ties_even_clamped_i8( 1e9f, -127, 127) == 127);
        MK_ASSERT(mk_round_ties_even_clamped_i8(-1e9f, -127, 127) == -127);
    }

    /* 2. Multi-layer MHSP (12 layers, > 2 MiB wire -> triggers auto-parallel threshold):
     *    Verify 1-thread, 2-thread, 4-thread, 8-thread, and auto (0) produce BIT-IDENTICAL
     *    bytes and SHA-256 across v1 FP32, v2 Int8Group32, and v2 Bf16, plus fail-closed NaN! */
    {
        mk_mhsp_page_t page;
        const uint32_t n_pos = 128u;
        const size_t n_layers = 12u;
        const size_t kv_bytes = (size_t)n_pos * 2u * (64u / 32u) * 34u;
        const size_t ring_el = 64u * 16u;
        const size_t n_pool = n_pos / 16u;
        const size_t pooled_el = n_pool * 16u;
        const size_t gdn_c = 2u * 4u * 32u + 8u * 32u;
        const size_t conv_el = 3u * gdn_c;
        const size_t state_el = 8u * 64u * 64u; /* 32,768 floats/layer -> 9 GDN layers = 1.18 MiB FP32 */
        const mk_hybrid_recurrent_quant_t quants[3] = {
            MK_RECURRENT_FP32, MK_RECURRENT_INT8_G32, MK_RECURRENT_BF16
        };
        const size_t thread_counts[5] = { 1u, 2u, 4u, 8u, 0u };
        size_t i, j, qi, ti;
        uint8_t *le_tok;

        memset(&page, 0, sizeof(page));
        page.header.hidden = 64u;
        page.header.n_layers = (uint32_t)n_layers;
        page.header.n_qsa = 3u;
        page.header.n_gdn = 9u;
        page.header.n_kv_heads = 2u;
        page.header.head_dim = 64u;
        page.header.idx_hd = 16u;
        page.header.idx_kpool = 16u;
        page.header.ple_index = 0u;
        page.header.hc = 1u;
        page.header.gdn_nk = 4u;
        page.header.gdn_nv = 8u;
        page.header.gdn_dk = 64u;
        page.header.gdn_dv = 64u;
        page.header.gdn_dconv = 4u;
        page.header.ple_conv_k = 4u;
        page.header.ple_ngram = 1u;
        page.header.vocab = 32000u;
        page.header.kv_type = MK_HYBRID_KV_Q8_0;
        page.header.has_mtp = 0u;

        memcpy(page.envelope.magic, "MHSP", 4u);
        page.envelope.version = MK_HYBRID_VERSION_V2;
        page.envelope.flags = MK_HYBRID_FLAG_RECURRENT_INT8_G32;
        page.envelope.n_pos = n_pos;
        page.envelope.tmax = 4096u;
        memset(page.envelope.model_fingerprint, 0xA1, 32u);
        memset(page.envelope.tokenizer_fingerprint, 0xB2, 32u);
        memset(page.envelope.adapter_fingerprint, 0x00, 32u);

        page.tok_hist_len = n_pos;
        page.tok_hist = (int32_t *)malloc(n_pos * sizeof(int32_t));
        le_tok = (uint8_t *)malloc(n_pos * 4u);
        MK_ASSERT(page.tok_hist != NULL && le_tok != NULL);
        for (i = 0u; i < n_pos; ++i) {
            page.tok_hist[i] = (int32_t)((i * 97u + 3u) % page.header.vocab);
            mk_write_i32_le(le_tok + i * 4u, page.tok_hist[i]);
        }
        mk_sha256(le_tok, n_pos * 4u, page.envelope.prefix_token_sha256);
        free(le_tok);

        page.ple_conv_len = 3u * 64u;
        page.ple_conv = (float *)calloc(page.ple_conv_len, sizeof(float));
        page.last_h_nextn_len = 64u;
        page.last_h_nextn = (float *)calloc(page.last_h_nextn_len, sizeof(float));
        page.n_layer_rows = n_layers;
        page.layers = (mk_mhsp_layer_t *)calloc(n_layers, sizeof(mk_mhsp_layer_t));
        MK_ASSERT(page.ple_conv != NULL && page.last_h_nextn != NULL && page.layers != NULL);

        {
            const size_t real_gdn_c = 2u * 4u * 64u + 8u * 64u;
            const size_t real_conv_el = 3u * real_gdn_c;
            (void)conv_el;
            for (i = 0u; i < n_layers; ++i) {
                mk_mhsp_layer_t *l = &page.layers[i];
                l->row.layer_id = (uint16_t)i;
                l->row.pool_stride = 16u;
                l->row.n_pool = (uint32_t)n_pool;
                if ((i % 4u) == 3u) {
                    l->row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
                    l->row.presence = MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER;
                    l->kv_bytes_len = kv_bytes;
                    l->k_bytes = (uint8_t *)malloc(kv_bytes);
                    l->v_bytes = (uint8_t *)malloc(kv_bytes);
                    MK_ASSERT(l->k_bytes != NULL && l->v_bytes != NULL);
                    for (j = 0u; j < kv_bytes; j += 34u) {
                        l->k_bytes[j] = 0x00u; l->k_bytes[j + 1u] = 0x3Cu;
                        l->v_bytes[j] = 0x00u; l->v_bytes[j + 1u] = 0x3Cu;
                        memset(l->k_bytes + j + 2u, (int)((i + j) % 90u), 32u);
                        memset(l->v_bytes + j + 2u, (int)((i * 3u + j) % 90u), 32u);
                    }
                    l->indexer_ring_len = ring_el;
                    l->indexer_ring = (float *)malloc(ring_el * sizeof(float));
                    l->indexer_pooled_len = pooled_el;
                    l->indexer_pooled_keys = (float *)malloc(pooled_el * sizeof(float));
                    MK_ASSERT(l->indexer_ring != NULL && l->indexer_pooled_keys != NULL);
                    for (j = 0u; j < ring_el; ++j) l->indexer_ring[j] = (float)((int)(j % 19u) - 9) * 0.25f;
                    for (j = 0u; j < pooled_el; ++j) l->indexer_pooled_keys[j] = (float)((int)(j % 17u) - 8) * 0.25f;
                } else {
                    l->row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
                    l->row.presence = MK_MHSP_PRESENCE_CONV | MK_MHSP_PRESENCE_GDN;
                    l->gdn_conv_len = real_conv_el;
                    l->gdn_conv_state = (float *)malloc(real_conv_el * sizeof(float));
                    l->gdn_state_len = state_el;
                    l->gdn_state = (float *)malloc(state_el * sizeof(float));
                    MK_ASSERT(l->gdn_conv_state != NULL && l->gdn_state != NULL);
                    for (j = 0u; j < real_conv_el; ++j) l->gdn_conv_state[j] = (float)((int)((j + i) % 21u) - 10) * 0.1f;
                    for (j = 0u; j < state_el; ++j) {
                        /* Include exact zeros, subnormals, and tie-to-even half-integers */
                        if ((j % 97u) == 0u) {
                            l->gdn_state[j] = 0.0f;
                        } else if ((j % 53u) == 0u) {
                            l->gdn_state[j] = 1e-8f;
                        } else {
                            l->gdn_state[j] = (float)((int)((j * 7u + i * 13u) % 251u) - 125) * 0.01f;
                        }
                    }
                }
            }
        }

        for (qi = 0u; qi < 3u; ++qi) {
            uint8_t *ref_blob = NULL;
            size_t ref_len = 0u;
            uint8_t ref_sha[32];
            mk_mhsp_page_t decoded;
            MK_ASSERT_STATUS(mk_mhsp_encode_parallel(&page, quants[qi], 1u, &ref_blob, &ref_len), MK_OK);
            mk_sha256(ref_blob, ref_len, ref_sha);
            MK_ASSERT_STATUS(mk_mhsp_decode(ref_blob, ref_len, &decoded), MK_OK);
            mk_mhsp_page_free(&decoded);

            for (ti = 1u; ti < 5u; ++ti) {
                uint8_t *par_blob = NULL;
                size_t par_len = 0u;
                uint8_t par_sha[32];
                MK_ASSERT_STATUS(
                    mk_mhsp_encode_parallel(&page, quants[qi], thread_counts[ti], &par_blob, &par_len),
                    MK_OK);
                mk_sha256(par_blob, par_len, par_sha);
                MK_ASSERT(par_len == ref_len);
                MK_ASSERT(memcmp(par_sha, ref_sha, 32u) == 0);
                MK_ASSERT(memcmp(par_blob, ref_blob, ref_len) == 0);
                mk_free(par_blob);
            }
            mk_free(ref_blob);
        }

        /* Fail-closed NaN injection in layer 8 must return MK_ERR_NON_FINITE cleanly on 1T & 4T. */
        {
            uint8_t *bad_b = NULL;
            size_t bad_l = 0u;
            float saved = page.layers[8].gdn_state[1234];
            page.layers[8].gdn_state[1234] = (float)NAN;
            MK_ASSERT_STATUS(mk_mhsp_encode_parallel(&page, MK_RECURRENT_INT8_G32, 1u, &bad_b, &bad_l), MK_ERR_NON_FINITE);
            MK_ASSERT(bad_b == NULL && bad_l == 0u);
            MK_ASSERT_STATUS(mk_mhsp_encode_parallel(&page, MK_RECURRENT_INT8_G32, 4u, &bad_b, &bad_l), MK_ERR_NON_FINITE);
            MK_ASSERT(bad_b == NULL && bad_l == 0u);
            page.layers[8].gdn_state[1234] = saved;
        }

        mk_mhsp_page_free(&page);
    }

    /* 3. Multi-layer CHSP (8 Mamba + 4 Attn layers): 1T vs 4T bit-exact SHA-256 parity. */
    {
        mk_chsp_page_t page;
        static const uint8_t pc[] = "full_prefix_v1";
        static const uint8_t lp[] = "MMMMMMMMAAAA";
        const uint32_t n_pos = 64u;
        const size_t conv_el = 3u * (64u + 2u * 1u * 32u);
        const size_t ssm_el = 4u * 16u * 32u * 8u; /* 16,384 floats/layer */
        const size_t attn_b = (size_t)n_pos * 2u * 64u * 2u;
        uint8_t *b1 = NULL, *b4 = NULL;
        size_t l1 = 0u, l4 = 0u;
        uint8_t s1[32], s4[32];
        size_t i, j;

        memset(&page, 0, sizeof(page));
        memcpy(page.envelope.magic, "CHSP", 4u);
        page.envelope.version = MK_HYBRID_VERSION_V2;
        page.envelope.flags = MK_HYBRID_FLAG_RECURRENT_INT8_G32;
        page.envelope.n_pos = n_pos;
        page.envelope.tmax = 4096u;
        memset(page.envelope.model_fingerprint, 0x33, 32u);
        memset(page.envelope.tokenizer_fingerprint, 0x44, 32u);
        memset(page.envelope.prefix_token_sha256, 0x55, 32u);

        page.header.hidden = 64u;
        page.header.n_mamba = 8u;
        page.header.n_attn = 4u;
        page.header.n_heads = 4u;
        page.header.n_kv_heads = 2u;
        page.header.head_dim = 64u;
        page.header.rope_dim = 0u;
        page.header.ssm_conv_kernel = 4u;
        page.header.ssm_inner_size = 64u;
        page.header.ssm_n_groups = 1u;
        page.header.ssm_state_size = 32u;
        page.header.ssm_n_heads = 4u;
        page.header.ssm_head_dim = 16u;
        page.header.kv_type = MK_HYBRID_KV_F16;
        page.header.last_hidden_valid = 1u;
        page.header.position_contract_len = (uint16_t)(sizeof(pc) - 1u);
        page.header.position_contract = (uint8_t *)malloc(page.header.position_contract_len);
        memcpy(page.header.position_contract, pc, page.header.position_contract_len);
        page.header.layer_pattern_len = (uint16_t)(sizeof(lp) - 1u);
        page.header.layer_pattern = (uint8_t *)malloc(page.header.layer_pattern_len);
        memcpy(page.header.layer_pattern, lp, page.header.layer_pattern_len);

        page.n_mamba_layers = 8u;
        page.mamba_layers = (mk_chsp_mamba_layer_t *)calloc(8u, sizeof(mk_chsp_mamba_layer_t));
        page.n_attn_layers = 4u;
        page.attn_layers = (mk_chsp_attn_layer_t *)calloc(4u, sizeof(mk_chsp_attn_layer_t));
        page.last_hidden_len = 64u;
        page.last_hidden = (float *)calloc(64u, sizeof(float));
        MK_ASSERT(page.mamba_layers != NULL && page.attn_layers != NULL && page.last_hidden != NULL);

        {
            const size_t real_ssm_el = 4u * 16u * 32u;
            (void)ssm_el;
            for (i = 0u; i < 8u; ++i) {
                page.mamba_layers[i].conv_len = conv_el;
                page.mamba_layers[i].conv_state = (float *)malloc(conv_el * sizeof(float));
                page.mamba_layers[i].ssm_len = real_ssm_el;
                page.mamba_layers[i].ssm_state = (float *)malloc(real_ssm_el * sizeof(float));
                for (j = 0u; j < conv_el; ++j) page.mamba_layers[i].conv_state[j] = (float)((int)((j + i) % 15u) - 7) * 0.1f;
                for (j = 0u; j < real_ssm_el; ++j) page.mamba_layers[i].ssm_state[j] = (float)((int)((j * 5u + i) % 211u) - 105) * 0.02f;
            }
        }
        for (i = 0u; i < 4u; ++i) {
            page.attn_layers[i].kv_bytes_len = attn_b;
            page.attn_layers[i].k_bytes = (uint8_t *)calloc(attn_b, 1u);
            page.attn_layers[i].v_bytes = (uint8_t *)calloc(attn_b, 1u);
        }

        MK_ASSERT_STATUS(mk_chsp_encode_parallel(&page, MK_RECURRENT_INT8_G32, 1u, &b1, &l1), MK_OK);
        MK_ASSERT_STATUS(mk_chsp_encode_parallel(&page, MK_RECURRENT_INT8_G32, 4u, &b4, &l4), MK_OK);
        mk_sha256(b1, l1, s1);
        mk_sha256(b4, l4, s4);
        MK_ASSERT(l1 == l4 && memcmp(s1, s4, 32u) == 0 && memcmp(b1, b4, l1) == 0);
        mk_free(b1);
        mk_free(b4);
        mk_chsp_page_free(&page);
    }

    /* 4. Multi-layer MKKV v2 (8 layers): 1T vs 4T bit-exact SHA-256 parity. */
    {
        const uint32_t n_tokens = 32u;
        const uint16_t n_kv_heads = 2u;
        const uint16_t head_dim = 256u;
        const size_t n_el = (size_t)n_tokens * (size_t)n_kv_heads * (size_t)head_dim;
        float *kbuf = (float *)malloc(n_el * sizeof(float));
        float *vbuf = (float *)malloc(n_el * sizeof(float));
        mk_mkkv_layer_input_t inputs[8];
        uint8_t *b1 = NULL, *b4 = NULL;
        size_t l1 = 0u, l4 = 0u;
        uint8_t s1[32], s4[32];
        size_t i;

        MK_ASSERT(kbuf != NULL && vbuf != NULL);
        for (i = 0u; i < n_el; ++i) {
            kbuf[i] = (float)((int)(i % 101u) - 50) * 0.03f;
            vbuf[i] = (float)((int)((i * 3u) % 97u) - 48) * 0.04f;
        }
        for (i = 0u; i < 8u; ++i) {
            inputs[i].layer_id = (uint16_t)(i * 4u + 3u);
            inputs[i].head_dim = head_dim;
            inputs[i].is_global = 1u;
            inputs[i].quant = (i == 7u) ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_INT4_G32;
            inputs[i].k_f32 = kbuf;
            inputs[i].v_f32 = vbuf;
        }
        MK_ASSERT_STATUS(
            mk_mkkv_encode_v2_parallel(MK_SCOPE_GENERIC_GLOBAL, n_tokens, n_kv_heads,
                                       inputs, 8u, 0, 1u, &b1, &l1),
            MK_OK);
        MK_ASSERT_STATUS(
            mk_mkkv_encode_v2_parallel(MK_SCOPE_GENERIC_GLOBAL, n_tokens, n_kv_heads,
                                       inputs, 8u, 0, 4u, &b4, &l4),
            MK_OK);
        mk_sha256(b1, l1, s1);
        mk_sha256(b4, l4, s4);
        MK_ASSERT(l1 == l4 && memcmp(s1, s4, 32u) == 0 && memcmp(b1, b4, l1) == 0);
        mk_free(b1);
        mk_free(b4);
        free(kbuf);
        free(vbuf);
    }
}

static void test_mkkv_byte_caps_and_env_overrides(void) {
    size_t lim = 0u;
    MK_ASSERT(MK_MAX_PAGE_BYTES == (size_t)(1024u * 1024u * 1024u));
#if SIZE_MAX > 0xFFFFFFFFu
    MK_ASSERT(MK_MAX_DECODED_BYTES == (size_t)(4ULL * 1024ULL * 1024ULL * 1024ULL));
#endif
    MK_ASSERT_STATUS(mk_resolve_max_page_bytes(&lim), MK_OK);
    MK_ASSERT(lim == MK_MAX_PAGE_BYTES);
    MK_ASSERT_STATUS(mk_resolve_max_decoded_bytes(&lim), MK_OK);
    MK_ASSERT(lim == MK_MAX_DECODED_BYTES);
    MK_ASSERT_STATUS(mk_resolve_max_page_bytes(NULL), MK_ERR_INVALID_ARG);
    MK_ASSERT_STATUS(mk_resolve_max_decoded_bytes(NULL), MK_ERR_INVALID_ARG);

#if !defined(_WIN32)
    /* Build 8,193-token fa_5_11_17_23 INT4 page (~35.6 MiB wire, 268,468,224 B FP32 > 256 MiB). */
    {
        const uint32_t n_tok = 8193u;
        const size_t elems = (size_t)n_tok * 2u * 512u;
        const size_t dlen = elems / 2u;
        const size_t slen = (elems / 32u) * 2u;
        const size_t total = MK_MKKV_HEADER_BYTES + 4u * (MK_MKKV_V2_LAYER_DESC_BYTES + 2u * dlen + 2u * slen);
        uint8_t *blob = (uint8_t *)calloc(1u, total);
        static const uint16_t lids[4] = { 5u, 11u, 17u, 23u };
        size_t pos = MK_MKKV_HEADER_BYTES;
        size_t li;
        mk_mkkv_page_t view;
        MK_ASSERT(blob != NULL);
        memcpy(blob, "MKKV", 4u);
        mk_write_u16_le(blob + 4u, MK_MKKV_VERSION_V2);
        blob[6u] = (uint8_t)MK_SCOPE_FA_5_11_17_23;
        blob[7u] = MK_MKKV_QUANT_MIXED_V2;
        mk_write_u16_le(blob + 10u, 2u);
        mk_write_u32_le(blob + 12u, n_tok);
        mk_write_u16_le(blob + 16u, 4u);
        for (li = 0u; li < 4u; ++li) {
            uint8_t *d = blob + pos;
            mk_write_u16_le(d + 0u, lids[li]);
            mk_write_u16_le(d + 2u, 512u);
            d[4u] = 3u;
            d[5u] = 32u;
            mk_write_u32_le(d + 8u, (uint32_t)dlen);
            mk_write_u32_le(d + 12u, (uint32_t)dlen);
            mk_write_u32_le(d + 16u, (uint32_t)slen);
            mk_write_u32_le(d + 20u, (uint32_t)slen);
            pos += MK_MKKV_V2_LAYER_DESC_BYTES + 2u * dlen + 2u * slen;
        }
        MK_ASSERT_STATUS(mk_mkkv_parse(blob, total, 1, &view), MK_OK);
        MK_ASSERT(view.n_tokens == n_tok);
        mk_mkkv_page_free(&view);

        MK_ASSERT(setenv("MONGRELKV_MAX_DECODED_BYTES", "268435456", 1) == 0);
        MK_ASSERT_STATUS(mk_mkkv_parse(blob, total, 1, &view), MK_ERR_SIZE_LIMIT);
        MK_ASSERT(unsetenv("MONGRELKV_MAX_DECODED_BYTES") == 0);

        MK_ASSERT(setenv("MONGRELKV_MAX_BLOB_BYTES", "1048576", 1) == 0);
        MK_ASSERT_STATUS(mk_mkkv_parse(blob, total, 1, &view), MK_ERR_SIZE_LIMIT);
        MK_ASSERT(unsetenv("MONGRELKV_MAX_BLOB_BYTES") == 0);

        /* Fail-closed malformed / zero / overflow env vars */
        MK_ASSERT(setenv("MONGRELKV_MAX_BLOB_BYTES", "", 1) == 0);
        MK_ASSERT_STATUS(mk_resolve_max_page_bytes(&lim), MK_ERR_INVALID_ARG);
        MK_ASSERT(setenv("MONGRELKV_MAX_BLOB_BYTES", "0", 1) == 0);
        MK_ASSERT_STATUS(mk_resolve_max_page_bytes(&lim), MK_ERR_SIZE_LIMIT);
        MK_ASSERT(setenv("MONGRELKV_MAX_BLOB_BYTES", "-1", 1) == 0);
        MK_ASSERT_STATUS(mk_resolve_max_page_bytes(&lim), MK_ERR_INVALID_ARG);
        MK_ASSERT(setenv("MONGRELKV_MAX_BLOB_BYTES", "100MB", 1) == 0);
        MK_ASSERT_STATUS(mk_resolve_max_page_bytes(&lim), MK_ERR_INVALID_ARG);
        MK_ASSERT(setenv("MONGRELKV_MAX_BLOB_BYTES", "99999999999999999999", 1) == 0);
        MK_ASSERT_STATUS(mk_resolve_max_page_bytes(&lim), MK_ERR_SIZE_LIMIT);
        MK_ASSERT(unsetenv("MONGRELKV_MAX_BLOB_BYTES") == 0);
        free(blob);
    }
#endif
}

static void test_zero_borrow_int4_swar_and_simd_parity(void) {
    const char *backend = mk_int4_active_backend();
    MK_ASSERT(backend != NULL);
    MK_ASSERT(strcmp(backend, "avx-vnni") == 0 ||
              strcmp(backend, "avx2+f16c") == 0 ||
              strcmp(backend, "avx2") == 0 ||
              strcmp(backend, "swar") == 0);

    /* 1. Exhaustive 256-byte nibble pair parity (all 16x16 pairs in [-8, 7]^2). */
    {
        uint8_t packed[256];
        int8_t unpacked[512];
        size_t i;
        for (i = 0u; i < 256u; ++i) {
            packed[i] = (uint8_t)i;
        }
        MK_ASSERT_STATUS(mk_int4_unpack_swar_i8(packed, 256u, 512u, unpacked, 512u), MK_OK);
        for (i = 0u; i < 256u; ++i) {
            uint8_t b = packed[i];
            int exp_lo = (int)(b & 0x0Fu) - (((b & 0x08u) != 0u) ? 16 : 0);
            int exp_hi = (int)(b >> 4u)   - (((b & 0x80u) != 0u) ? 16 : 0);
            MK_ASSERT((int)unpacked[i * 2u] == exp_lo);
            MK_ASSERT((int)unpacked[i * 2u + 1u] == exp_hi);
        }
        /* Reject short input, short output, or NULL output on n > 0; accept n == 0. */
        MK_ASSERT_STATUS(mk_int4_unpack_swar_i8(packed, 255u, 512u, unpacked, 512u), MK_ERR_BAD_HEADER);
        MK_ASSERT_STATUS(mk_int4_unpack_swar_i8(packed, 256u, 512u, unpacked, 511u), MK_ERR_BUFFER_TOO_SMALL);
        MK_ASSERT_STATUS(mk_int4_unpack_swar_i8(packed, 256u, 512u, NULL, 512u), MK_ERR_INVALID_ARG);
        MK_ASSERT_STATUS(mk_int4_unpack_swar_i8(NULL, 0u, 0u, NULL, 0u), MK_OK);
    }

    /* 2. All edge & odd tail lengths (n = 0, 1, 2, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 97). */
    {
        static const size_t lens[] = {
            0u, 1u, 2u, 7u, 8u, 9u, 15u, 16u, 31u, 32u, 33u, 63u, 64u, 65u, 97u
        };
        static const uint16_t test_scales[] = {
            0x3C00u, /* +1.0 */
            0xBC00u, /* -1.0 */
            0x0000u, /* +0.0 */
            0x8000u, /* -0.0 */
            0x0001u, /* +2^-24 subnormal */
            0x8001u, /* -2^-24 subnormal */
            0x3555u, /* ~0.33325 */
            0x7BFFu  /* max finite FP16 = 65504.0 */
        };
        size_t li, si;
        for (li = 0u; li < sizeof(lens) / sizeof(lens[0]); ++li) {
            size_t n = lens[li];
            size_t n_groups = (n / 32u) + (((n % 32u) != 0u) ? 1u : 0u);
            uint8_t packed[128];
            uint8_t scales[16];
            int8_t unpacked[128];
            float out[128];
            float ref[128];
            size_t i;

            for (i = 0u; i < n_groups * 16u; ++i) {
                packed[i] = (uint8_t)((i * 53u + li * 17u + 0xA5u) & 0xFFu);
            }
            MK_ASSERT_STATUS(
                mk_int4_unpack_swar_i8(packed, n_groups * 16u, n, unpacked, sizeof(unpacked)),
                MK_OK);
            for (i = 0u; i < n; ++i) {
                uint8_t b = packed[i / 2u];
                int exp_q = ((i & 1u) == 0u)
                    ? ((int)(b & 0x0Fu) - (((b & 0x08u) != 0u) ? 16 : 0))
                    : ((int)(b >> 4u)   - (((b & 0x80u) != 0u) ? 16 : 0));
                MK_ASSERT((int)unpacked[i] == exp_q);
            }

            for (si = 0u; si < sizeof(test_scales) / sizeof(test_scales[0]); ++si) {
                size_t g;
                for (g = 0u; g < n_groups; ++g) {
                    uint16_t sb = test_scales[(si + g) % (sizeof(test_scales) / sizeof(test_scales[0]))];
                    mk_write_u16_le(scales + g * 2u, sb);
                }
                MK_ASSERT_STATUS(
                    mk_int4_g32_dequantize_swar_f32(
                        packed, n_groups * 16u, scales, n_groups * 2u, n, out, 128u),
                    MK_OK);
                for (i = 0u; i < n; ++i) {
                    uint16_t sb = mk_read_u16_le(scales + (i / 32u) * 2u);
                    float s = mk_f16_to_f32(sb);
                    ref[i] = (float)unpacked[i] * s;
                }
                if (n > 0u) {
                    /* Exact IEEE-754 bit-for-bit equality (including -0.0 vs +0.0). */
                    MK_ASSERT(memcmp(out, ref, n * sizeof(float)) == 0);
                }
            }
        }
        /* Reject non-finite scale on partial tail group. */
        {
            uint8_t packed[16];
            uint8_t bad_scale[2] = {0x00u, 0x7Cu}; /* +Inf */
            float out[7];
            memset(packed, 0, sizeof(packed));
            MK_ASSERT_STATUS(
                mk_int4_g32_dequantize_swar_f32(packed, 16u, bad_scale, 2u, 7u, out, 7u),
                MK_ERR_NON_FINITE);
            MK_ASSERT_STATUS(
                mk_int4_g32_dequantize_swar_f32(packed, 16u, bad_scale, 2u, 7u, out, 6u),
                MK_ERR_BUFFER_TOO_SMALL);
        }
    }

    /* 3. Exhaustive 65,536 FP16 scale sweep x all 16 signed int4 nibbles [-8, 7]:
     *    Proves bit-exact parity across FP32, BF16, and FP16 (including overflow rejection). */
    {
        uint8_t grp[16];
        uint32_t s_u32;
        size_t i;
        /* Group contains all 16 nibbles twice: -8, -7, ..., +7, -8, -7, ..., +7. */
        for (i = 0u; i < 16u; ++i) {
            int q0 = (int)((i * 2u) % 16u) - 8;
            int q1 = (int)((i * 2u + 1u) % 16u) - 8;
            grp[i] = (uint8_t)((mk_i8_to_u8(q0) & 0x0Fu) | ((mk_i8_to_u8(q1) & 0x0Fu) << 4u));
        }
        for (s_u32 = 0u; s_u32 <= 0xFFFFu; ++s_u32) {
            uint16_t s_bits = (uint16_t)s_u32;
            uint8_t sb[2];
            float out_f32[32], ref_f32[32];
            uint16_t out_bf16[32], ref_bf16[32];
            uint16_t out_f16[32], ref_f16[32];
            mk_status_t st_f32, st_bf16, st_f16;

            mk_write_u16_le(sb, s_bits);
            st_f32 = mk_mkkv_dequantize_tensor(
                grp, 16u, sb, 2u, MK_MKKV_QUANT_INT4_G32, 32u, out_f32);
            st_bf16 = mk_mkkv_dequantize_tensor_to_bf16(
                grp, 16u, sb, 2u, MK_MKKV_QUANT_INT4_G32, 32u, out_bf16);
            st_f16 = mk_mkkv_dequantize_tensor_to_f16(
                grp, 16u, sb, 2u, MK_MKKV_QUANT_INT4_G32, 32u, out_f16);

            if ((s_bits & 0x7C00u) == 0x7C00u) {
                MK_ASSERT_STATUS(st_f32, MK_ERR_NON_FINITE);
                MK_ASSERT_STATUS(st_bf16, MK_ERR_NON_FINITE);
                MK_ASSERT_STATUS(st_f16, MK_ERR_NON_FINITE);
            } else {
                float scale = mk_f16_to_f32(s_bits);
                mk_status_t exp_f16_st = MK_OK;
                MK_ASSERT_STATUS(st_f32, MK_OK);
                MK_ASSERT_STATUS(st_bf16, MK_OK);
                for (i = 0u; i < 32u; ++i) {
                    int q = (int)(i % 16u) - 8;
                    float v = (float)q * scale;
                    ref_f32[i] = v;
                    MK_ASSERT_STATUS(mk_f32_to_bf16_finite(v, &ref_bf16[i]), MK_OK);
                    if (exp_f16_st == MK_OK) {
                        exp_f16_st = mk_f32_to_f16_finite(v, &ref_f16[i]);
                    }
                }
                MK_ASSERT(memcmp(out_f32, ref_f32, sizeof(ref_f32)) == 0);
                MK_ASSERT(memcmp(out_bf16, ref_bf16, sizeof(ref_bf16)) == 0);
                MK_ASSERT_STATUS(st_f16, exp_f16_st);
                if (exp_f16_st == MK_OK) {
                    MK_ASSERT(memcmp(out_f16, ref_f16, sizeof(ref_f16)) == 0);
                }
            }
        }
    }

    /* 4. Zero-borrow group-32 integer & FP32 dot product exact parity (incl. extremes & Bolt/Qwen4 shapes). */
    {
        const size_t n_groups = 64u; /* 2048 elements: covers Qwen4/Bolt/Gemma4 head dims */
        uint8_t k_data[64u * 16u];
        uint8_t k_scales[64u * 2u];
        int8_t q_i8[64u * 32u];
        int8_t q_evod[64u * 32u];
        int32_t q_gsum8[64];
        float q_scales[64];
        int32_t dots[64];
        uint32_t rng = 0x51A7BEEFu;
        size_t g, i;
        float score = 0.0f;
        float ref_score = 0.0f;

        /* Group 0: all k=-8, all q=-128 (max positive signed product +32768; offset product 0) */
        memset(k_data, 0x88, 16u);
        memset(q_i8, -128, 32u);
        /* Group 1: all k=+7, all q=-128 (max negative offset product 15*(-128)*32 = -61440!) */
        memset(k_data + 16u, 0x77, 16u);
        memset(q_i8 + 32u, -128, 32u);
        /* Group 2: all k=+7, all q=+127 (max positive offset product 15*127*32 = +60960!) */
        memset(k_data + 32u, 0x77, 16u);
        memset(q_i8 + 64u, 127, 32u);
        /* Remaining groups: pseudo-random full range [-8, 7] x [-128, 127]. */
        for (i = 48u; i < sizeof(k_data); ++i) {
            rng = rng * 1664525u + 1013904223u;
            k_data[i] = (uint8_t)(rng >> 24u);
        }
        for (i = 96u; i < sizeof(q_i8); ++i) {
            rng = rng * 1664525u + 1013904223u;
            q_i8[i] = mk_u8_to_i8((uint8_t)(rng >> 24u));
        }
        for (g = 0u; g < n_groups; ++g) {
            uint16_t ks_bits = 0u;
            MK_ASSERT_STATUS(mk_f32_to_f16_finite(0.05f + 0.01f * (float)(g % 13u), &ks_bits), MK_OK);
            mk_write_u16_le(k_scales + g * 2u, ks_bits);
            q_scales[g] = 0.02f * (float)((int)(g % 9u) - 4);
        }

        MK_ASSERT_STATUS(
            mk_int4_g32_prepare_q_i8(
                q_i8, sizeof(q_i8), q_evod, sizeof(q_evod), q_gsum8, n_groups),
            MK_OK);
        /* Verify in-place q_i8 == out_q_evod safety. */
        {
            int8_t inplace[32];
            int32_t gsum_in[1];
            memcpy(inplace, q_i8, 32u);
            MK_ASSERT_STATUS(mk_int4_g32_prepare_q_i8(inplace, 32u, inplace, 32u, gsum_in, 1u), MK_OK);
            MK_ASSERT(memcmp(inplace, q_evod, 32u) == 0 && gsum_in[0] == q_gsum8[0]);
        }
        MK_ASSERT_STATUS(
            mk_int4_g32_dot_i8_groups(
                k_data, sizeof(k_data), q_evod, sizeof(q_evod),
                q_gsum8, n_groups, n_groups, dots, n_groups),
            MK_OK);
        MK_ASSERT_STATUS(
            mk_int4_g32_dot_f32(
                k_data, sizeof(k_data), k_scales, sizeof(k_scales),
                q_evod, sizeof(q_evod), q_gsum8, n_groups,
                q_scales, n_groups, n_groups, &score),
            MK_OK);

        for (g = 0u; g < n_groups; ++g) {
            int32_t ref_dot = 0;
            float ks = mk_f16_to_f32(mk_read_u16_le(k_scales + g * 2u));
            for (i = 0u; i < 16u; ++i) {
                uint8_t b = k_data[g * 16u + i];
                int lo = (int)(b & 0x0Fu) - (((b & 0x08u) != 0u) ? 16 : 0);
                int hi = (int)(b >> 4u)   - (((b & 0x80u) != 0u) ? 16 : 0);
                ref_dot += lo * (int32_t)q_i8[g * 32u + i * 2u];
                ref_dot += hi * (int32_t)q_i8[g * 32u + i * 2u + 1u];
            }
            MK_ASSERT(dots[g] == ref_dot);
            ref_score += (float)ref_dot * (ks * q_scales[g]);
        }
        MK_ASSERT(memcmp(&score, &ref_score, sizeof(float)) == 0);

        /* Error-path contract: zero groups, mismatched lengths, invalid q_gsum8, non-finite scales. */
        score = 42.0f;
        MK_ASSERT_STATUS(
            mk_int4_g32_dot_f32(NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, 0u, &score),
            MK_OK);
        MK_ASSERT(score == 0.0f);

        MK_ASSERT_STATUS(
            mk_int4_g32_dot_i8_groups(
                k_data, sizeof(k_data), q_evod, sizeof(q_evod) - 1u,
                q_gsum8, n_groups, n_groups, dots, n_groups),
            MK_ERR_BAD_HEADER);
        MK_ASSERT_STATUS(
            mk_int4_g32_dot_i8_groups(
                k_data, sizeof(k_data), q_evod, sizeof(q_evod),
                q_gsum8, n_groups, n_groups, dots, n_groups - 1u),
            MK_ERR_BUFFER_TOO_SMALL);
        {
            int32_t saved = q_gsum8[0];
            q_gsum8[0] = 3; /* not multiple of 8 -> rejected fail-closed */
            MK_ASSERT_STATUS(
                mk_int4_g32_dot_i8_groups(
                    k_data, sizeof(k_data), q_evod, sizeof(q_evod),
                    q_gsum8, n_groups, n_groups, dots, n_groups),
                MK_ERR_INVALID_ARG);
            q_gsum8[0] = 40000; /* out of [-32768, 32512] -> rejected fail-closed */
            MK_ASSERT_STATUS(
                mk_int4_g32_dot_f32(
                    k_data, sizeof(k_data), k_scales, sizeof(k_scales),
                    q_evod, sizeof(q_evod), q_gsum8, n_groups,
                    q_scales, n_groups, n_groups, &score),
                MK_ERR_INVALID_ARG);
            q_gsum8[0] = saved;
        }

        score = 42.0f;
        k_scales[0] = 0x00u;
        k_scales[1] = 0x7Cu; /* +Inf */
        MK_ASSERT_STATUS(
            mk_int4_g32_dot_f32(
                k_data, sizeof(k_data), k_scales, sizeof(k_scales),
                q_evod, sizeof(q_evod), q_gsum8, n_groups,
                q_scales, n_groups, n_groups, &score),
            MK_ERR_NON_FINITE);
        MK_ASSERT(score == 0.0f);

        mk_write_u16_le(k_scales, 0x3C00u);
        q_scales[0] = (float)NAN;
        score = 42.0f;
        MK_ASSERT_STATUS(
            mk_int4_g32_dot_f32(
                k_data, sizeof(k_data), k_scales, sizeof(k_scales),
                q_evod, sizeof(q_evod), q_gsum8, n_groups,
                q_scales, n_groups, n_groups, &score),
            MK_ERR_NON_FINITE);
        MK_ASSERT(score == 0.0f);
    }
}

static void test_hadamard_fwht_v_mla_and_heavy_tail_snr(void) {
    /* 1. Direct FWHT involutivity, Parseval energy preservation, bit-exact [512..576) RoPE tail,
     *    and atomic rollback on FP32 overflow. */
    {
        const size_t dims[5] = {32u, 64u, 128u, 256u, 512u};
        uint32_t rng = 0x2027F00Du;
        size_t di, i;
        for (di = 0u; di < 5u; ++di) {
            size_t d = dims[di];
            size_t n = 3u * d;
            float *inp = (float *)malloc(n * sizeof(float));
            float *h   = (float *)malloc(n * sizeof(float));
            float *hh  = (float *)malloc(n * sizeof(float));
            double e_in = 0.0, e_h = 0.0;
            MK_ASSERT(inp != NULL && h != NULL && hh != NULL);
            for (i = 0u; i < n; ++i) {
                inp[i] = mk_det_val(&rng, 2.0f);
                e_in += (double)inp[i] * (double)inp[i];
            }
            MK_ASSERT_STATUS(mk_fwht_f32_rows(inp, n, 3u, d, h, n), MK_OK);
            for (i = 0u; i < n; ++i) {
                e_h += (double)h[i] * (double)h[i];
            }
            MK_ASSERT(fabs(e_in - e_h) < e_in * 1e-5);
            /* In-place inverse == out-of-place inverse == original */
            memcpy(hh, h, n * sizeof(float));
            MK_ASSERT_STATUS(mk_fwht_f32_rows(hh, n, 3u, d, hh, n), MK_OK);
            for (i = 0u; i < n; ++i) {
                MK_ASSERT(fabsf(hh[i] - inp[i]) < 1e-5f);
            }
            free(inp);
            free(h);
            free(hh);
        }

        /* Block-512 FWHT preserves [512..576) bit-for-bit (including -0.0f) */
        {
            float orig[2u * 576u];
            float work[2u * 576u];
            for (i = 0u; i < 2u * 576u; ++i) {
                orig[i] = mk_det_val(&rng, 1.5f);
            }
            orig[512u] = -0.0f;
            memcpy(work, orig, sizeof(orig));
            MK_ASSERT_STATUS(mk_fwht_block512_f32_rows(work, 2u * 576u, 2u, work, 2u * 576u), MK_OK);
            for (i = 512u; i < 576u; ++i) {
                MK_ASSERT(memcmp(&work[i], &orig[i], sizeof(float)) == 0);
                MK_ASSERT(memcmp(&work[576u + i], &orig[576u + i], sizeof(float)) == 0);
            }
            MK_ASSERT_STATUS(mk_fwht_block512_f32_rows(work, 2u * 576u, 2u, work, 2u * 576u), MK_OK);
            for (i = 0u; i < 2u * 576u; ++i) {
                MK_ASSERT(fabsf(work[i] - orig[i]) < 1e-5f);
            }
        }

        /* Atomic error rollback on in-place FP32 overflow: row 0 MUST remain untouched! */
        {
            float buf[64], orig[64];
            for (i = 0u; i < 32u; ++i) buf[i] = 1.0f;
            for (i = 32u; i < 64u; ++i) buf[i] = 3.0e38f;
            memcpy(orig, buf, sizeof(orig));
            MK_ASSERT_STATUS(mk_fwht_f32_rows(buf, 64u, 2u, 32u, buf, 64u), MK_ERR_NON_FINITE);
            MK_ASSERT(memcmp(buf, orig, sizeof(orig)) == 0);
            MK_ASSERT_STATUS(mk_fwht_f32_rows(buf, 64u, 2u, 96u, buf, 64u), MK_ERR_BAD_HEADER);
            MK_ASSERT_STATUS(mk_fwht_f32_rows(buf, 31u, 1u, 32u, buf, 32u), MK_ERR_BUFFER_TOO_SMALL);
        }
    }

    /* 2. Full MKKV v2 FWHT encode (serial + parallel), parse, F32/BF16/F16 parity, & negatives. */
    {
        const uint16_t lids[4] = {5u, 11u, 17u, 23u};
        const uint32_t n_tokens = 4u;
        const uint16_t n_kv_heads = 2u;
        const uint16_t hd = 512u;
        const size_t n_el = (size_t)n_tokens * (size_t)n_kv_heads * (size_t)hd;
        float *k_src = (float *)malloc(n_el * sizeof(float));
        float *v_src = (float *)malloc(n_el * sizeof(float));
        float *dk32  = (float *)malloc(n_el * sizeof(float));
        float *dv32  = (float *)malloc(n_el * sizeof(float));
        uint16_t *dkbf = (uint16_t *)malloc(n_el * sizeof(uint16_t));
        uint16_t *dvbf = (uint16_t *)malloc(n_el * sizeof(uint16_t));
        uint16_t *dk16 = (uint16_t *)malloc(n_el * sizeof(uint16_t));
        uint16_t *dv16 = (uint16_t *)malloc(n_el * sizeof(uint16_t));
        mk_mkkv_layer_input_t inputs[4];
        uint8_t *blob_ser = NULL, *blob_par = NULL;
        size_t len_ser = 0u, len_par = 0u;
        mk_mkkv_page_t page;
        uint32_t rng = 0x55AA1234u;
        size_t i;

        MK_ASSERT(k_src && v_src && dk32 && dv32 && dkbf && dvbf && dk16 && dv16);
        for (i = 0u; i < n_el; ++i) {
            k_src[i] = mk_det_val(&rng, 1.5f);
            v_src[i] = mk_det_val(&rng, 1.5f);
        }
        for (i = 0u; i < 4u; ++i) {
            inputs[i].layer_id  = lids[i];
            inputs[i].head_dim  = hd;
            inputs[i].is_global = 1u;
            inputs[i].quant     = (i == 3u) ? MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT
                                            : MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT;
            inputs[i].k_f32     = k_src;
            inputs[i].v_f32     = v_src;
        }
        /* Reject FWHT in v1 encode! */
        {
            uint8_t *bad_b = NULL;
            size_t bad_l = 0u;
            MK_ASSERT_STATUS(
                mk_mkkv_encode_v1(MK_SCOPE_FA_5_11_17_23, MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT,
                                  n_tokens, n_kv_heads, inputs, 4u, 1, &bad_b, &bad_l),
                MK_ERR_BAD_QUANT);
            MK_ASSERT(bad_b == NULL && bad_l == 0u);
        }
        MK_ASSERT_STATUS(
            mk_mkkv_encode_v2(MK_SCOPE_FA_5_11_17_23, n_tokens, n_kv_heads,
                              inputs, 4u, 1, &blob_ser, &len_ser),
            MK_OK);
        MK_ASSERT_STATUS(
            mk_mkkv_encode_v2_parallel(MK_SCOPE_FA_5_11_17_23, n_tokens, n_kv_heads,
                                       inputs, 4u, 1, 2u, &blob_par, &len_par),
            MK_OK);
        MK_ASSERT(len_ser == len_par && memcmp(blob_ser, blob_par, len_ser) == 0);
        MK_ASSERT_STATUS(mk_mkkv_parse(blob_ser, len_ser, 1, &page), MK_OK);
        MK_ASSERT(page.layers[0].k_data_len == n_el && page.layers[0].v_data_len == n_el / 2u);
        MK_ASSERT(page.layers[3].k_data_len == n_el / 2u && page.layers[3].v_data_len == n_el / 2u);

        for (i = 0u; i < 4u; i += 3u) {
            size_t j;
            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer(&page, i, dk32, dv32, n_el), MK_OK);
            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer_to_bf16(&page, i, dkbf, dvbf, n_el), MK_OK);
            MK_ASSERT_STATUS(mk_mkkv_dequantize_layer_to_f16(&page, i, dk16, dv16, n_el), MK_OK);
            for (j = 0u; j < n_el; ++j) {
                uint16_t exp_bf = 0u, exp_16 = 0u;
                MK_ASSERT_STATUS(mk_f32_to_bf16_finite(dk32[j], &exp_bf), MK_OK);
                MK_ASSERT(dkbf[j] == exp_bf);
                MK_ASSERT_STATUS(mk_f32_to_bf16_finite(dv32[j], &exp_bf), MK_OK);
                MK_ASSERT(dvbf[j] == exp_bf);
                MK_ASSERT_STATUS(mk_f32_to_f16_finite(dk32[j], &exp_16), MK_OK);
                MK_ASSERT(dk16[j] == exp_16);
                MK_ASSERT_STATUS(mk_f32_to_f16_finite(dv32[j], &exp_16), MK_OK);
                MK_ASSERT(dv16[j] == exp_16);
            }
        }

        /* Single-plane tensor APIs MUST reject composite/FWHT quant kinds fail closed. */
        {
            uint8_t *qd = NULL, *qs = NULL;
            size_t qdl = 0u, qsl = 0u;
            MK_ASSERT_STATUS(
                mk_mkkv_quantize_tensor(k_src, n_el, MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT,
                                        &qd, &qdl, &qs, &qsl),
                MK_ERR_BAD_QUANT);
            MK_ASSERT_STATUS(
                mk_mkkv_dequantize_tensor(page.layers[0].k_data, page.layers[0].k_data_len,
                                          page.layers[0].k_scales_f16, page.layers[0].k_scales_len,
                                          MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT, n_el, dk32),
                MK_ERR_BAD_QUANT);
        }

        mk_mkkv_page_free(&page);
        mk_free(blob_ser);
        mk_free(blob_par);
        free(k_src); free(v_src); free(dk32); free(dv32);
        free(dkbf); free(dvbf); free(dk16); free(dv16);
    }

    /* 3. Synthetic heavy-tail MLA d=576 (512 c_KV + 64 k_pe) MSE/SNR gain vs std int4_g32 */
    {
        const uint32_t n_tok = 16u;
        const uint16_t hd = 576u;
        const size_t n_el = (size_t)n_tok * (size_t)hd;
        float *mla_ht = (float *)malloc(n_el * sizeof(float));
        float *dec_std = (float *)malloc(n_el * sizeof(float));
        float *dec_fwht = (float *)malloc(n_el * sizeof(float));
        uint16_t *dec_bf16 = (uint16_t *)malloc(n_el * sizeof(uint16_t));
        uint16_t *dec_f16  = (uint16_t *)malloc(n_el * sizeof(uint16_t));
        uint32_t rng = 0xCAFE1234u;
        mk_mkkv_layer_input_t in;
        uint8_t *b_std = NULL, *b_fwht = NULL;
        size_t l_std = 0u, l_fwht = 0u;
        mk_mkkv_page_t p_std, p_fwht;
        double mse_std = 0.0, mse_fwht = 0.0;
        size_t r, c, i;

        MK_ASSERT(mla_ht && dec_std && dec_fwht && dec_bf16 && dec_f16);
        for (r = 0u; r < (size_t)n_tok; ++r) {
            for (c = 0u; c < (size_t)hd; ++c) {
                float val = mk_det_val(&rng, 0.90f);
                if (c < 512u && (c % 32u) == (((c / 32u) * 7u + 3u) % 32u)) {
                    float sign;
                    float amp;
                    rng = (rng * 1664525u) + 1013904223u;
                    sign = (((rng >> 24u) & 1u) == 0u) ? 1.0f : -1.0f;
                    amp = 8.0f + ((float)((rng >> 16u) & 0xFFu) / 255.0f) * 8.0f;
                    val += sign * amp;
                }
                mla_ht[r * (size_t)hd + c] = val;
            }
        }
        in.layer_id = 0u; in.head_dim = hd; in.is_global = 1u;
        in.k_f32 = mla_ht; in.v_f32 = NULL;

        in.quant = MK_MKKV_QUANT_INT4_G32;
        MK_ASSERT_STATUS(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_MLA, n_tok, 1u, &in, 1u, 0, &b_std, &l_std), MK_OK);
        in.quant = MK_MKKV_QUANT_MLA_INT4_G32_FWHT_B512;
        MK_ASSERT_STATUS(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_MLA, n_tok, 1u, &in, 1u, 0, &b_fwht, &l_fwht), MK_OK);
        /* Identical wire size! */
        MK_ASSERT(l_std == l_fwht);

        MK_ASSERT_STATUS(mk_mkkv_parse(b_std, l_std, 0, &p_std), MK_OK);
        MK_ASSERT_STATUS(mk_mkkv_parse(b_fwht, l_fwht, 0, &p_fwht), MK_OK);
        MK_ASSERT_STATUS(mk_mkkv_dequantize_layer(&p_std, 0u, dec_std, NULL, n_el), MK_OK);
        MK_ASSERT_STATUS(mk_mkkv_dequantize_layer(&p_fwht, 0u, dec_fwht, NULL, n_el), MK_OK);
        MK_ASSERT_STATUS(mk_mkkv_dequantize_layer_to_bf16(&p_fwht, 0u, dec_bf16, NULL, n_el), MK_OK);
        MK_ASSERT_STATUS(mk_mkkv_dequantize_layer_to_f16(&p_fwht, 0u, dec_f16, NULL, n_el), MK_OK);

        for (i = 0u; i < n_el; ++i) {
            double ds = (double)dec_std[i] - (double)mla_ht[i];
            double df = (double)dec_fwht[i] - (double)mla_ht[i];
            uint16_t exp_bf = 0u, exp_16 = 0u;
            mse_std += ds * ds;
            mse_fwht += df * df;
            MK_ASSERT_STATUS(mk_f32_to_bf16_finite(dec_fwht[i], &exp_bf), MK_OK);
            MK_ASSERT_STATUS(mk_f32_to_f16_finite(dec_fwht[i], &exp_16), MK_OK);
            MK_ASSERT(dec_bf16[i] == exp_bf && dec_f16[i] == exp_16);
        }
        mse_std /= (double)n_el;
        mse_fwht /= (double)n_el;
        MK_ASSERT(mse_fwht < mse_std * 0.50);

        mk_mkkv_page_free(&p_std);
        mk_mkkv_page_free(&p_fwht);
        mk_free(b_std);
        mk_free(b_fwht);
        free(mla_ht); free(dec_std); free(dec_fwht); free(dec_bf16); free(dec_f16);
    }

    /* 4. Partial-overlap rejection + canonical 1/sqrt(d) binary64 parity across all 11 dims */
    {
        float ov_buf[64];
        float ov_b512[600];
        size_t i;
        static const struct { size_t d; uint64_t bits; } k_dims[11] = {
            {    32u, UINT64_C(0x3fc6a09e667f3bcc) },
            {    64u, UINT64_C(0x3fc0000000000000) },
            {   128u, UINT64_C(0x3fb6a09e667f3bcc) },
            {   256u, UINT64_C(0x3fb0000000000000) },
            {   512u, UINT64_C(0x3fa6a09e667f3bcc) },
            {  1024u, UINT64_C(0x3fa0000000000000) },
            {  2048u, UINT64_C(0x3f96a09e667f3bcc) },
            {  4096u, UINT64_C(0x3f90000000000000) },
            {  8192u, UINT64_C(0x3f86a09e667f3bcc) },
            { 16384u, UINT64_C(0x3f80000000000000) },
            { 32768u, UINT64_C(0x3f76a09e667f3bcc) }
        };

        for (i = 0u; i < 64u; ++i) ov_buf[i] = (float)i;
        MK_ASSERT_STATUS(mk_fwht_f32_rows(ov_buf, 32u, 1u, 32u, ov_buf + 1, 32u), MK_ERR_INVALID_ARG);
        MK_ASSERT_STATUS(mk_fwht_f32_rows(ov_buf + 1, 32u, 1u, 32u, ov_buf, 32u), MK_ERR_INVALID_ARG);
        MK_ASSERT(ov_buf[0] == 0.0f && ov_buf[1] == 1.0f);

        for (i = 0u; i < 600u; ++i) ov_b512[i] = (float)i;
        MK_ASSERT_STATUS(mk_fwht_block512_f32_rows(ov_b512, 576u, 1u, ov_b512 + 8, 576u), MK_ERR_INVALID_ARG);
        MK_ASSERT_STATUS(mk_fwht_block512_f32_rows(ov_b512 + 8, 576u, 1u, ov_b512, 576u), MK_ERR_INVALID_ARG);

        for (i = 0u; i < 11u; ++i) {
            size_t d = k_dims[i].d;
            float *basis = (float *)calloc(d, sizeof(float));
            double dv = 0.0;
            float want;
            uint32_t got_u32 = 0u, want_u32 = 0u;
            MK_ASSERT(basis != NULL);
            basis[0] = 1.0f;
            MK_ASSERT_STATUS(mk_fwht_f32_rows(basis, d, 1u, d, basis, d), MK_OK);
            memcpy(&dv, &k_dims[i].bits, sizeof(dv));
            want = (float)dv;
            memcpy(&got_u32, &basis[0], sizeof(got_u32));
            memcpy(&want_u32, &want, sizeof(want_u32));
            MK_ASSERT(got_u32 == want_u32);
            memcpy(&got_u32, &basis[d - 1u], sizeof(got_u32));
            MK_ASSERT(got_u32 == want_u32);
            free(basis);
        }
    }
}

static void test_mhsp_v3_multimodal_roundtrip_and_negatives(void) {
    mk_mhsp_page_t page;
    mk_mhsp_layer_t layers[2];
    const uint32_t n_pos = 73u;
    const uint32_t tmax = 512u;
    uint8_t k_q8[73u * 2u * 2u * 34u];
    uint8_t v_q8[73u * 2u * 2u * 34u];
    float idx_ring[64u * 16u];
    float idx_pool[36u * 16u];
    float gdn_conv[3u * (2u * 2u * 16u + 4u * 16u)];
    float gdn_state[4u * 16u * 16u];
    float ple_conv[1u * 1u * 1u * 32u];
    int32_t tok_hist[73];
    float nextn[1u * 32u];
    uint8_t tok_le[73u * 4u];
    uint8_t media_dig[32];
    uint8_t wrong_dig[32];
    size_t i;

    memset(&page, 0, sizeof(page));
    memset(layers, 0, sizeof(layers));
    memset(k_q8, 0, sizeof(k_q8));
    memset(v_q8, 0, sizeof(v_q8));
    memset(idx_ring, 0, sizeof(idx_ring));
    memset(idx_pool, 0, sizeof(idx_pool));
    memset(gdn_conv, 0, sizeof(gdn_conv));
    memset(gdn_state, 0, sizeof(gdn_state));
    memset(ple_conv, 0, sizeof(ple_conv));
    memset(nextn, 0, sizeof(nextn));

    for (i = 0u; i < n_pos; ++i) {
        tok_hist[i] = (int32_t)(1000u + i);
        mk_write_u32_le(tok_le + i * 4u, (uint32_t)tok_hist[i]);
    }
    for (i = 0u; i < sizeof(gdn_state) / sizeof(float); ++i) {
        gdn_state[i] = ((float)((int)(i % 31u) - 15)) * 0.0625f;
    }
    mk_sha256((const uint8_t *)"TRIPI-MM-MHSP-V3|shapes_384", 27u, media_dig);
    memcpy(wrong_dig, media_dig, 32u);
    wrong_dig[31u] ^= 0x01u;

    memcpy(page.envelope.magic, "MHSP", 4u);
    page.envelope.n_pos = n_pos;
    page.envelope.tmax = tmax;
    memset(page.envelope.model_fingerprint, 0x11, 32u);
    memset(page.envelope.tokenizer_fingerprint, 0x22, 32u);
    memset(page.envelope.adapter_fingerprint, 0x00, 32u);
    mk_sha256(tok_le, sizeof(tok_le), page.envelope.prefix_token_sha256);

    page.header.hidden = 32u;
    page.header.n_layers = 2u;
    page.header.n_qsa = 1u;
    page.header.n_gdn = 1u;
    page.header.n_kv_heads = 2u;
    page.header.head_dim = 64u;
    page.header.idx_hd = 16u;
    page.header.idx_kpool = 2u;
    page.header.ple_index = 1u;
    page.header.hc = 1u;
    page.header.gdn_nk = 2u;
    page.header.gdn_nv = 4u;
    page.header.gdn_dk = 16u;
    page.header.gdn_dv = 16u;
    page.header.gdn_dconv = 4u;
    page.header.ple_conv_k = 2u;
    page.header.ple_ngram = 1u;
    page.header.vocab = 248320u;
    page.header.kv_type = MK_HYBRID_KV_Q8_0;

    layers[0].row.layer_id = 0u;
    layers[0].row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
    layers[0].row.presence = MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER;
    layers[0].row.pool_stride = 2u;
    layers[0].row.n_pool = n_pos / 2u;
    layers[0].k_bytes = k_q8;
    layers[0].v_bytes = v_q8;
    layers[0].kv_bytes_len = sizeof(k_q8);
    layers[0].indexer_ring = idx_ring;
    layers[0].indexer_ring_len = 64u * 16u;
    layers[0].indexer_pooled_keys = idx_pool;
    layers[0].indexer_pooled_len = 36u * 16u;

    layers[1].row.layer_id = 1u;
    layers[1].row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
    layers[1].row.presence = MK_MHSP_PRESENCE_CONV | MK_MHSP_PRESENCE_GDN;
    layers[1].row.pool_stride = 1u;
    layers[1].row.n_pool = n_pos;
    layers[1].gdn_conv_state = gdn_conv;
    layers[1].gdn_conv_len = sizeof(gdn_conv) / sizeof(float);
    layers[1].gdn_state = gdn_state;
    layers[1].gdn_state_len = sizeof(gdn_state) / sizeof(float);

    page.layers = layers;
    page.n_layer_rows = 2u;
    page.ple_conv = ple_conv;
    page.ple_conv_len = sizeof(ple_conv) / sizeof(float);
    page.tok_hist = tok_hist;
    page.tok_hist_len = n_pos;
    page.last_h_nextn = nextn;
    page.last_h_nextn_len = sizeof(nextn) / sizeof(float);

    page.has_multimodal = 1;
    page.multimodal.mrope_delta = -58;
    page.multimodal.mrope_sec[0] = 11u;
    page.multimodal.mrope_sec[1] = 11u;
    page.multimodal.mrope_sec[2] = 10u;
    page.multimodal.mm_flags = MK_MHSP_MM_FLAG_HAS_MEDIA | MK_MHSP_MM_FLAG_HAS_CANVAS_MROPE;
    page.multimodal.next_image_idx = 1u;
    memcpy(page.multimodal.media_digest, media_dig, 32u);

    {
        const mk_hybrid_recurrent_quant_t qs[3] = {
            MK_RECURRENT_FP32, MK_RECURRENT_INT8_G32, MK_RECURRENT_BF16
        };
        const uint16_t exp_flags[3] = {
            0x0000u, MK_HYBRID_FLAG_RECURRENT_INT8_G32, MK_HYBRID_FLAG_RECURRENT_BF16
        };
        size_t qi;
        for (qi = 0u; qi < 3u; ++qi) {
            uint8_t *b1 = NULL, *b4 = NULL, *re = NULL;
            size_t l1 = 0u, l4 = 0u, rl = 0u;
            mk_mhsp_page_t dec;
            MK_ASSERT_STATUS(mk_mhsp_encode_parallel(&page, qs[qi], 1u, &b1, &l1), MK_OK);
            MK_ASSERT_STATUS(mk_mhsp_encode_parallel(&page, qs[qi], 4u, &b4, &l4), MK_OK);
            MK_ASSERT(l1 == l4 && memcmp(b1, b4, l1) == 0);
            MK_ASSERT_STATUS(mk_mhsp_decode(b1, l1, &dec), MK_OK);
            MK_ASSERT(dec.envelope.version == MK_HYBRID_VERSION_V3);
            MK_ASSERT(dec.envelope.flags == exp_flags[qi]);
            MK_ASSERT(dec.envelope.header_bytes == MK_MHSP_V3_HEADER_BYTES);
            MK_ASSERT(dec.envelope.recurrent_quant == qs[qi]);
            MK_ASSERT(dec.has_multimodal == 1);
            MK_ASSERT(dec.multimodal.mrope_delta == -58);
            MK_ASSERT(dec.multimodal.mrope_sec[0] == 11u &&
                      dec.multimodal.mrope_sec[1] == 11u &&
                      dec.multimodal.mrope_sec[2] == 10u);
            MK_ASSERT(dec.multimodal.mm_flags ==
                      (MK_MHSP_MM_FLAG_HAS_MEDIA | MK_MHSP_MM_FLAG_HAS_CANVAS_MROPE));
            MK_ASSERT(dec.multimodal.next_image_idx == 1u);
            MK_ASSERT_STATUS(mk_mhsp_verify_media_digest(&dec, media_dig), MK_OK);
            MK_ASSERT_STATUS(mk_mhsp_verify_media_digest(&dec, wrong_dig), MK_ERR_DIGEST_MISMATCH);
            MK_ASSERT_STATUS(mk_mhsp_encode(&dec, qs[qi], &re, &rl), MK_OK);
            MK_ASSERT(rl == l1 && memcmp(re, b1, l1) == 0);
            mk_free(re);
            mk_mhsp_page_free(&dec);
            mk_free(b1);
            mk_free(b4);
        }
    }

    /* Direct boundary validation checks (incl. INT32_MIN & UINT32_MAX without UB) */
    {
        mk_mhsp_mm_ext_t ext;
        uint8_t *bad_b = NULL;
        size_t bad_l = 0u;

        memset(&ext, 0, sizeof(ext));
        MK_ASSERT_STATUS(mk_mhsp_mm_ext_validate(&ext, n_pos, tmax, 64u), MK_OK);
        MK_ASSERT_STATUS(mk_mhsp_mm_ext_validate(NULL, n_pos, tmax, 64u), MK_ERR_INVALID_ARG);

        ext.mm_flags = MK_MHSP_MM_FLAG_HAS_CANVAS_MROPE;
        ext.mrope_sec[0] = 11u; ext.mrope_sec[1] = 11u; ext.mrope_sec[2] = 10u;
        ext.mrope_delta = -(int32_t)n_pos;
        MK_ASSERT_STATUS(mk_mhsp_mm_ext_validate(&ext, n_pos, tmax, 64u), MK_OK);
        ext.mrope_delta = -(int32_t)n_pos - 1;
        MK_ASSERT_STATUS(mk_mhsp_mm_ext_validate(&ext, n_pos, tmax, 64u), MK_ERR_BAD_HEADER);
        ext.mrope_delta = INT32_MIN;
        MK_ASSERT_STATUS(mk_mhsp_mm_ext_validate(&ext, n_pos, tmax, 64u), MK_ERR_BAD_HEADER);
        ext.mrope_delta = (int32_t)tmax;
        MK_ASSERT_STATUS(mk_mhsp_mm_ext_validate(&ext, n_pos, tmax, 64u), MK_OK);
        ext.mrope_delta = (int32_t)tmax + 1;
        MK_ASSERT_STATUS(mk_mhsp_mm_ext_validate(&ext, n_pos, tmax, 64u), MK_ERR_BAD_HEADER);
        ext.mrope_delta = INT32_MAX;
        MK_ASSERT_STATUS(mk_mhsp_mm_ext_validate(&ext, n_pos, UINT32_MAX, 64u), MK_OK);

        /* Encode fails closed if envelope declares v3 without has_multimodal or unsupported v4 */
        page.has_multimodal = 0;
        page.envelope.version = MK_HYBRID_VERSION_V3;
        MK_ASSERT_STATUS(mk_mhsp_encode(&page, MK_RECURRENT_FP32, &bad_b, &bad_l), MK_ERR_BAD_HEADER);
        MK_ASSERT(bad_b == NULL && bad_l == 0u);
        page.envelope.version = 4u;
        MK_ASSERT_STATUS(mk_mhsp_encode(&page, MK_RECURRENT_FP32, &bad_b, &bad_l), MK_ERR_UNSUPPORTED_VERSION);
        MK_ASSERT(bad_b == NULL && bad_l == 0u);
        MK_ASSERT_STATUS(mk_mhsp_verify_media_digest(&page, media_dig), MK_ERR_SECURITY);

        /* CHSP v3 encode and CHSP v3 with enable_thinking=1 decode MUST fail closed with UNSUPPORTED_VERSION */
        {
            uint8_t *chsp_raw = NULL;
            size_t chsp_len = 0u;
            mk_chsp_page_t cp;
            mk_hybrid_envelope_t env_bad;
            MK_ASSERT_STATUS(mk_read_file_confined(g_conformance_dir, "positive/chsp_v1.chsp",
                                                   MK_MAX_PAGE_BYTES, &chsp_raw, &chsp_len), MK_OK);
            MK_ASSERT_STATUS(mk_chsp_decode(chsp_raw, chsp_len, &cp), MK_OK);
            cp.envelope.version = MK_HYBRID_VERSION_V3;
            MK_ASSERT_STATUS(mk_chsp_encode(&cp, MK_RECURRENT_FP32, &bad_b, &bad_l),
                             MK_ERR_UNSUPPORTED_VERSION);
            MK_ASSERT(bad_b == NULL && bad_l == 0u);
            cp.envelope.version = 4u;
            MK_ASSERT_STATUS(mk_chsp_encode(&cp, MK_RECURRENT_INT8_G32, &bad_b, &bad_l),
                             MK_ERR_UNSUPPORTED_VERSION);
            MK_ASSERT(bad_b == NULL && bad_l == 0u);
            mk_chsp_page_free(&cp);

            /* Mutate wire to CHSP version=3 + flags=ENABLE_THINKING: version check must take precedence */
            mk_write_u16_le(chsp_raw + 4u, MK_HYBRID_VERSION_V3);
            mk_write_u16_le(chsp_raw + 6u, MK_HYBRID_FLAG_ENABLE_THINKING);
            MK_ASSERT_STATUS(mk_hybrid_envelope_decode(chsp_raw, chsp_len, &env_bad),
                             MK_ERR_UNSUPPORTED_VERSION);
            MK_ASSERT_STATUS(mk_chsp_decode(chsp_raw, chsp_len, &cp),
                             MK_ERR_UNSUPPORTED_VERSION);
            mk_free(chsp_raw);
        }
    }
}

int main(int argc, char **argv) {
    const char *env_dir = getenv("MONGRELKV_CONFORMANCE_DIR");
    int i;
    if (env_dir != NULL && env_dir[0] != '\0') {
        g_conformance_dir = env_dir;
    }
    for (i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--conformance") == 0) {
            g_conformance_dir = argv[i + 1];
            ++i;
        }
    }

    printf("Running mongrelkv.h C11 unit, security, & conformance tests...\n");
    RUN_TEST(test_crypto_crc_sha_hmac_and_security);
    RUN_TEST(test_fp16_bf16_and_nan_inf_rejection);
    RUN_TEST(test_mkkv_v1_and_v2_roundtrip_and_signed_int4_nibbles);
    RUN_TEST(test_mhsp_v1_v2_and_subnormal_tail_quant);
    RUN_TEST(test_chsp_v1_v2_roundtrip_and_pure_nope);
    RUN_TEST(test_rope_rebasing_all_styles_and_guards);
    RUN_TEST(test_adversarial_negatives_fail_closed);
    RUN_TEST(test_confined_posix_loader);
    RUN_TEST(test_official_conformance_suite);
    RUN_TEST(test_hw_hash_slicing_crc32_and_direct_bf16_f16_dequant);
    RUN_TEST(test_mkkv_generic_global_scope8);
    RUN_TEST(test_mkkv_generic_mla_scope9);
    RUN_TEST(test_parallel_direct_buffer_encode_determinism_and_rounding);
    RUN_TEST(test_mkkv_byte_caps_and_env_overrides);
    RUN_TEST(test_zero_borrow_int4_swar_and_simd_parity);
    RUN_TEST(test_hadamard_fwht_v_mla_and_heavy_tail_snr);
    RUN_TEST(test_mhsp_v3_multimodal_roundtrip_and_negatives);

    printf("C11 tests: %d run, %d failed\n", g_tests_run, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}
