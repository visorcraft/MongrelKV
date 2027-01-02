/*
 * test_mongrelkv_cpp.cpp — C++17 + ASan/UBSan test suite for mongrelkv.h
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#define MONGRELKV_IMPLEMENTATION
#include "../mongrelkv.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failed = 0;

#define CPP_ASSERT(cond) do {                                                \
    if (!(cond)) {                                                           \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed;                                                          \
        return;                                                              \
    }                                                                        \
} while (0)

void test_cpp_mkkv_v2_and_rope_and_hmac() {
    const uint16_t lids[4] = {5u, 11u, 17u, 23u};
    constexpr uint32_t n_tokens = 2u;
    constexpr uint16_t n_kv_heads = 2u;
    constexpr uint16_t head_dim = 512u;
    constexpr size_t n_el = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;

    std::vector<std::vector<float>> ks(4, std::vector<float>(n_el));
    std::vector<std::vector<float>> vs(4, std::vector<float>(n_el));
    mk_mkkv_layer_input_t inputs[4];
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < n_el; ++j) {
            ks[i][j] = std::sin(static_cast<float>(i * 31 + j) * 0.01f);
            vs[i][j] = std::cos(static_cast<float>(i * 17 + j) * 0.01f);
        }
        inputs[i].layer_id = lids[i];
        inputs[i].head_dim = head_dim;
        inputs[i].is_global = 1u;
        inputs[i].quant = (i == 3) ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_INT4_G32;
        inputs[i].k_f32 = ks[i].data();
        inputs[i].v_f32 = vs[i].data();
    }

    uint8_t *blob = nullptr;
    size_t blob_len = 0;
    CPP_ASSERT(mk_mkkv_encode_v2(MK_SCOPE_FA_5_11_17_23, n_tokens, n_kv_heads,
                                 inputs, 4, 1, &blob, &blob_len) == MK_OK);
    CPP_ASSERT(mk_detect_format(blob, blob_len) == MK_FORMAT_MKKV);

    mk_mkkv_page_t parsed{};
    CPP_ASSERT(mk_mkkv_parse(blob, blob_len, 1, &parsed) == MK_OK);
    CPP_ASSERT(parsed.version == MK_MKKV_VERSION_V2);
    CPP_ASSERT(parsed.is_mixed_v2 == 1u);

    std::vector<float> dk(n_el), dv(n_el);
    CPP_ASSERT(mk_mkkv_dequantize_layer(&parsed, 3, dk.data(), dv.data(), n_el) == MK_OK);

    mk_rope_params_t rp{};
    rp.style = MK_ROPE_PROPORTIONAL;
    rp.head_dim = 512;
    rp.rope_dim = 128;
    rp.rope_base = 1000000.0;
    rp.freq_scale = 1.0;

    std::vector<float> orig_dk = dk;
    CPP_ASSERT(mk_rope_rebase_keys_f32(dk.data(), n_tokens * n_kv_heads, 64, &rp) == MK_OK);
    CPP_ASSERT(mk_rope_rebase_keys_f32(dk.data(), n_tokens * n_kv_heads, -64, &rp) == MK_OK);
    for (size_t j = 0; j < n_el; ++j) {
        CPP_ASSERT(std::fabs(dk[j] - orig_dk[j]) < 1e-5f);
    }

    const uint8_t key[] = "cpp17-hmac-test-key";
    uint8_t mac[MK_SHA256_BYTES];
    char mac_hex[MK_SHA256_HEX_LEN + 1];
    CPP_ASSERT(mk_hmac_sha256(key, sizeof(key) - 1, blob, blob_len, mac) == MK_OK);
    mk_hex_encode(mac, MK_SHA256_BYTES, mac_hex);
    CPP_ASSERT(mk_hmac_sha256_verify_hex(key, sizeof(key) - 1, blob, blob_len, mac_hex) == MK_OK);

    mk_mkkv_page_free(&parsed);
    mk_free(blob);
}

void test_cpp_conformance_fixtures(const char *conf_dir) {
    uint8_t *raw = nullptr;
    size_t raw_len = 0;

    /* 1. Positive MKKV v2 mixed fixture */
    CPP_ASSERT(mk_read_file_confined(conf_dir, "positive/mkkv_v2_mixed_l23q8_restq4.mkkv",
                                     MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
    mk_mkkv_page_t mp{};
    CPP_ASSERT(mk_mkkv_parse(raw, raw_len, 1, &mp) == MK_OK);
    CPP_ASSERT(mp.version == MK_MKKV_VERSION_V2 && mp.n_layers == 4);
    mk_mkkv_page_free(&mp);
    mk_free(raw);

    /* 2. Positive MHSP v2 Int8Group32 fixture + byte-exact re-encode */
    CPP_ASSERT(mk_read_file_confined(conf_dir, "positive/mhsp_v2_int8_g32.mhsp",
                                     MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
    mk_mhsp_page_t hp{};
    CPP_ASSERT(mk_mhsp_decode(raw, raw_len, &hp) == MK_OK);
    uint8_t *re = nullptr;
    size_t re_len = 0;
    CPP_ASSERT(mk_mhsp_encode(&hp, hp.envelope.recurrent_quant, &re, &re_len) == MK_OK);
    CPP_ASSERT(re_len == raw_len && std::memcmp(re, raw, raw_len) == 0);
    mk_free(re);
    mk_mhsp_page_free(&hp);
    mk_free(raw);

    /* 2b. Positive MHSP v3 multimodal fixtures + byte-exact re-encode */
    {
        const char *v3_paths[3] = {
            "positive/mhsp_v3_mm_fp32.mhsp",
            "positive/mhsp_v3_mm_int8_g32.mhsp",
            "positive/mhsp_v3_mm_bf16.mhsp"
        };
        const uint8_t v3_seed[3] = { 0x44u, 0x45u, 0x46u };
        const uint16_t v3_sec[3][3] = {
            { 11u, 11u, 10u },
            { 11u, 11u, 10u },
            { 0u, 0u, 0u }
        };
        for (size_t i = 0; i < 3; ++i) {
            uint8_t exp_digest[MK_FINGERPRINT_BYTES];
            uint8_t bad_digest[MK_FINGERPRINT_BYTES];
            for (size_t b = 0; b < MK_FINGERPRINT_BYTES; ++b) {
                exp_digest[b] = static_cast<uint8_t>(v3_seed[i] + b);
                bad_digest[b] = exp_digest[b];
            }
            bad_digest[MK_FINGERPRINT_BYTES - 1] ^= 0x01u;

            CPP_ASSERT(mk_read_file_confined(conf_dir, v3_paths[i],
                                             MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
            mk_mhsp_page_t v3p{};
            CPP_ASSERT(mk_mhsp_decode(raw, raw_len, &v3p) == MK_OK);
            CPP_ASSERT(v3p.envelope.version == MK_HYBRID_VERSION_V3);
            CPP_ASSERT(v3p.envelope.header_bytes == MK_MHSP_V3_HEADER_BYTES);
            CPP_ASSERT(v3p.has_multimodal == 1);
            CPP_ASSERT(v3p.multimodal.mrope_sec[0] == v3_sec[i][0] &&
                       v3p.multimodal.mrope_sec[1] == v3_sec[i][1] &&
                       v3p.multimodal.mrope_sec[2] == v3_sec[i][2]);
            CPP_ASSERT(mk_mhsp_verify_media_digest(&v3p, exp_digest) == MK_OK);
            CPP_ASSERT(mk_mhsp_verify_media_digest(&v3p, bad_digest) == MK_ERR_DIGEST_MISMATCH);
            CPP_ASSERT(mk_mhsp_encode(&v3p, v3p.envelope.recurrent_quant, &re, &re_len) == MK_OK);
            CPP_ASSERT(re_len == raw_len && std::memcmp(re, raw, raw_len) == 0);
            mk_free(re);
            mk_mhsp_page_free(&v3p);
            mk_free(raw);
        }
        /* Negative MHSP v3 & CHSP v3 rejection */
        CPP_ASSERT(mk_read_file_confined(conf_dir, "negative/mhsp_v3_media_zero_digest.mhsp",
                                         MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
        mk_mhsp_page_t bad_v3{};
        CPP_ASSERT(mk_mhsp_decode(raw, raw_len, &bad_v3) == MK_ERR_BAD_HEADER);
        mk_free(raw);

        CPP_ASSERT(mk_read_file_confined(conf_dir, "negative/chsp_v3_rejected.chsp",
                                         MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
        mk_chsp_page_t bad_chsp{};
        CPP_ASSERT(mk_chsp_decode(raw, raw_len, &bad_chsp) == MK_ERR_UNSUPPORTED_VERSION);
        mk_free(raw);
    }

    /* 3. Positive CHSP v2 Int8Group32 fixture + byte-exact re-encode */
    CPP_ASSERT(mk_read_file_confined(conf_dir, "positive/chsp_v2_int8_g32.chsp",
                                     MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
    mk_chsp_page_t cp{};
    CPP_ASSERT(mk_chsp_decode(raw, raw_len, &cp) == MK_OK);
    CPP_ASSERT(cp.header.rope_dim == 0u);
    CPP_ASSERT(mk_chsp_encode(&cp, cp.envelope.recurrent_quant, &re, &re_len) == MK_OK);
    CPP_ASSERT(re_len == raw_len && std::memcmp(re, raw, raw_len) == 0);
    mk_free(re);
    mk_chsp_page_free(&cp);
    mk_free(raw);

    /* 4. Golden Manifest HMAC-SHA256 verification (compact + pretty + adversarial negatives) */
    CPP_ASSERT(mk_has_confined_posix_loader() == 1);
    CPP_ASSERT(mk_read_file_confined(conf_dir, "security/golden_manifest.json",
                                     MK_MAX_MANIFEST_BYTES, &raw, &raw_len) == MK_OK);
    const char *golden_key = "mindfall-hmac-golden-key";
    CPP_ASSERT(mk_verify_manifest_json_hmac(
                   raw, raw_len, reinterpret_cast<const uint8_t *>(golden_key),
                   std::strlen(golden_key)) == MK_OK);
    CPP_ASSERT(mk_verify_manifest_json_hmac(
                   raw, raw_len, reinterpret_cast<const uint8_t *>("wrong-hmac-key"), 14) ==
               MK_ERR_HMAC_MISMATCH);
    mk_free(raw);

    CPP_ASSERT(mk_read_file_confined(conf_dir, "security/golden_manifest_pretty.json",
                                     MK_MAX_MANIFEST_BYTES, &raw, &raw_len) == MK_OK);
    CPP_ASSERT(mk_verify_manifest_json_hmac(
                   raw, raw_len, reinterpret_cast<const uint8_t *>(golden_key),
                   std::strlen(golden_key)) == MK_OK);
    mk_free(raw);

    CPP_ASSERT(mk_read_file_confined(conf_dir, "security/unknown_field_manifest.json",
                                     MK_MAX_MANIFEST_BYTES, &raw, &raw_len) == MK_OK);
    CPP_ASSERT(mk_verify_manifest_json_hmac(
                   raw, raw_len, reinterpret_cast<const uint8_t *>(golden_key),
                   std::strlen(golden_key)) == MK_ERR_SECURITY);
    mk_free(raw);

    CPP_ASSERT(mk_read_file_confined(conf_dir, "security/duplicate_key_manifest.json",
                                     MK_MAX_MANIFEST_BYTES, &raw, &raw_len) == MK_OK);
    CPP_ASSERT(mk_verify_manifest_json_hmac(
                   raw, raw_len, reinterpret_cast<const uint8_t *>(golden_key),
                   std::strlen(golden_key)) == MK_ERR_SECURITY);
    mk_free(raw);

    /* 5. Prefix-cache isolation salt parity */
    const char *salt_pages[2] = {
        "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746",
        "0101010101010101010101010101010101010101010101010101010101010101"
    };
    char salt_out[MK_CACHE_SALT_BUF_LEN];
    CPP_ASSERT(mk_derive_cache_salt(
                   "tenant-alpha", 128u,
                   "e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b",
                   "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420",
                   salt_pages, 2u, salt_out) == MK_OK);
    CPP_ASSERT(std::strcmp(salt_out,
                           "mongrelkv:c4a4c0bd7c72bfb93c9de369c2dfae91d44f57a085fcec3b58ab686396794ed6") == 0);

    /* 6. Adversarial negative fixtures fail closed */
    CPP_ASSERT(mk_read_file_confined(conf_dir, "negative/mkkv_nan_bf16.mkkv",
                                     MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
    CPP_ASSERT(mk_mkkv_parse(raw, raw_len, 1, &mp) == MK_ERR_NON_FINITE);
    mk_free(raw);

    CPP_ASSERT(mk_read_file_confined(conf_dir, "negative/chsp_f32_kv_rejected.chsp",
                                     MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
    CPP_ASSERT(mk_chsp_decode(raw, raw_len, &cp) == MK_ERR_BAD_QUANT);
    mk_free(raw);
}

void test_cpp_generic_global_scope8() {
    const uint16_t lids60[10] = {5u, 11u, 17u, 23u, 29u, 35u, 41u, 47u, 53u, 59u};
    constexpr uint32_t n_tokens = 2u;
    constexpr uint16_t n_kv_heads = 4u;
    constexpr uint16_t head_dim = 512u;
    constexpr size_t n_el = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;

    std::vector<float> kbuf(n_el, 0.25f);
    std::vector<float> vbuf(n_el, -0.125f);
    mk_mkkv_layer_input_t inputs[10];
    for (size_t i = 0; i < 10; ++i) {
        inputs[i].layer_id = lids60[i];
        inputs[i].head_dim = head_dim;
        inputs[i].is_global = 1u;
        inputs[i].quant = (i == 9) ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_INT4_G32;
        inputs[i].k_f32 = kbuf.data();
        inputs[i].v_f32 = vbuf.data();
    }
    uint8_t *blob = nullptr;
    size_t blen = 0;
    CPP_ASSERT(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tokens, n_kv_heads,
                                 inputs, 10, 1, &blob, &blen) == MK_ERR_BAD_HEADER);
    CPP_ASSERT(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tokens, n_kv_heads,
                                 inputs, 10, 0, &blob, &blen) == MK_OK);
    mk_mkkv_page_t parsed{};
    CPP_ASSERT(mk_mkkv_parse(blob, blen, 1, &parsed) == MK_ERR_BAD_HEADER);
    CPP_ASSERT(mk_mkkv_parse(blob, blen, 0, &parsed) == MK_OK);
    CPP_ASSERT(parsed.scope == MK_SCOPE_GENERIC_GLOBAL && parsed.n_layers == 10 &&
               parsed.n_kv_heads == 4 && parsed.layers[9].layer_id == 59u);
    mk_mkkv_page_free(&parsed);
    mk_free(blob);
}

void test_cpp_generic_mla_scope9() {
    constexpr uint32_t n_tokens = 2u;
    constexpr uint16_t n_kv_heads = 1u;
    constexpr uint16_t head_dim = 576u;
    constexpr size_t n_layers = 4u;
    constexpr size_t n_el = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;

    std::vector<float> kbuf(n_el);
    for (size_t i = 0; i < n_el; ++i) {
        kbuf[i] = std::sin(static_cast<float>(i) * 0.02f);
    }
    mk_mkkv_layer_input_t inputs[n_layers];
    for (size_t i = 0; i < n_layers; ++i) {
        inputs[i].layer_id = static_cast<uint16_t>(i);
        inputs[i].head_dim = head_dim;
        inputs[i].is_global = 1u;
        inputs[i].quant = (i == 0) ? MK_MKKV_QUANT_BF16 : MK_MKKV_QUANT_INT8_G32;
        inputs[i].k_f32 = kbuf.data();
        inputs[i].v_f32 = nullptr;
    }
    uint8_t *blob = nullptr;
    size_t blen = 0;
    CPP_ASSERT(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_MLA, n_tokens, n_kv_heads,
                                 inputs, n_layers, 1, &blob, &blen) == MK_ERR_BAD_HEADER);
    CPP_ASSERT(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_MLA, n_tokens, n_kv_heads,
                                 inputs, n_layers, 0, &blob, &blen) == MK_OK);
    mk_mkkv_page_t parsed{};
    CPP_ASSERT(mk_mkkv_parse(blob, blen, 1, &parsed) == MK_ERR_BAD_HEADER);
    CPP_ASSERT(mk_mkkv_parse(blob, blen, 0, &parsed) == MK_OK);
    CPP_ASSERT(parsed.scope == MK_SCOPE_GENERIC_MLA && parsed.n_layers == n_layers &&
               parsed.n_kv_heads == 1u && parsed.layers[0].v_data_len == 0u);
    std::vector<float> dk(n_el);
    CPP_ASSERT(mk_mkkv_dequantize_layer(&parsed, 1, dk.data(), dk.data(), n_el) == MK_ERR_INVALID_ARG);
    CPP_ASSERT(mk_mkkv_dequantize_layer(&parsed, 1, dk.data(), nullptr, n_el) == MK_OK);
    for (size_t i = 0; i < n_el; ++i) {
        CPP_ASSERT(std::fabs(dk[i] - kbuf[i]) < 0.02f);
    }
    mk_mkkv_page_free(&parsed);
    mk_free(blob);
}

void test_cpp_parallel_direct_buffer_parity() {
    constexpr uint32_t n_tokens = 16u;
    constexpr uint16_t n_kv_heads = 2u;
    constexpr uint16_t head_dim = 128u;
    constexpr size_t n_layers = 8u;
    constexpr size_t n_el = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;

    std::vector<float> kbuf(n_el), vbuf(n_el);
    for (size_t i = 0; i < n_el; ++i) {
        kbuf[i] = std::sin(static_cast<float>(i) * 0.03f);
        vbuf[i] = std::cos(static_cast<float>(i) * 0.05f);
    }
    mk_mkkv_layer_input_t inputs[n_layers];
    for (size_t i = 0; i < n_layers; ++i) {
        inputs[i].layer_id = static_cast<uint16_t>(i);
        inputs[i].head_dim = head_dim;
        inputs[i].is_global = 1u;
        inputs[i].quant = (i == n_layers - 1) ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_INT4_G32;
        inputs[i].k_f32 = kbuf.data();
        inputs[i].v_f32 = vbuf.data();
    }
    uint8_t *b1 = nullptr, *b4 = nullptr;
    size_t l1 = 0, l4 = 0;
    uint8_t s1[32], s4[32];
    CPP_ASSERT(mk_mkkv_encode_v2_parallel(MK_SCOPE_GENERIC_GLOBAL, n_tokens, n_kv_heads,
                                          inputs, n_layers, 0, 1u, &b1, &l1) == MK_OK);
    CPP_ASSERT(mk_mkkv_encode_v2_parallel(MK_SCOPE_GENERIC_GLOBAL, n_tokens, n_kv_heads,
                                          inputs, n_layers, 0, 4u, &b4, &l4) == MK_OK);
    mk_sha256(b1, l1, s1);
    mk_sha256(b4, l4, s4);
    CPP_ASSERT(l1 == l4 && std::memcmp(s1, s4, 32) == 0 && std::memcmp(b1, b4, l1) == 0);
    mk_free(b1);
    mk_free(b4);
}

void test_cpp_zero_borrow_int4_swar_and_simd_parity() {
    const char *backend = mk_int4_active_backend();
    CPP_ASSERT(backend != nullptr);
    CPP_ASSERT(std::strcmp(backend, "avx-vnni") == 0 ||
               std::strcmp(backend, "avx2+f16c") == 0 ||
               std::strcmp(backend, "avx2") == 0 ||
               std::strcmp(backend, "swar") == 0);

    constexpr size_t n_groups = 16u; /* head_dim = 512 (Bolt E4B / Gemma 4 global) */
    constexpr size_t n_elems = n_groups * 32u;
    std::vector<uint8_t> k_data(n_groups * 16u);
    std::vector<uint8_t> k_scales(n_groups * 2u);
    std::vector<int8_t> q_i8(n_elems);
    std::vector<int8_t> q_evod(n_elems);
    std::vector<int32_t> q_gsum8(n_groups);
    std::vector<float> q_scales(n_groups);
    std::vector<int32_t> dots(n_groups);

    for (size_t i = 0; i < k_data.size(); ++i) {
        k_data[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    }
    for (size_t i = 0; i < n_elems; ++i) {
        q_i8[i] = static_cast<int8_t>(static_cast<int>((i * 29u) % 255u) - 127);
    }
    for (size_t g = 0; g < n_groups; ++g) {
        uint16_t s_bits = 0u;
        CPP_ASSERT(mk_f32_to_f16_finite(0.125f * static_cast<float>(g + 1u), &s_bits) == MK_OK);
        k_scales[g * 2u] = static_cast<uint8_t>(s_bits & 0xFFu);
        k_scales[g * 2u + 1u] = static_cast<uint8_t>(s_bits >> 8u);
        q_scales[g] = 0.0625f * static_cast<float>((g % 5u) + 1u);
    }

    /* Odd-tail SWAR dequant parity (n = 65) */
    std::vector<float> out_odd(65u);
    CPP_ASSERT(mk_int4_g32_dequantize_swar_f32(
                   k_data.data(), 3u * 16u, k_scales.data(), 3u * 2u, 65u,
                   out_odd.data(), out_odd.size()) == MK_OK);
    for (size_t i = 0; i < 65u; ++i) {
        uint8_t b = k_data[i / 2u];
        int q = ((i & 1u) == 0u)
            ? (static_cast<int>(b & 0x0Fu) - (((b & 0x08u) != 0u) ? 16 : 0))
            : (static_cast<int>(b >> 4u)   - (((b & 0x80u) != 0u) ? 16 : 0));
        uint16_t sb = static_cast<uint16_t>(
            static_cast<uint16_t>(k_scales[(i / 32u) * 2u]) |
            (static_cast<uint16_t>(k_scales[(i / 32u) * 2u + 1u]) << 8u));
        float ref = static_cast<float>(q) * mk_f16_to_f32(sb);
        CPP_ASSERT(std::memcmp(&out_odd[i], &ref, sizeof(float)) == 0);
    }

    /* Exact integer and FP32 dot parity */
    float score = 0.0f;
    CPP_ASSERT(mk_int4_g32_prepare_q_i8(
                   q_i8.data(), q_i8.size(), q_evod.data(), q_evod.size(),
                   q_gsum8.data(), q_gsum8.size()) == MK_OK);
    CPP_ASSERT(mk_int4_g32_dot_i8_groups(
                   k_data.data(), k_data.size(), q_evod.data(), q_evod.size(),
                   q_gsum8.data(), q_gsum8.size(), n_groups, dots.data(), dots.size()) == MK_OK);
    CPP_ASSERT(mk_int4_g32_dot_f32(
                   k_data.data(), k_data.size(), k_scales.data(), k_scales.size(),
                   q_evod.data(), q_evod.size(), q_gsum8.data(), q_gsum8.size(),
                   q_scales.data(), q_scales.size(), n_groups, &score) == MK_OK);
    float ref_score = 0.0f;
    for (size_t g = 0; g < n_groups; ++g) {
        int32_t ref_dot = 0;
        for (size_t i = 0; i < 16u; ++i) {
            uint8_t b = k_data[g * 16u + i];
            int lo = static_cast<int>(b & 0x0Fu) - (((b & 0x08u) != 0u) ? 16 : 0);
            int hi = static_cast<int>(b >> 4u)   - (((b & 0x80u) != 0u) ? 16 : 0);
            ref_dot += lo * static_cast<int32_t>(q_i8[g * 32u + i * 2u]);
            ref_dot += hi * static_cast<int32_t>(q_i8[g * 32u + i * 2u + 1u]);
        }
        CPP_ASSERT(dots[g] == ref_dot);
        uint16_t sb = static_cast<uint16_t>(
            static_cast<uint16_t>(k_scales[g * 2u]) |
            (static_cast<uint16_t>(k_scales[g * 2u + 1u]) << 8u));
        ref_score += static_cast<float>(ref_dot) * (mk_f16_to_f32(sb) * q_scales[g]);
    }
    CPP_ASSERT(std::memcmp(&score, &ref_score, sizeof(float)) == 0);
}

void test_cpp_hadamard_fwht_v_and_mla(const char *conf_dir) {
    uint8_t *raw = nullptr;
    size_t raw_len = 0;

    /* Positive FWHT conformance fixtures */
    CPP_ASSERT(mk_read_file_confined(conf_dir, "positive/mkkv_v2_fa_k8_v4_fwht.mkkv",
                                     MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
    mk_mkkv_page_t mp{};
    CPP_ASSERT(mk_mkkv_parse(raw, raw_len, 1, &mp) == MK_OK);
    CPP_ASSERT(mp.layers[0].quant == MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT);
    CPP_ASSERT(mp.layers[3].quant == MK_MKKV_QUANT_INT8_G32);
    mk_mkkv_page_free(&mp);
    mk_free(raw);

    CPP_ASSERT(mk_read_file_confined(conf_dir, "positive/mkkv_v2_mla_d576_int4_fwht_b512.mkkv",
                                     MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
    CPP_ASSERT(mk_mkkv_parse(raw, raw_len, 0, &mp) == MK_OK);
    CPP_ASSERT(mp.scope == MK_SCOPE_GENERIC_MLA);
    CPP_ASSERT(mp.layers[0].quant == MK_MKKV_QUANT_MLA_INT4_G32_FWHT_B512);
    std::vector<float> dk(static_cast<size_t>(mp.n_tokens) * mp.n_kv_heads * mp.layers[0].head_dim);
    CPP_ASSERT(mk_mkkv_dequantize_layer(&mp, 0, dk.data(), nullptr, dk.size()) == MK_OK);
    mk_mkkv_page_free(&mp);
    mk_free(raw);

    /* Negative FWHT non-power-of-2 head_dim fails closed even with strict_bolt_geometry=0 */
    CPP_ASSERT(mk_read_file_confined(conf_dir, "negative/mkkv_v2_fwht_non_pow2_hd.mkkv",
                                     MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
    CPP_ASSERT(mk_mkkv_parse(raw, raw_len, 0, &mp) == MK_ERR_BAD_HEADER);
    mk_free(raw);
}

}  // namespace

int main(int argc, char **argv) {
    const char *conf_dir = "../conformance";
    if (const char *env = std::getenv("MONGRELKV_CONFORMANCE_DIR"); env != nullptr && env[0] != '\0') {
        conf_dir = env;
    }
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--conformance") == 0) {
            conf_dir = argv[i + 1];
            ++i;
        }
    }
    std::printf("Running mongrelkv.h C++17 tests...\n");
    test_cpp_mkkv_v2_and_rope_and_hmac();
    test_cpp_generic_global_scope8();
    test_cpp_generic_mla_scope9();
    test_cpp_parallel_direct_buffer_parity();
    test_cpp_zero_borrow_int4_swar_and_simd_parity();
    test_cpp_hadamard_fwht_v_and_mla(conf_dir);
    test_cpp_conformance_fixtures(conf_dir);
    std::printf("C++17 tests: %s (%d failed)\n", (g_failed == 0) ? "PASS" : "FAIL", g_failed);
    return (g_failed == 0) ? 0 : 1;
}
