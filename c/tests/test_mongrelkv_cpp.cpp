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

    /* 4. Golden Manifest HMAC-SHA256 verification */
    CPP_ASSERT(mk_read_file_confined(conf_dir, "security/golden_manifest.json",
                                     1024 * 1024, &raw, &raw_len) == MK_OK);
    const char *golden_key = "mindfall-hmac-golden-key";
    CPP_ASSERT(mk_verify_manifest_json_hmac(
                   raw, raw_len, reinterpret_cast<const uint8_t *>(golden_key),
                   std::strlen(golden_key)) == MK_OK);
    CPP_ASSERT(mk_verify_manifest_json_hmac(
                   raw, raw_len, reinterpret_cast<const uint8_t *>("wrong-hmac-key"), 14) ==
               MK_ERR_HMAC_MISMATCH);
    mk_free(raw);

    /* 5. Adversarial negative fixtures fail closed */
    CPP_ASSERT(mk_read_file_confined(conf_dir, "negative/mkkv_nan_bf16.mkkv",
                                     MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
    CPP_ASSERT(mk_mkkv_parse(raw, raw_len, 1, &mp) == MK_ERR_NON_FINITE);
    mk_free(raw);

    CPP_ASSERT(mk_read_file_confined(conf_dir, "negative/chsp_f32_kv_rejected.chsp",
                                     MK_MAX_PAGE_BYTES, &raw, &raw_len) == MK_OK);
    CPP_ASSERT(mk_chsp_decode(raw, raw_len, &cp) == MK_ERR_BAD_QUANT);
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
    test_cpp_conformance_fixtures(conf_dir);
    std::printf("C++17 tests: %s (%d failed)\n", (g_failed == 0) ? "PASS" : "FAIL", g_failed);
    return (g_failed == 0) ? 0 : 1;
}
