/*
 * test_mongrelkv_cuda.cu — CUDA parity and fail-closed verification for
 * mongrelkv_cuda.cuh (zero-borrow SWAR FP32/FP16 dequant + __dp4a dot).
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#include "../mongrelkv_cuda.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
        std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n",                        \
                     __FILE__, __LINE__, cudaGetErrorString(_e));            \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

__global__ void k_test_cuda_helpers(
    const uint4 *data_u4, const __half *scales,
    const int32_t *q_ev, const int32_t *q_od, const int32_t *q_gsum8,
    float4 *out_f32, int *ok_f32,
    uint4 *out_f16, int *ok_f16,
    int32_t *out_dots, int n_groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    uint4 raw = data_u4[g];
    float4 f4[8];
    int s32 = mk_cuda_int4_swar_dequant_group_f32_u4(raw, scales[g], f4);
    ok_f32[g] = s32;
    if (s32) {
        for (int i = 0; i < 8; ++i) out_f32[g * 8 + i] = f4[i];
    }
    uint4 h8[4];
    int s16 = mk_cuda_int4_swar_dequant_group_f16_u4(raw, scales[g], h8);
    ok_f16[g] = s16;
    if (s16) {
        for (int i = 0; i < 4; ++i) out_f16[g * 4 + i] = h8[i];
    }
    out_dots[g] = mk_cuda_int4_g32_dot_dp4a_u4(raw, q_ev + g * 4, q_od + g * 4, q_gsum8[g]);
}

int main() {
    /* 1024 valid groups + 3 fail-closed edge groups:
     *   1024: scale = 0x7BFF (65504.0), q includes -8 -> FP32 OK, FP16 FAIL-CLOSED
     *   1025: scale = 0x7C00 (+Inf)                   -> FP32 FAIL-CLOSED, FP16 FAIL-CLOSED
     *   1026: scale = 0x7E00 (NaN)                    -> FP32 FAIL-CLOSED, FP16 FAIL-CLOSED */
    const int n_valid = 1024;
    const int n_groups = n_valid + 3;
    std::vector<uint8_t> h_data((size_t)n_groups * 16u);
    std::vector<uint16_t> h_scale_bits((size_t)n_groups);
    std::vector<int8_t> h_q((size_t)n_groups * 32u);
    std::vector<int32_t> h_qev((size_t)n_groups * 4u), h_qod((size_t)n_groups * 4u), h_gsum8((size_t)n_groups);

    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < h_data.size(); ++i) {
        rng = rng * 1664525u + 1013904223u;
        h_data[i] = (uint8_t)(rng >> 24u);
    }
    /* Group 0..15 cover all 256 byte patterns exhaustively. */
    for (size_t i = 0; i < 256u; ++i) {
        h_data[i] = (uint8_t)i;
    }
    for (int g = 0; g < n_groups; ++g) {
        if (g < n_valid) {
            __half sh = __float2half((g % 2 == 0 ? 1.0f : -1.0f) * (0.05f + 0.01f * (g % 17)));
            uint16_t sb = 0u;
            std::memcpy(&sb, &sh, sizeof(sb));
            if (g == 0) sb = 0x0001u; /* smallest positive subnormal */
            if (g == 1) sb = 0x8000u; /* -0.0 */
            if (g == 2) sb = 0x6FFFu; /* 8188.0: max safe FP16 scale for q=-8 */
            h_scale_bits[g] = sb;
        }
        int32_t s = 0;
        for (int j = 0; j < 4; ++j) {
            uint32_t ev = 0u, od = 0u;
            for (int b = 0; b < 4; ++b) {
                rng = rng * 1664525u + 1013904223u;
                int8_t qe = (int8_t)((int)(rng >> 24u) - 128);
                rng = rng * 1664525u + 1013904223u;
                int8_t qo = (int8_t)((int)(rng >> 24u) - 128);
                h_q[(size_t)g * 32u + (size_t)j * 8u + (size_t)b * 2u] = qe;
                h_q[(size_t)g * 32u + (size_t)j * 8u + (size_t)b * 2u + 1u] = qo;
                s += (int32_t)qe + (int32_t)qo;
                ev |= ((uint32_t)(uint8_t)qe) << (b * 8);
                od |= ((uint32_t)(uint8_t)qo) << (b * 8);
            }
            h_qev[(size_t)g * 4u + (size_t)j] = (int32_t)ev;
            h_qod[(size_t)g * 4u + (size_t)j] = (int32_t)od;
        }
        h_gsum8[g] = s * 8;
    }
    /* Edge fail-closed groups */
    std::memset(h_data.data() + (size_t)n_valid * 16u, 0x88, 16u); /* q = -8 */
    h_scale_bits[n_valid + 0] = 0x7BFFu; /* 65504.0 -> FP16 overflow */
    h_scale_bits[n_valid + 1] = 0x7C00u; /* +Inf */
    h_scale_bits[n_valid + 2] = 0x7E00u; /* NaN */

    uint4 *d_data = nullptr, *d_f16 = nullptr;
    __half *d_scales = nullptr;
    int32_t *d_qev = nullptr, *d_qod = nullptr, *d_gsum8 = nullptr, *d_dots = nullptr;
    float4 *d_f32 = nullptr;
    int *d_ok32 = nullptr, *d_ok16 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_data, h_data.size()));
    CUDA_CHECK(cudaMalloc(&d_scales, h_scale_bits.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_qev, h_qev.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_qod, h_qod.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_gsum8, h_gsum8.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_f32, (size_t)n_groups * 32u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f16, (size_t)n_groups * 32u * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_ok32, (size_t)n_groups * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ok16, (size_t)n_groups * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_dots, (size_t)n_groups * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_data, h_data.data(), h_data.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales, h_scale_bits.data(), h_scale_bits.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qev, h_qev.data(), h_qev.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qod, h_qod.data(), h_qod.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gsum8, h_gsum8.data(), h_gsum8.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    k_test_cuda_helpers<<<(n_groups + 127) / 128, 128>>>(
        d_data, d_scales, d_qev, d_qod, d_gsum8,
        d_f32, d_ok32, d_f16, d_ok16, d_dots, n_groups);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> o_f32((size_t)n_groups * 32u);
    std::vector<__half> o_f16((size_t)n_groups * 32u);
    std::vector<int> o_ok32((size_t)n_groups), o_ok16((size_t)n_groups);
    std::vector<int32_t> o_dots((size_t)n_groups);

    CUDA_CHECK(cudaMemcpy(o_f32.data(), d_f32, o_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_f16.data(), d_f16, o_f16.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_ok32.data(), d_ok32, o_ok32.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_ok16.data(), d_ok16, o_ok16.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_dots.data(), d_dots, o_dots.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int fails = 0;
    for (int g = 0; g < n_valid; ++g) {
        if (o_ok32[g] != 1 || o_ok16[g] != 1) { ++fails; break; }
        __half_raw hr;
        hr.x = h_scale_bits[g];
        __half sh(hr);
        float sc = __half2float(sh);
        int32_t rdot = 0;
        for (int i = 0; i < 16; ++i) {
            uint8_t b = h_data[(size_t)g * 16u + (size_t)i];
            int lo = (int)(b & 0xFu) - ((b & 0x8u) ? 16 : 0);
            int hi = (int)(b >> 4u)  - ((b & 0x80u) ? 16 : 0);
            float e0 = (float)lo * sc, e1 = (float)hi * sc;
            if (std::memcmp(&o_f32[(size_t)g * 32u + (size_t)2 * i], &e0, 4u) != 0 ||
                std::memcmp(&o_f32[(size_t)g * 32u + (size_t)2 * i + 1u], &e1, 4u) != 0) {
                ++fails;
            }
            __half h0 = __float2half(e0), h1 = __float2half(e1);
            if (std::memcmp(&o_f16[(size_t)g * 32u + (size_t)2 * i], &h0, 2u) != 0 ||
                std::memcmp(&o_f16[(size_t)g * 32u + (size_t)2 * i + 1u], &h1, 2u) != 0) {
                ++fails;
            }
            rdot += lo * (int32_t)h_q[(size_t)g * 32u + (size_t)2 * i] +
                    hi * (int32_t)h_q[(size_t)g * 32u + (size_t)2 * i + 1u];
        }
        if (o_dots[g] != rdot) ++fails;
    }
    /* Verify fail-closed edge cases */
    if (o_ok32[n_valid + 0] != 1 || o_ok16[n_valid + 0] != 0) ++fails;
    if (o_ok32[n_valid + 1] != 0 || o_ok16[n_valid + 1] != 0) ++fails;
    if (o_ok32[n_valid + 2] != 0 || o_ok16[n_valid + 2] != 0) ++fails;

    cudaFree(d_data); cudaFree(d_scales); cudaFree(d_qev); cudaFree(d_qod);
    cudaFree(d_gsum8); cudaFree(d_f32); cudaFree(d_f16);
    cudaFree(d_ok32); cudaFree(d_ok16); cudaFree(d_dots);

    std::printf("CUDA mongrelkv_cuda.cuh tests: %s (%d failures)\n",
                (fails == 0) ? "PASS" : "FAIL", fails);
    return (fails == 0) ? 0 : 1;
}
