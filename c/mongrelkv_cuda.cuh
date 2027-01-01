/*
 * mongrelkv_cuda.cuh — Optional single-header CUDA device helpers for
 * MongrelKV MKKV v1/v2 int4_g32 zero-borrow SWAR (`w ^ 0x88888888u`)
 * fail-closed dequantization (FP32 / FP16) and __dp4a attention dot products.
 *
 * Repository: https://github.com/VisorCraft/MongrelKV
 * SPDX-License-Identifier: MIT OR Apache-2.0
 *
 * Zero wire-format change: operates directly on canonical MKKV int4_g32
 * two's-complement [-8, 7] packed nibbles. The underlying integer XOR-0x88888888
 * bijection and BitVec 32 zero-borrow DP4A identity are machine-checked in
 * proofs/lean4/MongrelKV/{Int4Bijection,ZeroBorrowDP4A}.lean; FP32/FP16 device
 * conversion parity and fail-closed overflow checks are verified in
 * c/tests/test_mongrelkv_cuda.cu.
 */

#ifndef MONGRELKV_CUDA_CUH_INCLUDED
#define MONGRELKV_CUDA_CUH_INCLUDED

#if defined(__CUDACC__)

#include <cuda_fp16.h>
#include <stdint.h>
#include <string.h>

static_assert(sizeof(uint4) == 16, "MongrelKV CUDA helpers require 16-byte uint4");
static_assert(sizeof(float4) == 16, "MongrelKV CUDA helpers require 16-byte float4");
static_assert(sizeof(__half2) == 4, "MongrelKV CUDA helpers require 4-byte __half2");

__device__ __forceinline__ int mk_cuda_half_is_non_finite(__half h) {
    const uint16_t bits = __half_as_ushort(h);
    return (bits & 0x7C00u) == 0x7C00u;
}

/*
 * Fail-closed dequantization of one 32-element canonical MKKV int4_g32 group
 * (16 packed bytes = uint4) to 32 FP32 values (8 x float4) using branchless
 * zero-borrow SWAR (w ^ 0x88888888u) and IEEE-754 FP32 magic-bias conversion
 * (0x4B000000u | u - 8388616.0f).
 *
 * Returns 1 on success, or 0 (fail-closed without writing out_f4) if scale is
 * non-finite (NaN or +/-Inf). When scale is finite binary16 (|scale| <= 65504),
 * |q * scale| <= 524032 is guaranteed finite in binary32.
 */
__device__ __forceinline__ int mk_cuda_int4_swar_dequant_group_f32_u4(
    uint4 raw, __half scale, float4 out_f4[8]) {
    if (mk_cuda_half_is_non_finite(scale)) {
        return 0;
    }
    const float s = __half2float(scale);
    const uint32_t words[4] = {
        raw.x ^ 0x88888888u,
        raw.y ^ 0x88888888u,
        raw.z ^ 0x88888888u,
        raw.w ^ 0x88888888u
    };
    const uint32_t magic_f32 = 0x4B000000u;
    const float bias_f32 = 8388616.0f; /* 2^23 + 8 */
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t u = words[k];
        const float q0 = __uint_as_float(magic_f32 | (u & 0xFu))          - bias_f32;
        const float q1 = __uint_as_float(magic_f32 | ((u >> 4u) & 0xFu))  - bias_f32;
        const float q2 = __uint_as_float(magic_f32 | ((u >> 8u) & 0xFu))  - bias_f32;
        const float q3 = __uint_as_float(magic_f32 | ((u >> 12u) & 0xFu)) - bias_f32;
        const float q4 = __uint_as_float(magic_f32 | ((u >> 16u) & 0xFu)) - bias_f32;
        const float q5 = __uint_as_float(magic_f32 | ((u >> 20u) & 0xFu)) - bias_f32;
        const float q6 = __uint_as_float(magic_f32 | ((u >> 24u) & 0xFu)) - bias_f32;
        const float q7 = __uint_as_float(magic_f32 | (u >> 28u))          - bias_f32;
        out_f4[2 * k]     = make_float4(q0 * s, q1 * s, q2 * s, q3 * s);
        out_f4[2 * k + 1] = make_float4(q4 * s, q5 * s, q6 * s, q7 * s);
    }
    return 1;
}

__device__ __forceinline__ __half2 mk_cuda_unpack_u4_pair_to_h2(
    uint32_t u_shifted, __half2 bias_h2, __half2 s2) {
    /* Place low nibble in bits [3:0] and high nibble in bits [19:16] of half2(1024, 1024). */
    const uint32_t hbits =
        0x64006400u | (u_shifted & 0x0000000Fu) | ((u_shifted & 0x000000F0u) << 12u);
    __half2 raw_h2;
    memcpy(&raw_h2, &hbits, sizeof(raw_h2));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    return __hmul2(__hsub2(raw_h2, bias_h2), s2);
#else
    const float2 r = __half22float2(raw_h2);
    const float2 b = __half22float2(bias_h2);
    const float2 s = __half22float2(s2);
    return __floats2half2_rn((r.x - b.x) * s.x, (r.y - b.y) * s.y);
#endif
}

__device__ __forceinline__ int mk_cuda_half2_u32_has_non_finite(uint32_t packed_h2) {
    return ((packed_h2 & 0x7C00u) == 0x7C00u) ||
           (((packed_h2 >> 16u) & 0x7C00u) == 0x7C00u);
}

/*
 * Fail-closed dequantization of one 32-element canonical MKKV int4_g32 group
 * (16 packed bytes = uint4) to 32 FP16 values (4 x uint4, 8 halfs each) using
 * branchless zero-borrow SWAR (w ^ 0x88888888u) and packed half2 magic-bias
 * arithmetic.
 *
 * Returns 1 on success, or 0 (fail-closed without writing out_h8) if scale is
 * non-finite OR if any element overflows FP16 (e.g. |scale| > 8188 with q = -8).
 */
__device__ __forceinline__ int mk_cuda_int4_swar_dequant_group_f16_u4(
    uint4 raw, __half scale, uint4 out_h8[4]) {
    if (mk_cuda_half_is_non_finite(scale)) {
        return 0;
    }
    const __half2 s2 = __half2half2(scale);
    const __half2 bias_h2 = __floats2half2_rn(1032.0f, 1032.0f);
    const uint32_t words[4] = {
        raw.x ^ 0x88888888u,
        raw.y ^ 0x88888888u,
        raw.z ^ 0x88888888u,
        raw.w ^ 0x88888888u
    };
    uint4 tmp[4];
    int has_nf = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t u = words[k];
        const __half2 p0 = mk_cuda_unpack_u4_pair_to_h2(u,        bias_h2, s2);
        const __half2 p1 = mk_cuda_unpack_u4_pair_to_h2(u >> 8u,  bias_h2, s2);
        const __half2 p2 = mk_cuda_unpack_u4_pair_to_h2(u >> 16u, bias_h2, s2);
        const __half2 p3 = mk_cuda_unpack_u4_pair_to_h2(u >> 24u, bias_h2, s2);
        uint4 pack;
        memcpy(&pack.x, &p0, sizeof(pack.x));
        memcpy(&pack.y, &p1, sizeof(pack.y));
        memcpy(&pack.z, &p2, sizeof(pack.z));
        memcpy(&pack.w, &p3, sizeof(pack.w));
        has_nf |= mk_cuda_half2_u32_has_non_finite(pack.x) |
                  mk_cuda_half2_u32_has_non_finite(pack.y) |
                  mk_cuda_half2_u32_has_non_finite(pack.z) |
                  mk_cuda_half2_u32_has_non_finite(pack.w);
        tmp[k] = pack;
    }
    if (has_nf != 0) {
        return 0;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        out_h8[k] = tmp[k];
    }
    return 1;
}

__device__ __forceinline__ int32_t mk_cuda_u8_to_i32(uint32_t b) {
    return (b < 128u) ? (int32_t)b : ((int32_t)b - 256);
}

__device__ __forceinline__ int32_t mk_cuda_dp4a_s8x4(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const uint32_t ua = (uint32_t)a;
    const uint32_t ub = (uint32_t)b;
    const int32_t p0 = mk_cuda_u8_to_i32(ua & 0xFFu)          * mk_cuda_u8_to_i32(ub & 0xFFu);
    const int32_t p1 = mk_cuda_u8_to_i32((ua >> 8u) & 0xFFu)  * mk_cuda_u8_to_i32((ub >> 8u) & 0xFFu);
    const int32_t p2 = mk_cuda_u8_to_i32((ua >> 16u) & 0xFFu) * mk_cuda_u8_to_i32((ub >> 16u) & 0xFFu);
    const int32_t p3 = mk_cuda_u8_to_i32(ua >> 24u)           * mk_cuda_u8_to_i32(ub >> 24u);
    const uint32_t acc_u = (uint32_t)c + (uint32_t)(p0 + p1 + p2 + p3);
    int32_t acc = 0;
    memcpy(&acc, &acc_u, sizeof(acc));
    return acc;
#endif
}

/*
 * Zero-borrow exact signed integer dot product for one 32-element canonical MKKV
 * int4_g32 group against an even/odd-deinterleaved INT8 query (matching
 * mk_int4_g32_prepare_q_i8):
 *   q_ev_s8x4[0..3] = 16 even query bytes packed as 4 x int32_t (LE)
 *   q_od_s8x4[0..3] = 16 odd  query bytes packed as 4 x int32_t (LE)
 *   q_gsum8         = 8 * sum_{j=0..31} q_i8[j]
 *
 * Precondition: q_ev_s8x4, q_od_s8x4, and q_gsum8 are produced consistently from
 * the same 32-element int8_t query vector (q_gsum8 == 8 * sum q_i8[j]).
 * Computes sum_{j=0..31} (k_q4[j] + 8) * q_i8[j] - q_gsum8 == sum k_q4[j] * q_i8[j]
 * with exact 0 integer error (proved in ZeroBorrowDP4A.lean).
 */
__device__ __forceinline__ int32_t mk_cuda_int4_g32_dot_dp4a_u4(
    uint4 raw,
    const int32_t q_ev_s8x4[4],
    const int32_t q_od_s8x4[4],
    int32_t q_gsum8) {
    const uint32_t u0 = raw.x ^ 0x88888888u;
    const uint32_t u1 = raw.y ^ 0x88888888u;
    const uint32_t u2 = raw.z ^ 0x88888888u;
    const uint32_t u3 = raw.w ^ 0x88888888u;
    int32_t acc = 0;
    acc = mk_cuda_dp4a_s8x4((int32_t)(u0 & 0x0F0F0F0Fu),         q_ev_s8x4[0], acc);
    acc = mk_cuda_dp4a_s8x4((int32_t)((u0 >> 4u) & 0x0F0F0F0Fu), q_od_s8x4[0], acc);
    acc = mk_cuda_dp4a_s8x4((int32_t)(u1 & 0x0F0F0F0Fu),         q_ev_s8x4[1], acc);
    acc = mk_cuda_dp4a_s8x4((int32_t)((u1 >> 4u) & 0x0F0F0F0Fu), q_od_s8x4[1], acc);
    acc = mk_cuda_dp4a_s8x4((int32_t)(u2 & 0x0F0F0F0Fu),         q_ev_s8x4[2], acc);
    acc = mk_cuda_dp4a_s8x4((int32_t)((u2 >> 4u) & 0x0F0F0F0Fu), q_od_s8x4[2], acc);
    acc = mk_cuda_dp4a_s8x4((int32_t)(u3 & 0x0F0F0F0Fu),         q_ev_s8x4[3], acc);
    acc = mk_cuda_dp4a_s8x4((int32_t)((u3 >> 4u) & 0x0F0F0F0Fu), q_od_s8x4[3], acc);
    const uint32_t res_u = (uint32_t)acc - (uint32_t)q_gsum8;
    int32_t res = 0;
    memcpy(&res, &res_u, sizeof(res));
    return res;
}

#endif /* __CUDACC__ */

#endif /* MONGRELKV_CUDA_CUH_INCLUDED */
