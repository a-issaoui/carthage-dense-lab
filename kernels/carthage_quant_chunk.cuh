// U06d (results/step5/PREREG_U06D.md, 2026-10-18): the warp-per-chunk activation quantiser for kernels OUTSIDE
// kernels/carthage_qlinear.cu (the attention epilogue U06d-1, the interleaved norm + quantise U06d-5).
//
// quantize_chunk_vals_x is a VERBATIM copy of quantize_chunk_vals (kernels/carthage_qlinear.cu, F2a: itself a copy of
// quantize_chunk_warp with the values passed in registers). A copy, not a shared header, for F2a's reason: moving the
// original changes the SASS of certified kernels. A different name so the two template definitions never meet under
// one ODR name. quantize_chunks_vals_ilv<ROT, J> is the same per-chunk code over J chunks at once: every chunk runs
// exactly quantize_chunk_vals' operations in their order (no a * b + c pattern exists for the compiler to contract
// differently: Hadamard p + q / p - q, * 0.125, fabsf / fmaxf, 127 / amax (IEEE div), * inv then rn-convert, integer
// sums), the J chains are only issued side by side. Identity to the original is TESTED (native/test_u06d_ref.cu),
// not assumed from the shared text (B12).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#ifndef QCHUNK
#define QCHUNK 64  // asum granularity (kernels/carthage_qlinear.cu)
#endif

template <bool ROT>
__device__ __forceinline__ void quantize_chunk_vals_x(float v0, float v1, int32_t* __restrict__ a, float* __restrict__ xs,
                                                      int32_t* __restrict__ asum, int K, int row, int c, int lane) {
    const int nchunks = K / QCHUNK;
    if (ROT) {
        {   // h = 1: the pair (2 lane, 2 lane + 1) lives in this lane: v[i] = p + q, v[i + 1] = p - q
            const float p = v0, q = v1;
            v0 = p + q;
            v1 = p - q;
        }
#pragma unroll
        for (int h = 2; h < QCHUNK; h <<= 1) {
            const float o0 = __shfl_xor_sync(0xffffffff, v0, h >> 1), o1 = __shfl_xor_sync(0xffffffff, v1, h >> 1);
            if (((lane << 1) & h) == 0) { v0 = v0 + o0; v1 = v1 + o1; }  // i has no bit h: v[i] = v[i] + v[i + h]
            else { v0 = o0 - v0; v1 = o1 - v1; }                            // i has bit h: v[i] = v[i - h] - v[i]
        }
        v0 *= 0.125f;  // 1/sqrt(64)
        v1 *= 0.125f;
    }
    float amax = fmaxf(1e-8f, fmaxf(fabsf(v0), fabsf(v1)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    const float inv = 127.f / amax;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv))), q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int8_t* ar = reinterpret_cast<int8_t*>(a + (size_t)row * (K / 4)) + c * QCHUNK + 2 * lane;
    ar[0] = (int8_t)q0;
    ar[1] = (int8_t)q1;
    int sm = q0 + q1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, o);
    if (lane == 0) {
        xs[(size_t)row * nchunks + c] = amax / 127.f;
        asum[(size_t)row * nchunks + c] = sm;
    }
}

// U06d-5: J chunks c[j] of one row, chunk j's two values per lane in v0[j], v1[j]; ok[j] (WARP-UNIFORM: c depends on
// the warp only) false = no such chunk - its lanes still take part in every shuffle (full mask), nothing is stored.
// Per chunk: the statements of quantize_chunk_vals_x, stage by stage, with the j loop innermost.
template <bool ROT, int J>
__device__ __forceinline__ void quantize_chunks_vals_ilv(float (&v0)[J], float (&v1)[J], const int (&c)[J],
                                                         const bool (&ok)[J], int32_t* __restrict__ a,
                                                         float* __restrict__ xs, int32_t* __restrict__ asum, int K,
                                                         int row, int lane) {
    const int nchunks = K / QCHUNK;
    if (ROT) {
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const float p = v0[j], q = v1[j];
            v0[j] = p + q;
            v1[j] = p - q;
        }
#pragma unroll
        for (int h = 2; h < QCHUNK; h <<= 1) {
            float o0[J], o1[J];
#pragma unroll
            for (int j = 0; j < J; ++j) {
                o0[j] = __shfl_xor_sync(0xffffffff, v0[j], h >> 1);
                o1[j] = __shfl_xor_sync(0xffffffff, v1[j], h >> 1);
            }
#pragma unroll
            for (int j = 0; j < J; ++j) {
                if (((lane << 1) & h) == 0) { v0[j] = v0[j] + o0[j]; v1[j] = v1[j] + o1[j]; }
                else { v0[j] = o0[j] - v0[j]; v1[j] = o1[j] - v1[j]; }
            }
        }
#pragma unroll
        for (int j = 0; j < J; ++j) {
            v0[j] *= 0.125f;  // 1/sqrt(64)
            v1[j] *= 0.125f;
        }
    }
    float amax[J];
#pragma unroll
    for (int j = 0; j < J; ++j) amax[j] = fmaxf(1e-8f, fmaxf(fabsf(v0[j]), fabsf(v1[j])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int j = 0; j < J; ++j) amax[j] = fmaxf(amax[j], __shfl_xor_sync(0xffffffff, amax[j], o));
    int sm[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const float inv = 127.f / amax[j];
        const int q0 = max(-127, min(127, __float2int_rn(v0[j] * inv))), q1 = max(-127, min(127, __float2int_rn(v1[j] * inv)));
        if (ok[j]) {
            int8_t* ar = reinterpret_cast<int8_t*>(a + (size_t)row * (K / 4)) + c[j] * QCHUNK + 2 * lane;
            ar[0] = (int8_t)q0;
            ar[1] = (int8_t)q1;
        }
        sm[j] = q0 + q1;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int j = 0; j < J; ++j) sm[j] += __shfl_xor_sync(0xffffffff, sm[j], o);
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < J; ++j)
            if (ok[j]) {
                xs[(size_t)row * nchunks + c[j]] = amax[j] / 127.f;
                asum[(size_t)row * nchunks + c[j]] = sm[j];
            }
    }
}
