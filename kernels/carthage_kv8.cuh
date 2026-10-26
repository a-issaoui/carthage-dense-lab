// KV8 scale groups (kernels/carthage_kv8.cu writes them, every KV8 reader uses them): one fp16 scale per KV8_GROUP
// consecutive STORED elements of a cache row (the KV1-permuted order), so a row of D values has D / KV8_GROUP scales,
// scale (row r, stored index j) at [r * (D / KV8_GROUP) + j / KV8_GROUP]. 32 = one lane-group of the writer and one
// 32-byte slice of every reader's row access (DT1 score quarter, DT1 V group, decode lane, PA2 tile word).
#pragma once
constexpr int KV8_GROUP = 32;
// DT1R (carthage_decode_tiled.cu): the most decode rows one multi-row DT1 launch serves (scratch / tickets per row)
constexpr int DT1R_MAX_ROWS = 16;

#ifdef __CUDACC__  // engine_internal.h includes this header from host-only translation units too
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

// The KV8 writer's row helpers, shared by kernels/carthage_kv8.cu and the fused q/k/v + cache-writer GEMV
// (kernels/carthage_qlinear.cu, TRW1).
namespace {

__device__ __forceinline__ int kv1_col(int d, int D) { return (d & 31) * (D >> 5) + (d >> 5); }

// quantises one row (D <= 256, D % 32 == 0) held by one warp: lane l holds dims l + 32 i (i < n = D / 32), i.e. the
// stored elements n l .. n l + n - 1 of the KV1 row, so stored group g = j / KV8_GROUP is lanes g LPG .. g LPG + LPG - 1
// (LPG = KV8_GROUP / n): per group s = fp16(absmax / 127), code = clamp(rint(x / s), -127, 127). At D = 128 lane l's
// codes are the contiguous bytes 4 l .. 4 l + 3 of the row: one 32-bit store.
__device__ __forceinline__ void quant_vals_warp(const float (&x)[8], int D, int8_t* row, __half* scale_out) {
    const int lane = threadIdx.x & 31, n = D >> 5;
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        if (i < n) m = fmaxf(m, fabsf(x[i]));
    const int lpg = KV8_GROUP / n;  // lanes per scale group
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        if (o < lpg) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const __half sh = __float2half(m / 127.f);
    const float s = __half2float(sh);
    int c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        if (i < n) c[i] = s > 0.f ? max(-127, min(127, __float2int_rn(x[i] / s))) : 0;
    if (n == 4) {
        reinterpret_cast<uint32_t*>(row)[lane] = (uint32_t)(c[0] & 255) | (uint32_t)(c[1] & 255) << 8 |
                                                 (uint32_t)(c[2] & 255) << 16 | (uint32_t)(c[3] & 255) << 24;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < n) row[kv1_col(lane + 32 * i, D)] = (int8_t)c[i];
    }
    if (lane % lpg == 0) scale_out[lane / lpg] = sh;
}

}  // namespace
#endif  // __CUDACC__
