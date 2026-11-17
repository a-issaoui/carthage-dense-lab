// Float weight rows read by a kernel as fp16 or as fp32 (N5 P5, the .cbin feature f32_norms): the RMSNorm gain, the
// router rows, the shared-expert gate row and the RoPE tables. Each kernel is one template over the row's type, so the
// reduction and the launch are shared and only the element expression below differs.
//   fp16: the expressions the kernels always had (the shipped families' instructions do not change).
//   fp32: one fp32 product (__fmul_rn: never contracted into an FMA, so the extension build and the native build give
//         the same bits), rounded once to fp16 where the result is fp16. For a row whose values fp16 holds exactly the
//         two agree bit for bit: the product of two 11-bit significands is exact in fp32
//         (tests/test_q35_f32_weights.py).
#pragma once
#include <cuda_fp16.h>

// RMSNorm: the normalised value times the gain
__device__ __forceinline__ __half wrow_gain(__half a, __half w) { return __hmul(a, w); }
__device__ __forceinline__ __half wrow_gain(__half a, float w) { return __float2half(__fmul_rn(__half2float(a), w)); }

// RoPE: x * cos (or rot * sin), rounded to fp16
__device__ __forceinline__ __half wrow_rot(__half x, __half t) { return __float2half(__half2float(x) * __half2float(t)); }
__device__ __forceinline__ __half wrow_rot(__half x, float t) { return __float2half(__fmul_rn(__half2float(x), t)); }

// router logits / gate: s + x * r in fp32, in the caller's fixed order
__device__ __forceinline__ float wrow_acc(float s, __half x, __half r) { return s + __half2float(x) * __half2float(r); }
__device__ __forceinline__ float wrow_acc(float s, __half x, float r) { return __fadd_rn(s, __fmul_rn(__half2float(x), r)); }

// One warp's dot product of an activation row with a weight row: each lane takes a fixed strided slice of H (coalesced)
// and a fixed shuffle tree combines them, so the result never depends on the number of rows in the pass. Every lane
// returns the warp's sum (the router logits, the DeltaNet gates).
template <typename W>
__device__ __forceinline__ float wrow_dot_warp(const __half* x, const W* r, int H, int lane) {
    float s = 0.f;
    for (int i = lane; i < H; i += 32) s = wrow_acc(s, x[i], r[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}
