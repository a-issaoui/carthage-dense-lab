// Group-quantized DP4A linear layers for SM 7.5 (GTX 1650, no tensor cores).
//
// Weights:     w[k, n] = scale[g, n] * q[k, n] + offset[g, n],   g = k / group
//              q is unsigned (W4: 0..15, W8: 0..255 stored as int8 with offset folded in), packed along K.
//              This single form covers symmetric RTN, GPTQ and AWQ checkpoints.
// Activations: dynamic INT8 with one scale per 64-wide chunk c of each row (outliers only coarsen their own chunk):
//   x[m, k] ~= xs[m, c] * a[m, k],   asum[m, c] = sum of a over chunk c.
//
//   y[m, n] = sum_c xs[m,c] * ( scale[g(c),n] * sum_{k in c} a[m,k] q[k,n] + offset[g(c),n] * asum[m,c] )
//
// W4 packing: one uint32 holds 8 consecutive k in nibble order (k0,k4,k1,k5,k2,k6,k3,k7) so that
//   (w & 0x0F0F0F0F) = bytes (k0,k1,k2,k3) and ((w >> 4) & 0x0F0F0F0F) = bytes (k4,k5,k6,k7).
// Layout: qweight [K/8, N] (W4) or [K/4, N] (W8), scales/offsets [K/group, N] fp16.
#include <cstring>
#include <cstdlib>
#include <float.h>
#include <limits.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdexcept>
#include <mutex>
#include <set>
#include <string>
#include <map>
#include <tuple>
#include <fstream>
#include <sstream>
#include <dlfcn.h>
#include <atomic>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <vector>
#include <functional>
#include "../native/json.h"  // G191 step 2b: the GEMV tuning cache
#include "../native/gemv_tune.h"

#include "carthage_gemv_body.cuh"  // QCHUNK, GEMV_KS, the weight-word helpers, qgemv2_body (N5 H8)
#include "carthage_kv8.cuh"  // TRW1: the KV8 writer row helpers
#include "carthage_carveout.cuh"  // CS2: decode kernels prefer the shared carveout
#include "carthage_quant_chunk.cuh"  // the fused GEMV tails issue their chunks as NQ_ILV does (resnorm_tail_quant)

// the active device's SM count, cached per CUDA device (G192: never the first device's for the whole process)
static int checked_device_sms() {
    static std::mutex mu;
    static std::map<int, int> per_dev;
    int device = 0, sms = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) throw std::runtime_error(std::string("query CUDA device: ") + cudaGetErrorString(e));
    std::lock_guard<std::mutex> g(mu);
    if (const auto it = per_dev.find(device); it != per_dev.end()) return it->second;
    e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (e != cudaSuccess || sms < 1)
        throw std::runtime_error(std::string("query CUDA SM count: ") + cudaGetErrorString(e));
    return per_dev[device] = sms;
}

// ---------------------------------------------------------------------------
// Activation quantization: x [M, K] fp16 -> a [M, K/4] int32 (4 x int8), xs [M, K/64] fp32, asum [M, K/64]
// One thread per 64-wide chunk: chunk max -> scale -> quantize, pack, sum.
// ROT: the chunk is first multiplied by the orthonormal 64x64 Hadamard matrix (6 butterfly stages in registers, fp32)
// — for weights quantized as W R (scripts/gptq_dense.py --hadamard): (x R)(W R)^T = x W^T with fewer outliers.
// ---------------------------------------------------------------------------
template <bool ROT>
__global__ void quantize_per_token_kernel(const __half* __restrict__ x, int32_t* __restrict__ a,
                                          float* __restrict__ xs, int32_t* __restrict__ asum, int K) {
    const int row = blockIdx.x;
    const __half* xr = x + (size_t)row * K;
    const int nchunks = K / QCHUNK;
    int8_t* ar = reinterpret_cast<int8_t*>(a + (size_t)row * (K / 4));
    for (int c = threadIdx.x; c < nchunks; c += blockDim.x) {
        float v[QCHUNK];
#pragma unroll
        for (int i = 0; i < QCHUNK; ++i) v[i] = __half2float(xr[c * QCHUNK + i]);
        if (ROT) {
#pragma unroll
            for (int h = 1; h < QCHUNK; h <<= 1)
#pragma unroll
                for (int i = 0; i < QCHUNK; ++i)
                    if (!(i & h)) { const float p = v[i], q = v[i + h]; v[i] = p + q; v[i + h] = p - q; }
#pragma unroll
            for (int i = 0; i < QCHUNK; ++i) v[i] *= 0.125f;  // 1/sqrt(64)
        }
        float amax = 1e-8f;
#pragma unroll
        for (int i = 0; i < QCHUNK; ++i) amax = fmaxf(amax, fabsf(v[i]));
        const float inv = 127.f / amax;
        xs[(size_t)row * nchunks + c] = amax / 127.f;
        int s = 0;
#pragma unroll
        for (int i = 0; i < QCHUNK; ++i) {
            int k = c * QCHUNK + i;
            int q = __float2int_rn(v[i] * inv);
            q = max(-127, min(127, q));
            ar[k] = (int8_t)q;
            s += q;
        }
        asum[(size_t)row * nchunks + c] = s;
    }
}

// Warp-per-chunk variant (step 5.2b, results/step5/LEDGER_5.2a.md): the per-row kernel above runs a decode row
// (M = 1) on ONE block with only K / 64 busy threads, each streaming 64 values serially - latency-bound on one SM.
// Here one warp owns one 64-value chunk, two values per lane (coalesced 128-byte loads), and chunks spread over
// many blocks. Bit-identical to quantize_per_token_kernel: every element sees the same float operations in the same
// order (the Hadamard butterfly p + q / p - q per stage via shuffles; IEEE + is commutative), amax by fmaxf is exact
// in any order, and the int8 sum is an exact integer sum.
template <bool ROT>
__device__ __forceinline__ void quantize_chunk_warp(const __half* __restrict__ x, int32_t* __restrict__ a,
                                                    float* __restrict__ xs, int32_t* __restrict__ asum, int K, int row,
                                                    int c, int lane) {
    const int nchunks = K / QCHUNK;
    const __half2 h2 = reinterpret_cast<const __half2*>(x + (size_t)row * K + c * QCHUNK)[lane];
    float v0 = __low2float(h2), v1 = __high2float(h2);  // elements i = 2 lane, 2 lane + 1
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

// F2a (2026-10-11): quantize_chunk_warp's code with the chunk's two values per lane passed in registers (floats of
// fp16 values, elements 2 lane and 2 lane + 1) instead of loaded. A COPY, not a refactor: sharing one body changed
// the SASS of certified kernels (quantize_warp_kernel<true>), so the original is left verbatim.
template <bool ROT>
__device__ __forceinline__ void quantize_chunk_vals(float v0, float v1, int32_t* __restrict__ a, float* __restrict__ xs,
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

template <bool ROT>
__global__ void quantize_warp_kernel(const __half* __restrict__ x, int32_t* __restrict__ a, float* __restrict__ xs,
                                     int32_t* __restrict__ asum, int K) {
    const int c = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (c >= K / QCHUNK) return;
    quantize_chunk_warp<ROT>(x, a, xs, asum, K, blockIdx.y, c, threadIdx.x & 31);
}

// Step 5.2b-2 prototype: RMSNorm + activation quantisation in ONE launch (one block of 256 threads per row). Phase 1
// is rms_norm_kernel verbatim (same strided sum, warp shuffle, 8-way partial sum, same fp16 expression) and still
// writes h (MoE / other consumers read it); after the block barrier, phase 2 is quantize_chunk_warp over the chunks,
// the same device code as the standalone quantiser. Bit-identity of h, a, xs, asum to the two-kernel path is a TESTED
// claim (native/test_gemv_ref.cu fused_vs_unfused), not a consequence of the shared source: the compiler may contract
// shared code differently per kernel (B12).
template <bool ROT>
__global__ void rms_norm_quant_kernel(const __half* __restrict__ x, const __half* __restrict__ w, __half* __restrict__ y,
                                      int32_t* __restrict__ a, float* __restrict__ xs, int32_t* __restrict__ asum, int K,
                                      float eps) {
    const int row = blockIdx.x;
    const __half* xr = x + (size_t)row * K;
    __half* yr = y + (size_t)row * K;
    float s = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) {
        const float v = __half2float(xr[k]);
        s += v * v;  // contraction-proof without intrinsics (B12): v is an fp16 value, so v*v (<= 22 significant
                     // bits, >= 2^-48) is exact in fp32 and FFMA == FMUL + FADD here
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    __shared__ __align__(16) float part[8];  // 16B: the vectorized LDS.128 must not over-read a neighbour (racecheck)
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float r = rsqrtf(tot / (float)K + eps);
    for (int k = threadIdx.x; k < K; k += 256)
        yr[k] = __hmul(__float2half(__half2float(xr[k]) * r), w[k]);
    __syncthreads();  // h of this row is complete and visible to the block (global writes, same block)
    for (int c = threadIdx.x >> 5; c < K / QCHUNK; c += 8)
        quantize_chunk_warp<ROT>(y, a, xs, asum, K, row, c, threadIdx.x & 31);
}

// F2b (step 5.2c, 2026-10-11): the residual add x += r that precedes the norm (add_kernel: one fp16 rounding of
// float(x) + float(r) per element) done in the first loop by the thread that then uses the element; x is written back
// (the residual stream). Otherwise rms_norm_quant_kernel's code, copied (not shared: see quantize_chunk_vals).
template <bool ROT>
__global__ void add_rms_norm_quant_kernel(__half* __restrict__ x, const __half* __restrict__ rs,
                                          const __half* __restrict__ w, __half* __restrict__ y,
                                          int32_t* __restrict__ a, float* __restrict__ xs,
                                          int32_t* __restrict__ asum, int K, float eps) {
    const int row = blockIdx.x;
    __half* xr = x + (size_t)row * K;
    const __half* rr = rs + (size_t)row * K;
    __half* yr = y + (size_t)row * K;
    float s = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) {
        xr[k] = __float2half(__half2float(xr[k]) + __half2float(rr[k]));
        const float v = __half2float(xr[k]);
        s += v * v;  // contraction-proof without intrinsics (B12): v is an fp16 value, so v*v (<= 22 significant
                     // bits, >= 2^-48) is exact in fp32 and FFMA == FMUL + FADD here
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    __shared__ __align__(16) float part[8];  // 16B: the vectorized LDS.128 must not over-read a neighbour (racecheck)
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float r = rsqrtf(tot / (float)K + eps);
    for (int k = threadIdx.x; k < K; k += 256)
        yr[k] = __hmul(__float2half(__half2float(xr[k]) * r), w[k]);
    __syncthreads();  // h of this row is complete and visible to the block (global writes, same block)
    for (int c = threadIdx.x >> 5; c < K / QCHUNK; c += 8)
        quantize_chunk_warp<ROT>(y, a, xs, asum, K, row, c, threadIdx.x & 31);
}

// F2a (2026-10-11): F.silu(g) * u (silu_mul_kernel's expression, native/ops.cu) + the activation quantiser in one
// launch: the warp owning a 64-value chunk computes its two values per lane, writes them to m (as silu_mul does) and
// quantises them from registers - the quantiser sees the same fp16 values it would load. Same grid as quantize_warp.
template <bool ROT>
__global__ void silu_mul_quant_kernel(const __half* __restrict__ g, const __half* __restrict__ u, __half* __restrict__ m,
                                      int32_t* __restrict__ a, float* __restrict__ xs, int32_t* __restrict__ asum,
                                      int K) {
    const int c = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (c >= K / QCHUNK) return;
    const int row = blockIdx.y, lane = threadIdx.x & 31;
    float v[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const size_t i = (size_t)row * K + c * QCHUNK + 2 * lane + j;
        const float x = __half2float(g[i]);
        const __half s = __float2half(x / (1.0f + expf(-x)));
        const __half o = __float2half(__half2float(s) * __half2float(u[i]));
        m[i] = o;
        v[j] = __half2float(o);
    }
    quantize_chunk_vals<ROT>(v[0], v[1], a, xs, asum, K, row, c, lane);
}

// NQ1 (2026-10-15): add_rms_norm_quant_kernel's arithmetic with its latency chain shortened. Each thread keeps its
// NPT residual values (k = tid + 256 i, the same elements in the same order) in registers instead of re-reading x,
// loads w before the reduction, and hands h to the quantiser through shared memory instead of a global write + re-read
// after the barrier. The quantiser is quantize_chunk_vals (F2a, tested identical to quantize_chunk_warp) on the same
// fp16 values. Same outputs x, y, a, xs, asum byte for byte (native/test_nq1_ref.cu). Contract as the certified kernel:
// x, rs, w and y do not overlap (w is loaded before x is written back - Codex NQ1 r1 #1), M >= 1.
template <bool ROT, int NPT>
__global__ void __launch_bounds__(256) add_rms_norm_quant_reg_kernel(__half* __restrict__ x, const __half* __restrict__ rs,
                                                                     const __half* __restrict__ w, __half* __restrict__ y,
                                                                     int32_t* __restrict__ a, float* __restrict__ xs,
                                                                     int32_t* __restrict__ asum, int K, float eps) {
    const int row = blockIdx.x;
    __half* xr = x + (size_t)row * K;
    const __half* rr = rs + (size_t)row * K;
    __half* yr = y + (size_t)row * K;
    __shared__ __half sy[NPT * 256];
    __half xv[NPT], wv[NPT];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int k = threadIdx.x + 256 * i;
        if (k < K) {
            xv[i] = __float2half(__half2float(xr[k]) + __half2float(rr[k]));
            wv[i] = w[k];
        }
    }
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int k = threadIdx.x + 256 * i;
        if (k < K) {
            xr[k] = xv[i];
            const float v = __half2float(xv[i]);
            s += v * v;  // as add_rms_norm_quant_kernel (exact in fp32, contraction-proof)
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    __shared__ __align__(16) float part[8];  // 16B: the vectorized LDS.128 must not over-read a neighbour (racecheck)
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float r = rsqrtf(tot / (float)K + eps);
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int k = threadIdx.x + 256 * i;
        if (k < K) {
            const __half h = __hmul(__float2half(__half2float(xv[i]) * r), wv[i]);
            yr[k] = h;
            sy[k] = h;
        }
    }
    __syncthreads();
    for (int c = threadIdx.x >> 5; c < K / QCHUNK; c += 8) {
        const int lane = threadIdx.x & 31;
        const __half2 h2 = reinterpret_cast<const __half2*>(sy + c * QCHUNK)[lane];
        quantize_chunk_vals<ROT>(__low2float(h2), __high2float(h2), a, xs, asum, K, row, c, lane);
    }
}

bool launch_add_rms_norm_quant_nq1(__half* x, const __half* r, const __half* w, __half* y, int32_t* a, float* xs,
                                   int32_t* asum, int M, int K, float eps, bool rot, cudaStream_t st) {
    if (K % QCHUNK || K > 4096) return false;
#define NQ(N) { if (rot) add_rms_norm_quant_reg_kernel<true, N><<<M, 256, 0, st>>>(x, r, w, y, a, xs, asum, K, eps); \
                else add_rms_norm_quant_reg_kernel<false, N><<<M, 256, 0, st>>>(x, r, w, y, a, xs, asum, K, eps); return true; }
    if (K <= 1024) NQ(4)
    if (K <= 2048) NQ(8)
    NQ(16)
#undef NQ
}

void launch_rms_norm_quant(const __half* x, const __half* w, __half* y, int32_t* a, float* xs, int32_t* asum, int M,
                           int K, float eps, bool rot, cudaStream_t st) {
    if (rot) rms_norm_quant_kernel<true><<<M, 256, 0, st>>>(x, w, y, a, xs, asum, K, eps);
    else rms_norm_quant_kernel<false><<<M, 256, 0, st>>>(x, w, y, a, xs, asum, K, eps);
}

void launch_add_rms_norm_quant(__half* x, const __half* r, const __half* w, __half* y, int32_t* a, float* xs,
                               int32_t* asum, int M, int K, float eps, bool rot, cudaStream_t st) {
    if (rot) add_rms_norm_quant_kernel<true><<<M, 256, 0, st>>>(x, r, w, y, a, xs, asum, K, eps);
    else add_rms_norm_quant_kernel<false><<<M, 256, 0, st>>>(x, r, w, y, a, xs, asum, K, eps);
}

void launch_silu_mul_quant(const __half* g, const __half* u, __half* m, int32_t* a, float* xs, int32_t* asum, int M,
                           int K, bool rot, cudaStream_t st) {
    const int nchunks = K / QCHUNK, wpb = 4;  // launch_quantize_per_token_rot's grid
    const dim3 grid((nchunks + wpb - 1) / wpb, M);
    if (rot) silu_mul_quant_kernel<true><<<grid, 32 * wpb, 0, st>>>(g, u, m, a, xs, asum, K);
    else silu_mul_quant_kernel<false><<<grid, 32 * wpb, 0, st>>>(g, u, m, a, xs, asum, K);
}

// ---------------------------------------------------------------------------
// Decode / verify GEMV, M <= GEMV_MAXM rows. Block = 32 columns x KS k-slices (split-K over groups), shared reduce.
// ---------------------------------------------------------------------------
#define GEMV_MAXM 16
int gemv_max_rows() { return GEMV_MAXM; }  // FOUND_ISSUES E3: capi_dense's reuse rule reads the kernel's own limit

template <int BITS, int MM>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K, int group) {
    constexpr int K_PER_WORD = (BITS == 4) ? 8 : 4;
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int ty = threadIdx.y;
    const int ngroups = K / group, words_per_group = group / K_PER_WORD, chunks_per_group = group / QCHUNK;
    const int kwords = K / 4, nchunks = K / QCHUNK;
    float acc[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) acc[m] = 0.f;

    if (col < N) {
        for (int g = ty; g < ngroups; g += GEMV_KS) {
            const float s = __half2float(scales[(size_t)g * N + col]);
            const float off = qweight_offset<BITS>(offsets, (size_t)g * N + col, s);
            constexpr int WPC = QCHUNK / K_PER_WORD;  // weight words per 64-k chunk (8 at W4, 16 at W8)
            for (int c = 0; c < chunks_per_group; ++c) {
                const int w0 = g * words_per_group + c * WPC;
                const int ch = g * chunks_per_group + c;
                // all of the chunk's weight words first (more loads in flight), unpacked once for every row
                int32_t wq[16];
#pragma unroll
                for (int j = 0; j < WPC; ++j) {
                    const uint32_t w = qw[(size_t)(w0 + j) * N + col];
                    if (BITS == 4) w4_unpack(w, wq[2 * j], wq[2 * j + 1]);
                    else wq[j] = (int32_t)w;
                }
#pragma unroll
                for (int m = 0; m < MM; ++m) {
                    if (MM == 1 || m < M) {
                        // the row's 64 activations of this chunk as four 16-byte loads (4 int8 per int32)
                        const int4* ap = reinterpret_cast<const int4*>(a + (size_t)m * kwords + (size_t)ch * 16);
                        const int4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
                        const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                                a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
                        int isum = 0;  // exact integer: the order of these products does not change the result
#pragma unroll
                        for (int j = 0; j < 16; ++j) isum = __dp4a(av[j], wq[j], isum);
                        // contraction pinned (B12 policy; the same form as qgemv2_kernel)
                        acc[m] = __fmaf_rn(xs[(size_t)m * nchunks + ch],
                                           __fmaf_rn(s, (float)isum, __fmul_rn(off, (float)asum[(size_t)m * nchunks + ch])), acc[m]);
                    }
                }
            }
        }
    }

    __shared__ float red[GEMV_KS][MM][32];
#pragma unroll
    for (int m = 0; m < MM; ++m) red[ty][m][threadIdx.x] = acc[m];
    __syncthreads();
    if (ty == 0 && col < N) {
        for (int m = 0; m < M; ++m) {
            float v = 0.f;
#pragma unroll
            for (int t = 0; t < GEMV_KS; ++t) v += red[t][m][threadIdx.x];
            if (bias) v += __half2float(bias[col]);
            y[(size_t)m * N + col] = __float2half(v);
        }
    }
}

template <int BITS, int MM, int NC, bool FULL = false>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K, int group) {
    qgemv2_body<BITS, MM, NC, FULL>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group, blockIdx.x);
}

// N5 G202: the clamped partial band (rows past M compute on the last real row, never stored): a distinct symbol, so every
// existing GEMV keeps its name and SASS; byte-identical to qgemv2_kernel<BITS, MM, NC> for the real rows
template <int BITS, int MM, int NC>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_clamp_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K, int group) {
    qgemv2_body<BITS, MM, NC, false, GEMV_KS, 0, Packed<BITS>, true>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group,
                                                                   blockIdx.x);
}

// G164: qgemv2_kernel<BITS, 1, 1> with the PF loop; a distinct symbol, so every existing GEMV keeps its name and SASS
template <int BITS, int PFD>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_pf_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int N, int K, int group) {
    qgemv2_body<BITS, 1, 1, false, GEMV_KS, PFD>(a, xs, asum, qw, scales, offsets, bias, y, 1, N, K, group, blockIdx.x);
}

// G191 (G188): the one-row NC = 1 GEMV at KS k-slices per block (KS < GEMV_KS: fewer warps per block, so more blocks per SM
// and the PF kernel can hold a grid the GEMV_KS PF kernel needs two waves for). Distinct symbols: every GEMV_KS kernel keeps
// its name and SASS. KS is the order of the cross-slice sum (reassociation tier), so it comes only from the committed
// kernel table (gemv_table_ks), never from a timing at load.
template <int BITS, int KS>
__global__ void __launch_bounds__(32 * KS) qgemv2_ks_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int N, int K, int group) {
    qgemv2_body<BITS, 1, 1, false, KS>(a, xs, asum, qw, scales, offsets, bias, y, 1, N, K, group, blockIdx.x);
}
template <int BITS, int PFD, int KS>
__global__ void __launch_bounds__(32 * KS) qgemv2_pf_ks_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int N, int K, int group) {
    qgemv2_body<BITS, 1, 1, false, KS, PFD>(a, xs, asum, qw, scales, offsets, bias, y, 1, N, K, group, blockIdx.x);
}

// G164 (PF v2): the prefetching one-row NC = 1 GEMV at depth d (d steps of loads in flight ahead of the one in use)
// costs registers (ptxas: W4 80 / 102 / 128, W8 99 / 128 / 168 at d 1 / 2 / 3), so a depth is taken only where it costs this grid no
// residency: the blocks each SM must hold for one wave, ceil(grid / SMs), fit as many PF blocks as the plain kernel
// would keep (both from cudaOccupancyMaxActiveBlocksPerMultiprocessor on this device: no register count is assumed;
// a failed query never selects PF). CARTHAGE_GEMV_PF = the depth (default 1: queue 42a measured the 0.5B at 0.984 /
// 0.996 / 1.016 at depths 1 / 2 / 3, N5 G164; 0 = the plain kernel); CARTHAGE_GEMV_PF_FORCE=1 (tests only) skips the
// residency rule. Each (bits, grid) decision is
// printed once (N5 E69: the selection was unobservable).
static int gemv_pf_env() {
    static const int d = [] {
        const char* e = std::getenv("CARTHAGE_GEMV_PF");
        if (!e || !*e) return 1;
        if (!strcmp(e, "0") || !strcmp(e, "1") || !strcmp(e, "2") || !strcmp(e, "3")) return e[0] - '0';
        fprintf(stderr, "carthage: CARTHAGE_GEMV_PF must be 0-3 (the prefetch depth), got \"%s\": the plain GEMV runs\n", e);
        return 0;
    }();
    return d;
}
template <typename KER>
static int gemv_blocks_per_sm(KER k, int ks = GEMV_KS) {
    int n = 0;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, 32 * ks, 0) == cudaSuccess ? n : 0;
}
template <int BITS>
static int gemv_pf_depth(int grid, int sms) {
    const int want = gemv_pf_env();
    if (!want) return 0;
    static const bool force = [] { const char* e = std::getenv("CARTHAGE_GEMV_PF_FORCE"); return e && !strcmp(e, "1"); }();
    struct Occ { int plain, pf[3]; };  // occupancies per CUDA device (G192: not the first device's)
    static std::mutex omu;
    static std::map<int, Occ> per_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    Occ o;
    {
        std::lock_guard<std::mutex> g(omu);
        auto it = per_dev.find(dev);
        if (it == per_dev.end())
            it = per_dev.emplace(dev, Occ{gemv_blocks_per_sm(qgemv2_kernel<BITS, 1, 1>),
                                          {gemv_blocks_per_sm(qgemv2_pf_kernel<BITS, 1>),
                                           gemv_blocks_per_sm(qgemv2_pf_kernel<BITS, 2>),
                                           gemv_blocks_per_sm(qgemv2_pf_kernel<BITS, 3>)}}).first;
        o = it->second;
    }
    const int plain = o.plain, *pf = o.pf;
    const int need = (grid + sms - 1) / sms, have = pf[want - 1];
    // A20: PF unless it runs the grid in more waves than the plain kernel (one wave: PF must fit the grid, the rule
    // before A20; several: the 3B's o / down at NC 1, 64 blocks at 3 vs 4 per SM, two waves either way: PF -6.1%)
    const auto waves = [&](int b) { return (grid + b * sms - 1) / (b * sms); };
    const int d = force || (plain > 0 && have > 0 && waves(have) <= waves(plain)) ? want : 0;
    static std::mutex mu;
    static std::set<std::pair<int, int>> seen;
    {
        std::lock_guard<std::mutex> g(mu);
        if (seen.insert({grid, sms}).second)
            fprintf(stderr, "carthage: GEMV PF W%d grid %d: depth %d %s (blocks per SM: needed %d, plain %d, PF %d%s)\n", BITS,
                    grid, want, d ? "taken" : "declined", need, plain, have, force ? ", forced" : "");
    }
    return d;
}

// G191: gemv_pf_depth's rule for the KS-slice one-row kernels (their own occupancies; the same env and force switches)
// the active CUDA device's (compute capability, SM count), cached per device (Codex G191 r2 #1: never the first device's)
struct KtuneDev { int cc, sms; std::string name; };
static bool ktune_device(int& cc, int& sms, std::string* name = nullptr) {
    static std::mutex mu;
    static std::map<int, KtuneDev> per_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    std::lock_guard<std::mutex> g(mu);
    auto it = per_dev.find(dev);
    if (it == per_dev.end()) {
        cudaDeviceProp pr{};
        if (cudaGetDeviceProperties(&pr, dev) != cudaSuccess) return false;
        it = per_dev.emplace(dev, KtuneDev{pr.major * 10 + pr.minor, pr.multiProcessorCount, pr.name}).first;
    }
    cc = it->second.cc;
    sms = it->second.sms;
    if (name) *name = it->second.name;
    return true;
}

template <int BITS, int KS>
static int gemv_pf_depth_ks(int grid) {
    const int want = gemv_pf_env();
    if (!want) return 0;
    static const bool force = [] { const char* e = std::getenv("CARTHAGE_GEMV_PF_FORCE"); return e && !strcmp(e, "1"); }();
    struct Occ { int plain, pf[3]; };
    static std::mutex mu;
    static std::map<int, Occ> per_dev;  // occupancies per CUDA device (Codex G191 #2: not the first device's)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    Occ o;
    {
        std::lock_guard<std::mutex> g(mu);
        auto it = per_dev.find(dev);
        if (it == per_dev.end())
            it = per_dev.emplace(dev, Occ{gemv_blocks_per_sm(qgemv2_ks_kernel<BITS, KS>, KS),
                                          {gemv_blocks_per_sm(qgemv2_pf_ks_kernel<BITS, 1, KS>, KS),
                                           gemv_blocks_per_sm(qgemv2_pf_ks_kernel<BITS, 2, KS>, KS),
                                           gemv_blocks_per_sm(qgemv2_pf_ks_kernel<BITS, 3, KS>, KS)}}).first;
        o = it->second;
    }
    int cc = 0, sms = 0;
    if (!ktune_device(cc, sms)) return 0;
    const int have = o.pf[want - 1];
    const auto waves = [&](int b) { return (grid + b * sms - 1) / (b * sms); };
    return force || (o.plain > 0 && have > 0 && waves(have) <= waves(o.plain)) ? want : 0;
}

// CARTHAGE_KTUNE_FORCE_KS: "4" / "8" = every eligible launch; "4@bits:N:K:group[,...]" = only those shapes (tools/ktune.py
// times one shape at a time inside the real decode graph)
static int ktune_force_ks(int bits, int N, int K, int group) {
    using Key = std::tuple<int, int, int, int>;
    struct Force { int all = 0; std::map<Key, int> shape; };
    static const Force f = [] {
        Force r;
        const char* e = std::getenv("CARTHAGE_KTUNE_FORCE_KS");
        if (!e || !*e) return r;
        std::stringstream ss(e);
        std::string item;
        while (std::getline(ss, item, ',')) {
            int ks = 0, b = 0, n = 0, k = 0, g = 0;
            if ((item == "4" || item == "8") && !r.all) r.all = atoi(item.c_str());
            else if (sscanf(item.c_str(), "%d@%d:%d:%d:%d", &ks, &b, &n, &k, &g) == 5 && (ks == 4 || ks == 8)) r.shape[Key{b, n, k, g}] = ks;
            else fprintf(stderr, "carthage: CARTHAGE_KTUNE_FORCE_KS item \"%s\" is not 4, 8 or KS@bits:N:K:group: ignored\n", item.c_str());
        }
        return r;
    }();
    if (f.all) return f.all;
    const auto it = f.shape.find(Key{bits, N, K, group});
    return it == f.shape.end() ? 0 : it->second;
}

// G191 step 2b (the user, 2026-11-09: a general engine, every choice dynamic, no hand-written table): the one-row GEMV
// variant per (device, shape), chosen at load by timing every candidate on the model's own weights. Every candidate gives
// the same bytes (NC, PF depth: tests/test_gemv_nc_exact.py; KS 4: the canonical virtual slices), so a noisy timing can
// cost speed, never change a token. No choice recorded (tuning off or failed): the rules below decide.
enum GemvCand { GC_RULE = 0, GC_NC2, GC_NC1, GC_NC1_PF1, GC_NC1_PF2, GC_NC1_PF3, GC_KS4, GC_KS4_PF1, GC_KS4_PF2,
                GC_KS4_PF3, GC_N };
static const char* const kGemvCandName[GC_N] = {"rule", "nc2", "nc1", "nc1_pf1", "nc1_pf2", "nc1_pf3", "ks4", "ks4_pf1",
                                                "ks4_pf2", "ks4_pf3"};
using GemvShapeKey = std::tuple<int, int, int, int, int, int>;  // device, bits, N, K, group, band (0: one row, 8: 5-7 rows)
static std::mutex g_gemv_choice_mu;
static std::map<GemvShapeKey, int> g_gemv_choice;
static thread_local bool g_gemv_rule_only = false;  // the tuner times the rules' own launch (the incumbent)

static int gemv_choice_get(int bits, int N, int K, int group, int band = 0) {
    if (g_gemv_rule_only) return GC_RULE;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return GC_RULE;
    std::lock_guard<std::mutex> g(g_gemv_choice_mu);
    const auto it = g_gemv_choice.find(GemvShapeKey{dev, bits, N, K, group, band});
    return it == g_gemv_choice.end() ? GC_RULE : it->second;
}

// launch candidate c for one row; false = c does not exist for these bits
static bool launch_gemv_cand(int c, int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                             const __half* scales, const __half* offsets, const __half* bias, __half* y, int N, int K,
                             int group, cudaStream_t st) {
    if (bits != 4 && bits != 8) return false;
    const dim3 g1((N + 31) / 32), g2((N + 63) / 64), b8(32, GEMV_KS), b4(32, 4);
#define GC_ONE(B)                                                                                                         \
    switch (c) {                                                                                                          \
    case GC_NC2: qgemv2_kernel<B, 1, 2><<<g2, b8, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, 1, N, K, group); break; \
    case GC_NC1: qgemv2_kernel<B, 1, 1><<<g1, b8, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, 1, N, K, group); break; \
    case GC_NC1_PF1: qgemv2_pf_kernel<B, 1><<<g1, b8, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, N, K, group); break; \
    case GC_NC1_PF2: qgemv2_pf_kernel<B, 2><<<g1, b8, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, N, K, group); break; \
    case GC_NC1_PF3: qgemv2_pf_kernel<B, 3><<<g1, b8, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, N, K, group); break; \
    case GC_KS4: qgemv2_ks_kernel<B, 4><<<g1, b4, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, N, K, group); break; \
    case GC_KS4_PF1: qgemv2_pf_ks_kernel<B, 1, 4><<<g1, b4, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, N, K, group); break; \
    case GC_KS4_PF2: qgemv2_pf_ks_kernel<B, 2, 4><<<g1, b4, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, N, K, group); break; \
    case GC_KS4_PF3: qgemv2_pf_ks_kernel<B, 3, 4><<<g1, b4, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, N, K, group); break; \
    default: return false;                                                                                                \
    }
    if (bits == 4) { GC_ONE(4) } else { GC_ONE(8) }
#undef GC_ONE
    return true;
}

// N5 G202: the 5-7-row band's candidates, byte-identical for the real rows: the rules' guarded MM-8 NC-2 launch, the clamped
// form (qgemv2_clamp_kernel) and NC 4; CARTHAGE_GEMV_M8=rule|clamp|nc4 forces one (tests, A/B)
enum GemvM8Cand { G8_RULE = 0, G8_CLAMP, G8_NC4, G8_N };
static const char* const kGemvM8Name[G8_N] = {"rule", "clamp", "nc4"};
static int gemv_m8_force() {
    static const int f = [] {
        const char* e = std::getenv("CARTHAGE_GEMV_M8");
        if (!e || !*e) return -1;
        for (int c = 0; c < G8_N; ++c)
            if (!strcmp(e, kGemvM8Name[c])) return c;
        fprintf(stderr, "carthage: CARTHAGE_GEMV_M8=\"%s\" is not rule, clamp or nc4: ignored\n", e);
        return -1;
    }();
    return f;
}
static bool launch_gemv_m8(int c, int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                           const __half* scales, const __half* offsets, const __half* bias, __half* y, int M, int N, int K,
                           int group, cudaStream_t st) {
    if ((bits != 4 && bits != 8) || M <= 4 || M >= 8) return false;
    const dim3 b8(32, GEMV_KS);
    if (c == G8_CLAMP) {
        const dim3 g((N + 63) / 64);
        if (bits == 4) qgemv2_clamp_kernel<4, 8, 2><<<g, b8, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group);
        else           qgemv2_clamp_kernel<8, 8, 2><<<g, b8, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group);
        return true;
    }
    if (c == G8_NC4) {
        const dim3 g((N + 127) / 128);
        if (bits == 4) qgemv2_kernel<4, 8, 4><<<g, b8, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group);
        else           qgemv2_kernel<8, 8, 4><<<g, b8, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group);
        return true;
    }
    return false;
}

// the cache file: per GPU (UUID), driver and engine build (the file holding this code: its path, size and mtime)
static std::string gemv_cache_path() {
    int dev = 0, drv = 0;
    cudaDeviceProp pr{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&pr, dev) != cudaSuccess ||
        cudaDriverGetVersion(&drv) != cudaSuccess)
        return "";
    char uuid[33];
    for (int i = 0; i < 16; ++i) snprintf(uuid + 2 * i, 3, "%02x", (unsigned char)pr.uuid.bytes[i]);
    // the build: an FNV-1a hash of the file holding this code (its contents, not its metadata: Codex 2b r1 #5), once
    static const unsigned long long h = [] {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<void*>(&gemv_cache_path), &info) || !info.dli_fname) return 0ull;
        std::ifstream f(info.dli_fname, std::ios::binary);
        if (!f) return 0ull;  // unreadable: no cache rather than a shared key (Codex 2b r2 #3)
        unsigned long long x = 14695981039346656037ull;  // FNV-1a 64 offset basis
        char buf[1 << 16];
        while (f.read(buf, sizeof buf) || f.gcount())
            for (std::streamsize i = 0; i < f.gcount(); ++i) x = (x ^ (unsigned char)buf[i]) * 1099511628211ull;
        return f.bad() ? 0ull : x;
    }();
    if (!h) return "";
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    const char* home = std::getenv("HOME");
    const std::string dir = xdg && *xdg ? std::string(xdg) + "/carthage" : home ? std::string(home) + "/.cache/carthage" : "";
    if (dir.empty()) return "";
    char name[160];
    snprintf(name, sizeof name, "/gemv-%s-%d-%016llx.json", uuid, drv, h);
    return dir + name;
}

void gemv_tune(const std::vector<GemvTuneShape>& shapes, int32_t* a, float* xs, int32_t* asum, int max_rows,
               cudaStream_t st) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    {  // a fresh state for this device: off, forced, or a failure below leave the rules deciding (Codex 2b r1 #1)
        std::lock_guard<std::mutex> g(g_gemv_choice_mu);
        for (auto it = g_gemv_choice.begin(); it != g_gemv_choice.end();)
            it = std::get<0>(it->first) == dev ? g_gemv_choice.erase(it) : std::next(it);
    }
    if (const char* e = std::getenv("CARTHAGE_GEMV_AUTOTUNE"); e && !strcmp(e, "off")) return;
    if (const char* e = std::getenv("CARTHAGE_KTUNE_FORCE_KS"); e && *e) return;  // tests force the rules (r1 #2)
    if (shapes.empty()) return;
    const std::string path = gemv_cache_path();
    std::map<std::tuple<int, int, int, int, int>, std::pair<int, double>> cached;  // bits, N, K, group, band -> (cand, us)
    if (!path.empty()) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        try {
            if (f) {
                const cj::Value v = cj::parse(ss.str());
                if (v["version"].i32() == 2)  // version 1 (no band, G191 2b) is ignored: re-tuned
                    for (const cj::Value& r : v["entries"].arr) {
                        const int c = r["cand"].i32(), band = r["band"].i32();
                        if ((band == 0 && c >= GC_RULE && c < GC_N) || (band == 8 && c >= G8_RULE && c < G8_N))
                            cached[{r["bits"].i32(), r["n"].i32(), r["k"].i32(), r["group"].i32(), band}] = {c, r["us"].d()};
                    }
            }
        } catch (const std::exception& ex) {  // a corrupt cache is ignored and rewritten, never trusted
            fprintf(stderr, "carthage: GEMV tuning cache %s ignored (%s)\n", path.c_str(), ex.what());
            cached.clear();
        }
    }
    int maxn = 0, maxk = 0;
    for (const auto& s : shapes) maxn = std::max(maxn, s.n), maxk = std::max(maxk, s.k);
    const bool band8 = max_rows >= 7;  // the 5-7-row band (G202): only where passes of 5-7 rows can run (Codex #1)
    __half* y = nullptr;
    bool dirty = false;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaMalloc(&y, (size_t)maxn * (band8 ? 7 : 1) * sizeof(__half)) != cudaSuccess || cudaEventCreate(&e0) != cudaSuccess ||
        cudaEventCreate(&e1) != cudaSuccess) {
        cudaGetLastError();
        if (e0) cudaEventDestroy(e0);
        if (y) cudaFree(y);
        return;
    }
    for (const auto& s : shapes) {
        const auto key = std::make_tuple(s.bits, s.n, s.k, s.group, 0);
        int best = GC_RULE;
        double best_us = 0;
        const char* how = "cached";
        if (const auto it = cached.find(key); it != cached.end()) {
            best = it->second.first;
            best_us = it->second.second;
        } else {
            // every candidate over all the shape's instances (distinct matrices: DRAM streaming as in decode), warm once,
            // then 5 rounds with the candidate order rotated each round; the median per candidate, the fastest kept
            // the rules' own launch is a candidate too (the incumbent): another candidate replaces it only when its median
            // beats the incumbent's by more than twice the larger round-to-round range (the panel's protocol; the 3B's
            // isolated 1-2% wins inside the noise measured 0.3% slower in the graph, research/n5/tier1 gemv-tune)
            constexpr int ROUNDS = 7;
            std::vector<std::vector<float>> t(GC_N);
            bool ok = true;
            auto pass = [&](int c) {
                for (const auto& in : s.inst) {
                    if (c == GC_RULE) {
                        g_gemv_rule_only = true;
                        launch_qlinear(s.bits, a, xs, asum, in.qw, in.scales, in.offsets, in.bias, y, 1, s.n, s.k, s.group, st);
                        g_gemv_rule_only = false;
                    } else {
                        launch_gemv_cand(c, s.bits, a, xs, asum, in.qw, in.scales, in.offsets, in.bias, y, s.n, s.k, s.group, st);
                    }
                }
            };
            for (int c = GC_RULE; c < GC_N; ++c) pass(c);
            ok = cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess;
            for (int r = 0; ok && r < ROUNDS; ++r)
                for (int i = 0; ok && i < GC_N; ++i) {
                    const int c = (i + r) % GC_N;
                    float ms = 0;
                    ok = cudaEventRecord(e0, st) == cudaSuccess;
                    pass(c);
                    ok = ok && cudaEventRecord(e1, st) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                         cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && cudaGetLastError() == cudaSuccess;
                    t[c].push_back(ms * 1000.f / (float)s.inst.size());
                }
            if (ok) {
                auto stat = [&](int c, double& med, double& range) {
                    std::vector<float> v = t[c];
                    std::sort(v.begin(), v.end());
                    med = v[v.size() / 2];
                    range = v.back() - v.front();
                };
                double rule_med = 0, rule_rng = 0;
                stat(GC_RULE, rule_med, rule_rng);
                best_us = rule_med;
                for (int c = GC_RULE + 1; c < GC_N; ++c) {
                    double med = 0, rng = 0;
                    stat(c, med, rng);
                    if (rule_med - med > 2 * std::max(rule_rng, rng) && med < best_us) { best = c; best_us = med; }
                }
                cached[key] = {best, best_us};
                dirty = true;
                how = "timed";
            } else {
                cudaGetLastError();
                best = GC_RULE;
                how = "timing failed: the rules decide";
            }
        }
        {
            std::lock_guard<std::mutex> g(g_gemv_choice_mu);
            g_gemv_choice[GemvShapeKey{dev, s.bits, s.n, s.k, s.group, 0}] = best;
        }
        fprintf(stderr, "carthage: GEMV W%d %d x %d (group %d): %s %.2f us (%s)\n", s.bits, s.n, s.k, s.group,
                kGemvCandName[best], best_us, how);
    }
    // N5 G202: the 5-7-row band. Each candidate is timed at M = 5, 6 and 7 on zeroed activations (finite, representative
    // of nothing in particular but the same for every candidate); it replaces the rules' launch only when it beats it at
    // EVERY row count by more than twice the larger range (Codex G202 plan #6), the smallest summed median kept.
    if (band8 && cudaMemsetAsync(a, 0, (size_t)7 * maxk, st) == cudaSuccess &&
        cudaMemsetAsync(xs, 0, (size_t)7 * (maxk / 64) * sizeof(float), st) == cudaSuccess &&
        cudaMemsetAsync(asum, 0, (size_t)7 * (maxk / 64) * sizeof(int32_t), st) == cudaSuccess) {
        for (const auto& s : shapes) {
            const auto key = std::make_tuple(s.bits, s.n, s.k, s.group, 8);
            int best = G8_RULE;
            double best_us = 0;
            const char* how = "cached";
            if (const auto it = cached.find(key); it != cached.end()) {
                best = it->second.first;
                best_us = it->second.second;
            } else {
                constexpr int ROUNDS = 7;
                std::vector<float> t[G8_N][3];
                bool ok = true;
                auto pass = [&](int c, int M) {
                    for (const auto& in : s.inst) {
                        if (c == G8_RULE) {
                            g_gemv_rule_only = true;
                            launch_qlinear(s.bits, a, xs, asum, in.qw, in.scales, in.offsets, in.bias, y, M, s.n, s.k, s.group, st);
                            g_gemv_rule_only = false;
                        } else {
                            launch_gemv_m8(c, s.bits, a, xs, asum, in.qw, in.scales, in.offsets, in.bias, y, M, s.n, s.k, s.group, st);
                        }
                    }
                };
                for (int c = 0; c < G8_N; ++c) pass(c, 6);
                ok = cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess;
                for (int r = 0; ok && r < ROUNDS; ++r)
                    for (int mi = 0; ok && mi < 3; ++mi)
                        for (int i = 0; ok && i < G8_N; ++i) {
                            const int c = (i + r) % G8_N;
                            float ms = 0;
                            ok = cudaEventRecord(e0, st) == cudaSuccess;
                            pass(c, 5 + mi);
                            ok = ok && cudaEventRecord(e1, st) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                                 cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && cudaGetLastError() == cudaSuccess;
                            t[c][mi].push_back(ms * 1000.f / (float)s.inst.size());
                        }
                if (ok) {
                    auto stat = [&](int c, int mi, double& med, double& range) {
                        std::vector<float> v = t[c][mi];
                        std::sort(v.begin(), v.end());
                        med = v[v.size() / 2];
                        range = v.back() - v.front();
                    };
                    double rule_sum = 0;
                    for (int mi = 0; mi < 3; ++mi) {
                        double med = 0, rng = 0;
                        stat(G8_RULE, mi, med, rng);
                        rule_sum += med;
                    }
                    best_us = rule_sum / 3;
                    for (int c = G8_RULE + 1; c < G8_N; ++c) {
                        bool wins = true;
                        double sum = 0;
                        for (int mi = 0; mi < 3; ++mi) {
                            double rm = 0, rr = 0, med = 0, rng = 0;
                            stat(G8_RULE, mi, rm, rr);
                            stat(c, mi, med, rng);
                            wins = wins && rm - med > 2 * std::max(rr, rng);
                            sum += med;
                        }
                        if (wins && sum / 3 < best_us) { best = c; best_us = sum / 3; }
                    }
                    cached[key] = {best, best_us};
                    dirty = true;
                    how = "timed";
                } else {
                    cudaGetLastError();
                    best = G8_RULE;
                    how = "timing failed: the rules decide";
                }
            }
            {
                std::lock_guard<std::mutex> g(g_gemv_choice_mu);
                g_gemv_choice[GemvShapeKey{dev, s.bits, s.n, s.k, s.group, 8}] = best;
            }
            fprintf(stderr, "carthage: GEMV W%d %d x %d (group %d), 5-7 rows: %s %.2f us (%s)\n", s.bits, s.n, s.k, s.group,
                    kGemvM8Name[best], best_us, how);
        }
    } else if (band8) {
        cudaGetLastError();
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(y);
    if (dirty && !path.empty()) {  // atomic: a reader never sees a partial file; failure only costs a re-tune
        std::string body = "{\"version\": 2, \"entries\": [";
        bool first = true;
        for (const auto& [k, v] : cached) {
            char line[200];
            snprintf(line, sizeof line, "%s{\"bits\": %d, \"n\": %d, \"k\": %d, \"group\": %d, \"band\": %d, \"cand\": %d, \"name\": \"%s\", \"us\": %.4f}",
                     first ? "" : ", ", std::get<0>(k), std::get<1>(k), std::get<2>(k), std::get<3>(k), std::get<4>(k), v.first,
                     std::get<4>(k) == 8 ? kGemvM8Name[v.first] : kGemvCandName[v.first], v.second);
            body += line;
            first = false;
        }
        body += "]}\n";
        const std::string dir = path.substr(0, path.rfind('/'));
        static std::atomic<unsigned> seq{0};  // unique per process and call (Codex 2b r1 #4)
        const std::string tmp = path + ".tmp." + std::to_string((long long)getpid()) + "." + std::to_string(seq++);
        mkdir(dir.substr(0, dir.rfind('/')).c_str(), 0755);  // the parent (~/.cache or $XDG_CACHE_HOME), then the dir
        mkdir(dir.c_str(), 0755);
        std::ofstream o(tmp);
        o << body;
        o.close();
        if (!o || rename(tmp.c_str(), path.c_str()) != 0) {
            fprintf(stderr, "carthage: GEMV tuning cache %s not written (the next load re-tunes)\n", path.c_str());
            std::remove(tmp.c_str());
        }
    }
}

// HA1: exact one-row W4 head GEMV plus greedy argmax. qgemv2_body still writes every fp16 logit, so callers that
// need sampling or diagnostics retain the ordinary full-logits contract. Once the body has completed, warp 0 reads
// the same fp16 values it just wrote and emits one winner per 64-column block. A self-resetting last-block ticket is
// the grid-wide barrier; its winner reduces those block winners and writes the final token id. Thus greedy decode
// avoids the two standalone argmax kernels and their second pass over ~300 KiB of logits. Ties select the lowest id,
// exactly as native/ops.cu. This is a distinct symbol so the certified generic qgemv2 SASS remains available for A/B.
__device__ __forceinline__ void head_am_take(float& bv, int& bi, float v, int i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

template <int NC, int KS = GEMV_KS, int BITS = 4>
__global__ void __launch_bounds__(32 * KS) qgemv2_head_argmax_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int N, int K, int group,
    float* __restrict__ pv, int* __restrict__ pi, int32_t* __restrict__ out, int* __restrict__ ticket) {
    qgemv2_body<BITS, 1, NC, false, KS>(a, xs, asum, qw, scales, offsets, bias, y, 1, N, K, group, blockIdx.x);

    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    if (warp == 0) {
        const int base = (int)blockIdx.x * 32 * NC + lane;
        float best = -FLT_MAX;
        int bi = INT_MAX;
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int col = base + 32 * i;
            if (col < N) head_am_take(best, bi, __half2float(y[col]), col);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffff, best, o);
            const int oi = __shfl_down_sync(0xffffffff, bi, o);
            head_am_take(best, bi, ov, oi);
        }
        if (lane == 0) { pv[blockIdx.x] = best; pi[blockIdx.x] = bi; }
    }
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
        // The thread that wrote this block's partial performs the device fence before voting. The last vote therefore
        // observes every preceding fp16-logit store and partial-winner store.
        __threadfence();
        const bool last = atomicAdd(ticket, 1) == gridDim.x - 1;
        if (last) atomicExch(ticket, 0);
        s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    float best = -FLT_MAX;
    int bi = INT_MAX;
    // Cross-block partials follow NVIDIA's thread-fence reduction pattern.  Force coherent L2 reads after the last
    // ticket arrival; a plain load is allowed to reuse an L1 value even though __threadfence ordered the producers.
    for (int p = tid; p < (int)gridDim.x; p += 32 * KS)
        head_am_take(best, bi, __ldcg(pv + p), __ldcg(pi + p));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffff, best, o);
        const int oi = __shfl_down_sync(0xffffffff, bi, o);
        head_am_take(best, bi, ov, oi);
    }
    __shared__ float warp_v[KS];
    __shared__ int warp_i[KS];
    if (lane == 0) { warp_v[warp] = best; warp_i[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        best = lane < KS ? warp_v[lane] : -FLT_MAX;
        bi = lane < KS ? warp_i[lane] : INT_MAX;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffff, best, o);
            const int oi = __shfl_down_sync(0xffffffff, bi, o);
            head_am_take(best, bi, ov, oi);
        }
        // no finite logit (all -inf / NaN): id 0, as launch_argmax (round-2 C7), never INT_MAX
        if (lane == 0) out[0] = bi == INT_MAX ? 0 : bi;
    }
}

bool launch_qlinear_head_argmax(int bits, const int32_t* a, const float* xs, const int32_t* asum,
                                const uint32_t* qw, const __half* scales, const __half* offsets,
                                const __half* bias, __half* y, int N, int K, int group, float* pv, int* pi,
                                int32_t* out, int* ticket, cudaStream_t st) {
    // NC = 2; per column the arithmetic is pinned identical to every NC of launch_qlinear (native/test_gemv_ref.cu,
    // W4 and W8), so the fp16 logits are byte-identical to the unfused head.
    constexpr int nc = 2;
    const int blocks = (N + 32 * nc - 1) / (32 * nc);
    // Engine argmax scratch has 64 * 64 = 4096 entries. Other formats and larger vocabularies retain launch_argmax.
    if ((bits != 4 && bits != 8) || group <= 0 || K % group || group % QCHUNK || blocks < 1 || blocks > 4096 || !pv ||
        !pi || !out || !ticket)
        return false;
    if (bits == 4) {
        CS2_ONCE(qgemv2_head_argmax_kernel<nc, GEMV_KS, 4>);
        qgemv2_head_argmax_kernel<nc, GEMV_KS, 4><<<blocks, dim3(32, GEMV_KS), 0, st>>>(a, xs, asum, qw, scales, offsets,
                                                                                    bias, y, N, K, group, pv, pi, out,
                                                                                    ticket);
    } else {
        CS2_ONCE(qgemv2_head_argmax_kernel<nc, GEMV_KS, 8>);
        qgemv2_head_argmax_kernel<nc, GEMV_KS, 8><<<blocks, dim3(32, GEMV_KS), 0, st>>>(a, xs, asum, qw, scales, offsets,
                                                                                    bias, y, N, K, group, pv, pi, out,
                                                                                    ticket);
    }
    return true;
}

// ORF1-ILV (2026-10-25): the fused GEMV tails' chunk loop `for (c = warp; c < N / QCHUNK; c += 8)` with a warp's chunks
// issued together, exactly as add_rms_norm_quant_ilv_kernel issues them (quantize_chunks_vals_ilv: each chunk runs
// quantize_chunk_vals' operations in order; byte identity TESTED in native/test_u06d_ref.cu). The loop was serial:
// at N = 1024 each warp quantised its two chunks one after the other on the single tail block.
template <bool ROT, int NPT>
__device__ __forceinline__ void resnorm_tail_quant(const __half* sy, int32_t* __restrict__ ao, float* __restrict__ xso,
                                                   int32_t* __restrict__ aso, int N, int tid) {
    constexpr int nw = NPT / 2, nj = nw < 4 ? nw : 4;
    const int lane = tid & 31, warp = tid >> 5, nchunks = N / QCHUNK;
#pragma unroll
    for (int g = 0; g < nw; g += nj) {
        if (warp + 8 * g >= nchunks) break;  // warp-uniform
        float v0[nj], v1[nj];
        int c[nj];
        bool ok[nj];
#pragma unroll
        for (int j = 0; j < nj; ++j) {
            c[j] = warp + 8 * (g + j);
            ok[j] = c[j] < nchunks;
            __half2 h2 = __float2half2_rn(0.f);
            if (ok[j]) h2 = reinterpret_cast<const __half2*>(sy + c[j] * QCHUNK)[lane];
            v0[j] = __low2float(h2);
            v1[j] = __high2float(h2);
        }
        quantize_chunks_vals_ilv<ROT, nj>(v0, v1, c, ok, ao, xso, aso, N, 0, lane);
    }
}

static int gemv_variant();

// ORF1: one-row W4 O projection followed by the residual add, RMSNorm and activation quantisation required by the
// MLP. Every GEMV block first completes qgemv2_body<4,1,1>. A self-resetting last-block ticket establishes that all
// blocks have finished reading the input quantisation and writing y before the winning block overwrites those same
// activation buffers with the next projection's quantisation. The tail is the K=1024 arithmetic of
// add_rms_norm_quant_reg_kernel, including its reduction order and fp16 roundings. This is deliberately a new symbol:
// the certified standalone qgemv2 and norm kernels remain unchanged for A/B tests.
template <bool ROT>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_resnorm_quant_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int K, int group, __half* __restrict__ x,
    const __half* __restrict__ nw, __half* __restrict__ h, int32_t* __restrict__ ao, float* __restrict__ xso,
    int32_t* __restrict__ aso, float eps, int* __restrict__ ticket) {
    constexpr int N = 1024, NPT = 4;
    qgemv2_body<4, 1, 1, false>(a, xs, asum, qw, scales, offsets, bias, y, 1, N, K, group, blockIdx.x);

    // Every writer fences before its block votes. The last atomic arrival therefore observes all GEMV stores and all
    // GEMV input reads have completed before ao/xso/aso are allowed to alias a/xs/asum.
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const bool last = atomicAdd(ticket, 1) == gridDim.x - 1;
        if (last) atomicExch(ticket, 0);
        s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ __half sy[N];
    __shared__ __align__(16) float part[8];  // 16B: the vectorized LDS.128 must not over-read a neighbour (racecheck)
    __half xv[NPT], wv[NPT];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int n = tid + 256 * i;
        // y was produced by every block in this grid.  __threadfence + the last-arrival ticket orders those stores;
        // the coherent L2 load supplies the visibility half of the documented thread-fence reduction idiom.
        xv[i] = __float2half(__half2float(x[n]) + __half2float(__ldcg(y + n)));
        wv[i] = nw[n];
    }
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int n = tid + 256 * i;
        x[n] = xv[i];
        const float v = __half2float(xv[i]);
        ss += v * v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rinv = rsqrtf(tot / (float)N + eps);
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int n = tid + 256 * i;
        const __half z = __hmul(__float2half(__half2float(xv[i]) * rinv), wv[i]);
        h[n] = z;
        sy[n] = z;
    }
    __syncthreads();
    resnorm_tail_quant<ROT, NPT>(sy, ao, xso, aso, N, tid);
}

// ORF1-G (2026-10-25): the same fusion for other hidden sizes and W8 weights (Qwen2.5-1.5B: N 1536, W8 down; 3B: N
// 2048). A distinct symbol so the N = 1024 W4 kernel above keeps its SASS. GEMV: qgemv2_body<BITS, 1, NC> with
// launch_qlinear's own NC rule (per column the arithmetic is identical for every NC). Tail: add_rms_norm_quant_ilv_kernel's
// arithmetic for K = N, including its NPT choice (4 / 8 / 16 for N <= 1024 / 2048 / 4096) and k < N guards, so every
// thread's fp32 sum of squares and the 8-way partial sum are in the same order; quantisation is ILV's interleaved
// issue (quantize_chunks_vals_ilv, byte-identical to the NQ1 chunk loop; N5 G119). Byte identity vs qlinear + NQ_ILV: native/test_u06d_ref.cu.
template <bool ROT, int NPT, int BITS, int NC>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_resnorm_quant_gen_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int N, int K, int group, __half* __restrict__ x,
    const __half* __restrict__ nw, __half* __restrict__ h, int32_t* __restrict__ ao, float* __restrict__ xso,
    int32_t* __restrict__ aso, float eps, int* __restrict__ ticket) {
    qgemv2_body<BITS, 1, NC, false>(a, xs, asum, qw, scales, offsets, bias, y, 1, N, K, group, blockIdx.x);
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const bool last = atomicAdd(ticket, 1) == gridDim.x - 1;
        if (last) atomicExch(ticket, 0);
        s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ __half sy[NPT * 256];
    __shared__ __align__(16) float part[8];  // 16B: the vectorized LDS.128 must not over-read a neighbour (racecheck)
    __half xv[NPT], wv[NPT];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int n = tid + 256 * i;
        if (n < N) {
            xv[i] = __float2half(__half2float(x[n]) + __half2float(__ldcg(y + n)));
            wv[i] = nw[n];
        }
    }
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int n = tid + 256 * i;
        if (n < N) {
            x[n] = xv[i];
            const float v = __half2float(xv[i]);
            ss += v * v;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rinv = rsqrtf(tot / (float)N + eps);
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int n = tid + 256 * i;
        if (n < N) {
            const __half z = __hmul(__float2half(__half2float(xv[i]) * rinv), wv[i]);
            h[n] = z;
            sy[n] = z;
        }
    }
    __syncthreads();
    resnorm_tail_quant<ROT, NPT>(sy, ao, xso, aso, N, tid);
}

bool launch_qlinear_resnorm_quant(int bits, const int32_t* a, const float* xs, const int32_t* asum,
                                  const uint32_t* qw, const __half* scales, const __half* offsets,
                                  const __half* bias, __half* y, int M, int N, int K, int group, __half* x,
                                  const __half* nw, __half* h, int32_t* ao, float* xso, int32_t* aso,
                                  float eps, bool rot, int* ticket, cudaStream_t st) {
    const int sms = checked_device_sms();
    if (M != 1 || group <= 0 || K % group || group % QCHUNK || !nw || !ticket || gemv_variant() < 2) return false;
    if (bits != 4 || N != 1024 || (N + 63) / 64 >= 2 * sms) {  // ORF1-G: other hidden sizes / W8
        if ((bits != 4 && bits != 8) || N < QCHUNK || N % QCHUNK || N > 4096) return false;
        static const bool nc1_on = [] { const char* e = std::getenv("CARTHAGE_GEMV_NC1"); return !(e && !strcmp(e, "0")); }();
        const int nc = nc1_on && (N + 63) / 64 < 2 * sms ? 1 : 2;  // launch_qlinear's M == 1 rule
        const dim3 gblock(32, GEMV_KS), ggrid((N + 32 * nc - 1) / (32 * nc));
#define RG(R, P, B, C) do { CS2_ONCE(qgemv2_resnorm_quant_gen_kernel<R, P, B, C>); \
            qgemv2_resnorm_quant_gen_kernel<R, P, B, C><<<ggrid, gblock, 0, st>>>(a, xs, asum, qw, scales, \
            offsets, bias, y, N, K, group, x, nw, h, ao, xso, aso, eps, ticket); } while (0)
#define RGN(P) { if (bits == 4) { if (nc == 1) { if (rot) RG(true, P, 4, 1); else RG(false, P, 4, 1); } \
                                  else { if (rot) RG(true, P, 4, 2); else RG(false, P, 4, 2); } } \
                 else { if (nc == 1) { if (rot) RG(true, P, 8, 1); else RG(false, P, 8, 1); } \
                        else { if (rot) RG(true, P, 8, 2); else RG(false, P, 8, 2); } } }
        if (N <= 1024) RGN(4) else if (N <= 2048) RGN(8) else RGN(16)
#undef RGN
#undef RG
        return true;
    }
    const dim3 block(32, GEMV_KS), grid((N + 31) / 32);
    if (rot) {
        CS2_ONCE(qgemv2_resnorm_quant_kernel<true>);
        qgemv2_resnorm_quant_kernel<true><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, K, group,
                                                                  x, nw, h, ao, xso, aso, eps, ticket);
    } else {
        CS2_ONCE(qgemv2_resnorm_quant_kernel<false>);
        qgemv2_resnorm_quant_kernel<false><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, K, group,
                                                                   x, nw, h, ao, xso, aso, eps, ticket);
    }
    return true;
}

// step 5.2c M1 (2026-10-10): two matrices on the SAME quantised activation (Q and K; gate and up) in ONE launch. The
// first ceil(N1 / 32NC) blocks are matrix 1's column blocks, the rest matrix 2's; each block runs qgemv2_body on its own
// matrix, so every output column has the arithmetic and order of a separate qgemv2 launch (reference-tested). Outputs
// stay in their own buffers. Removes one launch's fill / drain and gives the small matrices one wider grid.
template <int BITS, int MM, int NC, bool FULL = false>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_pair_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw1, const __half* __restrict__ sc1, const __half* __restrict__ of1,
    const __half* __restrict__ b1, __half* __restrict__ y1, int M, int N1, int K, int group,
    const uint32_t* __restrict__ qw2, const __half* __restrict__ sc2, const __half* __restrict__ of2,
    const __half* __restrict__ b2, __half* __restrict__ y2, int N2) {
    // ONE body: the block picks its matrix's pointers first (M1 gate 13: two inlined bodies raised multi-row
    // instantiations' registers, W4 MM=4 64 -> 110, and lost 1-2% on 3-4 row passes)
    const int nb1 = (N1 + 32 * NC - 1) / (32 * NC);
    const bool two = (int)blockIdx.x >= nb1;
    qgemv2_body<BITS, MM, NC, FULL>(a, xs, asum, two ? qw2 : qw1, two ? sc2 : sc1, two ? of2 : of1, two ? b2 : b1,
                                    two ? y2 : y1, M, two ? N2 : N1, K, group, two ? (int)blockIdx.x - nb1 : (int)blockIdx.x);
}

static int gemv_variant() {  // CARTHAGE_GEMV=1: the original 1-column kernel; default 2 columns per thread; 4: see below
    static int v = [] { const char* e = std::getenv("CARTHAGE_GEMV"); return e ? std::atoi(e) : 2; }();
    return v;
}

// ---------------------------------------------------------------------------
// Prefill / batched GEMM: 64x64 output tile, BK = 64 (one asum chunk), 256 threads, 4x4 per thread.
// Integer accumulation within a tile, float rescale per tile (group % 64 == 0 guaranteed by host).
// ---------------------------------------------------------------------------
#define TBM 64
#define TBN 64
#define TBK 64
#define TTM 4
#define TTN 4

template <int BITS>
__global__ void __launch_bounds__(256) qgemm_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K, int group) {
    constexpr int K_PER_WORD = (BITS == 4) ? 8 : 4;
    __shared__ int32_t sA[TBM][TBK / 4 + 1];  // +1 pad against bank conflicts
    __shared__ int32_t sB[TBK / 4][TBN];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;  // blockDim = (16, 16)
    const int row0 = blockIdx.y * TBM, col0 = blockIdx.x * TBN;
    const int kwords = K / 4, nchunks = K / QCHUNK;
    float facc[TTM][TTN];
#pragma unroll
    for (int i = 0; i < TTM; ++i)
#pragma unroll
        for (int j = 0; j < TTN; ++j) facc[i][j] = 0.f;

    const int tr = threadIdx.y * TTM, tc = threadIdx.x * TTN;
    for (int kt = 0; kt < K / TBK; ++kt) {
        // A tile: 64 rows x 16 words
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid * 4 + i, r = idx / 16, c = idx % 16;
            sA[r][c] = (row0 + r < M) ? a[(size_t)(row0 + r) * kwords + kt * 16 + c] : 0;
        }
        // B tile: 16 dp4a-words (64 k) x 64 cols
        if (BITS == 4) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {  // 8 packed words x 64 cols = 512 loads
                int idx = tid * 2 + i, r = idx / TBN, c = idx % TBN;
                uint32_t w = (col0 + c < N) ? qw[(size_t)(kt * 8 + r) * N + col0 + c] : 0u;
                int32_t lo, hi;
                w4_unpack(w, lo, hi);
                sB[2 * r][c] = lo;
                sB[2 * r + 1][c] = hi;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {  // 16 words x 64 cols
                int idx = tid * 4 + i, r = idx / TBN, c = idx % TBN;
                sB[r][c] = (col0 + c < N) ? (int32_t)qw[(size_t)(kt * 16 + r) * N + col0 + c] : 0;
            }
        }
        __syncthreads();

        int iacc[TTM][TTN];
#pragma unroll
        for (int i = 0; i < TTM; ++i)
#pragma unroll
            for (int j = 0; j < TTN; ++j) iacc[i][j] = 0;
#pragma unroll
        for (int k = 0; k < TBK / 4; ++k) {
            int32_t ra[TTM], rb[TTN];
#pragma unroll
            for (int i = 0; i < TTM; ++i) ra[i] = sA[tr + i][k];
#pragma unroll
            for (int j = 0; j < TTN; ++j) rb[j] = sB[k][tc + j];
#pragma unroll
            for (int i = 0; i < TTM; ++i)
#pragma unroll
                for (int j = 0; j < TTN; ++j) iacc[i][j] = __dp4a(ra[i], rb[j], iacc[i][j]);
        }
        const int g = (kt * TBK) / group;
#pragma unroll
        for (int j = 0; j < TTN; ++j) {
            const int col = col0 + tc + j;
            if (col >= N) continue;
            const float s = __half2float(scales[(size_t)g * N + col]);
            const float off = qweight_offset<BITS>(offsets, (size_t)g * N + col, s);
#pragma unroll
            for (int i = 0; i < TTM; ++i) {
                const int row = row0 + tr + i;
                const float as = (row < M) ? (float)asum[(size_t)row * nchunks + kt] : 0.f;
                const float x_s = (row < M) ? xs[(size_t)row * nchunks + kt] : 0.f;
                facc[i][j] += x_s * (s * (float)iacc[i][j] + off * as);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TTM; ++i) {
        const int row = row0 + tr + i;
        if (row >= M) continue;
#pragma unroll
        for (int j = 0; j < TTN; ++j) {
            const int col = col0 + tc + j;
            if (col >= N) continue;
            float v = facc[i][j];
            if (bias) v += __half2float(bias[col]);
            y[(size_t)row * N + col] = __float2half(v);
        }
    }
    (void)K_PER_WORD;
}

// ---------------------------------------------------------------------------
// PF2 (results/step5/PREREG_PF2_gemm_tile.md): prefill GEMM qgemm2 - 128x64 output tile, 8x4 outputs per thread, A
// stored k-major in shared memory (128-bit shared loads), double-buffered tiles (one barrier per 64-k step), the next
// step's global loads issued before this step's dp4a. Per output the float arithmetic and step order are qgemm_kernel's
// (facc += x_s * (s * (float)iacc + off * as) per 64-k step, bias last); the int32 step sum is exact in any order, and
// (float)iacc is formed by the exact magic-number add (|iacc| <= 2^20 < 2^22) -> byte-identical to qgemm_kernel.
// Out-of-range rows / columns use clamped indexes (computed, never stored). Needs N % 4 == 0 and 16-byte aligned a / qw.
// X5 PF-T64: BM 64 (4 x 4 outputs per thread) for a pass's last <= 64 rows: the same per-output arithmetic and step
// order, half the rows computed for a short chunk / tail.
// ---------------------------------------------------------------------------
template <int BITS, int BM = 128>
__global__ void __launch_bounds__(256) qgemm2_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K, int group) {
    qgemm2_body<BITS, BM>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group);
}

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------
void launch_quantize_per_token_rot(const __half* x, int32_t* a, float* xs, int32_t* asum, int M, int K, bool rot,
                                   cudaStream_t st) {
    // CARTHAGE_QUANT=row: the original per-row kernel (A/B and bisection only)
    static const bool per_row = [] { const char* e = std::getenv("CARTHAGE_QUANT"); return e && !strcmp(e, "row"); }();
    if (per_row) {
        if (rot) quantize_per_token_kernel<true><<<M, 256, 0, st>>>(x, a, xs, asum, K);
        else quantize_per_token_kernel<false><<<M, 256, 0, st>>>(x, a, xs, asum, K);
        return;
    }
    const int nchunks = K / QCHUNK, wpb = 4;  // 4 chunks (warps) per block
    const dim3 grid((nchunks + wpb - 1) / wpb, M);
    if (rot) quantize_warp_kernel<true><<<grid, 32 * wpb, 0, st>>>(x, a, xs, asum, K);
    else quantize_warp_kernel<false><<<grid, 32 * wpb, 0, st>>>(x, a, xs, asum, K);
}

void launch_quantize_per_token(const __half* x, int32_t* a, float* xs, int32_t* asum, int M, int K, cudaStream_t st) {
    launch_quantize_per_token_rot(x, a, xs, asum, M, K, false, st);
}

void launch_qlinear(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                    const __half* scales, const __half* offsets, const __half* bias, __half* y,
                    int M, int N, int K, int group, cudaStream_t st) {
    const int gv = gemv_variant();
    // G191 step 2b: the variant chosen at load for this (device, shape); the force switch (tests) keeps the rules
    if (M == 1 && gv >= 2 && !ktune_force_ks(bits, N, K, group)) {
        const int c = gemv_choice_get(bits, N, K, group);
        if (c != GC_RULE && launch_gemv_cand(c, bits, a, xs, asum, qw, scales, offsets, bias, y, N, K, group, st)) return;
    }
    if (M > 4 && M < 8 && gv >= 2) {  // N5 G202: the 5-7-row band chosen at load (or forced), else the rules below
        const int f = g_gemv_rule_only ? -1 : gemv_m8_force();  // the tuner times the rules' own launch unforced
        const int c = f >= 0 ? f : gemv_choice_get(bits, N, K, group, 8);
        if (c != G8_RULE && launch_gemv_m8(c, bits, a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group, st)) return;
    }
    if (M <= GEMV_MAXM && gv >= 2) {
        // NC = 2 by default; CARTHAGE_GEMV=4: 4 columns per thread for multi-row passes (M > 2)
        // columns per thread by rows (3B MLP matrix, GTX 1650): 4 columns win at 5..8 rows (M=8 191 -> 167 us), 2
        // elsewhere; 16 rows x 4 columns would need a > 48 KB reduce buffer. CARTHAGE_GEMV=2: always 2
        int nc = (gv != 2 && M > 4 && M <= 8) ? 4 : 2;
        // step 5.2b-3: a narrow matrix gives fewer than 2 blocks per SM at 64 columns per block (qwen3-0.6b K/V/O/down:
        // 16 blocks on 14 SMs, ~10 us latency-bound). 32 columns per block doubles the blocks with the same per-column
        // math and order (pinned contraction; tested via the reference: NC=1 once differed by one FMA rounding). SM count from the device, never a constant; CARTHAGE_GEMV_NC1=0 disables.
        const int sms = checked_device_sms();
        static const bool nc1_on = [] { const char* e = std::getenv("CARTHAGE_GEMV_NC1"); return !(e && !strcmp(e, "0")); }();
        if (nc1_on && nc == 2 && M <= 2 && (N + 63) / 64 < 2 * sms) nc = 1;
        // A20: a one-row GEMV also takes NC 1 when the PF kernel is taken on the NC 1 grid (measured on the four dense
        // models' 12 one-row shapes: NC 1 + PF beats NC 2 wherever PF is taken; the 3B's o / down -6.1%, the heads keep
        // NC 2: PF would add waves). Same per-column math and order (tests/test_gemv_nc_exact.py); =0 restores the pre-A20
        // dispatch, for A/B.
        static const bool nc1_pf = [] { const char* e = std::getenv("CARTHAGE_GEMV_NC1_PF"); return !(e && !strcmp(e, "0")); }();
        if (nc1_on && nc1_pf && nc == 2 && M == 1 &&
            (bits == 4 ? gemv_pf_depth<4>((N + 31) / 32, sms) : gemv_pf_depth<8>((N + 31) / 32, sms)) > 0)
            nc = 1;
        dim3 block(32, GEMV_KS), grid((N + 32 * nc - 1) / (32 * nc));
#define QGEMV2(B, MMV, NCV) qgemv2_kernel<B, MMV, NCV><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group)
#define QGEMV2F(B, MMV, NCV) qgemv2_kernel<B, MMV, NCV, true><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group)
#define QGEMV2P(B, D) qgemv2_pf_kernel<B, D><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, N, K, group)
#define QGEMV2D(B) switch (gemv_pf_depth<B>(grid.x, sms)) { \
            case 1: QGEMV2P(B, 1); break; case 2: QGEMV2P(B, 2); break; case 3: QGEMV2P(B, 3); break; default: QGEMV2(B, 1, 1); }
        const int ks = nc == 1 && M == 1 ? (ktune_force_ks(bits, N, K, group) ? ktune_force_ks(bits, N, K, group) : GEMV_KS)
                                         : GEMV_KS;
#define QGEMV2K(B) qgemv2_ks_kernel<B, 4><<<grid, dim3(32, 4), 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, N, K, group)
#define QGEMV2PK(B, D) qgemv2_pf_ks_kernel<B, D, 4><<<grid, dim3(32, 4), 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, N, K, group)
#define QGEMV2DK(B) switch (gemv_pf_depth_ks<B, 4>(grid.x)) { \
            case 1: QGEMV2PK(B, 1); break; case 2: QGEMV2PK(B, 2); break; case 3: QGEMV2PK(B, 3); break; default: QGEMV2K(B); }
        if (nc == 1 && M == 1 && ks == 4) {  // KS 4 forced (tests): its own PF rule
            if (bits == 4) { QGEMV2DK(4) } else { QGEMV2DK(8) }
        } else if (nc == 1) {
            if (bits == 4) { if (M == 1) { QGEMV2D(4) } else QGEMV2(4, 2, 1); }
            else           { if (M == 1) { QGEMV2D(8) } else QGEMV2(8, 2, 1); }
#undef QGEMV2K
#undef QGEMV2PK
#undef QGEMV2DK
#undef QGEMV2P
#undef QGEMV2D
        } else if (nc == 4) {  // only 4 < M <= 8 (see nc above): the MM=4 / NC=4 instantiations were unreachable and
                               // are removed (found by test_reference_covers_every_engine_instantiation)
            if (bits == 4) QGEMV2(4, 8, 4);
            else           QGEMV2(8, 8, 4);
        } else if (bits == 4) { if (M == 1) QGEMV2(4, 1, 2); else if (M <= 2) QGEMV2(4, 2, 2); else if (M <= 4) QGEMV2(4, 4, 2); else if (M < 8) QGEMV2(4, 8, 2); else if (M == 8) QGEMV2F(4, 8, 2); else if (M < 16) QGEMV2(4, 16, 2); else QGEMV2F(4, 16, 2); }
        else           { if (M == 1) QGEMV2(8, 1, 2); else if (M <= 2) QGEMV2(8, 2, 2); else if (M <= 4) QGEMV2(8, 4, 2); else if (M < 8) QGEMV2(8, 8, 2); else if (M == 8) QGEMV2F(8, 8, 2); else if (M < 16) QGEMV2(8, 16, 2); else QGEMV2F(8, 16, 2); }
#undef QGEMV2
#undef QGEMV2F
    } else if (M <= GEMV_MAXM) {
        dim3 block(32, GEMV_KS), grid((N + 31) / 32);
#define QGEMV(B, MMV) qgemv_kernel<B, MMV><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group)
        if (bits == 4) { if (M == 1) QGEMV(4, 1); else if (M <= 2) QGEMV(4, 2); else if (M <= 4) QGEMV(4, 4); else if (M <= 8) QGEMV(4, 8); else QGEMV(4, 16); }
        else           { if (M == 1) QGEMV(8, 1); else if (M <= 2) QGEMV(8, 2); else if (M <= 4) QGEMV(8, 4); else if (M <= 8) QGEMV(8, 8); else QGEMV(8, 16); }
#undef QGEMV
    } else {
        // PF2: qgemm2 (byte-identical, ~1.9x on the prefill mix); CARTHAGE_QGEMM2=0 keeps qgemm_kernel (A/B only)
        static const bool q2_on = [] { const char* e = std::getenv("CARTHAGE_QGEMM2"); return !(e && !strcmp(e, "0")); }();
        if (q2_on && K >= 64 && N % 4 == 0 && (((uintptr_t)a | (uintptr_t)qw) & 15) == 0) {
            // PF-T64 (CARTHAGE_QGEMM_T64=0: off): whole 128-row tiles, then a remainder of <= 64 rows on 64-row tiles
            static const bool t64 = [] { const char* e = std::getenv("CARTHAGE_QGEMM_T64"); return !(e && !strcmp(e, "0")); }();
            const int rem = M % 128, m128 = t64 && rem && rem <= 64 ? M - rem : M;
            dim3 block(16, 16);
            if (m128 > 0) {
                dim3 grid((N + 63) / 64, (m128 + 127) / 128);
                if (bits == 4) qgemm2_kernel<4><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, m128, N, K, group);
                else qgemm2_kernel<8><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, m128, N, K, group);
            }
            if (m128 < M) {  // rows [m128, M): the same rows' inputs, outputs at their offsets
                const size_t kw = (size_t)K / 4, nc = (size_t)K / QCHUNK;
                dim3 grid((N + 63) / 64, 1);
                if (bits == 4) qgemm2_kernel<4, 64><<<grid, block, 0, st>>>(a + m128 * kw, xs + m128 * nc, asum + m128 * nc, qw, scales, offsets, bias, y + (size_t)m128 * N, M - m128, N, K, group);
                else qgemm2_kernel<8, 64><<<grid, block, 0, st>>>(a + m128 * kw, xs + m128 * nc, asum + m128 * nc, qw, scales, offsets, bias, y + (size_t)m128 * N, M - m128, N, K, group);
            }
            return;
        }
        dim3 block(TBN / TTN, TBM / TTM), grid((N + TBN - 1) / TBN, (M + TBM - 1) / TBM);
        if (bits == 4) qgemm_kernel<4><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group);
        else qgemm_kernel<8><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group);
    }
}

// M1: Q + K (or gate + up) of one quantised activation in one launch (qgemv2_pair_kernel). Returns false where the pair
// does not apply (different bits / K / group, not the qgemv2 path, or CARTHAGE_GEMV_PAIR=0); the caller then launches
// the two matrices separately. Columns per thread follow launch_qlinear's rule on the combined width.
bool launch_qlinear_pair(int bits1, int bits2, const int32_t* a, const float* xs, const int32_t* asum,
                         const uint32_t* qw1, const __half* sc1, const __half* of1, const __half* b1, __half* y1, int N1,
                         const uint32_t* qw2, const __half* sc2, const __half* of2, const __half* b2, __half* y2, int N2,
                         int M, int K1, int K2, int group1, int group2, cudaStream_t st) {
    static const bool on = [] { const char* e = std::getenv("CARTHAGE_GEMV_PAIR"); return !(e && !strcmp(e, "0")); }();
    if (!on || bits1 != bits2 || K1 != K2 || group1 != group2 || (bits1 != 4 && bits1 != 8) || M > GEMV_MAXM || gemv_variant() < 2) return false;
    const int gv = gemv_variant(), bits = bits1, group = group1, K = K1, N = N1 + N2;
    int nc = (gv != 2 && M > 4 && M <= 8) ? 4 : 2;
    const int sms = checked_device_sms();
    static const bool nc1_on = [] { const char* e = std::getenv("CARTHAGE_GEMV_NC1"); return !(e && !strcmp(e, "0")); }();
    if (nc1_on && nc == 2 && M <= 2 && (N + 63) / 64 < 2 * sms) nc = 1;
    const int cb = 32 * nc;
    dim3 block(32, GEMV_KS), grid((N1 + cb - 1) / cb + (N2 + cb - 1) / cb);
#define QP(B, MMV, NCV, F) qgemv2_pair_kernel<B, MMV, NCV, F><<<grid, block, 0, st>>>(a, xs, asum, qw1, sc1, of1, b1, y1, M, N1, K, group, qw2, sc2, of2, b2, y2, N2)
    if (nc == 1) {
        if (bits == 4) { if (M == 1) QP(4, 1, 1, false); else QP(4, 2, 1, false); }
        else           { if (M == 1) QP(8, 1, 1, false); else QP(8, 2, 1, false); }
    } else if (nc == 4) {
        if (bits == 4) QP(4, 8, 4, false);
        else           QP(8, 8, 4, false);
    } else if (bits == 4) { if (M == 1) QP(4, 1, 2, false); else if (M <= 2) QP(4, 2, 2, false); else if (M <= 4) QP(4, 4, 2, false); else if (M < 8) QP(4, 8, 2, false); else if (M == 8) QP(4, 8, 2, true); else if (M < 16) QP(4, 16, 2, false); else QP(4, 16, 2, true); }
    else           { if (M == 1) QP(8, 1, 2, false); else if (M <= 2) QP(8, 2, 2, false); else if (M <= 4) QP(8, 4, 2, false); else if (M < 8) QP(8, 8, 2, false); else if (M == 8) QP(8, 8, 2, true); else if (M < 16) QP(8, 16, 2, false); else QP(8, 16, 2, true); }
#undef QP
    return true;
}

// U06d-3 (results/step5/PREREG_U06E.md, opt-in CARTHAGE_PAIR_SILUFUSE=1 in native/engine_forward.cu; u06d.md item 3):
// qgemv2_pair_kernel<BITS, 1, NC> (gate + up, M == 1) + silu_mul_quant_kernel (F2a) in ONE launch - a NEW symbol; the
// certified pair / silu kernels are untouched (their instantiations and SASS unchanged). Each block first runs
// qgemv2_body exactly as qgemv2_pair_kernel does (same template arguments, same matrix pick), so g / u are byte for byte
// the pair's. Quantisation chunk c (columns 64c .. 64c + 63 of the [I] activation) needs gate AND up columns, which
// other blocks compute: with N1 == N2 == I the blocks covering chunk c are gate blocks c BPC .. c BPC + BPC - 1 and the
// same up blocks (BPC = 64 / (32 NC) = 2 / NC blocks per chunk: NC 2 -> 1 + 1, NC 1 -> 2 + 2 arrivals). Last-arriver
// ticket per chunk: every thread fences its y stores (__threadfence), barrier, thread (0, 0) takes the ticket
// (atomicAdd on cnt[c]); the block that sees arrivals - 1 is the LAST: it RESETS cnt[c] to 0 itself (atomicExch) - no
// other block touches cnt[c] again in this launch, so each launch leaves the counters at 0 for the next one (CUDA-graph
// replay safe; the engine zeroes them once at allocation) - then fences and its warp ty == 0 runs silu_mul_quant's
// code for chunk c: g / u re-read with ld.global.cg (L2, coherent with the other blocks' fenced stores; never .nc / L1),
// silu_mul_kernel's expression, m written, quantize_chunk_vals<ROT> (the SAME device function silu_mul_quant_kernel
// calls, in this TU) on the same fp16 values. Output quantisation goes to a SEPARATE buffer (a2 / xs2 / asum2): the
// pair still reads the input quantisation a / xs / asum while early chunks finish, and both live at the start of one
// buffer in the default path (silu_mul_quant overwrites qa_ AFTER the pair) - in place it would race. The down GEMV
// reads a2. Byte identity of g / u / m / a2 / xs2 / asum2 vs pair + silu_mul_quant is TESTED (native/test_u06d_ref.cu).
template <int BITS, int NC, bool ROT>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_pair_silu_quant_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw1, const __half* __restrict__ sc1, const __half* __restrict__ of1,
    const __half* __restrict__ b1, __half* __restrict__ y1, int N1, int K, int group,
    const uint32_t* __restrict__ qw2, const __half* __restrict__ sc2, const __half* __restrict__ of2,
    const __half* __restrict__ b2, __half* __restrict__ y2, int N2, __half* __restrict__ m, int32_t* __restrict__ a2,
    float* __restrict__ xs2, int32_t* __restrict__ asum2, int* __restrict__ cnt) {
    static_assert(NC == 1 || NC == 2, "U06d-3: a chunk is covered by whole blocks (M == 1 instantiations only)");
    constexpr int BPC = QCHUNK / (32 * NC);
    const int nb1 = (N1 + 32 * NC - 1) / (32 * NC);
    const bool two = (int)blockIdx.x >= nb1;
    const int bx = two ? (int)blockIdx.x - nb1 : (int)blockIdx.x;
    qgemv2_body<BITS, 1, NC, false>(a, xs, asum, two ? qw2 : qw1, two ? sc2 : sc1, two ? of2 : of1, two ? b2 : b1,
                                    two ? y2 : y1, 1, two ? N2 : N1, K, group, bx);
    __shared__ int s_last;
    __threadfence();  // this thread's y stores are device-visible before the ticket below
    __syncthreads();
    const int c = bx / BPC;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const bool last = atomicAdd(&cnt[c], 1) == 2 * BPC - 1;
        if (last) atomicExch(&cnt[c], 0);  // self-reset: the launch leaves every counter at 0
        s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();  // acquire side: the other blocks' g / u columns of chunk c are read after the ticket
    if (threadIdx.y == 0) {
        const int lane = threadIdx.x, I = N1;
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {  // silu_mul_quant_kernel's code, row 0
            const size_t i = (size_t)c * QCHUNK + 2 * lane + j;
            const float x = __half2float(__ldcg(y1 + i));
            const __half s = __float2half(x / (1.0f + expf(-x)));
            const __half o = __float2half(__half2float(s) * __half2float(__ldcg(y2 + i)));
            m[i] = o;
            v[j] = __half2float(o);
        }
        quantize_chunk_vals<ROT>(v[0], v[1], a2, xs2, asum2, I, 0, c, lane);
    }
}

// U06d-3 launcher: launch_qlinear_pair's M == 1 selection (same NC rule) with N1 == N2 == I, I % 64 == 0, then the
// fused silu_mul_quant of [I] into a2 / xs2 / asum2 (cnt: I / 64 zeroed ints, left zeroed). false = nothing launched
// (the caller runs pair + silu_mul_quant): M != 1, any launch_qlinear_pair refusal, N1 != N2, I % 64, or an NC the
// fused kernel does not instantiate.
bool launch_qlinear_pair_silu_quant(int bits1, int bits2, const int32_t* a, const float* xs, const int32_t* asum,
                                    const uint32_t* qw1, const __half* sc1, const __half* of1, const __half* b1,
                                    __half* y1, int N1, const uint32_t* qw2, const __half* sc2, const __half* of2,
                                    const __half* b2, __half* y2, int N2, int M, int K1, int K2, int group1, int group2,
                                    __half* m, int32_t* a2, float* xs2, int32_t* asum2, int* cnt, bool rot,
                                    cudaStream_t st) {
    static const bool on = [] { const char* e = std::getenv("CARTHAGE_GEMV_PAIR"); return !(e && !strcmp(e, "0")); }();
    if (!on || M != 1 || !cnt || bits1 != bits2 || K1 != K2 || group1 != group2 || (bits1 != 4 && bits1 != 8) ||
        gemv_variant() < 2 || N1 != N2 || N1 % QCHUNK)
        return false;
    const int gv = gemv_variant(), bits = bits1, group = group1, K = K1, N = N1 + N2;
    int nc = (gv != 2 && M > 4 && M <= 8) ? 4 : 2;  // launch_qlinear_pair's rule (M == 1: 2, or 1 below)
    const int sms = checked_device_sms();
    static const bool nc1_on = [] { const char* e = std::getenv("CARTHAGE_GEMV_NC1"); return !(e && !strcmp(e, "0")); }();
    if (nc1_on && nc == 2 && M <= 2 && (N + 63) / 64 < 2 * sms) nc = 1;
    if (nc != 1 && nc != 2) return false;
    const int cb = 32 * nc;
    dim3 block(32, GEMV_KS), grid((N1 + cb - 1) / cb + (N2 + cb - 1) / cb);
#define QS(B, NCV, R) do { CS2_ONCE(qgemv2_pair_silu_quant_kernel<B, NCV, R>); \
                          qgemv2_pair_silu_quant_kernel<B, NCV, R><<<grid, block, 0, st>>>(a, xs, asum, qw1, sc1, of1, b1, y1, N1, K, group, \
                          qw2, sc2, of2, b2, y2, N2, m, a2, xs2, asum2, cnt); } while (0)
    if (bits == 4) { if (nc == 1) { if (rot) QS(4, 1, true); else QS(4, 1, false); } else { if (rot) QS(4, 2, true); else QS(4, 2, false); } }
    else           { if (nc == 1) { if (rot) QS(8, 1, true); else QS(8, 1, false); } else { if (rot) QS(8, 2, true); else QS(8, 2, false); } }
#undef QS
    return true;
}

// TRI1/TRI2: Q + K (W4, NC 2) and V (W8 or W4, NC 1) of one quantised activation in one M = 1 launch.
// Each block runs the body of its own matrix with the same template arguments as that matrix's separate launch, so the
// per-column math and order are unchanged (native/test_gemv_ref.cu: byte-identical to the pair + V launches).
// NCQK (N5 G165): q / k's columns per thread, the separate pair's NC - 1 where q + k are too narrow for 2 blocks per SM
// at 64 columns (the 0.5B: 896 + 128), else 2.
// the shipped symbol (q / k at NC 2) keeps its name and SASS; G165's q / k at NC 1 is its own symbol
#define TRI_PARAMS \
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum, \
    const uint32_t* __restrict__ qw1, const __half* __restrict__ sc1, const __half* __restrict__ of1, \
    const __half* __restrict__ b1, __half* __restrict__ y1, int N1, \
    const uint32_t* __restrict__ qw2, const __half* __restrict__ sc2, const __half* __restrict__ of2, \
    const __half* __restrict__ b2, __half* __restrict__ y2, int N2, \
    const uint32_t* __restrict__ qw3, const __half* __restrict__ sc3, const __half* __restrict__ of3, \
    const __half* __restrict__ b3, __half* __restrict__ y3, int N3, int K, int group
#define TRI_ARGS a, xs, asum, qw1, sc1, of1, b1, y1, N1, qw2, sc2, of2, b2, y2, N2, qw3, sc3, of3, b3, y3, N3, K, group
template <int B3, int NCQK>
__device__ __forceinline__ void qgemv2_tri_body(TRI_PARAMS) {
    constexpr int cb = 32 * NCQK;
    const int nb1 = (N1 + cb - 1) / cb, nb2 = (N2 + cb - 1) / cb;
    const int bx = blockIdx.x;
    if (bx < nb1) qgemv2_body<4, 1, NCQK, false>(a, xs, asum, qw1, sc1, of1, b1, y1, 1, N1, K, group, bx);
    else if (bx < nb1 + nb2) qgemv2_body<4, 1, NCQK, false>(a, xs, asum, qw2, sc2, of2, b2, y2, 1, N2, K, group, bx - nb1);
    else qgemv2_body<B3, 1, 1, false>(a, xs, asum, qw3, sc3, of3, b3, y3, 1, N3, K, group, bx - nb1 - nb2);
}

template <int B3>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_tri_kernel(TRI_PARAMS) { qgemv2_tri_body<B3, 2>(TRI_ARGS); }
template <int B3>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_tri_nc1_kernel(TRI_PARAMS) { qgemv2_tri_body<B3, 1>(TRI_ARGS); }
#undef TRI_ARGS
#undef TRI_PARAMS

bool launch_qlinear_tri(int bits1, int bits2, int bits3, const int32_t* a, const float* xs, const int32_t* asum,
                        const uint32_t* qw1, const __half* sc1, const __half* of1, const __half* b1, __half* y1, int N1,
                        const uint32_t* qw2, const __half* sc2, const __half* of2, const __half* b2, __half* y2, int N2,
                        const uint32_t* qw3, const __half* sc3, const __half* of3, const __half* b3, __half* y3, int N3,
                        int M, int K1, int K2, int K3, int g1, int g2, int g3, cudaStream_t st) {
    static const bool on = [] { const char* e = std::getenv("CARTHAGE_TRI1"); return !(e && !strcmp(e, "0")); }();
    const int sms = checked_device_sms();
    static const bool nc1_on = [] { const char* e = std::getenv("CARTHAGE_GEMV_NC1"); return !(e && !strcmp(e, "0")); }();
    // only where the separate launches are exactly pair<4, MM 1, NC> and qgemv2<B3, 1, NC 1> (v: < 2 blocks per SM at
    // 64 columns); NC is launch_qlinear_pair's M == 1 rule on q + k (1 below 2 blocks per SM: G165). V's own launch
    // may run qgemv2_pf_kernel, whose bytes are the plain body's. CARTHAGE_TRI1=0 keeps the pair + V launches.
    if (!on || M != 1 || gemv_variant() != 2 || bits1 != 4 || bits2 != 4 || (bits3 != 4 && bits3 != 8) ||
        K1 != K2 || K1 != K3 || g1 != g2 || g1 != g3) return false;
    if ((N3 + 63) / 64 >= 2 * sms) return false;
    const int ncqk = nc1_on && (N1 + N2 + 63) / 64 < 2 * sms ? 1 : 2, cb = 32 * ncqk;
    // CARTHAGE_TRI1_NC1=0: refuse the q / k NC 1 case (the pre-G165 dispatch; A/B against master's exact launches)
    static const bool nc1_tri = [] { const char* e = std::getenv("CARTHAGE_TRI1_NC1"); return !(e && !strcmp(e, "0")); }();
    if (ncqk == 1 && !nc1_tri) return false;
    dim3 block(32, GEMV_KS), grid((N1 + cb - 1) / cb + (N2 + cb - 1) / cb + (N3 + 31) / 32);
#define TRI(KERNEL) KERNEL<<<grid, block, 0, st>>>(a, xs, asum, qw1, sc1, of1, b1, y1, N1, qw2, sc2, of2, b2, y2, N2, \
                                                 qw3, sc3, of3, b3, y3, N3, K1, g1)
    if (bits3 == 4) { if (ncqk == 1) TRI(qgemv2_tri_nc1_kernel<4>); else TRI(qgemv2_tri_kernel<4>); }
    else            { if (ncqk == 1) TRI(qgemv2_tri_nc1_kernel<8>); else TRI(qgemv2_tri_kernel<8>); }
#undef TRI
    return true;
}

// TRW1 (2026-10-25): TRI1 plus the attention cache writer that used to follow it as its own launch (rope_kv_norm_kv1 /
// rope_kv_kv1 for the FP16 KV1 cache, rope_kv8 for KV8 / KV8V). Every block first runs exactly qgemv2_tri_kernel's
// GEMV. Then, per head, a self-resetting ticket (cnt: H q heads, KVH k heads, KVH v heads) elects the head's last block,
// which reads the head's y back through L2 and runs the writer's code for that head:
//   q / k: the per-head RMSNorm (rope_kv_norm_body's 256-thread order; NORM) written back in place, then RoPE; q goes
//          to qo, k to the cache row (fp16 KV1 layout, or rope_kv8's warp-0 INT8 quantisation for KV8);
//   v:     KV8 / KV8V: rope_kv8's warp-1 INT8 quantisation. The FP16 cache needs no ticket: each V block copies its
//          own 32 columns into the KV1 row.
// Same values, same expressions as the separate writer; byte identity TESTED in native/test_kv8_ref.cu. KM: 0 FP16
// KV1 cache, 1 KV8 (INT8 K and V), 2 KV8V (fp16 K, INT8 V). One row (M = 1). vfirst: blocks [0, nb3) are V's.
template <int B3, bool NORM, int KM>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_tri_rope_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw1, const __half* __restrict__ sc1, const __half* __restrict__ of1,
    const __half* __restrict__ b1, __half* __restrict__ y1, int N1,
    const uint32_t* __restrict__ qw2, const __half* __restrict__ sc2, const __half* __restrict__ of2,
    const __half* __restrict__ b2, __half* __restrict__ y2, int N2,
    const uint32_t* __restrict__ qw3, const __half* __restrict__ sc3, const __half* __restrict__ of3,
    const __half* __restrict__ b3, __half* __restrict__ y3, int N3, int K, int group,
    const __half* __restrict__ qn, const __half* __restrict__ kn, float eps, const __half* __restrict__ cosT,
    const __half* __restrict__ sinT, const int64_t* __restrict__ slot, const int64_t* __restrict__ pos,
    __half* __restrict__ qo, void* __restrict__ kc, void* __restrict__ vc, __half* __restrict__ ksc,
    __half* __restrict__ vsc, int H, int KVH, int D, int L, int* __restrict__ cnt, int vfirst) {
    const int nb1 = (N1 + 63) / 64, nb2 = (N2 + 63) / 64, nb3 = (N3 + 31) / 32;
    const int bx = !vfirst ? (int)blockIdx.x : (int)blockIdx.x < nb3 ? blockIdx.x + nb1 + nb2 : blockIdx.x - nb3;
    const int seg = bx < nb1 ? 0 : bx < nb1 + nb2 ? 1 : 2;  // q, k, v
    const int lb = seg == 0 ? bx : seg == 1 ? bx - nb1 : bx - nb1 - nb2;
    if (seg == 0) qgemv2_body<4, 1, 2, false>(a, xs, asum, qw1, sc1, of1, b1, y1, 1, N1, K, group, lb);
    else if (seg == 1) qgemv2_body<4, 1, 2, false>(a, xs, asum, qw2, sc2, of2, b2, y2, 1, N2, K, group, lb);
    else qgemv2_body<B3, 1, 1, false>(a, xs, asum, qw3, sc3, of3, b3, y3, 1, N3, K, group, lb);

    const int cols = seg == 2 ? 32 : 64, head = lb * cols / D, lane = threadIdx.x;
    const int64_t p = pos[0];
    const size_t r = ((size_t)slot[0] * KVH + head) * L + p;  // k / v: the cache row
    if (KM == 0 && seg == 2) {  // FP16 V: this block's columns, each read back by the thread that wrote it
        if (threadIdx.y == 0) {
            const int c = lb * 32 + lane;
            static_cast<__half*>(vc)[r * D + kv1_col(c - head * D, D)] = y3[c];
        }
        return;
    }
    __shared__ int s_last;
    __threadfence();  // this block's y stores are device-visible before its ticket
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        int* t = cnt + (seg == 0 ? head : seg == 1 ? H + head : H + KVH + head);
        const bool last = atomicAdd(t, 1) == D / cols - 1;
        if (last) atomicExch(t, 0);  // self-reset: the launch leaves every counter at 0
        s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();  // acquire: the head's other blocks' y columns are read after the ticket
    const int n = D >> 5;
    if (seg == 2) {  // KV8 / KV8V V row: rope_kv8_kernel's warp 1
        if (threadIdx.y != 0) return;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < n) v[i] = __half2float(__ldcg(y3 + (size_t)head * D + lane + 32 * i));
        quant_vals_warp(v, D, static_cast<int8_t*>(vc) + r * D, vsc + r * (D / KV8_GROUP));
        return;
    }
    const bool is_q = seg == 0;
    const int tid = threadIdx.y * 32 + lane;
    __half* xr = (is_q ? y1 : y2) + (size_t)head * D;
    __shared__ __half xh[256];  // the head row after the norm
    if (NORM) {  // rope_kv_norm_body's per-head RMSNorm (256 threads), written back in place as it does
        const __half* w = is_q ? qn : kn;
        float sm = 0.f;
        for (int k = tid; k < D; k += 256) {
            const float v = __half2float(__ldcg(xr + k));
            sm += v * v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, o);
        __shared__ __align__(16) float part[8];  // 16B: the vectorized LDS.128 must not over-read a neighbour
        if (lane == 0) part[threadIdx.y] = sm;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += part[i];
        const float rn = rsqrtf(tot / (float)D + eps);
        for (int k = tid; k < D; k += 256) {
            const __half v = __hmul(__float2half(__half2float(__ldcg(xr + k)) * rn), w[k]);
            xr[k] = v;
            xh[k] = v;
        }
    } else {
        for (int k = tid; k < D; k += 256) xh[k] = __ldcg(xr + k);
    }
    __syncthreads();
    const int half = D / 2;
    const __half* cr = cosT + p * D;
    const __half* sr = sinT + p * D;
    if (KM == 1 && !is_q) {  // KV8 K row: rope_kv8_kernel's warp 0 (rope in registers, then quantise)
        if (threadIdx.y != 0) return;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < n) {
                const int d = lane + 32 * i;
                const __half rot = d < half ? __hneg(xh[d + half]) : xh[d - half];
                const __half a0 = __float2half(__half2float(xh[d]) * __half2float(cr[d]));
                const __half b0 = __float2half(__half2float(rot) * __half2float(sr[d]));
                v[i] = __half2float(__float2half(__half2float(a0) + __half2float(b0)));
            }
        quant_vals_warp(v, D, static_cast<int8_t*>(kc) + r * D, ksc + r * (D / KV8_GROUP));
        return;
    }
    for (int d = tid; d < D; d += 256) {  // rope_kv_norm_body's RoPE loop
        const __half x = xh[d];
        const __half rot = d < half ? __hneg(xh[d + half]) : xh[d - half];
        const __half a0 = __float2half(__half2float(x) * __half2float(cr[d]));
        const __half b0 = __float2half(__half2float(rot) * __half2float(sr[d]));
        const __half y = __float2half(__half2float(a0) + __half2float(b0));
        if (is_q) qo[(size_t)head * D + d] = y;
        else static_cast<__half*>(kc)[r * D + kv1_col(d, D)] = y;
    }
}

// TRW1 launcher: launch_qlinear_tri's rule plus N1 = H D, N2 = N3 = KVH D, D % 64 == 0, D <= 256 (KV8 / KV8V: D 64 or
// 128, as launch_rope_kv8), both or neither norm weight. kmode: 0 FP16 KV1 cache, 1 KV8, 2 KV8V. cnt: H + 2 KVH zeroed ints, left zeroed. false = nothing
// launched (the caller runs tri + the writer).
bool launch_qlinear_tri_rope(int bits1, int bits2, int bits3, const int32_t* a, const float* xs, const int32_t* asum,
                             const uint32_t* qw1, const __half* sc1, const __half* of1, const __half* b1, __half* y1,
                             int N1, const uint32_t* qw2, const __half* sc2, const __half* of2, const __half* b2,
                             __half* y2, int N2, const uint32_t* qw3, const __half* sc3, const __half* of3,
                             const __half* b3, __half* y3, int N3, int M, int K1, int K2, int K3, int g1, int g2, int g3,
                             const __half* qn, const __half* kn, float eps, const __half* cosT, const __half* sinT,
                             const int64_t* slot, const int64_t* pos, __half* qo, void* kc, void* vc, __half* ksc,
                             __half* vsc, int H, int KVH, int D, int L, int kmode, int* cnt, cudaStream_t st) {
    static const bool on = [] { const char* e = std::getenv("CARTHAGE_TRI1"); return !(e && !strcmp(e, "0")); }();
    const int sms = checked_device_sms();
    if (!on || M != 1 || gemv_variant() != 2 || bits1 != 4 || bits2 != 4 || (bits3 != 4 && bits3 != 8) ||
        K1 != K2 || K1 != K3 || g1 != g2 || g1 != g3) return false;
    if ((N1 + N2 + 63) / 64 < 2 * sms || (N3 + 63) / 64 >= 2 * sms) return false;
    if (!cnt || D <= 0 || D % 64 || D > 256 || N1 != H * D || N2 != KVH * D || N3 != KVH * D || !qn != !kn ||
        kmode < 0 || kmode > 2 || (kmode && (!vsc || (kmode == 1 && !ksc) || (D != 64 && D != 128))))
        return false;
    const dim3 block(32, GEMV_KS), grid((N1 + 63) / 64 + (N2 + 63) / 64 + (N3 + 31) / 32);
    // INT8 V: the V blocks run first, so their quantising tails overlap the q / k GEMV instead of ending the launch
    // (KV8V at context 128: x1.010 paired); the FP16 V copy has no tail and keeps q, k, v order (V first: x0.996)
    const int vfirst = kmode != 0;
#define TRW(B, NM, KMD) do { CS2_ONCE(qgemv2_tri_rope_kernel<B, NM, KMD>); \
        qgemv2_tri_rope_kernel<B, NM, KMD><<<grid, block, 0, st>>>(a, xs, asum, qw1, sc1, of1, b1, y1, \
        N1, qw2, sc2, of2, b2, y2, N2, qw3, sc3, of3, b3, y3, N3, K1, g1, qn, kn, eps, cosT, sinT, slot, pos, qo, kc, vc, \
        ksc, vsc, H, KVH, D, L, cnt, vfirst); } while (0)
#define TRWK(B, NM) { if (kmode == 0) TRW(B, NM, 0); else if (kmode == 1) TRW(B, NM, 1); else TRW(B, NM, 2); }
#define TRWN(B) { if (qn) TRWK(B, true) else TRWK(B, false) }
    if (bits3 == 4) TRWN(4) else TRWN(8)
#undef TRWN
#undef TRWK
#undef TRW
    return true;
}

