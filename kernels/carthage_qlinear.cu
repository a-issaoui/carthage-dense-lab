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
#include <string>
#include "carthage_qlinear_opts.h"

#define QCHUNK 64  // asum granularity; group must be a multiple of this

static int checked_device_sms() {
    int device = 0, sms = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (e != cudaSuccess || sms < 1)
        throw std::runtime_error(std::string("query CUDA SM count: ") + cudaGetErrorString(e));
    return sms;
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
// Weight word -> two dp4a operands (4 x int8 each) covering 8 consecutive k (W4) / one operand (W8)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void w4_unpack(uint32_t w, int32_t& lo, int32_t& hi) {
    lo = (int32_t)(w & 0x0F0F0F0Fu);
    hi = (int32_t)((w >> 4) & 0x0F0F0F0Fu);
}

// One format contract for every CUDA path: W4 without an offsets tensor is signed symmetric W4,
// encoded as unsigned nibbles q = signed_q + 8, so w = scale * (q - 8). W8 without offsets remains
// signed int8 with zero offset. Existing asymmetric W4 artifacts always carry offsets; the loader
// rejects missing metadata for every other bit width. Keep this helper shared by GEMV and GEMM so
// decode and prefill cannot silently interpret the same serialized tensor differently.
template <int BITS>
__device__ __forceinline__ float qweight_offset(const __half* offsets, size_t i, float scale) {
    return offsets ? __half2float(offsets[i]) : (BITS == 4 ? -8.f * scale : 0.f);
}

// ---------------------------------------------------------------------------
// Decode / verify GEMV, M <= GEMV_MAXM rows. Block = 32 columns x KS k-slices (split-K over groups), shared reduce.
// ---------------------------------------------------------------------------
#define GEMV_KS 8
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

// Same GEMV with 2 output columns per thread (lane and lane + 32 of a 64-column block): each row's activation /
// scale loads serve both columns, halving the per-row load instructions. Per column, the accumulation (groups over
// the k-slices, chunks in order, the same float expressions, the same shared reduce) is identical to qgemv_kernel.
// Bit-identity rests on the pinned __fmaf_rn / __fmul_rn accumulation and is TESTED against a defined-order reference
// for every instantiation the engine contains (tests/test_gemv_nc_exact.py), not on the shared source (B12).
// FULL (step 5.2c C2): M == MM is known at compile time - the per-row guard disappears, so the scheduler can
// interleave the rows' instructions (a full 8-row tile was 8 basic blocks). Each row's arithmetic is unchanged.
// The body works on column block bx of one matrix: qgemv2_kernel passes blockIdx.x, qgemv2_pair_kernel (M1) the
// block's index inside the matrix it serves.
template <int BITS, int MM, int NC, bool FULL, int KS = GEMV_KS, bool PREFETCH_W4 = false>
__device__ __forceinline__ void qgemv2_body(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K, int group, int bx) {
    // NC output columns per thread (lane + 32 i of a 32*NC-column block); per column the math and order are those
    // of qgemv_kernel (bit-identical: pinned intrinsics + reference test, see above)
    constexpr int K_PER_WORD = (BITS == 4) ? 8 : 4;
    const int base = bx * 32 * NC + threadIdx.x;
    const int ty = threadIdx.y;
    const int ngroups = K / group, words_per_group = group / K_PER_WORD, chunks_per_group = group / QCHUNK;
    const int kwords = K / 4, nchunks = K / QCHUNK;
    float acc[NC][MM];
#pragma unroll
    for (int i = 0; i < NC; ++i)
#pragma unroll
        for (int m = 0; m < MM; ++m) acc[i][m] = 0.f;
    // multi-row passes: each warp stages its group's activations (all rows) in shared memory once, instead of every
    // thread fetching them per row and chunk through the global / L1 path (Nsight: 8-row passes stalled ~60% of issue
    // cycles on those loads). Same values, same math, same order (staging moves data only; tested via the reference). Groups <= 128 (2 chunks of 64).
    // the staging buffers (main loop) and the reduce buffer (after it) share one shared-memory block
    constexpr bool STAGE = MM > 1;
    constexpr int SM_ACT = STAGE ? KS * MM * 8 * 16 : 16, SM_F = STAGE ? KS * MM * 2 * 4 : 4;
    constexpr int SM_RED = KS * MM * 32 * NC * 4;
    constexpr int SM_BYTES = (SM_ACT + 2 * SM_F) > SM_RED ? (SM_ACT + 2 * SM_F) : SM_RED;
    __shared__ __align__(16) unsigned char smem[SM_BYTES];
    auto s_act = reinterpret_cast<int4 (*)[STAGE ? MM : 1][8]>(smem);                   // [warp][row][128 bytes]
    auto s_xs = reinterpret_cast<float (*)[STAGE ? MM : 1][2]>(smem + SM_ACT);
    auto s_as = reinterpret_cast<float (*)[STAGE ? MM : 1][2]>(smem + SM_ACT + SM_F);
    const bool stage = STAGE && chunks_per_group <= 2;
    // every lane runs the loop (the staging syncs are warp-wide; lanes past N load zeros and never store): with the
    // old "if (base < N)" around it, a width that is not a multiple of 64 hung the warp at __syncwarp
    {
        for (int g = ty; g < ngroups; g += KS) {
            if (stage) {
                __syncwarp();
                for (int t = threadIdx.x; t < M * 4 * chunks_per_group; t += 32) {
                    const int m = t / (4 * chunks_per_group), w = t % (4 * chunks_per_group);
                    s_act[ty][m][w] = reinterpret_cast<const int4*>(a + (size_t)m * kwords + (size_t)g * chunks_per_group * 16)[w];
                }
                for (int t = threadIdx.x; t < M * chunks_per_group; t += 32) {
                    const int m = t / chunks_per_group, c = t % chunks_per_group;
                    s_xs[ty][m][c] = xs[(size_t)m * nchunks + g * chunks_per_group + c];
                    s_as[ty][m][c] = (float)asum[(size_t)m * nchunks + g * chunks_per_group + c];
                }
                __syncwarp();
            }
            float sc[NC], of[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int col = base + 32 * i;
                sc[i] = col < N ? __half2float(scales[(size_t)g * N + col]) : 0.f;
                of[i] = col < N ? qweight_offset<BITS>(offsets, (size_t)g * N + col, sc[i]) : 0.f;
            }
            constexpr int WPC = QCHUNK / K_PER_WORD;
            for (int c = 0; c < chunks_per_group; ++c) {
                const int w0 = g * words_per_group + c * WPC;
                const int ch = g * chunks_per_group + c;
                // GP1 research path: the gate/up SourceCounters capture attributes 98.4% of long-scoreboard and
                // 100% of LG-throttle samples to this GEMV body.  Separate the coalesced packed-weight loads from
                // their unpack/DP4A consumers to increase load-to-use distance without changing integer or FP32
                // association.  This is instantiated only by a distinct opt-in kernel below; all existing bodies
                // retain the original branch and SASS contract.
                if constexpr (PREFETCH_W4) {
                    static_assert(BITS == 4 && MM == 1 && NC == 2 && KS == GEMV_KS,
                                  "GP1 is the one-row W4 NC2 gate/up experiment");
                    uint32_t raw[NC][WPC];
#pragma unroll
                    for (int j = 0; j < WPC; ++j)
#pragma unroll
                        for (int i = 0; i < NC; ++i) {
                            const int col = base + 32 * i;
                            raw[i][j] = col < N ? qw[(size_t)(w0 + j) * N + col] : 0u;
                        }
                    const int4* ap = reinterpret_cast<const int4*>(a + (size_t)ch * 16);
                    const int4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
                    const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                            a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
                    const float xsv = xs[ch];
                    const float as = (float)asum[ch];
#pragma unroll
                    for (int i = 0; i < NC; ++i) {
                        int isum = 0;
#pragma unroll
                        for (int j = 0; j < WPC; ++j) {
                            int32_t lo, hi;
                            w4_unpack(raw[i][j], lo, hi);
                            isum = __dp4a(av[2 * j], lo, isum);
                            isum = __dp4a(av[2 * j + 1], hi, isum);
                        }
                        acc[i][0] = __fmaf_rn(xsv,
                                              __fmaf_rn(sc[i], (float)isum, __fmul_rn(of[i], as)), acc[i][0]);
                    }
                } else {
                    int32_t wq[NC][16];
#pragma unroll
                    for (int j = 0; j < WPC; ++j)
#pragma unroll
                        for (int i = 0; i < NC; ++i) {
                            const int col = base + 32 * i;
                            const uint32_t x = col < N ? qw[(size_t)(w0 + j) * N + col] : 0u;
                            if (BITS == 4) w4_unpack(x, wq[i][2 * j], wq[i][2 * j + 1]);
                            else wq[i][j] = (int32_t)x;
                        }
#pragma unroll
                    for (int m = 0; m < MM; ++m) {
                        if (MM == 1 || FULL || m < M) {
                        // step 5.2c (O19): two explicit paths - one pointer that may be shared OR global forced
                        // GENERIC loads (SASS: 32 LD in the 8-row build); same values, same arithmetic. MM >= 8
                        // only: diagnostic A/B 2026-10-05 gained 2.5% at 8 rows / 6% at 16 but cost 2.6% at 4
                        int4 a0, a1, a2, a3;
                        if (MM < 8) {
                            const int4* ap = stage ? &s_act[ty][m][c * 4]
                                                   : reinterpret_cast<const int4*>(a + (size_t)m * kwords + (size_t)ch * 16);
                            a0 = ap[0]; a1 = ap[1]; a2 = ap[2]; a3 = ap[3];
                        } else if (stage) {
                            a0 = s_act[ty][m][c * 4]; a1 = s_act[ty][m][c * 4 + 1];
                            a2 = s_act[ty][m][c * 4 + 2]; a3 = s_act[ty][m][c * 4 + 3];
                        } else {
                            const int4* gp = reinterpret_cast<const int4*>(a + (size_t)m * kwords + (size_t)ch * 16);
                            a0 = gp[0]; a1 = gp[1]; a2 = gp[2]; a3 = gp[3];
                        }
                            const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                                    a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
                            const float xsv = stage ? s_xs[ty][m][c] : xs[(size_t)m * nchunks + ch];
                            const float as = stage ? s_as[ty][m][c] : (float)asum[(size_t)m * nchunks + ch];
#pragma unroll
                            for (int i = 0; i < NC; ++i) {
                                int isum = 0;
#pragma unroll
                                for (int j = 0; j < 16; ++j) isum = __dp4a(av[j], wq[i][j], isum);
                            // contraction pinned explicitly (step 5.2b-3, gate run 3): left to the compiler, NC=1
                            // fused sc*isum and rounded of*as while NC=2 did the opposite, so offset (GPTQ) models
                            // differed by one rounding. This is the form every NC=2 instantiation compiled to.
                                acc[i][m] = __fmaf_rn(xsv, __fmaf_rn(sc[i], (float)isum, __fmul_rn(of[i], as)), acc[i][m]);
                            }
                        }
                    }
                }
            }
        }
    }
    if (STAGE) __syncthreads();  // every warp is done with the staging buffers before they become the reduce buffer
    auto red = reinterpret_cast<float (*)[MM][32 * NC]>(smem);
#pragma unroll
    for (int i = 0; i < NC; ++i)
#pragma unroll
        for (int m = 0; m < MM; ++m) red[ty][m][threadIdx.x + 32 * i] = acc[i][m];
    __syncthreads();
    if (ty == 0) {
        for (int i = 0; i < NC; ++i) {
            const int col = base + 32 * i;
            if (col >= N) continue;
            for (int m = 0; m < M; ++m) {
                float v = 0.f;
#pragma unroll
                for (int t = 0; t < KS; ++t) v += red[t][m][threadIdx.x + 32 * i];
                if (bias) v += __half2float(bias[col]);
                y[(size_t)m * N + col] = __float2half(v);
            }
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

// HA1: exact one-row W4 head GEMV plus greedy argmax. qgemv2_body still writes every fp16 logit, so callers that
// need sampling or diagnostics retain the ordinary full-logits contract. Once the body has completed, warp 0 reads
// the same fp16 values it just wrote and emits one winner per 64-column block. A self-resetting last-block ticket is
// the grid-wide barrier; its winner reduces those block winners and writes the final token id. Thus greedy decode
// avoids the two standalone argmax kernels and their second pass over ~300 KiB of logits. Ties select the lowest id,
// exactly as native/ops.cu. This is a distinct symbol so the certified generic qgemv2 SASS remains available for A/B.
__device__ __forceinline__ void head_am_take(float& bv, int& bi, float v, int i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

template <int NC, int KS = GEMV_KS>
__global__ void __launch_bounds__(32 * KS) qgemv2_head_argmax_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int N, int K, int group,
    float* __restrict__ pv, int* __restrict__ pi, int32_t* __restrict__ out, int* __restrict__ ticket) {
    qgemv2_body<4, 1, NC, false, KS>(a, xs, asum, qw, scales, offsets, bias, y, 1, N, K, group, blockIdx.x);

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
        if (lane == 0) out[0] = bi;
    }
}

// HA2: group >= 256 leaves at most four of qgemv2_body's eight group-assigned warps active. The head has K=1024,
// hence exactly 16 independent 64-value chunks. Spread those chunks over all eight warps, retain each chunk's inner
// (scale * integer dot + offset * activation sum), then have warp 0 replay the ORIGINAL arithmetic order: FMA chunks
// within a group, followed by the eight-way group reduction (inactive group lanes contribute +0). This restores load
// parallelism while remaining byte-identical to qgemv2_body, rather than silently changing its fp32 association.
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_head_argmax_largegroup_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int N, int group,
    float* __restrict__ pv, int* __restrict__ pi, int32_t* __restrict__ out, int* __restrict__ ticket) {
    constexpr int NC = 2, K = 1024, NCH = K / QCHUNK;
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int base = (int)blockIdx.x * 32 * NC + lane;
    const int cpg = group / QCHUNK, ngroups = K / group;
    __shared__ float inner[NCH][32 * NC];

    for (int ch = warp; ch < NCH; ch += GEMV_KS) {
        const int g = ch / cpg;
        const int4* ap = reinterpret_cast<const int4*>(a + ch * 16);
        const int4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
        const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int col = base + 32 * i;
            float z = 0.f;
            if (col < N) {
                const float s = __half2float(scales[(size_t)g * N + col]);
                const float off = qweight_offset<4>(offsets, (size_t)g * N + col, s);
                int isum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int32_t lo, hi;
                    w4_unpack(qw[(size_t)(ch * 8 + j) * N + col], lo, hi);
                    isum = __dp4a(av[2 * j], lo, isum);
                    isum = __dp4a(av[2 * j + 1], hi, isum);
                }
                z = __fmaf_rn(s, (float)isum, __fmul_rn(off, (float)asum[ch]));
            }
            inner[ch][lane + 32 * i] = z;
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int col = base + 32 * i;
            if (col >= N) continue;
            float v = 0.f;
#pragma unroll
            for (int t = 0; t < GEMV_KS; ++t) {
                float acc = 0.f;
                if (t < ngroups) {
#pragma unroll
                    for (int c = 0; c < NCH; ++c)
                        if (c / cpg == t) acc = __fmaf_rn(xs[c], inner[c][lane + 32 * i], acc);
                }
                v += acc;
            }
            if (bias) v += __half2float(bias[col]);
            y[col] = __float2half(v);
        }
    }
    __syncthreads();

    if (warp == 0) {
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
    for (int p = tid; p < (int)gridDim.x; p += 32 * GEMV_KS)
        head_am_take(best, bi, __ldcg(pv + p), __ldcg(pi + p));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffff, best, o);
        const int oi = __shfl_down_sync(0xffffffff, bi, o);
        head_am_take(best, bi, ov, oi);
    }
    __shared__ float warp_v[GEMV_KS];
    __shared__ int warp_i[GEMV_KS];
    if (lane == 0) { warp_v[warp] = best; warp_i[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        best = lane < GEMV_KS ? warp_v[lane] : -FLT_MAX;
        bi = lane < GEMV_KS ? warp_i[lane] : INT_MAX;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffff, best, o);
            const int oi = __shfl_down_sync(0xffffffff, bi, o);
            head_am_take(best, bi, ov, oi);
        }
        if (lane == 0) out[0] = bi;
    }
}

bool launch_qlinear_head_argmax(int bits, const int32_t* a, const float* xs, const int32_t* asum,
                                const uint32_t* qw, const __half* scales, const __half* offsets,
                                const __half* bias, __half* y, int N, int K, int group, float* pv, int* pi,
                                int32_t* out, int* ticket, const HeadArgmaxOpts& opts, cudaStream_t st) {
    const int nc = opts.nc == 4 ? 4 : 2;
    const int blocks = (N + 32 * nc - 1) / (32 * nc);
    // Engine argmax scratch has 64 * 64 = 4096 entries. Other formats and larger vocabularies retain launch_argmax.
    if (bits != 4 || K % group || group % QCHUNK || blocks < 1 || blocks > 4096 || !pv || !pi || !out || !ticket)
        return false;
    const bool chunk_split = opts.chunk_split;  // HA2 research path: group-256/512 regress badly
    const bool active_warps = opts.active_warps;
    if (chunk_split && nc == 2 && K == 1024 && group >= 256)
        qgemv2_head_argmax_largegroup_kernel<<<blocks, dim3(32, GEMV_KS), 0, st>>>(a, xs, asum, qw, scales, offsets,
                                                                                  bias, y, N, group, pv, pi, out,
                                                                                  ticket);
    // HA3 research path: the ordinary group-split body assigns one warp to each group. For K=1024 and group >= 256,
    // 8-warps/block schedules 4, 6, or 7 warps that only write +0 into the reduction. Launching exactly ngroups warps
    // removes those empty warps without changing group ownership or any useful warp's FMA sequence. Keep this opt-in:
    // fewer resident warps can reduce latency hiding even though the arithmetic and serialized format are unchanged.
    else if (active_warps && K == 1024 && group == 256) {
        if (nc == 4)
            qgemv2_head_argmax_kernel<4, 4><<<blocks, dim3(32, 4), 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                           N, K, group, pv, pi, out, ticket);
        else
            qgemv2_head_argmax_kernel<2, 4><<<blocks, dim3(32, 4), 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                           N, K, group, pv, pi, out, ticket);
    } else if (active_warps && K == 1024 && group == 512) {
        if (nc == 4)
            qgemv2_head_argmax_kernel<4, 2><<<blocks, dim3(32, 2), 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                           N, K, group, pv, pi, out, ticket);
        else
            qgemv2_head_argmax_kernel<2, 2><<<blocks, dim3(32, 2), 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                           N, K, group, pv, pi, out, ticket);
    } else if (active_warps && K == 1024 && group == 1024) {
        if (nc == 4)
            qgemv2_head_argmax_kernel<4, 1><<<blocks, dim3(32, 1), 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                           N, K, group, pv, pi, out, ticket);
        else
            qgemv2_head_argmax_kernel<2, 1><<<blocks, dim3(32, 1), 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                           N, K, group, pv, pi, out, ticket);
    }
    else if (nc == 4)
        qgemv2_head_argmax_kernel<4><<<blocks, dim3(32, GEMV_KS), 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                          N, K, group, pv, pi, out, ticket);
    else
        qgemv2_head_argmax_kernel<2><<<blocks, dim3(32, GEMV_KS), 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                          N, K, group, pv, pi, out, ticket);
    return true;
}

static int gemv_variant();

// Phase-D research switch.  The production default remains the existing automatic
// NC rule.  CARTHAGE_PAIR_NC=1 or 2 forces the column count only for pair kernels,
// allowing a clean A/B of more blocks/lower register live-ranges versus the NC=2
// production geometry.  Invalid values deliberately fall back to auto.
static int pair_nc_override() {
    static const int value = [] {
        const char* e = std::getenv("CARTHAGE_PAIR_NC");
        if (!e) return 0;
        const int v = std::atoi(e);
        return v == 1 || v == 2 ? v : 0;
    }();
    return value;
}

// RB1: the N=1024 residual projections otherwise launch 32 equal 32-column blocks on 14 SMs (14 + 14 + a four-block
// tail). This mapping launches exactly 28 blocks: every block owns 32 primary columns and four or five of the final
// 128 columns. Each individual column uses qgemv2_body's exact split-K arithmetic and reduction order; only ownership
// changes. The two complete 14-block waves remove the severe final-wave underfill without reducing useful threads in
// the first two waves.
__device__ __forceinline__ void qgemv_balanced1024_body(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int K, int group, int bx) {
    constexpr int N = 1024;
    const int lane = threadIdx.x, ty = threadIdx.y;
    const int extra_n = bx < 16 ? 5 : 4;
    const int col[2] = {bx * 32 + lane, 896 + (bx < 16 ? bx * 5 : 80 + (bx - 16) * 4) + lane};
    const bool active[2] = {true, lane < extra_n};
    const int ngroups = K / group, words_per_group = group / 8, chunks_per_group = group / QCHUNK;
    float acc[2] = {0.f, 0.f};

    for (int g = ty; g < ngroups; g += GEMV_KS) {
        float sc[2], of[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sc[i] = active[i] ? __half2float(scales[(size_t)g * N + col[i]]) : 0.f;
            of[i] = active[i] ? qweight_offset<4>(offsets, (size_t)g * N + col[i], sc[i]) : 0.f;
        }
        for (int c = 0; c < chunks_per_group; ++c) {
            const int w0 = g * words_per_group + c * 8;
            const int ch = g * chunks_per_group + c;
            int32_t wq[2][16];
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t w = active[i] ? qw[(size_t)(w0 + j) * N + col[i]] : 0u;
                    w4_unpack(w, wq[i][2 * j], wq[i][2 * j + 1]);
                }
            const int4* ap = reinterpret_cast<const int4*>(a + (size_t)ch * 16);
            const int4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
            const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                    a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int isum = 0;
#pragma unroll
                for (int j = 0; j < 16; ++j) isum = __dp4a(av[j], wq[i][j], isum);
                acc[i] = __fmaf_rn(xs[ch], __fmaf_rn(sc[i], (float)isum,
                                        __fmul_rn(of[i], (float)asum[ch])), acc[i]);
            }
        }
    }

    __shared__ float red[GEMV_KS][2][32];
#pragma unroll
    for (int i = 0; i < 2; ++i) red[ty][i][lane] = acc[i];
    __syncthreads();
    if (ty == 0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!active[i]) continue;
            float v = 0.f;
#pragma unroll
            for (int t = 0; t < GEMV_KS; ++t) v += red[t][i][lane];
            if (bias) v += __half2float(bias[col[i]]);
            y[col[i]] = __float2half(v);
        }
    }
}

// RB2: retain RB1's exact 28-block ownership, but process the primary and optional tail columns serially.  RB1 kept
// two complete unpack arrays live and made every lane execute the second DP4A chain on zero operands.  Here the tail
// path is lane-predicated and starts only after the primary unpack values are dead, allowing ptxas to reuse registers.
// The FMA tree of each individual output column remains identical to qgemv2_body.
__device__ __forceinline__ void qgemv_balanced1024_seq_body(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int K, int group, int bx) {
    constexpr int N = 1024;
    const int lane = threadIdx.x, ty = threadIdx.y;
    const int extra_n = bx < 16 ? 5 : 4;
    const int col0 = bx * 32 + lane;
    const int col1 = 896 + (bx < 16 ? bx * 5 : 80 + (bx - 16) * 4) + lane;
    const bool tail = lane < extra_n;
    const int ngroups = K / group, words_per_group = group / 8, chunks_per_group = group / QCHUNK;
    float acc0 = 0.f, acc1 = 0.f;

    for (int g = ty; g < ngroups; g += GEMV_KS) {
        const float sc0 = __half2float(scales[(size_t)g * N + col0]);
        const float of0 = qweight_offset<4>(offsets, (size_t)g * N + col0, sc0);
        float sc1 = 0.f, of1 = 0.f;
        if (tail) {
            sc1 = __half2float(scales[(size_t)g * N + col1]);
            of1 = qweight_offset<4>(offsets, (size_t)g * N + col1, sc1);
        }
        for (int c = 0; c < chunks_per_group; ++c) {
            const int w0 = g * words_per_group + c * 8;
            const int ch = g * chunks_per_group + c;
            const int4* ap = reinterpret_cast<const int4*>(a + (size_t)ch * 16);
            const int4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
            const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                    a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
            {
                int32_t wq[16];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    w4_unpack(qw[(size_t)(w0 + j) * N + col0], wq[2 * j], wq[2 * j + 1]);
                int isum = 0;
#pragma unroll
                for (int j = 0; j < 16; ++j) isum = __dp4a(av[j], wq[j], isum);
                acc0 = __fmaf_rn(xs[ch], __fmaf_rn(sc0, (float)isum,
                                       __fmul_rn(of0, (float)asum[ch])), acc0);
            }
            if (tail) {
                int32_t wq[16];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    w4_unpack(qw[(size_t)(w0 + j) * N + col1], wq[2 * j], wq[2 * j + 1]);
                int isum = 0;
#pragma unroll
                for (int j = 0; j < 16; ++j) isum = __dp4a(av[j], wq[j], isum);
                acc1 = __fmaf_rn(xs[ch], __fmaf_rn(sc1, (float)isum,
                                       __fmul_rn(of1, (float)asum[ch])), acc1);
            }
        }
    }

    __shared__ float red[GEMV_KS][2][32];
    red[ty][0][lane] = acc0;
    red[ty][1][lane] = acc1;
    __syncthreads();
    if (ty == 0) {
        float v0 = 0.f;
#pragma unroll
        for (int t = 0; t < GEMV_KS; ++t) v0 += red[t][0][lane];
        if (bias) v0 += __half2float(bias[col0]);
        y[col0] = __float2half(v0);
        if (tail) {
            float v1 = 0.f;
#pragma unroll
            for (int t = 0; t < GEMV_KS; ++t) v1 += red[t][1][lane];
            if (bias) v1 += __half2float(bias[col1]);
            y[col1] = __float2half(v1);
        }
    }
}

// ORF1: one-row W4 O projection followed by the residual add, RMSNorm and activation quantisation required by the
// MLP. Every GEMV block first completes qgemv2_body<4,1,1>. A self-resetting last-block ticket establishes that all
// blocks have finished reading the input quantisation and writing y before the winning block overwrites those same
// activation buffers with the next projection's quantisation. The tail is the K=1024 arithmetic of
// add_rms_norm_quant_reg_kernel, including its reduction order and fp16 roundings. This is deliberately a new symbol:
// the certified standalone qgemv2 and norm kernels remain unchanged for A/B tests.
template <bool ROT, int BALANCED = 0>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_resnorm_quant_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int K, int group, __half* __restrict__ x,
    const __half* __restrict__ nw, __half* __restrict__ h, int32_t* __restrict__ ao, float* __restrict__ xso,
    int32_t* __restrict__ aso, float eps, int* __restrict__ ticket) {
    constexpr int N = 1024, NPT = 4;
    // RI2 is a regular, two-output-column ILP experiment. Unlike RB1/RB2 it does not merely redistribute the
    // 128-column tail: every lane owns two independent packed-weight streams, while each output retains the exact
    // eight-slice accumulation/reduction order. Its 16-CTA grid is selected only by CARTHAGE_RES_ILP=2.
    if (BALANCED == 3) qgemv2_body<4, 1, 2, false>(a, xs, asum, qw, scales, offsets, bias, y, 1, N, K, group, blockIdx.x);
    else if (BALANCED == 1) qgemv_balanced1024_body(a, xs, asum, qw, scales, offsets, bias, y, K, group, blockIdx.x);
    else if (BALANCED == 2) qgemv_balanced1024_seq_body(a, xs, asum, qw, scales, offsets, bias, y, K, group, blockIdx.x);
    else qgemv2_body<4, 1, 1, false>(a, xs, asum, qw, scales, offsets, bias, y, 1, N, K, group, blockIdx.x);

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
    for (int c = (tid >> 5); c < N / QCHUNK; c += 8) {
        const int lane = tid & 31;
        const __half2 z = reinterpret_cast<const __half2*>(sy + c * QCHUNK)[lane];
        quantize_chunk_vals<ROT>(__low2float(z), __high2float(z), ao, xso, aso, N, 0, c, lane);
    }
}

// RP3: the realizable form of the proposed 96-column / 24-warp residual kernel.  Three independent eight-warp
// groups compute adjacent 32-column tiles inside one CTA.  The K-slice and FP32 reduction order for every output is
// identical to qgemv2_body.  ceil(1024/96) is 11 CTAs (not 14), so this tests additional in-CTA latency hiding while
// explicitly accepting that only 11 of TU117's 14 SMs receive a block.  The existing fused epilogue is executed by
// the first eight warps of the last-arriving CTA; every warp still participates in each block-wide barrier.
template <bool ROT>
__global__ void __launch_bounds__(32 * 24, 1) qgemv2_resnorm_ilp3_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int K, int group, __half* __restrict__ x,
    const __half* __restrict__ nw, __half* __restrict__ h, int32_t* __restrict__ ao, float* __restrict__ xso,
    int32_t* __restrict__ aso, float eps, int* __restrict__ ticket) {
    constexpr int N = 1024, NPT = 4;
    const int lane = threadIdx.x;
    const int tile = threadIdx.y / GEMV_KS;
    const int ks = threadIdx.y % GEMV_KS;
    const int col = blockIdx.x * 96 + tile * 32 + lane;
    const int ngroups = K / group, words_per_group = group / 8, chunks_per_group = group / QCHUNK;
    float acc = 0.f;
    for (int g = ks; g < ngroups; g += GEMV_KS) {
        const float sc = col < N ? __half2float(scales[(size_t)g * N + col]) : 0.f;
        const float of = col < N ? qweight_offset<4>(offsets, (size_t)g * N + col, sc) : 0.f;
        for (int c = 0; c < chunks_per_group; ++c) {
            const int w0 = g * words_per_group + c * 8;
            const int ch = g * chunks_per_group + c;
            int32_t wq[16];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t packed = col < N ? qw[(size_t)(w0 + j) * N + col] : 0u;
                w4_unpack(packed, wq[2 * j], wq[2 * j + 1]);
            }
            const int4* ap = reinterpret_cast<const int4*>(a + (size_t)ch * 16);
            const int4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
            const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                    a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
            int isum = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) isum = __dp4a(av[j], wq[j], isum);
            acc = __fmaf_rn(xs[ch], __fmaf_rn(sc, (float)isum,
                                   __fmul_rn(of, (float)asum[ch])), acc);
        }
    }

    __shared__ float red[3][GEMV_KS][32];
    red[tile][ks][lane] = acc;
    __syncthreads();
    if (ks == 0 && col < N) {
        float v = 0.f;
#pragma unroll
        for (int t = 0; t < GEMV_KS; ++t) v += red[tile][t][lane];
        if (bias) v += __half2float(bias[col]);
        y[col] = __float2half(v);
    }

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
    const bool epi = tid < 256;
    __shared__ __half sy[N];
    __shared__ __align__(16) float part[8];  // 16B: the vectorized LDS.128 must not over-read a neighbour (racecheck)
    __half xv[NPT], wv[NPT];
    float ss = 0.f;
    if (epi) {
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
            const int n = tid + 256 * i;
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
    }
    __syncthreads();
    if (epi) {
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
    }
    __syncthreads();
    if (epi) {
        for (int c = (tid >> 5); c < N / QCHUNK; c += 8) {
            const int qlane = tid & 31;
            const __half2 z = reinterpret_cast<const __half2*>(sy + c * QCHUNK)[qlane];
            quantize_chunk_vals<ROT>(__low2float(z), __high2float(z), ao, xso, aso, N, 0, c, qlane);
        }
    }
}

// SK1: split the eight existing, defined-order K slices across two 128-thread CTAs per 32 output columns.  Each
// partial is exactly the acc value that the corresponding warp writes to qgemv2_body's shared reduction.  The
// epilogue below reloads those FP32 values and adds t=0..7 in the same order, so this is byte-identical rather than a
// new floating-point association.  The 64-CTA grid is a research response to the 32-CTA residual kernel's measured
// SM-cycle imbalance and long-scoreboard stalls on 14-SM TU117.
__global__ void __launch_bounds__(32 * 4) qgemv2_resnorm_splitk_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    float* __restrict__ partial, int K, int group) {
    constexpr int N = 1024;
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int t = blockIdx.y * 4 + threadIdx.y;
    const int ngroups = K / group, words_per_group = group / 8, chunks_per_group = group / QCHUNK;
    float acc = 0.f;
    for (int g = t; g < ngroups; g += GEMV_KS) {
        const float sc = __half2float(scales[(size_t)g * N + col]);
        const float of = qweight_offset<4>(offsets, (size_t)g * N + col, sc);
        for (int c = 0; c < chunks_per_group; ++c) {
            const int w0 = g * words_per_group + c * 8;
            const int ch = g * chunks_per_group + c;
            int32_t wq[16];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                w4_unpack(qw[(size_t)(w0 + j) * N + col], wq[2 * j], wq[2 * j + 1]);
            const int4* ap = reinterpret_cast<const int4*>(a + (size_t)ch * 16);
            const int4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
            const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                    a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
            int isum = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) isum = __dp4a(av[j], wq[j], isum);
            acc = __fmaf_rn(xs[ch], __fmaf_rn(sc, (float)isum, __fmul_rn(of, (float)asum[ch])), acc);
        }
    }
    partial[(size_t)t * N + col] = acc;
}

template <bool ROT>
__global__ void __launch_bounds__(256) qgemv2_resnorm_splitk_epilogue(
    const float* __restrict__ partial, const __half* __restrict__ bias, __half* __restrict__ y,
    __half* __restrict__ x, const __half* __restrict__ nw, __half* __restrict__ h,
    int32_t* __restrict__ ao, float* __restrict__ xso, int32_t* __restrict__ aso, float eps) {
    constexpr int N = 1024, NPT = 4;
    const int tid = threadIdx.x;
    __shared__ __half sy[N];
    __shared__ __align__(16) float part[8];  // 16B: the vectorized LDS.128 must not over-read a neighbour (racecheck)
    __half xv[NPT], wv[NPT];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
        const int n = tid + 256 * i;
        float v = 0.f;
#pragma unroll
        for (int t = 0; t < GEMV_KS; ++t) v += partial[(size_t)t * N + n];
        if (bias) v += __half2float(bias[n]);
        const __half yh = __float2half(v);
        y[n] = yh;
        xv[i] = __float2half(__half2float(x[n]) + __half2float(yh));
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
    for (int c = (tid >> 5); c < N / QCHUNK; c += 8) {
        const int lane = tid & 31;
        const __half2 z = reinterpret_cast<const __half2*>(sy + c * QCHUNK)[lane];
        quantize_chunk_vals<ROT>(__low2float(z), __high2float(z), ao, xso, aso, N, 0, c, lane);
    }
}

bool launch_qlinear_resnorm_quant(int bits, const int32_t* a, const float* xs, const int32_t* asum,
                                  const uint32_t* qw, const __half* scales, const __half* offsets,
                                  const __half* bias, __half* y, int M, int N, int K, int group, __half* x,
                                  const __half* nw, __half* h, int32_t* ao, float* xso, int32_t* aso,
                                  float eps, bool rot, int* ticket, float* split_partial, const ResnormOpts& opts,
                                  cudaStream_t st) {
    static const int sms = checked_device_sms();
    if (bits != 4 || M != 1 || N != 1024 || K % group || group % QCHUNK || !nw || !ticket || gemv_variant() < 2 ||
        (N + 63) / 64 >= 2 * sms)
        return false;
    const int balanced = opts.balanced, ilp = opts.ilp;
    if (balanced < 0 || balanced > 2 || (ilp != 0 && ilp != 2 && ilp != 3))
        throw std::runtime_error("launch_qlinear_resnorm_quant: invalid ResnormOpts");
    const bool splitk = split_partial && opts.splitk;
    if (splitk) {
        qgemv2_resnorm_splitk_kernel<<<dim3(32, 2), dim3(32, 4), 0, st>>>(
            a, xs, asum, qw, scales, offsets, split_partial, K, group);
        if (rot)
            qgemv2_resnorm_splitk_epilogue<true><<<1, 256, 0, st>>>(
                split_partial, bias, y, x, nw, h, ao, xso, aso, eps);
        else
            qgemv2_resnorm_splitk_epilogue<false><<<1, 256, 0, st>>>(
                split_partial, bias, y, x, nw, h, ao, xso, aso, eps);
        return true;
    }
    if (ilp == 3) {
        const dim3 ilp3_block(32, 24), ilp3_grid((N + 95) / 96);
        if (rot)
            qgemv2_resnorm_ilp3_kernel<true><<<ilp3_grid, ilp3_block, 0, st>>>(
                a, xs, asum, qw, scales, offsets, bias, y, K, group, x, nw, h, ao, xso, aso, eps, ticket);
        else
            qgemv2_resnorm_ilp3_kernel<false><<<ilp3_grid, ilp3_block, 0, st>>>(
                a, xs, asum, qw, scales, offsets, bias, y, K, group, x, nw, h, ao, xso, aso, eps, ticket);
        return true;
    }
    const dim3 block(32, GEMV_KS);
    const dim3 grid(ilp == 2 ? (N + 63) / 64 : (balanced ? 28 : (N + 31) / 32));
    if (ilp == 2) {
        if (rot)
            qgemv2_resnorm_quant_kernel<true, 3><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                          K, group, x, nw, h, ao, xso, aso, eps,
                                                                          ticket);
        else
            qgemv2_resnorm_quant_kernel<false, 3><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                           K, group, x, nw, h, ao, xso, aso, eps,
                                                                           ticket);
    } else if (balanced == 2) {
        if (rot)
            qgemv2_resnorm_quant_kernel<true, 2><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                          K, group, x, nw, h, ao, xso, aso, eps,
                                                                          ticket);
        else
            qgemv2_resnorm_quant_kernel<false, 2><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                           K, group, x, nw, h, ao, xso, aso, eps,
                                                                           ticket);
    } else if (balanced == 1) {
        if (rot)
            qgemv2_resnorm_quant_kernel<true, 1><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                          K, group, x, nw, h, ao, xso, aso, eps,
                                                                          ticket);
        else
            qgemv2_resnorm_quant_kernel<false, 1><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y,
                                                                           K, group, x, nw, h, ao, xso, aso, eps,
                                                                           ticket);
    } else if (rot)
        qgemv2_resnorm_quant_kernel<true, 0><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, K,
                                                                     group, x, nw, h, ao, xso, aso, eps, ticket);
    else
        qgemv2_resnorm_quant_kernel<false, 0><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, K,
                                                                      group, x, nw, h, ao, xso, aso, eps, ticket);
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
// ---------------------------------------------------------------------------
template <int BITS>
__global__ void __launch_bounds__(256) qgemm2_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K, int group) {
    constexpr int BM = 128, BN = 64, TM = 8, TN = 4;
    constexpr int PA = BM + 4;                                // k-major A rows, padded, 16-byte aligned
    constexpr int GM = TM / 4, GN = TN / 4;                   // 4-wide groups per thread
    constexpr int A_LD = BM * 4 / 256;                        // int4 loads of A per thread per step (16 words per row)
    constexpr int B_VEC = (BITS == 4 ? 8 : 16) * BN / 4;      // uint4 loads of B per step
    constexpr int B_LD = (B_VEC + 255) / 256;
    __shared__ __align__(16) int32_t sA[2][16][PA];
    __shared__ __align__(16) int32_t sB[2][16][BN];

    const int tid = threadIdx.y * 16 + threadIdx.x;  // blockDim = (16, 16)
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int kwords = K / 4, nchunks = K / QCHUNK, nk = K / 64;
    float facc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) facc[i][j] = 0.f;
    int rowc[TM], colc[TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) rowc[i] = min(row0 + (i / 4) * (BM / GM) + ty * 4 + (i % 4), M - 1);
#pragma unroll
    for (int j = 0; j < TN; ++j) colc[j] = min(col0 + (j / 4) * (BN / GN) + tx * 4 + (j % 4), N - 1);

    int4 ra[A_LD];
    uint4 rb[B_LD];
    auto gload = [&](int kt) {
#pragma unroll
        for (int p = 0; p < A_LD; ++p) {
            const int idx = tid + p * 256, r = idx >> 2, c4 = idx & 3;
            ra[p] = (row0 + r < M) ? *reinterpret_cast<const int4*>(a + (size_t)(row0 + r) * kwords + kt * 16 + c4 * 4)
                                   : make_int4(0, 0, 0, 0);
        }
#pragma unroll
        for (int p = 0; p < B_LD; ++p) {
            const int idx = tid + p * 256, r = idx / (BN / 4), c = (idx % (BN / 4)) * 4;
            rb[p] = (idx < B_VEC && col0 + c < N)
                        ? *reinterpret_cast<const uint4*>(qw + (size_t)(kt * (BITS == 4 ? 8 : 16) + r) * N + col0 + c)
                        : make_uint4(0, 0, 0, 0);
        }
    };
    auto sstore = [&](int buf) {
#pragma unroll
        for (int p = 0; p < A_LD; ++p) {
            const int idx = tid + p * 256, r = idx >> 2, c4 = idx & 3;
            sA[buf][c4 * 4 + 0][r] = ra[p].x;
            sA[buf][c4 * 4 + 1][r] = ra[p].y;
            sA[buf][c4 * 4 + 2][r] = ra[p].z;
            sA[buf][c4 * 4 + 3][r] = ra[p].w;
        }
#pragma unroll
        for (int p = 0; p < B_LD; ++p) {
            const int idx = tid + p * 256, r = idx / (BN / 4), c = (idx % (BN / 4)) * 4;
            if (idx < B_VEC) {
                if (BITS == 4) {
                    int4 lo, hi;
                    w4_unpack(rb[p].x, lo.x, hi.x);
                    w4_unpack(rb[p].y, lo.y, hi.y);
                    w4_unpack(rb[p].z, lo.z, hi.z);
                    w4_unpack(rb[p].w, lo.w, hi.w);
                    *reinterpret_cast<int4*>(&sB[buf][2 * r][c]) = lo;
                    *reinterpret_cast<int4*>(&sB[buf][2 * r + 1][c]) = hi;
                } else {
                    *reinterpret_cast<uint4*>(&sB[buf][r][c]) = rb[p];
                }
            }
        }
    };

    gload(0);
    sstore(0);
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < nk) gload(kt + 1);
        int iacc[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) iacc[i][j] = 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int32_t va[TM], vb[TN];
#pragma unroll
            for (int g = 0; g < GM; ++g) {
                const int4 t = *reinterpret_cast<const int4*>(&sA[buf][k][g * (BM / GM) + ty * 4]);
                va[g * 4 + 0] = t.x; va[g * 4 + 1] = t.y; va[g * 4 + 2] = t.z; va[g * 4 + 3] = t.w;
            }
#pragma unroll
            for (int g = 0; g < GN; ++g) {
                const int4 t = *reinterpret_cast<const int4*>(&sB[buf][k][g * (BN / GN) + tx * 4]);
                vb[g * 4 + 0] = t.x; vb[g * 4 + 1] = t.y; vb[g * 4 + 2] = t.z; vb[g * 4 + 3] = t.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) iacc[i][j] = __dp4a(va[i], vb[j], iacc[i][j]);
        }
        const int g = (kt * 64) / group;
        float asv[TM], xsv[TM];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            asv[i] = (float)asum[(size_t)rowc[i] * nchunks + kt];
            xsv[i] = xs[(size_t)rowc[i] * nchunks + kt];
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const float s = __half2float(scales[(size_t)g * N + colc[j]]);
            const float off = qweight_offset<BITS>(offsets, (size_t)g * N + colc[j], s);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const float fi = __int_as_float(iacc[i][j] + 0x4B400000) - 12582912.0f;  // == (float)iacc[i][j]
                facc[i][j] += xsv[i] * (s * fi + off * asv[i]);
            }
        }
        if (kt + 1 < nk) sstore(buf ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = row0 + (i / 4) * (BM / GM) + ty * 4 + (i % 4);
        if (row >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = col0 + (j / 4) * (BN / GN) + tx * 4 + (j % 4);
            if (col >= N) continue;
            float v = facc[i][j];
            if (bias) v += __half2float(bias[col]);
            y[(size_t)row * N + col] = __float2half(v);
        }
    }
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
    if (M <= GEMV_MAXM && gv >= 2) {
        // NC = 2 by default; CARTHAGE_GEMV=4: 4 columns per thread for multi-row passes (M > 2)
        // columns per thread by rows (3B MLP matrix, GTX 1650): 4 columns win at 5..8 rows (M=8 191 -> 167 us), 2
        // elsewhere; 16 rows x 4 columns would need a > 48 KB reduce buffer. CARTHAGE_GEMV=2: always 2
        int nc = (gv != 2 && M > 4 && M <= 8) ? 4 : 2;
        // step 5.2b-3: a narrow matrix gives fewer than 2 blocks per SM at 64 columns per block (qwen3-0.6b K/V/O/down:
        // 16 blocks on 16 SMs, ~10 us latency-bound). 32 columns per block doubles the blocks with the same per-column
        // math and order (pinned contraction; tested via the reference: NC=1 once differed by one FMA rounding). SM count from the device, never a constant; CARTHAGE_GEMV_NC1=0 disables.
        static const int sms = checked_device_sms();
        static const bool nc1_on = [] { const char* e = std::getenv("CARTHAGE_GEMV_NC1"); return !(e && !strcmp(e, "0")); }();
        if (nc1_on && nc == 2 && M <= 2 && (N + 63) / 64 < 2 * sms) nc = 1;
        dim3 block(32, GEMV_KS), grid((N + 32 * nc - 1) / (32 * nc));
#define QGEMV2(B, MMV, NCV) qgemv2_kernel<B, MMV, NCV><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group)
#define QGEMV2F(B, MMV, NCV) qgemv2_kernel<B, MMV, NCV, true><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group)
        if (nc == 1) {
            if (bits == 4) { if (M == 1) QGEMV2(4, 1, 1); else QGEMV2(4, 2, 1); }
            else           { if (M == 1) QGEMV2(8, 1, 1); else QGEMV2(8, 2, 1); }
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
            dim3 block(16, 16), grid((N + 63) / 64, (M + 127) / 128);
            if (bits == 4) qgemm2_kernel<4><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group);
            else qgemm2_kernel<8><<<grid, block, 0, st>>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group);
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
    static const int sms = checked_device_sms();
    static const bool nc1_on = [] { const char* e = std::getenv("CARTHAGE_GEMV_NC1"); return !(e && !strcmp(e, "0")); }();
    if (nc1_on && nc == 2 && M <= 2 && (N + 63) / 64 < 2 * sms) nc = 1;
    if (M <= 2 && pair_nc_override()) nc = pair_nc_override();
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

// GP1: a distinct gate/up symbol using the packed-W4 preload body above.  The fused ticket, SiLU, output
// quantisation, launch geometry, and numerical association are intentionally identical to U06d-3.  Keeping a
// separate symbol makes NCU and A/B disambiguation mechanical and leaves the accepted production kernel intact.
template <int NC, bool ROT>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_pair_silu_quant_prefetch_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw1, const __half* __restrict__ sc1, const __half* __restrict__ of1,
    const __half* __restrict__ b1, __half* __restrict__ y1, int N1, int K, int group,
    const uint32_t* __restrict__ qw2, const __half* __restrict__ sc2, const __half* __restrict__ of2,
    const __half* __restrict__ b2, __half* __restrict__ y2, int N2, __half* __restrict__ m, int32_t* __restrict__ a2,
    float* __restrict__ xs2, int32_t* __restrict__ asum2, int* __restrict__ cnt) {
    static_assert(NC == 2, "GP1 is restricted to the production one-row NC2 gate/up shape");
    constexpr int BPC = QCHUNK / (32 * NC);
    const int nb1 = (N1 + 32 * NC - 1) / (32 * NC);
    const bool two = (int)blockIdx.x >= nb1;
    const int bx = two ? (int)blockIdx.x - nb1 : (int)blockIdx.x;
    qgemv2_body<4, 1, NC, false, GEMV_KS, true>(
        a, xs, asum, two ? qw2 : qw1, two ? sc2 : sc1, two ? of2 : of1, two ? b2 : b1,
        two ? y2 : y1, 1, two ? N2 : N1, K, group, bx);
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    const int c = bx / BPC;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const bool last = atomicAdd(&cnt[c], 1) == 2 * BPC - 1;
        if (last) atomicExch(&cnt[c], 0);
        s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (threadIdx.y == 0) {
        const int lane = threadIdx.x, I = N1;
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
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
    static const int sms = checked_device_sms();
    static const bool nc1_on = [] { const char* e = std::getenv("CARTHAGE_GEMV_NC1"); return !(e && !strcmp(e, "0")); }();
    if (nc1_on && nc == 2 && M <= 2 && (N + 63) / 64 < 2 * sms) nc = 1;
    if (pair_nc_override()) nc = pair_nc_override();
    if (nc != 1 && nc != 2) return false;
    const int cb = 32 * nc;
    dim3 block(32, GEMV_KS), grid((N1 + cb - 1) / cb + (N2 + cb - 1) / cb);
    static const bool prefetch = [] {
        const char* e = std::getenv("CARTHAGE_PAIR_PREFETCH");
        return e && e[0] == '1';
    }();
    if (prefetch && bits == 4 && nc == 2) {
#define QSP(R) qgemv2_pair_silu_quant_prefetch_kernel<2, R><<<grid, block, 0, st>>>( \
        a, xs, asum, qw1, sc1, of1, b1, y1, N1, K, group, qw2, sc2, of2, b2, y2, N2, \
        m, a2, xs2, asum2, cnt)
        if (rot) QSP(true); else QSP(false);
#undef QSP
        return true;
    }
#define QS(B, NCV, R) qgemv2_pair_silu_quant_kernel<B, NCV, R><<<grid, block, 0, st>>>(a, xs, asum, qw1, sc1, of1, b1, y1, N1, K, group, \
                          qw2, sc2, of2, b2, y2, N2, m, a2, xs2, asum2, cnt)
    if (bits == 4) { if (nc == 1) { if (rot) QS(4, 1, true); else QS(4, 1, false); } else { if (rot) QS(4, 2, true); else QS(4, 2, false); } }
    else           { if (nc == 1) { if (rot) QS(8, 1, true); else QS(8, 1, false); } else { if (rot) QS(8, 2, true); else QS(8, 2, false); } }
#undef QS
    return true;
}

// TRI1/TRI2: Q + K (W4, NC 2) and V (W8 or W4, NC 1) of one quantised activation in one M = 1 launch.
// Each block runs the body of its own matrix with the same template arguments as that matrix's separate launch, so the
// per-column math and order are unchanged (native/test_gemv_ref.cu: byte-identical to the pair + V launches).
template <int B3>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_tri_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw1, const __half* __restrict__ sc1, const __half* __restrict__ of1,
    const __half* __restrict__ b1, __half* __restrict__ y1, int N1,
    const uint32_t* __restrict__ qw2, const __half* __restrict__ sc2, const __half* __restrict__ of2,
    const __half* __restrict__ b2, __half* __restrict__ y2, int N2,
    const uint32_t* __restrict__ qw3, const __half* __restrict__ sc3, const __half* __restrict__ of3,
    const __half* __restrict__ b3, __half* __restrict__ y3, int N3, int K, int group) {
    const int nb1 = (N1 + 63) / 64, nb2 = (N2 + 63) / 64;
    const int bx = blockIdx.x;
    if (bx < nb1) qgemv2_body<4, 1, 2, false>(a, xs, asum, qw1, sc1, of1, b1, y1, 1, N1, K, group, bx);
    else if (bx < nb1 + nb2) qgemv2_body<4, 1, 2, false>(a, xs, asum, qw2, sc2, of2, b2, y2, 1, N2, K, group, bx - nb1);
    else qgemv2_body<B3, 1, 1, false>(a, xs, asum, qw3, sc3, of3, b3, y3, 1, N3, K, group, bx - nb1 - nb2);
}

bool launch_qlinear_tri(int bits1, int bits2, int bits3, const int32_t* a, const float* xs, const int32_t* asum,
                        const uint32_t* qw1, const __half* sc1, const __half* of1, const __half* b1, __half* y1, int N1,
                        const uint32_t* qw2, const __half* sc2, const __half* of2, const __half* b2, __half* y2, int N2,
                        const uint32_t* qw3, const __half* sc3, const __half* of3, const __half* b3, __half* y3, int N3,
                        int M, int K1, int K2, int K3, int g1, int g2, int g3, cudaStream_t st) {
    static const bool on = [] { const char* e = std::getenv("CARTHAGE_TRI1"); return !(e && !strcmp(e, "0")); }();
    static const int sms = checked_device_sms();
    // only where the separate launches are exactly pair<4, MM 1, NC 2> (q + k: >= 2 blocks per SM) and
    // qgemv2<B3, 1, NC 1> (v: < 2 blocks per SM); CARTHAGE_TRI1=0 keeps the pair + V launches.
    if (!on || M != 1 || gemv_variant() != 2 || bits1 != 4 || bits2 != 4 || (bits3 != 4 && bits3 != 8) ||
        K1 != K2 || K1 != K3 || g1 != g2 || g1 != g3) return false;
    if ((N1 + N2 + 63) / 64 < 2 * sms || (N3 + 63) / 64 >= 2 * sms) return false;
    dim3 block(32, GEMV_KS), grid((N1 + 63) / 64 + (N2 + 63) / 64 + (N3 + 31) / 32);
    if (bits3 == 4)
        qgemv2_tri_kernel<4><<<grid, block, 0, st>>>(a, xs, asum, qw1, sc1, of1, b1, y1, N1, qw2, sc2, of2, b2,
                                                     y2, N2, qw3, sc3, of3, b3, y3, N3, K1, g1);
    else
        qgemv2_tri_kernel<8><<<grid, block, 0, st>>>(a, xs, asum, qw1, sc1, of1, b1, y1, N1, qw2, sc2, of2, b2,
                                                     y2, N2, qw3, sc3, of3, b3, y3, N3, K1, g1);
    return true;
}
