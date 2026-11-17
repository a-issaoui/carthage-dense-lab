// RMSNorm kernel used by every model (moved from kernels/carthage_moe.cu by MOD1, 2026-10-12)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "carthage_quant_chunk.cuh"  // U06d-5 (add_rms_norm_quant_ilv_kernel only)
#include "carthage_wrow.cuh"         // the gain as fp16 or fp32 (N5 P5)

// ---------------------------------------------------------------------------------------------------------------
// RMSNorm, one block per row with a fixed reduction order: a row's result never depends on how many rows are in the
// tensor (PyTorch's mean() picks its reduction strategy by shape), and it is one launch instead of five.
//   y = half(x * rsqrt(mean(x^2) + eps)) * w        (same roundings as the PyTorch expression it replaces)
// W: the gain's type. fp32 (N5 P5, f32_norms): y = half(float(half(x * r)) * w), one rounding (carthage_wrow.cuh).
// ---------------------------------------------------------------------------------------------------------------
template <typename W>
__global__ void __launch_bounds__(256) rms_norm_kernel(const __half* __restrict__ x, const W* __restrict__ w,
                                                       __half* __restrict__ y, int K, float eps) {
    const __half* xr = x + (size_t)blockIdx.x * K;
    __half* yr = y + (size_t)blockIdx.x * K;
    float s = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) {
        const float v = __half2float(xr[k]);
        s += v * v;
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
        yr[k] = wrow_gain(__float2half(__half2float(xr[k]) * r), w[k]);
}

void launch_rms_norm(const __half* x, const __half* w, __half* y, int M, int K, float eps, cudaStream_t st) {
    rms_norm_kernel<__half><<<M, 256, 0, st>>>(x, w, y, K, eps);
}
void launch_rms_norm(const __half* x, const float* w, __half* y, int M, int K, float eps, cudaStream_t st) {  // f32 gain
    rms_norm_kernel<float><<<M, 256, 0, st>>>(x, w, y, K, eps);
}

// U06d-5 (results/step5/PREREG_U06D.md, opt-in CARTHAGE_NQ_ILV=1 in native/engine_forward.cu): NQ1's
// add_rms_norm_quant_reg_kernel (kernels/carthage_qlinear.cu, copied verbatim up to the quantiser: that file is not
// shared, see kernels/carthage_quant_chunk.cuh) with each warp's chunks c = warp, warp + 8, ... quantised TOGETHER
// (up to 4 at once; NPT / 2 = the most chunks a warp owns for K <= 256 NPT) instead of one after another: at 0.6B (K 1024, 16
// chunks, 8 warps) the two ~16-round dependent shuffle chains overlap (u06d.md item 5, ~0.28 us x 56 per token
// predicted). Same chunk -> warp map, the same values from sy, each chunk's arithmetic and order unchanged
// (quantize_chunks_vals_ilv); identical x, y, a, xs, asum byte for byte is TESTED (native/test_u06d_ref.cu).
template <bool ROT, int NPT>
__global__ void __launch_bounds__(256) add_rms_norm_quant_ilv_kernel(__half* __restrict__ x, const __half* __restrict__ rs,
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
    // U06d-5: the NQ1 loop `for (c = warp; c < K / QCHUNK; c += 8)` with its iterations issued together
    // K <= 256 NPT -> at most NPT / 2 chunks per warp, issued in groups of nj <= 4 (8 chains spilled at NPT 16, ROT)
    constexpr int nw = NPT / 2, nj = nw < 4 ? nw : 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nchunks = K / QCHUNK;
#pragma unroll
    for (int g = 0; g < nw; g += nj) {
        if (warp + 8 * g >= nchunks) break;  // warp-uniform: no chunk left for this warp
        float v0[nj], v1[nj];
        int c[nj];
        bool ok[nj];
#pragma unroll
        for (int j = 0; j < nj; ++j) {
            c[j] = warp + 8 * (g + j);
            ok[j] = c[j] < nchunks;  // warp-uniform
            __half2 h2 = __float2half2_rn(0.f);
            if (ok[j]) h2 = reinterpret_cast<const __half2*>(sy + c[j] * QCHUNK)[lane];
            v0[j] = __low2float(h2);
            v1[j] = __high2float(h2);
        }
        quantize_chunks_vals_ilv<ROT, nj>(v0, v1, c, ok, a, xs, asum, K, row, lane);
    }
}

// launch_add_rms_norm_quant_nq1's shape rule and NPT choice (refuses what it refuses)
bool launch_add_rms_norm_quant_ilv(__half* x, const __half* r, const __half* w, __half* y, int32_t* a, float* xs,
                                   int32_t* asum, int M, int K, float eps, bool rot, cudaStream_t st) {
    if (K % QCHUNK || K > 4096) return false;
#define NQI(N) { if (rot) add_rms_norm_quant_ilv_kernel<true, N><<<M, 256, 0, st>>>(x, r, w, y, a, xs, asum, K, eps); \
                 else add_rms_norm_quant_ilv_kernel<false, N><<<M, 256, 0, st>>>(x, r, w, y, a, xs, asum, K, eps); return true; }
    if (K <= 1024) NQI(4)
    if (K <= 2048) NQI(8)
    NQI(16)
#undef NQI
}

// ---------------------------------------------------------------------------------------------------------------
// LayerNorm with a bias (GPT-NeoX; ROADMAP Track A), one block per row in the RMSNorm kernel's fixed reduction order,
// so a row's result never depends on the row count. Mean and variance in fp32 over the fp16 inputs, then
//   y = half((x - mean) * rsqrt(var + eps) * w + b)     (one rounding, at the end)
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float block_sum_256(float s, float* part) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    __syncthreads();  // part is reused by the next reduction
    return tot;
}

__global__ void __launch_bounds__(256) layer_norm_kernel(const __half* __restrict__ x, const __half* __restrict__ w,
                                                         const __half* __restrict__ b, __half* __restrict__ y, int K,
                                                         float eps) {
    const __half* xr = x + (size_t)blockIdx.x * K;
    __half* yr = y + (size_t)blockIdx.x * K;
    __shared__ __align__(16) float part[8];
    float s = 0.f;
    for (size_t k = threadIdx.x; k < (size_t)K; k += 256) s += __half2float(xr[k]);
    const float mu = block_sum_256(s, part) / (float)K;
    float v = 0.f;
    for (size_t k = threadIdx.x; k < (size_t)K; k += 256) {
        const float d = __half2float(xr[k]) - mu;
        v += d * d;
    }
    const float r = rsqrtf(block_sum_256(v, part) / (float)K + eps);
    for (size_t k = threadIdx.x; k < (size_t)K; k += 256)
        yr[k] = __float2half((__half2float(xr[k]) - mu) * r * __half2float(w[k]) + __half2float(b[k]));
}

void launch_layer_norm(const __half* x, const __half* w, const __half* b, __half* y, int M, int K, float eps,
                       cudaStream_t st) {
    if (M <= 0 || K <= 0) return;  // nothing to normalise (and a negative K must never reach the size_t loops)
    layer_norm_kernel<<<M, 256, 0, st>>>(x, w, b, y, K, eps);
}

// Exact GELU, 0.5 x (1 + erf(x / sqrt 2)) in fp32, one rounding (transformers' "gelu"; GPT-NeoX's MLP activation)
__global__ void gelu_erf_kernel(const __half* __restrict__ x, __half* __restrict__ y, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float v = __half2float(x[i]);
        y[i] = __float2half(0.5f * v * (1.f + erff(v * 0.70710678118654752440f)));
    }
}

void launch_gelu_erf(const __half* x, __half* y, size_t n, cudaStream_t st) {
    if (n) gelu_erf_kernel<<<(unsigned)((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, st>>>(x, y, n);
}
