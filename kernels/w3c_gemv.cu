// W3+C decode GEMV for SM 7.5 (GTX 1650): 3-bit symmetric group-64 weights x INT8 per-64-chunk activations (DP4A),
// plus an optional selected-input-channel INT8 residual correction, fused or as a second kernel.
//
// Activations: identical to the Carthage engine (x ~= xs[c] * a[k], asum[c] = sum of a over chunk c).
// Weights:     w[k, n] = s[g, n] * (u[k, n] - 3),  u in 0..6 (code 7 unused),  g = k / 64.
//   y[n] = sum_c xs[c] * ( s[c, n] * sum_{k in c} a[k] u[k, n]  -  3 s[c, n] * asum[c] )   (offset folded via asum)
//
// Packing (per 64-k chunk c and column n, 6 words = 24 bytes, layout qw3[(c * 6 + j) * N + n], coalesced along n):
//   words 0..3  low 2 bits:  operand j (k = 4j..4j+3) = (word[j / 4] >> 2 (j % 4)) & 0x03030303
//   words 4..5  high bit:    bit (8 b + j % 8) of word[4 + j / 8] is the high bit of k = 4j + b
//   DP4A operand j = low | (high bits moved to bit 2 of each byte)
//
// Correction: n_sel sorted input channels idx[], padded to a multiple of 4 with zero rows.
//   rq[(t * N) + n] packs the INT8 residuals of channels 4t..4t+3 for column n (byte i = channel 4t + i).
//   y[n] += sum_j (xs[idx_j / 64] * a[idx_j] * rscale_j) * rq[j, n]      (per-channel residual scale rscale_j)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "w3c_gemv.h"

#define W3_KS 8         // k-slices per block (split-K over chunks), as the engine's GEMV_KS
#define W3_WPC 6        // weight words per 64-k chunk
#define W3_MAXSEL 1024  // max selected channels held in shared memory

template <int J>
__device__ __forceinline__ int32_t w3_operand(const uint32_t (&w)[W3_WPC]) {
    constexpr int s = 2 * (J % 4), t = J % 8;
    const uint32_t lo = (w[J / 4] >> s) & 0x03030303u;
    const uint32_t h = w[4 + J / 8];
    const uint32_t hi = (t <= 2 ? (h << (2 - t)) : (h >> (t - 2))) & 0x04040404u;
    return (int32_t)(lo | hi);
}

template <int J>
struct W3Dot {  // compile-time unrolled 16 operands of one chunk
    __device__ __forceinline__ static int run(const uint32_t (&w)[W3_WPC], const int32_t (&av)[16], int acc) {
        acc = __dp4a(av[J], w3_operand<J>(w), acc);
        return W3Dot<J + 1>::run(w, av, acc);
    }
};
template <>
struct W3Dot<16> {
    __device__ __forceinline__ static int run(const uint32_t (&)[W3_WPC], const int32_t (&)[16], int acc) { return acc; }
};

// Selected-channel activations with the residual scale folded in, staged in shared memory by every block.
__device__ __forceinline__ void stage_sel(float* s_sel, const int32_t* __restrict__ a, const float* __restrict__ xs,
                                          const int32_t* __restrict__ idx, const float* __restrict__ rscale,
                                          int n_pad, int n_sel) {
    const int8_t* a8 = reinterpret_cast<const int8_t*>(a);
    const int tid = threadIdx.y * 32 + threadIdx.x;
    for (int j = tid; j < n_pad; j += 32 * W3_KS) {
        float v = 0.f;
        if (j < n_sel) { const int k = idx[j]; v = xs[k >> 6] * (float)a8[k] * rscale[j]; }
        s_sel[j] = v;
    }
}

__device__ __forceinline__ float corr_word(uint32_t r, const float* s4) {
    return s4[0] * (float)(int8_t)(r & 0xFF) + s4[1] * (float)(int8_t)((r >> 8) & 0xFF) +
           s4[2] * (float)(int8_t)((r >> 16) & 0xFF) + s4[3] * (float)(int8_t)(r >> 24);
}

template <int NC, bool CORR>
__global__ void __launch_bounds__(32 * W3_KS) w3_gemv_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw3, const __half* __restrict__ scales, __half* __restrict__ y, int N, int K,
    const int32_t* __restrict__ idx, const float* __restrict__ rscale, const uint32_t* __restrict__ rq, int n_sel) {
    __shared__ float s_sel[CORR ? W3_MAXSEL : 1];
    __shared__ float red[W3_KS][32 * NC];
    const int base = blockIdx.x * 32 * NC + threadIdx.x;
    const int ty = threadIdx.y;
    const int nchunks = K / 64;
    const int n_pad = (n_sel + 3) & ~3;
    if (CORR) {
        stage_sel(s_sel, a, xs, idx, rscale, n_pad, n_sel);
        __syncthreads();
    }
    float acc[NC];
#pragma unroll
    for (int i = 0; i < NC; ++i) acc[i] = 0.f;

    for (int c = ty; c < nchunks; c += W3_KS) {
        uint32_t w[NC][W3_WPC];
        float sc[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int col = base + 32 * i;
#pragma unroll
            for (int j = 0; j < W3_WPC; ++j) w[i][j] = col < N ? qw3[(size_t)(c * W3_WPC + j) * N + col] : 0u;
            sc[i] = col < N ? __half2float(scales[(size_t)c * N + col]) : 0.f;
        }
        const int4* ap = reinterpret_cast<const int4*>(a + (size_t)c * 16);
        const int4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
        const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
        const float xsv = xs[c], as = (float)asum[c];
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int isum = W3Dot<0>::run(w[i], av, 0);
            acc[i] = __fmaf_rn(xsv, __fmaf_rn(sc[i], (float)isum, __fmul_rn(-3.f * sc[i], as)), acc[i]);
        }
    }
    if (CORR) {  // residual words split over the k-slices, same coalesced column mapping
        for (int t = ty; t < n_pad / 4; t += W3_KS) {
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int col = base + 32 * i;
                if (col < N) acc[i] += corr_word(rq[(size_t)t * N + col], &s_sel[4 * t]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NC; ++i) red[ty][threadIdx.x + 32 * i] = acc[i];
    __syncthreads();
    if (ty == 0) {
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int col = base + 32 * i;
            if (col >= N) continue;
            float v = 0.f;
#pragma unroll
            for (int t = 0; t < W3_KS; ++t) v += red[t][threadIdx.x + 32 * i];
            y[col] = __float2half(v);
        }
    }
}

// Asymmetric W3: the six-word code layout is identical, but code zero represents the fp16 offset rather than -3s.
// One scale and one offset are stored per output row and 64-input group:
//   y[n] = sum_c xs[c] * (scale[c,n] * dp4a(a,u) + offset[c,n] * asum[c]).
template <int NC>
__global__ void __launch_bounds__(32 * W3_KS) w3a_gemv_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw3, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    __half* __restrict__ y, int N, int K) {
    __shared__ float red[W3_KS][32 * NC];
    const int base = blockIdx.x * 32 * NC + threadIdx.x;
    const int ty = threadIdx.y;
    const int nchunks = K / 64;
    float acc[NC];
#pragma unroll
    for (int i = 0; i < NC; ++i) acc[i] = 0.f;
    for (int c = ty; c < nchunks; c += W3_KS) {
        uint32_t w[NC][W3_WPC];
        float sc[NC], off[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int col = base + 32 * i;
#pragma unroll
            for (int j = 0; j < W3_WPC; ++j)
                w[i][j] = col < N ? qw3[(size_t)(c * W3_WPC + j) * N + col] : 0u;
            sc[i] = col < N ? __half2float(scales[(size_t)c * N + col]) : 0.f;
            off[i] = col < N ? __half2float(offsets[(size_t)c * N + col]) : 0.f;
        }
        const int4* ap = reinterpret_cast<const int4*>(a + (size_t)c * 16);
        const int4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
        const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
        const float xsv = xs[c], as = (float)asum[c];
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int isum = W3Dot<0>::run(w[i], av, 0);
            acc[i] = __fmaf_rn(xsv, __fmaf_rn(sc[i], (float)isum, off[i] * as), acc[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < NC; ++i) red[ty][threadIdx.x + 32 * i] = acc[i];
    __syncthreads();
    if (ty == 0) {
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int col = base + 32 * i;
            if (col >= N) continue;
            float v = 0.f;
#pragma unroll
            for (int t = 0; t < W3_KS; ++t) v += red[t][threadIdx.x + 32 * i];
            y[col] = __float2half(v);
        }
    }
}

// Slow diagnostic kernel, never used by a timed or production path.  Each
// thread decodes one complete 64-value group with scalar bit extraction.  It
// provides an implementation independent of w3_operand/W3Dot so a shared
// packing bug cannot make the optimized kernel and its checker agree.
__global__ void w3a_debug_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs,
    const int32_t* __restrict__ asum, const uint32_t* __restrict__ qw3,
    const __half* __restrict__ scales, const __half* __restrict__ offsets,
    int32_t* __restrict__ group_dots, float* __restrict__ group_values,
    float* __restrict__ output_sum, int output_col, int N, int K) {
    const int nchunks = K / 64;
    for (int c = threadIdx.x; c < nchunks; c += blockDim.x) {
        const int8_t* a8 = reinterpret_cast<const int8_t*>(a) + c * 64;
        int dot = 0;
#pragma unroll
        for (int kk = 0; kk < 64; ++kk) {
            const int j = kk / 4, b = kk % 4;
            const uint32_t low_word = qw3[(size_t)(c * W3_WPC + j / 4) * N + output_col];
            const uint32_t high_word = qw3[(size_t)(c * W3_WPC + 4 + j / 8) * N + output_col];
            const int code = (int)((low_word >> (8 * b + 2 * (j % 4))) & 3u) |
                             (int)(((high_word >> (8 * b + j % 8)) & 1u) << 2);
            dot += (int)a8[kk] * code;
        }
        const float scale = __half2float(scales[(size_t)c * N + output_col]);
        const float offset = __half2float(offsets[(size_t)c * N + output_col]);
        group_dots[c] = dot;
        group_values[c] = xs[c] * (scale * (float)dot + offset * (float)asum[c]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.f;
        for (int c = 0; c < nchunks; ++c) sum += group_values[c];
        output_sum[0] = sum;
    }
}

// Unfused variant: a second kernel adds the correction to the already-written fp16 output.
__global__ void __launch_bounds__(256) w3_corr_kernel(const int32_t* __restrict__ a, const float* __restrict__ xs,
                                                      const int32_t* __restrict__ idx,
                                                      const float* __restrict__ rscale,
                                                      const uint32_t* __restrict__ rq, __half* __restrict__ y, int N,
                                                      int n_sel) {
    __shared__ float s_sel[W3_MAXSEL];
    const int n_pad = (n_sel + 3) & ~3;
    const int8_t* a8 = reinterpret_cast<const int8_t*>(a);
    for (int j = threadIdx.x; j < n_pad; j += blockDim.x) {
        float v = 0.f;
        if (j < n_sel) { const int k = idx[j]; v = xs[k >> 6] * (float)a8[k] * rscale[j]; }
        s_sel[j] = v;
    }
    __syncthreads();
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    float v = 0.f;
    for (int t = 0; t < n_pad / 4; ++t) v += corr_word(rq[(size_t)t * N + col], &s_sel[4 * t]);
    y[col] = __float2half(__half2float(y[col]) + v);
}

void launch_w3_gemv(const W3Args& p, W3Mode mode, cudaStream_t st) {
    constexpr int NC = 2;
    const dim3 block(32, W3_KS), grid((p.N + 32 * NC - 1) / (32 * NC));
    const bool corr = p.n_sel > 0 && mode != W3Mode::kBaseOnly;
    if (corr && mode == W3Mode::kFused) {
        w3_gemv_kernel<NC, true><<<grid, block, 0, st>>>(p.a, p.xs, p.asum, p.qw3, p.scales, p.y, p.N, p.K, p.idx,
                                                         p.rscale, p.rq, p.n_sel);
        return;
    }
    w3_gemv_kernel<NC, false><<<grid, block, 0, st>>>(p.a, p.xs, p.asum, p.qw3, p.scales, p.y, p.N, p.K, nullptr,
                                                      nullptr, nullptr, 0);
    if (corr) w3_corr_kernel<<<(p.N + 255) / 256, 256, 0, st>>>(p.a, p.xs, p.idx, p.rscale, p.rq, p.y, p.N, p.n_sel);
}

void launch_w3a_gemv(const W3AArgs& p, cudaStream_t st) {
    constexpr int NC = 2;
    const dim3 block(32, W3_KS), grid((p.N + 32 * NC - 1) / (32 * NC));
    w3a_gemv_kernel<NC><<<grid, block, 0, st>>>(p.a, p.xs, p.asum, p.qw3, p.scales, p.offsets, p.y, p.N, p.K);
}

void launch_w3a_debug(const W3AArgs& p, int output_col, int32_t* group_dots,
                      float* group_values, float* output_sum, cudaStream_t st) {
    w3a_debug_kernel<<<1, 256, 0, st>>>(p.a, p.xs, p.asum, p.qw3, p.scales, p.offsets,
                                        group_dots, group_values, output_sum,
                                        output_col, p.N, p.K);
}

int w3_max_sel() { return W3_MAXSEL; }
