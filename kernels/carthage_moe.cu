// Grouped mixture-of-experts GEMVs for decode / verification passes (<= 16 rows), W4 experts in a VRAM slot cache.
//
// All cached experts live in one buffer, one fixed-layout slot each, so a kernel finds expert i's weights from its
// slot id: base + slot * stride + offset. One launch covers every expert a pass routes to, instead of ~10 launches
// per expert:
//   moe_gate_up   H[pair] = silu(gate(x_row)) * up(x_row)        (pair = one (expert, routed row); fp16)
//   moe_down      Y[pair] = down(H[pair])                        (fp32, on INT8-quantized H)
//   moe_combine   out[row] += each of that row's pairs, in ascending expert order, weight * Y[pair] (fp32, in place:
//                 a pass split into cache-sized chunks performs exactly the same sequence of additions)
// Each row is computed with exactly the same arithmetic whatever the number of rows or experts in the pass, so a
// token's result does not depend on how many rows share its pass (speculative verification stays exact).
//
// meta (int32): [n_exp x 3] = (slot, first pair, n_rows) per expert, pairs ordered expert-major (ascending expert),
// then pair_row[P] (row of each pair) and pair_widx[P] (index of the pair's routing weight in w [M*k]).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "carthage_wrow.cuh"  // router / gate rows as fp16 or fp32 (N5 P5)

#define MOE_KS 8
#define QCHUNK 64

__device__ __forceinline__ void w4_unpack_moe(uint32_t w, int32_t& lo, int32_t& hi) {
    // nibble order k0,k4,k1,k5,k2,k6,k3,k7 (see carthage_qlinear.cu): even nibbles -> k0..k3, odd -> k4..k7
    lo = (int32_t)(w & 0x0F0F0F0Fu);
    hi = (int32_t)((w >> 4) & 0x0F0F0F0Fu);
}

// Accumulates one W4 projection for up to MM rows: acc[m] = sum_k x[row_m, k] * w[k, col] (dequantized, per chunk).
template <int MM>
__device__ __forceinline__ void gemv_rows(const int32_t* __restrict__ a, const float* __restrict__ xs,
                                          const int32_t* __restrict__ asum, const int* rows, int nrows,
                                          const uint32_t* __restrict__ qw, const __half* __restrict__ scales,
                                          const __half* __restrict__ offsets, int col, int N, int K, int group,
                                          float* acc) {
    const int ngroups = K / group, words_per_group = group / 8, chunks_per_group = group / QCHUNK;
    const int kwords = K / 4, nchunks = K / QCHUNK, words_per_chunk = QCHUNK / 8;
    for (int g = threadIdx.y; g < ngroups; g += MOE_KS) {
        const float s = __half2float(scales[(size_t)g * N + col]);
        const float off = __half2float(offsets[(size_t)g * N + col]);
        for (int c = 0; c < chunks_per_group; ++c) {
            int isum[MM];
#pragma unroll
            for (int m = 0; m < MM; ++m) isum[m] = 0;
            const int w0 = g * words_per_group + c * words_per_chunk;
#pragma unroll 4
            for (int j = 0; j < words_per_chunk; ++j) {
                int32_t lo, hi;
                w4_unpack_moe(qw[(size_t)(w0 + j) * N + col], lo, hi);
                const int aw = (w0 + j) * 2;
#pragma unroll
                for (int m = 0; m < MM; ++m)
                    if (m < nrows) {
                        const int32_t* ar = a + (size_t)rows[m] * kwords;
                        isum[m] = __dp4a(ar[aw], lo, isum[m]);
                        isum[m] = __dp4a(ar[aw + 1], hi, isum[m]);
                    }
            }
            const int ch = g * chunks_per_group + c;
#pragma unroll
            for (int m = 0; m < MM; ++m)
                if (m < nrows)
                    // F3 (cloud review 2026-10-16): contraction pinned (as B12), identical in every MM instantiation
                    acc[m] = __fmaf_rn(xs[(size_t)rows[m] * nchunks + ch],
                                       __fmaf_rn(s, (float)isum[m], __fmul_rn(off, (float)asum[(size_t)rows[m] * nchunks + ch])),
                                       acc[m]);
        }
    }
}

struct ProjOff { long long qw, sc, of; };  // byte offsets of a projection's tensors inside a slot

template <int MM>
__global__ void __launch_bounds__(32 * MOE_KS) moe_gate_up_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint8_t* __restrict__ buf, long long stride, ProjOff pg, ProjOff pu, const int* __restrict__ meta,
    int n_exp, __half* __restrict__ H, int N, int K, int group) {
    const int e = blockIdx.y, col = blockIdx.x * 32 + threadIdx.x;
    const int slot = meta[e * 3], p0 = meta[e * 3 + 1], nrows = meta[e * 3 + 2];
    const int* pair_row = meta + n_exp * 3;
    int rows[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) rows[m] = m < nrows ? pair_row[p0 + m] : 0;
    float ag[MM], au[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) ag[m] = au[m] = 0.f;
    const uint8_t* base = buf + (size_t)slot * stride;
    if (col < N) {
        gemv_rows<MM>(a, xs, asum, rows, nrows, (const uint32_t*)(base + pg.qw), (const __half*)(base + pg.sc),
                      (const __half*)(base + pg.of), col, N, K, group, ag);
        gemv_rows<MM>(a, xs, asum, rows, nrows, (const uint32_t*)(base + pu.qw), (const __half*)(base + pu.sc),
                      (const __half*)(base + pu.of), col, N, K, group, au);
    }
    __shared__ float red[2][MOE_KS][MM][32];
#pragma unroll
    for (int m = 0; m < MM; ++m) { red[0][threadIdx.y][m][threadIdx.x] = ag[m]; red[1][threadIdx.y][m][threadIdx.x] = au[m]; }
    __syncthreads();
    if (threadIdx.y == 0 && col < N) {
        for (int m = 0; m < nrows; ++m) {
            float g = 0.f, u = 0.f;
#pragma unroll
            for (int t = 0; t < MOE_KS; ++t) { g += red[0][t][m][threadIdx.x]; u += red[1][t][m][threadIdx.x]; }
            // same roundings as the unfused path: fp16 projections, fp16 silu, fp16 product
            const float gh = __half2float(__float2half(g)), uh = __half2float(__float2half(u));
            const float sg = __half2float(__float2half(gh / (1.f + __expf(-gh))));
            H[(size_t)(p0 + m) * N + col] = __float2half(sg * uh);
        }
    }
}

template <int MM>
__global__ void __launch_bounds__(32 * MOE_KS) moe_down_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint8_t* __restrict__ buf, long long stride, ProjOff pd, const int* __restrict__ meta,
    float* __restrict__ Y, int N, int K, int group) {
    const int e = blockIdx.y, col = blockIdx.x * 32 + threadIdx.x;
    const int slot = meta[e * 3], p0 = meta[e * 3 + 1], nrows = meta[e * 3 + 2];
    int rows[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) rows[m] = p0 + (m < nrows ? m : 0);  // H is indexed by pair
    float acc[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) acc[m] = 0.f;
    const uint8_t* base = buf + (size_t)slot * stride;
    if (col < N)
        gemv_rows<MM>(a, xs, asum, rows, nrows, (const uint32_t*)(base + pd.qw), (const __half*)(base + pd.sc),
                      (const __half*)(base + pd.of), col, N, K, group, acc);
    __shared__ float red[MOE_KS][MM][32];
#pragma unroll
    for (int m = 0; m < MM; ++m) red[threadIdx.y][m][threadIdx.x] = acc[m];
    __syncthreads();
    if (threadIdx.y == 0 && col < N)
        for (int m = 0; m < nrows; ++m) {
            float v = 0.f;
#pragma unroll
            for (int t = 0; t < MOE_KS; ++t) v += red[t][m][threadIdx.x];
            Y[(size_t)(p0 + m) * N + col] = __half2float(__float2half(v));  // fp16 like the unfused down projection
        }
}

__global__ void moe_combine_kernel(const float* __restrict__ Y, const float* __restrict__ w,
                                   const int* __restrict__ meta, int n_exp, int P, float* __restrict__ out, int N) {
    const int r = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    const int* pair_row = meta + n_exp * 3;
    const int* pair_widx = pair_row + P;
    float acc = out[(size_t)r * N + col];
    for (int p = 0; p < P; ++p)  // pairs are in ascending expert order: a fixed summation order per row
        if (pair_row[p] == r) acc += Y[(size_t)p * N + col] * w[pair_widx[p]];
    out[(size_t)r * N + col] = acc;
}

void launch_moe_gate_up(const int32_t* a, const float* xs, const int32_t* asum, const uint8_t* buf, long long stride,
                        const long long* offs, const int* meta, int n_exp, int max_rows, __half* H, int N, int K,
                        int group, cudaStream_t st) {
    ProjOff pg{offs[0], offs[1], offs[2]}, pu{offs[3], offs[4], offs[5]};
    dim3 block(32, MOE_KS), grid((N + 31) / 32, n_exp);
#define L(MMV) moe_gate_up_kernel<MMV><<<grid, block, 0, st>>>(a, xs, asum, buf, stride, pg, pu, meta, n_exp, H, N, K, group)
    if (max_rows <= 1) L(1); else if (max_rows <= 2) L(2); else if (max_rows <= 4) L(4); else if (max_rows <= 8) L(8); else L(16);
#undef L
}

void launch_moe_down(const int32_t* a, const float* xs, const int32_t* asum, const uint8_t* buf, long long stride,
                     const long long* offs, const int* meta, int n_exp, int max_rows, float* Y, int N, int K,
                     int group, cudaStream_t st) {
    ProjOff pd{offs[6], offs[7], offs[8]};
    dim3 block(32, MOE_KS), grid((N + 31) / 32, n_exp);
#define L(MMV) moe_down_kernel<MMV><<<grid, block, 0, st>>>(a, xs, asum, buf, stride, pd, meta, Y, N, K, group)
    if (max_rows <= 1) L(1); else if (max_rows <= 2) L(2); else if (max_rows <= 4) L(4); else if (max_rows <= 8) L(8); else L(16);
#undef L
}

void launch_moe_combine(const float* Y, const float* w, const int* meta, int n_exp, int P, float* out, int M, int N,
                        cudaStream_t st) {
    dim3 block(256), grid((N + 255) / 256, M);
    moe_combine_kernel<<<grid, block, 0, st>>>(Y, w, meta, n_exp, P, out, N);
}


// ---- routing, shared by the Python engine (runtime/moe.py) and the native runtime: one block per row, fp32 logits
// accumulated in a fixed order, softmax and top-k by one thread (ties -> lowest expert index), optional
// renormalization of the top-k weights. probs [M, E] (full softmax), idx [M, k] int32, w [M, k] fp32.
#define ROUTE_MAX_E 512
// router logits: one warp per (row, expert); lanes take a fixed strided slice of H (coalesced) and a fixed shuffle
// tree combines them - deterministic and independent of the number of rows in the pass (exact speculation). The
// previous one-thread-per-expert serial dot product (strided loads, one block per row) cost ~140 us per routed row
// on DeepSeek-V2-Lite (64 experts x 2048): ~3.6 ms of every decoded token.
// W: the router rows' type (fp16, or fp32 for a f32_norms file: carthage_wrow.cuh).
template <typename W>
__global__ void moe_logits_kernel(const __half* __restrict__ h, const W* __restrict__ router, int E, int H,
                                  float* __restrict__ lg_out) {
    const int m = blockIdx.y, e = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (e >= E) return;
    const __half* x = h + (size_t)m * H;
    const W* r = router + (size_t)e * H;
    float s = 0.f;
    for (int i = lane; i < H; i += 32) s = wrow_acc(s, x[i], r[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) lg_out[(size_t)m * E + e] = s;
}

__global__ void moe_route_kernel(const float* logits, int E, int k, bool norm, float scale,  // may alias probs
                                 float* probs, int* __restrict__ idx, float* __restrict__ w) {
    // RT1 (results/step5/PREREG_MLA1_RT1.md): the same values as the former one-thread routine, computed by the whole
    // block where that cannot change a rounding: max (fmaxf is order-independent, NaN ignored either way), exp and
    // the division per element; the softmax SUM, the top-k weight total and norm / scale stay serial in the same order;
    // top-k = block argmax with the same rule (largest value among lg >= 0, first index on ties, then marked -1).
    const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    __shared__ float lg[ROUTE_MAX_E];
    __shared__ float s_v[32], s_sum, s_mx;
    __shared__ int s_i[32];
    for (int e = tid; e < E; e += blockDim.x) lg[e] = logits[(size_t)m * E + e];
    __syncthreads();
    float mx = -INFINITY;
    for (int e = tid; e < E; e += blockDim.x) mx = fmaxf(mx, lg[e]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) s_v[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = -INFINITY;
        for (int i = 0; i < nw; ++i) g = fmaxf(g, s_v[i]);
        s_mx = g;
    }
    __syncthreads();
    mx = s_mx;
    for (int e = tid; e < E; e += blockDim.x) lg[e] = __expf(lg[e] - mx);
    __syncthreads();
    if (tid == 0) {
        float sum = 0.f;
        for (int e = 0; e < E; ++e) sum += lg[e];
        s_sum = sum;
    }
    __syncthreads();
    const float sum = s_sum;
    for (int e = tid; e < E; e += blockDim.x) { lg[e] = lg[e] / sum; probs[(size_t)m * E + e] = lg[e]; }
    __syncthreads();
    float tot = 0.f;  // meaningful on thread 0 only
    for (int j = 0; j < k; ++j) {
        float bv = 0.f;
        int bi = -1;  // this thread's best valid (lg >= 0) element, first index on ties (e ascending per thread)
        for (int e = tid; e < E; e += blockDim.x)
            if (lg[e] >= 0.f && (bi < 0 || lg[e] > bv)) { bv = lg[e]; bi = e; }
        for (int o = 16; o > 0; o >>= 1) {  // larger value wins; equal values: smaller index; -1 never wins
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            int best = -1;
            float vb = 0.f;
            for (int i = 0; i < nw; ++i)
                if (s_i[i] >= 0 && (best < 0 || s_v[i] > vb || (s_v[i] == vb && s_i[i] < best))) { vb = s_v[i]; best = s_i[i]; }
            if (best < 0) {  // non-finite router logits: no valid choice; never index lg[-1]
                idx[m * k + j] = j % E;
                w[m * k + j] = 0.f;
            } else {
                idx[m * k + j] = best;
                w[m * k + j] = lg[best];
                tot += lg[best];
                lg[best] = -1.f;  // taken
            }
        }
        __syncthreads();
    }
    if (tid != 0) return;
    if (norm)
        for (int j = 0; j < k; ++j) w[m * k + j] = w[m * k + j] / tot;
    if (scale != 1.f)  // DeepSeek routed_scaling_factor
        for (int j = 0; j < k; ++j) w[m * k + j] = w[m * k + j] * scale;
}

// sigmoid(h . g) per row (Qwen2-MoE shared-expert gate): fixed-order partial sums + fixed tree reduction
// W: the gate row's type, as moe_logits_kernel (its own reduction: the two are not merged).
template <typename W>
__global__ void gate_sigmoid_kernel(const __half* __restrict__ h, const W* __restrict__ g, int H,
                                    float* __restrict__ out) {
    const int m = blockIdx.x;
    __shared__ float part[256];
    float s = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) s = wrow_acc(s, h[(size_t)m * H + i], g[i]);
    part[threadIdx.x] = s;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) part[threadIdx.x] += part[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[m] = 1.f / (1.f + __expf(-part[0]));
}

template <typename W>
static bool moe_route_rows(const __half* h, const W* router, int M, int E, int H, int k, bool norm, float scale,
                           float* probs, int* idx, float* w, cudaStream_t st) {
    if (E > ROUTE_MAX_E || k > E) return false;
    // logits into probs (overwritten in place with the probabilities by moe_route_kernel: each row reads its own
    // logits into shared memory before writing)
    moe_logits_kernel<W><<<dim3((E + 7) / 8, M), 256, 0, st>>>(h, router, E, H, probs);
    moe_route_kernel<<<M, 128, 0, st>>>(probs, E, k, norm, scale, probs, idx, w);
    return true;
}
bool launch_moe_route(const __half* h, const __half* router, int M, int E, int H, int k, bool norm, float scale,
                      float* probs, int* idx, float* w, cudaStream_t st) {
    return moe_route_rows(h, router, M, E, H, k, norm, scale, probs, idx, w, st);
}
bool launch_moe_route(const __half* h, const float* router, int M, int E, int H, int k, bool norm, float scale,
                      float* probs, int* idx, float* w, cudaStream_t st) {  // f32 router rows
    return moe_route_rows(h, router, M, E, H, k, norm, scale, probs, idx, w, st);
}

void launch_gate_sigmoid(const __half* h, const __half* g, int M, int H, float* out, cudaStream_t st) {
    gate_sigmoid_kernel<__half><<<M, 256, 0, st>>>(h, g, H, out);
}
void launch_gate_sigmoid(const __half* h, const float* g, int M, int H, float* out, cudaStream_t st) {  // f32 gate row
    gate_sigmoid_kernel<float><<<M, 256, 0, st>>>(h, g, H, out);
}
