// Gated DeltaNet mixer (qwen3_5_moe, N35 P8): the four kernels between the mixer's projections. Shared by the torch
// extension (the kernel-backed reference) and the native runtime; runtime/engine.py deltanet_mix is the float oracle.
//   dn_gates       beta = sigmoid(h . b), decay = exp(-exp(A_log) * softplus(h . a + dt_bias))   per (row, value head)
//   dn_conv        causal depthwise conv over the slot's window + SiLU, q and k L2-normalised per key head
//   dn_step        S *= decay; S += k (x) ((v - S^T k) * beta); out = S^T q                      per (value head, column)
//   dn_gated_norm  half(out * rsqrt(mean(out^2) + eps) * gain * SiLU(z))                         per (row, value head)
// One rule for any number of rows: a pass's rows of one slot are taken in row order by the block of the slot's first
// row, token by token, so 16 rows in one launch and sixteen 1-row launches run the same instructions on the same
// values (the plan's split independence; G432). Rows of different slots never share a block. The exception is
// dn_chunk_kernel (N5 G614 b, below): in a pass of one slot at consecutive positions, the whole chunks of an
// absolute grid of CH positions run chunk-parallel (reassociation), every other row the same serial step.
// Every product and sum that a compiler could contract is written out (fmaf, __fmul_rn, __fadd_rn, __fsub_rn,
// __fdiv_rn): the extension's nvcc command line and the native one give the same bits. All arithmetic is fp32; h, the
// projections and the gated norm's output are fp16 (convention a, research/n5/results/n35/precision).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <atomic>

#include "carthage_block_sum.cuh"  // the gated norm's reduction (LayerNorm's)
#include "carthage_wrow.cuh"       // the float-row dot product the router logits use

#define DN_L2_EPS 1e-6f  // runtime/engine.py DELTANET_L2_EPS
#define DN_CONV_MAX 8    // taps the conv kernel keeps a row history for (launch_dn_conv refuses a wider kernel)

__device__ __forceinline__ float dn_sigmoid(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }
__device__ __forceinline__ float dn_silu(float x) { return __fmul_rn(x, dn_sigmoid(x)); }
// torch.nn.functional.softplus (beta 1, threshold 20)
__device__ __forceinline__ float dn_softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }

// True on the block of a slot's first row in the pass: that block runs the slot's rows, the others return.
__device__ __forceinline__ bool dn_first_row(const int64_t* slot, int r0) {
    for (int j = 0; j < r0; ++j)
        if (slot[j] == slot[r0]) return false;
    return true;
}

// one warp per (row, value head, a | b): the float-row dot product of the router logits, then one fixed expression
__global__ void dn_gates_kernel(const __half* __restrict__ h, const float* __restrict__ a, const float* __restrict__ b,
                                const float* __restrict__ A_log, const float* __restrict__ dt_bias, int VH, int H,
                                float* __restrict__ beta, float* __restrict__ decay) {
    const int m = blockIdx.y, u = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (u >= 2 * VH) return;
    const int vh = u >> 1;
    const float s = wrow_dot_warp(h + (size_t)m * H, ((u & 1) ? b : a) + (size_t)vh * H, H, lane);
    if (lane) return;
    if (u & 1) beta[(size_t)m * VH + vh] = dn_sigmoid(s);
    else decay[(size_t)m * VH + vh] = expf(-__fmul_rn(expf(A_log[vh]), dn_softplus(__fadd_rn(s, dt_bias[vh]))));
}

void launch_dn_gates(const __half* h, const float* a, const float* b, const float* A_log, const float* dt_bias, int M,
                     int VH, int H, float* beta, float* decay, cudaStream_t st) {
    dn_gates_kernel<<<dim3((2 * VH + 7) / 8, M), 256, 0, st>>>(h, a, b, A_log, dt_bias, VH, H, beta, decay);
}

// One block per (slot's first row, head): key heads of q, key heads of k, then the value heads of v. pre [M, C] is the
// qkv projection, C = 2 KH DK + VH DV channels in the order q | k | v; w [C, CK] the taps, tap CK - 1 on the current
// token; win [slots, C, CK - 1] the slot's last CK - 1 projections, oldest first, replaced by the pass's last ones.
// out [M, C] fp32: SiLU(conv), q and k times rsqrt(sum of squares over the head + 1e-6), q also times qscale.
__global__ void __launch_bounds__(256) dn_conv_kernel(const __half* __restrict__ pre, const float* __restrict__ w,
                                                      float* __restrict__ win, const int64_t* __restrict__ slot,
                                                      float* __restrict__ out, int M, int KH, int DK, int VH, int DV,
                                                      int CK, float qscale) {
    const int r0 = blockIdx.y, u = blockIdx.x, tid = threadIdx.x;
    if (!dn_first_row(slot, r0)) return;
    const int64_t sl = slot[r0];
    const int C = 2 * KH * DK + VH * DV;
    const bool keyed = u < 2 * KH;  // q or k: L2-normalised over the head
    const int W = keyed ? DK : DV, c0 = keyed ? u * DK : 2 * KH * DK + (u - 2 * KH) * DV;
    float* wn = win + (size_t)sl * C * (CK - 1);
    __shared__ __align__(16) float part[8];
    int back[DN_CONV_MAX] = {};  // back[d]: the row of the slot's token d before the current one (valid for d <= n)
    int n = 0;              // the slot's tokens before the current one in this pass
    for (int t = r0; t < M; ++t) {
        if (slot[t] != sl) continue;
        for (int d = CK - 1; d > 0; --d) back[d] = back[d - 1];
        back[0] = t;
        float s = 0.f;
        for (int c = tid; c < W; c += 256) {
            const size_t ch = (size_t)c0 + c;
            float acc = 0.f;
            for (int j = 0; j < CK; ++j) {  // tap j reads the token CK - 1 - j back: the window before this pass's rows
                const int d = CK - 1 - j;
                const float x = d > n ? wn[ch * (CK - 1) + n + j] : __half2float(pre[(size_t)back[d] * C + ch]);
                acc = fmaf(x, w[ch * CK + j], acc);
            }
            const float y = dn_silu(acc);
            out[(size_t)t * C + ch] = y;
            s = fmaf(y, y, s);
        }
        if (keyed) {
            const float r = rsqrtf(__fadd_rn(block_sum_256(s, part), DN_L2_EPS));
            for (int c = tid; c < W; c += 256) {
                float* o = out + (size_t)t * C + c0 + c;
                const float y = __fmul_rn(*o, r);
                *o = u < KH ? __fmul_rn(y, qscale) : y;
            }
        }
        ++n;
    }
    for (int c = tid; c < W; c += 256) {  // the new window: the last CK - 1 columns of [old window | this pass's rows]
        const size_t ch = (size_t)c0 + c;
        float nw[DN_CONV_MAX];
        for (int j = 0; j < CK - 1; ++j)
            nw[j] = n + j < CK - 1 ? wn[ch * (CK - 1) + n + j] : __half2float(pre[(size_t)back[CK - 2 - j] * C + ch]);
        for (int j = 0; j < CK - 1; ++j) wn[ch * (CK - 1) + j] = nw[j];
    }
}

// false = not launched: the conv kernel's tap count is outside 2..DN_CONV_MAX (dn_refusal: the engine's load check)
bool launch_dn_conv(const __half* pre, const float* w, float* win, const int64_t* slot, float* out, int M, int KH,
                    int DK, int VH, int DV, int CK, cudaStream_t st) {
    if (CK < 2 || CK > DN_CONV_MAX) return false;
    const float qscale = (float)(1.0 / sqrt((double)DK));
    dn_conv_kernel<<<dim3(2 * KH + VH, M), 256, 0, st>>>(pre, w, win, slot, out, M, KH, DK, VH, DV, CK, qscale);
    return true;
}

// One token of the serial recurrence on one state column (DK values at col[k * stride]); dn_step_kernel and
// dn_chunk_kernel's rows off the chunk grid both run it, so a row walked serially has the same bytes in either.
__device__ __forceinline__ float dn_col_step(float* col, int stride, const float* sq, const float* sk, int DK, float de,
                                             float be, float v) {
    float dot = 0.f;
    for (int k = 0; k < DK; ++k) {
        const float s = __fmul_rn(col[(size_t)k * stride], de);
        col[(size_t)k * stride] = s;
        dot = __fmaf_rn(s, sk[k], dot);
    }
    const float delta = __fmul_rn(__fsub_rn(v, dot), be);
    float o = 0.f;
    for (int k = 0; k < DK; ++k) {
        const float s = __fmaf_rn(sk[k], delta, col[(size_t)k * stride]);
        col[(size_t)k * stride] = s;
        o = __fmaf_rn(s, sq[k], o);
    }
    return o;
}

// One block per (slot's first row, value head, tile of TC value columns), one thread per column. The tile of
// S [slots, VH, DK, DV] is held in shared memory for the slot's rows of the pass: read once, written once. Per token
// and column d, k ascending in one accumulator:
//   s_k = S[k][d] * decay;  dot = fma(s_k, key[k], dot);  delta = (v[d] - dot) * beta
//   s_k = fma(key[k], delta, s_k);  out[d] = fma(s_k, q[k], out[d])
// c [M, C] is dn_conv's output; value head vh reads key head vh / (VH / KH). Columns never read one another, so the
// tile width changes no value.
__global__ void dn_step_kernel(const float* __restrict__ c, const float* __restrict__ beta,
                               const float* __restrict__ decay, float* __restrict__ S,
                               const int64_t* __restrict__ slot, float* __restrict__ out, int M, int KH, int DK, int VH,
                               int DV, int TC) {
    const int r0 = blockIdx.y, tiles = (DV + TC - 1) / TC, vh = blockIdx.x / tiles, tid = threadIdx.x;
    if (!dn_first_row(slot, r0)) return;
    const int64_t sl = slot[r0];
    const int d = (blockIdx.x % tiles) * TC + tid, kh = vh / (VH / KH), C = 2 * KH * DK + VH * DV;
    const bool live = d < DV;
    extern __shared__ __align__(16) float sh[];  // q [DK] | key [DK] | the tile's columns [DK][TC]
    float *sq = sh, *sk = sh + DK, *col = sh + 2 * DK + tid;
    float* Sp = S + (((size_t)sl * VH + vh) * DK) * DV + d;
    if (live)
        for (int k = 0; k < DK; ++k) col[(size_t)k * TC] = Sp[(size_t)k * DV];
    for (int t = r0; t < M; ++t) {
        if (slot[t] != sl) continue;
        const float* ct = c + (size_t)t * C;
        for (int k = tid; k < DK; k += blockDim.x) {
            sq[k] = ct[kh * DK + k];
            sk[k] = ct[(KH + kh) * DK + k];
        }
        __syncthreads();
        if (live)
            out[((size_t)t * VH + vh) * DV + d] =
                dn_col_step(col, TC, sq, sk, DK, decay[(size_t)t * VH + vh], beta[(size_t)t * VH + vh],
                            ct[2 * KH * DK + vh * DV + d]);
        __syncthreads();  // q and key are rewritten by the slot's next token
    }
    if (live)
        for (int k = 0; k < DK; ++k) Sp[(size_t)k * DV] = col[(size_t)k * TC];
}

// dn_step's tile: as many state columns as the device's shared memory per block holds beside q and key, in whole
// warps, at most DV and at most 256 threads. 0 = no launch: not one warp of columns fits (a key dimension past ~190 at
// 48 KB with more than a warp of columns), or VH is not a multiple of KH.
// cudaDevAttrMaxSharedMemoryPerBlock of the current device, 0 when the query fails. Per device, and only a query
// that succeeded is kept: a failed one gives 0 (no launch) this call, not forever (N5 G593 (j)); a benign race
// writes the same value. dn_step_tile and dn_chunk_rows size their blocks by it.
static int dn_shared_per_block() {
    static std::atomic<int> cache[64] = {};
    int dev = 0, shmax = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (dev >= 0 && dev < 64) shmax = cache[dev].load(std::memory_order_relaxed);
    if (!shmax) {
        if (cudaDeviceGetAttribute(&shmax, cudaDevAttrMaxSharedMemoryPerBlock, dev) != cudaSuccess) return 0;
        if (dev >= 0 && dev < 64) cache[dev].store(shmax, std::memory_order_relaxed);
    }
    return shmax;
}

int dn_step_tile(int KH, int DK, int VH, int DV) {
    const int shmax = dn_shared_per_block();
    if (!shmax || KH < 1 || VH % KH != 0 || DK < 1 || DV < 1) return 0;
    const long long fit = ((long long)shmax / 4 - 2LL * DK) / DK;
    int TC = (int)(fit < 256 ? fit : 256);
    if (TC >= DV) TC = DV;
    else TC -= TC % 32;
    return TC < 1 ? 0 : TC;
}

// ---- N5 G614 (b): the chunk-parallel form of the same recurrence, for prefill passes -----------------------------
// Derivation (exact arithmetic; the WY / UT form of the delta rule with a per-token decay, Yang, Kautz and
// Hatamizadeh 2024, "Gated Delta Networks", the form of transformers' chunk_gated_delta_rule). One state column s
// (DK values; columns never meet, as above). A chunk of CH tokens i = 0..CH-1 starts from s0. Write g_i the decay,
// b_i beta, and for j <= i
//   D[i][j] = g_{j+1} ... g_i (D[i][i] = 1),   G_i = g_0 ... g_i = D[i][0] g_0.
// The serial step is s_i = g_i s_{i-1} + k_i u_i with u_i = b_i (v_i - k_i . (g_i s_{i-1})). Unrolled,
//   s_i = G_i s0 + sum_{j <= i} D[i][j] k_j u_j,   so   g_i s_{i-1} = G_i s0 + sum_{j < i} D[i][j] k_j u_j   and
//   u_i + sum_{j < i} b_i D[i][j] (k_i . k_j) u_j = b_i (v_i - G_i (k_i . s0)):
// a unit lower-triangular system (I + A) u = w, A[i][j] = b_i D[i][j] (k_i . k_j) for j < i, w_i = b_i (v_i - G_i
// k_i . s0), solved by forward substitution. Then the reads and the state at the chunk's end:
//   o_i = s_i . q_i = G_i (q_i . s0) + sum_{j <= i} D[i][j] (q_i . k_j) u_j
//   s_CH = G_{CH-1} s0 + sum_j D[CH-1][j] k_j u_j.
// Nothing is divided and every factor of D and G is a product of decays in [0, 1], so a decay that underflows to 0
// gives 0, not 0 / 0. Only the order of the products and sums differs from the serial walk: reassociation tier.
//
// The chunk grid is absolute: grid chunk n holds the slot's positions [n CH, (n + 1) CH). A pass takes as chunks only
// the grid chunks it holds whole; its rows before the first and after the last run the serial step (dn_col_step), so a
// row's bytes depend on whether its grid chunk lay whole in its pass, never on where the pass began. CH (16 or 32)
// divides R = 512: an R-row piece at a multiple of R is R / CH whole chunks, and the state at every multiple of R is
// a chunk end (stage 5's canonical cut, stage 6's snapshots).
//
// One block per (value head, tile of 32 state columns), 256 threads: lane = kp + 8 cg, column cl = cg + 4 warp; the
// thread holds the tile's column cl at keys k = 4 (kp + 8 j) + e (j < KV, e < 4) in registers, DK <= 32 KV (padded
// keys are 0). Per chunk: q and k rows to shared memory; k . s0 and q . s0 as partial sums reduced over the 8 key
// parts by shuffles; the decay products; the two Gram triangles; the forward substitution (one thread per column);
// the reads; the state.
#define DN_CHUNK_TC 32  // state columns per block
#define DN_CHUNK_THREADS 256
#define DN_CHUNK_KV_MAX 8  // keys up to 256 (KV is a template argument: the tile lives in registers)

// floats of shared memory dn_chunk_kernel<CH, KV> takes: q and k [CH][32 KV + 4], u [CH][TC], D-then-A and P
// [CH][CH + 1], and four [CH] rows (decay, beta, G, D[CH - 1][.])
__host__ __device__ constexpr int dn_chunk_floats(int CH, int KV) {
    return 2 * CH * (32 * KV + 4) + CH * DN_CHUNK_TC + 2 * CH * (CH + 1) + 4 * CH;
}

template <int CH, int KV>
__global__ void __launch_bounds__(DN_CHUNK_THREADS)
dn_chunk_kernel(const float* __restrict__ c, const float* __restrict__ beta, const float* __restrict__ decay,
                float* __restrict__ S, const int64_t* __restrict__ slot, const int64_t* __restrict__ pos,
                float* __restrict__ out, int M, int KH, int DK, int VH, int DV) {
    constexpr int DKP = 32 * KV, TC = DN_CHUNK_TC, LD = CH + 1, RPT = CH / 8;  // RPT: rows per key part
    constexpr int RS = DKP + 4;  // a q / k row in shared memory: rows j, j + 1 start 4 banks apart (Gram reads)
    static_assert(CH % 8 == 0 && CH >= 16, "the serial phase holds the tile in the q | k buffers");
    extern __shared__ __align__(16) float sh[];
    float *sK = sh, *sQ = sK + CH * RS, *sU = sQ + CH * RS, *sD = sU + CH * TC, *sP = sD + CH * LD;
    float *sg = sP + CH * LD, *sb = sg + CH, *sG = sb + CH, *sL = sG + CH;
    const int tid = threadIdx.x, lane = tid & 31, kp = lane & 7, cl = (lane >> 3) + 4 * (tid >> 5);
    const int tiles = (DV + TC - 1) / TC, vh = blockIdx.x / tiles, d0 = (blockIdx.x % tiles) * TC;
    const int kh = vh / (VH / KH), C = 2 * KH * DK + VH * DV, d = d0 + cl;
    const bool live = d < DV;
    const int64_t sl = slot[0], p0 = pos[0];
    float* Sp = S + ((size_t)sl * VH + vh) * DK * DV + d;
    float s[KV][4];
#pragma unroll
    for (int j = 0; j < KV; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int k = 4 * (kp + 8 * j) + e;
            s[j][e] = live && k < DK ? Sp[(size_t)k * DV] : 0.f;
        }
    // the serial walk over rows [a, b): the tile in shared memory as dn_step_kernel holds it, one thread per column
    auto serial = [&](int a, int b) {
        if (a >= b) return;
        float *col = sK, *sq = sU, *sk = sU + DKP;  // the tile [DKP][TC] in the q | k buffers; q and key in u's
        __syncthreads();
#pragma unroll
        for (int j = 0; j < KV; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) col[(4 * (kp + 8 * j) + e) * TC + cl] = s[j][e];
        for (int t = a; t < b; ++t) {
            const float* ct = c + (size_t)t * C;
            for (int k = tid; k < DK; k += DN_CHUNK_THREADS) {
                sq[k] = ct[kh * DK + k];
                sk[k] = ct[(KH + kh) * DK + k];
            }
            __syncthreads();
            if (tid < TC && d0 + tid < DV)
                out[((size_t)t * VH + vh) * DV + d0 + tid] =
                    dn_col_step(col + tid, TC, sq, sk, DK, decay[(size_t)t * VH + vh], beta[(size_t)t * VH + vh],
                                ct[2 * KH * DK + vh * DV + d0 + tid]);
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < KV; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[j][e] = col[(4 * (kp + 8 * j) + e) * TC + cl];
        __syncthreads();
    };
    const int head = (int)min((int64_t)M, (CH - p0 % CH) % CH), nch = (M - head) / CH;
    serial(0, nch ? head : M);
    for (int n = 0; n < nch; ++n) {
        const int r0 = head + n * CH;
        // P0: the chunk's q and k rows (keys past DK are 0) and gates
        for (int x = tid; x < CH * DKP; x += DN_CHUNK_THREADS) {
            const int i = x / DKP, k = x % DKP;
            const float* ct = c + (size_t)(r0 + i) * C;
            sQ[i * RS + k] = k < DK ? ct[kh * DK + k] : 0.f;
            sK[i * RS + k] = k < DK ? ct[(KH + kh) * DK + k] : 0.f;
        }
        if (tid < CH) {
            sg[tid] = decay[(size_t)(r0 + tid) * VH + vh];
            sb[tid] = beta[(size_t)(r0 + tid) * VH + vh];
        }
        __syncthreads();
        // P1: the decay products D, G and D[CH - 1][.] (one thread per row) | k_i . s0 and q_i . s0, kept by part i % 8
        if (tid < CH) {
            const int i = tid;
            float m = 1.f;
            sD[i * LD + i] = 1.f;
            if (i == CH - 1) sL[i] = 1.f;
            for (int j = i - 1; j >= 0; --j) {
                m = __fmul_rn(m, sg[j + 1]);
                sD[i * LD + j] = m;
                if (i == CH - 1) sL[j] = m;
            }
            sG[i] = __fmul_rn(m, sg[0]);
        }
        float ks[RPT], qs[RPT];
#pragma unroll
        for (int i = 0; i < CH; ++i) {
            const float4* k4 = reinterpret_cast<const float4*>(sK + i * RS);
            const float4* q4 = reinterpret_cast<const float4*>(sQ + i * RS);
            float a = 0.f, b = 0.f;
#pragma unroll
            for (int j = 0; j < KV; ++j) {
                const float4 kv = k4[kp + 8 * j], qv = q4[kp + 8 * j];
                a = __fmaf_rn(kv.x, s[j][0], a); a = __fmaf_rn(kv.y, s[j][1], a);
                a = __fmaf_rn(kv.z, s[j][2], a); a = __fmaf_rn(kv.w, s[j][3], a);
                b = __fmaf_rn(qv.x, s[j][0], b); b = __fmaf_rn(qv.y, s[j][1], b);
                b = __fmaf_rn(qv.z, s[j][2], b); b = __fmaf_rn(qv.w, s[j][3], b);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {  // the same sum in all 8 lanes: x + y == y + x exactly
                a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, o));
                b = __fadd_rn(b, __shfl_xor_sync(0xffffffffu, b, o));
            }
            if ((i & 7) == kp) { ks[i >> 3] = a; qs[i >> 3] = b; }
        }
        __syncthreads();
        // P2: w into u's buffer and G_i (q_i . s0) kept for the read | the Gram triangles: P, and A in D's place
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int i = kp + 8 * r;
            const float v = live ? c[(size_t)(r0 + i) * C + 2 * KH * DK + vh * DV + d] : 0.f;
            sU[i * TC + cl] = __fmul_rn(__fsub_rn(v, __fmul_rn(sG[i], ks[r])), sb[i]);
            qs[r] = __fmul_rn(sG[i], qs[r]);
        }
        for (int x = tid; x < CH * (CH + 1) / 2; x += DN_CHUNK_THREADS) {  // x = i (i + 1) / 2 + j, j <= i
            int i = (int)((sqrtf(8.f * x + 1.f) - 1.f) * 0.5f);
            while (i * (i + 1) / 2 > x) --i;
            while ((i + 1) * (i + 2) / 2 <= x) ++i;
            const int j = x - i * (i + 1) / 2;
            const float4 *ki = reinterpret_cast<const float4*>(sK + i * RS),
                         *kj = reinterpret_cast<const float4*>(sK + j * RS),
                         *qi = reinterpret_cast<const float4*>(sQ + i * RS);
            float kk = 0.f, qk = 0.f;
            for (int g = 0; g < DKP / 4; ++g) {
                const float4 a = ki[g], b = kj[g], q = qi[g];
                kk = __fmaf_rn(a.x, b.x, kk); kk = __fmaf_rn(a.y, b.y, kk);
                kk = __fmaf_rn(a.z, b.z, kk); kk = __fmaf_rn(a.w, b.w, kk);
                qk = __fmaf_rn(q.x, b.x, qk); qk = __fmaf_rn(q.y, b.y, qk);
                qk = __fmaf_rn(q.z, b.z, qk); qk = __fmaf_rn(q.w, b.w, qk);
            }
            const float Dij = sD[i * LD + j];
            sP[i * LD + j] = __fmul_rn(Dij, qk);
            if (j < i) sD[i * LD + j] = __fmul_rn(__fmul_rn(sb[i], Dij), kk);
        }
        __syncthreads();
        // P3: (I + A) u = w by forward substitution, one thread per column
        if (kp == 0)
            for (int i = 1; i < CH; ++i) {
                float u = sU[i * TC + cl];
                for (int j = 0; j < i; ++j) u = __fmaf_rn(-sD[i * LD + j], sU[j * TC + cl], u);
                sU[i * TC + cl] = u;
            }
        __syncthreads();
        // P4: the reads (rows i % 8 == kp) and the state at the chunk's end
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int i = kp + 8 * r;
            float o = qs[r];
            for (int j = 0; j <= i; ++j) o = __fmaf_rn(sP[i * LD + j], sU[j * TC + cl], o);
            if (live) out[((size_t)(r0 + i) * VH + vh) * DV + d] = o;
        }
        const float gC = sG[CH - 1];
#pragma unroll
        for (int j = 0; j < KV; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[j][e] = __fmul_rn(gC, s[j][e]);
        for (int i = 0; i < CH; ++i) {
            const float us = __fmul_rn(sL[i], sU[i * TC + cl]);
            const float4* k4 = reinterpret_cast<const float4*>(sK + i * RS);
#pragma unroll
            for (int j = 0; j < KV; ++j) {
                const float4 kv = k4[kp + 8 * j];
                s[j][0] = __fmaf_rn(kv.x, us, s[j][0]); s[j][1] = __fmaf_rn(kv.y, us, s[j][1]);
                s[j][2] = __fmaf_rn(kv.z, us, s[j][2]); s[j][3] = __fmaf_rn(kv.w, us, s[j][3]);
            }
        }
        __syncthreads();  // the next chunk rewrites q, k, u, D and P
    }
    if (nch) serial(head + nch * CH, M);
#pragma unroll
    for (int j = 0; j < KV; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int k = 4 * (kp + 8 * j) + e;
            if (live && k < DK) Sp[(size_t)k * DV] = s[j][e];
        }
}

// Resident blocks per SM of dn_chunk_kernel<CH, KV> on the current device (cudaOccupancyMaxActiveBlocksPerMultiprocessor:
// its registers and shared memory against the SM's), 0 when the query fails
template <int CH>
static int dn_chunk_blocks(int KV) {
    const size_t smem = (size_t)dn_chunk_floats(CH, KV) * 4;
    int n = 0;
    cudaError_t e = cudaErrorInvalidValue;
#define DN_CHUNK_OCC(N) \
    case N: e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, dn_chunk_kernel<CH, N>, DN_CHUNK_THREADS, smem); break;
    switch (KV) {
        DN_CHUNK_OCC(1) DN_CHUNK_OCC(2) DN_CHUNK_OCC(3) DN_CHUNK_OCC(4)
        DN_CHUNK_OCC(5) DN_CHUNK_OCC(6) DN_CHUNK_OCC(7) DN_CHUNK_OCC(8)
        default: break;
    }
#undef DN_CHUNK_OCC
    return e == cudaSuccess ? n : 0;
}

// The chunk length dn_chunk_kernel takes for this geometry on the current device, 0 = no chunked path (VH not a
// multiple of KH, DK > 256, or neither length fits a block's shared memory). Of the lengths 32 and 16 (both divide
// R = 512) whose shared memory fits one block (cudaDevAttrMaxSharedMemoryPerBlock), the one with more resident blocks
// per SM, the longer on a tie: the kernel is bound by its warps' latency, not its arithmetic [measured with ncu on
// KAT's shape: 25% occupancy at 32 (one 46.8 KB block per SM), 50% at 16, 13.6 against 9.3 us per row and layer;
// research/n5/results/n35/dnchunk/README.md]. Derived from the device and DK only, so stable per GPU and model.
int dn_chunk_rows(int KH, int DK, int VH, int DV) {
    if (KH < 1 || VH < 1 || VH % KH != 0 || DK < 1 || DV < 1 || DK > 32 * DN_CHUNK_KV_MAX) return 0;
    const int KV = (DK + 31) / 32;
    static std::atomic<int> cache[64][DN_CHUNK_KV_MAX + 1] = {};  // CH + 1 per device and KV, 0 = not asked yet
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    const bool cached = dev >= 0 && dev < 64;
    if (cached && cache[dev][KV].load(std::memory_order_relaxed)) return cache[dev][KV].load() - 1;
    const long long sh = dn_shared_per_block();
    if (!sh) return 0;  // not cached: a failed query is retried (G593 (j))
    const bool fit32 = (long long)dn_chunk_floats(32, KV) * 4 <= sh, fit16 = (long long)dn_chunk_floats(16, KV) * 4 <= sh;
    const int b32 = fit32 ? dn_chunk_blocks<32>(KV) : 0, b16 = fit16 ? dn_chunk_blocks<16>(KV) : 0;
    if ((fit32 && !b32) || (fit16 && !b16)) return 0;  // an occupancy query failed: not cached either
    const int CH = b32 && b32 >= b16 ? 32 : b16 ? 16 : 0;
    if (cached) cache[dev][KV].store(CH + 1, std::memory_order_relaxed);
    return CH;
}

template <int CH>
static bool dn_chunk_launch(const float* c, const float* beta, const float* decay, float* S, const int64_t* slot,
                            const int64_t* pos, float* out, int M, int KH, int DK, int VH, int DV, cudaStream_t st) {
    const int KV = (DK + 31) / 32;
    const dim3 grid(VH * ((DV + DN_CHUNK_TC - 1) / DN_CHUNK_TC));
    const size_t smem = (size_t)dn_chunk_floats(CH, KV) * 4;
#define DN_CHUNK_CASE(N)                                                                                         \
    case N:                                                                                                      \
        dn_chunk_kernel<CH, N><<<grid, DN_CHUNK_THREADS, smem, st>>>(c, beta, decay, S, slot, pos, out, M, KH, DK, \
                                                                      VH, DV);                                   \
        return true;
    switch (KV) {
        DN_CHUNK_CASE(1) DN_CHUNK_CASE(2) DN_CHUNK_CASE(3) DN_CHUNK_CASE(4)
        DN_CHUNK_CASE(5) DN_CHUNK_CASE(6) DN_CHUNK_CASE(7) DN_CHUNK_CASE(8)
        default: return false;
    }
#undef DN_CHUNK_CASE
}

// dn_chunk_kernel at chunk length CH (16 or 32) whatever dn_chunk_rows would choose (the extension's tests and A/B).
// The pass's rows are one slot (slot[0]) at consecutive positions from pos[0] (device). false = not launched.
bool launch_dn_step_chunked(const float* c, const float* beta, const float* decay, float* S, const int64_t* slot,
                            const int64_t* pos, float* out, int M, int KH, int DK, int VH, int DV, int CH,
                            cudaStream_t st) {
    if (KH < 1 || VH < 1 || VH % KH != 0 || DK < 1 || DK > 32 * DN_CHUNK_KV_MAX || DV < 1 || M < 1) return false;
    if ((long long)dn_chunk_floats(CH, (DK + 31) / 32) * 4 > dn_shared_per_block()) return false;
    if (CH == 32) return dn_chunk_launch<32>(c, beta, decay, S, slot, pos, out, M, KH, DK, VH, DV, st);
    if (CH == 16) return dn_chunk_launch<16>(c, beta, decay, S, slot, pos, out, M, KH, DK, VH, DV, st);
    return false;
}

// false = not launched: dn_step_tile gives no tile. pos: nullptr, or the device positions of a pass whose rows are
// one slot at consecutive positions (the engine's rows_contiguous_). Selection (dispatch.json mixer.deltanet.chunked):
// such a pass of at least dn_chunk_rows rows and more than DN_ROW_CLASS rows takes dn_chunk_kernel (its whole grid
// chunks chunk-parallel, its other rows the serial step); every other pass, decode included, takes dn_step_kernel.
// Two bounds, neither tuned: a pass of fewer than CH rows holds no whole chunk, and the chunked kernel is faster from
// one chunk on [measured, research/n5/results/n35/dnchunk/README.md]; a pass of at most 16 rows is the engine's row
// class (GEMV_MAXM: every kernel row-wise, so a row equals itself computed alone, G432's decode-only equality, which
// verify and speculative passes rely on), a correctness bound the chunked step would break at CH = 16.
#define DN_ROW_CLASS 16  // kernels/carthage_qlinear.cu GEMV_MAXM
bool launch_dn_step(const float* c, const float* beta, const float* decay, float* S, const int64_t* slot,
                    const int64_t* pos, float* out, int M, int KH, int DK, int VH, int DV, cudaStream_t st) {
    const int TC = dn_step_tile(KH, DK, VH, DV);
    if (TC < 1) return false;
    const int CH = pos && M > DN_ROW_CLASS ? dn_chunk_rows(KH, DK, VH, DV) : 0;
    if (CH > 0 && M >= CH && launch_dn_step_chunked(c, beta, decay, S, slot, pos, out, M, KH, DK, VH, DV, CH, st))
        return true;
    const int tiles = (DV + TC - 1) / TC;
    dn_step_kernel<<<dim3(VH * tiles, M), (TC + 31) / 32 * 32, (size_t)(2 + TC) * DK * 4, st>>>(
        c, beta, decay, S, slot, out, M, KH, DK, VH, DV, TC);
    return true;
}

// What launch_dn_conv or launch_dn_step would refuse for this geometry on the current device, nullptr when both
// launch. The engine asks at load: a refusal between the two launches of a pass would leave a slot's window one
// token ahead of its state.
const char* dn_refusal(int KH, int DK, int VH, int DV, int CK) {
    if (CK < 2 || CK > DN_CONV_MAX) return "the conv kernel takes 2 to 8 taps";
    if (dn_step_tile(KH, DK, VH, DV) < 1)
        return "the value heads are not a multiple of the key heads, or the key dimension leaves no room for one warp "
               "of state columns in a block's shared memory";
    return nullptr;
}

// One block per (row, value head): x [M, VH, DV] fp32 (dn_step's output), z [M, VH, DV] fp16 (the z projection),
// gain [DV] fp32 -> o [M, VH, DV] fp16. Norm first, gate second (the oracle's order).
__global__ void __launch_bounds__(256) dn_gated_norm_kernel(const float* __restrict__ x, const __half* __restrict__ z,
                                                            const float* __restrict__ gain, __half* __restrict__ o,
                                                            int DV, float eps) {
    const size_t at = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * DV;
    __shared__ __align__(16) float part[8];
    float s = 0.f;
    for (int d = threadIdx.x; d < DV; d += 256) s = fmaf(x[at + d], x[at + d], s);
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(block_sum_256(s, part), (float)DV), eps));
    for (int d = threadIdx.x; d < DV; d += 256)
        o[at + d] = __float2half(__fmul_rn(__fmul_rn(__fmul_rn(x[at + d], r), gain[d]), dn_silu(__half2float(z[at + d]))));
}

void launch_dn_gated_norm(const float* x, const __half* z, const float* gain, __half* o, int M, int VH, int DV,
                          float eps, cudaStream_t st) {
    dn_gated_norm_kernel<<<dim3(VH, M), 256, 0, st>>>(x, z, gain, o, DV, eps);
}
