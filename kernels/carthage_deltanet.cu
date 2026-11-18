// Gated DeltaNet mixer (qwen3_5_moe, N35 P8): the four kernels between the mixer's projections. Shared by the torch
// extension (the kernel-backed reference) and the native runtime; runtime/engine.py deltanet_mix is the float oracle.
//   dn_gates       beta = sigmoid(h . b), decay = exp(-exp(A_log) * softplus(h . a + dt_bias))   per (row, value head)
//   dn_conv        causal depthwise conv over the slot's window + SiLU, q and k L2-normalised per key head
//   dn_step        S *= decay; S += k (x) ((v - S^T k) * beta); out = S^T q                      per (value head, column)
//   dn_gated_norm  half(out * rsqrt(mean(out^2) + eps) * gain * SiLU(z))                         per (row, value head)
// One rule for any number of rows: a pass's rows of one slot are taken in row order by the block of the slot's first
// row, token by token, so 16 rows in one launch and sixteen 1-row launches run the same instructions on the same
// values (the plan's split independence; G432). Rows of different slots never share a block.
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
        if (live) {
            const float de = decay[(size_t)t * VH + vh], be = beta[(size_t)t * VH + vh];
            float dot = 0.f;
            for (int k = 0; k < DK; ++k) {
                const float s = __fmul_rn(col[(size_t)k * TC], de);
                col[(size_t)k * TC] = s;
                dot = fmaf(s, sk[k], dot);
            }
            const float delta = __fmul_rn(__fsub_rn(ct[2 * KH * DK + vh * DV + d], dot), be);
            float o = 0.f;
            for (int k = 0; k < DK; ++k) {
                const float s = fmaf(sk[k], delta, col[(size_t)k * TC]);
                col[(size_t)k * TC] = s;
                o = fmaf(s, sq[k], o);
            }
            out[((size_t)t * VH + vh) * DV + d] = o;
        }
        __syncthreads();  // q and key are rewritten by the slot's next token
    }
    if (live)
        for (int k = 0; k < DK; ++k) Sp[(size_t)k * DV] = col[(size_t)k * TC];
}

// dn_step's tile: as many state columns as the device's shared memory per block holds beside q and key, in whole
// warps, at most DV and at most 256 threads. 0 = no launch: not one warp of columns fits (a key dimension past ~190 at
// 48 KB with more than a warp of columns), or VH is not a multiple of KH.
int dn_step_tile(int KH, int DK, int VH, int DV) {
    // per device, and only a query that succeeded is kept: a failed one gives 0 (no launch) this call, not forever
    // (N5 G593 (j)); a benign race writes the same value
    static std::atomic<int> cache[64] = {};
    int dev = 0, shmax = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (dev >= 0 && dev < 64) shmax = cache[dev].load(std::memory_order_relaxed);
    if (!shmax) {
        if (cudaDeviceGetAttribute(&shmax, cudaDevAttrMaxSharedMemoryPerBlock, dev) != cudaSuccess) return 0;
        if (dev >= 0 && dev < 64) cache[dev].store(shmax, std::memory_order_relaxed);
    }
    if (KH < 1 || VH % KH != 0 || DK < 1 || DV < 1) return 0;
    const long long fit = ((long long)shmax / 4 - 2LL * DK) / DK;
    int TC = (int)(fit < 256 ? fit : 256);
    if (TC >= DV) TC = DV;
    else TC -= TC % 32;
    return TC < 1 ? 0 : TC;
}

// false = not launched: dn_step_tile gives no tile
bool launch_dn_step(const float* c, const float* beta, const float* decay, float* S, const int64_t* slot, float* out,
                    int M, int KH, int DK, int VH, int DV, cudaStream_t st) {
    const int TC = dn_step_tile(KH, DK, VH, DV);
    if (TC < 1) return false;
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
