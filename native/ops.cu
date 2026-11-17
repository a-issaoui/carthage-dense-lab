// Element-wise / small kernels of the native forward pass. Each one reproduces the rounding sequence of the PyTorch
// expression it replaces in runtime/engine.py, so the native runtime can match the Python oracle bit for bit.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <algorithm>

#include "../kernels/carthage_wrow.cuh"  // RoPE tables / per-head gains as fp16 or fp32 (N5 P5)

// Tied / W8 embedding lookup (QLinear.embed): out[s][k] = half(float(int8 q[k][id]) * float(scale[k/group][id])).
// qweight [K/4, V] int32 holds 4 consecutive k per word (little-endian bytes); scales [K/group, V] fp16.
__global__ void embed_w8_kernel(const int32_t* __restrict__ qw, const __half* __restrict__ sc, const int32_t* ids,
                                __half* out, int K, int V, int group) {
    const int s = blockIdx.x, id = ids[s];
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const int32_t w = qw[(size_t)(k >> 2) * V + id];
        const int8_t q = (int8_t)((w >> (8 * (k & 3))) & 0xFF);
        out[(size_t)s * K + k] = __float2half((float)q * __half2float(sc[(size_t)(k / group) * V + id]));
    }
}

// RoPE on q and k (x*cos + rot*sin, each product rounded to fp16, then the sum), k and v written to the KV cache
// [NS, KVH, L, D] at (slot[s], pos[s]); q written rotated to qo [S, H, D].
// KV1 (2026-10-15): PERM stores cache dim d at (d % 32) * (D / 32) + d / 32 of its row (kernels/carthage_attention.cu
// kv_load); the values written are unchanged.
__device__ __forceinline__ int kv_col(bool perm, int d, int D) { return perm ? (d & 31) * (D >> 5) + (d >> 5) : d; }

// T: the tables' type. fp32 (N5 P5, f32_norms): each product is one fp32 multiply rounded to fp16 (carthage_wrow.cuh).
template <bool PERM, typename T>
__device__ __forceinline__ void rope_kv_body(const __half* qp, const __half* kp, const __half* vp, const T* cosT,
                               const T* sinT, const int64_t* slot, const int64_t* pos, __half* qo, __half* kc,
                               __half* vc, int H, int KVH, int D, int L) {
    const int s = blockIdx.x, head = blockIdx.y;  // head in [0, H + KVH)
    const int half = D / 2;
    const int64_t p = pos[s];
    const T* cr = cosT + p * D;
    const T* sr = sinT + p * D;
    const bool is_q = head < H;
    const int h = is_q ? head : head - H;
    const __half* src = is_q ? qp + ((size_t)s * H + h) * D : kp + ((size_t)s * KVH + h) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const __half x = src[d];
        const __half rot = d < half ? __hneg(src[d + half]) : src[d - half];
        const __half a = wrow_rot(x, cr[d]);
        const __half b = wrow_rot(rot, sr[d]);
        const __half y = __float2half(__half2float(a) + __half2float(b));
        if (is_q) qo[((size_t)s * H + h) * D + d] = y;
        else kc[(((size_t)slot[s] * KVH + h) * L + p) * D + kv_col(PERM, d, D)] = y;
    }
    if (!is_q)
        for (int d = threadIdx.x; d < D; d += blockDim.x)
            vc[(((size_t)slot[s] * KVH + h) * L + p) * D + kv_col(PERM, d, D)] = vp[((size_t)s * KVH + h) * D + d];
}

// GPT-NeoX partial RoPE (ROADMAP Track A): the first R of each head's D values rotate in the half layout over R (tables
// [L, R]), the rest pass through; per element the arithmetic of rope_kv_body and of runtime/engine.py's _rope
// (fp16 x * cos, fp16 rot * sin, fp16 sum). A separate kernel, so the full-width writers stay byte-identical.
template <bool PERM, typename T>
__global__ void rope_kv_partial_kernel(const __half* qp, const __half* kp, const __half* vp, const T* cosT,
                                       const T* sinT, const int64_t* slot, const int64_t* pos, __half* qo,
                                       __half* kc, __half* vc, int H, int KVH, int D, int R, int L) {
    const int s = blockIdx.x, head = blockIdx.y;  // head in [0, H + KVH)
    const int half = R / 2;
    const int64_t p = pos[s];
    const T* cr = cosT + p * R;
    const T* sr = sinT + p * R;
    const bool is_q = head < H;
    const int h = is_q ? head : head - H;
    const __half* src = is_q ? qp + ((size_t)s * H + h) * D : kp + ((size_t)s * KVH + h) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const __half x = src[d];
        __half y = x;
        if (d < R) {
            const __half rot = d < half ? __hneg(src[d + half]) : src[d - half];
            const __half a = wrow_rot(x, cr[d]);
            const __half b = wrow_rot(rot, sr[d]);
            y = __float2half(__half2float(a) + __half2float(b));
        }
        if (is_q) qo[((size_t)s * H + h) * D + d] = y;
        else kc[(((size_t)slot[s] * KVH + h) * L + p) * D + kv_col(PERM, d, D)] = y;
    }
    if (!is_q)
        for (int d = threadIdx.x; d < D; d += blockDim.x)
            vc[(((size_t)slot[s] * KVH + h) * L + p) * D + kv_col(PERM, d, D)] = vp[((size_t)s * KVH + h) * D + d];
}

template <typename T>
__global__ void rope_kv_kernel(const __half* qp, const __half* kp, const __half* vp, const T* cosT,
                               const T* sinT, const int64_t* slot, const int64_t* pos, __half* qo, __half* kc,
                               __half* vc, int H, int KVH, int D, int L) {
    rope_kv_body<false, T>(qp, kp, vp, cosT, sinT, slot, pos, qo, kc, vc, H, KVH, D, L);
}
template <typename T>
__global__ void rope_kv_kv1_kernel(const __half* qp, const __half* kp, const __half* vp, const T* cosT,
                                   const T* sinT, const int64_t* slot, const int64_t* pos, __half* qo, __half* kc,
                                   __half* vc, int H, int KVH, int D, int L) {
    rope_kv_body<true, T>(qp, kp, vp, cosT, sinT, slot, pos, qo, kc, vc, H, KVH, D, L);
}

// F2c (step 5.2c, 2026-10-11): Qwen3's per-head q / k RMSNorm (rms_norm_kernel, kernels/carthage_moe.cu, in place over
// rows of D) folded into rope_kv: block (s, head) first normalises its own head row in place with rms_norm_kernel's
// code (256 threads, same strided sum, shuffle tree and 8-way partial sum, same fp16 expression), then after the
// barrier runs rope_kv_kernel's per-element code. v heads are not normalised (as before). Bit-identity to rms_norm x 2
// + rope_kv is a TESTED claim (native/test_gemv_ref.cu), not a consequence of the shared source.
// T: the type of the gains and of the tables (fp16, or both fp32 in a f32_norms file: carthage_wrow.cuh).
template <bool PERM, typename T>
__device__ __forceinline__ void rope_kv_norm_body(__half* qp, __half* kp, const __half* vp,
                                                           const T* qn, const T* kn, float eps,
                                                           const T* cosT, const T* sinT, const int64_t* slot,
                                                           const int64_t* pos, __half* qo, __half* kc, __half* vc,
                                                           int H, int KVH, int D, int L) {
    const int s = blockIdx.x, head = blockIdx.y;  // head in [0, H + KVH)
    const bool is_q = head < H;
    const int h = is_q ? head : head - H;
    __half* xr = is_q ? qp + ((size_t)s * H + h) * D : kp + ((size_t)s * KVH + h) * D;
    const T* w = is_q ? qn : kn;
    {
        float sm = 0.f;
        for (int k = threadIdx.x; k < D; k += 256) {
            const float v = __half2float(xr[k]);
            sm += v * v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, o);
        __shared__ __align__(16) float part[8];  // 16B: the vectorized LDS.128 must not over-read a neighbour (racecheck)
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sm;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += part[i];
        const float r = rsqrtf(tot / (float)D + eps);
        for (int k = threadIdx.x; k < D; k += 256)
            xr[k] = wrow_gain(__float2half(__half2float(xr[k]) * r), w[k]);
        __syncthreads();  // the normalised head row is complete and visible to the block
    }
    const int half = D / 2;
    const int64_t p = pos[s];
    const T* cr = cosT + p * D;
    const T* sr = sinT + p * D;
    const __half* src = xr;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const __half x = src[d];
        const __half rot = d < half ? __hneg(src[d + half]) : src[d - half];
        const __half a = wrow_rot(x, cr[d]);
        const __half b = wrow_rot(rot, sr[d]);
        const __half y = __float2half(__half2float(a) + __half2float(b));
        if (is_q) qo[((size_t)s * H + h) * D + d] = y;
        else kc[(((size_t)slot[s] * KVH + h) * L + p) * D + kv_col(PERM, d, D)] = y;
    }
    if (!is_q)
        for (int d = threadIdx.x; d < D; d += blockDim.x)
            vc[(((size_t)slot[s] * KVH + h) * L + p) * D + kv_col(PERM, d, D)] = vp[((size_t)s * KVH + h) * D + d];
}

template <typename T>
__global__ void __launch_bounds__(256) rope_kv_norm_kernel(__half* qp, __half* kp, const __half* vp,
                                                           const T* qn, const T* kn, float eps,
                                                           const T* cosT, const T* sinT, const int64_t* slot,
                                                           const int64_t* pos, __half* qo, __half* kc, __half* vc,
                                                           int H, int KVH, int D, int L) {
    rope_kv_norm_body<false, T>(qp, kp, vp, qn, kn, eps, cosT, sinT, slot, pos, qo, kc, vc, H, KVH, D, L);
}
template <typename T>
__global__ void __launch_bounds__(256) rope_kv_norm_kv1_kernel(__half* qp, __half* kp, const __half* vp,
                                                               const T* qn, const T* kn, float eps,
                                                               const T* cosT, const T* sinT,
                                                               const int64_t* slot, const int64_t* pos, __half* qo,
                                                               __half* kc, __half* vc, int H, int KVH, int D, int L) {
    rope_kv_norm_body<true, T>(qp, kp, vp, qn, kn, eps, cosT, sinT, slot, pos, qo, kc, vc, H, KVH, D, L);
}

// F.silu(g) * u in fp16: silu in fp32 with a full-precision expf, rounded, then the product rounded.
__global__ void silu_mul_kernel(const __half* g, const __half* u, __half* out, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float x = __half2float(g[i]);
        const __half s = __float2half(x / (1.0f + expf(-x)));
        out[i] = __float2half(__half2float(s) * __half2float(u[i]));
    }
}

// F.gelu(g, approximate="tanh") * u in fp16 (Gemma): PyTorch's opmath formula, rounded, then the product rounded
__global__ void gelu_mul_kernel(const __half* g, const __half* u, __half* out, size_t n) {
    const float kBeta = (float)(M_SQRT2 * M_2_SQRTPI * 0.5), kKappa = 0.044715f;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float x = __half2float(g[i]);
        const float inner = kBeta * (x + kKappa * (x * x * x));
        const __half a = __float2half(0.5f * x * (1.0f + tanhf(inner)));
        out[i] = __float2half(__half2float(a) * __half2float(u[i]));
    }
}

// logits as the Python engine returns them for Gemma 2: fp32(half) / div, then cap * tanh(x / cap), on the device
// (CUDA's tanhf, as torch.tanh uses; the host libm can differ in the last bit)
__global__ void final_logits_kernel(const __half* in, float* out, size_t n, float div, float cap) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        // PyTorch divides a CUDA tensor by a scalar as a multiply by the reciprocal (float opmath)
        float v = __half2float(in[i]);
        if (div != 1.f) v = v * (1.f / div);
        if (cap > 0.f) v = tanhf(v * (1.f / cap)) * cap;
        out[i] = v;
    }
}

__global__ void scale_kernel(__half* x, float s, size_t n) {  // x *= s, one fp16 rounding (tensor * scalar)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        x[i] = __float2half(__half2float(x[i]) * s);
}

__global__ void add_kernel(__half* x, const __half* y, size_t n) {  // x += y, one fp16 rounding
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        x[i] = __float2half(__half2float(x[i]) + __half2float(y[i]));
}

// N5 E52 (X-DET layer trace): *out += sum_i bits(x[i]) * (2i + 1) * K mod 2^64. Integer addition is associative, so the
// sum does not depend on the order the threads add in (deterministic); the multipliers are odd, so changing any one
// element changes it (an odd number is invertible mod 2^64). Debug only: launched by Engine::xdet_mark.
__global__ void xdet_hash_kernel(const __half* x, size_t n, unsigned long long* out) {
    unsigned long long acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        acc += (unsigned long long)__half_as_ushort(x[i]) * (2ull * i + 1ull) * 0x9E3779B97F4A7C15ull;
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}

// argmax over each row of fp16 logits [R, V]; ties -> lowest index (torch.argmax semantics)
__global__ void argmax_kernel(const __half* logits, int V, int32_t* out) {
    const __half* l = logits + (size_t)blockIdx.x * V;
    float best = -FLT_MAX;
    int bi = 0;  // round-2 C7: a non-finite row returned 2147483647 (BPTS draft then read embed_ out of bounds)
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = __half2float(l[i]);
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = best;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            const float v = sv[threadIdx.x + o];
            const int j = si[threadIdx.x + o];
            if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && j < si[threadIdx.x])) { sv[threadIdx.x] = v; si[threadIdx.x] = j; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = si[0];
}

// Two-stage argmax (same result: max value, ties -> lowest index): ARGMAX_P blocks per row reduce slices of the row,
// then one block per row reduces the partials. One block per row left 13 of the 14 SMs idle (~180 us for 152k logits).
#define ARGMAX_P 64
int argmax_parts() { return ARGMAX_P; }  // FOUND_ISSUES E3: scratch sized from the kernel's own partition count
__device__ __forceinline__ void am_take(float& bv, int& bi, float v, int i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}
__global__ void argmax_partial_kernel(const __half* logits, int V, float* pv, int* pi) {
    const int r = blockIdx.y, p = blockIdx.x;
    const __half* l = logits + (size_t)r * V;
    const int per = (V + ARGMAX_P - 1) / ARGMAX_P, lo = p * per, hi = min(V, lo + per);
    float best = -FLT_MAX;
    int bi = 0;  // round-2 C7: a non-finite row returned 2147483647 (BPTS draft then read embed_ out of bounds)
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) am_take(best, bi, __half2float(l[i]), i);
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = best; si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) am_take(sv[threadIdx.x], si[threadIdx.x], sv[threadIdx.x + o], si[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) { pv[r * ARGMAX_P + p] = sv[0]; pi[r * ARGMAX_P + p] = si[0]; }
}
__global__ void argmax_final_kernel(const float* pv, const int* pi, int32_t* out) {
    __shared__ float sv[ARGMAX_P];
    __shared__ int si[ARGMAX_P];
    const int r = blockIdx.x;
    sv[threadIdx.x] = pv[r * ARGMAX_P + threadIdx.x]; si[threadIdx.x] = pi[r * ARGMAX_P + threadIdx.x];
    __syncthreads();
    for (int o = ARGMAX_P / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) am_take(sv[threadIdx.x], si[threadIdx.x], sv[threadIdx.x + o], si[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[r] = si[0];
}

// argmax of one logits row + its softmax probability p = 1 / sum_i exp(l_i - l_max) (the draft's confidence)
__global__ void argmax_prob_kernel(const __half* l, int V, int32_t* out_idx, float* out_p) {
    float best = -FLT_MAX;
    int bi = 0;  // round-2 C7: a non-finite row returned 2147483647 (BPTS draft then read embed_ out of bounds)
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = __half2float(l[i]);
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    __shared__ float sv[1024];
    __shared__ int si[1024];
    sv[threadIdx.x] = best; si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            const float v = sv[threadIdx.x + o]; const int j = si[threadIdx.x + o];
            if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && j < si[threadIdx.x])) { sv[threadIdx.x] = v; si[threadIdx.x] = j; }
        }
        __syncthreads();
    }
    const float mx = sv[0];
    const int idx = si[0];
    __syncthreads();
    float s = 0.f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) s += __expf(__half2float(l[i]) - mx);
    sv[threadIdx.x] = s;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) sv[threadIdx.x] += sv[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) { out_idx[0] = idx; out_p[0] = 1.f / sv[0]; }
}

// (a parallel version was measured: BPTS draft time per pass unchanged, 110.7 vs 110.3 ms - the draft is dominated by
// its GEMVs - so the single-block kernel, whose fp32 sum order the sampling path relies on, is kept)
void launch_argmax_prob(const __half* logits, int V, int32_t* idx, float* p, cudaStream_t st) {
    argmax_prob_kernel<<<1, 1024, 0, st>>>(logits, V, idx, p);
}

void launch_embed_w8(const int32_t* qw, const __half* sc, const int32_t* ids, __half* out, int S, int K, int V,
                     int group, cudaStream_t st) {
    embed_w8_kernel<<<S, 256, 0, st>>>(qw, sc, ids, out, K, V, group);
}
template <typename T>
static void rope_kv_partial_rows(const __half* qp, const __half* kp, const __half* vp, const T* cosT, const T* sinT,
                                 const int64_t* slot, const int64_t* pos, __half* qo, __half* kc, __half* vc, int S,
                                 int H, int KVH, int D, int R, int L, bool kv1, cudaStream_t st) {
    if (kv1) rope_kv_partial_kernel<true, T><<<dim3(S, H + KVH), 64, 0, st>>>(qp, kp, vp, cosT, sinT, slot, pos, qo, kc, vc, H, KVH, D, R, L);
    else rope_kv_partial_kernel<false, T><<<dim3(S, H + KVH), 64, 0, st>>>(qp, kp, vp, cosT, sinT, slot, pos, qo, kc, vc, H, KVH, D, R, L);
}
void launch_rope_kv_partial(const __half* qp, const __half* kp, const __half* vp, const __half* cosT,
                            const __half* sinT, const int64_t* slot, const int64_t* pos, __half* qo, __half* kc,
                            __half* vc, int S, int H, int KVH, int D, int R, int L, bool kv1, cudaStream_t st) {
    rope_kv_partial_rows(qp, kp, vp, cosT, sinT, slot, pos, qo, kc, vc, S, H, KVH, D, R, L, kv1, st);
}
void launch_rope_kv(const __half* qp, const __half* kp, const __half* vp, const __half* cosT, const __half* sinT,
                    const int64_t* slot, const int64_t* pos, __half* qo, __half* kc, __half* vc, int S, int H,
                    int KVH, int D, int L, cudaStream_t st) {
    rope_kv_kernel<__half><<<dim3(S, H + KVH), 64, 0, st>>>(qp, kp, vp, cosT, sinT, slot, pos, qo, kc, vc, H, KVH, D, L);
}
void launch_rope_kv_norm(__half* qp, __half* kp, const __half* vp, const __half* qn, const __half* kn, float eps,
                         const __half* cosT, const __half* sinT, const int64_t* slot, const int64_t* pos, __half* qo,
                         __half* kc, __half* vc, int S, int H, int KVH, int D, int L, cudaStream_t st) {
    rope_kv_norm_kernel<__half><<<dim3(S, H + KVH), 256, 0, st>>>(qp, kp, vp, qn, kn, eps, cosT, sinT, slot, pos, qo, kc,
                                                                  vc, H, KVH, D, L);
}
void launch_rope_kv_kv1(const __half* qp, const __half* kp, const __half* vp, const __half* cosT, const __half* sinT,
                        const int64_t* slot, const int64_t* pos, __half* qo, __half* kc, __half* vc, int S, int H,
                        int KVH, int D, int L, cudaStream_t st) {
    rope_kv_kv1_kernel<__half><<<dim3(S, H + KVH), 64, 0, st>>>(qp, kp, vp, cosT, sinT, slot, pos, qo, kc, vc, H, KVH, D, L);
}
void launch_rope_kv_norm_kv1(__half* qp, __half* kp, const __half* vp, const __half* qn, const __half* kn, float eps,
                             const __half* cosT, const __half* sinT, const int64_t* slot, const int64_t* pos, __half* qo,
                             __half* kc, __half* vc, int S, int H, int KVH, int D, int L, cudaStream_t st) {
    rope_kv_norm_kv1_kernel<__half><<<dim3(S, H + KVH), 256, 0, st>>>(qp, kp, vp, qn, kn, eps, cosT, sinT, slot, pos, qo,
                                                                      kc, vc, H, KVH, D, L);
}
// f32 tables (N5 P5, rope.f32_tables): the same kernels on fp32 rows; kv1 selects the permuted store as above
void launch_rope_kv_f32(const __half* qp, const __half* kp, const __half* vp, const float* cosT, const float* sinT,
                        const int64_t* slot, const int64_t* pos, __half* qo, __half* kc, __half* vc, int S, int H,
                        int KVH, int D, int L, bool kv1, cudaStream_t st) {
    if (kv1) rope_kv_kv1_kernel<float><<<dim3(S, H + KVH), 64, 0, st>>>(qp, kp, vp, cosT, sinT, slot, pos, qo, kc, vc, H, KVH, D, L);
    else rope_kv_kernel<float><<<dim3(S, H + KVH), 64, 0, st>>>(qp, kp, vp, cosT, sinT, slot, pos, qo, kc, vc, H, KVH, D, L);
}
void launch_rope_kv_partial_f32(const __half* qp, const __half* kp, const __half* vp, const float* cosT,
                                const float* sinT, const int64_t* slot, const int64_t* pos, __half* qo, __half* kc,
                                __half* vc, int S, int H, int KVH, int D, int R, int L, bool kv1, cudaStream_t st) {
    rope_kv_partial_rows(qp, kp, vp, cosT, sinT, slot, pos, qo, kc, vc, S, H, KVH, D, R, L, kv1, st);
}
void launch_rope_kv_norm_f32(__half* qp, __half* kp, const __half* vp, const float* qn, const float* kn, float eps,
                             const float* cosT, const float* sinT, const int64_t* slot, const int64_t* pos, __half* qo,
                             __half* kc, __half* vc, int S, int H, int KVH, int D, int L, bool kv1, cudaStream_t st) {
    if (kv1) rope_kv_norm_kv1_kernel<float><<<dim3(S, H + KVH), 256, 0, st>>>(qp, kp, vp, qn, kn, eps, cosT, sinT, slot, pos, qo, kc, vc, H, KVH, D, L);
    else rope_kv_norm_kernel<float><<<dim3(S, H + KVH), 256, 0, st>>>(qp, kp, vp, qn, kn, eps, cosT, sinT, slot, pos, qo, kc, vc, H, KVH, D, L);
}
void launch_silu_mul(const __half* g, const __half* u, __half* out, size_t n, cudaStream_t st) {
    silu_mul_kernel<<<(unsigned)((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, st>>>(g, u, out, n);
}
void launch_gelu_mul(const __half* g, const __half* u, __half* out, size_t n, cudaStream_t st) {
    gelu_mul_kernel<<<(unsigned)((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, st>>>(g, u, out, n);
}
void launch_final_logits(const __half* in, float* out, size_t n, float div, float cap, cudaStream_t st) {
    final_logits_kernel<<<(unsigned)((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, st>>>(in, out, n, div, cap);
}
void launch_scale(__half* x, float s, size_t n, cudaStream_t st) {
    scale_kernel<<<(unsigned)((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, st>>>(x, s, n);
}
void launch_add(__half* x, const __half* y, size_t n, cudaStream_t st) {
    add_kernel<<<(unsigned)((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, st>>>(x, y, n);
}
void launch_xdet_hash(const __half* x, size_t n, unsigned long long* out, cudaStream_t st) {
    xdet_hash_kernel<<<(unsigned)((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, st>>>(x, n, out);
}
// pv / pi: the caller's own scratch of 64 * ARGMAX_P entries each (per engine: concurrent engines never share it;
// allocated once, so the launch stays safe inside CUDA graph capture)
void launch_argmax(const __half* logits, int R, int V, int32_t* out, float* pv, int* pi, cudaStream_t st) {
    if (R > 64 || V < ARGMAX_P) { argmax_kernel<<<R, 256, 0, st>>>(logits, V, out); return; }
    argmax_partial_kernel<<<dim3(ARGMAX_P, R), 256, 0, st>>>(logits, V, pv, pi);
    argmax_final_kernel<<<R, ARGMAX_P, 0, st>>>(pv, pi, out);
}

// HG1 (results/step5/PREREG_HG1.md): block the stream until the host writes *f == v (a mapped pinned word). Never
// releases early: after 10 s it only sets the diagnostic *err (the host reports it) and keeps waiting, so a slow host
// cannot make the GPU consume stale expert output. '!=' (not '<'): jobs are strictly serial, so the flag never skips v,
// and a wrapped sequence number stays correct (Codex HG1 #1-#3).
__global__ void wait_flag_kernel(const volatile unsigned* f, unsigned v, unsigned* err) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    bool late = false;
    while (*f != v) {
        if (late) continue;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > 10000000000ULL) { *(volatile unsigned*)err = 1; late = true; }
    }
}
void launch_wait_flag(const unsigned* f, unsigned v, unsigned* err, cudaStream_t st) {
    wait_flag_kernel<<<1, 1, 0, st>>>(f, v, err);
}

// fp32 -> fp16 (round to nearest), as torch's .half()
__global__ void f32_to_f16_kernel(const float* __restrict__ x, __half* __restrict__ y, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}
void launch_f32_to_f16(const float* x, __half* y, size_t n, cudaStream_t st) {
    f32_to_f16_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, y, n);
}

// y[r, c] += half(float(s[r, c]) * g[r])  (runtime/engine.py: y + (sh.float() * g[:, None]).half(), fp16 add)
__global__ void add_gated_kernel(__half* __restrict__ y, const __half* __restrict__ s, const float* __restrict__ g,
                                 int N, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const __half t = __float2half(__half2float(s[i]) * g[i / N]);
    y[i] = __float2half(__half2float(y[i]) + __half2float(t));
}
void launch_add_gated(__half* y, const __half* s, const float* g, int M, int N, cudaStream_t st) {
    const size_t n = (size_t)M * N;
    add_gated_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(y, s, g, N, n);
}

// ---- batched MoE (prompt processing): CPU-layout expert -> GPU slot format, row gather, weighted scatter-add
// CPU layout (kernels/cpu_moe.h): w [N, K/2] bytes, per 32-k block byte j = q[k0+j] | q[k0+16+j] << 4; s/o [N, G] f32.
// GPU layout (runtime/qlinear.py pack_w4): qweight [K/8, N] int32, value k of word k/8 in nibble slot[k % 8];
// scales/offsets [G, N] fp16 (the CPU layout's own fp16 values: lossless).
// Tiled: a block handles 32 output columns (n) x 128 k. Loads are 16-byte row segments (coalesced), the tile is
// unpacked to nibbles in shared memory, and each packed word is written with consecutive threads on consecutive n
// (coalesced). Requires N % 32 == 0 and K % 128 == 0 (the host checks).
__global__ void __launch_bounds__(128) cpu_to_gpu_w4_kernel(const uint8_t* __restrict__ w, int N, int K,
                                                              int32_t* __restrict__ qw) {
    const int slot[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    __shared__ uint8_t q[32][129];
    const int n0 = blockIdx.x * 32, k0 = blockIdx.y * 128, t = threadIdx.x;
    {   // 32 rows x 4 blocks of 32 k (16 bytes each): one uint4 per thread
        const int r = t / 4, b = t % 4;
        const uint4 v = *(const uint4*)(w + (size_t)(n0 + r) * (K / 2) + (k0 / 32 + b) * 16);
        const uint8_t* by = (const uint8_t*)&v;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            q[r][b * 32 + j] = by[j] & 0xF;
            q[r][b * 32 + 16 + j] = by[j] >> 4;
        }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 4; ++it) {  // 32 rows x 16 words
        const int r = t % 32, kw = t / 32 + 4 * it;
        uint32_t word = 0;
#pragma unroll
        for (int tt = 0; tt < 8; ++tt) word |= (uint32_t)q[r][kw * 8 + tt] << (4 * slot[tt]);
        qw[(size_t)(k0 / 8 + kw) * N + n0 + r] = (int32_t)word;
    }
}

// o == nullptr: symmetric, offset = -8 * scale (exact in fp16)
__global__ void scales_to_gpu_kernel(const __half* __restrict__ s, const __half* __restrict__ o, int N, int G,
                                     __half* __restrict__ sc, __half* __restrict__ of) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)G * N) return;
    const int n = (int)(i % N), g = (int)(i / N);
    const __half sv = s[(size_t)n * G + g];
    sc[i] = sv;
    of[i] = o ? o[(size_t)n * G + g] : __float2half(-8.f * __half2float(sv));
}

void launch_cpu_to_gpu_w4(const uint8_t* w, const __half* s, const __half* o, int N, int K, int G, int32_t* qw,
                          __half* sc, __half* of, cudaStream_t st) {
    cpu_to_gpu_w4_kernel<<<dim3(N / 32, K / 128), 128, 0, st>>>(w, N, K, qw);
    const size_t ns = (size_t)G * N;
    scales_to_gpu_kernel<<<(unsigned)((ns + 255) / 256), 256, 0, st>>>(s, o, N, G, sc, of);
}

__global__ void gather_rows_kernel(const __half* __restrict__ x, const int* __restrict__ rows, int H,
                                   __half* __restrict__ y) {
    const int r = blockIdx.x;
    const __half* src = x + (size_t)rows[r] * H;
    for (int c = threadIdx.x; c < H; c += blockDim.x) y[(size_t)r * H + c] = src[c];
}
void launch_gather_rows(const __half* x, const int* rows, int n, int H, __half* y, cudaStream_t st) {
    gather_rows_kernel<<<n, 256, 0, st>>>(x, rows, H, y);
}

// out[rows[i], c] += w[i] * float(y[i, c]); rows within one call are distinct, calls run in stream order
__global__ void scatter_add_weighted_kernel(float* __restrict__ out, const __half* __restrict__ y,
                                            const int* __restrict__ rows, const float* __restrict__ w, int H) {
    const int i = blockIdx.x;
    float* dst = out + (size_t)rows[i] * H;
    const float wi = w[i];
    for (int c = threadIdx.x; c < H; c += blockDim.x) dst[c] += wi * __half2float(y[(size_t)i * H + c]);
}
void launch_scatter_add_weighted(float* out, const __half* y, const int* rows, const float* w, int n, int H,
                                 cudaStream_t st) {
    scatter_add_weighted_kernel<<<n, 256, 0, st>>>(out, y, rows, w, H);
}
