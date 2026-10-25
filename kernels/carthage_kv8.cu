// KV8: INT8 KV cache (opt-in CARTHAGE_KV8=1, tier 2 - the cache is quantised).
//
// At long context the decode step is dominated by reading the FP16 KV cache: Qwen3-0.6B reads 16.8 MB of K+V per layer
// per token at a 4,096 context (NCU: exactly one pass, the GQA second read already hits L2), more than its weights.
// KV8 stores each cache row (one position of one kv head) as int8 codes in the KV1-permuted row layout (dim d at
// (d % 32) * (D / 32) + d / 32), with one fp16 scale per KV8_GROUP = 32 consecutive stored elements (carthage_kv8.cuh):
//   code = clamp(rint(y / s), -127, 127),  s = fp16(absmax(group) / 127)   (symmetric, per token, head and group)
// One scale per whole row (the first version) cost 0.028 nats and 1.1 task points on Qwen3-0.6B (reports/
// CLAUDE_DECODE_PROFILE.md); groups of 32 stored values bound the step by the group's own absmax instead of the row's.
// Readers (decode_attention_kv8*, PA2's tile loader, DT1) dequantise with the group's scale.
// KV8V (CARTHAGE_KV8V=1, k8 = false): only V is INT8; K rows stay fp16 in the KV1 layout, written exactly as
// rope_kv_kv1 writes them. Rounding K and V together cost GSM8K points, either alone did not (CARTHAGE_KV8_SIM).
//
// The writers below repeat rope_kv_body / rope_kv_norm_body (native/ops.cu) exactly - same fp16 expressions and, for
// the norm, the same 256-thread reduction order - so q (written to qo) and the pre-quantisation K / V values are
// bit-identical to the fp16 path; only the cache store differs. Qwen3-0.6B K rows: absmax / rms median 7.6 (max 11.3),
// simulated per-token INT8 relative RMSE 1.6% (K) / 0.8% (V) on WikiText - no Qwen2.5-7B-style bias outliers.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include <stdexcept>

#include "carthage_kv8.cuh"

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

template <bool NORM>
__global__ void __launch_bounds__(256) rope_kv8_kernel(__half* qp, __half* kp, const __half* vp, const __half* qn,
                                                       const __half* kn, float eps, const __half* cosT,
                                                       const __half* sinT, const int64_t* slot, const int64_t* pos,
                                                       __half* qo, void* kc, int8_t* vc, __half* ksc, __half* vsc,
                                                       int H, int KVH, int D, int L, bool k8) {
    const int s = blockIdx.x, head = blockIdx.y;  // head in [0, H + KVH)
    const bool is_q = head < H;
    const int h = is_q ? head : head - H;
    __half* xr = is_q ? qp + ((size_t)s * H + h) * D : kp + ((size_t)s * KVH + h) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = D >> 5;
    const int64_t p = pos[s];
    const size_t r = ((size_t)slot[s] * KVH + h) * L + p;  // KV blocks: the cache row
    float y[8];
    __shared__ __half xs[128];  // NORM: the normalised row, for the K warp (no global round trip)
    if constexpr (NORM) {  // rope_kv_norm_body's per-head RMSNorm, verbatim (256 threads)
        const __half* w = is_q ? qn : kn;
        float sm = 0.f;
        for (int k = threadIdx.x; k < D; k += 256) {
            const float v = __half2float(xr[k]);
            sm += v * v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, o);
        __shared__ __align__(16) float part[8];
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sm;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += part[i];
        const float rn = rsqrtf(tot / (float)D + eps);
        for (int k = threadIdx.x; k < D; k += 256) {
            const __half v = __hmul(__float2half(__half2float(xr[k]) * rn), w[k]);
            xr[k] = v;
            xs[k] = v;
        }
        __syncthreads();
    }
    const int half = D / 2;
    const __half* cr = cosT + p * D;
    const __half* sr = sinT + p * D;
    if (is_q) {  // block-uniform
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const __half x = xr[d];
            const __half rot = d < half ? __hneg(xr[d + half]) : xr[d - half];
            const __half a = __float2half(__half2float(x) * __half2float(cr[d]));
            const __half b = __float2half(__half2float(rot) * __half2float(sr[d]));
            qo[((size_t)s * H + h) * D + d] = __float2half(__half2float(a) + __half2float(b));
        }
        return;
    }
    // KV block: warp 0 ropes + quantises the K row in registers - lane l holds dims l + 32 i and, D % 64 == 0, their
    // RoPE partners d +- D / 2 = l + 32 (i +- n / 2) too - while warp 1 quantises the V row. The K values are the rope
    // loop's fp16 expressions above, element for element. (Quantising V before the norm, in a warp without norm work,
    // measured slower: the norm's barrier then waits for the whole V chain.)
    if (warp > 1) return;
    if (warp == 1) {
        const __half* vr = vp + ((size_t)s * KVH + h) * D;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < n) y[i] = __half2float(vr[lane + 32 * i]);
        quant_vals_warp(y, D, vc + r * D, vsc + r * (D / KV8_GROUP));
        return;
    }
    __half xk[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        if (i < n) xk[i] = NORM ? xs[lane + 32 * i] : xr[lane + 32 * i];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        if (i < n) {
            const int d = lane + 32 * i;
            const __half rot = d < half ? __hneg(xk[i + n / 2]) : xk[i - n / 2];
            const __half a = __float2half(__half2float(xk[i]) * __half2float(cr[d]));
            const __half b = __float2half(__half2float(rot) * __half2float(sr[d]));
            y[i] = __half2float(__float2half(__half2float(a) + __half2float(b)));
        }
    if (k8) {
        quant_vals_warp(y, D, static_cast<int8_t*>(kc) + r * D, ksc + r * (D / KV8_GROUP));
    } else {  // KV8V: the fp16 K row, stored as rope_kv_kv1 stores it (lane l's dims are stored n l .. n l + n - 1)
        __half* kr = static_cast<__half*>(kc) + r * D;
        if (n == 4) {
            __half2 v2[2] = {__floats2half2_rn(y[0], y[1]), __floats2half2_rn(y[2], y[3])};
            reinterpret_cast<uint2*>(kr)[lane] = *reinterpret_cast<const uint2*>(v2);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < n) kr[kv1_col(lane + 32 * i, D)] = __float2half(y[i]);
        }
    }
}

// KV8 simulation (research, CARTHAGE_KV8_SIM): rounds the just-written rows of the FP16 KV1 cache through KV8's
// quantiser in place - same groups, same fp16 scale, same codes - so K-only / V-only / both can be gated separately
// with the FP16 readers. Warp 0: the K row (mode & 1), warp 1: the V row (mode & 2). Lane l holds stored elements
// n l .. n l + n - 1, as in quant_vals_warp. The dequantised value code * s is rounded to fp16 (KV8 readers keep it
// in fp32: a relative difference of at most 2^-11, far below the quantisation step).
__global__ void __launch_bounds__(64) kv8_sim_kernel(__half* kc, __half* vc, const int64_t* slot, const int64_t* pos,
                                                     int KVH, int D, int L, int mode) {
    const int s = blockIdx.x, h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = D >> 5;
    if (!(mode & (1 << warp))) return;
    __half* row = (warp == 0 ? kc : vc) + (((size_t)slot[s] * KVH + h) * L + pos[s]) * D + lane * n;
    float x[8], m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        if (i < n) m = fmaxf(m, fabsf(x[i] = __half2float(row[i])));
    const int lpg = KV8_GROUP / n;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        if (o < lpg) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float sc = __half2float(__float2half(m / 127.f));
#pragma unroll
    for (int i = 0; i < 8; ++i)
        if (i < n) row[i] = __float2half(sc > 0.f ? (float)max(-127, min(127, __float2int_rn(x[i] / sc))) * sc : 0.f);
}

}  // namespace

void launch_kv8_sim(__half* kc, __half* vc, const int64_t* slot, const int64_t* pos, int S, int KVH, int D, int L,
                    int mode, cudaStream_t st) {
    if (D != 64 && D != 128) throw std::runtime_error("launch_kv8_sim: head_dim must be 64 or 128");
    kv8_sim_kernel<<<dim3(S, KVH), 64, 0, st>>>(kc, vc, slot, pos, KVH, D, L, mode);
}

// RoPE (+ optional per-head q / k RMSNorm) + INT8 KV-cache write. qn / kn == nullptr: no norm (rope_kv semantics).
void launch_rope_kv8(__half* qp, __half* kp, const __half* vp, const __half* qn, const __half* kn, float eps,
                     const __half* cosT, const __half* sinT, const int64_t* slot, const int64_t* pos, __half* qo,
                     void* kc, void* vc, __half* ksc, __half* vsc, int S, int H, int KVH, int D, int L, bool k8,
                     cudaStream_t st) {
    if (D != 64 && D != 128) throw std::runtime_error("launch_rope_kv8: head_dim must be 64 or 128");
    const dim3 grid(S, H + KVH);
    if (qn && kn)
        rope_kv8_kernel<true><<<grid, 256, 0, st>>>(qp, kp, vp, qn, kn, eps, cosT, sinT, slot, pos, qo, kc,
                                                    static_cast<int8_t*>(vc), ksc, vsc, H, KVH, D, L, k8);
    else
        rope_kv8_kernel<false><<<grid, 256, 0, st>>>(qp, kp, vp, qn, kn, eps, cosT, sinT, slot, pos, qo, kc,
                                                     static_cast<int8_t*>(vc), ksc, vsc, H, KVH, D, L, k8);
}
