// KV8: INT8 KV cache (opt-in CARTHAGE_KV8=1, tier 2 - the cache is quantised).
//
// At long context the decode step is dominated by reading the FP16 KV cache: Qwen3-0.6B reads 16.8 MB of K+V per layer
// per token at a 4,096 context (NCU: exactly one pass, the GQA second read already hits L2), more than its weights.
// KV8 stores each cache row (one position of one kv head) as int8 codes with one fp16 scale for K and one for V:
//   code = clamp(rint(y / s), -127, 127),  s = fp16(absmax(row) / 127)   (symmetric, per token and head)
// in the KV1-permuted row layout (dim d at (d % 32) * (D / 32) + d / 32), so a lane's codes are contiguous. Readers
// (decode_attention_kv8*, PA2's tile loader) dequantise code * s to fp16 and keep their fp16/fp32 arithmetic.
//
// The writers below repeat rope_kv_body / rope_kv_norm_body (native/ops.cu) exactly - same fp16 expressions and, for
// the norm, the same 256-thread reduction order - so q (written to qo) and the pre-quantisation K / V values are
// bit-identical to the fp16 path; only the cache store differs. Qwen3-0.6B K rows: absmax / rms median 7.6 (max 11.3),
// simulated per-token INT8 relative RMSE 1.6% (K) / 0.8% (V) on WikiText - no Qwen2.5-7B-style bias outliers.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ int kv1_col(int d, int D) { return (d & 31) * (D >> 5) + (d >> 5); }

// quantises one row held in shared memory (fp32 values, D <= 256) into the int8 cache row + its fp16 scale
__device__ __forceinline__ void quant_row(const float* vals, int D, int8_t* row, __half* scale_out) {
    __shared__ float wmax[8];
    float m = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) m = fmaxf(m, fabsf(vals[d]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = m;
    __syncthreads();
    float amax = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) amax = fmaxf(amax, wmax[w]);
    const __half sh = __float2half(amax / 127.f);
    const float s = __half2float(sh);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        int c = 0;
        if (s > 0.f) c = max(-127, min(127, __float2int_rn(vals[d] / s)));
        row[kv1_col(d, D)] = (int8_t)c;
    }
    if (threadIdx.x == 0) *scale_out = sh;
    __syncthreads();  // wmax / vals may be reused by the caller
}

template <bool NORM>
__global__ void __launch_bounds__(256) rope_kv8_kernel(__half* qp, __half* kp, const __half* vp, const __half* qn,
                                                       const __half* kn, float eps, const __half* cosT,
                                                       const __half* sinT, const int64_t* slot, const int64_t* pos,
                                                       __half* qo, int8_t* kc, int8_t* vc, __half* ksc, __half* vsc,
                                                       int H, int KVH, int D, int L) {
    const int s = blockIdx.x, head = blockIdx.y;  // head in [0, H + KVH)
    const bool is_q = head < H;
    const int h = is_q ? head : head - H;
    __half* xr = is_q ? qp + ((size_t)s * H + h) * D : kp + ((size_t)s * KVH + h) * D;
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
        const float r = rsqrtf(tot / (float)D + eps);
        for (int k = threadIdx.x; k < D; k += 256)
            xr[k] = __hmul(__float2half(__half2float(xr[k]) * r), w[k]);
        __syncthreads();
    }
    const int half = D / 2;
    const int64_t p = pos[s];
    const __half* cr = cosT + p * D;
    const __half* sr = sinT + p * D;
    __shared__ float rowv[256];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const __half x = xr[d];
        const __half rot = d < half ? __hneg(xr[d + half]) : xr[d - half];
        const __half a = __float2half(__half2float(x) * __half2float(cr[d]));
        const __half b = __float2half(__half2float(rot) * __half2float(sr[d]));
        const __half y = __float2half(__half2float(a) + __half2float(b));
        if (is_q) qo[((size_t)s * H + h) * D + d] = y;
        else rowv[d] = __half2float(y);
    }
    if (is_q) return;  // block-uniform
    __syncthreads();
    const size_t r = ((size_t)slot[s] * KVH + h) * L + p;
    quant_row(rowv, D, kc + r * D, ksc + r);
    for (int d = threadIdx.x; d < D; d += blockDim.x) rowv[d] = __half2float(vp[((size_t)s * KVH + h) * D + d]);
    __syncthreads();
    quant_row(rowv, D, vc + r * D, vsc + r);
}

}  // namespace

// RoPE (+ optional per-head q / k RMSNorm) + INT8 KV-cache write. qn / kn == nullptr: no norm (rope_kv semantics).
void launch_rope_kv8(__half* qp, __half* kp, const __half* vp, const __half* qn, const __half* kn, float eps,
                     const __half* cosT, const __half* sinT, const int64_t* slot, const int64_t* pos, __half* qo,
                     void* kc, void* vc, __half* ksc, __half* vsc, int S, int H, int KVH, int D, int L,
                     cudaStream_t st) {
    const dim3 grid(S, H + KVH);
    if (qn && kn)
        rope_kv8_kernel<true><<<grid, 256, 0, st>>>(qp, kp, vp, qn, kn, eps, cosT, sinT, slot, pos, qo,
                                                    static_cast<int8_t*>(kc), static_cast<int8_t*>(vc), ksc, vsc, H,
                                                    KVH, D, L);
    else
        rope_kv8_kernel<false><<<grid, 256, 0, st>>>(qp, kp, vp, qn, kn, eps, cosT, sinT, slot, pos, qo,
                                                     static_cast<int8_t*>(kc), static_cast<int8_t*>(vc), ksc, vsc, H,
                                                     KVH, D, L);
}
