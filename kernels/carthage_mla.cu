// Multi-head latent attention (MLA: MiniCPM3, DeepSeek-V2) over a latent cache, shared by the Python engine
// (runtime/engine.py _mla) and the native runtime, so the Python engine stays an exact oracle.
//
//   cache  [NS, Tmax, R + DR] fp16   per token: the normed latent c (R = kv_lora_rank) + the rotated shared rope key
//   q      [M, H, DN + DR]    fp16   q_b output (rope part not yet rotated)
//   w_uk   [H, DN, R]         fp16   kv_b's key half (absorbed into the query)
//   w_uv   [H, DV, R]         fp16   kv_b's value half (applied to the attended latent)
//   cos/sin [L, DR]           fp16   RoPE tables as cat(f, f); interleave: rotate (even, odd) pairs (DeepSeek-V2)
//                                    instead of the two halves (MiniCPM3)
//   out    [M, H, DV]         fp16
// score_t = scale * ((q_nope W_uk) . c_t + rope(q_rope) . k_t), p = softmax over t in [0, pos], out = (sum p_t c_t) W_uv^T.
// Everything in fp32 with a fixed reduction order per (row, head): results do not depend on the other rows of the pass.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#include <stdexcept>

#define MLA_WARPS 8
#define MLA_MAX_R 512
#define MLA_MAX_DN 256
#define MLA_MAX_DR 64

// rotation of element d of a DR-wide rope vector x (fp32), position row `cs` / `sn` of the tables
__device__ __forceinline__ float mla_rope(const float* x, const __half* cs, const __half* sn, int d, int DR, bool il) {
    if (il) {  // pair (2i, 2i+1) rotated by frequency i (the table's first half)
        const int i = d >> 1;
        const float c = __half2float(cs[i]), s = __half2float(sn[i]);
        const float x0 = x[2 * i], x1 = x[2 * i + 1];
        return (d & 1) ? x0 * s + x1 * c : x0 * c - x1 * s;
    }
    const int half = DR / 2;
    const float rot = d < half ? -x[d + half] : x[d - half];
    return x[d] * __half2float(cs[d]) + rot * __half2float(sn[d]);
}

// cache[slot, pos] = (c, rope(k_rope)); c [M, R] is already normed, kv [M, R + DR] holds the raw k_rope at column R
__global__ void mla_cache_write_kernel(const __half* __restrict__ c, const __half* __restrict__ kv,
                                       const __half* __restrict__ cosT, const __half* __restrict__ sinT,
                                       const int64_t* __restrict__ slot, const int64_t* __restrict__ pos,
                                       __half* __restrict__ cache, int R, int DR, int Tmax, bool il) {
    const int m = blockIdx.x;
    const int64_t p = pos[m];
    __half* row = cache + ((size_t)slot[m] * Tmax + p) * (R + DR);
    for (int j = threadIdx.x; j < R; j += blockDim.x) row[j] = c[(size_t)m * R + j];
    __shared__ float kr[MLA_MAX_DR];
    for (int d = threadIdx.x; d < DR; d += blockDim.x) kr[d] = __half2float(kv[(size_t)m * (R + DR) + R + d]);
    __syncthreads();
    for (int d = threadIdx.x; d < DR; d += blockDim.x)
        row[R + d] = __float2half(mla_rope(kr, cosT + p * DR, sinT + p * DR, d, DR, il));
}

template <int EPR, int EPD>  // latent / rope elements per lane: R = 32 * EPR, DR = 32 * EPD
__global__ void __launch_bounds__(32 * MLA_WARPS) mla_attention_kernel(
    const __half* __restrict__ q, const __half* __restrict__ cosT, const __half* __restrict__ sinT,
    const __half* __restrict__ cache, const __half* __restrict__ w_uk, const __half* __restrict__ w_uv,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out, int H, int DN,
    int DV, int Tmax, float scale, bool il) {
    constexpr int R = 32 * EPR, DR = 32 * EPD;
    const int h = blockIdx.x, m = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t p = pos[m];
    const int T = (int)min((int64_t)Tmax, p + 1);
    const __half* qh = q + ((size_t)m * H + h) * (DN + DR);
    const __half* cb = cache + (size_t)slot[m] * Tmax * (R + DR);
    __shared__ float s_qn[MLA_MAX_DN], s_qr[MLA_MAX_DR], s_qp[MLA_MAX_DR], s_ql[MLA_MAX_R];
    __shared__ float s_m[MLA_WARPS], s_l[MLA_WARPS], s_acc[MLA_WARPS][MLA_MAX_R];
    for (int d = threadIdx.x; d < DN; d += blockDim.x) s_qn[d] = __half2float(qh[d]);
    for (int d = threadIdx.x; d < DR; d += blockDim.x) s_qr[d] = __half2float(qh[DN + d]);
    __syncthreads();
    for (int d = threadIdx.x; d < DR; d += blockDim.x)
        s_qp[d] = mla_rope(s_qr, cosT + p * DR, sinT + p * DR, d, DR, il);
    const __half* wk = w_uk + (size_t)h * DN * R;
    for (int j = threadIdx.x; j < R; j += blockDim.x) {  // absorbed query: q_nope W_uk, d ascending
        float a = 0.f;
        for (int d = 0; d < DN; ++d) a += s_qn[d] * __half2float(wk[(size_t)d * R + j]);
        s_ql[j] = a;
    }
    __syncthreads();
    float ql[EPR], qp[EPD], acc[EPR];
#pragma unroll
    for (int e = 0; e < EPR; ++e) { ql[e] = s_ql[lane + 32 * e]; acc[e] = 0.f; }
#pragma unroll
    for (int e = 0; e < EPD; ++e) qp[e] = s_qp[lane + 32 * e];
    float mx = -INFINITY, l = 0.f;
    for (int t = warp; t < T; t += MLA_WARPS) {
        const __half* row = cb + (size_t)t * (R + DR);
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < EPR; ++e) s += ql[e] * __half2float(row[lane + 32 * e]);
#pragma unroll
        for (int e = 0; e < EPD; ++e) s += qp[e] * __half2float(row[R + lane + 32 * e]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        s *= scale;
        const float m_new = fmaxf(mx, s);
        const float corr = __expf(mx - m_new);
        const float pr = __expf(s - m_new);
        l = l * corr + pr;
#pragma unroll
        for (int e = 0; e < EPR; ++e) acc[e] = acc[e] * corr + pr * __half2float(row[lane + 32 * e]);
        mx = m_new;
    }
    if (lane == 0) { s_m[warp] = mx; s_l[warp] = l; }
#pragma unroll
    for (int e = 0; e < EPR; ++e) s_acc[warp][lane + 32 * e] = acc[e];
    __syncthreads();
    float gm = -INFINITY;
#pragma unroll
    for (int w = 0; w < MLA_WARPS; ++w) gm = fmaxf(gm, s_m[w]);
    float gl = 0.f;
#pragma unroll
    for (int w = 0; w < MLA_WARPS; ++w) gl += (s_l[w] > 0.f) ? s_l[w] * __expf(s_m[w] - gm) : 0.f;
    for (int j = threadIdx.x; j < R; j += blockDim.x) {  // attended latent, reused as s_ql
        float o = 0.f;
#pragma unroll
        for (int w = 0; w < MLA_WARPS; ++w)
            if (s_l[w] > 0.f) o += s_acc[w][j] * __expf(s_m[w] - gm);
        s_ql[j] = o / gl;
    }
    __syncthreads();
    const __half* wv = w_uv + (size_t)h * DV * R;
    // (P c) W_uv^T: one warp per output v, lanes stride the latent (coalesced 64-byte reads of W_uv's row) and a fixed
    // shuffle tree combines them - deterministic, independent of the rows in the pass. (The previous thread-per-v
    // serial loop read rows 1 KB apart per lane: ~5x slower on DeepSeek-V2-Lite decode.)
    for (int v = warp; v < DV; v += MLA_WARPS) {
        const __half* wr = wv + (size_t)v * R;
        float a = 0.f;
        for (int j = lane; j < R; j += 32) a += s_ql[j] * __half2float(wr[j]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) out[((size_t)m * H + h) * DV + v] = __float2half(a);
    }
}

void launch_mla_cache_write(const __half* c, const __half* kv, const __half* cosT, const __half* sinT,
                            const int64_t* slot, const int64_t* pos, __half* cache, int M, int R, int DR, int Tmax,
                            bool interleave, cudaStream_t st) {
    if (DR > 64) throw std::runtime_error("mla_cache_write: rope dim > 64");  // F10: __shared__ float kr[64]
    mla_cache_write_kernel<<<M, 128, 0, st>>>(c, kv, cosT, sinT, slot, pos, cache, R, DR, Tmax, interleave);
}

bool launch_mla_attention(const __half* q, const __half* cosT, const __half* sinT, const __half* cache,
                          const __half* w_uk, const __half* w_uv, const int64_t* slot, const int64_t* pos, __half* out,
                          int M, int H, int DN, int DR, int DV, int R, int Tmax, float scale, bool interleave,
                          cudaStream_t st) {
    if (DN > MLA_MAX_DN || DR > MLA_MAX_DR || R > MLA_MAX_R) return false;
    const dim3 g(H, M), b(32 * MLA_WARPS);
#define MLA(ER, ED) mla_attention_kernel<ER, ED><<<g, b, 0, st>>>(q, cosT, sinT, cache, w_uk, w_uv, slot, pos, out, H, \
                                                                  DN, DV, Tmax, scale, interleave); return true;
    if (DR == 32) {
        switch (R) { case 64: MLA(2, 1) case 128: MLA(4, 1) case 256: MLA(8, 1) case 512: MLA(16, 1) }
    } else if (DR == 64) {
        switch (R) { case 64: MLA(2, 2) case 128: MLA(4, 2) case 256: MLA(8, 2) case 512: MLA(16, 2) }
    }
#undef MLA
    return false;
}

// O20 (results/step5/PREREG_O20.md): LONG-context MLA decode attention for DeepSeek-V2-Lite's shape (H 16, DN 128,
// DR 64, R 512, DV 128), one row: absorb (q W_uk + rope) per head -> 32-position parts staged in shared memory ONCE for
// all heads (warp = head, online softmax) -> merge split over (head, 64-dim latent chunk) -> W_uv. NOT byte-identical
// to mla_attention_kernel (summation order; ~1e-5). Opt-in (CARTHAGE_O20=1), used at positions >= 1,024 where it wins
// (x1.14 at 1k, x1.32 at 2k, x1.41 at 3,968 in a 27-launch graph).
namespace o20 {
constexpr int H = 16, DN = 128, DR = 64, R = 512, DV = 128, RW = R + DR, PCH = 32;
__global__ void mla2_absorb(const __half* q, const __half* cosT, const __half* sinT, const __half* w_uk, const int64_t* pos,
                            float* qlp /* [H][R + DR] */, bool il) {
    const int h = blockIdx.x;
    const int64_t p = pos[0];
    const __half* qh = q + (size_t)h * (DN + DR);
    __shared__ float s_qn[DN], s_qr[DR];
    for (int d = threadIdx.x; d < DN; d += blockDim.x) s_qn[d] = __half2float(qh[d]);
    for (int d = threadIdx.x; d < DR; d += blockDim.x) s_qr[d] = __half2float(qh[DN + d]);
    __syncthreads();
    for (int d = threadIdx.x; d < DR; d += blockDim.x) qlp[(size_t)h * RW + R + d] = mla_rope(s_qr, cosT + p * DR, sinT + p * DR, d, DR, il);
    const __half* wk = w_uk + (size_t)h * DN * R;
    for (int j = threadIdx.x; j < R; j += blockDim.x) {
        float a = 0.f;
        for (int d = 0; d < DN; ++d) a += s_qn[d] * __half2float(wk[(size_t)d * R + j]);
        qlp[(size_t)h * RW + j] = a;
    }
}

__global__ void __launch_bounds__(32 * H) mla2_part(const float* __restrict__ qlp, const __half* __restrict__ cache,
                                                   const int64_t* __restrict__ slot, const int64_t* __restrict__ pos,
                                                   float* __restrict__ part, int Tmax, float scale) {
    const int pi = blockIdx.x, P = gridDim.x;
    const int lane = threadIdx.x & 31, h = threadIdx.x >> 5;
    const int T = (int)min((int64_t)Tmax, pos[0] + 1), t0 = pi * PCH, n = min(PCH, T - t0);
    float* pm = part + ((size_t)h * P + pi) * (R + 2);
    if (n <= 0) { if (lane == 0) { pm[0] = -INFINITY; pm[1] = 0.f; } return; }
    __shared__ __align__(16) __half rows[PCH][RW];
    const __half* cb = cache + ((size_t)slot[0] * Tmax + t0) * RW;
    for (int i = threadIdx.x; i < n * RW / 8; i += blockDim.x)
        reinterpret_cast<uint4*>(&rows[0][0])[i] = reinterpret_cast<const uint4*>(cb)[i];
    __syncthreads();
    constexpr int EPR = R / 32, EPD = DR / 32;
    float ql[EPR], qp[EPD], acc[EPR];
#pragma unroll
    for (int e = 0; e < EPR; ++e) { ql[e] = qlp[(size_t)h * RW + lane + 32 * e]; acc[e] = 0.f; }
#pragma unroll
    for (int e = 0; e < EPD; ++e) qp[e] = qlp[(size_t)h * RW + R + lane + 32 * e];
    float mx = -INFINITY, l = 0.f;
    for (int t = 0; t < n; ++t) {
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < EPR; ++e) s += ql[e] * __half2float(rows[t][lane + 32 * e]);
#pragma unroll
        for (int e = 0; e < EPD; ++e) s += qp[e] * __half2float(rows[t][R + lane + 32 * e]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        s *= scale;
        const float mn = fmaxf(mx, s), c = __expf(mx - mn), pr = __expf(s - mn);
        l = l * c + pr;
#pragma unroll
        for (int e = 0; e < EPR; ++e) acc[e] = acc[e] * c + pr * __half2float(rows[t][lane + 32 * e]);
        mx = mn;
    }
    if (lane == 0) { pm[0] = mx; pm[1] = l; }
#pragma unroll
    for (int e = 0; e < EPR; ++e) pm[2 + lane + 32 * e] = acc[e];
}

// v2 merge: block (head, 64-dim latent chunk) -> attended latent lat[h][R] (fp32, global); then W_uv per head
constexpr int O20_MAX_PARTS = 1024;  // [stated bound] the merge's shared part-weight array (4 KiB); the launcher refuses more
__global__ void mla2_merge_v2(const float* __restrict__ part, const int64_t* __restrict__ pos, float* __restrict__ lat, int P) {
    const int h = blockIdx.x, j0 = blockIdx.y * 64;
    const int Pu = min(P, (int)((pos[0] + 1 + PCH - 1) / PCH));
    const float* ph = part + (size_t)h * P * (R + 2);
    __shared__ float s_w[O20_MAX_PARTS];
    __shared__ float s_gl;
    // per part weight exp(m_p - gm) (parallel over parts)
    float gm = -INFINITY;
    for (int p = threadIdx.x; p < Pu; p += blockDim.x) if (ph[(size_t)p * (R + 2) + 1] > 0.f) gm = fmaxf(gm, ph[(size_t)p * (R + 2)]);
    __shared__ float s_red[8];
    for (int o = 16; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, o));
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = gm;
    __syncthreads();
    gm = -INFINITY;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) gm = fmaxf(gm, s_red[w]);
    __syncthreads();
    for (int p = threadIdx.x; p < Pu; p += blockDim.x) {
        const float lp = ph[(size_t)p * (R + 2) + 1];
        s_w[p] = lp > 0.f ? __expf(ph[(size_t)p * (R + 2)] - gm) : 0.f;
    }
    __syncthreads();
    if (threadIdx.x == 0) { float gl = 0.f; for (int p = 0; p < Pu; ++p) gl += ph[(size_t)p * (R + 2) + 1] * s_w[p]; s_gl = gl; }
    __syncthreads();
    // 64 dims x 4 part-groups: thread (d, g) sums parts g, g+4, ...; then combine the 4
    const int d = threadIdx.x & 63, g = threadIdx.x >> 6;  // blockDim 256
    float o = 0.f;
    for (int p = g; p < Pu; p += 4) o += ph[(size_t)p * (R + 2) + 2 + j0 + d] * s_w[p];
    __shared__ float s_o[4][64];
    s_o[g][d] = o;
    __syncthreads();
    if (g == 0) lat[(size_t)h * R + j0 + d] = (s_o[0][d] + s_o[1][d] + s_o[2][d] + s_o[3][d]) / s_gl;
}

__global__ void mla2_uv(const float* __restrict__ lat, const __half* __restrict__ w_uv, __half* __restrict__ out) {
    const int h = blockIdx.x, v0 = blockIdx.y * 16;  // 16 outputs per block, one warp each half... 8 warps x 2
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float s_lat[R];
    for (int j = threadIdx.x; j < R; j += blockDim.x) s_lat[j] = lat[(size_t)h * R + j];
    __syncthreads();
    for (int v = v0 + warp; v < v0 + 16; v += 8) {
        const __half* wr = w_uv + ((size_t)h * DV + v) * R;
        float a = 0.f;
        for (int j = lane; j < R; j += 32) a += s_lat[j] * __half2float(wr[j]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) out[(size_t)h * DV + v] = __float2half(a);
    }
}



}  // namespace o20
int o20_scratch_floats(int Tmax) { return o20::H * o20::RW + o20::H * ((Tmax + o20::PCH - 1) / o20::PCH) * (o20::R + 2) + o20::H * o20::R; }
bool launch_mla_attention_o20(const __half* q, const __half* cosT, const __half* sinT, const __half* cache,
                              const __half* w_uk, const __half* w_uv, const int64_t* slot, const int64_t* pos, __half* out,
                              float* scratch, int M, int H, int DN, int DR, int DV, int R, int Tmax, float scale,
                              bool interleave, cudaStream_t st) {
    using namespace o20;
    if (M != 1 || H != o20::H || DN != o20::DN || DR != o20::DR || DV != o20::DV || R != o20::R) return false;
    const int P = (Tmax + PCH - 1) / PCH;
    if (P > O20_MAX_PARTS) return false;  // N5 G170: mla2_merge_v2's s_w holds O20_MAX_PARTS part weights (Tmax <= 32,768)
    float* qlp = scratch;
    float* part = qlp + o20::H * RW;
    float* lat = part + (size_t)o20::H * P * (o20::R + 2);
    mla2_absorb<<<o20::H, 256, 0, st>>>(q, cosT, sinT, w_uk, pos, qlp, interleave);
    mla2_part<<<P, 32 * o20::H, 0, st>>>(qlp, cache, slot, pos, part, Tmax, scale);
    mla2_merge_v2<<<dim3(o20::H, o20::R / 64), 256, 0, st>>>(part, pos, lat, P);
    mla2_uv<<<dim3(o20::H, o20::DV / 16), 256, 0, st>>>(lat, w_uv, out);
    return true;
}
