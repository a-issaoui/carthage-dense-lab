// F1 probe (compile + static SASS analysis only; never launched). Canonical GQA-batched register-blocked attention.
// One block = (kv head, key split s of TPS 64-key tiles, row block of RB query vectors). Query vector index
// vec = r * G + g (all G heads of the kv head, all R rows). Thread t: rg = t / 16 (4 vectors), kg = t % 16.
//   QK: 4 vectors x 4 keys microtile, sequential FFMA chain over storage index j = 0..127 (fixed permutation of d)
//   online softmax once per tile, row max / row sum by a fixed 16-lane shuffle tree
//   PV: 4 vectors x 8 dims (two 4x4 microtiles, dims 4 kg.. and 64 + 4 kg..), accumulated in key order c = 0..63
//   split partials (m, l, acc) -> global; merge kernel folds splits in split-index order.
// Per-row arithmetic does not depend on R, RB, the block or the thread a row lands in (fixed split size TPS*64).
// Shared memory: Q fp32 [128][RB], one fp32 K-or-V buffer [64*128] (K phase, then V phase), P fp32 [64][RB].
#include <cuda_fp16.h>
#include <stdint.h>

template <int RB, int TPS>
__global__ void __launch_bounds__(RB / 4 * 16) cfa_part_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int* __restrict__ vpos_g, float* __restrict__ part_acc, float* __restrict__ part_ml, int NV, int H,
    int KVH, int G, int Tmax, float scale) {
    constexpr int D = 128, BK = 64, NT = RB / 4 * 16;
    extern __shared__ __align__(16) float smem[];  // dynamic: (D * RB + BK * D + BK * RB) floats
    float (*Qs)[RB] = reinterpret_cast<float (*)[RB]>(smem);
    float* KV = smem + D * RB;  // K phase: [j][c] (j-major), V phase: [c][j]
    float (*Ps)[RB] = reinterpret_cast<float (*)[RB]>(KV + BK * D);
    const int kvh = blockIdx.x, s = blockIdx.y, vb0 = blockIdx.z * RB;
    const int tid = threadIdx.x, rg = tid >> 4, kg = tid & 15;
    const size_t base = (size_t)kvh * Tmax * D;
    for (int i = tid; i < RB * D; i += NT) {  // Q (fp16 -> fp32 once), vec = r * G + g
        const int vv = i % RB, j = i / RB, vec = vb0 + vv;
        float x = 0.f;
        if (vec < NV) x = __half2float(q[((size_t)(vec / G) * H + kvh * G + vec % G) * D + j]);
        Qs[j][vv] = x;
    }
    int vp[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int vec = vb0 + rg * 4 + r;
        vp[r] = vec < NV ? vpos_g[vec] : -1;
    }
    float m[4], l[4], acc[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        m[r] = -INFINITY; l[r] = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.f;
    }
    for (int tt = 0; tt < TPS; ++tt) {
        const int t0 = (s * TPS + tt) * BK;
        __syncthreads();
        for (int i = tid; i < BK * D / 8; i += NT) {  // K tile, 8 fp16 -> fp32, j-major; lanes = consecutive keys c
            const int c = i % BK, j = (i / BK) * 8;    // (conflict-free transposed STS.32)
            const uint4 w = *reinterpret_cast<const uint4*>(k + base + (size_t)(t0 + c) * D + j);
            const __half2* h2 = reinterpret_cast<const __half2*>(&w);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                KV[(j + 2 * e) * BK + c] = f.x; KV[(j + 2 * e + 1) * BK + c] = f.y;
            }
        }
        __syncthreads();
        float sc[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) sc[r][c] = 0.f;
#pragma unroll 8
        for (int j = 0; j < D; ++j) {
            const float4 q4 = *reinterpret_cast<const float4*>(&Qs[j][rg * 4]);
            const float4 k4 = *reinterpret_cast<const float4*>(&KV[j * BK + kg * 4]);
            const float qa[4] = {q4.x, q4.y, q4.z, q4.w}, ka[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) sc[r][c] = __fmaf_rn(qa[r], ka[c], sc[r][c]);
        }
        float corr[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float mt = -INFINITY;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float x = __fmul_rn(sc[r][c], scale);
                if (t0 + kg * 4 + c > vp[r]) x = -INFINITY;
                sc[r][c] = x;
                mt = fmaxf(mt, x);
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            const float mn = fmaxf(m[r], mt);
            corr[r] = mn == -INFINITY ? 1.f : __expf(m[r] - mn);
            float ps = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float p = sc[r][c] == -INFINITY ? 0.f : __expf(sc[r][c] - mn);
                sc[r][c] = p;
                ps = __fadd_rn(ps, p);
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) ps = __fadd_rn(ps, __shfl_xor_sync(0xffffffffu, ps, o));
            l[r] = __fmaf_rn(l[r], corr[r], ps);
            m[r] = mn;
        }
        __syncthreads();  // all QK reads of KV are done
#pragma unroll
        for (int c = 0; c < 4; ++c)
            *reinterpret_cast<float4*>(&Ps[kg * 4 + c][rg * 4]) = make_float4(sc[0][c], sc[1][c], sc[2][c], sc[3][c]);
        for (int i = tid; i < BK * D / 4; i += NT) {  // V tile, 4 fp16 -> fp32, key-major (STS.128, consecutive)
            const int c = i / (D / 4), j = (i % (D / 4)) * 4;
            const uint2 w = *reinterpret_cast<const uint2*>(v + base + (size_t)(t0 + c) * D + j);
            const __half2* h2 = reinterpret_cast<const __half2*>(&w);
            const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
            *reinterpret_cast<float4*>(&KV[c * D + j]) = make_float4(a.x, a.y, b.x, b.y);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[r][e] = __fmul_rn(acc[r][e], corr[r]);
        __syncthreads();
#pragma unroll 8
        for (int c = 0; c < BK; ++c) {
            const float4 p4 = *reinterpret_cast<const float4*>(&Ps[c][rg * 4]);
            const float4 va = *reinterpret_cast<const float4*>(&KV[c * D + kg * 4]);
            const float4 vb = *reinterpret_cast<const float4*>(&KV[c * D + 64 + kg * 4]);
            const float pa[4] = {p4.x, p4.y, p4.z, p4.w};
            const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[r][e] = __fmaf_rn(pa[r], vv[e], acc[r][e]);
        }
    }
    const int nsplit = gridDim.y;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int vec = vb0 + rg * 4 + r;
        if (vec >= NV) continue;
        const size_t pi = ((size_t)kvh * NV + vec) * nsplit + s;
        float* o = part_acc + pi * D;
        *reinterpret_cast<float4*>(o + kg * 4) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
        *reinterpret_cast<float4*>(o + 64 + kg * 4) = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
        if (kg == 0) { part_ml[pi * 2] = m[r]; part_ml[pi * 2 + 1] = l[r]; }
    }
}

// splits folded in split-index order (left fold), one thread per (vector, dim)
__global__ void cfa_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_ml,
                                 __half* __restrict__ out, int NV, int H, int KVH, int G, int nsplit) {
    const int kvh = blockIdx.y, vec = blockIdx.x, j = threadIdx.x;
    float M = -INFINITY, Lr = 0.f, A = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const size_t pi = ((size_t)kvh * NV + vec) * nsplit + s;
        const float ms = part_ml[pi * 2], ls = part_ml[pi * 2 + 1];
        if (ls == 0.f) continue;
        const float mn = fmaxf(M, ms);
        const float c0 = M == -INFINITY ? 0.f : __expf(M - mn), c1 = __expf(ms - mn);
        A = __fmaf_rn(A, c0, __fmul_rn(part_acc[pi * 128 + j], c1));
        Lr = __fmaf_rn(Lr, c0, __fmul_rn(ls, c1));
        M = mn;
    }
    out[((size_t)(vec / G) * H + kvh * G + vec % G) * 128 + j] = __float2half(A / Lr);
}

template __global__ void cfa_part_kernel<32, 4>(const __half*, const __half*, const __half*, const int*, float*, float*,
                                                int, int, int, int, int, float);
template __global__ void cfa_part_kernel<8, 4>(const __half*, const __half*, const __half*, const int*, float*, float*,
                                               int, int, int, int, int, float);
