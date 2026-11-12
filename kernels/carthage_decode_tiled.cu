// DT1 (2026-10-25): tiled GQA decode attention for one decode row at long context + the o-proj quantiser.
//
// Why: the production one-row kernel (decode_attention_kv1_quant_kernel / AS1) walks the cache one position per warp
// step: a 32-lane dot product, a 5-step shuffle tree and a full online-softmax update per position and per QUERY head,
// with each KV head re-read by its G query heads' blocks. NCU at 4K: one DRAM pass, but issue-bound (49% issue
// active, 68% DRAM). Here one block owns (KV head, a contiguous range of 64-position tiles) and serves all G query heads
// of that KV head from one read of each K / V row:
//   - K tile staged in shared memory (row chunks XOR-swizzled), scored lane-per-position: thread (t, quarter) does a
//     32-dim partial dot product for every query head, the four quarters are summed in a fixed order;
//   - softmax once per tile (tile max, exp, tile sum), one rescale of the accumulators per tile;
//   - V read straight from global into registers (a half-warp covers one row), accumulated in fp32;
//   - the last-arriving block of the KV head (self-resetting ticket, fence + coherent loads, the AS1 protocol) merges
//     the parts in part order, writes out and quantises the heads' chunks as decode_attention_kv1_quant_kernel does.
// The summation order differs from the production kernel: TIER 2 (numerical change). Accuracy is measured against
// an fp64 reference next to the production kernel's own error (native/test_dt1_ref.cu); the model-level gate is the
// long-context decode NLL (tools/longctx_gate.py). K8 / V8 = KV8 INT8 K / V rows (codes + one fp16 scale per KV8_GROUP
// stored elements: a score thread's 32-element quarter and a V thread's 8 elements each lie in one group).
//
// KV1 layout: physical index j of a cache row holds dim d with j = (d % 32) * 4 + d / 32 (D = 128). q is loaded in
// physical order and out is written back in logical order; the dot product and the V accumulation are per element.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <type_traits>
#include <climits>

#ifdef CARTHAGE_DT1_PROBE
#include <stdio.h>
#endif
#include "carthage_quant_chunk.cuh"
#include "carthage_kv8.cuh"

namespace {

constexpr int DT_D = 128, DT_BK = 64, DT_NT = 256;

#ifdef CARTHAGE_DT1_PROBE
// N5 D18d probe build only (build/carthage-native-probe): thread 0 of each block records its SM, the global timer at
// entry / exit and clock64 at the phase boundaries below; the shipped kernels compile none of it (their SASS is r2's).
struct Dt1ProbeRec {
    uint32_t blk, smid, part, nparts, grid;
    uint64_t gt_entry, gt_exit;
    int64_t c_entry, c_work, c_loaded, c_tiles, c_reduced, c_exit;  // c_* = 0: the block left before that point
};
constexpr unsigned kDt1ProbeCap = 1u << 16;
__device__ Dt1ProbeRec g_dt1_probe[kDt1ProbeCap];
__device__ unsigned g_dt1_probe_n;
__device__ __forceinline__ uint64_t dt1_gt() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t dt1_smid() { uint32_t v; asm volatile("mov.u32 %0, %%smid;" : "=r"(v)); return v; }
#define DT1_PROBE_BEGIN() Dt1ProbeRec pr_{}; if (threadIdx.x == 0) { pr_.gt_entry = dt1_gt(); pr_.c_entry = clock64(); }
#define DT1_MARK(f) do { if (threadIdx.x == 0) pr_.f = clock64(); } while (0)
// at a block-uniform return: every warp is done (one barrier), then thread 0 stores the record
#define DT1_PROBE_END(PART, NP) do { __syncthreads(); if (threadIdx.x == 0) { \
        pr_.c_exit = clock64(); pr_.gt_exit = dt1_gt(); pr_.blk = blockIdx.x + gridDim.x * blockIdx.y; \
        pr_.smid = dt1_smid(); pr_.part = (PART); pr_.nparts = (NP); pr_.grid = gridDim.x * gridDim.y; \
        const unsigned i_ = atomicAdd(&g_dt1_probe_n, 1u); if (i_ < kDt1ProbeCap) g_dt1_probe[i_] = pr_; } } while (0)
#else
#define DT1_PROBE_BEGIN()
#define DT1_MARK(f) do { } while (0)
#define DT1_PROBE_END(PART, NP) do { } while (0)
#endif

// the stored index j of a KV1 row holds natural dim kv1_dim(j, DT_D) (kernels/carthage_kv8.cuh, the one inverse)

template <int G>
struct DtSmem {
    float q[G][DT_D];          // physical order, pre-scaled
    float sp[4][G][DT_BK];     // partial scores per dim quarter
    float pr[G][DT_BK];        // tile probabilities
    float m[2][G];             // running max, double-buffered by tile parity
    float wmax[G][2], wsum[G][2];
    float ksc[DT_BK][DT_D / KV8_GROUP];  // K8: K scales of the tile
    union alignas(16) {
        __half k[DT_BK * DT_D];                  // fp16 K tile
        int8_t k8[DT_BK * DT_D];                 // INT8 K tile
        float red[DT_NT / 32][G][DT_D];          // end-of-block reduction over warps
    } u;
};

// 4 signed bytes -> 4 floats exactly: bias to unsigned, splice into the mantissa of 2^23, subtract 2^23 + 128
__device__ __forceinline__ void dt_i8x4(uint32_t w, float* f) {
    const uint32_t u = w ^ 0x80808080u;
#pragma unroll
    for (int b = 0; b < 4; ++b) f[b] = __int_as_float(__byte_perm(u, 0x4B000000u, 0x7440u | b)) - 8388736.f;
}

__device__ __forceinline__ void dt_h8(const uint4& x, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&x);
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float2 v = __half22float2(h[i]); f[2 * i] = v.x; f[2 * i + 1] = v.y; }
}

template <int G, bool K8, bool V8, bool ROT>
__global__ void __launch_bounds__(DT_NT) decode_tiled_quant_kernel(
    const __half* __restrict__ q, const void* __restrict__ kv_k, const void* __restrict__ kv_v,
    const __half* __restrict__ ksc, const __half* __restrict__ vsc, const int64_t* __restrict__ slot,
    const int64_t* __restrict__ pos, __half* __restrict__ out, int32_t* __restrict__ a, float* __restrict__ xs,
    int32_t* __restrict__ asum, int H, int KVH, int GQ, int Tmax, float scale, int PG, int PSHORT, int PLONG,
    int MINPOS, int TPPS, float* __restrict__ scr, int* __restrict__ cnt) {
    constexpr int RBK = K8 ? DT_D : 2 * DT_D;           // bytes per K / V cache row
    constexpr int RBV = V8 ? DT_D : 2 * DT_D;
    constexpr int CPR = RBK / 16;                       // 16-byte chunks per K row (16 fp16, 8 int8)
    constexpr int KLD = DT_BK * CPR / DT_NT;            // K chunks loaded per thread per tile (4 fp16, 2 int8)
    constexpr int NE = (G * DT_BK + DT_NT - 1) / DT_NT; // softmax entries per thread
    static_assert(DT_NT == DT_BK * (DT_D / KV8_GROUP) && 32 * 4 == DT_D && KV8_GROUP == 32, "DT1 KV8 scale mapping");
    using VT = typename std::conditional<V8, uint2, uint4>::type;
    __shared__ __align__(16) DtSmem<G> s;
    DT1_PROBE_BEGIN()

    // DT1R: row blockIdx.y of a multi-row pass runs exactly the one-row computation of that row (its own position,
    // part count, scratch and tickets), so a row's result does not depend on how many rows share the pass
    {
        const int r = blockIdx.y;
        q += (size_t)r * H * DT_D;
        out += (size_t)r * H * DT_D;
        slot += r;
        pos += r;
        scr += (size_t)r * H * PG * (2 + DT_D);
        cnt += (size_t)r * KVH;
    }
    const int T = (int)min((int64_t)Tmax, pos[0] + 1);
    const int ntiles = (T + DT_BK - 1) / DT_BK;
    // parts: PLONG from MINPOS; below it PSHORT, or with TPPS > 0 (N5 A14) one part per TPPS tiles, at most PSHORT.
    // A function of the row's own position only, so a DT1R row and a one-row launch at that position agree.
    const int P = pos[0] >= MINPOS ? PLONG : TPPS > 0 ? min(PSHORT, max(1, (ntiles + TPPS - 1) / TPPS)) : PSHORT;
    // N5 A14: a block runs G of the GQA group's GQ query heads (GQ / G sub-groups per KV head). Each head's arithmetic
    // does not depend on G, so every split of a group gives byte-identical results (test_dt1_ref checks it).
    const int nsub = GQ / G, grp = blockIdx.x / PG, part = blockIdx.x % PG;
    const int kvh = grp / nsub, h0 = kvh * GQ + (grp % nsub) * G;  // this block's KV head and first query head
    if (part >= P) { DT1_PROBE_END(part, P); return; }  // block-uniform
    DT1_MARK(c_work);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tb = (int)((int64_t)ntiles * part / P), te = (int)((int64_t)ntiles * (part + 1) / P);
    const size_t rbase = ((size_t)slot[0] * KVH + kvh) * Tmax;
    const uint8_t* kb = reinterpret_cast<const uint8_t*>(kv_k) + rbase * RBK;
    const uint8_t* vb = reinterpret_cast<const uint8_t*>(kv_v) + rbase * RBV;

    for (int i = tid; i < G * DT_D; i += DT_NT) {
        const int g = i / DT_D, j = i % DT_D;
        s.q[g][j] = __half2float(q[(size_t)(h0 + g) * DT_D + kv1_dim(j, DT_D)]) * scale;
    }
    if (tid < G) s.m[0][tid] = -INFINITY;

    const int st = (warp & 1) * 32 + lane, sq = warp >> 1;  // score role: tile position, dim quarter
    const int dg = lane & 15, vr = warp * 2 + (lane >> 4);  // PV role: 8-element group, position residue (mod 16)
    float acc[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[g][e] = 0.f;
    float lsum = 0.f;  // thread g < G: running denominator of head g

    uint4 kn[KLD];
    __half knsc = __float2half(0.f);
    VT vn[4];
    __half vnsc[4];
    auto load_k = [&](int tt) {
#pragma unroll
        for (int i = 0; i < KLD; ++i) {
            const int c = tid + DT_NT * i, t = c / CPR, p = tt * DT_BK + t;
            kn[i] = p < T ? *reinterpret_cast<const uint4*>(kb + (size_t)p * RBK + (c % CPR) * 16) : make_uint4(0, 0, 0, 0);
        }
        if (K8) {  // DT_NT == DT_BK * (DT_D / KV8_GROUP): one scale per thread
            const int t = tid / (DT_D / KV8_GROUP), g = tid % (DT_D / KV8_GROUP);
            knsc = tt * DT_BK + t < T ? ksc[(rbase + tt * DT_BK + t) * (DT_D / KV8_GROUP) + g] : __float2half(0.f);
        }
    };
    auto load_v = [&](int tt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = tt * DT_BK + vr + 16 * i;
            if (p < T) {
                vn[i] = *reinterpret_cast<const VT*>(vb + (size_t)p * RBV + dg * sizeof(VT));
                if (V8) vnsc[i] = vsc[(rbase + p) * (DT_D / KV8_GROUP) + 8 * dg / KV8_GROUP];
            } else {
                memset(&vn[i], 0, sizeof(VT));
                vnsc[i] = __float2half(0.f);
            }
        }
    };
    if (tb < te) { load_k(tb); load_v(tb); }
    DT1_MARK(c_loaded);

    int cur = 0;
    for (int tt = tb; tt < te; ++tt) {
        // the previous tile's score reads of the K tile ended before its later barriers
#pragma unroll
        for (int i = 0; i < KLD; ++i) {
            const int c = tid + DT_NT * i, t = c / CPR, ch = (c % CPR) ^ (t & 7);
            reinterpret_cast<uint4*>(K8 ? (void*)s.u.k8 : (void*)s.u.k)[t * CPR + ch] = kn[i];
        }
        if (K8) s.ksc[tid / (DT_D / KV8_GROUP)][tid % (DT_D / KV8_GROUP)] = knsc;
        VT vc[4];
        __half vcsc[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { vc[i] = vn[i]; vcsc[i] = vnsc[i]; }
        __syncthreads();  // B1: K tile (and on the first tile q / m) visible
        if (tt + 1 < te) { load_k(tt + 1); load_v(tt + 1); }

        {   // scores: thread (st, sq) over physical elements 32 sq .. 32 sq + 31 for every head
            float kf[32];
            if constexpr (K8) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint4 x = reinterpret_cast<const uint4*>(s.u.k8)[st * CPR + ((2 * sq + i) ^ (st & 7))];
                    dt_i8x4(x.x, kf + 16 * i); dt_i8x4(x.y, kf + 16 * i + 4);
                    dt_i8x4(x.z, kf + 16 * i + 8); dt_i8x4(x.w, kf + 16 * i + 12);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    dt_h8(reinterpret_cast<const uint4*>(s.u.k)[st * CPR + ((4 * sq + i) ^ (st & 7))], kf + 8 * i);
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float4* qv = reinterpret_cast<const float4*>(&s.q[g][32 * sq]);
                float acc_s = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 qq = qv[i];
                    acc_s = fmaf(qq.x, kf[4 * i], acc_s);
                    acc_s = fmaf(qq.y, kf[4 * i + 1], acc_s);
                    acc_s = fmaf(qq.z, kf[4 * i + 2], acc_s);
                    acc_s = fmaf(qq.w, kf[4 * i + 3], acc_s);
                }
                s.sp[sq][g][st] = K8 ? acc_s * __half2float(s.ksc[st][sq]) : acc_s;  // K8: quarter sq = group sq
            }
        }
        __syncthreads();  // B2: partial scores visible

        float sv[NE];
#pragma unroll
        for (int n = 0; n < NE; ++n) {
            const int i = tid + DT_NT * n;
            sv[n] = -INFINITY;
            if (i < G * DT_BK) {  // warp-uniform: G * 64 is a multiple of 32
                const int g = i / DT_BK, t = i % DT_BK;
                if (tt * DT_BK + t < T) {
                    sv[n] = ((s.sp[0][g][t] + s.sp[1][g][t]) + s.sp[2][g][t]) + s.sp[3][g][t];
                }
                float mx = sv[n];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
                if (lane == 0) s.wmax[g][t >> 5] = mx;
            }
        }
        __syncthreads();  // B3: tile maxima visible

#pragma unroll
        for (int n = 0; n < NE; ++n) {
            const int i = tid + DT_NT * n;
            if (i < G * DT_BK) {
                const int g = i / DT_BK, t = i % DT_BK;
                const float mn = fmaxf(s.m[cur][g], fmaxf(s.wmax[g][0], s.wmax[g][1]));
                const float p = sv[n] == -INFINITY ? 0.f : __expf(sv[n] - mn);
                s.pr[g][t] = p;
                float sum = p;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
                if (lane == 0) s.wsum[g][t >> 5] = sum;
                if (t == 0) s.m[cur ^ 1][g] = mn;
            }
        }
        __syncthreads();  // B4: probabilities, sums, new maxima visible

        float corr[G];
#pragma unroll
        for (int g = 0; g < G; ++g) corr[g] = __expf(s.m[cur][g] - s.m[cur ^ 1][g]);  // exp(-inf) = 0 on the first tile
        if (tid < G) lsum = lsum * __expf(s.m[cur][tid] - s.m[cur ^ 1][tid]) + (s.wsum[tid][0] + s.wsum[tid][1]);
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[g][e] *= corr[g];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = vr + 16 * i;
            float vf[8];
            if constexpr (V8) { dt_i8x4(vc[i].x, vf); dt_i8x4(vc[i].y, vf + 4); }
            else dt_h8(vc[i], vf);
            const float vs = V8 ? __half2float(vcsc[i]) : 1.f;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float p = V8 ? s.pr[g][t] * vs : s.pr[g][t];
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[g][e] = fmaf(p, vf[e], acc[g][e]);
            }
        }
        cur ^= 1;
    }

    DT1_MARK(c_tiles);
    // block result: sum the 16 position residues (lane ^ 16, then the 8 warps in order) -> scratch part
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[g][e] += __shfl_xor_sync(0xffffffff, acc[g][e], 16);
    __syncthreads();  // every K tile read is done before the union is reused
    if (lane < 16)
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int e = 0; e < 8; ++e) s.u.red[warp][g][8 * dg + e] = acc[g][e];
    if (tid < G) s.wsum[tid][0] = lsum;
    __syncthreads();
    DT1_MARK(c_reduced);
    constexpr int cph = DT_D / QCHUNK;
    const int K = H * DT_D;
    if (P == 1) {  // one part: the merge would be o * exp(0) / (l * exp(0)) - write it directly, no scratch / ticket
        for (int i = tid; i < G * DT_D; i += DT_NT) {
            const int g = i / DT_D, j = i % DT_D;
            float o = 0.f;
#pragma unroll
            for (int w = 0; w < DT_NT / 32; ++w) o += s.u.red[w][g][j];
            out[(size_t)(h0 + g) * DT_D + kv1_dim(j, DT_D)] = __float2half(o / s.wsum[g][0]);
        }
        if (!a) { DT1_PROBE_END(part, P); return; }  // DT1R: the o-proj quantises the rows itself
        __syncthreads();
        for (int c = warp; c < G * cph; c += DT_NT / 32) {
            const int ch = h0 * cph + c;
            const __half2 h2 = __ldcg(reinterpret_cast<const __half2*>(out + (size_t)ch * QCHUNK) + lane);
            quantize_chunk_vals_x<ROT>(__low2float(h2), __high2float(h2), a, xs, asum, K, 0, ch, lane);
        }
        DT1_PROBE_END(part, P);
        return;
    }
    constexpr int PS = 2 + DT_D;
    for (int i = tid; i < G * DT_D; i += DT_NT) {
        const int g = i / DT_D, j = i % DT_D;
        float o = 0.f;
#pragma unroll
        for (int w = 0; w < DT_NT / 32; ++w) o += s.u.red[w][g][j];
        scr[((size_t)(h0 + g) * P + part) * PS + 2 + j] = o;
    }
    if (tid < G) {
        float* sw = scr + ((size_t)(h0 + tid) * P + part) * PS;
        sw[0] = s.m[cur][tid];
        sw[1] = lsum;
    }

    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const bool last = atomicAdd(&cnt[grp], 1) == P - 1;  // one ticket per (KV head, sub-group)
        if (last) atomicExch(&cnt[grp], 0);
        s_last = last;
    }
    __syncthreads();
    if (!s_last) { DT1_PROBE_END(part, P); return; }
    __threadfence();  // acquire: the other parts' scratch is read after the ticket

    // N5 G197: with G >= 4 heads per block, each part's weight exp(m_p - gm) and denominator are computed once per (head,
    // part) in shared memory (the block's own result is already in scratch, so the reduction buffer is free) and the output
    // loads no longer wait on each other; the per-element merge re-read every part's m / l and branched on a loaded l, a
    // chain of dependent L2 round trips per part on the launch's critical path. The same operations in the same order:
    // byte-identical either way. G <= 2 keeps the per-element merge (measured: the shared-memory form cost 0.5-3% there,
    // research/n5/results/g197/).
    if constexpr (G >= 4) {
        float* const mw = &s.u.red[0][0][0];  // [G][P] the parts' weights
        float* const ml = mw + G * P;         // [G][P] the parts' l (0: an empty part, skipped), then [G] denominators
        for (int i = tid; i < G * P; i += DT_NT) {
            const float* sh = scr + (size_t)(h0 + i / P) * P * PS;
            float gm = -INFINITY;
            for (int p = 0; p < P; ++p) gm = fmaxf(gm, __ldcg(sh + p * PS));
            const int p = i % P;
            const float lp = __ldcg(sh + p * PS + 1);
            ml[i] = lp;
            mw[i] = lp > 0.f ? __expf(__ldcg(sh + p * PS) - gm) : 0.f;  // an empty part is skipped below, as before
        }
        __syncthreads();
        if (tid < G) {
            float gl = 0.f;
            for (int p = 0; p < P; ++p)
                if (ml[tid * P + p] > 0.f) gl += ml[tid * P + p] * mw[tid * P + p];
            ml[G * P + tid] = gl;
        }
        __syncthreads();
        for (int i = tid; i < G * DT_D; i += DT_NT) {
            const int g = i / DT_D, j = i % DT_D;
            const float* sh = scr + (size_t)(h0 + g) * P * PS + 2 + j;
            float o = 0.f;
#pragma unroll 4
            for (int p = 0; p < P; ++p)
                if (ml[g * P + p] > 0.f) o += __ldcg(sh + p * PS) * mw[g * P + p];
            out[(size_t)(h0 + g) * DT_D + kv1_dim(j, DT_D)] = __float2half(o / ml[G * P + g]);
        }
    } else {
        for (int i = tid; i < G * DT_D; i += DT_NT) {
            const int g = i / DT_D, j = i % DT_D;
            const float* sh = scr + (size_t)(h0 + g) * P * PS;
            float gm = -INFINITY;
            for (int p = 0; p < P; ++p) gm = fmaxf(gm, __ldcg(sh + p * PS));
            float gl = 0.f, o = 0.f;
            for (int p = 0; p < P; ++p) {
                const float lp = __ldcg(sh + p * PS + 1);
                if (lp > 0.f) {
                    const float w = __expf(__ldcg(sh + p * PS) - gm);
                    gl += lp * w;
                    o += __ldcg(sh + p * PS + 2 + j) * w;
                }
            }
            out[(size_t)(h0 + g) * DT_D + kv1_dim(j, DT_D)] = __float2half(o / gl);
        }
    }
    if (!a) { DT1_PROBE_END(part, P); return; }
    __syncthreads();  // this block's out heads are written and visible to the block
    for (int c = warp; c < G * cph; c += DT_NT / 32) {
        const int ch = h0 * cph + c;
        const __half2 h2 = __ldcg(reinterpret_cast<const __half2*>(out + (size_t)ch * QCHUNK) + lane);
        quantize_chunk_vals_x<ROT>(__low2float(h2), __high2float(h2), a, xs, asum, K, 0, ch, lane);
    }
    DT1_PROBE_END(part, P);
}

template <int G, bool K8, bool V8>
bool dt1_launch(const __half* q, const void* k, const void* v, const __half* ksc, const __half* vsc, const int64_t* slot,
                const int64_t* pos, __half* out, int32_t* a, float* xs, int32_t* asum, int H, int KVH, int Tmax,
                float scale, bool rot, int M, int PS, int PL, int MINPOS, int TPPS, float* scr, int* cnt,
                cudaStream_t st) {
    const int PG = PS > PL ? PS : PL, GQ = H / KVH;
    if (GQ % G || (M > 1 && G != GQ)) return false;
    if (G >= 4 && 2 * PG + 1 > (DT_NT / 32) * DT_D) return false;  // G197: the merge's [G][P] weights / l + [G] sums fit the reduction buffer  // multi-row passes keep whole groups (their tickets: KVH per row)
    const dim3 grid(KVH * (GQ / G) * PG, M);
    if (rot) decode_tiled_quant_kernel<G, K8, V8, true><<<grid, DT_NT, 0, st>>>(q, k, v, ksc, vsc, slot, pos, out, a, xs, asum, H, KVH, GQ, Tmax, scale, PG, PS, PL, MINPOS, TPPS, scr, cnt);
    else decode_tiled_quant_kernel<G, K8, V8, false><<<grid, DT_NT, 0, st>>>(q, k, v, ksc, vsc, slot, pos, out, a, xs, asum, H, KVH, GQ, Tmax, scale, PG, PS, PL, MINPOS, TPPS, scr, cnt);
    return true;
}

}  // namespace

int dt1_scratch_floats(int H, int P) { return H * P * (2 + DT_D); }

#ifdef CARTHAGE_DT1_PROBE
// D18d probe build: forget the records so far (call between the warm-up and the measured tokens)
bool dt1_probe_reset() {
    const unsigned z = 0;
    return cudaMemcpyToSymbol(g_dt1_probe_n, &z, sizeof z) == cudaSuccess;  // Codex D18d #3: a failed reset is refused
}
// write every record (one CSV row per block, in completion order) to path; returns the count, -1 on an I/O error
int dt1_probe_dump(const char* path) {
    unsigned n = 0;
    if (cudaMemcpyFromSymbol(&n, g_dt1_probe_n, sizeof n) != cudaSuccess) return -3;  // -3: a CUDA copy failed
    const unsigned kept = n < kDt1ProbeCap ? n : kDt1ProbeCap;
    Dt1ProbeRec* h = new Dt1ProbeRec[kept ? kept : 1];
    if (kept && cudaMemcpyFromSymbol(h, g_dt1_probe, kept * sizeof(Dt1ProbeRec)) != cudaSuccess) { delete[] h; return -3; }
    FILE* f = fopen(path, "w");
    if (!f) { delete[] h; return -1; }
    fprintf(f, "seq,blk,smid,part,nparts,grid,gt_entry,gt_exit,c_entry,c_work,c_loaded,c_tiles,c_reduced,c_exit\n");
    for (unsigned i = 0; i < kept; ++i) {
        const Dt1ProbeRec& r = h[i];
        fprintf(f, "%u,%u,%u,%u,%u,%u,%llu,%llu,%lld,%lld,%lld,%lld,%lld,%lld\n", i, r.blk, r.smid, r.part, r.nparts,
                r.grid, (unsigned long long)r.gt_entry, (unsigned long long)r.gt_exit, (long long)r.c_entry,
                (long long)r.c_work, (long long)r.c_loaded, (long long)r.c_tiles, (long long)r.c_reduced,
                (long long)r.c_exit);
    }
    delete[] h;
    const bool ok = fclose(f) == 0;
    return ok ? (int)(n > kDt1ProbeCap ? -2 : (int)kept) : -1;  // -2: the buffer overflowed (records lost)
}
#endif

// Resident DT1 blocks per SM for the kernel launch_decode_attention_dt1_quant would run (0 = no such kernel). The long
// part count fills exactly one wave: P = blocks per SM * SMs / KVH (test_dt1_ref bench, GTX 1650: 2 blocks of the G = 2
// kernels per SM -> P = 3 for 8 KV heads; 1 block of G = 7 / 8 -> P = 7 for 2 KV heads; a second, partial wave costs
// 10 - 15%).
int dt1_blocks_per_sm(int H, int KVH, bool rot, bool k8, bool v8) {
    if (KVH < 1 || H % KVH || (k8 && !v8)) return 0;
    int n = 0;
#define DT1_O(GG, K8, V8) \
    (rot ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, decode_tiled_quant_kernel<GG, K8, V8, true>, DT_NT, 0) \
         : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, decode_tiled_quant_kernel<GG, K8, V8, false>, DT_NT, 0))
#define DT1_G(GG) \
    case GG: if ((k8 ? DT1_O(GG, true, true) : v8 ? DT1_O(GG, false, true) : DT1_O(GG, false, false)) != cudaSuccess) n = 0; break;
    switch (H / KVH) {
        DT1_G(1) DT1_G(2) DT1_G(4) DT1_G(6) DT1_G(7) DT1_G(8)
        default: return 0;
    }
#undef DT1_G
#undef DT1_O
    return n;
}

// One decode row, D = 128, no window / softcap, G in {1, 2, 4, 6, 7, 8}; P parts per KV head (grid KVH x GQ / GB x P).
// GB: query heads per block (N5 A14), a divisor of the group G = H / KVH among {1, 2, 4, 6, 7, 8}; 0 = the whole
// group. Every GB gives byte-identical results; tickets: KVH x G / GB ints.
// k8 / v8: K / V are KV8 INT8 rows with the scale arrays ksc / vsc [NS, KVH, Tmax, D / KV8_GROUP] (KV8: both, KV8V:
// v8 only), else fp16 rows. false = not launched (the caller keeps its own path).
// attn_only (N5 G208 C.3, FIXES G232): a, xs and asum are all null (attention-only: out is written, the o-proj
// quantiser does not run; the kernel reads them only after `if (!a) return`) or all set; a mixed tuple is refused
// (false, nothing launched). q, k, v, slot, pos, out, scr and cnt must be non-null; k8 needs ksc and v8 needs vsc.
bool launch_decode_attention_dt1_quant(const __half* q, const void* k, const void* v, const __half* ksc,
                                       const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out,
                                       int32_t* a, float* xs, int32_t* asum, int M, int H, int KVH, int Tmax, int D,
                                       float scale, int window, float softcap, bool rot, bool k8, bool v8, int P,
                                       float* scr, int* cnt, cudaStream_t st, int GB, int TPP) {
    if (M != 1 || D != DT_D || window > 0 || softcap > 0.f || !scr || !cnt || P < 1 || KVH < 1 || H % KVH) return false;
    const bool attn_only = !a;
    if (attn_only != !xs || attn_only != !asum || !q || !k || !v || !slot || !pos || !out) return false;
    if ((k8 && !ksc) || (v8 && !vsc) || (k8 && !v8) || GB < 0 || (GB && (H / KVH) % GB) || TPP < 0) return false;
    // TPP > 0: the parts follow the position, at most P (every position below MINPOS = INT_MAX); else P parts
#define DT1_L(GG, K8, V8) dt1_launch<GG, K8, V8>(q, k, v, ksc, vsc, slot, pos, out, a, xs, asum, H, KVH, Tmax, scale, rot, 1, P, P, TPP > 0 ? INT_MAX : 0, TPP, scr, cnt, st)
#define DT1_G(GG) \
    case GG: return k8 ? DT1_L(GG, true, true) : v8 ? DT1_L(GG, false, true) : DT1_L(GG, false, false);
    switch (GB ? GB : H / KVH) {
        DT1_G(1) DT1_G(2) DT1_G(4) DT1_G(6) DT1_G(7) DT1_G(8)
        default: return false;
    }
#undef DT1_G
#undef DT1_L
}

// DT1R: M rows (2 <= M <= DT1R_MAX_ROWS) of decode attention, each row bit-identical to the one-row DT1 at its own
// position: P = PL parts at positions >= MINPOS, else PS (the one-row launch's long_rows_ rule). Writes out only (the
// o-proj quantises). Scratch dt1_scratch_floats(H, max(PS, PL)) floats + KVH ints per row; false = not launched.
bool launch_decode_attention_dt1_rows(const __half* q, const void* k, const void* v, const __half* ksc,
                                      const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out, int M,
                                      int H, int KVH, int Tmax, int D, float scale, int window, float softcap, bool rot,
                                      bool k8, bool v8, int PS, int PL, int MINPOS, float* scr, int* cnt,
                                      cudaStream_t st, int TPPS) {
    if (M < 2 || M > DT1R_MAX_ROWS || D != DT_D || window > 0 || softcap > 0.f || !scr || !cnt || PS < 1 || PL < 1 ||
        KVH < 1 || H % KVH)
        return false;
    if ((k8 && !ksc) || (v8 && !vsc) || (k8 && !v8) || TPPS < 0) return false;
#define DT1_L(GG, K8, V8) dt1_launch<GG, K8, V8>(q, k, v, ksc, vsc, slot, pos, out, nullptr, nullptr, nullptr, H, KVH, Tmax, scale, rot, M, PS, PL, MINPOS, TPPS, scr, cnt, st)
#define DT1_G(GG) \
    case GG: return k8 ? DT1_L(GG, true, true) : v8 ? DT1_L(GG, false, true) : DT1_L(GG, false, false);
    switch (H / KVH) {
        DT1_G(1) DT1_G(2) DT1_G(4) DT1_G(6) DT1_G(7) DT1_G(8)
        default: return false;
    }
#undef DT1_G
#undef DT1_L
}
