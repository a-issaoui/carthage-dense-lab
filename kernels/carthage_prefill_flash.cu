// PA2: tiled ("flash") causal prefill attention for the GTX 1650 (sm_75, no tensor cores), opt-in CARTHAGE_PA2=1.
//
// PA1 (kernels/carthage_attention.cu) walks positions one at a time per warp and pays a 32-lane shuffle reduction plus
// an online-softmax update for every (row, position) pair, and serves one query head per block. At a 4,096-token prompt
// it was 85% of all prefill kernel time (profiles/claude/prefill4096). PA2 instead treats attention as two tiled matrix
// products on the FP32 CUDA cores:
//
//   block   = (kv head, tile of RB = 64 / G prompt rows); all G query heads of the kv head share every K / V tile, so
//             the block owns 64 query vectors (vec = g * RB + row)
//   tile    = 64 key positions starting at an absolute multiple of 64 (D 256: 32, pa2_bk below)
//   smem    = Q^T [D][64] fp16 (an exact copy of q), K [64][D] fp32 with an XOR swizzle, V [64][D] fp16; P^T [64][68] fp32
//             reuses the K space once the scores are done  -> 64 KB dynamic shared memory at D = 128
//   warp w  = query vectors 8w .. 8w + 7. Q.K^T: lane scores key columns lane and lane + 32 (one 128-bit Q load feeds
//             16 FMAs). P.V: lane owns output dims 2 lane + 64 j + {0, 1} (half2 V loads, broadcast P loads)
//   softmax = online, once per 64-position tile per vector
//
// Numerical contract (tier 2, NOT byte-identical to PA1): a vector's arithmetic depends only on its own position and the
// cache contents. Positions beyond a row are masked to -inf, which leaves its running max, sum and accumulator
// bit-unchanged, so a row's output is independent of the chunk it was prefilled in and of the other rows of its block
// (prompt-reuse exactness is preserved), but it differs from PA1 / the decode kernel by FP32 association and by applying
// the softmax scale to each finished dot product instead of to q. Launcher requirements: rows are one slot at
// consecutive positions (prefill), no sliding window, D in {64, 128, 256} (KV8: {64, 128}), H % KVH == 0, G <= 64. N1: when G does not divide
// 64 (Qwen2.5-1.5B: G = 6) a block owns RB = floor(64 / G) rows and its last 64 - G RB vectors are padding (every
// score masked); for every G that divides 64 nothing changes.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

#include "carthage_kv8.cuh"

namespace {

constexpr int PA2_VEC = 64;  // query vectors per block
constexpr int PA2_WARPS = 8;
constexpr int PA2_VPW = PA2_VEC / PA2_WARPS;  // vectors per warp (8)
constexpr int PT_LD = PA2_VEC + 4;            // P^T row stride (floats): conflict-free 128-bit stores
constexpr size_t PA2_SMEM_CAP = 64 * 1024;    // sm_75's dynamic shared memory per block (the launcher asserts it)

// G614 (a): the tile shape per head size is the first of (key tile 64, K fp32), (64, fp16), (32, fp32), (32, fp16)
// whose Q^T + K (or P^T, which reuses it) + V tiles fit PA2_SMEM_CAP. D 64 and 128 keep (64, fp32), the N1 kernel;
// D 256 takes (32, fp16): 32 + 16 + 16 KB. An fp16 K tile holds the cache's own fp16 values and widens them at the
// read, the same floats as the fp32 tile; a 32-key tile only regroups the online-softmax updates (a reassociation).
template <int BK, bool KH> __host__ __device__ constexpr size_t pa2_kbytes(int D) {  // the K tile or P^T, the larger
    return (size_t)BK * D * (KH ? 2 : 4) > (size_t)BK * PT_LD * 4 ? (size_t)BK * D * (KH ? 2 : 4) : (size_t)BK * PT_LD * 4;
}
template <int BK, bool KH> __host__ __device__ constexpr size_t pa2_bytes(int D) {
    return (size_t)D * PA2_VEC * 2 + pa2_kbytes<BK, KH>(D) + (size_t)BK * D * 2;
}
template <int D> __host__ __device__ constexpr int pa2_bk() {
    return pa2_bytes<64, false>(D) <= PA2_SMEM_CAP || pa2_bytes<64, true>(D) <= PA2_SMEM_CAP ? 64 : 32;
}
template <int D> __host__ __device__ constexpr bool pa2_khalf() { return pa2_bytes<pa2_bk<D>(), false>(D) > PA2_SMEM_CAP; }
template <int D> __host__ __device__ constexpr size_t pa2_smem_bytes() { return pa2_bytes<pa2_bk<D>(), pa2_khalf<D>()>(D); }

// K tile element (c, d) lives at c * D + (d ^ (c & 31)): lanes reading one d for 32 consecutive c, or one c for 32
// consecutive d, touch 32 distinct banks (d < D and the xor only flips the low 5 bits, so the index stays in the row;
// in an fp16 tile two lanes share a word, a broadcast).
template <int D>
__device__ __forceinline__ int kswz(int c, int d) { return c * D + (d ^ (c & 31)); }

// a K tile element as the score loop's float (explicit: the torch build has no implicit half conversions)
__device__ __forceinline__ float kwiden(float x) { return x; }
__device__ __forceinline__ float kwiden(__half x) { return __half2float(x); }

// Q8: a KV8 cache (INT8 V), K8: its K is INT8 too (false: KV8V, fp16 K rows)
template <int D, bool PERM, bool Q8 = false, bool K8 = Q8>
__global__ void __launch_bounds__(32 * PA2_WARPS, 1) prefill_flash_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out, int M, int H, int KVH,
    int Tmax, float scale, float softcap, const __half* __restrict__ ksc = nullptr,
    const __half* __restrict__ vsc = nullptr) {
    static_assert(!Q8 || PERM, "KV8 caches use the KV1 layout");
    // KV1 permutation: storage index j holds dim kv1_dim(j, D) (kernels/carthage_kv8.cuh)
    constexpr int DP = D / 64;    // half2 output pairs per lane
    constexpr int PA2_BK = pa2_bk<D>();  // key positions per tile
    constexpr int CPL = PA2_BK / 32;     // key columns per lane
    using KT = typename std::conditional<pa2_khalf<D>(), __half, float>::type;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Qh = reinterpret_cast<__half*>(smem_raw);                    // [D][PA2_VEC]
    KT* Ks = reinterpret_cast<KT*>(smem_raw + (size_t)D * PA2_VEC * 2);  // [PA2_BK][D] swizzled / P^T
    __half* Vh = reinterpret_cast<__half*>(smem_raw + (size_t)D * PA2_VEC * 2 + pa2_kbytes<PA2_BK, pa2_khalf<D>()>(D));

    const int G = H / KVH, RB = PA2_VEC / G;
    const int kvh = blockIdx.x, row0 = blockIdx.y * RB;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rows = min(RB, M - row0);
    const int64_t p0 = pos[0], sl = slot[0];
    const size_t base = ((size_t)sl * KVH + kvh) * Tmax * D;
    const __half* kb = k + base;
    const __half* vb = v + base;
    const int8_t* kb8 = reinterpret_cast<const int8_t*>(k) + base;  // KV8: byte rows, per-position scales
    const int8_t* vb8 = reinterpret_cast<const int8_t*>(v) + base;
    const size_t sbase = ((size_t)sl * KVH + kvh) * Tmax;  // KV8: row index of position 0

    // Q^T tile (q's fp16 values, unscaled); consecutive threads take consecutive vectors (conflict-free transposed
    // stores). Vectors of rows past the pass are zero and never written back.
    for (int i = tid; i < PA2_VEC * D; i += blockDim.x) {
        const int vec = i % PA2_VEC, d = i / PA2_VEC;
        const int g = vec / RB, r = vec % RB;
        Qh[d * PA2_VEC + vec] = g < G && r < rows ? q[((size_t)(row0 + r) * H + kvh * G + g) * D + d] : __float2half(0.f);
    }

    int vpos[PA2_VPW];
#pragma unroll
    for (int i = 0; i < PA2_VPW; ++i) {
        const int vec = warp * PA2_VPW + i, r = vec % RB;
        vpos[i] = vec < G * RB && r < rows ? (int)(p0 + row0 + r) : -1;  // -1: padding vector (every score masked)
    }
    const int tmax = (int)(p0 + row0 + rows - 1);  // last position any row of the tile attends to

    float m[PA2_VPW], l[PA2_VPW], acc[PA2_VPW][2 * DP];
#pragma unroll
    for (int i = 0; i < PA2_VPW; ++i) {
        m[i] = -INFINITY; l[i] = 0.f;
#pragma unroll
        for (int j = 0; j < 2 * DP; ++j) acc[i][j] = 0.f;
    }

    // PA2b (2026-10-25): the next tile's K / V words are fetched into registers right after the current tile is staged,
    // so their DRAM latency overlaps this tile's arithmetic (one block per SM: nothing else hides it). The words, their
    // conversion and the shared-memory stores are the single-buffered loop's -> byte-identical output.
    constexpr int NLD = PA2_BK * D / 4 / (32 * PA2_WARPS);  // 4-element K / V loads per thread per tile
    static_assert(PA2_BK * D / 4 % (32 * PA2_WARPS) == 0, "whole loads per thread");
    using KRaw = typename std::conditional<K8, uint32_t, uint2>::type;
    using VRaw = typename std::conditional<Q8, uint32_t, uint2>::type;
    KRaw kraw[NLD];
    VRaw vraw[NLD];
    float ksr[NLD], vsr[NLD];  // Q8: the rows' scales
    auto fetch = [&](int t0) {
#pragma unroll
        for (int n = 0; n < NLD; ++n) {
            const int i = tid + 32 * PA2_WARPS * n;
            const int c = i / (D / 4), j = (i % (D / 4)) * 4, t = t0 + c;
            memset(&kraw[n], 0, sizeof(KRaw));
            memset(&vraw[n], 0, sizeof(VRaw));
            ksr[n] = 0.f; vsr[n] = 0.f;
            if (t <= tmax) {
                if constexpr (K8) {
                    kraw[n] = *reinterpret_cast<const uint32_t*>(kb8 + (size_t)t * D + j);
                    ksr[n] = __half2float(ksc[(sbase + t) * (D / KV8_GROUP) + j / KV8_GROUP]);
                } else {
                    kraw[n] = *reinterpret_cast<const uint2*>(kb + (size_t)t * D + j);
                }
                if constexpr (Q8) {
                    vraw[n] = *reinterpret_cast<const uint32_t*>(vb8 + (size_t)t * D + j);
                    vsr[n] = __half2float(vsc[(sbase + t) * (D / KV8_GROUP) + j / KV8_GROUP]);
                } else {
                    vraw[n] = *reinterpret_cast<const uint2*>(vb + (size_t)t * D + j);
                }
            }
        }
    };
    fetch(0);

    for (int t0 = 0; t0 <= tmax; t0 += PA2_BK) {
        __syncthreads();  // previous tile's P / V readers are done (and Qh is complete on the first pass)
        // K / V rows t0 .. t0 + 63 -> shared, 4 elements per load. With KV1 and EPL == 4 the halves at storage index
        // j = 4 m hold dims m, m + 32, m + 64, m + 96, so consecutive lanes write consecutive banks.
#pragma unroll
        for (int n = 0; n < NLD; ++n) {
            const int i = tid + 32 * PA2_WARPS * n;
            const int c = i / (D / 4), j = (i % (D / 4)) * 4;
            __half kh[4], vh[4];
            if constexpr (K8) {  // 4 int8 codes per load, dequantised with the group's scale
                int8_t kc8[4];
                memcpy(kc8, &kraw[n], 4);
#pragma unroll
                for (int e = 0; e < 4; ++e) kh[e] = __float2half((float)kc8[e] * ksr[n]);
            } else {
                memcpy(kh, &kraw[n], 8);
            }
            if constexpr (Q8) {
                int8_t vc8[4];
                memcpy(vc8, &vraw[n], 4);
#pragma unroll
                for (int e = 0; e < 4; ++e) vh[e] = __float2half((float)vc8[e] * vsr[n]);
            } else {
                memcpy(vh, &vraw[n], 8);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int je = j + e;
                const int d = PERM ? kv1_dim(je, D) : je;
                if constexpr (std::is_same<KT, float>::value) Ks[kswz<D>(c, d)] = __half2float(kh[e]);
                else Ks[kswz<D>(c, d)] = kh[e];
                Vh[c * D + d] = vh[e];
            }
        }
        __syncthreads();
        if (t0 + PA2_BK <= tmax) fetch(t0 + PA2_BK);

        // scores of the warp's 8 vectors against key columns lane and (64-key tiles) lane + 32
        float s0[PA2_VPW], s1[PA2_VPW];
#pragma unroll
        for (int i = 0; i < PA2_VPW; ++i) { s0[i] = 0.f; s1[i] = 0.f; }
        const __half* qcol = Qh + warp * PA2_VPW;
#pragma unroll 4
        for (int d = 0; d < D; ++d) {
            const float k0 = kwiden(Ks[kswz<D>(lane, d)]);
            const float k1 = CPL > 1 ? kwiden(Ks[kswz<D>(lane + 32, d)]) : 0.f;
            const uint4 qraw = *reinterpret_cast<const uint4*>(qcol + d * PA2_VEC);
            __half2 qh2[4];
            memcpy(qh2, &qraw, 16);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 qf = __half22float2(qh2[u]);
                s0[2 * u] += qf.x * k0; s0[2 * u + 1] += qf.y * k0;
                if (CPL > 1) { s1[2 * u] += qf.x * k1; s1[2 * u + 1] += qf.y * k1; }
            }
        }

        // online softmax update, once per tile per vector
        const int ta = t0 + lane, tb = t0 + lane + 32;
        float pa[PA2_VPW], pb[PA2_VPW];
#pragma unroll
        for (int i = 0; i < PA2_VPW; ++i) {
            float xa = s0[i] * scale, xb = s1[i] * scale;
            if (softcap > 0.f) { xa = softcap * tanhf(xa / softcap); xb = softcap * tanhf(xb / softcap); }
            if (ta > vpos[i]) xa = -INFINITY;
            if (CPL == 1 || tb > vpos[i]) xb = -INFINITY;
            float mt = CPL > 1 ? fmaxf(xa, xb) : xa;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            const float m_new = fmaxf(m[i], mt);
            // m_new == -inf only for a padding vector (no valid position at all): keep it inert
            const float corr = m_new == -INFINITY ? 1.f : __expf(m[i] - m_new);
            pa[i] = xa == -INFINITY ? 0.f : __expf(xa - m_new);
            pb[i] = xb == -INFINITY ? 0.f : __expf(xb - m_new);
            float ps = CPL > 1 ? pa[i] + pb[i] : pa[i];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
            l[i] = l[i] * corr + ps;
            m[i] = m_new;
#pragma unroll
            for (int j = 0; j < 2 * DP; ++j) acc[i][j] *= corr;
        }

        // P^T [64][PT_LD] in the K space (every warp has finished reading K); rows padded so the two 128-bit stores of
        // a lane's 8 values hit distinct banks
        float* Pt = reinterpret_cast<float*>(Ks);
        __syncthreads();
        *reinterpret_cast<float4*>(Pt + lane * PT_LD + warp * PA2_VPW) = make_float4(pa[0], pa[1], pa[2], pa[3]);
        *reinterpret_cast<float4*>(Pt + lane * PT_LD + warp * PA2_VPW + 4) = make_float4(pa[4], pa[5], pa[6], pa[7]);
        if (CPL > 1) {
            *reinterpret_cast<float4*>(Pt + (lane + 32) * PT_LD + warp * PA2_VPW) = make_float4(pb[0], pb[1], pb[2], pb[3]);
            *reinterpret_cast<float4*>(Pt + (lane + 32) * PT_LD + warp * PA2_VPW + 4) = make_float4(pb[4], pb[5], pb[6], pb[7]);
        }
        __syncthreads();

        // acc += P . V; lane's dims 2 lane + 64 j + {0, 1}
#pragma unroll 4
        for (int c = 0; c < PA2_BK; ++c) {
            const float4 p4a = *reinterpret_cast<const float4*>(Pt + c * PT_LD + warp * PA2_VPW);
            const float4 p4b = *reinterpret_cast<const float4*>(Pt + c * PT_LD + warp * PA2_VPW + 4);
            const float pc[PA2_VPW] = {p4a.x, p4a.y, p4a.z, p4a.w, p4b.x, p4b.y, p4b.z, p4b.w};
            float2 vv[DP];
#pragma unroll
            for (int j = 0; j < DP; ++j)
                vv[j] = __half22float2(*reinterpret_cast<const __half2*>(Vh + c * D + 2 * lane + 64 * j));
#pragma unroll
            for (int i = 0; i < PA2_VPW; ++i)
#pragma unroll
                for (int j = 0; j < DP; ++j) {
                    acc[i][2 * j] += pc[i] * vv[j].x;
                    acc[i][2 * j + 1] += pc[i] * vv[j].y;
                }
        }
    }

#pragma unroll
    for (int i = 0; i < PA2_VPW; ++i) {
        if (vpos[i] < 0) continue;
        const int vec = warp * PA2_VPW + i, g = vec / RB, r = vec % RB;
        __half* o = out + ((size_t)(row0 + r) * H + kvh * G + g) * D;
        const float inv = 1.f / l[i];
#pragma unroll
        for (int j = 0; j < DP; ++j)
            *reinterpret_cast<__half2*>(o + 2 * lane + 64 * j) =
                __floats2half2_rn(acc[i][2 * j] * inv, acc[i][2 * j + 1] * inv);
    }
}

template <int D, bool PERM, bool Q8 = false, bool K8 = Q8>
bool launch_pa2(const __half* q, const __half* k, const __half* v, const int64_t* slot, const int64_t* pos,
                __half* out, int M, int H, int KVH, int Tmax, float scale, float softcap, cudaStream_t st,
                const __half* ksc = nullptr, const __half* vsc = nullptr) {
    constexpr size_t bytes = pa2_smem_bytes<D>();
    static_assert(bytes <= PA2_SMEM_CAP, "PA2 tile exceeds sm_75 shared memory");
    static const bool attr_ok = cudaFuncSetAttribute(prefill_flash_kernel<D, PERM, Q8, K8>,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) ==
                                cudaSuccess;
    if (!attr_ok) {
        cudaGetLastError();
        return false;
    }
    const int RB = PA2_VEC / (H / KVH);
    const dim3 grid(KVH, (M + RB - 1) / RB);
    prefill_flash_kernel<D, PERM, Q8, K8><<<grid, 32 * PA2_WARPS, bytes, st>>>(q, k, v, slot, pos, out, M, H, KVH,
                                                                           Tmax, scale, softcap, ksc, vsc);
    return true;
}

}  // namespace

// false = not launched (the caller keeps PA1 / the per-row kernel). contiguous: the host guarantees every row is the
// same slot with positions pos[0] + i (Engine::stage_rows checks it).
bool launch_prefill_attention_pa2(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                  const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                  int window, float softcap, bool kv1, bool contiguous, cudaStream_t st) {
    if (M <= 16 || window > 0 || !contiguous || KVH < 1 || H % KVH || H / KVH > PA2_VEC) return false;
    switch (D) {
        case 64: return kv1 ? launch_pa2<64, true>(q, k, v, slot, pos, out, M, H, KVH, Tmax, scale, softcap, st)
                            : launch_pa2<64, false>(q, k, v, slot, pos, out, M, H, KVH, Tmax, scale, softcap, st);
        case 128: return kv1 ? launch_pa2<128, true>(q, k, v, slot, pos, out, M, H, KVH, Tmax, scale, softcap, st)
                             : launch_pa2<128, false>(q, k, v, slot, pos, out, M, H, KVH, Tmax, scale, softcap, st);
        case 256: return kv1 ? launch_pa2<256, true>(q, k, v, slot, pos, out, M, H, KVH, Tmax, scale, softcap, st)
                             : launch_pa2<256, false>(q, k, v, slot, pos, out, M, H, KVH, Tmax, scale, softcap, st);
        default: return false;  // other head sizes keep PA1
    }
}

// KV8 variant (INT8 cache, kernels/carthage_kv8.cu): same contract and requirements, KV1 layout only. k8 = false: KV8V
// (fp16 K, INT8 V).
bool launch_prefill_attention_pa2_kv8(const __half* q, const void* k, const void* v, const __half* ksc,
                                      const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out, int M,
                                      int H, int KVH, int Tmax, int D, float scale, int window, float softcap,
                                      bool contiguous, bool k8, cudaStream_t st) {
    if (M <= 16 || window > 0 || !contiguous || KVH < 1 || H % KVH || H / KVH > PA2_VEC) return false;
    const __half* kh = static_cast<const __half*>(k);
    const __half* vh = static_cast<const __half*>(v);
    switch (D) {
        case 64: return k8 ? launch_pa2<64, true, true, true>(q, kh, vh, slot, pos, out, M, H, KVH, Tmax, scale, softcap, st, ksc, vsc)
                           : launch_pa2<64, true, true, false>(q, kh, vh, slot, pos, out, M, H, KVH, Tmax, scale, softcap, st, ksc, vsc);
        case 128: return k8 ? launch_pa2<128, true, true, true>(q, kh, vh, slot, pos, out, M, H, KVH, Tmax, scale, softcap, st, ksc, vsc)
                            : launch_pa2<128, true, true, false>(q, kh, vh, slot, pos, out, M, H, KVH, Tmax, scale, softcap, st, ksc, vsc);
        default: return false;
    }
}
