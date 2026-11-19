// Decode / speculative-verify / batched GQA attention over a multi-sequence FP16 KV cache, any head_dim that is a
// multiple of 32 and <= 256. Slots and positions are read from device memory, so the launch is CUDA-graph capturable.
//
//   q      [M, H, D]              fp16, one row per new token (already written to the cache)
//   k, v   [NS, KVH, Tmax, D]     fp16, NS sequence slots (contiguous per layer)
//   slot   [M] int64              cache slot (sequence) of each row
//   pos    [M] int64              position of each row's token; row i attends to t in [0, pos[i]] of its slot
//   out    [M, H, D]              fp16
//   window > 0: sliding-window attention, row i attends to t in [pos[i] - window + 1, pos[i]] (Mistral, Gemma local)
//   softcap > 0: scores become softcap * tanh(score / softcap) (Gemma 2); 0 / 0 is plain causal attention
// Rows of one sequence (e.g. a speculative verification) simply carry consecutive positions of the same slot.
// Grid = (H, M) blocks, 8 warps each. Warp w handles t = w, w+8, ... with an online softmax; warps merge in shared memory.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <type_traits>

#include "carthage_quant_chunk.cuh"  // U06d-1 (decode_attention_kv1_quant_kernel only)
#include "carthage_kv8.cuh"
#include "carthage_carveout.cuh"  // CS2: the one-row decode kernel prefers the shared carveout

#define ATT_WARPS 8
#define ATT_MAX_D 256

// kv_load / kv8_load / kv8_raw / kv8_deq / Kv8Raw: the shared KV1 row loaders, kernels/carthage_kv8.cuh (N5 G208 C.2)

// elements per lane = D / 32; U = positions per warp iteration; Q8: a KV8 cache (INT8 V), K8: its K is INT8 too (false:
// KV8V, fp16 K rows in the same KV1 layout)
template <int EPL, int U, bool PERM, bool Q8 = false, bool K8 = Q8>
__device__ __forceinline__ void decode_attention_body(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out, int H, int KVH,
    int Tmax, float scale, int window, float softcap, const __half* __restrict__ ksc = nullptr,
    const __half* __restrict__ vsc = nullptr) {
    static_assert(!Q8 || PERM, "KV8 caches use the KV1 layout");
    constexpr int D = EPL * 32;
    const int h = blockIdx.x, qi = blockIdx.y;
    const int kvh = h / (H / KVH);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int T = (int)min((int64_t)Tmax, pos[qi] + 1);
    const int t0 = window > 0 ? max(0, (int)pos[qi] - window + 1) : 0;
    const size_t base = ((size_t)slot[qi] * KVH + kvh) * Tmax * D;
    q += (size_t)qi * H * D;
    out += (size_t)qi * H * D;

    float qr[EPL], acc[EPL];
#pragma unroll
    for (int e = 0; e < EPL; ++e) {
        qr[e] = __half2float(q[(size_t)h * D + lane + 32 * e]) * scale;
        acc[e] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    const __half* kb = k + base;
    const __half* vb = v + base;
    // KV8: byte rows (same element offsets) and per-position scales
    const int8_t* kb8 = reinterpret_cast<const int8_t*>(k) + base;
    const int8_t* vb8 = reinterpret_cast<const int8_t*>(v) + base;
    const size_t sbase = ((size_t)slot[qi] * KVH + kvh) * Tmax;
    auto raw8 = [&](Kv8Raw<EPL>& r, int t, bool ok) {  // KD1: the loads of kv8_load / kv_load, no conversion
      if constexpr (Q8) kv8_raw_row<EPL, K8>(r, kb, kb8, vb8, ksc, vsc, sbase, t, lane, ok);
    };
    auto deq8 = [&](const Kv8Raw<EPL>& r, __half (&ko)[EPL], __half (&vo)[EPL]) {
      if constexpr (Q8) kv8_deq_row<EPL, K8>(r, ko, vo);
    };
    (void)raw8;
    (void)deq8;

    if constexpr (U == 1) {
        // step 5.2c attention (2026-10-09): the next position's K / V row is loaded one iteration ahead, so its DRAM latency
        // overlaps this position's dot product and softmax update (the loop waited on its own loads; 0.6B at 512 context:
        // attention 25.7% of a token at ~32% of DRAM bandwidth). Same values, same arithmetic, same order.
        __half kc[EPL], vc[EPL];
        Kv8Raw<EPL> rc, rn;  // KD1 (Q8): this / the next position's undecoded row
        (void)rc; (void)rn;
        {
            const int t = t0 + warp;
if constexpr (Q8) {
                raw8(rc, t, t < T);
} else if constexpr (PERM) {
                kv_load<EPL, true>(kc, kb + (size_t)t * D, lane, t < T); kv_load<EPL, true>(vc, vb + (size_t)t * D, lane, t < T);
} else {
#pragma unroll
            for (int e = 0; e < EPL; ++e) {
                kc[e] = t < T ? kb[(size_t)t * D + lane + 32 * e] : __float2half(0.f);
                vc[e] = t < T ? vb[(size_t)t * D + lane + 32 * e] : __float2half(0.f);
            }
}
        }
        for (int t = t0 + warp; t < T; t += ATT_WARPS) {
            const int tn = t + ATT_WARPS;
            __half kn[EPL], vn[EPL];
if constexpr (Q8) {
                raw8(rn, tn, tn < T);
                deq8(rc, kc, vc);
} else if constexpr (PERM) {
                kv_load<EPL, true>(kn, kb + (size_t)tn * D, lane, tn < T); kv_load<EPL, true>(vn, vb + (size_t)tn * D, lane, tn < T);
} else {
#pragma unroll
            for (int e = 0; e < EPL; ++e) {
                kn[e] = tn < T ? kb[(size_t)tn * D + lane + 32 * e] : __float2half(0.f);
                vn[e] = tn < T ? vb[(size_t)tn * D + lane + 32 * e] : __float2half(0.f);
            }
}
            float s = 0.f;
#pragma unroll
            for (int e = 0; e < EPL; ++e) s += qr[e] * __half2float(kc[e]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
            if (softcap > 0.f) s = softcap * tanhf(s / softcap);
            const float m_new = fmaxf(m, s);
            const float corr = __expf(m - m_new);  // exp(-inf) = 0 on the first step
            const float p = __expf(s - m_new);
            l = l * corr + p;
#pragma unroll
            for (int e = 0; e < EPL; ++e) acc[e] = acc[e] * corr + p * __half2float(vc[e]);
            m = m_new;
            if constexpr (Q8) rc = rn;
            else {
#pragma unroll
                for (int e = 0; e < EPL; ++e) { kc[e] = kn[e]; vc[e] = vn[e]; }
            }
        }

    } else {
        // step 5.2c A1c (2026-10-10): single-row launches only (the launcher picks U > 1 when M == 1). Each warp takes
        // a GROUP of U positions t, t+8, ..., t+8(U-1) per iteration: their scores (dot product + shuffle tree) are
        // independent and computed together, the online-softmax updates then run one by one in the original order; the
        // next group's K / V rows are loaded before this group's arithmetic. Same positions, arithmetic and order. On
        // multi-row grids the extra registers cost a block per SM (A1b: rows=4 / 8 -0.5%), so M > 1 keeps U = 1.
        __half kc[U][EPL], vc[U][EPL];
        Kv8Raw<EPL> rc[U];  // KD1 (Q8): this group's undecoded rows
        (void)rc;
#pragma unroll
        for (int j = 0; j < U; ++j) {
            const int t = t0 + warp + ATT_WARPS * j;
if constexpr (Q8) {
                raw8(rc[j], t, t < T);
} else if constexpr (PERM) {
                kv_load<EPL, true>(kc[j], kb + (size_t)t * D, lane, t < T); kv_load<EPL, true>(vc[j], vb + (size_t)t * D, lane, t < T);
} else {
#pragma unroll
            for (int e = 0; e < EPL; ++e) {
                kc[j][e] = t < T ? kb[(size_t)t * D + lane + 32 * e] : __float2half(0.f);
                vc[j][e] = t < T ? vb[(size_t)t * D + lane + 32 * e] : __float2half(0.f);
            }
}
        }
        for (int t = t0 + warp; t < T; t += ATT_WARPS * U) {
            __half kn[U][EPL], vn[U][EPL];
            Kv8Raw<EPL> rn[U];
            (void)rn;
#pragma unroll
            for (int j = 0; j < U; ++j) {
                const int tn = t + ATT_WARPS * (U + j);
if constexpr (Q8) {
                    raw8(rn[j], tn, tn < T);
} else if constexpr (PERM) {
                    kv_load<EPL, true>(kn[j], kb + (size_t)tn * D, lane, tn < T); kv_load<EPL, true>(vn[j], vb + (size_t)tn * D, lane, tn < T);
} else {
#pragma unroll
                for (int e = 0; e < EPL; ++e) {
                    kn[j][e] = tn < T ? kb[(size_t)tn * D + lane + 32 * e] : __float2half(0.f);
                    vn[j][e] = tn < T ? vb[(size_t)tn * D + lane + 32 * e] : __float2half(0.f);
                }
}
            }
            if constexpr (Q8) {
#pragma unroll
                for (int j = 0; j < U; ++j) deq8(rc[j], kc[j], vc[j]);
            }
            float sj[U];
#pragma unroll
            for (int j = 0; j < U; ++j) {
                float s = 0.f;
#pragma unroll
                for (int e = 0; e < EPL; ++e) s += qr[e] * __half2float(kc[j][e]);
                sj[j] = s;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int j = 0; j < U; ++j) sj[j] += __shfl_xor_sync(0xffffffff, sj[j], o);
#pragma unroll
            for (int j = 0; j < U; ++j) {
                if (t + ATT_WARPS * j >= T) break;  // warp-uniform: t depends only on the warp
                float s = sj[j];
                if (softcap > 0.f) s = softcap * tanhf(s / softcap);
                const float m_new = fmaxf(m, s);
                const float corr = __expf(m - m_new);  // exp(-inf) = 0 on the first step
                const float p = __expf(s - m_new);
                l = l * corr + p;
#pragma unroll
                for (int e = 0; e < EPL; ++e) acc[e] = acc[e] * corr + p * __half2float(vc[j][e]);
                m = m_new;
            }
            if constexpr (Q8) {
#pragma unroll
                for (int j = 0; j < U; ++j) rc[j] = rn[j];
            } else {
#pragma unroll
                for (int j = 0; j < U; ++j)
#pragma unroll
                    for (int e = 0; e < EPL; ++e) { kc[j][e] = kn[j][e]; vc[j][e] = vn[j][e]; }
            }
        }

    }

    __shared__ float s_m[ATT_WARPS], s_l[ATT_WARPS];
    __shared__ float s_acc[ATT_WARPS][ATT_MAX_D];
    if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
#pragma unroll
    for (int e = 0; e < EPL; ++e) s_acc[warp][lane + 32 * e] = acc[e];
    __syncthreads();

    // merge: every thread handles output dims d = tid, tid + 256, ...
    float gm = -INFINITY;
#pragma unroll
    for (int w = 0; w < ATT_WARPS; ++w) gm = fmaxf(gm, s_m[w]);
    float gl = 0.f;
#pragma unroll
    for (int w = 0; w < ATT_WARPS; ++w) gl += (s_l[w] > 0.f) ? s_l[w] * __expf(s_m[w] - gm) : 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.f;
#pragma unroll
        for (int w = 0; w < ATT_WARPS; ++w)
            if (s_l[w] > 0.f) o += s_acc[w][d] * __expf(s_m[w] - gm);
        out[(size_t)h * D + d] = __float2half(o / gl);
    }
}

template <int EPL, int U>
__global__ void __launch_bounds__(32 * ATT_WARPS) decode_attention_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out, int H, int KVH,
    int Tmax, float scale, int window, float softcap) {
    decode_attention_body<EPL, U, false>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap);
}
template <int EPL, int U>
__global__ void __launch_bounds__(32 * ATT_WARPS) decode_attention_kv1_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out, int H, int KVH,
    int Tmax, float scale, int window, float softcap) {
    decode_attention_body<EPL, U, true>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap);
}

// step 5.2c PF2 / PA1 (2026-10-11): PREFILL attention with row tiles. The prefill path ran decode_attention_kernel
// with one block per (head, row), so every row re-read its whole K / V prefix (0.6B: 36% of a 512-token prefill, 69% at
// 2048; results/step5/pf2/RESULT.md). Here one block takes (head h, a tile of PA_ROWS rows): warp w walks positions
// w, w+8, ... ONCE, loading each K / V row once (next one prefetched, as A1), and feeds it to every row of the tile
// whose context contains it. Per row the positions, order and arithmetic are decode_attention_kernel's M > 1 path
// (U = 1: same dot product, shuffle tree, softcap, online softmax, warp merge) -> byte-identical (tier 1). Rows of the
// tile that belong to another sequence than the first pending row are done in a further round of the same loop.
// No sliding window (a row's warp-to-position map depends on its window start): the launcher refuses window > 0
// (the kernel keeps the window argument only for an identical signature).
#define PA_ROWS 8
template <int EPL, bool PERM>
__device__ __forceinline__ void prefill_attention_body(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out, int H, int KVH,
    int Tmax, float scale, int window, float softcap) {
    // decode_attention_kernel's exact signature and grid (H, M) - the gate's trace differs only by the kernel symbol
    // (declared --replace); block y = r0 works for rows r0 .. r0 + 7, the other 7 of every 8 blocks exit at once
    constexpr int D = EPL * 32;
    const int h = blockIdx.x, r0 = blockIdx.y, M = gridDim.y;
    if (r0 % PA_ROWS) return;
    const int nr = min(PA_ROWS, M - r0);
    const int kvh = h / (H / KVH);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float s_m[ATT_WARPS], s_l[ATT_WARPS];
    __shared__ float s_acc[ATT_WARPS][ATT_MAX_D];
    unsigned pending = (1u << nr) - 1;
    while (pending) {
        const int first = __ffs(pending) - 1;
        const int64_t sl = slot[r0 + first];
        unsigned act = 0;
        int Tw = 0;
        int Tr[PA_ROWS];
#pragma unroll
        for (int r = 0; r < PA_ROWS; ++r) {
            Tr[r] = 0;
            if (((pending >> r) & 1u) && slot[r0 + r] == sl) {
                act |= 1u << r;
                Tr[r] = (int)min((int64_t)Tmax, pos[r0 + r] + 1);
                Tw = max(Tw, Tr[r]);
            }
        }
        pending &= ~act;
        const size_t base = ((size_t)sl * KVH + kvh) * Tmax * D;
        const __half* kb = k + base;
        const __half* vb = v + base;
        float qr[PA_ROWS][EPL], acc[PA_ROWS][EPL], m[PA_ROWS], l[PA_ROWS];
#pragma unroll
        for (int r = 0; r < PA_ROWS; ++r) {
            m[r] = -INFINITY; l[r] = 0.f;
#pragma unroll
            for (int e = 0; e < EPL; ++e) {
                qr[r][e] = ((act >> r) & 1u) ? __half2float(q[((size_t)(r0 + r) * H + h) * D + lane + 32 * e]) * scale : 0.f;
                acc[r][e] = 0.f;
            }
        }
        __half kc[EPL], vc[EPL];
        {
            const int t = warp;
if constexpr (PERM) {
                kv_load<EPL, true>(kc, kb + (size_t)t * D, lane, t < Tw); kv_load<EPL, true>(vc, vb + (size_t)t * D, lane, t < Tw);
} else {
#pragma unroll
            for (int e = 0; e < EPL; ++e) {
                kc[e] = t < Tw ? kb[(size_t)t * D + lane + 32 * e] : __float2half(0.f);
                vc[e] = t < Tw ? vb[(size_t)t * D + lane + 32 * e] : __float2half(0.f);
            }
}
        }
        for (int t = warp; t < Tw; t += ATT_WARPS) {
            const int tn = t + ATT_WARPS;
            __half kn[EPL], vn[EPL];
if constexpr (PERM) {
                kv_load<EPL, true>(kn, kb + (size_t)tn * D, lane, tn < Tw); kv_load<EPL, true>(vn, vb + (size_t)tn * D, lane, tn < Tw);
} else {
#pragma unroll
            for (int e = 0; e < EPL; ++e) {
                kn[e] = tn < Tw ? kb[(size_t)tn * D + lane + 32 * e] : __float2half(0.f);
                vn[e] = tn < Tw ? vb[(size_t)tn * D + lane + 32 * e] : __float2half(0.f);
            }
}
#pragma unroll
            for (int r = 0; r < PA_ROWS; ++r) {
                if (!((act >> r) & 1u) || t >= Tr[r]) continue;  // warp-uniform
                float s = 0.f;
#pragma unroll
                for (int e = 0; e < EPL; ++e) s += qr[r][e] * __half2float(kc[e]);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
                if (softcap > 0.f) s = softcap * tanhf(s / softcap);
                const float m_new = fmaxf(m[r], s);
                const float corr = __expf(m[r] - m_new);
                const float p = __expf(s - m_new);
                l[r] = l[r] * corr + p;
#pragma unroll
                for (int e = 0; e < EPL; ++e) acc[r][e] = acc[r][e] * corr + p * __half2float(vc[e]);
                m[r] = m_new;
            }
#pragma unroll
            for (int e = 0; e < EPL; ++e) { kc[e] = kn[e]; vc[e] = vn[e]; }
        }
#pragma unroll
        for (int r = 0; r < PA_ROWS; ++r) {
            if (!((act >> r) & 1u)) continue;  // block-uniform
            __syncthreads();  // the previous row's merge has read the buffers
            if (lane == 0) { s_m[warp] = m[r]; s_l[warp] = l[r]; }
#pragma unroll
            for (int e = 0; e < EPL; ++e) s_acc[warp][lane + 32 * e] = acc[r][e];
            __syncthreads();
            float gm = -INFINITY;
#pragma unroll
            for (int w = 0; w < ATT_WARPS; ++w) gm = fmaxf(gm, s_m[w]);
            float gl = 0.f;
#pragma unroll
            for (int w = 0; w < ATT_WARPS; ++w) gl += (s_l[w] > 0.f) ? s_l[w] * __expf(s_m[w] - gm) : 0.f;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float o = 0.f;
#pragma unroll
                for (int w = 0; w < ATT_WARPS; ++w)
                    if (s_l[w] > 0.f) o += s_acc[w][d] * __expf(s_m[w] - gm);
                out[((size_t)(r0 + r) * H + h) * D + d] = __float2half(o / gl);
            }
        }
        __syncthreads();
    }
}

template <int EPL>
__global__ void __launch_bounds__(32 * ATT_WARPS) prefill_attention_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out, int H, int KVH,
    int Tmax, float scale, int window, float softcap) {
    prefill_attention_body<EPL, false>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap);
}
template <int EPL>
__global__ void __launch_bounds__(32 * ATT_WARPS) prefill_attention_kv1_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out, int H, int KVH,
    int Tmax, float scale, int window, float softcap) {
    prefill_attention_body<EPL, true>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap);
}

// PA1 launcher: passes of more than 16 rows (prefill chunks) without a sliding window; false otherwise (the caller
// keeps launch_decode_attention_ext). Decode / verify passes (<= 16 rows) never reach it.
bool launch_prefill_attention(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                              const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                              int window, float softcap, cudaStream_t st) {
    if (M <= 16 || window > 0) return false;
    dim3 grid(H, M), block(32 * ATT_WARPS);
    switch (D) {
#define A(E) prefill_attention_kernel<E><<<grid, block, 0, st>>>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap); return true;
        case 32: A(1) case 64: A(2) case 96: A(3) case 128: A(4) case 160: A(5) case 192: A(6) case 256: A(8)
#undef A
        default: return false;
    }
}

bool launch_decode_attention_ext(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                 const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                 int window, float softcap, cudaStream_t st) {
    dim3 grid(H, M), block(32 * ATT_WARPS);
    switch (D) {  // M == 1: grouped scores (A1c); M > 1: A1's loop (U = 1)
#define A(E) if (M == 1) decode_attention_kernel<E, (E <= 4 ? 4 : 2)><<<grid, block, 0, st>>>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap); \
             else decode_attention_kernel<E, 1><<<grid, block, 0, st>>>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap); \
             return true;
        case 32: A(1) case 64: A(2) case 96: A(3) case 128: A(4) case 160: A(5) case 192: A(6) case 256: A(8)
#undef A
        default: return false;
    }
}

// O18b (results/step5/PREREG_O18B.md): the M <= R rows of ONE slot (a BPTS verification) in one block per head. Each
// warp loads a K / V row once and updates every row's own online-softmax state; per row the positions (t = w, w+8, ...
// < its T), the dot product + shuffle tree, the update and the warp merge are decode_attention_body's U = 1 path ->
// byte-identical outputs (native/test_o18b_ref.cu). Requires window == 0 (t0 = 0 for every row) and slot[r] == slot[0]
// (the caller guarantees it). Same signature and grid (H, M) as decode_attention_kernel; blocks with blockIdx.y > 0
// exit at once, so the trace differs from today's only by the kernel symbol.
// N5 G208 C.4 (kv8-rows, family B of the 7B's KV8V cache): Q8 = a KV8 / KV8V cache (K8: K is INT8 too), loaded and
// dequantised by decode_attention_body's own row helpers (kv8_raw_row / kv8_deq_row), so each row stays byte-identical to
// decode_attention_kv8's M > 1 path (native/test_kv8_rows_ref.cu).
template <int EPL, int R, bool Q8 = false, bool K8 = false>
__global__ void __launch_bounds__(32 * ATT_WARPS) decode_attention_rows_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out, int H, int KVH,
    int Tmax, float scale, int window, float softcap, const __half* __restrict__ ksc = nullptr,
    const __half* __restrict__ vsc = nullptr) {
    if (blockIdx.y > 0) return;
    constexpr int D = EPL * 32;
    const int M = (int)gridDim.y;
    const int h = blockIdx.x;
    const int kvh = h / (H / KVH);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int T[R], Tmx = 0;
#pragma unroll
    for (int r = 0; r < R; ++r) { T[r] = r < M ? (int)min((int64_t)Tmax, pos[r] + 1) : 0; Tmx = max(Tmx, T[r]); }
    const size_t base = ((size_t)slot[0] * KVH + kvh) * Tmax * D;
    float qr[R][EPL], acc[R][EPL], m[R], l[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        m[r] = -INFINITY; l[r] = 0.f;
#pragma unroll
        for (int e = 0; e < EPL; ++e) {
            qr[r][e] = r < M ? __half2float(q[(size_t)r * H * D + (size_t)h * D + lane + 32 * e]) * scale : 0.f;
            acc[r][e] = 0.f;
        }
    }
    const __half* kb = k + base;
    const __half* vb = v + base;
    const int8_t* kb8 = reinterpret_cast<const int8_t*>(k) + base;  // Q8: byte rows at the same element offsets
    const int8_t* vb8 = reinterpret_cast<const int8_t*>(v) + base;
    const size_t sbase = ((size_t)slot[0] * KVH + kvh) * Tmax;
    (void)kb8; (void)vb8; (void)sbase;
    // PF positions of this warp in flight (a register ring): one position ahead left the loop load-LATENCY bound
    // (~18x its byte floor at 576); only WHEN the loads are issued changes. Two positions (t, t + 8) per iteration and
    // every row's scores first: 2 R independent dot + shuffle chains, then the updates - per row in position order
    // (t before t + 8), with decode_attention_body's arithmetic.
    constexpr int PF = 4, U = 2;
    __half kc[PF][EPL], vc[PF][EPL];
    Kv8Raw<EPL> rq[PF];  // Q8: the ring of undecoded rows (converted when used, as decode_attention_body's KD1)
    (void)rq;
#pragma unroll
    for (int j = 0; j < PF; ++j) {
        const int t = warp + ATT_WARPS * j;
        if constexpr (Q8) {
            kv8_raw_row<EPL, K8>(rq[j], kb, kb8, vb8, ksc, vsc, sbase, t, lane, t < Tmx);
        } else {
#pragma unroll
            for (int e = 0; e < EPL; ++e) {
                kc[j][e] = t < Tmx ? kb[(size_t)t * D + lane + 32 * e] : __float2half(0.f);
                vc[j][e] = t < Tmx ? vb[(size_t)t * D + lane + 32 * e] : __float2half(0.f);
            }
        }
    }
    for (int t = warp; t < Tmx; t += ATT_WARPS * U) {
        __half kn[U][EPL], vn[U][EPL];
        Kv8Raw<EPL> rn[U];
        (void)rn;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int tn = t + ATT_WARPS * (PF + u);
            if constexpr (Q8) {
                kv8_raw_row<EPL, K8>(rn[u], kb, kb8, vb8, ksc, vsc, sbase, tn, lane, tn < Tmx);
            } else {
#pragma unroll
                for (int e = 0; e < EPL; ++e) {
                    kn[u][e] = tn < Tmx ? kb[(size_t)tn * D + lane + 32 * e] : __float2half(0.f);
                    vn[u][e] = tn < Tmx ? vb[(size_t)tn * D + lane + 32 * e] : __float2half(0.f);
                }
            }
        }
        if constexpr (Q8) {
#pragma unroll
            for (int u = 0; u < U; ++u) kv8_deq_row<EPL, K8>(rq[u], kc[u], vc[u]);
        }
        float sr[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float s = 0.f;
#pragma unroll
                for (int e = 0; e < EPL; ++e) s += qr[r][e] * __half2float(kc[u][e]);
                sr[u][r] = s;
            }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int r = 0; r < R; ++r) sr[u][r] += __shfl_xor_sync(0xffffffff, sr[u][r], o);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int tu = t + ATT_WARPS * u;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (tu >= T[r]) continue;  // warp-uniform
                float s = sr[u][r];
                if (softcap > 0.f) s = softcap * tanhf(s / softcap);
                const float m_new = fmaxf(m[r], s);
                const float corr = __expf(m[r] - m_new);  // exp(-inf) = 0 on the first step
                const float p = __expf(s - m_new);
                l[r] = l[r] * corr + p;
#pragma unroll
                for (int e = 0; e < EPL; ++e) acc[r][e] = acc[r][e] * corr + p * __half2float(vc[u][e]);
                m[r] = m_new;
            }
        }
        if constexpr (Q8) {
#pragma unroll
            for (int jj = 0; jj < PF - U; ++jj) rq[jj] = rq[jj + U];
#pragma unroll
            for (int u = 0; u < U; ++u) rq[PF - U + u] = rn[u];
        } else {
#pragma unroll
            for (int jj = 0; jj < PF - U; ++jj)
#pragma unroll
                for (int e = 0; e < EPL; ++e) { kc[jj][e] = kc[jj + U][e]; vc[jj][e] = vc[jj + U][e]; }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int e = 0; e < EPL; ++e) { kc[PF - U + u][e] = kn[u][e]; vc[PF - U + u][e] = vn[u][e]; }
        }
    }
    __shared__ float s_m[ATT_WARPS], s_l[ATT_WARPS];
    __shared__ float s_acc[ATT_WARPS][ATT_MAX_D];
#pragma unroll
    for (int r = 0; r < R; ++r) {  // per row: decode_attention_body's merge, rows one after another
        if (r >= M) break;
        __syncthreads();  // the previous row's merge has finished reading the shared buffers
        if (lane == 0) { s_m[warp] = m[r]; s_l[warp] = l[r]; }
#pragma unroll
        for (int e = 0; e < EPL; ++e) s_acc[warp][lane + 32 * e] = acc[r][e];
        __syncthreads();
        float gm = -INFINITY;
#pragma unroll
        for (int w = 0; w < ATT_WARPS; ++w) gm = fmaxf(gm, s_m[w]);
        float gl = 0.f;
#pragma unroll
        for (int w = 0; w < ATT_WARPS; ++w) gl += (s_l[w] > 0.f) ? s_l[w] * __expf(s_m[w] - gm) : 0.f;
        __half* o_r = out + (size_t)r * H * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float o = 0.f;
#pragma unroll
            for (int w = 0; w < ATT_WARPS; ++w)
                if (s_l[w] > 0.f) o += s_acc[w][d] * __expf(s_m[w] - gm);
            o_r[(size_t)h * D + d] = __float2half(o / gl);
        }
    }
}

// O18b launcher: M rows of one slot, window 0 -> decode_attention_rows_kernel; false (nothing launched) otherwise, so
// the caller falls back to launch_decode_attention.
bool launch_decode_attention_rows(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                  const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                  cudaStream_t st) {
    if (M < 1 || M > 4) return false;
    dim3 grid(H, M), block(32 * ATT_WARPS);
    switch (D) {
        case 64: decode_attention_rows_kernel<2, 4><<<grid, block, 0, st>>>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, 0, 0.f); return true;
        case 128: decode_attention_rows_kernel<4, 4><<<grid, block, 0, st>>>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, 0, 0.f); return true;
        default: return false;
    }
}

// kv8-rows (N5 G208 C.4): launch_decode_attention_rows on a KV8 cache (k8) or KV8V (k8 = false: fp16 K, INT8 V; the
// 7B's family B): M <= 4 rows of one slot, D 64 / 128; false (nothing launched) otherwise
bool launch_decode_attention_rows_kv8(const __half* q, const void* k, const void* v, const __half* ksc,
                                      const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out, int M,
                                      int H, int KVH, int Tmax, int D, float scale, bool k8, cudaStream_t st) {
    if (M < 1 || M > 4 || !vsc || (k8 && !ksc) || KVH < 1 || H % KVH) return false;
    const __half* kh = static_cast<const __half*>(k);
    const __half* vh = static_cast<const __half*>(v);
    dim3 grid(H, M), block(32 * ATT_WARPS);
#define R8(E, K8) decode_attention_rows_kernel<E, 4, true, K8><<<grid, block, 0, st>>>(q, kh, vh, slot, pos, out, H, KVH, Tmax, scale, 0, 0.f, ksc, vsc)
    switch (D) {
        case 64: if (k8) R8(2, true); else R8(2, false); return true;
        case 128: if (k8) R8(4, true); else R8(4, false); return true;
        default: return false;
    }
#undef R8
}

bool launch_decode_attention(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                             const int64_t* pos, __half* out,
                             int M, int H, int KVH, int Tmax, int D, float scale, cudaStream_t st) {
    return launch_decode_attention_ext(q, k, v, slot, pos, out, M, H, KVH, Tmax, D, scale, 0, 0.f, st);
}

// KV1 launchers: the same grids and arguments as launch_prefill_attention / launch_decode_attention_ext, for a cache
// written by launch_rope_kv_kv1 / launch_rope_kv_norm_kv1 (permuted rows). The native engine uses these when kv1_ is on.
bool launch_prefill_attention_kv1(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                  const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                  int window, float softcap, cudaStream_t st) {
    if (M <= 16 || window > 0) return false;
    dim3 grid(H, M), block(32 * ATT_WARPS);
    switch (D) {
#define A(E) prefill_attention_kv1_kernel<E><<<grid, block, 0, st>>>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap); return true;
        case 32: A(1) case 64: A(2) case 96: A(3) case 128: A(4) case 160: A(5) case 192: A(6) case 256: A(8)
#undef A
        default: return false;
    }
}

bool launch_decode_attention_kv1(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                 const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                 int window, float softcap, cudaStream_t st) {
    dim3 grid(H, M), block(32 * ATT_WARPS);
    switch (D) {
#define A(E) if (M == 1) decode_attention_kv1_kernel<E, (E <= 4 ? 4 : 2)><<<grid, block, 0, st>>>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap); \
             else decode_attention_kv1_kernel<E, 1><<<grid, block, 0, st>>>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap); \
             return true;
        case 32: A(1) case 64: A(2) case 96: A(3) case 128: A(4) case 160: A(5) case 192: A(6) case 256: A(8)
#undef A
        default: return false;
    }
}

// U06d-1 (results/step5/PREREG_U06D.md, opt-in CARTHAGE_ATT_QFUSE=1 in native/engine_forward.cu): single-row decode
// attention + the o_proj activation quantisation that follows it (quantize_warp_kernel, launch_quantize_per_token_rot)
// in ONE launch - a new symbol; decode_attention_kv1_kernel is untouched. The attention is decode_attention_body<EPL, U,
// true> exactly as decode_attention_kv1_kernel<EPL, U> runs it (out written as before). Block h writes out dims
// h D .. h D + D - 1 of its row = exactly chunks h D / 64 .. (h + 1) D / 64 - 1 of the [H D] activation (D % 64 == 0:
// no chunk straddles two blocks), so after the block barrier warp j < D / 64 quantises chunk h D / 64 + j of row qi
// with quantize_chunk_vals_x (the copy of quantize_chunk_vals: quantize_chunk_warp's code on the same two fp16 values
// per lane). The values are re-read from out with ld.global.cg (L2): the barrier orders the block's global writes, and
// .cg keeps the compiler from a non-coherent (.nc) load of data this kernel wrote. Byte-identical out / a / xs / asum
// vs attention + quantize_warp is TESTED (native/test_u06d_ref.cu). u06d.md item 1: saves the 1.8 us node + 0.27 us gap
// for ~0.4 us of tail, x 28 layers (~46 us / 0.6B token predicted).
template <int EPL, int U, bool ROT>
__global__ void __launch_bounds__(32 * ATT_WARPS) decode_attention_kv1_quant_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out,
    int32_t* __restrict__ a, float* __restrict__ xs, int32_t* __restrict__ asum, int H, int KVH, int Tmax, float scale,
    int window, float softcap) {
    decode_attention_body<EPL, U, true>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap);
    __syncthreads();  // this block's out dims are written and visible to the block
    constexpr int d = EPL * 32, cph = d / QCHUNK;  // chunks per head
    static_assert(d % QCHUNK == 0, "U06d-1: a head must own whole chunks");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, qi = blockIdx.y, K = H * d;
    if (warp < cph) {
        const int c = blockIdx.x * cph + warp;
        const __half2 h2 = __ldcg(reinterpret_cast<const __half2*>(out + (size_t)qi * K + c * QCHUNK) + lane);
        quantize_chunk_vals_x<ROT>(__low2float(h2), __high2float(h2), a, xs, asum, K, qi, c, lane);
    }
}

// U06d-1 launcher: launch_decode_attention_kv1's M == 1 kernel (U = 4 at D = 128) + the quantiser of out as
// launch_quantize_per_token_rot(out, a, xs, asum, 1, H * D, rot) writes it. Only M == 1 and D == 128 (the 0.6B / 1.5B /
// 3B dense decode shape); false = not launched, the caller runs the two-launch path.
bool launch_decode_attention_kv1_quant(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                       const int64_t* pos, __half* out, int32_t* a, float* xs, int32_t* asum, int M,
                                       int H, int KVH, int Tmax, int D, float scale, int window, float softcap, bool rot,
                                       cudaStream_t st) {
    if (M != 1 || D != 128) return false;
    dim3 grid(H, M), block(32 * ATT_WARPS);
    if (rot) {
        CS2_ONCE(decode_attention_kv1_quant_kernel<4, 4, true>);
        decode_attention_kv1_quant_kernel<4, 4, true><<<grid, block, 0, st>>>(q, k, v, slot, pos, out, a, xs, asum, H, KVH, Tmax, scale, window, softcap);
    } else {
        CS2_ONCE(decode_attention_kv1_quant_kernel<4, 4, false>);
        decode_attention_kv1_quant_kernel<4, 4, false><<<grid, block, 0, st>>>(q, k, v, slot, pos, out, a, xs, asum, H, KVH, Tmax, scale, window, softcap);
    }
    return true;
}

// AS1 (U06H in the historical tree, adopted 2026-10-25): long-context one-row decode attention + the o-proj quantiser
// with each head split over P blocks of 8 / P warps. A warp's positions depend only on its GLOBAL warp index
// w = part * (8 / P) + local warp (t = w, w + 8, ... in groups of U), so every warp's (m, l, acc) is exactly
// decode_attention_body's; the per-warp states go to scratch [H][8][2 + D] and the LAST block of the head (self-
// resetting ticket, fence + coherent loads) runs the original merge in warp order 0..7, writes out and quantises the
// head's chunks as decode_attention_kv1_quant_kernel does -> byte-identical out / a / xs / asum (native/test_as1_ref.cu).
// More blocks only: 16 heads x P on 14 SMs instead of 16 blocks. Measured kernel time x0.86-0.90 at T 1-4K.
// N5 G613: one body for any EPL = D / 32 with U = launch_decode_attention_kv1's one-row choice (EPL <= 4 ? 4 : 2), so
// each warp's walk is decode_attention_kv1_kernel<EPL, U>'s; QUANT = false (decode_attention_as1_kernel) stops after
// out, for the gated-attention layers whose gate sits between the attention and O's quantiser (byte-identical to
// launch_decode_attention_kv1 at M = 1: native/test_as1_ref.cu, head dims 64 / 128 / 256).
template <int EPL, int P, bool QUANT, bool ROT, int NW = ATT_WARPS>  // NW > 8 (tier 2) measured slower at 1-4K: not instantiated
__device__ __forceinline__ void decode_attention_as1_body(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out,
    int32_t* __restrict__ a, float* __restrict__ xs, int32_t* __restrict__ asum, int H, int KVH, int Tmax, float scale,
    float* __restrict__ scr, int* __restrict__ cnt) {
    constexpr int U = EPL <= 4 ? 4 : 2, D = EPL * 32, WPB = NW / P;
    const int h = blockIdx.x / P, part = blockIdx.x % P, qi = 0;
    const int kvh = h / (H / KVH);
    const int lane = threadIdx.x & 31, warp = part * WPB + (threadIdx.x >> 5);  // the GLOBAL warp index (0 .. NW - 1)
    const int T = (int)min((int64_t)Tmax, pos[qi] + 1);
    const int t0 = 0;
    const size_t base = ((size_t)slot[qi] * KVH + kvh) * Tmax * D;
    float qr[EPL], acc[EPL];
#pragma unroll
    for (int e = 0; e < EPL; ++e) {
        qr[e] = __half2float(q[(size_t)h * D + lane + 32 * e]) * scale;
        acc[e] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    const __half* kb = k + base;
    const __half* vb = v + base;
    // decode_attention_body's U > 1 path with KV1 loads, verbatim but for the warp index (no window / softcap)
    __half kc[U][EPL], vc[U][EPL];
#pragma unroll
    for (int j = 0; j < U; ++j) {
        const int t = t0 + warp + NW * j;
        kv_load<EPL, true>(kc[j], kb + (size_t)t * D, lane, t < T);
        kv_load<EPL, true>(vc[j], vb + (size_t)t * D, lane, t < T);
    }
    for (int t = t0 + warp; t < T; t += NW * U) {
        __half kn[U][EPL], vn[U][EPL];
#pragma unroll
        for (int j = 0; j < U; ++j) {
            const int tn = t + NW * (U + j);
            kv_load<EPL, true>(kn[j], kb + (size_t)tn * D, lane, tn < T);
            kv_load<EPL, true>(vn[j], vb + (size_t)tn * D, lane, tn < T);
        }
        float sj[U];
#pragma unroll
        for (int j = 0; j < U; ++j) {
            float s = 0.f;
#pragma unroll
            for (int e = 0; e < EPL; ++e) s += qr[e] * __half2float(kc[j][e]);
            sj[j] = s;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int j = 0; j < U; ++j) sj[j] += __shfl_xor_sync(0xffffffff, sj[j], o);
#pragma unroll
        for (int j = 0; j < U; ++j) {
            if (t + NW * j >= T) break;  // warp-uniform
            const float s = sj[j];
            const float m_new = fmaxf(m, s);
            const float corr = __expf(m - m_new);
            const float p = __expf(s - m_new);
            l = l * corr + p;
#pragma unroll
            for (int e = 0; e < EPL; ++e) acc[e] = acc[e] * corr + p * __half2float(vc[j][e]);
            m = m_new;
        }
#pragma unroll
        for (int j = 0; j < U; ++j)
#pragma unroll
            for (int e = 0; e < EPL; ++e) { kc[j][e] = kn[j][e]; vc[j][e] = vn[j][e]; }
    }
    float* sw = scr + ((size_t)h * NW + warp) * (2 + D);
    if (lane == 0) { sw[0] = m; sw[1] = l; }
#pragma unroll
    for (int e = 0; e < EPL; ++e) sw[2 + lane + 32 * e] = acc[e];
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const bool last = atomicAdd(&cnt[h], 1) == P - 1;
        if (last) atomicExch(&cnt[h], 0);
        s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();  // acquire: the other parts' scratch is read after the ticket
    const float* sh = scr + (size_t)h * NW * (2 + D);
    float gm = -INFINITY;
#pragma unroll
    for (int w = 0; w < NW; ++w) gm = fmaxf(gm, __ldcg(sh + w * (2 + D)));
    float gl = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        const float lw = __ldcg(sh + w * (2 + D) + 1);
        gl += (lw > 0.f) ? lw * __expf(__ldcg(sh + w * (2 + D)) - gm) : 0.f;
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w)
            if (__ldcg(sh + w * (2 + D) + 1) > 0.f) o += __ldcg(sh + w * (2 + D) + 2 + d) * __expf(__ldcg(sh + w * (2 + D)) - gm);
        out[(size_t)h * D + d] = __float2half(o / gl);
    }
    if constexpr (QUANT) {
        __syncthreads();  // this block's out dims are written and visible to the block
        constexpr int cph = D / QCHUNK;
        const int wl = threadIdx.x >> 5, K = H * D;
        if (wl < cph) {
            const int c = h * cph + wl;
            const __half2 h2 = __ldcg(reinterpret_cast<const __half2*>(out + c * QCHUNK) + lane);
            quantize_chunk_vals_x<ROT>(__low2float(h2), __high2float(h2), a, xs, asum, K, qi, c, lane);
        }
    } else {
        (void)a; (void)xs; (void)asum;
    }
}

template <int P, bool ROT, int NW = ATT_WARPS>  // the shipped symbol (launch plans and captures name <P, ROT, NW>)
__global__ void __launch_bounds__(32 * (NW / P)) decode_attention_as1_quant_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out,
    int32_t* __restrict__ a, float* __restrict__ xs, int32_t* __restrict__ asum, int H, int KVH, int Tmax, float scale,
    float* __restrict__ scr, int* __restrict__ cnt) {
    decode_attention_as1_body<4, P, true, ROT, NW>(q, k, v, slot, pos, out, a, xs, asum, H, KVH, Tmax, scale, scr, cnt);
}

template <int EPL, int P>
__global__ void __launch_bounds__(32 * (ATT_WARPS / P)) decode_attention_as1_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out, int H, int KVH,
    int Tmax, float scale, float* __restrict__ scr, int* __restrict__ cnt) {
    decode_attention_as1_body<EPL, P, false, false>(q, k, v, slot, pos, out, nullptr, nullptr, nullptr, H, KVH, Tmax,
                                                    scale, scr, cnt);
}

int as1_scratch_floats(int H, int D) { return H * ATT_WARPS * (2 + D); }

// false = not launched (the caller keeps decode_attention_kv1_quant): M == 1, D == 128, no window / softcap.
bool launch_decode_attention_as1_quant(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                       const int64_t* pos, __half* out, int32_t* a, float* xs, int32_t* asum, int M,
                                       int H, int KVH, int Tmax, int D, float scale, int window, float softcap,
                                       bool rot, int parts, float* scr, int* cnt, cudaStream_t st) {
    if (M != 1 || D != 128 || window > 0 || softcap > 0.f || !scr || !cnt) return false;
    if (parts == 2) {
        if (rot) decode_attention_as1_quant_kernel<2, true><<<H * 2, 32 * (ATT_WARPS / 2), 0, st>>>(q, k, v, slot, pos, out, a, xs, asum, H, KVH, Tmax, scale, scr, cnt);
        else decode_attention_as1_quant_kernel<2, false><<<H * 2, 32 * (ATT_WARPS / 2), 0, st>>>(q, k, v, slot, pos, out, a, xs, asum, H, KVH, Tmax, scale, scr, cnt);
    } else if (parts == 4) {
        if (rot) decode_attention_as1_quant_kernel<4, true><<<H * 4, 32 * (ATT_WARPS / 4), 0, st>>>(q, k, v, slot, pos, out, a, xs, asum, H, KVH, Tmax, scale, scr, cnt);
        else decode_attention_as1_quant_kernel<4, false><<<H * 4, 32 * (ATT_WARPS / 4), 0, st>>>(q, k, v, slot, pos, out, a, xs, asum, H, KVH, Tmax, scale, scr, cnt);
    } else {
        return false;
    }
    return true;
}

// N5 G613: AS1 without the quantiser (the gated-attention layers), byte-identical to launch_decode_attention_kv1 at
// M == 1; false = not launched (the caller keeps launch_decode_attention_kv1): M == 1, D in {64, 128, 256}, no window /
// softcap, scratch of as1_scratch_floats(H, D) floats and H tickets, parts in {2, 4}.
bool launch_decode_attention_as1(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                 const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                 int window, float softcap, int parts, float* scr, int* cnt, cudaStream_t st) {
    if (M != 1 || window > 0 || softcap > 0.f || !scr || !cnt || (parts != 2 && parts != 4)) return false;
#define A1(E, P) decode_attention_as1_kernel<E, P><<<H * P, 32 * (ATT_WARPS / P), 0, st>>>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, scr, cnt)
#define A(E) if (parts == 2) A1(E, 2); else A1(E, 4); return true;
    switch (D) {
        case 64: A(2) case 128: A(4) case 256: A(8)
        default: return false;
    }
#undef A
#undef A1
}

// KV8 decode attention: decode_attention_kv1_kernel / decode_attention_kv1_quant_kernel on an INT8 cache (kv8_load).
template <int EPL, int U, bool K8>
__global__ void __launch_bounds__(32 * ATT_WARPS) decode_attention_kv8_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out, int H, int KVH,
    int Tmax, float scale, int window, float softcap, const __half* __restrict__ ksc, const __half* __restrict__ vsc) {
    decode_attention_body<EPL, U, true, true, K8>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap, ksc, vsc);
}
template <int EPL, int U, bool ROT, bool K8>
__global__ void __launch_bounds__(32 * ATT_WARPS) decode_attention_kv8_quant_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out,
    int32_t* __restrict__ a, float* __restrict__ xs, int32_t* __restrict__ asum, int H, int KVH, int Tmax, float scale,
    int window, float softcap, const __half* __restrict__ ksc, const __half* __restrict__ vsc) {
    decode_attention_body<EPL, U, true, true, K8>(q, k, v, slot, pos, out, H, KVH, Tmax, scale, window, softcap, ksc, vsc);
    __syncthreads();
    constexpr int d = EPL * 32, cph = d / QCHUNK;
    static_assert(d % QCHUNK == 0, "a head must own whole chunks");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, qi = blockIdx.y, K = H * d;
    if (warp < cph) {
        const int c = blockIdx.x * cph + warp;
        const __half2 h2 = __ldcg(reinterpret_cast<const __half2*>(out + (size_t)qi * K + c * QCHUNK) + lane);
        quantize_chunk_vals_x<ROT>(__low2float(h2), __high2float(h2), a, xs, asum, K, qi, c, lane);
    }
}

bool launch_decode_attention_kv8(const __half* q, const void* k, const void* v, const __half* ksc, const __half* vsc,
                                 const int64_t* slot, const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax,
                                 int D, float scale, int window, float softcap, bool k8, cudaStream_t st) {
    const __half* kh = static_cast<const __half*>(k);
    const __half* vh = static_cast<const __half*>(v);
    dim3 grid(H, M), block(32 * ATT_WARPS);
    switch (D) {
#define A2(E, K8) if (M == 1) decode_attention_kv8_kernel<E, (E <= 4 ? 4 : 2), K8><<<grid, block, 0, st>>>(q, kh, vh, slot, pos, out, H, KVH, Tmax, scale, window, softcap, ksc, vsc); \
                  else decode_attention_kv8_kernel<E, 1, K8><<<grid, block, 0, st>>>(q, kh, vh, slot, pos, out, H, KVH, Tmax, scale, window, softcap, ksc, vsc);
#define A(E) if (k8) { A2(E, true) } else { A2(E, false) } return true;
        case 64: A(2) case 128: A(4)
#undef A
#undef A2
        default: return false;
    }
}

bool launch_decode_attention_kv8_quant(const __half* q, const void* k, const void* v, const __half* ksc,
                                       const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out,
                                       int32_t* a, float* xs, int32_t* asum, int M, int H, int KVH, int Tmax, int D,
                                       float scale, int window, float softcap, bool rot, bool k8, cudaStream_t st) {
    if (M != 1 || D != 128) return false;
    const __half* kh = static_cast<const __half*>(k);
    const __half* vh = static_cast<const __half*>(v);
    dim3 grid(H, M), block(32 * ATT_WARPS);
#define Q(R, K8) decode_attention_kv8_quant_kernel<4, 4, R, K8><<<grid, block, 0, st>>>(q, kh, vh, slot, pos, out, a, xs, asum, H, KVH, Tmax, scale, window, softcap, ksc, vsc)
    if (rot) { if (k8) Q(true, true); else Q(true, false); }
    else { if (k8) Q(false, true); else Q(false, false); }
#undef Q
    return true;
}

// O19 (results/step5/PREREG_O19.md): LONG-context single-row decode attention for the dense engine's KV1 cache - blocks
// (kv head, 64-position part) of 4 warps serve the G query heads of their kv head (each K / V row read once), a merge
// kernel combines the parts. NOT byte-identical to decode_attention_kv1 (summation order; ~1e-5): opt-in, used only at
// positions >= the engine's long_min_pos_ (1,024 by default) where it wins (3B x1.25 at 1k, x1.40 at 1.9k in a 28-launch graph). Grid sized from Tmax
// (parts past the position exit), so it is graph-capturable.
#define O19_CH 64
#define O19_W 4

template <int EPL, int G>
__global__ void __launch_bounds__(32 * O19_W) o19_part_kernel(const __half* __restrict__ q, const __half* __restrict__ k,
    const __half* __restrict__ v, const int64_t* __restrict__ slot, const int64_t* __restrict__ pos,
    float* __restrict__ part, int KVH, int Tmax, float scale) {
    constexpr int D = EPL * 32;
    const int kvh = blockIdx.x, pi = blockIdx.y, P = gridDim.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int T = (int)min((int64_t)Tmax, pos[0] + 1);
    const int t0 = pi * O19_CH;
    float* pb = part + ((size_t)kvh * G * P + pi) * (D + 2);  // head g at + g * P * (D + 2)
    if (t0 >= T) {  // empty part
        if (threadIdx.x < G) { float* pm = pb + (size_t)threadIdx.x * P * (D + 2); pm[0] = -INFINITY; pm[1] = 0.f; }
        return;
    }
    const __half* kb = k + ((size_t)slot[0] * KVH + kvh) * Tmax * D;
    const __half* vb = v + ((size_t)slot[0] * KVH + kvh) * Tmax * D;
    float qr[G][EPL], acc[G][EPL], m[G], l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
        for (int e = 0; e < EPL; ++e) {  // the KV1 row stores dim d at (d % 32) * EPL + d / 32: lane's values = dims lane + 32 e
            qr[g][e] = __half2float(q[(size_t)(kvh * G + g) * D + lane + 32 * e]) * scale;
            acc[g][e] = 0.f;
        }
    }
    const int t_end = min(T, t0 + O19_CH);
    __half kc[EPL], vc[EPL];
    int t = t0 + warp;
    kv_load<EPL, true>(kc, kb + (size_t)t * D, lane, t < t_end); kv_load<EPL, true>(vc, vb + (size_t)t * D, lane, t < t_end);
    for (; t < t_end; t += O19_W) {
        const int tn = t + O19_W;
        __half kn[EPL], vn[EPL];
        kv_load<EPL, true>(kn, kb + (size_t)tn * D, lane, tn < t_end); kv_load<EPL, true>(vn, vb + (size_t)tn * D, lane, tn < t_end);
        float s[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < EPL; ++e) a += qr[g][e] * __half2float(kc[e]);
            s[g] = a;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int g = 0; g < G; ++g) s[g] += __shfl_xor_sync(0xffffffff, s[g], o);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float mn = fmaxf(m[g], s[g]), c = __expf(m[g] - mn), p = __expf(s[g] - mn);
            l[g] = l[g] * c + p;
#pragma unroll
            for (int e = 0; e < EPL; ++e) acc[g][e] = acc[g][e] * c + p * __half2float(vc[e]);
            m[g] = mn;
        }
#pragma unroll
        for (int e = 0; e < EPL; ++e) { kc[e] = kn[e]; vc[e] = vn[e]; }
    }
    __shared__ float s_m[O19_W][G], s_l[O19_W][G], s_acc[O19_W][G][D];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) { s_m[warp][g] = m[g]; s_l[warp][g] = l[g]; }
#pragma unroll
        for (int e = 0; e < EPL; ++e) s_acc[warp][g][lane + 32 * e] = acc[g][e];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < G * D; i += blockDim.x) {
        const int g = i / D, d = i % D;
        float gm = -INFINITY;
#pragma unroll
        for (int w = 0; w < O19_W; ++w) gm = fmaxf(gm, s_m[w][g]);
        float gl = 0.f, o = 0.f;
#pragma unroll
        for (int w = 0; w < O19_W; ++w)
            if (s_l[w][g] > 0.f) { const float f = __expf(s_m[w][g] - gm); gl += s_l[w][g] * f; o += s_acc[w][g][d] * f; }
        float* pm = pb + (size_t)g * P * (D + 2);
        pm[2 + d] = o;
        if (d == 0) { pm[0] = gm; pm[1] = gl; }
    }
}

__global__ void o19_merge_kernel(const float* __restrict__ part, __half* __restrict__ out, int D, int P,
                                 const int64_t* __restrict__ pos) {
    const int h = blockIdx.x;
    const int Pu = min(P, (int)((pos[0] + 1 + O19_CH - 1) / O19_CH));  // only the used parts
    const float* ph = part + (size_t)h * P * (D + 2);
    float gm = -INFINITY;
    for (int p = 0; p < Pu; ++p) if (ph[(size_t)p * (D + 2) + 1] > 0.f) gm = fmaxf(gm, ph[(size_t)p * (D + 2)]);
    float gl = 0.f;
    for (int p = 0; p < Pu; ++p) { const float lp = ph[(size_t)p * (D + 2) + 1]; if (lp > 0.f) gl += lp * __expf(ph[(size_t)p * (D + 2)] - gm); }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.f;
        for (int p = 0; p < Pu; ++p) { const float* pp = ph + (size_t)p * (D + 2); if (pp[1] > 0.f) o += pp[2 + d] * __expf(pp[0] - gm); }
        out[(size_t)h * D + d] = __float2half(o / gl);
    }
}


template <int EPL, int G>
static void o19_run(const __half* q, const __half* k, const __half* v, const int64_t* slot, const int64_t* pos, float* part,
                    __half* out, int H, int KVH, int Tmax, float scale, cudaStream_t st) {
    const int P = (Tmax + O19_CH - 1) / O19_CH;
    o19_part_kernel<EPL, G><<<dim3(KVH, P), 32 * O19_W, 0, st>>>(q, k, v, slot, pos, part, KVH, Tmax, scale);
    o19_merge_kernel<<<H, 128, 0, st>>>(part, out, EPL * 32, P, pos);
}
int o19_part_floats(int H, int Tmax, int D) { return H * ((Tmax + O19_CH - 1) / O19_CH) * (D + 2); }
bool launch_decode_attention_split_kv1(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                       const int64_t* pos, float* part, __half* out, int M, int H, int KVH, int Tmax,
                                       int D, float scale, int window, float softcap, cudaStream_t st) {
    // probe 2026-10-16: x1.05-1.08 at 3k for G = 6 / 8 (1.5B / 3B); x0.98 at G = 2 (0.6B: 8 kv heads already fill the GPU)
    if (M != 1 || window > 0 || softcap > 0.f || D != 128 || H % KVH || H / KVH < 4) return false;
    switch (H / KVH) {
        case 1: o19_run<4, 1>(q, k, v, slot, pos, part, out, H, KVH, Tmax, scale, st); return true;
        case 2: o19_run<4, 2>(q, k, v, slot, pos, part, out, H, KVH, Tmax, scale, st); return true;
        case 3: o19_run<4, 3>(q, k, v, slot, pos, part, out, H, KVH, Tmax, scale, st); return true;
        case 4: o19_run<4, 4>(q, k, v, slot, pos, part, out, H, KVH, Tmax, scale, st); return true;
        case 6: o19_run<4, 6>(q, k, v, slot, pos, part, out, H, KVH, Tmax, scale, st); return true;
        case 7: o19_run<4, 7>(q, k, v, slot, pos, part, out, H, KVH, Tmax, scale, st); return true;
        case 8: o19_run<4, 8>(q, k, v, slot, pos, part, out, H, KVH, Tmax, scale, st); return true;
        default: return false;
    }
}

// X5 VATT (research/x5, opt-in CARTHAGE_X5_VATT=1): verify / multi-row decode attention over the KV1 fp16 cache with
// the grid spread over (KV head, warp stream w, chunk of (row, head) pairs) instead of one block per (head, row).
// decode_attention_kv1_kernel<EPL, 1> (the M > 1 path) gives warp w of block (h, row) the positions t = w, w + 8, ...
// in ascending order and then merges the 8 warps in order. Here one warp runs exactly that stream for a (row, head)
// pair - the same loads, dot product, shuffle tree, softcap and online-softmax update - and writes its (m, l, acc)
// partial; verify_attention_merge_kernel then runs the reference merge. Same arithmetic in the same order ->
// byte-identical to decode_attention_kv1_kernel<EPL, 1>. Rows of one sequence read the same K / V lines, so the warps
// of a block (pairs sharing a KV head and a stream) and neighbouring blocks share them through L1 / L2 instead of
// every (head, row) block streaming the whole prefix from DRAM. Rows of different sequences are still correct (each
// pair reads its own slot). No sliding window (the launcher refuses window > 0).
#define VATT_PPW 2  // (row, head) pairs per warp
template <int EPL>
__global__ void __launch_bounds__(32 * ATT_WARPS) verify_attention_kv1_part_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, float* __restrict__ part, int M, int H, int KVH,
    int Tmax, float scale, float softcap) {
    constexpr int D = EPL * 32;
    const int kvh = blockIdx.x, w = blockIdx.y, G = H / KVH;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int P = M * G;
    float qr[VATT_PPW][EPL], acc[VATT_PPW][EPL], m[VATT_PPW], l[VATT_PPW];
    int T[VATT_PPW], Tw = 0;
    size_t base[VATT_PPW];
#pragma unroll
    for (int i = 0; i < VATT_PPW; ++i) {
        const int p = blockIdx.z * ATT_WARPS * VATT_PPW + warp + ATT_WARPS * i;
        const int r = p / G, h = kvh * G + p % G;
        const bool ok = p < P;
        T[i] = ok ? (int)min((int64_t)Tmax, pos[r] + 1) : 0;
        Tw = max(Tw, T[i]);
        base[i] = ok ? ((size_t)slot[r] * KVH + kvh) * Tmax * D : 0;
        m[i] = -INFINITY; l[i] = 0.f;
#pragma unroll
        for (int e = 0; e < EPL; ++e) {
            qr[i][e] = ok ? __half2float(q[((size_t)r * H + h) * D + lane + 32 * e]) * scale : 0.f;
            acc[i][e] = 0.f;
        }
    }
    for (int t = w; t < Tw; t += ATT_WARPS) {
#pragma unroll
        for (int i = 0; i < VATT_PPW; ++i) {
            if (t >= T[i]) continue;  // warp-uniform
            __half kc[EPL], vc[EPL];
            kv_load<EPL, true>(kc, k + base[i] + (size_t)t * D, lane, true);
            kv_load<EPL, true>(vc, v + base[i] + (size_t)t * D, lane, true);
            float s = 0.f;
#pragma unroll
            for (int e = 0; e < EPL; ++e) s += qr[i][e] * __half2float(kc[e]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
            if (softcap > 0.f) s = softcap * tanhf(s / softcap);
            const float m_new = fmaxf(m[i], s);
            const float corr = __expf(m[i] - m_new);
            const float pr = __expf(s - m_new);
            l[i] = l[i] * corr + pr;
#pragma unroll
            for (int e = 0; e < EPL; ++e) acc[i][e] = acc[i][e] * corr + pr * __half2float(vc[e]);
            m[i] = m_new;
        }
    }
#pragma unroll
    for (int i = 0; i < VATT_PPW; ++i) {
        const int p = blockIdx.z * ATT_WARPS * VATT_PPW + warp + ATT_WARPS * i;
        if (p >= P) continue;
        const int r = p / G, h = kvh * G + p % G;
        float* o = part + (((size_t)r * H + h) * ATT_WARPS + w) * (D + 2);
        if (lane == 0) { o[0] = m[i]; o[1] = l[i]; }
#pragma unroll
        for (int e = 0; e < EPL; ++e) o[2 + lane + 32 * e] = acc[i][e];
    }
}

// the merge of decode_attention_body (8 warp partials in order) for block (h, row)
__global__ void __launch_bounds__(32 * ATT_WARPS) verify_attention_merge_kernel(const float* __restrict__ part,
                                                                               __half* __restrict__ out, int H, int D) {
    const int h = blockIdx.x, r = blockIdx.y;
    const float* pp = part + ((size_t)r * H + h) * ATT_WARPS * (D + 2);
    float gm = -INFINITY;
#pragma unroll
    for (int w = 0; w < ATT_WARPS; ++w) gm = fmaxf(gm, pp[w * (D + 2)]);
    float gl = 0.f;
#pragma unroll
    for (int w = 0; w < ATT_WARPS; ++w) {
        const float sl = pp[w * (D + 2) + 1];
        gl += (sl > 0.f) ? sl * __expf(pp[w * (D + 2)] - gm) : 0.f;
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.f;
#pragma unroll
        for (int w = 0; w < ATT_WARPS; ++w)
            if (pp[w * (D + 2) + 1] > 0.f) o += pp[w * (D + 2) + 2 + d] * __expf(pp[w * (D + 2)] - gm);
        out[((size_t)r * H + h) * D + d] = __float2half(o / gl);
    }
}

int verify_attention_part_floats(int H, int D) { return 16 * H * ATT_WARPS * (D + 2); }

bool launch_verify_attention_kv1(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                 const int64_t* pos, float* part, __half* out, int M, int H, int KVH, int Tmax, int D,
                                 float scale, int window, float softcap, cudaStream_t st) {
    if (M < 2 || M > 16 || window > 0 || H % KVH || !part) return false;
    const int P = M * (H / KVH), chunks = (P + ATT_WARPS * VATT_PPW - 1) / (ATT_WARPS * VATT_PPW);
    dim3 grid(KVH, ATT_WARPS, chunks), block(32 * ATT_WARPS), mgrid(H, M);
    switch (D) {
#define A(E) verify_attention_kv1_part_kernel<E><<<grid, block, 0, st>>>(q, k, v, slot, pos, part, M, H, KVH, Tmax, scale, softcap); \
             verify_attention_merge_kernel<<<mgrid, block, 0, st>>>(part, out, H, D); return true;
        case 32: A(1) case 64: A(2) case 96: A(3) case 128: A(4) case 160: A(5) case 192: A(6) case 256: A(8)
#undef A
        default: return false;
    }
}

// N35 P7 (qwen3_5_moe, attn.gate): the attention output times sigmoid of its gate row, elementwise and in place:
// att [n] fp16 (rows x heads x head_dim), g [n] fp16 (the q_gate projection of the same layer input).
//   out = half(float(att) * (1 / (1 + expf(-float(g)))))
// The sigmoid and the product are fp32 with a full-precision expf (silu_mul_kernel's), one rounding to fp16 at the
// end; __fmul_rn keeps the product a single multiply in every build (the extension and the native binary agree).
__global__ void attn_gate_kernel(__half* att, const __half* g, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float s = 1.0f / (1.0f + expf(-__half2float(g[i])));
        att[i] = __float2half(__fmul_rn(__half2float(att[i]), s));
    }
}

void launch_attn_gate(__half* att, const __half* g, size_t n, cudaStream_t st) {
    attn_gate_kernel<<<(unsigned)((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, st>>>(att, g, n);
}
