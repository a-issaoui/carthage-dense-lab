// KV8 scale groups (kernels/carthage_kv8.cu writes them, every KV8 reader uses them): one fp16 scale per KV8_GROUP
// consecutive STORED elements of a cache row (the KV1-permuted order), so a row of D values has D / KV8_GROUP scales,
// scale (row r, stored index j) at [r * (D / KV8_GROUP) + j / KV8_GROUP]. 32 = one lane-group of the writer and one
// 32-byte slice of every reader's row access (DT1 score quarter, DT1 V group, decode lane, PA2 tile word).
#pragma once
constexpr int KV8_GROUP = 32;
// DT1R (carthage_decode_tiled.cu): the most decode rows one multi-row DT1 launch serves (scratch / tickets per row)
constexpr int DT1R_MAX_ROWS = 16;

#ifdef __CUDACC__  // engine_internal.h includes this header from host-only translation units too
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <string.h>

#include <type_traits>

// The KV8 writer's row helpers, shared by kernels/carthage_kv8.cu and the fused q/k/v + cache-writer GEMV
// (kernels/carthage_qlinear.cu, TRW1).
namespace {

__device__ __forceinline__ int kv1_col(int d, int D) { return (d & 31) * (D >> 5) + (d >> 5); }
// the inverse: stored index j of a KV1 row holds natural dim kv1_dim(j) (DT1, PA2's tile staging, the draft variants)
__device__ __forceinline__ int kv1_dim(int j, int D) { return (j % (D >> 5)) * 32 + j / (D >> 5); }

// The KV1 / KV8 row loaders of every reader (decode_attention_body, the O18b rows kernel, the 7B's draft attention;
// N5 G208 C.2: one implementation, moved here from kernels/carthage_attention.cu).
// KV1 (2026-10-15): with PERM the cache row stores dim d at (d % 32) * EPL + d / 32 (written by the rope_kv*_kv1
// kernels), so lane l's EPL values (dims l, l + 32, ...) are contiguous and arrive in one vector load. Same values in the
// same registers, same arithmetic and order -> byte-identical outputs; only the load instructions change.
template <int EPL, bool PERM>
__device__ __forceinline__ void kv_load(__half (&o)[EPL], const __half* __restrict__ row, int lane, bool ok) {
    if constexpr (EPL == 2 || EPL == 4 || EPL == 8) {
        using V = typename std::conditional<EPL == 2, unsigned, typename std::conditional<EPL == 4, uint2, uint4>::type>::type;
        V x;
        if (ok) x = reinterpret_cast<const V*>(row)[lane];
        else memset(&x, 0, sizeof x);
        memcpy(o, &x, sizeof x);
    } else {
#pragma unroll
        for (int e = 0; e < EPL; ++e) o[e] = ok ? row[lane * EPL + e] : __float2half(0.f);
    }
}

// KV8 (kernels/carthage_kv8.cu): an INT8 cache stores the KV1-permuted row as int8 codes with one fp16 scale per
// KV8_GROUP stored elements; lane l's EPL codes are contiguous and inside one group (l EPL / KV8_GROUP). Dequantised to fp16 here, so every kernel body keeps
// its fp16 arithmetic. Tier 2 (quantised cache), opt-in CARTHAGE_KV8=1.
template <int EPL>
__device__ __forceinline__ void kv8_load(__half (&o)[EPL], const int8_t* __restrict__ row, __half sc, int lane, bool ok) {
    int8_t c[EPL];
    if constexpr (EPL == 4) {
        const uint32_t x = ok ? reinterpret_cast<const uint32_t*>(row)[lane] : 0u;
        memcpy(c, &x, 4);
    } else if constexpr (EPL == 2) {
        const uint16_t x = ok ? reinterpret_cast<const uint16_t*>(row)[lane] : (uint16_t)0;
        memcpy(c, &x, 2);
    } else {
#pragma unroll
        for (int e = 0; e < EPL; ++e) c[e] = ok ? row[lane * EPL + e] : (int8_t)0;
    }
    const float s = __half2float(sc);
#pragma unroll
    for (int e = 0; e < EPL; ++e) o[e] = __float2half((float)c[e] * s);
}

// KD1 (2026-10-26): kv8_load in two halves for the per-row decode kernel's prefetch. kv8_load converts right after its
// load, so the warp waited on the next position's row at once and the one-iteration-ahead prefetch (FP16 path) was lost
// (KV8V, context 128: 14.2 us vs 8.8 us FP16). kv8_raw only loads (codes in one register, EPL <= 4); kv8_deq runs
// kv8_load's conversion, same bytes and expression, when the row is used.
template <int EPL>
__device__ __forceinline__ uint32_t kv8_raw(const int8_t* __restrict__ row, int lane, bool ok) {
    static_assert(EPL == 2 || EPL == 4, "one register of codes per lane");
    if constexpr (EPL == 4) return ok ? reinterpret_cast<const uint32_t*>(row)[lane] : 0u;
    else return ok ? (uint32_t)reinterpret_cast<const uint16_t*>(row)[lane] : 0u;
}
// kv8_deq computes kv8_load's fp16(float(c) * s) in packed half arithmetic. Exact equality: |c| <= 127 and s is fp16,
// so float(c) * s has at most 7 + 11 significant bits and is exact in fp32; fp16(that) is then the single
// round-to-nearest-even of the exact product, which is what __hmul2 returns. The codes become halves without a
// conversion: byte b = c + 128 (x ^ 0x80) under the exponent byte 0x64 is the half 1024 + b, and 1024 + b - 1152 = c
// exactly (integers below 2048 are exact in fp16).
template <int EPL>
__device__ __forceinline__ void kv8_deq(__half (&o)[EPL], uint32_t x, __half sc) {
    const uint32_t u = x ^ 0x80808080u;
    const __half2 s2 = __half2half2(sc), bias = __float2half2_rn(1152.f);
    uint32_t w[2] = {__byte_perm(u, 0x64646464u, 0x4140), __byte_perm(u, 0x64646464u, 0x4342)};  // bytes 0,1 | 2,3
#pragma unroll
    for (int i = 0; i < EPL / 2; ++i) {
        __half2 h;
        memcpy(&h, &w[i], 4);
        h = __hmul2(__hsub2(h, bias), s2);
        o[2 * i] = __low2half(h);
        o[2 * i + 1] = __high2half(h);
    }
}
template <int EPL>
struct Kv8Raw {  // one position's row for one lane, loaded but not converted
    uint32_t kw, vw;
    __half ks, vs, kh[EPL];  // kh: the fp16 K values of a KV8V cache
};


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

// one position's KV8 / KV8V row for one lane (KD1): the loads only (kv8_raw / kv_load), and kv8_deq's conversion when
// the row is used - shared by decode_attention_body and the O18b rows kernel (kv8-rows, N5 G208 C.4), so both read and
// dequantise every row identically. kb / kb8 / vb8: the (slot, kv head) row base; sbase: its first scale row.
template <int EPL, bool K8>
__device__ __forceinline__ void kv8_raw_row(Kv8Raw<EPL>& r, const __half* __restrict__ kb, const int8_t* __restrict__ kb8,
                                            const int8_t* __restrict__ vb8, const __half* __restrict__ ksc,
                                            const __half* __restrict__ vsc, size_t sbase, int t, int lane, bool ok) {
    constexpr int D = EPL * 32;
    const int tt = ok ? t : 0;
    const size_t si = (sbase + tt) * (D / KV8_GROUP) + lane * EPL / KV8_GROUP;
    if constexpr (K8) {
        r.kw = kv8_raw<EPL>(kb8 + (size_t)tt * D, lane, ok);
        r.ks = ok ? ksc[si] : __float2half(0.f);
    } else {
        kv_load<EPL, true>(r.kh, kb + (size_t)tt * D, lane, ok);
    }
    r.vw = kv8_raw<EPL>(vb8 + (size_t)tt * D, lane, ok);
    r.vs = ok ? vsc[si] : __float2half(0.f);
}
template <int EPL, bool K8>
__device__ __forceinline__ void kv8_deq_row(const Kv8Raw<EPL>& r, __half (&ko)[EPL], __half (&vo)[EPL]) {
    if constexpr (K8) {
        kv8_deq<EPL>(ko, r.kw, r.ks);
    } else {
#pragma unroll
        for (int e = 0; e < EPL; ++e) ko[e] = r.kh[e];
    }
    kv8_deq<EPL>(vo, r.vw, r.vs);
}

}  // namespace
#endif  // __CUDACC__
