// Step 5.2d / EC2 (2026-10-11): W5 / W6 group-quantised linears ("high-bit plane" format), sm_75 DP4A.
//
// Same weight form as carthage_qlinear.cu, w[k, n] = scale[g, n] * q[k, n] + offset[g, n], with q in 0..2^BITS-1
// (BITS 5 or 6) split into two planes:
//   q = lo + 16 * hi,  lo in 0..15 stored EXACTLY as a W4 qweight [K/8, N] (same nibble order),
//                      hi in 0..1 (W5) / 0..3 (W6) stored as qhigh [K/64 * HW, N] uint32, HW = 2 (W5) / 4 (W6) words
//                      per 64-k chunk and column.
// qhigh word w of chunk c holds, for t = 0..(32/HB/4 - 1) and byte b = 0..3, the hi bits of chunk-k = (64/HW) w + 4 t + b
// at bit 8 b + HB t. Then ((word >> HB t) & MASK) = 4 bytes = hi of 4 consecutive k, aligned with one activation int32,
// and the DP4A operand of those 4 k is (lo bytes) | (hi bytes << 4) = q bytes (q <= 63: a valid signed int8).
// Per 64-k chunk the integer sum is exact (|sum| <= 64 * 127 * 63 < 2^19) and the float expression and its order are
// those of the certified W4 kernels (the GEMV and the GEMM are the shared bodies with the HighBit codec, N5 H8).
// Exactness is tested against a defined-order CPU reference (native/test_hb_ref.cu).
// Bytes per weight with g64 scale + offset: W5 0.6875, W6 0.8125 (W4 0.5625, W8 1.031).
#include <cstring>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdexcept>
#include <mutex>
#include <map>
#include <string>

#include "carthage_gemv_body.cuh"  // qgemv2_body, w4_unpack (N5 H8)

#define HB_QCHUNK 64
#define HB_GEMV_KS 8
#define HB_GEMV_MAXM 16

// the active device's SM count, cached per CUDA device (G192: never the first device's for the whole process)
static int hb_checked_device_sms() {
    static std::mutex mu;
    static std::map<int, int> per_dev;
    int device = 0, sms = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) throw std::runtime_error(std::string("query CUDA device: ") + cudaGetErrorString(e));
    std::lock_guard<std::mutex> g(mu);
    if (const auto it = per_dev.find(device); it != per_dev.end()) return it->second;
    e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (e != cudaSuccess || sms < 1)
        throw std::runtime_error(std::string("query CUDA SM count: ") + cudaGetErrorString(e));
    return per_dev[device] = sms;
}

// operand index i (0..15) of a 64-k chunk covers chunk-k 4i..4i+3; its hi bytes from the chunk's HW qhigh words
template <int HB>
__device__ __forceinline__ int32_t hb_hi(const uint32_t* h, int i) {
    constexpr int PER = 32 / HB / 4;                 // operand indices per qhigh word: W6 4, W5 8
    constexpr uint32_t MASK = HB == 2 ? 0x03030303u : 0x01010101u;
    return (int32_t)(((h[i / PER] >> (HB * (i % PER))) & MASK) << 4);
}

// ---------------------------------------------------------------------------
// Decode / verify GEMV: carthage_gemv_body.cuh's qgemv2_body (the W4 spine: BITS 4, the same loop nest, staging,
// float expressions and reduce) with the HighBit codec (N5 H8; it was a copy with only the unpack changed). The low
// plane is a W4 qweight, so the body loads it as W4 words; HighBit loads the chunk's HW qhigh words per column first,
// as the copy did, ORs the high bits into the 16 operands, and has no symmetric offset default (W5 / W6 always carry
// offsets, or 0).
// ---------------------------------------------------------------------------
static_assert(HB_QCHUNK == QCHUNK && HB_GEMV_KS == GEMV_KS, "the W5 / W6 GEMV runs the shared body's chunk and k-slices");

template <int HB>
struct HighBit {
    static constexpr int K_PER_WORD = 8;
    static constexpr bool PLANES = true;
    static constexpr int HW = HB == 2 ? 4 : 2;  // qhigh words per chunk
    struct Chunk { uint32_t h[HW]; };
    __device__ static __forceinline__ void load_chunk(Chunk& st, const uint32_t* __restrict__ qh, int ch, int N, int col) {
#pragma unroll
        for (int j = 0; j < HW; ++j) st.h[j] = col < N ? qh[(size_t)(ch * HW + j) * N + col] : 0u;
    }
    __device__ static __forceinline__ void unpack(uint32_t x, int32_t* wq, int j) { w4_unpack(x, wq[2 * j], wq[2 * j + 1]); }
    __device__ static __forceinline__ void finish(const Chunk& st, int32_t* wq) {
#pragma unroll
        for (int j = 0; j < 16; ++j) wq[j] |= hb_hi<HB>(st.h, j);
    }
    __device__ static __forceinline__ float offset(const __half* offsets, size_t i, float) {
        return offsets ? __half2float(offsets[i]) : 0.f;
    }
    // the GEMM: the thread that loads W4 word row r (chunk-k 8r..8r+7 = operand rows 2r, 2r+1) also loads the qhigh
    // word row holding those k, and ORs their high bits into both operand rows
    static constexpr int PER = 32 / HB / 4;  // operand rows per qhigh word
    struct Plane { uint4 h; };
    __device__ static __forceinline__ void load_plane(Plane& pl, const uint32_t* __restrict__ qh, int kt, int r, int N,
                                                      int col, bool ok) {
        pl.h = ok ? *reinterpret_cast<const uint4*>(qh + (size_t)(kt * HW + (2 * r) / PER) * N + col) : make_uint4(0, 0, 0, 0);
    }
    template <int BN>
    __device__ static __forceinline__ void store_b(int32_t (*sb)[BN], uint4 w, const Plane& pl, int r, int c) {
        int4 lo, hi;
        w4_unpack(w.x, lo.x, hi.x);
        w4_unpack(w.y, lo.y, hi.y);
        w4_unpack(w.z, lo.z, hi.z);
        w4_unpack(w.w, lo.w, hi.w);
        // operand rows 2r and 2r + 1 sit in qhigh word (2r) / PER at slots (2r) % PER and (2r + 1) % PER
        const uint32_t h4[4] = {pl.h.x, pl.h.y, pl.h.z, pl.h.w};
        int32_t hl[4], hh[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t hv[1] = {h4[q]};
            hl[q] = hb_hi<HB>(hv, (2 * r) % PER);
            hh[q] = hb_hi<HB>(hv, (2 * r + 1) % PER);
        }
        lo.x |= hl[0]; lo.y |= hl[1]; lo.z |= hl[2]; lo.w |= hl[3];
        hi.x |= hh[0]; hi.y |= hh[1]; hi.z |= hh[2]; hi.w |= hh[3];
        *reinterpret_cast<int4*>(&sb[2 * r][c]) = lo;
        *reinterpret_cast<int4*>(&sb[2 * r + 1][c]) = hi;
    }
};

template <int HB, int MM, int NC, bool FULL>
__global__ void __launch_bounds__(32 * HB_GEMV_KS) qgemv_hb_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const uint32_t* __restrict__ qh, const __half* __restrict__ scales,
    const __half* __restrict__ offsets, const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K,
    int group) {
    qgemv2_body<4, MM, NC, FULL, HB_GEMV_KS, 0, HighBit<HB>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group,
                                                              blockIdx.x, qh);
}

// ---------------------------------------------------------------------------
// Prefill GEMM: carthage_gemv_body.cuh's qgemm2_body (BITS 4, BM 128: the W4 tile, double buffer and per-output float
// arithmetic) with the HighBit codec (N5 H8; it was a copy of qgemm2 with only the B-tile unpack changed)
// ---------------------------------------------------------------------------
template <int HB>
__global__ void __launch_bounds__(256) qgemm_hb_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const uint32_t* __restrict__ qh, const __half* __restrict__ scales,
    const __half* __restrict__ offsets, const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K,
    int group) {
    qgemm2_body<4, 128, HighBit<HB>>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group, qh);
}

// Embedding lookup from a W5 / W6 table (tied head): out[s, k] = fp16(q * scale + offset) - the dequantised weight
// the GEMV computes with, rounded once to fp16 (as embed_w8_kernel does for W8).
template <int HB>
__global__ void embed_hb_kernel(const uint32_t* __restrict__ qw, const uint32_t* __restrict__ qh,
                                const __half* __restrict__ sc, const __half* __restrict__ of, const int32_t* ids,
                                __half* out, int K, int V, int group) {
    constexpr int HW = HB == 2 ? 4 : 2, PER = 32 / HB / 4;
    const int s = blockIdx.x, id = ids[s];
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const uint32_t w = qw[(size_t)(k >> 3) * V + id];
        const int r = k & 7;
        const uint32_t lo = (w >> (8 * (r & 3) + 4 * (r >> 2))) & 0xF;
        const int kk = k & 63, i = kk >> 2, b = kk & 3;
        const uint32_t h = qh[(size_t)((k >> 6) * HW + i / PER) * V + id];
        const uint32_t hi = (h >> (8 * b + HB * (i % PER))) & (HB == 2 ? 3u : 1u);
        const float q = (float)(lo + 16 * hi);
        const int g = k / group;
        const float v = __fadd_rn(__fmul_rn(q, __half2float(sc[(size_t)g * V + id])), __half2float(of[(size_t)g * V + id]));
        out[(size_t)s * K + k] = __float2half(v);
    }
}

// ---------------------------------------------------------------------------
// Host launchers. Instantiation rules follow launch_qlinear's default (CARTHAGE_GEMV=2) path; no pair launches.
// ---------------------------------------------------------------------------
template <int HB>
static void launch_hb(const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw, const uint32_t* qh,
                      const __half* scales, const __half* offsets, const __half* bias, __half* y, int M, int N, int K,
                      int group, cudaStream_t st) {
    if (M <= HB_GEMV_MAXM) {
        int nc = 2;
        const int sms = hb_checked_device_sms();
        if (M <= 2 && (N + 63) / 64 < 2 * sms) nc = 1;
        dim3 block(32, HB_GEMV_KS), grid((N + 32 * nc - 1) / (32 * nc));
#define QH(MMV, NCV, F) qgemv_hb_kernel<HB, MMV, NCV, F><<<grid, block, 0, st>>>(a, xs, asum, qw, qh, scales, offsets, bias, y, M, N, K, group)
        if (nc == 1) { if (M == 1) QH(1, 1, false); else QH(2, 1, false); }
        else if (M == 1) QH(1, 2, false); else if (M <= 2) QH(2, 2, false); else if (M <= 4) QH(4, 2, false);
        else if (M < 8) QH(8, 2, false); else if (M == 8) QH(8, 2, true); else if (M < 16) QH(16, 2, false);
        else QH(16, 2, true);
#undef QH
        return;
    }
    dim3 block(16, 16), grid((N + 63) / 64, (M + 127) / 128);
    qgemm_hb_kernel<HB><<<grid, block, 0, st>>>(a, xs, asum, qw, qh, scales, offsets, bias, y, M, N, K, group);
}

// bits 5 or 6. Requirements (checked by the loader): K % 64 == 0, group % 64 == 0, N % 4 == 0, 16-byte aligned a / qw /
// qh (prefill GEMM uint4 loads).
void launch_qlinear_hb(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                       const uint32_t* qh, const __half* scales, const __half* offsets, const __half* bias, __half* y,
                       int M, int N, int K, int group, cudaStream_t st) {
    if (bits == 6) launch_hb<2>(a, xs, asum, qw, qh, scales, offsets, bias, y, M, N, K, group, st);
    else launch_hb<1>(a, xs, asum, qw, qh, scales, offsets, bias, y, M, N, K, group, st);
}

void launch_embed_hb(int bits, const uint32_t* qw, const uint32_t* qh, const __half* sc, const __half* of,
                     const int32_t* ids, __half* out, int S, int K, int V, int group, cudaStream_t st) {
    if (bits == 6) embed_hb_kernel<2><<<S, 256, 0, st>>>(qw, qh, sc, of, ids, out, K, V, group);
    else embed_hb_kernel<1><<<S, 256, 0, st>>>(qw, qh, sc, of, ids, out, K, V, group);
}
