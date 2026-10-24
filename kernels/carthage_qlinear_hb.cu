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
// those of the certified W4 kernels (these kernels are COPIES with only the weight unpack changed; the certified
// kernels in carthage_qlinear.cu are untouched). Exactness is tested against a defined-order CPU reference
// (native/test_hb_ref.cu).
// Bytes per weight with g64 scale + offset: W5 0.6875, W6 0.8125 (W4 0.5625, W8 1.031).
#include <cstring>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdexcept>
#include <string>

#define HB_QCHUNK 64
#define HB_GEMV_KS 8
#define HB_GEMV_MAXM 16

static int hb_checked_device_sms() {
    int device = 0, sms = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (e != cudaSuccess || sms < 1)
        throw std::runtime_error(std::string("query CUDA SM count: ") + cudaGetErrorString(e));
    return sms;
}

__device__ __forceinline__ void hb_w4_unpack(uint32_t w, int32_t& lo, int32_t& hi) {
    lo = (int32_t)(w & 0x0F0F0F0Fu);
    hi = (int32_t)((w >> 4) & 0x0F0F0F0Fu);
}

// operand index i (0..15) of a 64-k chunk covers chunk-k 4i..4i+3; its hi bytes from the chunk's HW qhigh words
template <int HB>
__device__ __forceinline__ int32_t hb_hi(const uint32_t* h, int i) {
    constexpr int PER = 32 / HB / 4;                 // operand indices per qhigh word: W6 4, W5 8
    constexpr uint32_t MASK = HB == 2 ? 0x03030303u : 0x01010101u;
    return (int32_t)(((h[i / PER] >> (HB * (i % PER))) & MASK) << 4);
}

// ---------------------------------------------------------------------------
// Decode / verify GEMV (copy of carthage_qlinear.cu qgemv2_body, BITS = 4 path, + the qhigh plane)
// ---------------------------------------------------------------------------
template <int HB, int MM, int NC, bool FULL>
__global__ void __launch_bounds__(32 * HB_GEMV_KS) qgemv_hb_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const uint32_t* __restrict__ qh, const __half* __restrict__ scales,
    const __half* __restrict__ offsets, const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K,
    int group) {
    constexpr int K_PER_WORD = 8;
    constexpr int HW = HB == 2 ? 4 : 2;  // qhigh words per chunk
    const int bx = blockIdx.x;
    const int base = bx * 32 * NC + threadIdx.x;
    const int ty = threadIdx.y;
    const int ngroups = K / group, words_per_group = group / K_PER_WORD, chunks_per_group = group / HB_QCHUNK;
    const int kwords = K / 4, nchunks = K / HB_QCHUNK;
    float acc[NC][MM];
#pragma unroll
    for (int i = 0; i < NC; ++i)
#pragma unroll
        for (int m = 0; m < MM; ++m) acc[i][m] = 0.f;
    constexpr bool STAGE = MM > 1;
    constexpr int SM_ACT = STAGE ? HB_GEMV_KS * MM * 8 * 16 : 16, SM_F = STAGE ? HB_GEMV_KS * MM * 2 * 4 : 4;
    constexpr int SM_RED = HB_GEMV_KS * MM * 32 * NC * 4;
    constexpr int SM_BYTES = (SM_ACT + 2 * SM_F) > SM_RED ? (SM_ACT + 2 * SM_F) : SM_RED;
    __shared__ __align__(16) unsigned char smem[SM_BYTES];
    auto s_act = reinterpret_cast<int4 (*)[STAGE ? MM : 1][8]>(smem);
    auto s_xs = reinterpret_cast<float (*)[STAGE ? MM : 1][2]>(smem + SM_ACT);
    auto s_as = reinterpret_cast<float (*)[STAGE ? MM : 1][2]>(smem + SM_ACT + SM_F);
    const bool stage = STAGE && chunks_per_group <= 2;
    {
        for (int g = ty; g < ngroups; g += HB_GEMV_KS) {
            if (stage) {
                __syncwarp();
                for (int t = threadIdx.x; t < M * 4 * chunks_per_group; t += 32) {
                    const int m = t / (4 * chunks_per_group), w = t % (4 * chunks_per_group);
                    s_act[ty][m][w] = reinterpret_cast<const int4*>(a + (size_t)m * kwords + (size_t)g * chunks_per_group * 16)[w];
                }
                for (int t = threadIdx.x; t < M * chunks_per_group; t += 32) {
                    const int m = t / chunks_per_group, c = t % chunks_per_group;
                    s_xs[ty][m][c] = xs[(size_t)m * nchunks + g * chunks_per_group + c];
                    s_as[ty][m][c] = (float)asum[(size_t)m * nchunks + g * chunks_per_group + c];
                }
                __syncwarp();
            }
            float sc[NC], of[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int col = base + 32 * i;
                sc[i] = col < N ? __half2float(scales[(size_t)g * N + col]) : 0.f;
                of[i] = (col < N && offsets) ? __half2float(offsets[(size_t)g * N + col]) : 0.f;
            }
            constexpr int WPC = HB_QCHUNK / K_PER_WORD;
            for (int c = 0; c < chunks_per_group; ++c) {
                const int w0 = g * words_per_group + c * WPC;
                const int ch = g * chunks_per_group + c;
                int32_t wq[NC][16];
                uint32_t hw[NC][HW];
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int col = base + 32 * i;
#pragma unroll
                    for (int j = 0; j < HW; ++j) hw[i][j] = col < N ? qh[(size_t)(ch * HW + j) * N + col] : 0u;
                }
#pragma unroll
                for (int j = 0; j < WPC; ++j)
#pragma unroll
                    for (int i = 0; i < NC; ++i) {
                        const int col = base + 32 * i;
                        const uint32_t x = col < N ? qw[(size_t)(w0 + j) * N + col] : 0u;
                        hb_w4_unpack(x, wq[i][2 * j], wq[i][2 * j + 1]);
                    }
#pragma unroll
                for (int i = 0; i < NC; ++i)
#pragma unroll
                    for (int j = 0; j < 16; ++j) wq[i][j] |= hb_hi<HB>(hw[i], j);
#pragma unroll
                for (int m = 0; m < MM; ++m) {
                    if (MM == 1 || FULL || m < M) {
                        int4 a0, a1, a2, a3;
                        if (MM < 8) {
                            const int4* ap = stage ? &s_act[ty][m][c * 4]
                                                   : reinterpret_cast<const int4*>(a + (size_t)m * kwords + (size_t)ch * 16);
                            a0 = ap[0]; a1 = ap[1]; a2 = ap[2]; a3 = ap[3];
                        } else if (stage) {
                            a0 = s_act[ty][m][c * 4]; a1 = s_act[ty][m][c * 4 + 1];
                            a2 = s_act[ty][m][c * 4 + 2]; a3 = s_act[ty][m][c * 4 + 3];
                        } else {
                            const int4* gp = reinterpret_cast<const int4*>(a + (size_t)m * kwords + (size_t)ch * 16);
                            a0 = gp[0]; a1 = gp[1]; a2 = gp[2]; a3 = gp[3];
                        }
                        const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                                a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
                        const float xsv = stage ? s_xs[ty][m][c] : xs[(size_t)m * nchunks + ch];
                        const float as = stage ? s_as[ty][m][c] : (float)asum[(size_t)m * nchunks + ch];
#pragma unroll
                        for (int i = 0; i < NC; ++i) {
                            int isum = 0;
#pragma unroll
                            for (int j = 0; j < 16; ++j) isum = __dp4a(av[j], wq[i][j], isum);
                            acc[i][m] = __fmaf_rn(xsv, __fmaf_rn(sc[i], (float)isum, __fmul_rn(of[i], as)), acc[i][m]);
                        }
                    }
                }
            }
        }
    }
    if (STAGE) __syncthreads();
    auto red = reinterpret_cast<float (*)[MM][32 * NC]>(smem);
#pragma unroll
    for (int i = 0; i < NC; ++i)
#pragma unroll
        for (int m = 0; m < MM; ++m) red[ty][m][threadIdx.x + 32 * i] = acc[i][m];
    __syncthreads();
    if (ty == 0) {
        for (int i = 0; i < NC; ++i) {
            const int col = base + 32 * i;
            if (col >= N) continue;
            for (int m = 0; m < M; ++m) {
                float v = 0.f;
#pragma unroll
                for (int t = 0; t < HB_GEMV_KS; ++t) v += red[t][m][threadIdx.x + 32 * i];
                if (bias) v += __half2float(bias[col]);
                y[(size_t)m * N + col] = __float2half(v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill GEMM (copy of carthage_qlinear.cu qgemm2_kernel, BITS = 4 path, + the qhigh plane): each thread that loads
// W4 word row r (chunk-k 8r..8r+7 = operand rows 2r, 2r+1) also loads the qhigh word row holding those k.
// ---------------------------------------------------------------------------
template <int HB>
__global__ void __launch_bounds__(256) qgemm_hb_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const uint32_t* __restrict__ qh, const __half* __restrict__ scales,
    const __half* __restrict__ offsets, const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K,
    int group) {
    constexpr int BM = 128, BN = 64, TM = 8, TN = 4;
    constexpr int PA = BM + 4;
    constexpr int GM = TM / 4, GN = TN / 4;
    constexpr int A_LD = BM * 4 / 256;
    constexpr int B_VEC = 8 * BN / 4;
    constexpr int B_LD = (B_VEC + 255) / 256;
    constexpr int HW = HB == 2 ? 4 : 2;
    constexpr int PER = 32 / HB / 4;  // operand rows per qhigh word
    __shared__ __align__(16) int32_t sA[2][16][PA];
    __shared__ __align__(16) int32_t sB[2][16][BN];

    const int tid = threadIdx.y * 16 + threadIdx.x;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int kwords = K / 4, nchunks = K / HB_QCHUNK, nk = K / 64;
    float facc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) facc[i][j] = 0.f;
    int rowc[TM], colc[TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) rowc[i] = min(row0 + (i / 4) * (BM / GM) + ty * 4 + (i % 4), M - 1);
#pragma unroll
    for (int j = 0; j < TN; ++j) colc[j] = min(col0 + (j / 4) * (BN / GN) + tx * 4 + (j % 4), N - 1);

    int4 ra[A_LD];
    uint4 rb[B_LD], rh[B_LD];
    auto gload = [&](int kt) {
#pragma unroll
        for (int p = 0; p < A_LD; ++p) {
            const int idx = tid + p * 256, r = idx >> 2, c4 = idx & 3;
            ra[p] = (row0 + r < M) ? *reinterpret_cast<const int4*>(a + (size_t)(row0 + r) * kwords + kt * 16 + c4 * 4)
                                   : make_int4(0, 0, 0, 0);
        }
#pragma unroll
        for (int p = 0; p < B_LD; ++p) {
            const int idx = tid + p * 256, r = idx / (BN / 4), c = (idx % (BN / 4)) * 4;
            const bool ok = idx < B_VEC && col0 + c < N;
            rb[p] = ok ? *reinterpret_cast<const uint4*>(qw + (size_t)(kt * 8 + r) * N + col0 + c) : make_uint4(0, 0, 0, 0);
            rh[p] = ok ? *reinterpret_cast<const uint4*>(qh + (size_t)(kt * HW + (2 * r) / PER) * N + col0 + c)
                       : make_uint4(0, 0, 0, 0);
        }
    };
    auto sstore = [&](int buf) {
#pragma unroll
        for (int p = 0; p < A_LD; ++p) {
            const int idx = tid + p * 256, r = idx >> 2, c4 = idx & 3;
            sA[buf][c4 * 4 + 0][r] = ra[p].x;
            sA[buf][c4 * 4 + 1][r] = ra[p].y;
            sA[buf][c4 * 4 + 2][r] = ra[p].z;
            sA[buf][c4 * 4 + 3][r] = ra[p].w;
        }
#pragma unroll
        for (int p = 0; p < B_LD; ++p) {
            const int idx = tid + p * 256, r = idx / (BN / 4), c = (idx % (BN / 4)) * 4;
            if (idx < B_VEC) {
                int4 lo, hi;
                hb_w4_unpack(rb[p].x, lo.x, hi.x);
                hb_w4_unpack(rb[p].y, lo.y, hi.y);
                hb_w4_unpack(rb[p].z, lo.z, hi.z);
                hb_w4_unpack(rb[p].w, lo.w, hi.w);
                // operand rows 2r and 2r + 1 sit in qhigh word (2r) / PER at slots (2r) % PER and (2r + 1) % PER
                const uint32_t h4[4] = {rh[p].x, rh[p].y, rh[p].z, rh[p].w};
                int32_t hl[4], hh[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t hv[1] = {h4[q]};
                    hl[q] = hb_hi<HB>(hv, (2 * r) % PER);
                    hh[q] = hb_hi<HB>(hv, (2 * r + 1) % PER);
                }
                lo.x |= hl[0]; lo.y |= hl[1]; lo.z |= hl[2]; lo.w |= hl[3];
                hi.x |= hh[0]; hi.y |= hh[1]; hi.z |= hh[2]; hi.w |= hh[3];
                *reinterpret_cast<int4*>(&sB[buf][2 * r][c]) = lo;
                *reinterpret_cast<int4*>(&sB[buf][2 * r + 1][c]) = hi;
            }
        }
    };

    gload(0);
    sstore(0);
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < nk) gload(kt + 1);
        int iacc[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) iacc[i][j] = 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int32_t va[TM], vb[TN];
#pragma unroll
            for (int g = 0; g < GM; ++g) {
                const int4 t = *reinterpret_cast<const int4*>(&sA[buf][k][g * (BM / GM) + ty * 4]);
                va[g * 4 + 0] = t.x; va[g * 4 + 1] = t.y; va[g * 4 + 2] = t.z; va[g * 4 + 3] = t.w;
            }
#pragma unroll
            for (int g = 0; g < GN; ++g) {
                const int4 t = *reinterpret_cast<const int4*>(&sB[buf][k][g * (BN / GN) + tx * 4]);
                vb[g * 4 + 0] = t.x; vb[g * 4 + 1] = t.y; vb[g * 4 + 2] = t.z; vb[g * 4 + 3] = t.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) iacc[i][j] = __dp4a(va[i], vb[j], iacc[i][j]);
        }
        const int g = (kt * 64) / group;
        float asv[TM], xsv[TM];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            asv[i] = (float)asum[(size_t)rowc[i] * nchunks + kt];
            xsv[i] = xs[(size_t)rowc[i] * nchunks + kt];
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const float s = __half2float(scales[(size_t)g * N + colc[j]]);
            const float off = offsets ? __half2float(offsets[(size_t)g * N + colc[j]]) : 0.f;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const float fi = __int_as_float(iacc[i][j] + 0x4B400000) - 12582912.0f;  // == (float)iacc[i][j]
                facc[i][j] += xsv[i] * (s * fi + off * asv[i]);
            }
        }
        if (kt + 1 < nk) sstore(buf ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = row0 + (i / 4) * (BM / GM) + ty * 4 + (i % 4);
        if (row >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = col0 + (j / 4) * (BN / GN) + tx * 4 + (j % 4);
            if (col >= N) continue;
            float v = facc[i][j];
            if (bias) v += __half2float(bias[col]);
            y[(size_t)row * N + col] = __float2half(v);
        }
    }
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
        static const int sms = hb_checked_device_sms();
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
