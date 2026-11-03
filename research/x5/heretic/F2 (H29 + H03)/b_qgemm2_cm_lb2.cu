#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#define QCHUNK 64
__device__ __forceinline__ void w4_unpack(uint32_t w, int32_t& lo, int32_t& hi) {
    lo = (int32_t)(w & 0x0F0F0F0Fu);
    hi = (int32_t)((w >> 4) & 0x0F0F0F0Fu);
}
template <int BITS>
__device__ __forceinline__ float qweight_offset(const __half* offsets, size_t i, float scale) {
    return offsets ? __half2float(offsets[i]) : (BITS == 4 ? -8.f * scale : 0.f);
}
template <int BITS>
__global__ void __launch_bounds__(256, 2) qgemm2_cm_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K, int group) {
    constexpr int BM = 128, BN = 64, TM = 8, TN = 4;
    constexpr int PA = BM + 4;                                // k-major A rows, padded, 16-byte aligned
    constexpr int GM = TM / 4, GN = TN / 4;                   // 4-wide groups per thread
    constexpr int A_LD = BM * 4 / 256;                        // int4 loads of A per thread per step (16 words per row)
    constexpr int B_VEC = (BITS == 4 ? 8 : 16) * BN / 4;      // uint4 loads of B per step
    constexpr int B_LD = (B_VEC + 255) / 256;
    __shared__ __align__(16) int32_t sA[2][16][PA];
    __shared__ __align__(16) int32_t sB[2][16][BN];

    const int tid = threadIdx.y * 16 + threadIdx.x;  // blockDim = (16, 16)
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int kwords = K / 4, nchunks = K / QCHUNK, nk = K / 64;
    float facc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) facc[i][j] = 0.f;
    // F2 class-major: facc is the running class partial (GEMV thread ty = kt % 8), ftot the running total of the
    // finished classes, folded in t order exactly as qgemv2_body's "v = 0.f; v += red[t]" merge
    float ftot[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) ftot[i][j] = 0.f;
    int rowc[TM], colc[TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) rowc[i] = min(row0 + (i / 4) * (BM / GM) + ty * 4 + (i % 4), M - 1);
#pragma unroll
    for (int j = 0; j < TN; ++j) colc[j] = min(col0 + (j / 4) * (BN / GN) + tx * 4 + (j % 4), N - 1);

    int4 ra[A_LD];
    uint4 rb[B_LD];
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
            rb[p] = (idx < B_VEC && col0 + c < N)
                        ? *reinterpret_cast<const uint4*>(qw + (size_t)(kt * (BITS == 4 ? 8 : 16) + r) * N + col0 + c)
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
                if (BITS == 4) {
                    int4 lo, hi;
                    w4_unpack(rb[p].x, lo.x, hi.x);
                    w4_unpack(rb[p].y, lo.y, hi.y);
                    w4_unpack(rb[p].z, lo.z, hi.z);
                    w4_unpack(rb[p].w, lo.w, hi.w);
                    *reinterpret_cast<int4*>(&sB[buf][2 * r][c]) = lo;
                    *reinterpret_cast<int4*>(&sB[buf][2 * r + 1][c]) = hi;
                } else {
                    *reinterpret_cast<uint4*>(&sB[buf][r][c]) = rb[p];
                }
            }
        }
    };

    gload(0);
    sstore(0);
    __syncthreads();
    int kt = 0, cls = 0;  // visit order: kt = 0, 8, 16, ..., 1, 9, ...; step st counts visits (double-buffer parity)
    for (int st = 0; st < nk; ++st) {
        const int buf = st & 1;
        int ktn = kt + 8, clsn = cls;
        if (ktn >= nk) { clsn = cls + 1; ktn = clsn; }
        if (st + 1 < nk) gload(ktn);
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
            const float off = qweight_offset<BITS>(offsets, (size_t)g * N + colc[j], s);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const float fi = __int_as_float(iacc[i][j] + 0x4B400000) - 12582912.0f;  // == (float)iacc[i][j]
                facc[i][j] = __fmaf_rn(xsv[i], __fmaf_rn(s, fi, __fmul_rn(off, asv[i])), facc[i][j]);
            }
        }
        if (clsn != cls) {  // class boundary: fold, restart the class partial
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) { ftot[i][j] = __fadd_rn(ftot[i][j], facc[i][j]); facc[i][j] = 0.f; }
        }
        kt = ktn; cls = clsn;
        if (st + 1 < nk) sstore(buf ^ 1);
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
            float v = ftot[i][j];
            if (bias) v += __half2float(bias[col]);
            y[(size_t)row * N + col] = __float2half(v);
        }
    }
}
template __global__ void qgemm2_cm_kernel<4>(const int32_t*, const float*, const int32_t*, const uint32_t*, const __half*, const __half*, const __half*, __half*, int, int, int, int);
template __global__ void qgemm2_cm_kernel<8>(const int32_t*, const float*, const int32_t*, const uint32_t*, const __half*, const __half*, const __half*, __half*, int, int, int, int);
