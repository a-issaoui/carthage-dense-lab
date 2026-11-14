// BPTS GPU side (docs/BPTS_NATIVE.md): GEMV over the 3-bit high planes of a W4 model, q = 2*q_hi + q_lo.
//
// Layout per 32-k block and output column: three uint32 words at plane[(blk*3 + i)*N + col] (coalesced across
// columns). q_hi = 2*u + v, u in 0..3 (2 bits), v in 0..1:
//   i=0: u for k 0..15   bit (8b + 2s) holds k = 4s + b
//   i=1: u for k 16..31  bit (8b + 2s) holds k = 16 + 4s + b
//   i=2: v for k 0..31   bit (8b + t)  holds k = 4t + b
// so the DP4A operand for k = 4j..4j+3 is (((U[j/4] >> 2*(j%4)) & 0x03030303) << 1) | ((V >> j) & 0x01010101).
//
// Modes (scale s, offset o of the W4 group; only the offset term differs, nothing extra is stored):
//   DRAFT   w = (2s) q_hi + (o + s/2)   -> fp16 y (+bias): the draft model, dropped bit at its midpoint
//   HI      w = (2s) q_hi + o           -> fp32 partial y_hi; the CPU adds s*q_lo·x, then bpts_combine rounds once
// Row-invariant like the W4 GEMV (M <= 16): a row's result never depends on the other rows.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <stdexcept>

#include "../kernels/carthage_kv8.cuh"  // kv1_col / kv1_dim, kv_load / kv8_load (N5 G208: one implementation)

#define B3_KS 8
#define QCHUNK 64

// FULL (lo != nullptr): the low plane is cached in VRAM as one word per 32-k block, bit (8b + j) = k 4j + b; the
// kernel then computes the complete W4 product: q = 2*q_hi + q_lo, w = s*q + o -> fp16 y (+bias).
template <int MM, bool DRAFT, bool FULL>
__global__ void __launch_bounds__(32 * B3_KS) gemv3_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ plane, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y16, float* __restrict__ y32, int M, int N, int K, int group,
    const uint32_t* __restrict__ lo) {
    const int col = blockIdx.x * 32 + threadIdx.x, ty = threadIdx.y;
    const int ngroups = K / group, chunks_per_group = group / QCHUNK, kwords = K / 4, nchunks = K / QCHUNK;
    float acc[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) acc[m] = 0.f;
    if (col < N) {
        for (int g = ty; g < ngroups; g += B3_KS) {
            const float s = __half2float(scales[(size_t)g * N + col]);
            const float o = __half2float(offsets[(size_t)g * N + col]);
            const float s2 = FULL ? s : 2.f * s, off = DRAFT ? o + 0.5f * s : o;
            for (int c = 0; c < chunks_per_group; ++c) {
                const int ch = g * chunks_per_group + c;
                // the chunk's 16 DP4A weight operands, built once for all rows
                int32_t wq[16];
#pragma unroll
                for (int b = 0; b < 2; ++b) {  // two 32-k blocks per 64-chunk
                    const size_t blk = (size_t)ch * 2 + b;
                    const uint32_t U0 = plane[(blk * 3 + 0) * N + col];
                    const uint32_t U1 = plane[(blk * 3 + 1) * N + col];
                    const uint32_t V = plane[(blk * 3 + 2) * N + col];
                    const uint32_t LO = FULL ? lo[blk * N + col] : 0u;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t U = j < 4 ? U0 : U1;
                        uint32_t hib = (((U >> (2 * (j & 3))) & 0x03030303u) << 1) | ((V >> j) & 0x01010101u);
                        if (FULL) hib = (hib << 1) | ((LO >> j) & 0x01010101u);
                        wq[b * 8 + j] = (int32_t)hib;
                    }
                }
                int isum[MM];
#pragma unroll
                for (int m = 0; m < MM; ++m) {
                    isum[m] = 0;
                    if (MM == 1 || m < M) {  // the row's 64 activations as four 16-byte loads
                        const int4* ap = reinterpret_cast<const int4*>(a + (size_t)m * kwords + (size_t)ch * 16);
                        const int4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
                        const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                                a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
#pragma unroll
                        for (int j = 0; j < 16; ++j) isum[m] = __dp4a(av[j], wq[j], isum[m]);  // exact integer
                    }
                }
#pragma unroll
                for (int m = 0; m < MM; ++m)
                    if (MM == 1 || m < M)
                        // F3 (cloud review 2026-10-16): contraction pinned as B12 did for qgemv2, so every MM
                        // instantiation rounds identically (spec == plain, verified SASS-identical to c27-cert)
                        acc[m] = __fmaf_rn(xs[(size_t)m * nchunks + ch],
                                           __fmaf_rn(s2, (float)isum[m], __fmul_rn(off, (float)asum[(size_t)m * nchunks + ch])), acc[m]);
            }
        }
    }
    __shared__ float red[B3_KS][MM][32];
#pragma unroll
    for (int m = 0; m < MM; ++m) red[ty][m][threadIdx.x] = acc[m];
    __syncthreads();
    if (ty == 0 && col < N)
        for (int m = 0; m < M; ++m) {
            float v = 0.f;
#pragma unroll
            for (int t = 0; t < B3_KS; ++t) v += red[t][m][threadIdx.x];
            if (DRAFT || FULL) y16[(size_t)m * N + col] = __float2half(v + (bias ? __half2float(bias[col]) : 0.f));
            else y32[(size_t)m * N + col] = v;
        }
}

// y16 = half(y_hi + y_lo + bias): the one rounding of the verification output
__global__ void bpts_combine_kernel(const float* yhi, const float* ylo, const __half* bias, __half* y, int M, int N) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)M * N) return;
    y[i] = __float2half(yhi[i] + ylo[i] + (bias ? __half2float(bias[i % N]) : 0.f));
}

void launch_gemv3(bool draft, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* plane,
                  const __half* scales, const __half* offsets, const __half* bias, __half* y16, float* y32, int M,
                  int N, int K, int group, cudaStream_t st) {
    dim3 block(32, B3_KS), grid((N + 31) / 32);
#define L(MMV) do { if (draft) gemv3_kernel<MMV, true, false><<<grid, block, 0, st>>>(a, xs, asum, plane, scales, offsets, bias, y16, y32, M, N, K, group, nullptr); \
                     else gemv3_kernel<MMV, false, false><<<grid, block, 0, st>>>(a, xs, asum, plane, scales, offsets, bias, y16, y32, M, N, K, group, nullptr); } while (0)
    // exact row-count templates up to 8: a larger template's unused rows cost registers/occupancy (M=5 in the
    // 8-row template ran 2x slower than M=4)
    switch (M) { case 1: L(1); break; case 2: L(2); break; case 3: L(3); break; case 4: L(4); break;
                 case 5: L(5); break; case 6: L(6); break; case 7: L(7); break; case 8: L(8); break; default: L(16); }
#undef L
}

// complete W4 GEMV from the 3-bit planes + the VRAM-cached low plane (no CPU residual needed)
void launch_gemv4_planes(const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* plane,
                         const uint32_t* lo, const __half* scales, const __half* offsets, const __half* bias,
                         __half* y16, int M, int N, int K, int group, cudaStream_t st) {
    dim3 block(32, B3_KS), grid((N + 31) / 32);
#define L(MMV) gemv3_kernel<MMV, false, true><<<grid, block, 0, st>>>(a, xs, asum, plane, scales, offsets, bias, y16, nullptr, M, N, K, group, lo)
    // exact row-count templates up to 8: a larger template's unused rows cost registers/occupancy (M=5 in the
    // 8-row template ran 2x slower than M=4)
    switch (M) { case 1: L(1); break; case 2: L(2); break; case 3: L(3); break; case 4: L(4); break;
                 case 5: L(5); break; case 6: L(6); break; case 7: L(7); break; case 8: L(8); break; default: L(16); }
#undef L
}

void launch_bpts_combine(const float* yhi, const float* ylo, const __half* bias, __half* y, int M, int N, cudaStream_t st) {
    const size_t n = (size_t)M * N;
    bpts_combine_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(yhi, ylo, bias, y, M, N);
}

// Prefill (M > 16 rows) runs the W4 GEMM: rebuild one matrix's W4 weights [K/8, N] (kernel nibble layout: byte b of
// word w = q[8w+b] | q[8w+b+4] << 4) from the 3-bit planes (VRAM) + the low plane, given either in the host LUT layout
// streamed over PCIe (lo_lut, [K/64][N/32][16][16]) or as VRAM-cached words (lo_w, [K/32][N]).
// N5 G289: four output bytes at a time. Byte b of output word w holds codes (j = 2w, b) | (j = 2w + 1, b) << 4, where
// code (j, b) = k 4j + b of the block, and every source keeps code (j, b)'s bits in byte b of a 32-bit word:
//   U(j) = j < 4 ? U0 : U1, its 2 bits at 8b + 2 (j & 3);  V, its bit at 8b + j;  the low word, its bit at 8b + j.
// So, per j: hi2 = (U(j) >> (2 (j & 3))) & 0x03030303, v1 = (V >> j) & 0x01010101, l1 = the low bits at bit 0 of each
// byte, and nib(j) = (hi2 << 2) | (v1 << 1) | l1 (each byte 0..15). From the LUT layout, the low bits of j are the 4 bits
// of one nibble (byte g0 + j, n % 32 < 16 ? low : high nibble), spread to bit 8i by (nib * 0x00204081) & 0x01010101
// (nib < 16: the partial products' bits outside 0, 8, 16, 24 are masked off). Same codes as the per-code loop it
// replaces (tests/test_rebuild_w4.py: bit for bit against that loop, both layouts, every 7B shape).
__global__ void rebuild_w4_kernel(const uint32_t* __restrict__ plane, const uint8_t* __restrict__ lo_lut,
                                  const uint32_t* __restrict__ lo_w, uint32_t* __restrict__ w4, int N, int K) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x, blk = blockIdx.y;  // 32-k block
    if (n >= N) return;
    const uint32_t U0 = plane[((size_t)blk * 3 + 0) * N + n], U1 = plane[((size_t)blk * 3 + 1) * N + n];
    const uint32_t V = plane[((size_t)blk * 3 + 2) * N + n];
    uint32_t lw = 0;
    const uint8_t* lb = nullptr;
    int lsh = 0;
    if (lo_w) {
        lw = lo_w[(size_t)blk * N + n];
    } else {  // group g0 + j of the 64-k chunk c = blk / 2 (g0 = 8 for the chunk's second half), column byte n % 16
        const int c = blk >> 1, g0 = (blk & 1) * 8, jj = n & 31;
        lb = lo_lut + (((size_t)c * (N / 32) + (n >> 5)) * 16 + g0) * 16 + (jj & 15);
        lsh = jj < 16 ? 0 : 4;
    }
    uint32_t nib[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t U = j < 4 ? U0 : U1;
        const uint32_t hi2 = (U >> (2 * (j & 3))) & 0x03030303u;
        const uint32_t v1 = (V >> j) & 0x01010101u;
        const uint32_t l1 = lb ? (((uint32_t)(lb[j * 16] >> lsh) & 15u) * 0x00204081u) & 0x01010101u
                               : (lw >> j) & 0x01010101u;
        nib[j] = (hi2 << 2) | (v1 << 1) | l1;
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) w4[((size_t)blk * 4 + w) * N + n] = nib[2 * w] | (nib[2 * w + 1] << 4);
}

void launch_rebuild_w4(const uint32_t* plane, const uint8_t* lo_lut, const uint32_t* lo_w, uint32_t* w4, int N, int K,
                       cudaStream_t st) {
    // the layouts' contract (G289 review #2): columns in whole 32-column LUT blocks, k in whole 64-k chunks
    if (N <= 0 || N % 32 || K <= 0 || K % 64) throw std::runtime_error("launch_rebuild_w4: needs N % 32 == 0, K % 64 == 0");
    dim3 grid((N + 127) / 128, K / 32);
    rebuild_w4_kernel<<<grid, 128, 0, st>>>(plane, lo_lut, lo_w, w4, N, K);
}

// Low plane streamed over PCIe during decode arrives in the host LUT layout ([K/64][N/32][16 groups][16 bytes], byte
// j of group g holds k = 4g..4g+3 of column j in its low nibble and of column j+16 in its high nibble); convert it to
// the cached-word layout gemv3_kernel<FULL> reads ([K/32][N], bit 8b + j = k 4j + b of the block).
__global__ void lo_lut_to_words_kernel(const uint8_t* __restrict__ lut, uint32_t* __restrict__ w, int N) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x, blk = blockIdx.y;
    if (n >= N) return;
    const int c = blk >> 1, g0 = (blk & 1) * 8, jj = n & 31, shift = jj < 16 ? 0 : 4;
    const uint8_t* p = lut + (((size_t)c * (N / 32) + (n >> 5)) * 16 + g0) * 16 + (jj & 15);
    uint32_t v = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t nib = (p[j * 16] >> shift) & 15u;
#pragma unroll
        for (int b = 0; b < 4; ++b) v |= ((nib >> b) & 1u) << (8 * b + j);
    }
    w[(size_t)blk * N + n] = v;
}

void launch_lo_lut_to_words(const uint8_t* lut, uint32_t* w, int N, int K, cudaStream_t st) {
    lo_lut_to_words_kernel<<<dim3((N + 127) / 128, K / 32), 128, 0, st>>>(lut, w, N);
}

// X5 GER: the CPU residual's exact arithmetic on the GPU (native/cpu_residual.cpp residual_gemv), reading the low plane
// in the host LUT layout (a PCIe-streamed layer's ring). Per (row m, column n): for every 64-k chunk c in order, the
// exact integer isum = sum x[m][k] * bit[n][k] (the CPU's split-nibble tables compute exactly this integer), then
// acc = fma((float)isum, s[c / 2][n] * xs[m][c], acc) from acc = 0 - the CPU's _mm256_mul_ps / _mm256_fmadd_ps, IEEE
// round-to-nearest on both, no flush to zero -> y bit-identical, so a layer streamed this way combines exactly as a
// CPU-residual layer does. Only the float chain is ordered: the integer sums of a tile of 8 chunks are computed in
// parallel (one warp per chunk: lane = column of the block's 32, the chunk's 256 LUT bytes read coalesced), parked in
// shared memory, then each (column, row) thread applies the tile's fmas in chunk order. One block per 32 columns.
constexpr int GER_TILE = 8;
template <int MR>
__global__ void __launch_bounds__(256) ger_kernel(const uint8_t* __restrict__ lut, const int32_t* __restrict__ a,
                                                  const float* __restrict__ xs, const __half* __restrict__ scales,
                                                  float* __restrict__ y, int M, int N, int K) {
    __shared__ int32_t si[GER_TILE][MR][32];
    __shared__ int32_t sx[GER_TILE][MR][16];       // the tile's activation words (16 per chunk and row)
    __shared__ uint32_t sl[GER_TILE][64];          // the tile's LUT blocks: 256 bytes per chunk (this column block)
    const int nb = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int C = K / 64, NB = N / 32, kw = K / 4, sh = lane < 16 ? 0 : 4;
    // the float chain: thread t owns (column t % 32, rows t / 32 and t / 32 + 8)
    const int col = threadIdx.x & 31, r0 = threadIdx.x >> 5, n = nb * 32 + col;
    float acc0 = 0.f, acc1 = 0.f;
    for (int c0 = 0; c0 < C; c0 += GER_TILE) {
        const int ct = min(GER_TILE, C - c0);
        for (int i = threadIdx.x; i < ct * M * 16; i += 256) {  // stage: coalesced 16-word runs per (chunk, row)
            const int w = i / (M * 16), m = (i / 16) % M, q = i % 16;
            sx[w][m][q] = a[(size_t)m * kw + (c0 + w) * 16 + q];
        }
        for (int i = threadIdx.x; i < ct * 64; i += 256) {
            const int w = i / 64;
            sl[w][i % 64] = reinterpret_cast<const uint32_t*>(lut + ((size_t)(c0 + w) * NB + nb) * 256)[i % 64];
        }
        __syncthreads();
        if (warp < ct) {
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(sl[warp]) + (lane & 15);
            int isum[MR];
#pragma unroll
            for (int m = 0; m < MR; ++m) isum[m] = 0;
#pragma unroll
            for (int g = 0; g < 16; ++g) {
                const int nib = (pb[g * 16] >> sh) & 15;  // bits of k = 4g .. 4g + 3 of this column
                const int w = (nib & 1) | ((nib & 2) << 7) | ((nib & 4) << 14) | ((nib & 8) << 21);  // a 0/1 byte per k
#pragma unroll
                for (int m = 0; m < MR; ++m)
                    if (m < M) isum[m] = __dp4a(sx[warp][m][g], w, isum[m]);
            }
#pragma unroll
            for (int m = 0; m < MR; ++m) si[warp][m][lane] = isum[m];
        }
        __syncthreads();
        for (int w = 0; w < ct; ++w) {
            const int cc = c0 + w;
            const float s = __half2float(scales[(size_t)(cc / 2) * N + n]);
            if (r0 < M) acc0 = __fmaf_rn((float)si[w][r0][col], __fmul_rn(s, xs[(size_t)r0 * C + cc]), acc0);
            if (MR > 8 && r0 + 8 < M)
                acc1 = __fmaf_rn((float)si[w][r0 + 8 < MR ? r0 + 8 : 0][col], __fmul_rn(s, xs[(size_t)(r0 + 8) * C + cc]), acc1);
        }
        __syncthreads();
    }
    if (r0 < M) y[(size_t)r0 * N + n] = acc0;
    if (MR > 8 && r0 + 8 < M) y[(size_t)(r0 + 8) * N + n] = acc1;
}

void launch_ger(const uint8_t* lut, const int32_t* a, const float* xs, const __half* scales, float* y, int M, int N,
                int K, cudaStream_t st) {
    const dim3 grid(N / 32);
    if (M <= 8) ger_kernel<8><<<grid, 256, 0, st>>>(lut, a, xs, scales, y, M, N, K);
    else ger_kernel<16><<<grid, 256, 0, st>>>(lut, a, xs, scales, y, M, N, K);
}

// ---- Pipelined draft chain (docs/BPTS_NATIVE.md step 11) ----
// The draft keeps the KV of its speculative tokens in a private ring ([KVH][R][D] per layer, indexed by absolute
// position mod R) and reads the exact verified history (positions < split) from the main cache, which only the
// verification writes. So a draft chain can run on its own stream while a verification pass writes the main cache,
// and every input (token, position, split) lives in device memory: a chain of steps needs no host round trip.

// x[0] = embed[tok] read straight from the (page-locked, mapped) host embedding table: 2*H bytes per token
__global__ void embed_host_kernel(const __half* __restrict__ emb, const int32_t* tok, __half* x, int H) {
    const __half* row = emb + (size_t)tok[0] * H;
    for (int k = threadIdx.x; k < H; k += blockDim.x) x[k] = row[k];
}

// rope_kv_kernel for one draft row: q rotated to qo, k/v written to the ring at pos % R (same rounding sequence).
// PERM (N5 G208 C.1, the 7B's KV8V mode): K and V are stored at the KV1 index kv1_col(d) - the same values, the main
// cache's row order, so the draft readers see one layout; q stays natural
template <bool PERM>
__global__ void rope_kv_ring_kernel(const __half* qp, const __half* kp, const __half* vp, const __half* cosT,
                                    const __half* sinT, const int64_t* pos, __half* qo, __half* kr, __half* vr, int H,
                                    int KVH, int D, int R) {
    const int head = blockIdx.x;
    const int half = D / 2;
    const int64_t p = pos[0];
    const __half* cr = cosT + p * D;
    const __half* sr = sinT + p * D;
    const bool is_q = head < H;
    const int h = is_q ? head : head - H;
    const __half* src = is_q ? qp + (size_t)h * D : kp + (size_t)h * D;
    const size_t ro = ((size_t)h * R + (size_t)(p % R)) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const __half x = src[d];
        const __half rot = d < half ? __hneg(src[d + half]) : src[d - half];
        const __half a = __float2half(__half2float(x) * __half2float(cr[d]));
        const __half b = __float2half(__half2float(rot) * __half2float(sr[d]));
        const __half y = __float2half(__half2float(a) + __half2float(b));
        if (is_q) qo[(size_t)h * D + d] = y;
        else kr[ro + (PERM ? kv1_col(d, D) : d)] = y;
    }
    if (!is_q)
        for (int d = threadIdx.x; d < D; d += blockDim.x) vr[ro + (PERM ? kv1_col(d, D) : d)] = vp[(size_t)h * D + d];
}

// decode_attention_kernel (kernels/carthage_attention.cu) for one draft row over two KV sources: t < split from the
// main cache [KVH][Tmax][D] (slot 0), split <= t <= pos from the ring [KVH][R][D] at t % R
#define DATT_WARPS 8
template <int EPL>
__global__ void __launch_bounds__(32 * DATT_WARPS) draft_attention_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const __half* __restrict__ kr, const __half* __restrict__ vr, const int64_t* __restrict__ pos,
    const int64_t* __restrict__ split, __half* __restrict__ out, int H, int KVH, int Tmax, int R, float scale) {
    constexpr int D = EPL * 32;
    const int h = blockIdx.x;
    const int kvh = h / (H / KVH);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int T = (int)min((int64_t)Tmax, pos[0] + 1), sp = (int)split[0];
    const __half* kb = k + (size_t)kvh * Tmax * D;
    const __half* vb = v + (size_t)kvh * Tmax * D;
    const __half* krb = kr + (size_t)kvh * R * D;
    const __half* vrb = vr + (size_t)kvh * R * D;
    float qr[EPL], acc[EPL];
#pragma unroll
    for (int e = 0; e < EPL; ++e) {
        qr[e] = __half2float(q[(size_t)h * D + lane + 32 * e]) * scale;
        acc[e] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    for (int t = warp; t < T; t += DATT_WARPS) {
        const __half* kt = t < sp ? kb + (size_t)t * D : krb + (size_t)(t % R) * D;
        const __half* vt = t < sp ? vb + (size_t)t * D : vrb + (size_t)(t % R) * D;
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < EPL; ++e) s += qr[e] * __half2float(kt[lane + 32 * e]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        const float m_new = fmaxf(m, s);
        const float corr = __expf(m - m_new);
        const float p = __expf(s - m_new);
        l = l * corr + p;
#pragma unroll
        for (int e = 0; e < EPL; ++e) acc[e] = acc[e] * corr + p * __half2float(vt[lane + 32 * e]);
        m = m_new;
    }
    __shared__ float s_m[DATT_WARPS], s_l[DATT_WARPS];
    __shared__ float s_acc[DATT_WARPS][D];
    if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
#pragma unroll
    for (int e = 0; e < EPL; ++e) s_acc[warp][lane + 32 * e] = acc[e];
    __syncthreads();
    float gm = -INFINITY;
#pragma unroll
    for (int w = 0; w < DATT_WARPS; ++w) gm = fmaxf(gm, s_m[w]);
    float gl = 0.f;
#pragma unroll
    for (int w = 0; w < DATT_WARPS; ++w) gl += (s_l[w] > 0.f) ? s_l[w] * __expf(s_m[w] - gm) : 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.f;
#pragma unroll
        for (int w = 0; w < DATT_WARPS; ++w)
            if (s_l[w] > 0.f) o += s_acc[w][d] * __expf(s_m[w] - gm);
        out[(size_t)h * D + d] = __float2half(o / gl);
    }
}

// O18a (results/step5/PREREG_O18A.md, 2026-10-14): GQA-aware split-context draft attention. draft_attention_kernel
// (one block per query head: 28 blocks for the 7B) was latency- and L2-bound at long context (3k: 337 us, DRAM 11%
// busy; the 7 query heads of a KV head each re-read its rows through L2). Block (kv head, 256-position part) serves its
// G = H / KVH query heads, reading each K / V row once. Scores: one thread per position, G dot products against q
// staged in shared memory (no shuffle tree); softmax: warp g reduces head g; P.V: threads = (half2 dim, position
// group), G accumulators each. Writes unnormalised (m, l, acc[D]) per (query head, part); draft_merge_kernel combines
// the parts. The grid is sized from Tmax (parts past pos + 1 write l = 0 and exit), so it is graph-capturable.
// Different rounding than draft_attention_kernel: only the DRAFT changes (proposals), never the verified tokens.
// KV8V (N5 G208 C.2, the 7B's KV8V cache): main rows t < split are fp16 K + int8 V (v8, scales vs per KV8_GROUP stored
// elements), both KV1-permuted; ring rows are fp16 KV1 (the PERM ring writers). The stored index j holds natural dim
// kv1_dim(j) in both sources: q is staged in stored order, the scores and P.V run over stored indices, and the partial
// output is written back at the natural dim, so the merge (and everything after it) is natural. V is dequantised with
// kv8_load's expression, fp16(float(c) * s).
#define DG_CH 256  // positions per part = threads per block
template <int D, int G, bool KV8V = false>
__global__ void __launch_bounds__(DG_CH) draft_attention_gqa_part_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int8_t* __restrict__ v8, const __half* __restrict__ vs,
    const __half* __restrict__ kr, const __half* __restrict__ vr, const int64_t* __restrict__ pos,
    const int64_t* __restrict__ split, float* __restrict__ part, int KVH, int Tmax, int R, float scale) {
    constexpr int D2 = D / 2, TG = DG_CH / D2;  // half2 lanes per row, position groups in the P.V phase
    const int kvh = blockIdx.x, pi = blockIdx.y, P = gridDim.y, tid = threadIdx.x;
    const int T = (int)min((int64_t)Tmax, pos[0] + 1), sp = (int)split[0];
    const int t0 = pi * DG_CH, n = min(T - t0, DG_CH);
    if (n <= 0) {  // block-uniform: an empty part
        if (tid < G) { float* pm = part + ((size_t)(kvh * G + tid) * P + pi) * (D + 2); pm[0] = -INFINITY; pm[1] = 0.f; }
        return;
    }
    __shared__ float qs[G][D];
    __shared__ float sc[G][DG_CH];
    __shared__ float red[TG][G][D];
    __shared__ float hm[G], hl[G];
    for (int i = tid; i < G * D; i += DG_CH)
        qs[i / D][i % D] = __half2float(q[(size_t)(kvh * G + i / D) * D + (KV8V ? kv1_dim(i % D, D) : i % D)]) * scale;
    __syncthreads();
    auto krow = [&](const __half* main, const __half* ring, int t) {
        return t < sp ? main + ((size_t)kvh * Tmax + t) * D : ring + ((size_t)kvh * R + t % R) * D;
    };
    if (tid < n) {
        const int t = t0 + tid;
        const uint4* kp = reinterpret_cast<const uint4*>(krow(k, kr, t));
        float dot[G];
#pragma unroll
        for (int g = 0; g < G; ++g) dot[g] = 0.f;
#pragma unroll 4
        for (int c = 0; c < D / 8; ++c) {
            const uint4 w = kp[c];
            const __half2* h2 = reinterpret_cast<const __half2*>(&w);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h2[j]);
#pragma unroll
                for (int g = 0; g < G; ++g) dot[g] += qs[g][8 * c + 2 * j] * f.x + qs[g][8 * c + 2 * j + 1] * f.y;
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) sc[g][tid] = dot[g];
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    if (warp < G) {  // warp g: softmax statistics of head g over the part; sc becomes exp(s - m)
        float m = -INFINITY;
        for (int i = lane; i < n; i += 32) m = fmaxf(m, sc[warp][i]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        float l = 0.f;
        for (int i = lane; i < n; i += 32) { const float p = __expf(sc[warp][i] - m); sc[warp][i] = p; l += p; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffff, l, o);
        if (lane == 0) { hm[warp] = m; hl[warp] = l; }
    }
    __syncthreads();
    const int d2 = tid % D2, tg = tid / D2;
    float ax[G], ay[G];
#pragma unroll
    for (int g = 0; g < G; ++g) ax[g] = ay[g] = 0.f;
    for (int i = tg; i < n; i += TG) {
        float2 f;
        if constexpr (KV8V) {
            const int t = t0 + i;
            if (t < sp) {  // stored pair (2 d2, 2 d2 + 1): one 16-bit load, one scale group (KV8_GROUP is even)
                const size_t r = (size_t)kvh * Tmax + t;
                const uint16_t c2 = reinterpret_cast<const uint16_t*>(v8 + r * D)[d2];
                const float sv = __half2float(vs[r * (D / KV8_GROUP) + (2 * d2) / KV8_GROUP]);
                f.x = __half2float(__float2half((float)(int8_t)(c2 & 0xff) * sv));
                f.y = __half2float(__float2half((float)(int8_t)(c2 >> 8) * sv));
            } else {
                f = __half22float2(reinterpret_cast<const __half2*>(vr + ((size_t)kvh * R + t % R) * D)[d2]);
            }
        } else {
            f = __half22float2(reinterpret_cast<const __half2*>(krow(v, vr, t0 + i))[d2]);
        }
#pragma unroll
        for (int g = 0; g < G; ++g) { const float p = sc[g][i]; ax[g] += p * f.x; ay[g] += p * f.y; }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) { red[tg][g][2 * d2] = ax[g]; red[tg][g][2 * d2 + 1] = ay[g]; }
    __syncthreads();
    for (int i = tid; i < G * D; i += DG_CH) {
        const int g = i / D, d = i % D;
        float o = 0.f;
#pragma unroll
        for (int j = 0; j < TG; ++j) o += red[j][g][d];
        float* pm = part + ((size_t)(kvh * G + g) * P + pi) * (D + 2);
        pm[2 + (KV8V ? kv1_dim(d, D) : d)] = o;  // KV8V: d is the stored index; the partial buffer is natural
        if (d == 0) { pm[0] = hm[g]; pm[1] = hl[g]; }
    }
}

// one block per head: out = sum_p acc_p * exp(m_p - M) / sum_p l_p * exp(m_p - M)
__global__ void draft_merge_kernel(const float* __restrict__ part, __half* __restrict__ out, int D, int P) {
    const int h = blockIdx.x;
    const float* ph = part + (size_t)h * P * (D + 2);
    float gm = -INFINITY;
    for (int p = 0; p < P; ++p) if (ph[(size_t)p * (D + 2) + 1] > 0.f) gm = fmaxf(gm, ph[(size_t)p * (D + 2)]);
    float gl = 0.f;
    for (int p = 0; p < P; ++p) {
        const float lp = ph[(size_t)p * (D + 2) + 1];
        if (lp > 0.f) gl += lp * __expf(ph[(size_t)p * (D + 2)] - gm);
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.f;
        for (int p = 0; p < P; ++p) {
            const float* pp = ph + (size_t)p * (D + 2);
            if (pp[1] > 0.f) o += pp[2 + d] * __expf(pp[0] - gm);
        }
        out[(size_t)h * D + d] = __float2half(o / gl);
    }
}

// after a draft step: record its token (+ top probability), feed it back as the next input, advance the position.
// N5 G221: with a truncated draft head the argmax is a compact column index; map (non-null) turns it into the token id
// first, so every later use sees the id
__global__ void draft_advance_kernel(const int32_t* argmax, const float* prob, int32_t* tok, int64_t* pos,
                                     int32_t* step, int32_t* list, float* plist, const int32_t* map) {
    const int s = step[0];
    const int32_t t = map ? map[argmax[0]] : argmax[0];
    list[s] = t;
    plist[s] = prob[0];
    tok[0] = t;
    pos[0] += 1;
    step[0] = s + 1;
}

void launch_embed_host(const __half* emb, const int32_t* tok, __half* x, int H, cudaStream_t st) {
    embed_host_kernel<<<1, 256, 0, st>>>(emb, tok, x, H);
}
void launch_rope_kv_ring(const __half* qp, const __half* kp, const __half* vp, const __half* cosT, const __half* sinT,
                         const int64_t* pos, __half* qo, __half* kr, __half* vr, int H, int KVH, int D, int R,
                         cudaStream_t st, bool perm) {
    if (perm) rope_kv_ring_kernel<true><<<H + KVH, 64, 0, st>>>(qp, kp, vp, cosT, sinT, pos, qo, kr, vr, H, KVH, D, R);
    else rope_kv_ring_kernel<false><<<H + KVH, 64, 0, st>>>(qp, kp, vp, cosT, sinT, pos, qo, kr, vr, H, KVH, D, R);
}
bool launch_draft_attention(const __half* q, const __half* k, const __half* v, const __half* kr, const __half* vr,
                            const int64_t* pos, const int64_t* split, __half* out, int H, int KVH, int Tmax, int R,
                            int D, float scale, cudaStream_t st) {
    switch (D) {
        case 64: draft_attention_kernel<2><<<H, 32 * DATT_WARPS, 0, st>>>(q, k, v, kr, vr, pos, split, out, H, KVH, Tmax, R, scale); return true;
        case 128: draft_attention_kernel<4><<<H, 32 * DATT_WARPS, 0, st>>>(q, k, v, kr, vr, pos, split, out, H, KVH, Tmax, R, scale); return true;
        default: return false;
    }
}
int draft_split_parts(int Tmax, int CH) { return (Tmax + CH - 1) / CH; }
int draft_split_chunk() { return DG_CH; }  // FOUND_ISSUES E3: the allocation reads the kernel's own chunk  // scratch: H * parts * (D + 2) floats
// the (head_dim, G) instantiations of the GQA draft attention (both cache formats); the 7B's KV8V init refuses a shape
// outside this list (N5 G208 F.2 point 1: there is no fp16 fallback reader in KV8V)
#define DG_SHAPES(X) X(128, 7) X(128, 4) X(128, 2) X(128, 1) X(64, 2) X(64, 4) X(64, 1) X(64, 7) X(128, 6) X(128, 8)
bool draft_attention_gqa_shape(int D, int G) {
#define DG(DD, GG) if (D == DD && G == GG) return true;
    DG_SHAPES(DG)
#undef DG
    return false;
}
bool launch_draft_attention_gqa(const __half* q, const __half* k, const __half* v, const __half* kr, const __half* vr,
                                const int64_t* pos, const int64_t* split, float* part, __half* out, int H, int KVH,
                                int Tmax, int R, int D, float scale, cudaStream_t st) {
    if (KVH < 1 || H % KVH) return false;
    const dim3 g(KVH, draft_split_parts(Tmax, DG_CH));
    const int G = H / KVH;
#define DG(DD, GG) if (D == DD && G == GG) { draft_attention_gqa_part_kernel<DD, GG><<<g, DG_CH, 0, st>>>(q, k, v, nullptr, nullptr, kr, vr, pos, split, part, KVH, Tmax, R, scale); draft_merge_kernel<<<H, D, 0, st>>>(part, out, D, (int)g.y); return true; }
    DG_SHAPES(DG)
#undef DG
    return false;
}
// N5 G208 C.2: the KV8V variant; k / v8 / vs are the slot's base pointers of the main cache, kr / vr the slot's ring
bool launch_draft_attention_gqa_kv8v(const __half* q, const __half* k, const int8_t* v8, const __half* vs,
                                     const __half* kr, const __half* vr, const int64_t* pos, const int64_t* split,
                                     float* part, __half* out, int H, int KVH, int Tmax, int R, int D, float scale,
                                     cudaStream_t st) {
    if (KVH < 1 || H % KVH || !v8 || !vs) return false;
    const dim3 g(KVH, draft_split_parts(Tmax, DG_CH));
    const int G = H / KVH;
#define DG(DD, GG) if (D == DD && G == GG) { draft_attention_gqa_part_kernel<DD, GG, true><<<g, DG_CH, 0, st>>>(q, k, nullptr, v8, vs, kr, vr, pos, split, part, KVH, Tmax, R, scale); draft_merge_kernel<<<H, D, 0, st>>>(part, out, D, (int)g.y); return true; }
    DG_SHAPES(DG)
#undef DG
    return false;
}
void launch_draft_advance(const int32_t* argmax, const float* prob, int32_t* tok, int64_t* pos, int32_t* step,
                          int32_t* list, float* plist, cudaStream_t st, const int32_t* map) {
    draft_advance_kernel<<<1, 1, 0, st>>>(argmax, prob, tok, pos, step, list, plist, map);
}

// N5 G221: dst[r][j] = src[r][map[j]] for a [R][V] tensor (the head's qweight words / scales / offsets, column = token):
// the truncated draft head, gathered once at load. An id outside [0, V) traps (the loader validated the map; this is
// the device-side guard whose error init turns into a throw)
template <typename T>
__global__ void gather_cols_kernel(const T* __restrict__ src, T* __restrict__ dst, int R, int V,
                                   const int32_t* __restrict__ map, int N) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)R * N) return;
    const int r = (int)(i / N), j = (int)(i % N), id = map[j];
    if (id < 0 || id >= V) __trap();
    dst[i] = src[(size_t)r * V + id];
}
void launch_gather_cols(const uint32_t* src, uint32_t* dst, int R, int V, const int32_t* map, int N, cudaStream_t st) {
    const size_t n = (size_t)R * N;
    gather_cols_kernel<uint32_t><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(src, dst, R, V, map, N);
}
void launch_gather_cols(const __half* src, __half* dst, int R, int V, const int32_t* map, int N, cudaStream_t st) {
    const size_t n = (size_t)R * N;
    gather_cols_kernel<__half><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(src, dst, R, V, map, N);
}

// ---- batched drafting: M users' draft rows in one pass over the 3-bit planes (generate_multi). Row r belongs to
// user slot[r]: its main cache is slot[r]'s section [KVH][Tmax][D], its ring the slot's section [KVH][R][D].
__global__ void embed_host_rows_kernel(const __half* __restrict__ emb, const int32_t* tok, __half* x, int H) {
    const __half* row = emb + (size_t)tok[blockIdx.x] * H;
    for (int k = threadIdx.x; k < H; k += blockDim.x) x[(size_t)blockIdx.x * H + k] = row[k];
}

template <bool PERM>  // as rope_kv_ring_kernel
__global__ void rope_kv_ring_rows_kernel(const __half* qp, const __half* kp, const __half* vp, const __half* cosT,
                                         const __half* sinT, const int64_t* pos, const int64_t* slot, __half* qo,
                                         __half* kr, __half* vr, int H, int KVH, int D, int R) {
    const int r = blockIdx.y, head = blockIdx.x, half = D / 2;
    const int64_t p = pos[r];
    const __half* cr = cosT + p * D;
    const __half* sr = sinT + p * D;
    const bool is_q = head < H;
    const int h = is_q ? head : head - H;
    const __half* src = is_q ? qp + ((size_t)r * H + h) * D : kp + ((size_t)r * KVH + h) * D;
    const size_t ro = (((size_t)slot[r] * KVH + h) * R + (size_t)(p % R)) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {  // same rounding sequence as rope_kv_ring_kernel
        const __half x = src[d];
        const __half rot = d < half ? __hneg(src[d + half]) : src[d - half];
        const __half a = __float2half(__half2float(x) * __half2float(cr[d]));
        const __half b = __float2half(__half2float(rot) * __half2float(sr[d]));
        const __half y = __float2half(__half2float(a) + __half2float(b));
        if (is_q) qo[((size_t)r * H + h) * D + d] = y;
        else kr[ro + (PERM ? kv1_col(d, D) : d)] = y;
    }
    if (!is_q)
        for (int d = threadIdx.x; d < D; d += blockDim.x) vr[ro + (PERM ? kv1_col(d, D) : d)] = vp[((size_t)r * KVH + h) * D + d];
}

// draft_attention_kernel per (head, row): the row's slot selects its main-cache and ring sections.
// KV8V (N5 G208 C.2): main rows fp16 K + int8 V (v8, scales vs), ring rows fp16, all KV1-permuted: lane l loads the
// stored elements l EPL .. l EPL + EPL - 1 (kv_load / kv8_load), which are natural dims l + 32 e, so every register
// holds the same natural dim as the fp16 path and the output needs no mapping
template <int EPL, bool KV8V = false>
__global__ void __launch_bounds__(32 * DATT_WARPS) draft_attention_rows_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int8_t* __restrict__ v8, const __half* __restrict__ vs,
    const __half* __restrict__ kr, const __half* __restrict__ vr, const int64_t* __restrict__ pos,
    const int64_t* __restrict__ split, const int64_t* __restrict__ slot, __half* __restrict__ out, int H, int KVH,
    int Tmax, int R, float scale) {
    constexpr int D = EPL * 32;
    const int h = blockIdx.x, r = blockIdx.y;
    const int kvh = h / (H / KVH);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int T = (int)min((int64_t)Tmax, pos[r] + 1), sp = (int)split[r];
    const size_t s = (size_t)slot[r] * KVH + kvh;
    const __half* kb = k + s * Tmax * D;
    const __half* vb = v + s * Tmax * D;
    const __half* krb = kr + s * R * D;
    const __half* vrb = vr + s * R * D;
    const __half* qrow = q + (size_t)r * H * D;
    const int8_t* vb8 = KV8V ? v8 + s * Tmax * D : nullptr;
    const __half* vsb = KV8V ? vs + s * Tmax * (D / KV8_GROUP) : nullptr;
    (void)vb8; (void)vsb;
    float qr[EPL], acc[EPL];
#pragma unroll
    for (int e = 0; e < EPL; ++e) {
        qr[e] = __half2float(qrow[(size_t)h * D + lane + 32 * e]) * scale;
        acc[e] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    for (int t = warp; t < T; t += DATT_WARPS) {
        const __half* kt = t < sp ? kb + (size_t)t * D : krb + (size_t)(t % R) * D;
        const __half* vt = t < sp ? vb + (size_t)t * D : vrb + (size_t)(t % R) * D;
        __half kh[EPL], vh[EPL];
        if constexpr (KV8V) {
            kv_load<EPL, true>(kh, kt, lane, true);
            if (t < sp) kv8_load<EPL>(vh, vb8 + (size_t)t * D, vsb[(size_t)t * (D / KV8_GROUP) + lane * EPL / KV8_GROUP], lane, true);
            else kv_load<EPL, true>(vh, vt, lane, true);
        } else {
#pragma unroll
            for (int e = 0; e < EPL; ++e) { kh[e] = kt[lane + 32 * e]; vh[e] = vt[lane + 32 * e]; }
        }
        float sc = 0.f;
#pragma unroll
        for (int e = 0; e < EPL; ++e) sc += qr[e] * __half2float(kh[e]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffff, sc, o);
        const float m_new = fmaxf(m, sc);
        const float corr = __expf(m - m_new);
        const float p = __expf(sc - m_new);
        l = l * corr + p;
#pragma unroll
        for (int e = 0; e < EPL; ++e) acc[e] = acc[e] * corr + p * __half2float(vh[e]);
        m = m_new;
    }
    __shared__ float s_m[DATT_WARPS], s_l[DATT_WARPS];
    __shared__ float s_acc[DATT_WARPS][D];
    if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
#pragma unroll
    for (int e = 0; e < EPL; ++e) s_acc[warp][lane + 32 * e] = acc[e];
    __syncthreads();
    float gm = -INFINITY;
#pragma unroll
    for (int w = 0; w < DATT_WARPS; ++w) gm = fmaxf(gm, s_m[w]);
    float gl = 0.f;
#pragma unroll
    for (int w = 0; w < DATT_WARPS; ++w) gl += (s_l[w] > 0.f) ? s_l[w] * __expf(s_m[w] - gm) : 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.f;
#pragma unroll
        for (int w = 0; w < DATT_WARPS; ++w)
            if (s_l[w] > 0.f) o += s_acc[w][d] * __expf(s_m[w] - gm);
        out[(size_t)r * H * D + (size_t)h * D + d] = __float2half(o / gl);
    }
}

// one thread per row: list[r][step] = argmax, feed it back, advance the position; step is shared by all rows
__global__ void draft_advance_rows_kernel(const int32_t* argmax, const float* prob, int32_t* tok, int64_t* pos,
                                          int32_t* step, int32_t* list, float* plist, int M, int chain,
                                          const int32_t* map) {
    const int r = threadIdx.x;
    const int s = step[0];
    __syncthreads();
    if (r < M) {
        const int32_t t = map ? map[argmax[r]] : argmax[r];  // N5 G221: as draft_advance_kernel
        list[r * chain + s] = t;
        plist[r * chain + s] = prob[r];
        tok[r] = t;
        pos[r] += 1;
    }
    if (r == 0) step[0] = s + 1;
}

void launch_embed_host_rows(const __half* emb, const int32_t* tok, __half* x, int M, int H, cudaStream_t st) {
    embed_host_rows_kernel<<<M, 256, 0, st>>>(emb, tok, x, H);
}
void launch_rope_kv_ring_rows(const __half* qp, const __half* kp, const __half* vp, const __half* cosT,
                              const __half* sinT, const int64_t* pos, const int64_t* slot, __half* qo, __half* kr,
                              __half* vr, int M, int H, int KVH, int D, int R, cudaStream_t st, bool perm) {
    if (perm) rope_kv_ring_rows_kernel<true><<<dim3(H + KVH, M), 64, 0, st>>>(qp, kp, vp, cosT, sinT, pos, slot, qo, kr, vr, H, KVH, D, R);
    else rope_kv_ring_rows_kernel<false><<<dim3(H + KVH, M), 64, 0, st>>>(qp, kp, vp, cosT, sinT, pos, slot, qo, kr, vr, H, KVH, D, R);
}
bool launch_draft_attention_rows(const __half* q, const __half* k, const __half* v, const __half* kr, const __half* vr,
                                 const int64_t* pos, const int64_t* split, const int64_t* slot, __half* out, int M,
                                 int H, int KVH, int Tmax, int R, int D, float scale, cudaStream_t st) {
    const dim3 g(H, M);
    switch (D) {
        case 64: draft_attention_rows_kernel<2><<<g, 32 * DATT_WARPS, 0, st>>>(q, k, v, nullptr, nullptr, kr, vr, pos, split, slot, out, H, KVH, Tmax, R, scale); return true;
        case 128: draft_attention_rows_kernel<4><<<g, 32 * DATT_WARPS, 0, st>>>(q, k, v, nullptr, nullptr, kr, vr, pos, split, slot, out, H, KVH, Tmax, R, scale); return true;
        default: return false;
    }
}
// N5 G208 C.2: the KV8V variant; k / v8 / vs are the cache's base pointers (indexed by each row's slot), kr / vr the ring's
bool launch_draft_attention_rows_kv8v(const __half* q, const __half* k, const int8_t* v8, const __half* vs,
                                      const __half* kr, const __half* vr, const int64_t* pos, const int64_t* split,
                                      const int64_t* slot, __half* out, int M, int H, int KVH, int Tmax, int R, int D,
                                      float scale, cudaStream_t st) {
    if (M < 1 || H < 1 || KVH < 1 || H % KVH || !v8 || !vs) return false;  // a zero grid is a launch error
    const dim3 g(H, M);
    switch (D) {
        case 64: draft_attention_rows_kernel<2, true><<<g, 32 * DATT_WARPS, 0, st>>>(q, k, nullptr, v8, vs, kr, vr, pos, split, slot, out, H, KVH, Tmax, R, scale); return true;
        case 128: draft_attention_rows_kernel<4, true><<<g, 32 * DATT_WARPS, 0, st>>>(q, k, nullptr, v8, vs, kr, vr, pos, split, slot, out, H, KVH, Tmax, R, scale); return true;
        default: return false;
    }
}
void launch_draft_advance_rows(const int32_t* argmax, const float* prob, int32_t* tok, int64_t* pos, int32_t* step,
                               int32_t* list, float* plist, int M, int chain, cudaStream_t st, const int32_t* map) {
    draft_advance_rows_kernel<<<1, 32, 0, st>>>(argmax, prob, tok, pos, step, list, plist, M, chain, map);
}
