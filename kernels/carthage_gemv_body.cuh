// The quantised GEMV spine (N5 H8): the weight-word helpers and qgemv2_body, the one GEMV loop nest every decode /
// verify GEMV symbol runs (carthage_qlinear.cu's qgemv2_* kernels; carthage_qlinear_hb.cu's W5 / W6 through its codec).
// Moved verbatim from carthage_qlinear.cu (2026-11-07): identical SASS for every symbol (release_gate kernels).
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

#define QCHUNK 64  // asum granularity; group must be a multiple of this
#define GEMV_KS 8
#ifdef CARTHAGE_GEMV_PROBE  // N5 G188 probe build only (research/n5/g139_body.cu): a per-block timeline; shipped SASS has none
struct GemvProbeRec { uint32_t blk, smid, grid; uint64_t gt_entry, gt_exit; int64_t c_entry, c_loop, c_red, c_exit; };
constexpr unsigned kGemvProbeCap = 1u << 16;
__device__ GemvProbeRec g_gemv_probe[kGemvProbeCap];
__device__ unsigned g_gemv_probe_n;
__device__ __forceinline__ uint64_t gp_gt() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define GP_BEGIN() GemvProbeRec gp_{}; if (threadIdx.x == 0 && threadIdx.y == 0) { gp_.gt_entry = gp_gt(); gp_.c_entry = clock64(); }
#define GP_MARK(f) do { if (threadIdx.x == 0 && threadIdx.y == 0) gp_.f = clock64(); } while (0)
#define GP_END() do { __syncthreads(); if (threadIdx.x == 0 && threadIdx.y == 0) { gp_.c_exit = clock64(); gp_.gt_exit = gp_gt(); \
        uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); gp_.smid = sm; gp_.blk = blockIdx.x; gp_.grid = gridDim.x; \
        const unsigned i_ = atomicAdd(&g_gemv_probe_n, 1u); if (i_ < kGemvProbeCap) g_gemv_probe[i_] = gp_; } } while (0)
#else
#define GP_BEGIN()
#define GP_MARK(f) do { } while (0)
#define GP_END() do { } while (0)
#endif

// ---------------------------------------------------------------------------
// Weight word -> two dp4a operands (4 x int8 each) covering 8 consecutive k (W4) / one operand (W8)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void w4_unpack(uint32_t w, int32_t& lo, int32_t& hi) {
    lo = (int32_t)(w & 0x0F0F0F0Fu);
    hi = (int32_t)((w >> 4) & 0x0F0F0F0Fu);
}

// One format contract for every CUDA path: W4 without an offsets tensor is signed symmetric W4,
// encoded as unsigned nibbles q = signed_q + 8, so w = scale * (q - 8). W8 without offsets remains
// signed int8 with zero offset. Existing asymmetric W4 artifacts always carry offsets; the loader
// rejects missing metadata for every other bit width. Keep this helper shared by GEMV and GEMM so
// decode and prefill cannot silently interpret the same serialized tensor differently.
template <int BITS>
__device__ __forceinline__ float qweight_offset(const __half* offsets, size_t i, float scale) {
    return offsets ? __half2float(offsets[i]) : (BITS == 4 ? -8.f * scale : 0.f);
}

// N5 H8: the body's weight codec. The body loads every chunk's weight words itself (word j of a 64-k chunk at
// column col: qw[(w0 + j) * N + col], the W4 / W8 qweight layout, which the W5 / W6 low plane shares), so each
// symbol keeps its load interleaving; the codec turns words into the chunk's 16 dp4a operands (unpack), may load a
// per-column plane of its own first (load_chunk into its Chunk state, from the body's qx pointer) and combine it
// (finish), and gives the group offset's default. Packed<BITS> is W4 / W8 (no plane: empty steps, the code as it was);
// carthage_qlinear_hb.cu's HighBit<HB> adds the W5 / W6 high-bit plane.
template <int BITS>
struct Packed {
    static_assert(BITS == 4 || BITS == 8, "Packed: W4 or W8");
    static constexpr int K_PER_WORD = BITS == 4 ? 8 : 4;
    static constexpr bool PLANES = false;
    struct Chunk {};
    __device__ static __forceinline__ void load_chunk(Chunk&, const uint32_t*, int, int, int) {}
    __device__ static __forceinline__ void unpack(uint32_t x, int32_t* wq, int j) {
        if (BITS == 4) w4_unpack(x, wq[2 * j], wq[2 * j + 1]);
        else wq[j] = (int32_t)x;
    }
    __device__ static __forceinline__ void finish(const Chunk&, int32_t*) {}
    __device__ static __forceinline__ float offset(const __half* offsets, size_t i, float scale) {
        return qweight_offset<BITS>(offsets, i, scale);
    }
    // the GEMM (qgemm2_body): a weight vector (4 columns' words of word row r of a 64-k step) into the shared B tile's
    // operand rows (W4: 2r and 2r + 1, W8: r) at column c; Plane is the codec's own data per vector (none)
    struct Plane {};
    __device__ static __forceinline__ void load_plane(Plane&, const uint32_t*, int, int, int, int, bool) {}
    template <int BN>
    __device__ static __forceinline__ void store_b(int32_t (*sb)[BN], uint4 w, const Plane&, int r, int c) {
        if (BITS == 4) {
            int4 lo, hi;
            w4_unpack(w.x, lo.x, hi.x);
            w4_unpack(w.y, lo.y, hi.y);
            w4_unpack(w.z, lo.z, hi.z);
            w4_unpack(w.w, lo.w, hi.w);
            *reinterpret_cast<int4*>(&sb[2 * r][c]) = lo;
            *reinterpret_cast<int4*>(&sb[2 * r + 1][c]) = hi;
        } else {
            *reinterpret_cast<uint4*>(&sb[r][c]) = w;
        }
    }
};

// ---------------------------------------------------------------------------
// The GEMV body: 32 x NC columns x KS k-slices per block (split-K over groups), shared reduce
// ---------------------------------------------------------------------------
// Same GEMV with 2 output columns per thread (lane and lane + 32 of a 64-column block): each row's activation /
// scale loads serve both columns, halving the per-row load instructions. Per column, the accumulation (groups over
// the k-slices, chunks in order, the same float expressions, the same shared reduce) is identical to qgemv_kernel.
// Bit-identity rests on the pinned __fmaf_rn / __fmul_rn accumulation and is TESTED against a defined-order reference
// for every instantiation the engine contains (tests/test_gemv_nc_exact.py), not on the shared source (B12).
// FULL (step 5.2c C2): M == MM is known at compile time - the per-row guard disappears, so the scheduler can
// interleave the rows' instructions (a full 8-row tile was 8 basic blocks). Each row's arithmetic is unchanged.
// The body works on column block bx of one matrix: qgemv2_kernel passes blockIdx.x, qgemv2_pair_kernel (M1) the
// block's index inside the matrix it serves.
// PFD (N5 G164): the one-row, 32-column loop software-pipelined PFD (group, chunk) steps ahead - see the PF branch.
// CLAMP (N5 G202): a partial band (M < MM) computes every row slot, the slots past M on the last real row's data (every
// row-dependent read uses min(m, M - 1); accumulators stay per slot; never stored), so the loop has no per-row guard.
// Byte-identical for the real rows; faster on some shapes, slower on others, so it is a load-time candidate (G202).
template <int BITS, int MM, int NC, bool FULL, int KS = GEMV_KS, int PFD = 0, typename CODEC = Packed<BITS>, bool CLAMP = false>
__device__ __forceinline__ void qgemv2_body(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K, int group, int bx,
    const uint32_t* __restrict__ qx = nullptr) {  // qx: the codec's own plane (HighBit's qhigh), else unused
    // NC output columns per thread (lane + 32 i of a 32*NC-column block); per column the math and order are those
    // of qgemv_kernel (bit-identical: pinned intrinsics + reference test, see above)
    GP_BEGIN()
    constexpr int K_PER_WORD = CODEC::K_PER_WORD;
    const int base = bx * 32 * NC + threadIdx.x;
    const int ty = threadIdx.y;
    const int ngroups = K / group, words_per_group = group / K_PER_WORD, chunks_per_group = group / QCHUNK;
    const int kwords = K / 4, nchunks = K / QCHUNK;
    float acc[NC][MM];
#pragma unroll
    for (int i = 0; i < NC; ++i)
#pragma unroll
        for (int m = 0; m < MM; ++m) acc[i][m] = 0.f;
    // G191 step 2, canonical virtual slices: a block of KS < GEMV_KS warps keeps the GEMV_KS partials a GEMV_KS block
    // would (warp w: the residues r = w, w + KS, ... < GEMV_KS; groups g = r, r + GEMV_KS, ... in increasing order) and
    // the reduce adds the GEMV_KS partials in r order: every KS gives the GEMV_KS bytes (research/n5/plans/
    // 2026-11-09_dynamic_selection.md). R == 1 (KS == GEMV_KS) is the unchanged code.
    constexpr int VS = GEMV_KS, R = KS < VS ? VS / KS : 1;
    static_assert(VS % KS == 0 && (R == 1 || (MM == 1 && NC == 1)), "virtual slices: KS divides GEMV_KS; one row, NC 1");
    float accv[R];
#pragma unroll
    for (int j = 0; j < R; ++j) accv[j] = 0.f;
    // multi-row passes: each warp stages its group's activations (all rows) in shared memory once, instead of every
    // thread fetching them per row and chunk through the global / L1 path (Nsight: 8-row passes stalled ~60% of issue
    // cycles on those loads). Same values, same math, same order (staging moves data only; tested via the reference). Groups <= 128 (2 chunks of 64).
    // the staging buffers (main loop) and the reduce buffer (after it) share one shared-memory block
    constexpr bool STAGE = MM > 1;
    constexpr int SM_ACT = STAGE ? KS * MM * 8 * 16 : 16, SM_F = STAGE ? KS * MM * 2 * 4 : 4;
    constexpr int SM_RED = (R > 1 ? VS : KS) * MM * 32 * NC * 4;
    constexpr int SM_BYTES = (SM_ACT + 2 * SM_F) > SM_RED ? (SM_ACT + 2 * SM_F) : SM_RED;
    __shared__ __align__(16) unsigned char smem[SM_BYTES];
    auto s_act = reinterpret_cast<int4 (*)[STAGE ? MM : 1][8]>(smem);                   // [warp][row][128 bytes]
    auto s_xs = reinterpret_cast<float (*)[STAGE ? MM : 1][2]>(smem + SM_ACT);
    auto s_as = reinterpret_cast<float (*)[STAGE ? MM : 1][2]>(smem + SM_ACT + SM_F);
    const bool stage = STAGE && chunks_per_group <= 2;
    if constexpr (PFD > 0) {
        // G164 PF v2: step i + PFD's loads are issued into a free buffer BEFORE step i's data is first used, so
        // PFD + 1 steps of loads are in flight per warp (v1 issued step i + 1's after unpacking step i, i.e. only once
        // step i's data had arrived: queue 41 measured it 7-12% slower). (group, chunk) advance incrementally
        // (v1 divided per step). Lanes past N load column N - 1 (an in-bounds address, no branch): their sums are
        // never stored. Every live column's values, products and order are the plain loop's.
        static_assert(MM == 1 && NC == 1 && !STAGE, "PF: the one-row, 32-column instantiation only");
        static_assert(!CODEC::PLANES, "PF: a codec without its own plane");
        constexpr int WPC = QCHUNK / K_PER_WORD;
        const int col = base < N ? base : N - 1;
        const int steps = ty < ngroups ? ((ngroups - 1 - ty) / KS + 1) * chunks_per_group : 0;
        struct Step { uint32_t w[WPC]; int4 a[4]; float sc, of, xs, as; int j; };
        int lg = ty, lc = 0, ld = 0;  // the next step to load; past the last one, its addresses again (cache-hot)
        auto load = [&](Step& s) {
            const int w0 = lg * words_per_group + lc * WPC, ch = lg * chunks_per_group + lc;
#pragma unroll
            for (int j = 0; j < WPC; ++j) s.w[j] = qw[(size_t)(w0 + j) * N + col];
            s.sc = __half2float(scales[(size_t)lg * N + col]);
            s.of = CODEC::offset(offsets, (size_t)lg * N + col, s.sc);
            const int4* ap = reinterpret_cast<const int4*>(a + (size_t)ch * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) s.a[j] = ap[j];
            s.xs = xs[ch];
            s.as = (float)asum[ch];
            s.j = R > 1 ? (lg % VS) / KS : 0;  // the virtual slice of this group (R == 1: unused)
            if (++ld < steps && ++lc == chunks_per_group) { lc = 0; lg += KS; }
        };
        auto use = [&](const Step& s) {
            int32_t wq[16];
#pragma unroll
            for (int j = 0; j < WPC; ++j) CODEC::unpack(s.w[j], wq, j);
            const int32_t av[16] = {s.a[0].x, s.a[0].y, s.a[0].z, s.a[0].w, s.a[1].x, s.a[1].y, s.a[1].z, s.a[1].w,
                                    s.a[2].x, s.a[2].y, s.a[2].z, s.a[2].w, s.a[3].x, s.a[3].y, s.a[3].z, s.a[3].w};
            int isum = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) isum = __dp4a(av[j], wq[j], isum);
            if constexpr (R == 1) {
                acc[0][0] = __fmaf_rn(s.xs, __fmaf_rn(s.sc, (float)isum, __fmul_rn(s.of, s.as)), acc[0][0]);  // plain form
            } else {
                const float inner = __fmaf_rn(s.sc, (float)isum, __fmul_rn(s.of, s.as));
#pragma unroll
                for (int jj = 0; jj < R; ++jj)
                    if (s.j == jj) accv[jj] = __fmaf_rn(s.xs, inner, accv[jj]);
            }
        };
        // a ring of PFD + 1 step buffers: while a warp waits for step i, steps i + 1 .. i + PFD are in flight. The loads
        // are unconditional and the passes rounded up to whole rings (past the last step the loads repeat its cache-hot
        // addresses; only the use is skipped): a branch around a load let ptxas hoist the dot products above it (v2a's
        // SASS), and a break inside the ring let it sink a buffer's loads below the break, next to their use (v2b's
        // SASS; tests/test_gemv_pf_sass.py measures the loads in flight at every wait)
        Step buf[PFD + 1];
        if (steps) {
#pragma unroll
            for (int d = 0; d < PFD; ++d) load(buf[d]);
            for (int i = 0; i < steps; i += PFD + 1) {
#pragma unroll
                for (int k = 0; k <= PFD; ++k) {
                    load(buf[(k + PFD) % (PFD + 1)]);  // step i + k + PFD
                    if (i + k < steps) use(buf[k]);
                }
            }
        }
    } else
    // every lane runs the loop (the staging syncs are warp-wide; lanes past N load zeros and never store): with the
    // old "if (base < N)" around it, a width that is not a multiple of 64 hung the warp at __syncwarp
    {
        for (int g = ty; g < ngroups; g += KS) {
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
                of[i] = col < N ? CODEC::offset(offsets, (size_t)g * N + col, sc[i]) : 0.f;
            }
            constexpr int WPC = QCHUNK / K_PER_WORD;
            for (int c = 0; c < chunks_per_group; ++c) {
                const int w0 = g * words_per_group + c * WPC;
                const int ch = g * chunks_per_group + c;
                int32_t wq[NC][16];
                typename CODEC::Chunk cst[NC];
#pragma unroll
                for (int i = 0; i < NC; ++i) CODEC::load_chunk(cst[i], qx, ch, N, base + 32 * i);
#pragma unroll
                for (int j = 0; j < WPC; ++j)
#pragma unroll
                    for (int i = 0; i < NC; ++i) {
                        const int col = base + 32 * i;
                        const uint32_t x = col < N ? qw[(size_t)(w0 + j) * N + col] : 0u;
                        CODEC::unpack(x, wq[i], j);
                    }
#pragma unroll
                for (int i = 0; i < NC; ++i) CODEC::finish(cst[i], wq[i]);
#pragma unroll
                for (int m = 0; m < MM; ++m) {
                    const int mr = CLAMP && !FULL && MM > 1 ? min(m, M - 1) : m;  // G202: the row whose data slot m reads
                    if (MM == 1 || FULL || CLAMP || m < M) {
                    // step 5.2c (O19): two explicit paths - one pointer that may be shared OR global forced
                    // GENERIC loads (SASS: 32 LD in the 8-row build); same values, same arithmetic. MM >= 8
                    // only: diagnostic A/B 2026-10-05 gained 2.5% at 8 rows / 6% at 16 but cost 2.6% at 4
                    int4 a0, a1, a2, a3;
                    if (MM < 8) {
                        const int4* ap = stage ? &s_act[ty][mr][c * 4]
                                               : reinterpret_cast<const int4*>(a + (size_t)mr * kwords + (size_t)ch * 16);
                        a0 = ap[0]; a1 = ap[1]; a2 = ap[2]; a3 = ap[3];
                    } else if (stage) {
                        a0 = s_act[ty][mr][c * 4]; a1 = s_act[ty][mr][c * 4 + 1];
                        a2 = s_act[ty][mr][c * 4 + 2]; a3 = s_act[ty][mr][c * 4 + 3];
                    } else {
                        const int4* gp = reinterpret_cast<const int4*>(a + (size_t)mr * kwords + (size_t)ch * 16);
                        a0 = gp[0]; a1 = gp[1]; a2 = gp[2]; a3 = gp[3];
                    }
                        const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                                a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
                        const float xsv = stage ? s_xs[ty][mr][c] : xs[(size_t)mr * nchunks + ch];
                        const float as = stage ? s_as[ty][mr][c] : (float)asum[(size_t)mr * nchunks + ch];
#pragma unroll
                        for (int i = 0; i < NC; ++i) {
                            int isum = 0;
#pragma unroll
                            for (int j = 0; j < 16; ++j) isum = __dp4a(av[j], wq[i][j], isum);
                        // contraction pinned explicitly (step 5.2b-3, gate run 3): left to the compiler, NC=1
                        // fused sc*isum and rounded of*as while NC=2 did the opposite, so offset (GPTQ) models
                        // differed by one rounding. This is the form every NC=2 instantiation compiled to.
                            if constexpr (R == 1) {
                                acc[i][m] = __fmaf_rn(xsv, __fmaf_rn(sc[i], (float)isum, __fmul_rn(of[i], as)), acc[i][m]);
                            } else {
                                const float inner = __fmaf_rn(sc[i], (float)isum, __fmul_rn(of[i], as));
                                const int vj = (g % VS) / KS;
#pragma unroll
                                for (int jj = 0; jj < R; ++jj)
                                    if (vj == jj) accv[jj] = __fmaf_rn(xsv, inner, accv[jj]);
                            }
                        }
                    }
                }
            }
        }
    }
    GP_MARK(c_loop);
    if (STAGE) __syncthreads();  // every warp is done with the staging buffers before they become the reduce buffer
    auto red = reinterpret_cast<float (*)[MM][32 * NC]>(smem);
    if constexpr (R == 1) {
#pragma unroll
        for (int i = 0; i < NC; ++i)
#pragma unroll
            for (int m = 0; m < MM; ++m) red[ty][m][threadIdx.x + 32 * i] = acc[i][m];
    } else {
#pragma unroll
        for (int jj = 0; jj < R; ++jj) red[ty + KS * jj][0][threadIdx.x] = accv[jj];  // virtual slice r = ty + KS jj
    }
    __syncthreads();
    GP_MARK(c_red);
    if (ty == 0) {
        for (int i = 0; i < NC; ++i) {
            const int col = base + 32 * i;
            if (col >= N) continue;
            for (int m = 0; m < M; ++m) {
                float v = 0.f;
#pragma unroll
                for (int t = 0; t < (R > 1 ? VS : KS); ++t) v += red[t][m][threadIdx.x + 32 * i];
                if (bias) v += __half2float(bias[col]);
                y[(size_t)m * N + col] = __float2half(v);
            }
        }
    }
    GP_END();
}

// ---------------------------------------------------------------------------
// The prefill GEMM body (qgemm2, N5 H8: moved from carthage_qlinear.cu, the weight work through the codec)
// ---------------------------------------------------------------------------
// N5 G288: element (k, r) of the shared A tile sits at column r ^ ((k >> 2) << 3). A warp's scalar stores cover 8 rows
// x k = 4 c4 + q for c4 0..3; with the 132-word row pitch they hit banks (16 c4 + r) mod 32, a 2-way conflict on every
// store (2.12 M of 2.25 M per gate / up launch at M 256, research/n5/plans/2026-11-13_g288_qgemm2_swizzle.md). Each
// group of 4 k-rows starts 8 words later: element (k, r) at k * PA + 8 (k >> 2) + r, so the four c4 land on banks
// {0, 24, 16, 8} + r (disjoint). Additive, not an XOR: with k unrolled the read offset folds into the load's immediate
// (an XOR swizzle needed 2 more registers, 130 > 128, and lost the second resident block: +16% time, measured).
template <int PA>
__device__ __forceinline__ int qgemm2_sa(int k, int r) { return k * PA + ((k >> 2) << 3) + r; }

template <int BITS, int BM = 128, typename CODEC = Packed<BITS>>
__device__ __forceinline__ void qgemm2_body(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K, int group,
    const uint32_t* __restrict__ qx = nullptr) {  // qx: the codec's own plane (HighBit's qhigh), else unused
    constexpr int BN = 64, TM = BM / 16, TN = 4;
    constexpr int PA = BM + 4;                                // k-major A rows, padded, 16-byte aligned
    constexpr int GM = TM / 4, GN = TN / 4;                   // 4-wide groups per thread
    constexpr int A_LD = BM * 4 / 256;                        // int4 loads of A per thread per step (16 words per row)
    constexpr int WROWS = 64 / CODEC::K_PER_WORD;             // weight word rows per 64-k step (W4 8, W8 16)
    constexpr int B_VEC = WROWS * BN / 4;                     // uint4 loads of B per step
    constexpr int B_LD = (B_VEC + 255) / 256;
    __shared__ __align__(16) int32_t sA[2][16 * PA + 24];  // 16 k-rows, 8 extra words per 4 rows (G288)
    __shared__ __align__(16) int32_t sB[2][16][BN];
    // the int4 reads stay 16-byte aligned (PA % 4, the 8-word group offset), and the last element fits
    static_assert(PA % 4 == 0 && PA >= BM && 15 * PA + 24 + BM <= 16 * PA + 24, "qgemm2: the A tile layout");

    const int tid = threadIdx.y * 16 + threadIdx.x;  // blockDim = (16, 16)
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int kwords = K / 4, nchunks = K / QCHUNK, nk = K / 64;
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
    uint4 rb[B_LD];
    typename CODEC::Plane rp[B_LD];  // the codec's own plane per weight vector (none for Packed)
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
            rb[p] = ok ? *reinterpret_cast<const uint4*>(qw + (size_t)(kt * WROWS + r) * N + col0 + c) : make_uint4(0, 0, 0, 0);
            CODEC::load_plane(rp[p], qx, kt, r, N, col0 + c, ok);
        }
    };
    auto sstore = [&](int buf) {
#pragma unroll
        for (int p = 0; p < A_LD; ++p) {
            const int idx = tid + p * 256, r = idx >> 2, c4 = idx & 3;
            sA[buf][qgemm2_sa<PA>(c4 * 4 + 0, r)] = ra[p].x;
            sA[buf][qgemm2_sa<PA>(c4 * 4 + 1, r)] = ra[p].y;
            sA[buf][qgemm2_sa<PA>(c4 * 4 + 2, r)] = ra[p].z;
            sA[buf][qgemm2_sa<PA>(c4 * 4 + 3, r)] = ra[p].w;
        }
#pragma unroll
        for (int p = 0; p < B_LD; ++p) {
            const int idx = tid + p * 256, r = idx / (BN / 4), c = (idx % (BN / 4)) * 4;
            if (idx < B_VEC) CODEC::store_b(sB[buf], rb[p], rp[p], r, c);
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
                const int4 t = *reinterpret_cast<const int4*>(&sA[buf][qgemm2_sa<PA>(k, g * (BM / GM) + ty * 4)]);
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
            const float off = CODEC::offset(offsets, (size_t)g * N + colc[j], s);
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
