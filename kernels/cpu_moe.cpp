// See cpu_moe.h. Same math as kernels/carthage_qlinear.cu: w[n,k] = scale[n,g] * q[n,k] + offset[n,g], q in 0..15;
// activations per-token INT8 with one scale per 64-wide chunk:
//   y[m,n] = sum_chunks xs[m,c] * ( scale[n,g] * sum_{k in c} a[m,k] q[n,k] + offset[n,g] * sum_{k in c} a[m,k] )
// Each output column is accumulated by one thread in a fixed order, so results do not depend on the thread count.
#include "cpu_moe.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <vector>

// F5 (cloud review): set once by cm_default_threads on the loading thread; 0 = this thread's OpenMP default
static int g_cm_threads = 0;
static int cm_threads() { return g_cm_threads > 0 ? g_cm_threads : omp_get_max_threads(); }

static inline int32_t hsum_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

void cm_quantize(const float* xp, int64_t M, int64_t K, int8_t* ap, float* sp) {
    const int64_t C = K / 64;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t c = 0; c < C; ++c) {
            const float* xc = xp + m * K + c * 64;
            float amax = 1e-8f;
            for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(xc[i]));
            const float inv = 127.f / amax;
            sp[m * C + c] = amax / 127.f;
            for (int i = 0; i < 64; ++i) {
                int q = (int)std::nearbyint(xc[i] * inv);
                ap[m * K + c * 64 + i] = (int8_t)std::max(-127, std::min(127, q));
            }
        }
}

// The 32-bit lane sums of four int16 accumulators as fp32 (exact: below 2^24), lane i = p[i].
static inline __m128 hsum4_ps(const __m256i* p, __m256i ones16) {
    const __m256i h01 = _mm256_hadd_epi32(_mm256_madd_epi16(p[0], ones16), _mm256_madd_epi16(p[1], ones16));
    const __m256i h23 = _mm256_hadd_epi32(_mm256_madd_epi16(p[2], ones16), _mm256_madd_epi16(p[3], ones16));
    const __m256i h = _mm256_hadd_epi32(h01, h23);  // per 128-bit half: the half sums of p[0..3]
    return _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
}

void cm_qlinear(const int8_t* ap, const float* xsp, int64_t M, const W4Cpu& L, const float* bias_p, float* yp) {
    const int64_t K = L.K, N = L.N, group = L.group, G = K / group;
    if (M < 1 || M > 64 || K % 64 || group % 64 || group > 256) throw std::runtime_error("cm_qlinear: bad shape");
    const uint8_t* wp = L.w;
    const uint16_t *sp = L.s, *op = L.o;
    const int64_t C = K / 64, cpg = group / 64;
    // Per-row, per-64-chunk activation sums (the offset term) and scales, chunk-major and padded to whole tiles of 4
    // rows: the fp32 tail runs 4 rows per instruction (N5 G385: as scalars it was 69% of a 16-row call). A padding
    // lane computes on zeros and is never stored.
    const int64_t M4 = (M + 3) & ~(int64_t)3;
    std::vector<float> asum(C * M4, 0.f), xst(C * M4, 0.f);
    for (int64_t m = 0; m < M; ++m)
        for (int64_t c = 0; c < C; ++c) {
            int s = 0;
            for (int64_t k = c * 64; k < (c + 1) * 64; ++k) s += ap[m * K + k];
            asum[c * M4 + m] = (float)s;
            xst[c * M4 + m] = xsp[m * C + c];
        }
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i lo_mask = _mm256_set1_epi8(0x0F);
    const int64_t half_k = K / 2;
    // Two output columns per iteration (each activation load serves both), rows in register tiles of 4. The tile is
    // the inner loop, so a block of weights is unpacked once for all rows (N5 G385: with the tile outermost, 16 rows
    // measured +9%).
// serial when called from a region (cm_experts_accumulate_rows: one expert per thread)
#pragma omp parallel for num_threads(cm_threads()) schedule(static) if(!omp_in_parallel())
    for (int64_t n0 = 0; n0 < N; n0 += 2) {
        const int64_t ncols = (n0 + 1 < N) ? 2 : 1;
        float acc[2][64];
        for (int64_t c = 0; c < 2; ++c)
            for (int64_t m = 0; m < M4; ++m) acc[c][m] = 0.f;
        const uint8_t* w0 = wp + n0 * half_k;
        const uint8_t* w1 = w0 + (ncols == 2 ? half_k : 0);
        for (int64_t g = 0; g < G; ++g) {
            const float s0 = _cvtsh_ss(sp[n0 * G + g]), o0 = op ? _cvtsh_ss(op[n0 * G + g]) : -8.f * s0;
            const float s1 = ncols == 2 ? _cvtsh_ss(sp[(n0 + 1) * G + g]) : 0.f;
            const float o1 = ncols == 2 ? (op ? _cvtsh_ss(op[(n0 + 1) * G + g]) : -8.f * s1) : 0.f;
            const __m128 s0v = _mm_set1_ps(s0), o0v = _mm_set1_ps(o0), s1v = _mm_set1_ps(s1), o1v = _mm_set1_ps(o1);
            for (int64_t cc = 0; cc < cpg; ++cc) {  // 64-wide chunks (2 blocks of 32) within the group
                const int64_t ch = g * cpg + cc;
                for (int64_t m0 = 0; m0 < M; m0 += 4) {
                    const int64_t mt = std::min<int64_t>(4, M - m0);
                    __m256i p0[4], p1[4];
                    for (int i = 0; i < 4; ++i) { p0[i] = _mm256_setzero_si256(); p1[i] = _mm256_setzero_si256(); }
                    for (int b = 0; b < 2; ++b) {
                        const int64_t kb = ch * 64 + b * 32;
                        const __m128i r0 = _mm_loadu_si128((const __m128i*)(w0 + kb / 2));
                        const __m128i r1 = _mm_loadu_si128((const __m128i*)(w1 + kb / 2));
                        const __m256i q0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), lo_mask);
                        const __m256i q1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), lo_mask);
#define ROW(i) if ((i) < mt) { \
                            const __m256i av = _mm256_loadu_si256((const __m256i*)(ap + (m0 + (i)) * K + kb)); \
                            p0[i] = _mm256_add_epi16(p0[i], _mm256_maddubs_epi16(q0, av)); \
                            p1[i] = _mm256_add_epi16(p1[i], _mm256_maddubs_epi16(q1, av)); }
                        ROW(0) ROW(1) ROW(2) ROW(3)
#undef ROW
                    }
                    // per row: acc += xs * (s * (float)dot + o * asum), the same fp32 operations in the same order
                    const __m128 as = _mm_loadu_ps(&asum[ch * M4 + m0]), xsc = _mm_loadu_ps(&xst[ch * M4 + m0]);
                    const __m128 t0 = _mm_add_ps(_mm_mul_ps(s0v, hsum4_ps(p0, ones16)), _mm_mul_ps(o0v, as));
                    const __m128 t1 = _mm_add_ps(_mm_mul_ps(s1v, hsum4_ps(p1, ones16)), _mm_mul_ps(o1v, as));
                    _mm_storeu_ps(acc[0] + m0, _mm_add_ps(_mm_loadu_ps(acc[0] + m0), _mm_mul_ps(xsc, t0)));
                    _mm_storeu_ps(acc[1] + m0, _mm_add_ps(_mm_loadu_ps(acc[1] + m0), _mm_mul_ps(xsc, t1)));
                }
            }
        }
        for (int64_t c = 0; c < ncols; ++c)
            for (int64_t m = 0; m < M; ++m)
                yp[m * N + n0 + c] = acc[c][m] + (bias_p ? bias_p[n0 + c] : 0.f);
    }
}

namespace {
struct ExpertScratch {  // one thread's buffers for cm_expert_y
    std::vector<float> x, g, u, xs, xs2;
    std::vector<int8_t> a, a2;
};
}  // namespace

// One expert's y [m, H] on rows rows[0..m) of h, m <= 64: quantise, gate, up, SiLU(gate) * up, quantise, down
static void cm_expert_y(const float* h, int64_t H, const int64_t* rows, int64_t m, const W4Cpu& gate, const W4Cpu& up,
                        const W4Cpu& down, ExpertScratch& s, float* y) {
    const int64_t I = gate.N;
    s.x.resize(m * H); s.g.resize(m * I); s.u.resize(m * I);
    s.a.resize(m * H); s.xs.resize(m * (H / 64)); s.a2.resize(m * I); s.xs2.resize(m * (I / 64));
    for (int64_t i = 0; i < m; ++i) std::copy(h + rows[i] * H, h + (rows[i] + 1) * H, s.x.begin() + i * H);
    cm_quantize(s.x.data(), m, H, s.a.data(), s.xs.data());
    cm_qlinear(s.a.data(), s.xs.data(), m, gate, nullptr, s.g.data());
    cm_qlinear(s.a.data(), s.xs.data(), m, up, nullptr, s.u.data());
    for (int64_t j = 0; j < m * I; ++j) s.g[j] = s.g[j] / (1.f + std::exp(-s.g[j])) * s.u[j];  // SiLU(gate) * up
    cm_quantize(s.g.data(), m, I, s.a2.data(), s.xs2.data());
    cm_qlinear(s.a2.data(), s.xs2.data(), m, down, nullptr, y);
}

void cm_expert_accumulate(const float* h, int64_t H, const int64_t* rows, int64_t n_rows, const float* wts,
                          const W4Cpu& gate, const W4Cpu& up, const W4Cpu& down, float* out) {
    ExpertScratch s;
    std::vector<float> y;
    for (int64_t r0 = 0; r0 < n_rows; r0 += 64) {
        const int64_t m = std::min<int64_t>(64, n_rows - r0);
        y.resize(m * H);
        cm_expert_y(h, H, rows + r0, m, gate, up, down, s, y.data());
        for (int64_t i = 0; i < m; ++i) {
            float* o = out + rows[r0 + i] * H;
            const float w = wts[r0 + i];
            for (int64_t k = 0; k < H; ++k) o[k] += w * y[i * H + k];
        }
    }
}

bool cm_experts_accumulate_rows(const float* h, int64_t H, int n, const W4Cpu* const* ex, const int64_t* rows,
                                const float* wts, const int64_t* off, float* out, const float* const* yg,
                                void (*before_combine)(void*), void* arg) {
    auto fits = [](const W4Cpu& L, int64_t N, int64_t K) {  // cm_qlinear's shapes: nothing throws inside the region
        return L.N == N && L.K == K && K % 64 == 0 && L.group >= 64 && L.group <= 256 && L.group % 64 == 0 &&
               K % L.group == 0;
    };
    if (n < 0) return false;
    if (n == 0) return true;
    if (off[0] != 0) return false;
    for (int e = 0; e < n; ++e) {
        const int64_t m = off[e + 1] - off[e], I = ex[3 * e]->N;
        if (m < 0 || m > 64) return false;
        if (yg)  // an expert is computed elsewhere for all of its rows or for none
            for (int64_t i = off[e] + 1; i < off[e + 1]; ++i)
                if (!yg[i] != !yg[off[e]]) return false;
        if (!fits(*ex[3 * e], I, H) || !fits(*ex[3 * e + 1], I, H) || !fits(*ex[3 * e + 2], H, I)) return false;
    }
    std::vector<float> y;
    std::vector<int> order;
    try {
        y.resize((size_t)off[n] * H);
        order.resize(n);
    } catch (const std::bad_alloc&) {
        return false;  // the caller's per-expert loop needs one expert's rows at a time
    }
    // Experts with the most rows first, so the long ones do not end the region alone (the compute order is free:
    // each expert writes its own y; the combine below fixes the order of the adds)
    for (int e = 0; e < n; ++e) order[e] = e;
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return off[a + 1] - off[a] > off[b + 1] - off[b]; });
    std::atomic<bool> failed{false};  // an exception (bad_alloc) must not leave a worker: out is untouched until the combine
#pragma omp parallel num_threads(cm_threads())
    {
        ExpertScratch s;
#pragma omp for schedule(dynamic)
        for (int i = 0; i < n; ++i) {
            const int e = order[i];
            if (off[e + 1] == off[e] || (yg && yg[off[e]]) || failed.load(std::memory_order_relaxed)) continue;
            try {
                cm_expert_y(h, H, rows + off[e], off[e + 1] - off[e], *ex[3 * e], *ex[3 * e + 1], *ex[3 * e + 2], s,
                            y.data() + (size_t)off[e] * H);
            } catch (...) {
                failed.store(true, std::memory_order_relaxed);
            }
        }
    }
    if (before_combine) before_combine(arg);  // also after a failure: the caller's GPU work is then complete
    if (failed.load()) return false;
    for (int e = 0; e < n; ++e)  // the combine: experts in the given order, each expert's rows in its order
        for (int64_t i = off[e]; i < off[e + 1]; ++i) {
            float* o = out + rows[i] * H;
            const float w = wts[i];
            const float* yi = yg && yg[i] ? yg[i] : y.data() + (size_t)i * H;
            for (int64_t k = 0; k < H; ++k) o[k] += w * yi[k];
        }
    return true;
}

// cm_qlinear's per-column-pair body for M = 1 (mt = 1: ROW(0) only), the store included ('+ 0.f' without a bias)
static void cm_col_pair_row(const int8_t* ap, const float* xsp, const float* asum, const W4Cpu& L, int64_t n0, float* yp) {
    const int64_t K = L.K, N = L.N, group = L.group, G = K / group, cpg = group / 64, half_k = K / 2;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i lo_mask = _mm256_set1_epi8(0x0F);
    const int64_t ncols = (n0 + 1 < N) ? 2 : 1;
    float acc0 = 0.f, acc1 = 0.f;
    const uint8_t* w0 = L.w + n0 * half_k;
    const uint8_t* w1 = w0 + (ncols == 2 ? half_k : 0);
    const uint16_t *sp = L.s, *op = L.o;
    for (int64_t g = 0; g < G; ++g) {
        const float s0 = _cvtsh_ss(sp[n0 * G + g]), o0 = op ? _cvtsh_ss(op[n0 * G + g]) : -8.f * s0;
        const float s1 = ncols == 2 ? _cvtsh_ss(sp[(n0 + 1) * G + g]) : 0.f;
        const float o1 = ncols == 2 ? (op ? _cvtsh_ss(op[(n0 + 1) * G + g]) : -8.f * s1) : 0.f;
        for (int64_t cc = 0; cc < cpg; ++cc) {
            const int64_t ch = g * cpg + cc;
            __m256i p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256();
            for (int b = 0; b < 2; ++b) {
                const int64_t kb = ch * 64 + b * 32;
                const __m128i r0 = _mm_loadu_si128((const __m128i*)(w0 + kb / 2));
                const __m128i r1 = _mm_loadu_si128((const __m128i*)(w1 + kb / 2));
                const __m256i q0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), lo_mask);
                const __m256i q1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), lo_mask);
                const __m256i av = _mm256_loadu_si256((const __m256i*)(ap + kb));
                p0 = _mm256_add_epi16(p0, _mm256_maddubs_epi16(q0, av));
                p1 = _mm256_add_epi16(p1, _mm256_maddubs_epi16(q1, av));
            }
            const float as = asum[ch], xsc = xsp[ch];
            acc0 += xsc * (s0 * (float)hsum_epi32(_mm256_madd_epi16(p0, ones16)) + o0 * as);
            acc1 += xsc * (s1 * (float)hsum_epi32(_mm256_madd_epi16(p1, ones16)) + o1 * as);
        }
    }
    yp[n0] = acc0 + 0.f;
    if (ncols == 2) yp[n0 + 1] = acc1 + 0.f;
}

static void cm_chunk_sums(const int8_t* a, int64_t K, float* asum) {
    for (int64_t c = 0; c < K / 64; ++c) {
        int s = 0;
        for (int64_t k = c * 64; k < (c + 1) * 64; ++k) s += a[k];
        asum[c] = (float)s;
    }
}

bool cm_experts_accumulate_row(const float* h, int64_t H, int n, const W4Cpu* const* ex, const float* wts, float* out) {
    return cm_experts_accumulate_row_y(h, H, n, ex, wts, nullptr, out);
}

bool cm_experts_accumulate_row_y(const float* h, int64_t H, int n, const W4Cpu* const* ex, const float* wts,
                                 const float* const* yg, float* out, void (*before_combine)(void*), void* arg) {
    if (n < 1) return true;
    std::vector<int> cmp;  // the experts computed here, in order (NE1: the others' y_e come from the GPU in yg)
    for (int e = 0; e < n; ++e) if (!yg || !yg[e]) cmp.push_back(e);
    const int m = (int)cmp.size();
    auto fits = [](const W4Cpu& L, int64_t N, int64_t K) {
        return L.N == N && L.K == K && K % 64 == 0 && L.group % 64 == 0 && L.group <= 256 && K % L.group == 0;
    };
    const int64_t I = m ? ex[3 * cmp[0]]->N : 0;
    for (int e : cmp)
        if (!fits(*ex[3 * e], I, H) || !fits(*ex[3 * e + 1], I, H) || !fits(*ex[3 * e + 2], H, I)) return false;
    std::vector<float> y((size_t)m * H);
    if (m) {
        std::vector<int8_t> a(H), a2((size_t)m * I);
        std::vector<float> xs(H / 64), as(H / 64), gu((size_t)m * 2 * I), xs2((size_t)m * (I / 64)),
            as2((size_t)m * (I / 64));
        cm_quantize(h, 1, H, a.data(), xs.data());
        cm_chunk_sums(a.data(), H, as.data());
        const int64_t P = (I + 1) / 2;  // column pairs per gate / up matrix
#pragma omp parallel for num_threads(cm_threads()) schedule(static)
        for (int64_t t = 0; t < (int64_t)m * 2 * P; ++t) {
            const int c = (int)(t / (2 * P)), e = cmp[c];
            const int64_t r = t % (2 * P);
            const W4Cpu& L = r < P ? *ex[3 * e] : *ex[3 * e + 1];
            cm_col_pair_row(a.data(), xs.data(), as.data(), L, 2 * (r % P), gu.data() + (size_t)c * 2 * I + (r < P ? 0 : I));
        }
        // P6 (PREREG_P6): experts are independent here (disjoint g / u / a2 / xs2 / as2, unchanged per-element order) ->
        // parallel over experts, byte-identical; was ~51 us serial per dsv2 layer while the other threads waited
#pragma omp parallel for num_threads(cm_threads()) schedule(static)
        for (int c = 0; c < m; ++c) {
            float* g = gu.data() + (size_t)c * 2 * I;
            const float* u = g + I;
            for (int64_t j = 0; j < I; ++j) g[j] = g[j] / (1.f + std::exp(-g[j])) * u[j];  // SiLU(gate) * up
            cm_quantize(g, 1, I, a2.data() + (size_t)c * I, xs2.data() + (size_t)c * (I / 64));
            cm_chunk_sums(a2.data() + (size_t)c * I, I, as2.data() + (size_t)c * (I / 64));
        }
        const int64_t Q = (H + 1) / 2;
#pragma omp parallel for num_threads(cm_threads()) schedule(static)
        for (int64_t t = 0; t < (int64_t)m * Q; ++t) {
            const int c = (int)(t / Q);
            cm_col_pair_row(a2.data() + (size_t)c * I, xs2.data() + (size_t)c * (I / 64), as2.data() + (size_t)c * (I / 64),
                            *ex[3 * cmp[c] + 2], 2 * (t % Q), y.data() + (size_t)c * H);
        }
    }
    if (before_combine) before_combine(arg);
    for (int e = 0, c = 0; e < n; ++e) {  // the combine: every expert in the given order, separate mul / add
        const float w = wts[e];
        const float* ye = (yg && yg[e]) ? yg[e] : y.data() + (size_t)(c++) * H;
        for (int64_t k = 0; k < H; ++k) out[k] += w * ye[k];
    }
    return true;
}

static inline float half_to_float(uint16_t h) { return _cvtsh_ss(h); }

bool cm_offsets_symmetric(const uint16_t* sc, const uint16_t* of, int64_t n) {
    if (!of) return false;
    for (int64_t i = 0; i < n; ++i)
        if (half_to_float(of[i]) != -8.f * half_to_float(sc[i])) return false;
    return true;
}

// AG2-L1b (results/step5/PREREG_AG2L1.md): blocks of 32 columns, qw read row-wise (contiguous in n) and unpacked into
// a per-block column buffer, then packed per column; OpenMP over blocks. Same bytes as the per-column walk
// (test_layout_ref), which read qw with a stride of N words per k / 8 step.
void cm_to_cpu_layout(const int32_t* qw, const uint16_t* sc, const uint16_t* of, int64_t K, int64_t N, int64_t group,
                      uint8_t* w, uint16_t* s, uint16_t* o) {
    static const int slot[8] = {0, 2, 4, 6, 1, 3, 5, 7};  // pack_w4: value k of a word sits in nibble slot[k]
    const int64_t G = K / group, NBK = 32;
#pragma omp parallel for num_threads(cm_threads()) schedule(dynamic)
    for (int64_t n0 = 0; n0 < N; n0 += NBK) {
        const int64_t nn = std::min(NBK, N - n0);
        std::vector<uint8_t> q((size_t)NBK * K);  // q[c * K + k]: column n0 + c
        for (int64_t k8 = 0; k8 < K / 8; ++k8) {
            const int32_t* row = qw + k8 * N + n0;
            for (int64_t c = 0; c < nn; ++c) {
                const uint32_t word = (uint32_t)row[c];
                uint8_t* qc = q.data() + c * K + k8 * 8;
                for (int kk = 0; kk < 8; ++kk) qc[kk] = (uint8_t)((word >> (4 * slot[kk])) & 0xF);
            }
        }
        for (int64_t c = 0; c < nn; ++c) {
            const int64_t n = n0 + c;
            const uint8_t* qc = q.data() + c * K;
            for (int64_t b = 0; b < K / 32; ++b)
                for (int j = 0; j < 16; ++j) w[n * (K / 2) + b * 16 + j] = (uint8_t)(qc[b * 32 + j] | (qc[b * 32 + 16 + j] << 4));
            for (int64_t gi = 0; gi < G; ++gi) {
                s[n * G + gi] = sc[gi * N + n];
                if (o) o[n * G + gi] = of ? of[gi * N + n] : 0;  // no source offsets: 0 (fp16 +0)
            }
        }
    }
}

void cm_default_threads() {
    if (!std::getenv("OMP_NUM_THREADS")) omp_set_num_threads(std::max(1, omp_get_num_procs() / 2));
    g_cm_threads = omp_get_max_threads();  // F5: the ICV is per thread - pass the count explicitly in every region
}
