// BPTS CPU side (docs/BPTS_NATIVE.md): exact 1-bit low-plane residual for M <= 16 rows.
//   y[m][n] = sum_c xs[m][c] * s[c / 2][n] * sum_{k in 64-chunk c} x[m][k] * lo[n][k]
// s: the fp16 group scales (group 128 = 2 chunks; the old fp32 per-chunk `cs` tensor held the same values, PREREG_CS1)
// x: int8 activations exactly as the GPU quantizer wrote them ([M][K] bytes = its int32 [M][K/4]); xs: per-64-chunk
// scales. Split-nibble LUT kernel (benchmarks/e2_cpu_residual.cpp, measured 60-72 ms for a 7B plane at 2-5 rows with
// 12 threads): x = 16*x_h + x_l, one-byte tables per 4 activations, 4 groups summed in 8 bits, 2 int16 accumulators
// per row. Plane layout (tools/convert_bpts.py lo_plane): [K/64][N/32][16 groups][16 bytes].
#include <immintrin.h>
#include <omp.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace carthage {

// tl / th: [M][K/4][16] bytes (L in 0..60, H in -32..28)
// SIMD subset sums: table[pat] = sum over bits i of pat of x_i = sum_i (x_i broadcast AND mask_i), where mask_i
// has 0xFF in the patterns that contain bit i. ~11 SSE ops per table instead of 64 scalar ones (exact).
void residual_tables(const int8_t* x, int M, int K, uint8_t* tl, uint8_t* th) {
    alignas(16) static const uint8_t MASK[4][16] = {
        {0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255},
        {0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255},
        {0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255},
        {0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255}};
    const int G = K / 4;
#pragma omp parallel for schedule(static)
    for (int mg = 0; mg < M * G; ++mg) {
        const int m = mg / G, g = mg % G;
        const int8_t* xv = x + (size_t)m * K + g * 4;
        __m128i L = _mm_setzero_si128(), Hh = _mm_setzero_si128();
        for (int i = 0; i < 4; ++i) {
            const __m128i mk = _mm_load_si128((const __m128i*)MASK[i]);
            L = _mm_add_epi8(L, _mm_and_si128(_mm_set1_epi8((char)(xv[i] & 15)), mk));
            Hh = _mm_add_epi8(Hh, _mm_and_si128(_mm_set1_epi8((char)(xv[i] >> 4)), mk));
        }
        _mm_storeu_si128((__m128i*)(tl + (size_t)mg * 16), L);
        _mm_storeu_si128((__m128i*)(th + (size_t)mg * 16), Hh);
    }
}

template <int M>
static void residual_m(const uint8_t* lo, const uint16_t* s16, int N, int K, const uint8_t* tl, const uint8_t* th,
                       const float* xs, float* y) {
    const int C = K / 64, NB = N / 32, G4 = K / 4;
#pragma omp parallel
    {
        const int T = omp_get_num_threads(), t = omp_get_thread_num();
        const int nb0 = (int)((long)NB * t / T), nb1 = (int)((long)NB * (t + 1) / T);
        std::vector<float> acc((size_t)(nb1 - nb0) * 32 * M, 0.f);
        const __m256i mask = _mm256_set1_epi8(0x0F), lo16 = _mm256_set1_epi16(0x00FF);
        for (int c = 0; c < C; ++c) {
            const uint16_t* sc = s16 + (size_t)(c / 2) * N;
            for (int nb = nb0; nb < nb1; ++nb) {
                __m256i ve[M], vo[M];
                for (int m = 0; m < M; ++m) ve[m] = vo[m] = _mm256_setzero_si256();
                const uint8_t* pb = lo + (((size_t)c * NB + nb) * 16) * 16;
                for (int g0 = 0; g0 < 16; g0 += 4) {
                    __m256i idx[4];
                    for (int q = 0; q < 4; ++q) {
                        const __m128i raw = _mm_loadu_si128((const __m128i*)(pb + (g0 + q) * 16));
                        idx[q] = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), mask);
                    }
                    for (int m = 0; m < M; ++m) {
                        __m256i sl = _mm256_setzero_si256(), sh = _mm256_setzero_si256();
                        for (int q = 0; q < 4; ++q) {
                            const size_t gi = (size_t)m * G4 + (size_t)c * 16 + g0 + q;
                            const __m256i TL = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tl + gi * 16)));
                            const __m256i TH = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(th + gi * 16)));
                            sl = _mm256_add_epi8(sl, _mm256_shuffle_epi8(TL, idx[q]));
                            sh = _mm256_add_epi8(sh, _mm256_shuffle_epi8(TH, idx[q]));
                        }
                        const __m256i he = _mm256_srai_epi16(_mm256_slli_epi16(sh, 8), 8);
                        const __m256i ho = _mm256_srai_epi16(sh, 8);
                        ve[m] = _mm256_add_epi16(ve[m], _mm256_add_epi16(_mm256_slli_epi16(he, 4), _mm256_and_si256(sl, lo16)));
                        vo[m] = _mm256_add_epi16(vo[m], _mm256_add_epi16(_mm256_slli_epi16(ho, 4), _mm256_srli_epi16(sl, 8)));
                    }
                }
                const __m256 s0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(sc + nb * 32)));  // exact
                const __m256 s1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(sc + nb * 32 + 8)));
                const __m256 s2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(sc + nb * 32 + 16)));
                const __m256 s3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(sc + nb * 32 + 24)));
                for (int m = 0; m < M; ++m) {
                    const __m256i a0 = _mm256_unpacklo_epi16(ve[m], vo[m]), a1 = _mm256_unpackhi_epi16(ve[m], vo[m]);
                    const __m256 xsc = _mm256_set1_ps(xs[(size_t)m * C + c]);
                    float* ac = acc.data() + ((size_t)(nb - nb0) * M + m) * 32;
                    const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a0)));
                    const __m256 c2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(a0, 1)));
                    const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a1)));
                    const __m256 c3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(a1, 1)));
                    _mm256_storeu_ps(ac, _mm256_fmadd_ps(c0, _mm256_mul_ps(s0, xsc), _mm256_loadu_ps(ac)));
                    _mm256_storeu_ps(ac + 8, _mm256_fmadd_ps(c1, _mm256_mul_ps(s1, xsc), _mm256_loadu_ps(ac + 8)));
                    _mm256_storeu_ps(ac + 16, _mm256_fmadd_ps(c2, _mm256_mul_ps(s2, xsc), _mm256_loadu_ps(ac + 16)));
                    _mm256_storeu_ps(ac + 24, _mm256_fmadd_ps(c3, _mm256_mul_ps(s3, xsc), _mm256_loadu_ps(ac + 24)));
                }
            }
        }
        for (int nb = nb0; nb < nb1; ++nb)
            for (int m = 0; m < M; ++m)
                std::memcpy(y + (size_t)m * N + nb * 32, acc.data() + ((size_t)(nb - nb0) * M + m) * 32, 32 * sizeof(float));
    }
}

// y [M][N] fp32; tables from residual_tables() on the same input
void residual_gemv(const uint8_t* lo, const uint16_t* s16, int N, int K, int M, const uint8_t* tl, const uint8_t* th,
                   const float* xs, float* y) {
    if (M < 1 || M > 16 || N % 32 || K % 64) throw std::runtime_error("residual_gemv: needs M 1..16, N % 32, K % 64");  // F7
    switch (M) {
#define C(m) case m: residual_m<m>(lo, s16, N, K, tl, th, xs, y); return;
        C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15) C(16)
#undef C
        default: break;  // unreachable: M is checked above
    }
}

}  // namespace carthage
