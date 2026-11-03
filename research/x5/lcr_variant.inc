// X5 L-CR variant (included by research/x5/lcr_bench.cpp): native/cpu_residual.cpp's residual_m with the rows
// processed in register-sized chunks of MC inside each (chunk c, column block nb) step, so the int16 accumulators
// of a chunk fit the 16 ymm registers for any M (the plane block, 256 bytes, stays in L1 across the chunks; its
// nibble indices are recomputed per chunk). Same integer sums and the same fp32 accumulation order per (m, n) as
// the original: bit-identical output.
namespace lcrv {

template <int MC>
static inline void block(const uint8_t* pb, const uint16_t* sc, int nb, int m0, int C, int c, int G4, const uint8_t* tl,
                         const uint8_t* th, const float* xs, float* acc_nb, int M) {
    const __m256i mask = _mm256_set1_epi8(0x0F), lo16 = _mm256_set1_epi16(0x00FF);
    __m256i ve[MC], vo[MC];
    for (int m = 0; m < MC; ++m) ve[m] = vo[m] = _mm256_setzero_si256();
    for (int g0 = 0; g0 < 16; g0 += 4) {
        __m256i idx[4];
        for (int q = 0; q < 4; ++q) {
            const __m128i raw = _mm_loadu_si128((const __m128i*)(pb + (g0 + q) * 16));
            idx[q] = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), mask);
        }
        for (int m = 0; m < MC; ++m) {
            __m256i sl = _mm256_setzero_si256(), sh = _mm256_setzero_si256();
            for (int q = 0; q < 4; ++q) {
                const size_t gi = (size_t)(m0 + m) * G4 + (size_t)c * 16 + g0 + q;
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
    const __m256 s0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(sc + nb * 32)));
    const __m256 s1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(sc + nb * 32 + 8)));
    const __m256 s2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(sc + nb * 32 + 16)));
    const __m256 s3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(sc + nb * 32 + 24)));
    for (int m = 0; m < MC; ++m) {
        const __m256i a0 = _mm256_unpacklo_epi16(ve[m], vo[m]), a1 = _mm256_unpackhi_epi16(ve[m], vo[m]);
        const __m256 xsc = _mm256_set1_ps(xs[(size_t)(m0 + m) * C + c]);
        float* ac = acc_nb + (size_t)(m0 + m) * 32;
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a0)));
        const __m256 c2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(a0, 1)));
        const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a1)));
        const __m256 c3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(a1, 1)));
        _mm256_storeu_ps(ac, _mm256_fmadd_ps(c0, _mm256_mul_ps(s0, xsc), _mm256_loadu_ps(ac)));
        _mm256_storeu_ps(ac + 8, _mm256_fmadd_ps(c1, _mm256_mul_ps(s1, xsc), _mm256_loadu_ps(ac + 8)));
        _mm256_storeu_ps(ac + 16, _mm256_fmadd_ps(c2, _mm256_mul_ps(s2, xsc), _mm256_loadu_ps(ac + 16)));
        _mm256_storeu_ps(ac + 24, _mm256_fmadd_ps(c3, _mm256_mul_ps(s3, xsc), _mm256_loadu_ps(ac + 24)));
    }
    (void)M;
}

template <int MC>
void residual_gemv(const uint8_t* lo, const uint16_t* s16, int N, int K, int M, const uint8_t* tl, const uint8_t* th,
                   const float* xs, float* y) {
    const int C = K / 64, NB = N / 32, G4 = K / 4;
#pragma omp parallel
    {
        const int T = omp_get_num_threads(), t = omp_get_thread_num();
        const int nb0 = (int)((long)NB * t / T), nb1 = (int)((long)NB * (t + 1) / T);
        std::vector<float> acc((size_t)(nb1 - nb0) * 32 * M, 0.f);
        for (int c = 0; c < C; ++c) {
            const uint16_t* sc = s16 + (size_t)(c / 2) * N;
            for (int nb = nb0; nb < nb1; ++nb) {
                const uint8_t* pb = lo + (((size_t)c * NB + nb) * 16) * 16;
                float* an = acc.data() + (size_t)(nb - nb0) * M * 32;
                int m0 = 0;
                for (; m0 + MC <= M; m0 += MC) block<MC>(pb, sc, nb, m0, C, c, G4, tl, th, xs, an, M);
                switch (M - m0) {
                    case 1: block<1>(pb, sc, nb, m0, C, c, G4, tl, th, xs, an, M); break;
                    case 2: if (MC > 2) block<2>(pb, sc, nb, m0, C, c, G4, tl, th, xs, an, M); break;
                    case 3: if (MC > 3) block<3>(pb, sc, nb, m0, C, c, G4, tl, th, xs, an, M); break;
                    case 4: if (MC > 4) block<4>(pb, sc, nb, m0, C, c, G4, tl, th, xs, an, M); break;
                    case 5: if (MC > 5) block<5>(pb, sc, nb, m0, C, c, G4, tl, th, xs, an, M); break;
                    default: break;
                }
            }
        }
        for (int nb = nb0; nb < nb1; ++nb)
            for (int m = 0; m < M; ++m)
                std::memcpy(y + (size_t)m * N + nb * 32, acc.data() + ((size_t)(nb - nb0) * M + m) * 32, 32 * sizeof(float));
    }
}

}  // namespace lcrv
