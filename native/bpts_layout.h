// BPTS low-plane layout conversion (host, load time): the .cbin low plane (per 64-row chunk c, 32-column block nb, row
// group g of 4 rows, column j: one byte, bits 0..3 = rows 4g..4g+3 of column j, bits 4..7 = the same rows of column
// j + 16) -> the GPU word layout w[(k / 32) * N + n], bit 8 * (kk % 4) + kk / 4 for kk = k % 32.
// AG2-L1a (results/step5/PREREG_AG2L1.md): built a word at a time - for fixed (c, nb, gh = g / 8, j, half) the word
// w[(2c + gh) * N + nb * 32 + j + 16 * half] takes bit 8 i + g % 8 from bit 4 half + i of byte g, i.e. the 8 bytes'
// nibbles spread (bit i -> bit 8 i) and shifted by g % 8. Same words as the bit-by-bit loop (test_layout_ref).
#pragma once
#include <cstdint>
#include <vector>

inline std::vector<uint32_t> lo_to_gpu_words(const uint8_t* lo, int N, int K) {
    static constexpr uint32_t spread[16] = {0x0, 0x1, 0x100, 0x101, 0x10000, 0x10001, 0x10100, 0x10101, 0x1000000,
                                            0x1000001, 0x1000100, 0x1000101, 0x1010000, 0x1010001, 0x1010100, 0x1010101};
    std::vector<uint32_t> w((size_t)(K / 32) * N);
    const int NB = N / 32;
#pragma omp parallel for schedule(static)
    for (int c = 0; c < K / 64; ++c)
        for (int nb = 0; nb < NB; ++nb)
            for (int gh = 0; gh < 2; ++gh)
                for (int j = 0; j < 16; ++j) {
                    const uint8_t* b = lo + (((size_t)c * NB + nb) * 16 + gh * 8) * 16 + j;  // byte of g = gh * 8 + g8: b[g8 * 16]
                    uint32_t w0 = 0, w1 = 0;
                    for (int g8 = 0; g8 < 8; ++g8) {
                        w0 |= spread[b[g8 * 16] & 15] << g8;
                        w1 |= spread[b[g8 * 16] >> 4] << g8;
                    }
                    uint32_t* o = w.data() + (size_t)(2 * c + gh) * N + nb * 32 + j;
                    o[0] = w0;
                    o[16] = w1;
                }
    return w;
}
