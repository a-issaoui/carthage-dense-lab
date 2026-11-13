// N5 G289: launch_rebuild_w4 (native/bpts.cu) against a host oracle that is the pre-G289 per-code loop verbatim, bit for
// bit, on both low-plane layouts (the streamed host-LUT layout and VRAM-cached words, each packed by the oracle itself).
// Shapes: every 7B matrix (N 512 / 3584 / 4608 / 18944, K 3584 / 18944) plus small edges; data: random and fixed patterns
// (zeros, ones, 0x55 / 0xAA alternation, single bits). Prints one line per case and "N cases"; exit 1 on any mismatch.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

void launch_rebuild_w4(const uint32_t* plane, const uint8_t* lo_lut, const uint32_t* lo_w, uint32_t* w4, int N, int K,
                       cudaStream_t st);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s\n", cudaGetErrorString(e_)); return 2; } } while (0)

namespace {

// the low bit of code (blk, kk) of column n from the LUT layout [K/64][N/32][16][16] (pre-G289 indexing, verbatim)
int lut_bit(const std::vector<uint8_t>& lut, int N, int n, int blk, int kk) {
    const int k = blk * 32 + kk, c = k / 64, g = (k % 64) / 4, i = k % 4;
    const int NB = N / 32, nb = n / 32, jj = n % 32;
    const uint8_t byte = lut[(((size_t)c * NB + nb) * 16 + g) * 16 + (jj % 16)];
    return (byte >> ((jj < 16 ? 0 : 4) + i)) & 1;
}

// the pre-G289 kernel body for one (n, blk), with the low bit given per code
void oracle(const std::vector<uint32_t>& plane, int N, int n, int blk, const int lo[32], uint32_t out[4]) {
    const uint32_t U0 = plane[((size_t)blk * 3 + 0) * N + n], U1 = plane[((size_t)blk * 3 + 1) * N + n];
    const uint32_t V = plane[((size_t)blk * 3 + 2) * N + n];
    uint8_t q[32];
    for (int kk = 0; kk < 32; ++kk) {
        const int j = kk / 4, b = kk % 4;
        const uint32_t U = j < 4 ? U0 : U1;
        const int qhi = (int)(((U >> (8 * b + 2 * (j & 3))) & 3u) << 1 | ((V >> (8 * b + j)) & 1u));
        q[kk] = (uint8_t)(qhi * 2 + lo[kk]);
    }
    for (int w = 0; w < 4; ++w) {
        uint32_t v = 0;
        for (int b = 0; b < 4; ++b) v |= (uint32_t)(q[w * 8 + b] | (q[w * 8 + b + 4] << 4)) << (8 * b);
        out[w] = v;
    }
}

int run_case(int N, int K, int pattern, std::mt19937& g, int& bad) {
    const int blocks = K / 32;
    std::vector<uint32_t> plane((size_t)blocks * 3 * N);
    std::vector<uint8_t> lut((size_t)N * K / 8);
    auto word = [&]() -> uint32_t {
        switch (pattern) {
            case 0: return g();
            case 1: return 0u;
            case 2: return 0xFFFFFFFFu;
            case 3: return 0x55555555u;
            case 4: return 0xAAAAAAAAu;
            default: return 1u << (g() % 32);
        }
    };
    for (auto& v : plane) v = word();
    for (auto& b : lut) b = (uint8_t)word();
    // VRAM words packed by the oracle itself from the LUT's bits (bit 8 b + j of word [blk][n] = code (blk, 4 j + b))
    std::vector<uint32_t> low((size_t)blocks * N, 0u);
    for (int blk = 0; blk < blocks; ++blk)
        for (int n = 0; n < N; ++n)
            for (int kk = 0; kk < 32; ++kk)
                low[(size_t)blk * N + n] |= (uint32_t)lut_bit(lut, N, n, blk, kk) << (8 * (kk % 4) + kk / 4);
    uint32_t *dp = nullptr, *dw = nullptr, *dout = nullptr;
    uint8_t* dl = nullptr;
    CK(cudaMalloc(&dp, plane.size() * 4));
    CK(cudaMalloc(&dw, low.size() * 4));
    CK(cudaMalloc(&dl, lut.size()));
    CK(cudaMalloc(&dout, (size_t)blocks * 4 * N * 4));
    CK(cudaMemcpy(dp, plane.data(), plane.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, low.data(), low.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dl, lut.data(), lut.size(), cudaMemcpyHostToDevice));
    std::vector<uint32_t> got((size_t)blocks * 4 * N);
    for (int path = 0; path < 2; ++path) {  // 0: the LUT, 1: VRAM words
        CK(cudaMemset(dout, 0xCD, got.size() * 4));
        launch_rebuild_w4(dp, path == 0 ? dl : nullptr, path == 1 ? dw : nullptr, dout, N, K, nullptr);
        CK(cudaGetLastError());
        CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
        int miss = 0;
        for (int blk = 0; blk < blocks; ++blk)
            for (int n = 0; n < N; ++n) {
                int lo[32];
                for (int kk = 0; kk < 32; ++kk)
                    lo[kk] = path == 0 ? lut_bit(lut, N, n, blk, kk) : (int)((low[(size_t)blk * N + n] >> (8 * (kk % 4) + kk / 4)) & 1);
                uint32_t want[4];
                oracle(plane, N, n, blk, lo, want);
                for (int w = 0; w < 4; ++w)
                    if (got[((size_t)blk * 4 + w) * N + n] != want[w] && miss++ < 3)
                        std::printf("  N %d K %d pattern %d path %d n %d blk %d w %d: %08x vs %08x\n", N, K, pattern, path,
                                    n, blk, w, got[((size_t)blk * 4 + w) * N + n], want[w]);
            }
        std::printf("N %d K %d pattern %d %s: %s\n", N, K, pattern, path == 0 ? "lut" : "words", miss ? "MISMATCH" : "ok");
        bad += miss != 0;
    }
    cudaFree(dp);
    cudaFree(dw);
    cudaFree(dl);
    cudaFree(dout);
    return 0;
}

}  // namespace

int main() {
    std::mt19937 g(289);
    int bad = 0, cases = 0;
    const int shapes[][2] = {{32, 64}, {96, 128}, {512, 3584}, {3584, 3584}, {4608, 3584}, {18944, 3584}, {3584, 18944}};
    for (const auto& s : shapes)
        for (int pattern = 0; pattern < 6; ++pattern) {
            if (s[0] * (long)s[1] > 4608L * 3584 && pattern != 0) continue;  // the big shapes: random data only (time)
            if (run_case(s[0], s[1], pattern, g, bad)) return 2;
            cases += 2;
        }
    // the launcher's contract (G289 r1): N % 32 and K % 64, else refused before any launch
    for (const auto& s : {std::pair<int, int>{48, 64}, {32, 96}, {0, 64}}) {
        bool refused = false;
        try {
            launch_rebuild_w4(nullptr, nullptr, nullptr, nullptr, s.first, s.second, nullptr);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        std::printf("N %d K %d: %s\n", s.first, s.second, refused ? "refused" : "NOT REFUSED");
        bad += !refused;
    }
    std::printf("%d cases, %d mismatches\n", cases, bad);
    return bad ? 1 : 0;
}
