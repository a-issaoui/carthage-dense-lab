// X5 L-CR (CPU only, no GPU): time the 7B's CPU low-plane residual for one verify pass of M rows over 20 layers
// (the uncached layers at LO 240) with the Qwen2.5-7B shapes, synthetic plane bits (the LUT kernel has no
// data-dependent control flow), for the production kernel (native/cpu_residual.cpp) and the row-chunked variant
// (research/x5/lcr_variant.inc, MC = 2 / 3 / 4); checks every variant's output is bit-identical to production.
//   g++ -O3 -mavx2 -mfma -mf16c -ffp-contract=off -fopenmp -std=c++17 -o build/lcr_bench research/x5/lcr_bench.cpp
//   OMP_NUM_THREADS=10 OMP_WAIT_POLICY=ACTIVE build/lcr_bench "1 4 5 8 12 16" [reps]
#include "../../native/cpu_residual.cpp"
#include "lcr_variant.inc"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>

struct Lin { int N, K; std::vector<uint8_t> lo; std::vector<uint16_t> s; };

int main(int argc, char** argv) {
    std::vector<int> Ms;
    std::istringstream ms(argc > 1 ? argv[1] : "1 4 5 8 12 16");
    for (int m; ms >> m;) Ms.push_back(m);
    const int reps = argc > 2 ? atoi(argv[2]) : 5, L = 20, H = 3584, I = 18944;
    const int shp[7][2] = {{H, H}, {512, H}, {512, H}, {H, H}, {I, H}, {I, H}, {H, I}};  // q k v o gate up down (N, K)
    std::mt19937 rng(1);
    std::vector<Lin> lin;
    for (int l = 0; l < L; ++l)
        for (auto& sp : shp) {
            Lin a{sp[0], sp[1], std::vector<uint8_t>((size_t)sp[0] * sp[1] / 8), std::vector<uint16_t>((size_t)sp[0] * (sp[1] / 128))};
            for (auto& b : a.lo) b = (uint8_t)rng();
            for (auto& v : a.s) v = (uint16_t)(0x2000 + (rng() & 0x0FFF));  // positive normal fp16 scales
            lin.push_back(std::move(a));
        }
    for (int M : Ms) {
        std::vector<int8_t> xh((size_t)M * H), xi((size_t)M * I);
        for (auto& v : xh) v = (int8_t)rng();
        for (auto& v : xi) v = (int8_t)rng();
        std::vector<float> xsh((size_t)M * H / 64, 0.01f), xsi((size_t)M * I / 64, 0.01f);
        std::vector<uint8_t> tlh((size_t)M * H / 4 * 16), thh(tlh.size()), tli((size_t)M * I / 4 * 16), thi(tli.size());
        std::vector<float> y((size_t)M * I), yr((size_t)M * I);
        auto run = [&](int var, bool check) {
            double t0 = 0;
            size_t bad = 0;
            for (int r = 0; r < reps + 1; ++r) {
                const auto a = std::chrono::steady_clock::now();
                for (int l = 0; l < L; ++l)
                    for (int j = 0; j < 7; ++j) {
                        Lin& w = lin[(size_t)l * 7 + j];
                        const bool big = w.K == I;
                        if (j == 0 || j == 3 || j == 4 || j == 6) {  // the engine builds tables once per input
                            if (big) carthage::residual_tables(xi.data(), M, I, tli.data(), thi.data());
                            else carthage::residual_tables(xh.data(), M, H, tlh.data(), thh.data());
                        }
                        const uint8_t *tl = big ? tli.data() : tlh.data(), *th = big ? thi.data() : thh.data();
                        const float* xs = big ? xsi.data() : xsh.data();
                        switch (var) {
                            case 0: carthage::residual_gemv(w.lo.data(), w.s.data(), w.N, w.K, M, tl, th, xs, y.data()); break;
                            case 2: lcrv::residual_gemv<2>(w.lo.data(), w.s.data(), w.N, w.K, M, tl, th, xs, y.data()); break;
                            case 3: lcrv::residual_gemv<3>(w.lo.data(), w.s.data(), w.N, w.K, M, tl, th, xs, y.data()); break;
                            default: lcrv::residual_gemv<4>(w.lo.data(), w.s.data(), w.N, w.K, M, tl, th, xs, y.data()); break;
                        }
                        if (check && r == 0 && l == L - 1) {  // compare the last layer's outputs with production's
                            carthage::residual_gemv(w.lo.data(), w.s.data(), w.N, w.K, M, tl, th, xs, yr.data());
                            for (size_t i = 0; i < (size_t)M * w.N; ++i) bad += memcmp(&y[i], &yr[i], 4) != 0;
                        }
                    }
                const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
                if (r > 0) t0 += dt;  // the first rep is a warm-up
            }
            printf("M %2d kernel %-5s %7.2f ms per pass%s\n", M, var ? ("MC" + std::to_string(var)).c_str() : "prod",
                   t0 / reps, check ? (bad ? "  OUTPUT DIFFERS" : "  bit-identical") : "");
            fflush(stdout);
        };
        for (int var : {0, 2, 3, 4, 0}) run(var, var != 0);
    }
    return 0;
}
