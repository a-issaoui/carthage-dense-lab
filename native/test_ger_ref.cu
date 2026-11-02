// X5 GER: launch_ger (the CPU residual's arithmetic on the GPU, native/bpts.cu) vs the CPU residual itself
// (native/cpu_residual.cpp residual_tables + residual_gemv) - fp32 outputs byte for byte, every row count 1..16, the
// 7B's linear shapes (N x K) and random planes, activations and scales (activation scales over 6 decades).
//   make build/test_ger_ref
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

void launch_ger(const uint8_t* lut, const int32_t* a, const float* xs, const __half* scales, float* y, int M, int N,
                int K, cudaStream_t st);
namespace carthage {
void residual_tables(const int8_t* x, int M, int K, uint8_t* tl, uint8_t* th);
void residual_gemv(const uint8_t* lo, const uint16_t* s16, int N, int K, int M, const uint8_t* tl, const uint8_t* th,
                   const float* xs, float* y);
}

#define CK(x) do { if ((x) != cudaSuccess) { printf("CUDA error %s\n", #x); return 1; } } while (0)

int main() {
    std::mt19937 rng(7);
    const int shapes[][2] = {{512, 3584}, {3584, 3584}, {4608, 3584}, {18944, 3584}, {3584, 18944}};
    int cases = 0, bad = 0;
    for (auto& sp : shapes) {
        const int N = sp[0], K = sp[1], C = K / 64;
        std::vector<uint8_t> lut((size_t)N * K / 8);
        for (auto& b : lut) b = (uint8_t)rng();
        std::vector<__half> sc((size_t)(K / 128) * N);
        std::vector<uint16_t> s16(sc.size());
        std::uniform_real_distribution<float> us(1e-4f, 4e-2f);
        for (size_t i = 0; i < sc.size(); ++i) { sc[i] = __float2half(us(rng)); memcpy(&s16[i], &sc[i], 2); }
        uint8_t* dl; __half* ds; int32_t* da; float *dx, *dy;
        CK(cudaMalloc(&dl, lut.size())); CK(cudaMalloc(&ds, sc.size() * 2));
        CK(cudaMalloc(&da, (size_t)16 * K)); CK(cudaMalloc(&dx, (size_t)16 * C * 4)); CK(cudaMalloc(&dy, (size_t)16 * N * 4));
        CK(cudaMemcpy(dl, lut.data(), lut.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ds, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
        for (int M = 1; M <= 16; ++M) {
            std::vector<int8_t> x((size_t)M * K);
            for (auto& v : x) v = (int8_t)(rng() % 255 - 127);
            std::vector<float> xs((size_t)M * C);
            std::uniform_real_distribution<float> ue(-6.f, 0.f);
            for (auto& v : xs) v = std::pow(10.f, ue(rng));
            std::vector<uint8_t> tl((size_t)M * K / 4 * 16), th(tl.size());
            std::vector<float> yc((size_t)M * N), yg(yc.size());
            carthage::residual_tables(x.data(), M, K, tl.data(), th.data());
            carthage::residual_gemv(lut.data(), s16.data(), N, K, M, tl.data(), th.data(), xs.data(), yc.data());
            CK(cudaMemcpy(da, x.data(), x.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice));
            launch_ger(dl, da, dx, ds, dy, M, N, K, 0);
            CK(cudaMemcpy(yg.data(), dy, yg.size() * 4, cudaMemcpyDeviceToHost));
            ++cases;
            if (memcmp(yc.data(), yg.data(), yc.size() * 4)) {
                size_t i = 0;
                while (!memcmp(&yc[i], &yg[i], 4)) ++i;
                printf("DIFFER N %d K %d M %d at %zu: cpu %.9g gpu %.9g\n", N, K, M, i, yc[i], yg[i]);
                ++bad;
            }
        }
        cudaFree(dl); cudaFree(ds); cudaFree(da); cudaFree(dx); cudaFree(dy);
    }
    printf("GER vs CPU residual: %d / %d cases differ\n", bad, cases);
    return bad ? 1 : 0;
}
