// O18b (kernels/carthage_attention.cu, N5 C2): the M <= 4 verify rows of one slot in one block per head
// (launch_decode_attention_rows) vs the fallback it replaces (launch_decode_attention, the same M rows) - byte-identical,
// at 2 / 3 / 4 rows ending at positions near 1K / 4K / 10K, D 64 / 128, the 7B's GQA (28 / 4) and others - and each
// row vs a one-row decode of it (M = 1 runs the grouped A1c kernel): byte-identical too, so verify == plain decode.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "engine_internal.h"

bool launch_decode_attention_rows(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                  const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                  cudaStream_t st);  // O18b (carthage_attention.cu; declared the same way in engine_bpts.cu)

#undef CK
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
template <class T> static T* up(const std::vector<T>& h) { T* p; CK(cudaMalloc(&p, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

int main() {
    std::mt19937 rng(1018);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int NS = 2, Tmax = 10300;
    int bad = 0, cases = 0, one_row = 0;
    for (int D : {64, 128})
        for (auto hk : std::vector<std::pair<int, int>>{{28, 4}, {16, 8}, {12, 2}}) {
            const int H = hk.first, KVH = hk.second, K = H * D;
            const size_t cn = (size_t)NS * KVH * Tmax * D;
            std::vector<__half> kc(cn), vc(cn), q((size_t)4 * K);
            for (auto& x : kc) x = __float2half(nd(rng));
            for (auto& x : vc) x = __float2half(nd(rng));
            for (auto& x : q) x = __float2half(nd(rng) * 1.5f);
            __half *dk = up(kc), *dv = up(vc), *dq = up(q);
            std::vector<__half> zo((size_t)4 * K);
            __half *oA = up(zo), *oB = up(zo);
            const float scale = 1.f / sqrtf((float)D);
            for (int T : {1024, 4096, 10240})
                for (int M : {2, 3, 4}) {
                    std::vector<int64_t> sl(M, 1), ps(M);
                    for (int r = 0; r < M; ++r) ps[r] = T - M + r;  // a verification: consecutive positions of one slot
                    int64_t *ds = up(sl), *dp = up(ps);
                    const size_t n = (size_t)M * K;
                    CK(cudaMemset(oA, 0, n * 2)); CK(cudaMemset(oB, 0xff, n * 2));
                    if (!launch_decode_attention(dq, dk, dv, ds, dp, oA, M, H, KVH, Tmax, D, scale, 0) ||
                        !launch_decode_attention_rows(dq, dk, dv, ds, dp, oB, M, H, KVH, Tmax, D, scale, 0)) {
                        printf("refused D %d M %d\n", D, M); return 1;
                    }
                    CK(cudaDeviceSynchronize());
                    const auto ra = down(oA, n), rb = down(oB, n);
                    ++cases;
                    if (memcmp(ra.data(), rb.data(), n * 2)) { printf("FAIL D %d H %d KVH %d T %d M %d\n", D, H, KVH, T, M); ++bad; }
                    for (int r = 0; r < M; ++r) {  // one-row decode of row r
                        CK(cudaMemset(oA, 0, (size_t)K * 2));
                        launch_decode_attention(dq + (size_t)r * K, dk, dv, ds + r, dp + r, oA, 1, H, KVH, Tmax, D, scale, 0);
                        CK(cudaDeviceSynchronize());
                        ++one_row;
                        if (memcmp(down(oA, (size_t)K).data(), rb.data() + (size_t)r * K, (size_t)K * 2)) {
                            printf("FAIL one-row D %d H %d KVH %d T %d M %d row %d\n", D, H, KVH, T, M, r); ++bad;
                        }
                    }
                    cudaFree(ds); cudaFree(dp);
                }
            for (void* p : {(void*)dk, (void*)dv, (void*)dq, (void*)oA, (void*)oB}) cudaFree(p);
        }
    {  // refusals: more than 4 rows, an unsupported head dim (nothing launched, the caller falls back). Buffers sized for
       // 5 rows at D 128, so a regressed refusal that launches stays in bounds and fails on its return value.
        const int H = 28, KVH = 4, D = 128;
        std::vector<__half> z5((size_t)NS * KVH * Tmax * D), q5((size_t)5 * H * D);
        std::vector<int64_t> s5(5, 1), p5(5, 100);
        __half *dk = up(z5), *dv = up(z5), *dq = up(q5), *o5 = up(q5);
        int64_t *ds5 = up(s5), *dp5 = up(p5);
        if (launch_decode_attention_rows(dq, dk, dv, ds5, dp5, o5, 5, H, KVH, Tmax, D, 0.1f, 0) ||
            launch_decode_attention_rows(dq, dk, dv, ds5, dp5, o5, 2, H, KVH, Tmax, 96, 0.1f, 0)) {
            printf("FAIL accepted an unsupported launch\n"); ++bad;
        }
        CK(cudaDeviceSynchronize());
        for (void* p : {(void*)dk, (void*)dv, (void*)dq, (void*)o5, (void*)ds5, (void*)dp5}) cudaFree(p);
    }
    printf("O18b rows vs the M-row fallback and vs one-row decodes: %d / %d cases fail\n", bad, cases + one_row);
    return bad ? 1 : 0;
}
