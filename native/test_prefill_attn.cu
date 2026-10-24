// PA1 (2026-10-11): prefill_attention_kernel (row tiles) vs decode_attention_kernel (one block per head x row, the M > 1
// path the prefill used) - outputs byte for byte. Every head_dim, GQA 1 / 2 / 6, 17..512 rows, chunks at an offset
// (rows attend to earlier chunks), tiles mixing two sequences, softcap on / off.
//   make build/test_prefill_attn
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

bool launch_decode_attention_ext(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                 const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                 int window, float softcap, cudaStream_t st);
bool launch_prefill_attention(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                              const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                              int window, float softcap, cudaStream_t st);
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
template <class T> static T* up(const std::vector<T>& h) { T* p; CK(cudaMalloc(&p, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }

int main() {
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int Tmax = 1024, NS = 2;
    int bad = 0, cases = 0;
    for (int D : {32, 64, 96, 128, 160, 192, 256})
        for (auto hk : std::vector<std::pair<int, int>>{{16, 8}, {12, 2}, {8, 8}, {28, 4}})  // {28, 4}: Qwen2.5-7B (PF-B)
            for (int M : {17, 24, 63, 200, 512})
                for (int mode = 0; mode < 3; ++mode) {  // 0: one sequence from 0; 1: chunk at offset 300; 2: two sequences interleaved
                    if (mode == 1 && M + 300 > Tmax) continue;
                    for (float cap : {0.f, 30.f}) {
                        if (cap > 0.f && (M != 63 || D != 128)) continue;  // softcap: a few shapes
                        const int H = hk.first, KVH = hk.second;
                        std::vector<__half> kv((size_t)NS * KVH * Tmax * D), qh((size_t)M * H * D);
                        for (auto& x : kv) x = __float2half(nd(rng));
                        for (auto& x : qh) x = __float2half(nd(rng) * 2.f);
                        __half *k = up(kv), *q = up(qh);
                        for (auto& x : kv) x = __float2half(nd(rng));
                        __half* v = up(kv);
                        std::vector<int64_t> sl(M), ps(M);
                        for (int i = 0; i < M; ++i) {
                            if (mode == 2) { sl[i] = i % 2; ps[i] = i / 2 + (i % 2) * 37; }
                            else { sl[i] = 1; ps[i] = (mode == 1 ? 300 : 0) + i; }
                        }
                        int64_t *ds = up(sl), *dp = up(ps);
                        std::vector<__half> z((size_t)M * H * D);
                        __half *oA = up(z), *oB = up(z);
                        launch_decode_attention_ext(q, k, v, ds, dp, oA, M, H, KVH, Tmax, D, 0.09f, 0, cap, 0);
                        if (!launch_prefill_attention(q, k, v, ds, dp, oB, M, H, KVH, Tmax, D, 0.09f, 0, cap, 0)) { printf("refused\n"); return 1; }
                        CK(cudaDeviceSynchronize());
                        std::vector<__half> a(z.size()), b(z.size());
                        CK(cudaMemcpy(a.data(), oA, a.size() * 2, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(b.data(), oB, b.size() * 2, cudaMemcpyDeviceToHost));
                        if (memcmp(a.data(), b.data(), a.size() * 2)) {
                            size_t nd_ = 0; for (size_t i = 0; i < a.size(); ++i) nd_ += memcmp(&a[i], &b[i], 2) != 0;
                            ++bad; if (bad <= 8) printf("FAIL D %d H %d KVH %d M %d mode %d cap %g: %zu / %zu outputs differ\n", D, H, KVH, M, mode, cap, nd_, a.size());
                        }
                        ++cases;
                        for (void* p : {(void*)k, (void*)q, (void*)v, (void*)ds, (void*)dp, (void*)oA, (void*)oB}) cudaFree(p);
                    }
                }
    printf("prefill row tiles vs per-row decode kernel: %d / %d cases differ\n", bad, cases);
    return bad ? 1 : 0;
}
