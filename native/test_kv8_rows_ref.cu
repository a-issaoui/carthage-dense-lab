// N5 G208 stage 1, tests first (design I.2 "test_o18b_ref (family B)", C.4; tests_first.md): kv8-rows, the O18b
// row-sharing kernel with the KV8 loader (launch_decode_attention_rows_kv8, k8 = false: KV8V), equals
// decode_attention_kv8's M > 1 path (the fallback it replaces) and each row equals a one-row decode_attention_kv8
// (U = 4): byte-identical, 0 differing rows. M 2 / 3 / 4 consecutive rows of one slot ending at 64 / 1,024 / 10,239 /
// 10,240 / 10,241 / 13,696 (the cap, so the last row is at N - 1), D 64 / 128, (H, KVH) (28, 4) / (16, 8) / (12, 2),
// slots 0 / 2 of 3. Refusals: M 5, D 96, each checked alone (false, and a canaried output unchanged).
// Needs the stage-1 launcher; not in `make tests` until then.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "engine_internal.h"

// kernels/carthage_attention.cu, stage 1 (design C.4): mirrors launch_decode_attention_rows; M <= 4, one slot, D 64 / 128
bool launch_decode_attention_rows_kv8(const __half* q, const void* k, const void* v, const __half* ksc,
                                      const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out, int M,
                                      int H, int KVH, int Tmax, int D, float scale, bool k8, cudaStream_t st);

#undef CK
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
// exactly the vector's bytes (round 6 #1): no padding, so a write past the end is out of bounds for memcheck
template <class T> static T* up(const std::vector<T>& h) { T* p; CK(cudaMalloc(&p, h.size() * sizeof(T))); CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

int main() {
    std::mt19937 rng(2086);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    const int NS = 3, Tmax = 13696;
    int bad = 0, cases = 0, one_row = 0;
    for (int D : {64, 128})
        for (auto hk : std::vector<std::pair<int, int>>{{28, 4}, {16, 8}, {12, 2}}) {
            const int H = hk.first, KVH = hk.second, K = H * D, NG = D / KV8_GROUP;
            const size_t rows = (size_t)NS * KVH * Tmax;
            std::vector<__half> kc(rows * D), vs(rows * NG), q((size_t)4 * K);
            std::vector<int8_t> v8(rows * D);
            for (auto& x : kc) x = __float2half(nd(rng));
            for (auto& x : v8) x = (int8_t)code(rng);
            for (auto& x : vs) x = __float2half(0.02f + 0.01f * std::fabs(nd(rng)));
            for (auto& x : q) x = __float2half(nd(rng) * 1.5f);
            __half *dk = up(kc), *dvs = up(vs), *dq = up(q);
            int8_t* dv = up(v8);
            __half *oA = up(std::vector<__half>((size_t)4 * K)), *oB = up(std::vector<__half>((size_t)4 * K));
            const float scale = 1.f / sqrtf((float)D);
            for (int slot : {0, 2})
                for (int T : {64, 1024, 10239, 10240, 10241, Tmax})
                    for (int M : {2, 3, 4}) {
                        std::vector<int64_t> sl(M, slot), ps(M);
                        for (int r = 0; r < M; ++r) ps[r] = T - M + r;  // a verify pass: consecutive rows of one slot
                        int64_t *ds = up(sl), *dp = up(ps);
                        const size_t n = (size_t)M * K;
                        CK(cudaMemset(oA, 0, n * 2)); CK(cudaMemset(oB, 0xff, n * 2));
                        if (!launch_decode_attention_kv8(dq, dk, dv, nullptr, dvs, ds, dp, oA, M, H, KVH, Tmax, D, scale, 0, 0.f,
                                                         false, 0) ||
                            !launch_decode_attention_rows_kv8(dq, dk, dv, nullptr, dvs, ds, dp, oB, M, H, KVH, Tmax, D, scale,
                                                              false, 0)) {
                            printf("FAIL refused D %d H %d KVH %d M %d\n", D, H, KVH, M);
                            return 1;
                        }
                        CK(cudaDeviceSynchronize());
                        const auto ra = down(oA, n), rb = down(oB, n);
                        ++cases;
                        if (memcmp(ra.data(), rb.data(), n * 2)) { printf("FAIL kv8-rows vs kv8 M > 1: D %d H %d KVH %d T %d M %d\n", D, H, KVH, T, M); ++bad; }
                        for (int r = 0; r < M; ++r) {
                            CK(cudaMemset(oA, 0, (size_t)K * 2));
                            launch_decode_attention_kv8(dq + (size_t)r * K, dk, dv, nullptr, dvs, ds + r, dp + r, oA, 1, H, KVH, Tmax,
                                                        D, scale, 0, 0.f, false, 0);
                            CK(cudaDeviceSynchronize());
                            ++one_row;
                            if (memcmp(down(oA, (size_t)K).data(), rb.data() + (size_t)r * K, (size_t)K * 2)) {
                                printf("FAIL kv8-rows row %d vs one-row kv8: D %d H %d KVH %d T %d M %d\n", r, D, H, KVH, T, M);
                                ++bad;
                            }
                        }
                        CK(cudaFree(ds)); CK(cudaFree(dp));
                    }
            for (void* p : {(void*)dk, (void*)dvs, (void*)dq, (void*)dv, (void*)oA, (void*)oB}) CK(cudaFree(p));
        }
    {  // refusals (buffers sized for 5 rows at D 128, so a regressed refusal that launches stays in bounds)
        const int H = 28, KVH = 4, D = 128, T = 64;
        std::vector<__half> z((size_t)NS * KVH * T * D), q5((size_t)5 * H * D);
        __half *dk = up(z), *dvs = up(z), *dq = up(q5), *o5 = up(q5);
        int8_t* dv = up(std::vector<int8_t>(z.size()));
        int64_t *ds = up(std::vector<int64_t>(5, 0)), *dp = up(std::vector<int64_t>(5, 10));
        // each refusal separately: false, and the output (the launcher's only write; it has no scratch) still holds its
        // canary byte for byte after a device synchronize, so nothing was launched
        const size_t n5 = q5.size() * 2;
        for (int c = 0; c < 2; ++c) {
            const int M = c == 0 ? 5 : 2, Dc = c == 0 ? D : 96;
            CK(cudaMemset(o5, 0xA5, n5));
            CK(cudaDeviceSynchronize());
            if (launch_decode_attention_rows_kv8(dq, dk, dv, nullptr, dvs, ds, dp, o5, M, H, KVH, T, Dc, 0.1f, false, 0)) {
                printf("FAIL kv8-rows accepted an unsupported launch (M %d, D %d)\n", M, Dc);
                ++bad;
            }
            CK(cudaDeviceSynchronize());
            const auto h = down((const unsigned char*)o5, n5);
            for (unsigned char x : h)
                if (x != 0xA5) { printf("FAIL kv8-rows refusal (M %d, D %d) wrote its output\n", M, Dc); ++bad; break; }
        }
        for (void* p : {(void*)dk, (void*)dvs, (void*)dq, (void*)o5, (void*)dv, (void*)ds, (void*)dp}) CK(cudaFree(p));
    }
    printf("%s kv8-rows vs decode_attention_kv8 (M > 1 and one-row): %d / %d cases fail\n", bad ? "FAIL" : "PASS", bad,
           cases + one_row);
    return bad ? 1 : 0;
}
