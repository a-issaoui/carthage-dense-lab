// X5 VATT exactness: launch_verify_attention_kv1 must equal launch_decode_attention_kv1 (M > 1 path) bit for bit, on
// random fp16 Q / K / V, rows 2..16 from one or several slots at mixed positions, several head layouts and widths,
// with and without soft-capping.   make -f research/x5/Makefile build/x5_test_vatt && build/x5_test_vatt
#include "engine_internal.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>


int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    struct Case { int H, KVH, D, M, Tmax, slots; float softcap; };
    std::vector<Case> cases;
    for (int M : {2, 3, 5, 8, 9, 16})
        for (auto hk : {std::pair{12, 2}, {16, 8}, {14, 2}, {8, 8}})
            for (int D : {64, 128})
                for (int slots : {1, 3}) cases.push_back({hk.first, hk.second, D, M, 700, slots, 0.f});
    cases.push_back({16, 8, 256, 4, 300, 1, 50.f});
    cases.push_back({12, 2, 128, 16, 2100, 1, 0.f});
    int bad = 0;
    for (const Case& c : cases) {
        const size_t kv = (size_t)c.slots * c.KVH * c.Tmax * c.D, qn = (size_t)c.M * c.H * c.D;
        std::vector<__half> hq(qn), hk(kv), hv(kv);
        for (auto& x : hq) x = __float2half(nd(rng));
        for (auto& x : hk) x = __float2half(nd(rng));
        for (auto& x : hv) x = __float2half(nd(rng));
        std::vector<int64_t> sl(c.M), ps(c.M);
        const int start = (int)(rng() % (c.Tmax - c.M - 1));
        for (int r = 0; r < c.M; ++r) {
            sl[r] = c.slots == 1 ? 0 : (int64_t)(rng() % c.slots);
            ps[r] = c.slots == 1 ? start + r : (int64_t)(rng() % c.Tmax);  // verify rows, or a mixed batch
        }
        __half *q, *k, *v, *o1, *o2;
        int64_t *s, *p;
        float* part;
        CK(cudaMalloc(&q, qn * 2)); CK(cudaMalloc(&k, kv * 2)); CK(cudaMalloc(&v, kv * 2));
        CK(cudaMalloc(&o1, qn * 2)); CK(cudaMalloc(&o2, qn * 2));
        CK(cudaMalloc(&s, c.M * 8)); CK(cudaMalloc(&p, c.M * 8));
        CK(cudaMalloc(&part, (size_t)verify_attention_part_floats(c.H, c.D) * 4));
        CK(cudaMemcpy(q, hq.data(), qn * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(k, hk.data(), kv * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(v, hv.data(), kv * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(s, sl.data(), c.M * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(p, ps.data(), c.M * 8, cudaMemcpyHostToDevice));
        const float scale = 1.f / std::sqrt((float)c.D);
        const bool a = launch_decode_attention_kv1(q, k, v, s, p, o1, c.M, c.H, c.KVH, c.Tmax, c.D, scale, 0, c.softcap, 0);
        const bool b = launch_verify_attention_kv1(q, k, v, s, p, part, o2, c.M, c.H, c.KVH, c.Tmax, c.D, scale, 0, c.softcap, 0);
        CK(cudaDeviceSynchronize());
        std::vector<__half> r1(qn), r2(qn);
        CK(cudaMemcpy(r1.data(), o1, qn * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r2.data(), o2, qn * 2, cudaMemcpyDeviceToHost));
        const bool eq = a && b && std::memcmp(r1.data(), r2.data(), qn * 2) == 0;
        if (!eq) ++bad;
        std::printf("%s H %2d KVH %d D %3d M %2d slots %d softcap %.0f\n", eq ? "ok  " : "DIFF", c.H, c.KVH, c.D, c.M,
                    c.slots, c.softcap);
        cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(o1); cudaFree(o2); cudaFree(s); cudaFree(p); cudaFree(part);
    }
    std::printf("%s: %d / %zu cases differ\n", bad ? "FAIL" : "PASS", bad, cases.size());
    return bad ? 1 : 0;
}
