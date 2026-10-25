// Copied 2026-10-25 from the historical tree (bench/step5/u06h_probe.cu, read-only source); include path and Tmax
// adapted for this repository.
// U06H probe (results/step5/PREREG_U06H.md): is the 0.6B decode attention's fixed part a parallelism limit that splitting
// each head over P blocks removes? A microbenchmark, not the engine: the engine's decode_attention_kv1_kernel<4, 4>
// (KV1 layout, A1c U = 4, the M == 1 served path) vs a split variant in which head h runs on P blocks of 8 / P warps.
// Byte identity by construction: a warp's positions depend only on its GLOBAL warp index w (t = w, w + 8, ... in groups
// of U, stride 8 U - ATT_WARPS is unchanged), so every warp's (m, l, acc) is the original's; the per-warp states go to
// global scratch and the LAST block of the head (self-resetting ticket) runs the original merge in warp order w = 0..7.
// Output bytes are compared with the engine kernel's; timing = CUDA events, median of reps, steady state (no flush: the
// layer's K/V (2.36 MB at T 576) exceeds L2 anyway).
//   build/u06h_probe H KVH T [reps=400]      (0.6B: 16 8 576)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../kernels/carthage_attention.cu"  // the engine's exact kernel (single translation unit)

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

constexpr int EPL = 4, U = 4, D = EPL * 32;

template <int P>
__global__ void __launch_bounds__(32 * (ATT_WARPS / P)) split_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const int64_t* __restrict__ slot, const int64_t* __restrict__ pos, __half* __restrict__ out, int H, int KVH,
    int Tmax, float scale, float* __restrict__ scr, int* __restrict__ cnt) {
    constexpr int WPB = ATT_WARPS / P;
    const int h = blockIdx.x / P, part = blockIdx.x % P, qi = 0;
    const int kvh = h / (H / KVH);
    const int lane = threadIdx.x & 31, warp = part * WPB + (threadIdx.x >> 5);  // the GLOBAL warp index (0..7)
    const int T = (int)min((int64_t)Tmax, pos[qi] + 1);
    const int t0 = 0;  // no window on the served 0.6B
    const size_t base = ((size_t)slot[qi] * KVH + kvh) * Tmax * D;
    float qr[EPL], acc[EPL];
#pragma unroll
    for (int e = 0; e < EPL; ++e) {
        qr[e] = __half2float(q[(size_t)h * D + lane + 32 * e]) * scale;
        acc[e] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    const __half* kb = k + base;
    const __half* vb = v + base;
    // decode_attention_body's U > 1 path, PERM (KV1) loads - verbatim but for the warp index
    __half kc[U][EPL], vc[U][EPL];
#pragma unroll
    for (int j = 0; j < U; ++j) {
        const int t = t0 + warp + ATT_WARPS * j;
        kv_load<EPL, true>(kc[j], kb + (size_t)t * D, lane, t < T);
        kv_load<EPL, true>(vc[j], vb + (size_t)t * D, lane, t < T);
    }
    for (int t = t0 + warp; t < T; t += ATT_WARPS * U) {
        __half kn[U][EPL], vn[U][EPL];
#pragma unroll
        for (int j = 0; j < U; ++j) {
            const int tn = t + ATT_WARPS * (U + j);
            kv_load<EPL, true>(kn[j], kb + (size_t)tn * D, lane, tn < T);
            kv_load<EPL, true>(vn[j], vb + (size_t)tn * D, lane, tn < T);
        }
        float sj[U];
#pragma unroll
        for (int j = 0; j < U; ++j) {
            float s = 0.f;
#pragma unroll
            for (int e = 0; e < EPL; ++e) s += qr[e] * __half2float(kc[j][e]);
            sj[j] = s;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int j = 0; j < U; ++j) sj[j] += __shfl_xor_sync(0xffffffff, sj[j], o);
#pragma unroll
        for (int j = 0; j < U; ++j) {
            if (t + ATT_WARPS * j >= T) break;
            const float s = sj[j];
            const float m_new = fmaxf(m, s);
            const float corr = __expf(m - m_new);
            const float p = __expf(s - m_new);
            l = l * corr + p;
#pragma unroll
            for (int e = 0; e < EPL; ++e) acc[e] = acc[e] * corr + p * __half2float(vc[j][e]);
            m = m_new;
        }
#pragma unroll
        for (int j = 0; j < U; ++j)
#pragma unroll
            for (int e = 0; e < EPL; ++e) { kc[j][e] = kn[j][e]; vc[j][e] = vn[j][e]; }
    }
    // per-warp state -> scratch [h][w][2 + D]
    float* sw = scr + ((size_t)h * ATT_WARPS + warp) * (2 + D);
    if (lane == 0) { sw[0] = m; sw[1] = l; }
#pragma unroll
    for (int e = 0; e < EPL; ++e) sw[2 + lane + 32 * e] = acc[e];
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const bool last = atomicAdd(&cnt[h], 1) == P - 1;
        if (last) { atomicExch(&cnt[h], 0); __threadfence(); }
        s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    // the original merge, warp order 0..7, states read from scratch (L2)
    const float* sh = scr + (size_t)h * ATT_WARPS * (2 + D);
    float gm = -INFINITY;
#pragma unroll
    for (int w = 0; w < ATT_WARPS; ++w) gm = fmaxf(gm, __ldcg(sh + w * (2 + D)));
    float gl = 0.f;
#pragma unroll
    for (int w = 0; w < ATT_WARPS; ++w) {
        const float lw = __ldcg(sh + w * (2 + D) + 1);
        gl += (lw > 0.f) ? lw * __expf(__ldcg(sh + w * (2 + D)) - gm) : 0.f;
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.f;
#pragma unroll
        for (int w = 0; w < ATT_WARPS; ++w)
            if (__ldcg(sh + w * (2 + D) + 1) > 0.f) o += __ldcg(sh + w * (2 + D) + 2 + d) * __expf(__ldcg(sh + w * (2 + D)) - gm);
        out[(size_t)h * D + d] = __float2half(o / gl);
    }
}

static __half* rnd(size_t n, unsigned s) {
    std::vector<__half> h(n);
    for (auto& x : h) { s = s * 1664525u + 1013904223u; x = __float2half(((s >> 9) & 0xffff) / 65536.f - 0.5f); }
    __half* d;
    CK(cudaMalloc(&d, n * 2));
    CK(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
    return d;
}

template <class F>
static float time_us(F f, int reps) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 20; ++i) f();
    std::vector<float> v;
    for (int i = 0; i < reps; ++i) {
        CK(cudaEventRecord(a)); f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); v.push_back(ms * 1000.f);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    const int H = argc > 1 ? atoi(argv[1]) : 16, KVH = argc > 2 ? atoi(argv[2]) : 8, T = argc > 3 ? atoi(argv[3]) : 576;
    const int reps = argc > 4 ? atoi(argv[4]) : 400, Tmax = T > 2048 ? T : 2048;
    const float scale = 1.f / sqrtf((float)D);
    __half *q = rnd((size_t)H * D, 1), *k = rnd((size_t)KVH * Tmax * D, 2), *v = rnd((size_t)KVH * Tmax * D, 3);
    int64_t hs[2] = {0, T - 1};
    int64_t *slot, *pos;
    CK(cudaMalloc(&slot, 8)); CK(cudaMalloc(&pos, 8));
    CK(cudaMemcpy(slot, &hs[0], 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(pos, &hs[1], 8, cudaMemcpyHostToDevice));
    __half *o0, *o1;
    CK(cudaMalloc(&o0, (size_t)H * D * 2)); CK(cudaMalloc(&o1, (size_t)H * D * 2));
    float* scr; int* cnt;
    CK(cudaMalloc(&scr, (size_t)H * ATT_WARPS * (2 + D) * 4)); CK(cudaMalloc(&cnt, H * 4)); CK(cudaMemset(cnt, 0, H * 4));
    auto base = [&] { decode_attention_kv1_kernel<EPL, U><<<dim3(H, 1), 32 * ATT_WARPS>>>(q, k, v, slot, pos, o0, H, KVH, Tmax, scale, 0, 0.f); };
    base();
    CK(cudaDeviceSynchronize());
    std::vector<__half> r0((size_t)H * D), r1((size_t)H * D);
    CK(cudaMemcpy(r0.data(), o0, r0.size() * 2, cudaMemcpyDeviceToHost));
    const float tb = time_us(base, reps);
    printf("H %d KVH %d T %d: engine kernel (16 blocks x 8 warps) %.2f us\n", H, KVH, T, tb);
    int bad = 0;
    auto run = [&](auto P_) {
        constexpr int P = decltype(P_)::value;
        auto f = [&] { split_kernel<P><<<H * P, 32 * (ATT_WARPS / P)>>>(q, k, v, slot, pos, o1, H, KVH, Tmax, scale, scr, cnt); };
        CK(cudaMemset(o1, 0, r1.size() * 2));
        f();
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(r1.data(), o1, r1.size() * 2, cudaMemcpyDeviceToHost));
        const bool same = !memcmp(r0.data(), r1.data(), r0.size() * 2);
        bad += !same;
        const float ts = time_us(f, reps);
        std::vector<int> c(H);
        CK(cudaMemcpy(c.data(), cnt, H * 4, cudaMemcpyDeviceToHost));
        bool zero = true;
        for (int x : c) zero = zero && x == 0;
        bad += !zero;
        printf("  split P %d (%d blocks x %d warps): %.2f us  ratio %.3f  bytes identical %d  tickets reset %d\n", P, H * P,
               ATT_WARPS / P, ts, ts / tb, same, zero);
    };
    run(std::integral_constant<int, 2>());
    run(std::integral_constant<int, 4>());
    printf("U06H probe: %s\n", bad ? "FAIL (identity / ticket)" : "identity PASS");
    return bad ? 1 : 0;
}
