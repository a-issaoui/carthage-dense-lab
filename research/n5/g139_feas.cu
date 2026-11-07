// N5 G139's feasibility gates (D12's 95% target): can a persistent kernel stream a decode token's weights at >= 95% of
// the GPU's read bandwidth across the layer boundaries a kernel-per-operator engine pays a launch for?
//   build/g139_feas barrier [iters]            one cooperative grid's grid.sync() cost (us per barrier)
//   build/g139_feas chain MODEL_SHAPES [reps]  a toy W4 decode token: the GEMV chain of every layer (q/k/v, o, gate/up,
//                                              down; shapes from argv) three ways: one kernel per stage in a CUDA graph
//                                              (the engine's structure), one persistent kernel with a grid barrier
//                                              between stages, and the same with the next stage's first weight lines
//                                              prefetched into L2 before each barrier
// Prints one JSON line. Each GEMV runs qgemv2_body's one-row loop structure (32 columns per block, 8 K-warps, one
// 64-wide group per step, a per-group fp16 scale) on random data: the toy measures bytes and time, not values.
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace cg = cooperative_groups;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "g139_feas: %s: %s\n", #x, cudaGetErrorString(e_));             \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

constexpr int KS = 8, GROUP = 64, WPG = GROUP / 8;  // K-warps per block, the quant group, words (8 nibbles) per group

struct Stage {
    const uint32_t* qw;   // [K / 8][N] words, 8 four-bit codes along K each
    const __half* sc;     // [K / 64][N]
    const int32_t* a;     // [K / 4] int8 activations, 4 per word
    int8_t* y;            // [N] the next stage's activations
    int N, K;
};

// one 32-column tile of a one-row W4 GEMV, qgemv2_body's loop shape (group g = ty, ty + KS, ...)
__device__ __forceinline__ void tile(const Stage& s, int t, float (*red)[32]) {
    const int lane = threadIdx.x, ty = threadIdx.y, col = t * 32 + lane;
    float acc = 0.f;
    if (col < s.N)
        for (int g = ty; g < s.K / GROUP; g += KS) {
            int isum = 0;
#pragma unroll
            for (int j = 0; j < WPG; ++j) {
                const uint32_t x = s.qw[(size_t)(g * WPG + j) * s.N + col];
                const int lo = (int)(x & 0x0f0f0f0fu), hi = (int)((x >> 4) & 0x0f0f0f0fu);
                isum = __dp4a(lo, s.a[2 * (g * WPG + j)], isum);
                isum = __dp4a(hi, s.a[2 * (g * WPG + j) + 1], isum);
            }
            acc = fmaf(__half2float(s.sc[(size_t)g * s.N + col]), (float)isum, acc);
        }
    red[ty][lane] = acc;
    __syncthreads();
    if (ty == 0 && col < s.N) {
        float v = 0.f;
        for (int k = 0; k < KS; ++k) v += red[k][lane];
        s.y[col] = (int8_t)max(-127, min(127, __float2int_rn(v * 1e-3f)));
    }
    __syncthreads();
}

__global__ void __launch_bounds__(32 * KS) stage_kernel(Stage s) {
    __shared__ float red[KS][32];
    tile(s, blockIdx.x, red);
}

// the next stage's first weight lines of this block's first tile, into L2 (sm_75 has no cp.async): lines [0, lines)
__device__ __forceinline__ void prefetch_next(const Stage& s, int lines) {
    const int t = blockIdx.x, words = s.K / 8;
    if (t * 32 >= s.N) return;
    for (int w = threadIdx.y * 32 + threadIdx.x; w < min(lines, words); w += 32 * KS)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(s.qw + (size_t)w * s.N + t * 32));
}

__global__ void __launch_bounds__(32 * KS) chain_kernel(const Stage* st, int n, int pf_lines) {
    __shared__ float red[KS][32];
    cg::grid_group grid = cg::this_grid();
    for (int i = 0; i < n; ++i) {
        const Stage s = st[i];
        for (int t = blockIdx.x; t * 32 < s.N; t += gridDim.x) tile(s, t, red);
        if (i + 1 == n) break;  // no barrier after the last stage: nothing consumes it (Codex r3 #2)
        if (pf_lines) prefetch_next(st[i + 1], pf_lines);
        grid.sync();
    }
}

__global__ void __launch_bounds__(32 * KS) barrier_kernel(int iters) {
    cg::grid_group grid = cg::this_grid();
    for (int i = 0; i < iters; ++i) grid.sync();
}

template <class F>
static double median_ms(F run, int reps) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    run();
    CK(cudaDeviceSynchronize());
    std::vector<double> v;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a));
        run();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, a, b));
        v.push_back(ms);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static int coresident(const void* k, int sms) {
    int n = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, 32 * KS, 0));
    return n * sms;
}

// the read ceiling measured in-process (build/membw's read kernel shape): the denominator of the shares
__global__ void read_kernel(const float4* __restrict__ p, size_t n, float* sink) {
    float acc = 0.f;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = p[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1234.5f) *sink = acc;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: g139_feas barrier [iters] | chain N1xK1,N2xK2,... LAYERS [PF_LINES] [reps]\n");
        return 2;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    if (!prop.cooperativeLaunch) {
        std::fprintf(stderr, "g139_feas: this device has no cooperative launch\n");
        return 2;
    }
    const int sms = prop.multiProcessorCount;
    const dim3 block(32, KS);
    if (!std::strcmp(argv[1], "barrier")) {
        int iters = argc > 2 ? std::atoi(argv[2]) : 10000;
        const int grid = coresident((const void*)barrier_kernel, sms);
        for (const int g : {sms, 2 * sms, grid}) {
            if (g > grid) continue;
            void* args[] = {&iters};
            const double ms = median_ms([&] { CK(cudaLaunchCooperativeKernel((const void*)barrier_kernel, g, block, args)); }, 11);
            std::printf("{\"mode\": \"barrier\", \"blocks\": %d, \"sms\": %d, \"iters\": %d, \"us_per_barrier\": %.4f}\n", g,
                        sms, iters, ms * 1e3 / iters);
        }
        return 0;
    }
    if (std::strcmp(argv[1], "chain") || argc < 4) {
        std::fprintf(stderr, "g139_feas: unknown mode\n");
        return 2;
    }
    std::vector<std::pair<int, int>> shapes;  // (N, K) per stage of one layer
    for (char* p = std::strtok(argv[2], ","); p; p = std::strtok(nullptr, ",")) {
        int n = 0, k = 0;
        if (std::sscanf(p, "%dx%d", &n, &k) != 2 || n <= 0 || k <= 0 || k % GROUP) {
            std::fprintf(stderr, "g139_feas: a stage is NxK with K a multiple of %d, got %s\n", GROUP, p);
            return 2;
        }
        shapes.push_back({n, k});
    }
    const int layers = std::atoi(argv[3]);
    const int pf_arg = argc > 4 ? std::atoi(argv[4]) : -1;  // -1: derived from the measured barrier below
    const int reps = argc > 5 ? std::atoi(argv[5]) : 21;
    int maxn = 0, maxk = 0;
    for (auto [n, k] : shapes) maxn = std::max(maxn, n), maxk = std::max(maxk, k);
    // weights: one buffer per stage instance, so nothing stays in L2 across stages (a token's weights >> L2)
    std::vector<Stage> st;
    std::vector<void*> bufs;
    double bytes = 0;
    int8_t* act[2];
    CK(cudaMalloc(&act[0], std::max(maxn, maxk)));
    CK(cudaMalloc(&act[1], std::max(maxn, maxk)));
    CK(cudaMemset(act[0], 1, std::max(maxn, maxk)));
    CK(cudaMemset(act[1], 1, std::max(maxn, maxk)));
    for (int l = 0; l < layers; ++l)
        for (auto [n, k] : shapes) {
            uint32_t* qw;
            __half* sc;
            const size_t wb = (size_t)n * k / 2, sb = (size_t)n * (k / GROUP) * 2;
            CK(cudaMalloc(&qw, wb));
            CK(cudaMalloc(&sc, sb));
            CK(cudaMemset(qw, 0x37, wb));
            CK(cudaMemset(sc, 0x3c, sb));
            bufs.push_back(qw);
            bufs.push_back(sc);
            const int i = (int)st.size();
            st.push_back({qw, sc, (const int32_t*)act[i % 2], act[(i + 1) % 2], n, k});
            bytes += (double)(wb + sb);
        }
    const int n = (int)st.size();
    Stage* dst;
    CK(cudaMalloc(&dst, n * sizeof(Stage)));
    CK(cudaMemcpy(dst, st.data(), n * sizeof(Stage), cudaMemcpyHostToDevice));
    // the ceiling
    const size_t rb = 1024ull << 20;
    float4* rbuf;
    float* sink;
    CK(cudaMalloc(&rbuf, rb));
    CK(cudaMalloc(&sink, 4));
    CK(cudaMemset(rbuf, 0, rb));
    const int rblocks = sms * (prop.maxThreadsPerMultiProcessor / 256) * 4;
    const double read_gbs = rb / (median_ms([&] { read_kernel<<<rblocks, 256>>>(rbuf, rb / 16, sink); }, 11) * 1e-3) / 1e9;
    CK(cudaFree(rbuf));
    // 1. one kernel per stage, in a CUDA graph (the engine's launch structure)
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (const Stage& x : st) stage_kernel<<<(x.N + 31) / 32, block, 0, s>>>(x);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const double ms_graph = median_ms([&] { CK(cudaGraphLaunch(ge, s)); }, reps);
    auto gbs = [&](double ms) { return bytes / (ms * 1e-3) / 1e9; };
    std::printf("{\"mode\": \"chain\", \"stages\": %d, \"layers\": %d, \"bytes\": %.0f, \"read_gbs\": %.2f, "
                "\"graph\": {\"ms\": %.4f, \"gbs\": %.2f, \"share\": %.4f}, \"persistent\": [", n, layers, bytes,
                read_gbs, ms_graph, gbs(ms_graph), gbs(ms_graph) / read_gbs);
    // grid sync's cost grows with the blocks per SM (Zhang et al., IPDPS 2020) while bandwidth needs warps in flight:
    // every residency from 1 block per SM to the most the kernel can hold
    const int most = coresident((const void*)chain_kernel, sms) / sms;
    for (int bps = 1; bps <= most; ++bps) {
        int grid = bps * sms, iters = 2000;
        void* bargs[] = {&iters};
        const double us_bar = median_ms([&] { CK(cudaLaunchCooperativeKernel((const void*)barrier_kernel, grid, block, bargs)); },
                                        11) * 1e3 / iters;
        // the prefetch budget: what DRAM delivers while one barrier runs, per block, in 128-byte lines (GB/s x us = KB)
        const int pf_derived = std::max(1, (int)(read_gbs * 1e3 * us_bar / grid / 128.0));
        const int pf = pf_arg >= 0 ? pf_arg : pf_derived;
        auto persistent = [&](int lines) {
            int nn = n, ll = lines;
            void* args[] = {&dst, &nn, &ll};
            return median_ms([&] { CK(cudaLaunchCooperativeKernel((const void*)chain_kernel, grid, block, args)); }, reps);
        };
        const double ms_bar = persistent(0), ms_pf = persistent(pf);
        std::printf("%s{\"blocks_per_sm\": %d, \"us_per_barrier\": %.4f, \"pf_lines\": %d, "
                    "\"plain\": {\"ms\": %.4f, \"gbs\": %.2f, \"share\": %.4f}, "
                    "\"pf\": {\"ms\": %.4f, \"gbs\": %.2f, \"share\": %.4f}}", bps > 1 ? ", " : "", bps, us_bar, pf,
                    ms_bar, gbs(ms_bar), gbs(ms_bar) / read_gbs, ms_pf, gbs(ms_pf), gbs(ms_pf) / read_gbs);
    }
    std::printf("]}\n");
    for (void* p : bufs) CK(cudaFree(p));
    return 0;
}
