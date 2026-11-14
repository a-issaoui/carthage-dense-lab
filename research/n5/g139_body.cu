// N5 G139, Phase C (gate restated after queue 43 / 43b): the persistent decode chain on the ENGINE's GEMV body.
//   build/g139_body chain N1xK1,N2xK2,... LAYERS [reps]
//   build/g139_body stages N1xK1[:w8][:noff][:b],... LAYERS [reps]   (N5 G169) each stage alone: a CUDA graph of LAYERS
//                    launches of the engine's selected kernel over separate buffers, in the engine's tensor format (W4
//                    with offsets unless :noff, W8 without; :b a bias); prints per stage us per launch and GB/s
// A W4 decode token's GEMV chain (one-row, group 64; shapes from argv), each stage run by qgemv2_body from
// kernels/carthage_gemv_body.cuh with the engine's own selection (launch_qlinear, M = 1: NC = 1 when the 64-column grid
// is under 2 waves of SMs, then G164's PF depth 1 when it costs no residency; else NC = 2), three ways:
//   graph    one kernel per stage in a CUDA graph (the engine's launch structure);
//   sync     one cooperative persistent kernel, the stages' tiles strided over its grid, grid.sync() between stages;
//   split    the same with the split barrier (grid_group::barrier_arrive / barrier_wait): between arrive and wait a block
//            prefetches into L2 the next stage's weights of the first tile it will compute (weights do not depend on
//            the activations), bounded so the whole grid's prefetch fits in half the L2 (cudaDevAttrL2CacheSize).
// Gate (FIXES G139, restated by queue 43): the persistent arms must beat the graph by more than their barrier cost,
// and the split barrier must overlap it. Prints one JSON line. Random data: the toy measures bytes and time, not values.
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

#include "../../kernels/carthage_gemv_body.cuh"

namespace cg = cooperative_groups;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "g139_body: %s: %s\n", #x, cudaGetErrorString(e_));             \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

constexpr int GROUP = 64;

struct Stage {
    const uint32_t* qw;  // [K / 8][N]
    const __half* sc;    // [K / 64][N]
    const int32_t* a;    // [K / 4]
    const float* xs;     // [K / 64]
    const int32_t* asum; // [K / 64]
    __half* y;           // [N]
    int M, N, K, group;  // runtime, as the engine passes them (constants would change the body's code)
    int nc, pfd;         // the engine's selection for this shape
    int tiles;           // ceil(N / (32 nc))
};

// one tile of a stage through the body, the variant launch_qlinear would launch (M = 1), with the engine's arguments
__device__ __forceinline__ void run_tile(const Stage& s, int bx) {
    if (s.nc == 2)
        qgemv2_body<4, 1, 2, false>(s.a, s.xs, s.asum, s.qw, s.sc, nullptr, nullptr, s.y, s.M, s.N, s.K, s.group, bx);
    else if (s.pfd == 1)  // qgemv2_pf_kernel passes M = 1
        qgemv2_body<4, 1, 1, false, GEMV_KS, 1>(s.a, s.xs, s.asum, s.qw, s.sc, nullptr, nullptr, s.y, 1, s.N, s.K,
                                                s.group, bx);
    else
        qgemv2_body<4, 1, 1, false>(s.a, s.xs, s.asum, s.qw, s.sc, nullptr, nullptr, s.y, s.M, s.N, s.K, s.group, bx);
}

// the graph arm's kernels: carthage_qlinear.cu's qgemv2_kernel and qgemv2_pf_kernel, signature and body (their SASS is
// compared with the engine's symbols: research/n5/gpu_queue49.sh)
template <int BITS, int MM, int NC, bool FULL = false>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int M, int N, int K, int group) {
    qgemv2_body<BITS, MM, NC, FULL>(a, xs, asum, qw, scales, offsets, bias, y, M, N, K, group, blockIdx.x);
}
template <int BITS, int PFD>
__global__ void __launch_bounds__(32 * GEMV_KS) qgemv2_pf_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const __half* __restrict__ bias, __half* __restrict__ y, int N, int K, int group) {
    qgemv2_body<BITS, 1, 1, false, GEMV_KS, PFD>(a, xs, asum, qw, scales, offsets, bias, y, 1, N, K, group, blockIdx.x);
}

// the next stage's weights of tile blockIdx.x (the first this block computes there), word rows [0, rows), into L2
__device__ __forceinline__ void prefetch_next(const Stage& s, int rows) {
    const int c0 = blockIdx.x * 32 * s.nc;
    if (blockIdx.x >= s.tiles) return;
    const int width = min(32 * s.nc, s.N - c0), lines = (width * 4 + 127) / 128;  // 128-byte lines per word row
    for (int w = threadIdx.y * 32 + threadIdx.x; w < rows * lines; w += 32 * GEMV_KS)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(s.qw + (size_t)(w / lines) * s.N + c0 + (w % lines) * 32));
}

// MINB: __launch_bounds__'s blocks per SM. The persistent kernel holds every variant's body, so its registers are the
// largest body's plus the loop's (ptxas: ~102 at MINB 1, i.e. 2 blocks per SM where the graph's NC = 2 kernel has 4);
// MINB 3 caps them (65,536 / (3 x 256) = 85) to test whether residency or spills cost more
template <bool SPLIT, int MINB>
__global__ void __launch_bounds__(32 * GEMV_KS, MINB) chain_kernel(const Stage* st, int n, int pf_bytes) {
    cg::grid_group grid = cg::this_grid();
    for (int i = 0; i < n; ++i) {
        const Stage s = st[i];
        for (int t = blockIdx.x; t < s.tiles; t += gridDim.x) {
            run_tile(s, t);
            // the body's reduce buffer is reused by the next tile (one tile per block in the engine); after the last
            // one the stage barrier orders it (Codex G139 r1 #1: no extra block barrier per stage)
            if (t + (int)gridDim.x < s.tiles) __syncthreads();
        }
        if (i + 1 == n) break;  // nothing consumes the last stage
        if constexpr (SPLIT) {
            auto token = grid.barrier_arrive();
            const Stage& nx = st[i + 1];
            prefetch_next(nx, min(nx.K / 8, pf_bytes / (32 * nx.nc * 4)));
            grid.barrier_wait(std::move(token));
        } else {
            grid.sync();
        }
    }
}

__global__ void __launch_bounds__(32 * GEMV_KS) barrier_kernel(int iters) {
    cg::grid_group grid = cg::this_grid();
    for (int i = 0; i < iters; ++i) grid.sync();
}

__global__ void read_kernel(const float4* __restrict__ p, size_t n, float* sink) {
    float acc = 0.f;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = p[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1234.5f) *sink = acc;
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

static int per_sm(const void* k) {
    int n = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, 32 * GEMV_KS, 0));
    return n;
}

static int regs(const void* k) {
    cudaFuncAttributes a{};
    CK(cudaFuncGetAttributes(&a, k));
    return a.numRegs;
}

// launch_qlinear's M = 1 choice for BITS: (nc, pfd)
template <int BITS>
static std::pair<int, int> select(int n, int sms) {
    const int plain = per_sm((const void*)qgemv2_kernel<BITS, 1, 1>), pf1 = per_sm((const void*)qgemv2_pf_kernel<BITS, 1>);
    const int nc = (n + 63) / 64 < 2 * sms ? 1 : 2, need = ((n + 31) / 32 + sms - 1) / sms;
    return {nc, nc == 1 && plain > 0 && pf1 > 0 && pf1 >= std::min(need, plain) ? 1 : 0};
}

template <int BITS>
static void launch(int nc, int pfd, int tiles, const Stage& x, const __half* of, const __half* bias, cudaStream_t s) {
    const dim3 block(32, GEMV_KS);
    if (nc == 2)
        qgemv2_kernel<BITS, 1, 2><<<tiles, block, 0, s>>>(x.a, x.xs, x.asum, x.qw, x.sc, of, bias, x.y, 1, x.N, x.K, x.group);
    else if (pfd)
        qgemv2_pf_kernel<BITS, 1><<<tiles, block, 0, s>>>(x.a, x.xs, x.asum, x.qw, x.sc, of, bias, x.y, x.N, x.K, x.group);
    else
        qgemv2_kernel<BITS, 1, 1><<<tiles, block, 0, s>>>(x.a, x.xs, x.asum, x.qw, x.sc, of, bias, x.y, 1, x.N, x.K, x.group);
}

// N5 G169: each stage alone, in the engine's tensor format, so its time compares with the engine's capture per class
static int stages_main(int argc, char** argv, const cudaDeviceProp& prop) {
    const int sms = prop.multiProcessorCount, layers = std::atoi(argv[3]), reps = argc > 4 ? std::atoi(argv[4]) : 21;
    if (layers < 1 || reps < 1) {
        std::fprintf(stderr, "g139_body: LAYERS and reps >= 1\n");
        return 2;
    }
    std::printf("{\"mode\": \"stages\", \"layers\": %d, \"stages\": [", layers);
    bool first = true;
    for (char* p = std::strtok(argv[2], ","); p; p = std::strtok(nullptr, ",")) {
        int n = 0, k = 0;
        if (std::sscanf(p, "%dx%d", &n, &k) != 2 || n <= 0 || k <= 0 || k % GROUP) {
            std::fprintf(stderr, "g139_body: a stage is NxK[:w8][:noff][:b] with K a multiple of %d, got %s\n", GROUP, p);
            return 2;
        }
        bool w8 = false, bias = false, noff = false;  // the suffixes, exactly (Codex G169 r1 #5: ':bogus' was a bias)
        int force = -1;  // N5 A20: :nc2 / :nc1 / :pf1 force one of launch_qlinear's candidates instead of its choice
        for (const char* q = std::strchr(p, ':'); q; q = std::strchr(q + 1, ':')) {
            const char* e = std::strchr(q + 1, ':');
            const std::string t(q + 1, e ? (size_t)(e - q - 1) : std::strlen(q + 1));
            if (t == "w8") w8 = true;
            else if (t == "b") bias = true;
            else if (t == "noff") noff = true;
            else if (t == "nc1") force = 0;
            else if (t == "pf1") force = 1;
            else if (t == "nc2") force = 2;
            else {
                std::fprintf(stderr, "g139_body: unknown stage suffix ':%s' in %s (w8, noff, b, nc1, pf1, nc2)\n", t.c_str(), p);
                return 2;
            }
        }
        const bool off = !w8 && !noff;
        const int bits = w8 ? 8 : 4;
        const auto chosen = w8 ? select<8>(n, sms) : select<4>(n, sms);
        const auto [nc, pfd] = force < 0 ? chosen : std::pair<int, int>{force == 2 ? 2 : 1, force == 1 ? 1 : 0};
        const int tiles = (n + 32 * nc - 1) / (32 * nc);
        int32_t *a, *asum;
        float* xs;
        CK(cudaMalloc(&a, k));
        CK(cudaMalloc(&xs, k / GROUP * 4));
        CK(cudaMalloc(&asum, k / GROUP * 4));
        CK(cudaMemset(a, 1, k));
        CK(cudaMemset(xs, 0, k / GROUP * 4));
        CK(cudaMemset(asum, 0, k / GROUP * 4));
        std::vector<Stage> st;
        std::vector<std::pair<__half*, __half*>> ob;  // offsets, bias per instance
        std::vector<void*> bufs;
        const size_t wb = (size_t)n * k * bits / 8, sb = (size_t)n * (k / GROUP) * 2, obytes = off ? sb : 0,
                     bbytes = bias ? (size_t)n * 2 : 0;
        for (int l = 0; l < layers; ++l) {
            uint32_t* qw;
            __half *sc, *y, *o = nullptr, *b = nullptr;
            CK(cudaMalloc(&qw, wb));
            CK(cudaMalloc(&sc, sb));
            CK(cudaMalloc(&y, (size_t)n * 2));
            CK(cudaMemset(qw, 0x37, wb));
            CK(cudaMemset(sc, 0x3c, sb));
            if (off) {
                CK(cudaMalloc(&o, obytes));
                CK(cudaMemset(o, 0, obytes));
            }
            if (bias) {
                CK(cudaMalloc(&b, bbytes));
                CK(cudaMemset(b, 0, bbytes));
            }
            bufs.insert(bufs.end(), {qw, sc, y, o, b});
            st.push_back({qw, sc, a, xs, asum, y, 1, n, k, GROUP, nc, pfd, tiles});
            ob.push_back({o, b});
        }
        cudaStream_t s;
        CK(cudaStreamCreate(&s));
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < layers; ++l) {
            if (w8) launch<8>(nc, pfd, tiles, st[l], ob[l].first, ob[l].second, s);
            else launch<4>(nc, pfd, tiles, st[l], ob[l].first, ob[l].second, s);
        }
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        const double ms = median_ms([&] { CK(cudaGraphLaunch(ge, s)); }, reps);
#ifdef CARTHAGE_GEMV_PROBE  // G188: one more replay with the per-block timeline recorded, written to $CARTHAGE_GEMV_PROBE_OUT.<spec>
        {
            const unsigned z = 0;
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpyToSymbol(g_gemv_probe_n, &z, sizeof z));
            CK(cudaGraphLaunch(ge, s));
            CK(cudaStreamSynchronize(s));
            unsigned nr = 0;
            CK(cudaMemcpyFromSymbol(&nr, g_gemv_probe_n, sizeof nr));
            nr = std::min(nr, kGemvProbeCap);
            std::vector<GemvProbeRec> rec(nr);
            if (nr) CK(cudaMemcpyFromSymbol(rec.data(), g_gemv_probe, nr * sizeof(GemvProbeRec)));
            const char* pre = std::getenv("CARTHAGE_GEMV_PROBE_OUT");
            const std::string path = std::string(pre ? pre : "gemv_probe") + "." + p + ".csv";
            FILE* f = std::fopen(path.c_str(), "w");
            if (!f) { std::fprintf(stderr, "g139_body: cannot write %s\n", path.c_str()); return 1; }
            std::fprintf(f, "seq,blk,smid,grid,gt_entry,gt_exit,c_entry,c_loop,c_red,c_exit\n");
            for (unsigned i = 0; i < nr; ++i) {
                const GemvProbeRec& r = rec[i];
                std::fprintf(f, "%u,%u,%u,%u,%llu,%llu,%lld,%lld,%lld,%lld\n", i, r.blk, r.smid, r.grid,
                             (unsigned long long)r.gt_entry, (unsigned long long)r.gt_exit, (long long)r.c_entry,
                             (long long)r.c_loop, (long long)r.c_red, (long long)r.c_exit);
            }
            std::fclose(f);
        }
#endif
        const double per = ms * 1e3 / layers, bytes = (double)(wb + sb + obytes + bbytes);
        std::printf("%s{\"spec\": \"%s\", \"n\": %d, \"k\": %d, \"bits\": %d, \"offsets\": %d, \"bias\": %d, "
                    "\"nc\": %d, \"pfd\": %d, \"tiles\": %d, \"bytes\": %.0f, \"us\": %.4f, \"gbs\": %.2f}",
                    first ? "" : ", ", p, n, k, bits, (int)off, (int)bias, nc, pfd, tiles, bytes, per, bytes / per / 1e3);
        first = false;
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
        CK(cudaStreamDestroy(s));
        for (void* q : bufs)
            if (q) CK(cudaFree(q));
        CK(cudaFree(a));
        CK(cudaFree(xs));
        CK(cudaFree(asum));
    }
    std::printf("]}\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 4 || (std::strcmp(argv[1], "chain") && std::strcmp(argv[1], "stages"))) {
        std::fprintf(stderr, "usage: g139_body chain N1xK1,N2xK2,... LAYERS [reps] | stages N1xK1[:w8][:noff][:b],... LAYERS [reps]\n");
        return 2;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    if (!prop.cooperativeLaunch) {
        std::fprintf(stderr, "g139_body: this device has no cooperative launch\n");
        return 2;
    }
    if (!std::strcmp(argv[1], "stages")) return stages_main(argc, argv, prop);
    const int sms = prop.multiProcessorCount, l2 = prop.l2CacheSize;
    std::vector<std::pair<int, int>> shapes;
    for (char* p = std::strtok(argv[2], ","); p; p = std::strtok(nullptr, ",")) {
        int n = 0, k = 0;
        if (std::sscanf(p, "%dx%d", &n, &k) != 2 || n <= 0 || k <= 0 || k % GROUP) {
            std::fprintf(stderr, "g139_body: a stage is NxK with K a multiple of %d, got %s\n", GROUP, p);
            return 2;
        }
        shapes.push_back({n, k});
    }
    const int layers = std::atoi(argv[3]), reps = argc > 4 ? std::atoi(argv[4]) : 21;
    if (layers < 1 || reps < 1) {
        std::fprintf(stderr, "g139_body: LAYERS and reps >= 1\n");
        return 2;
    }
    // the read ceiling, measured in-process before the weights are allocated (the 3B's chain is ~1.5 GB): the shares'
    // denominator
    const size_t rb = 1024ull << 20;
    float4* rbuf;
    float* sink;
    CK(cudaMalloc(&rbuf, rb));
    CK(cudaMalloc(&sink, 4));
    CK(cudaMemset(rbuf, 0, rb));
    const int rblocks = sms * (prop.maxThreadsPerMultiProcessor / 256) * 4;
    const double read_gbs = rb / (median_ms([&] { read_kernel<<<rblocks, 256>>>(rbuf, rb / 16, sink); }, 11) * 1e-3) / 1e9;
    CK(cudaFree(rbuf));
    // launch_qlinear's M = 1 selection (carthage_qlinear.cu): NC = 1 under 2 waves of 64-column blocks, PF depth 1
    // when the PF kernel keeps the residency the grid needs (gemv_pf_depth, default depth 1)
    const int plain = per_sm((const void*)qgemv2_kernel<4, 1, 1>), pf1 = per_sm((const void*)qgemv2_pf_kernel<4, 1>);
    int maxn = 0, maxk = 0;
    for (auto [n, k] : shapes) maxn = std::max(maxn, n), maxk = std::max(maxk, k);
    int32_t *a, *asum;
    float* xs;
    CK(cudaMalloc(&a, maxk));
    CK(cudaMalloc(&xs, maxk / GROUP * 4));
    CK(cudaMalloc(&asum, maxk / GROUP * 4));
    CK(cudaMemset(a, 1, maxk));
    CK(cudaMemset(xs, 0, maxk / GROUP * 4));
    CK(cudaMemset(asum, 0, maxk / GROUP * 4));
    std::vector<Stage> st;
    std::vector<void*> bufs;
    double bytes = 0;
    for (int l = 0; l < layers; ++l)
        for (auto [n, k] : shapes) {  // one buffer per stage instance: a token's weights >> L2
            uint32_t* qw;
            __half *sc, *y;
            const size_t wb = (size_t)n * k / 2, sb = (size_t)n * (k / GROUP) * 2;
            CK(cudaMalloc(&qw, wb));
            CK(cudaMalloc(&sc, sb));
            CK(cudaMalloc(&y, (size_t)n * 2));
            CK(cudaMemset(qw, 0x37, wb));
            CK(cudaMemset(sc, 0x3c, sb));
            bufs.insert(bufs.end(), {qw, sc, y});
            int nc = (n + 63) / 64 < 2 * sms ? 1 : 2;
            const int grid1 = (n + 31) / 32, need = (grid1 + sms - 1) / sms;
            const int pfd = nc == 1 && plain > 0 && pf1 > 0 && pf1 >= std::min(need, plain) ? 1 : 0;
            st.push_back({qw, sc, a, xs, asum, y, 1, n, k, GROUP, nc, pfd, (n + 32 * nc - 1) / (32 * nc)});
            bytes += (double)(wb + sb);
        }
    const int n = (int)st.size();
    Stage* dst;
    CK(cudaMalloc(&dst, n * sizeof(Stage)));
    CK(cudaMemcpy(dst, st.data(), n * sizeof(Stage), cudaMemcpyHostToDevice));
    const dim3 block(32, GEMV_KS);
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (const Stage& x : st) {
        if (x.nc == 2)
            qgemv2_kernel<4, 1, 2><<<x.tiles, block, 0, s>>>(x.a, x.xs, x.asum, x.qw, x.sc, nullptr, nullptr, x.y, x.M,
                                                             x.N, x.K, x.group);
        else if (x.pfd)
            qgemv2_pf_kernel<4, 1><<<x.tiles, block, 0, s>>>(x.a, x.xs, x.asum, x.qw, x.sc, nullptr, nullptr, x.y, x.N,
                                                             x.K, x.group);
        else
            qgemv2_kernel<4, 1, 1><<<x.tiles, block, 0, s>>>(x.a, x.xs, x.asum, x.qw, x.sc, nullptr, nullptr, x.y, x.M,
                                                             x.N, x.K, x.group);
    }
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const double ms_graph = median_ms([&] { CK(cudaGraphLaunch(ge, s)); }, reps);
    auto gbs = [&](double ms) { return bytes / (ms * 1e-3) / 1e9; };
    struct Arm { const char* name; const void* k; };
    const Arm arms[] = {{"sync", (const void*)chain_kernel<false, 1>}, {"split", (const void*)chain_kernel<true, 1>},
                        {"sync_lb3", (const void*)chain_kernel<false, 3>}, {"split_lb3", (const void*)chain_kernel<true, 3>}};
    std::printf("{\"mode\": \"chain\", \"stages\": %d, \"layers\": %d, \"bytes\": %.0f, \"read_gbs\": %.2f, \"l2\": %d, "
                "\"regs\": {\"nc1\": %d, \"nc1_pf1\": %d, \"nc2\": %d}, \"selection\": [",
                n, layers, bytes, read_gbs, l2, regs((const void*)qgemv2_kernel<4, 1, 1>),
                regs((const void*)qgemv2_pf_kernel<4, 1>), regs((const void*)qgemv2_kernel<4, 1, 2>));
    for (size_t i = 0; i < shapes.size(); ++i)
        std::printf("%s{\"n\": %d, \"k\": %d, \"nc\": %d, \"pfd\": %d, \"tiles\": %d}", i ? ", " : "", st[i].N, st[i].K,
                    st[i].nc, st[i].pfd, st[i].tiles);
    std::printf("], \"graph\": {\"ms\": %.4f, \"gbs\": %.2f, \"share\": %.4f}, \"persistent\": [", ms_graph,
                gbs(ms_graph), gbs(ms_graph) / read_gbs);
    // every residency from 1 block per SM to the most each persistent kernel holds (grid sync's cost grows with it:
    // Zhang et al., IPDPS 2020; bandwidth needs warps in flight)
    bool first = true;
    for (const Arm& arm : arms)
        for (int bps = 1; bps <= per_sm(arm.k); ++bps) {
            int grid = bps * sms, iters = 2000, nn = n;
            void* bargs[] = {&iters};
            const double us_bar =
                median_ms([&] { CK(cudaLaunchCooperativeKernel((const void*)barrier_kernel, grid, block, bargs)); }, 11) *
                1e3 / iters;
            int pf = l2 / 2 / grid;  // bytes per block: the grid's prefetch fits in half the L2
            void* args[] = {&dst, &nn, &pf};
            const double ms = median_ms([&] { CK(cudaLaunchCooperativeKernel(arm.k, grid, block, args)); }, reps);
            std::printf("%s{\"arm\": \"%s\", \"regs\": %d, \"blocks_per_sm\": %d, \"us_per_barrier\": %.4f, "
                        "\"pf_bytes_per_block\": %d, \"ms\": %.4f, \"gbs\": %.2f, \"share\": %.4f}",
                        first ? "" : ", ", arm.name, regs(arm.k), bps, us_bar, pf, ms, gbs(ms), gbs(ms) / read_gbs);
            first = false;
        }
    std::printf("]}\n");
    for (void* p : bufs) CK(cudaFree(p));
    return 0;
}
