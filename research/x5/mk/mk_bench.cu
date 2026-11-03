// X5 X-MK step 0 (research/x5/PLAN.md): do kernel boundaries cost what the 0.6B traces suggest, and can a persistent
// kernel recover it? A synthetic chain of L dependent int8 GEMVs (N outputs x K inputs, one weight buffer per op, the
// next op's input is the previous op's output, so the dependency is real), run three ways:
//   A  one kernel per op, captured in a CUDA graph (today's engine structure)
//   B  one persistent cooperative kernel, grid.sync() between ops
//   C  B + each warp loads its first weight chunks of the NEXT op into registers before the barrier (weights do not
//      depend on the activations; only the dot products wait)
// plus the streaming floor (one kernel reading all L buffers). Every variant's final output is checked bit-identical
// to A's. Per-op time = total / L, median of 50 timed replays after 10 warm-ups.
//   nvcc -O3 -std=c++17 -arch=sm_75 -o mk_bench mk_bench.cu && ./mk_bench [N] [K] [L]
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace cg = cooperative_groups;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

constexpr int WARPS = 8, PF = 2;  // warps per block; 16-byte chunks per lane prefetched across the barrier (variant C)

// one output row r of op: y = sum_k W[r][k] * x[k] (int8 x int8 -> int32, dp4a), warp-wide: lane l reads 16-byte
// chunks l, l + 32, ... (coalesced), then a fixed shuffle tree. Identical arithmetic in every variant.
__device__ __forceinline__ int row_dot(const int4* __restrict__ w, const int4* __restrict__ x, int kchunks, int lane,
                                       int4 pre0, int4 pre1, bool have_pre) {
    int acc = 0;
    for (int c = lane, i = 0; c < kchunks; c += 32, ++i) {
        const int4 wv = (have_pre && i == 0) ? pre0 : (have_pre && i == 1) ? pre1 : w[c];
        const int4 xv = x[c];
        acc = __dp4a(wv.x, xv.x, acc); acc = __dp4a(wv.y, xv.y, acc);
        acc = __dp4a(wv.z, xv.z, acc); acc = __dp4a(wv.w, xv.w, acc);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}

// next op's input: the int32 sums squashed back to int8 (a stand-in for norm + quantise; deterministic)
__device__ __forceinline__ void store_out(signed char* xn, int r, int acc) { xn[r] = (signed char)((acc >> 9) & 0x7f); }

__global__ void op_kernel(const int4* __restrict__ w, const int4* __restrict__ x, signed char* __restrict__ xn, int N, int K) {
    const int warp = blockIdx.x * WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31, kc = K / 16;
    if (warp >= N) return;
    const int acc = row_dot(w + (size_t)warp * kc, x, kc, lane, int4{}, int4{}, false);
    if (lane == 0) store_out(xn, warp, acc);
}

template <bool PREFETCH>
__global__ void persistent_kernel(const int4* __restrict__ w, signed char* bufs, int N, int K, int L) {
    cg::grid_group grid = cg::this_grid();
    const int lane = threadIdx.x & 31, kc = K / 16;
    const int gw = blockIdx.x * WARPS + (threadIdx.x >> 5), nw = gridDim.x * WARPS;
    int4 pre[PF] = {};
    bool have = false;
    for (int op = 0; op < L; ++op) {
        const int4* x = reinterpret_cast<const int4*>(bufs + (size_t)op * K);
        signed char* xn = bufs + (size_t)(op + 1) * K;
        const int4* wo = w + (size_t)op * N * kc;
        for (int r = gw, j = 0; r < N; r += nw, ++j) {
            const int acc = row_dot(wo + (size_t)r * kc, x, kc, lane, pre[0], pre[1], PREFETCH && have && j == 0);
            if (lane == 0) store_out(xn, r, acc);
        }
        have = false;
        if (PREFETCH && op + 1 < L && gw < N) {  // the next op's first chunks of this warp's first row: before the barrier
            const int4* wn = w + (size_t)(op + 1) * N * kc + (size_t)gw * kc;
#pragma unroll
            for (int i = 0; i < PF; ++i) pre[i] = lane + 32 * i < kc ? wn[lane + 32 * i] : int4{};
            have = true;
        }
        grid.sync();
    }
}

__global__ void stream_kernel(const int4* __restrict__ w, size_t n, int* sink) {
    int acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const int4 v = w[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x7fffffff) *sink = acc;
}

static float median(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 1024, K = argc > 2 ? std::atoi(argv[2]) : 2048, L = argc > 3 ? std::atoi(argv[3]) : 56;
    if (N != K) { std::printf("this chain needs N == K (each op's output is the next op's input)\n"); return 1; }
    const size_t wbytes = (size_t)L * N * K;
    std::vector<signed char> hw(wbytes), hx(K);
    unsigned s = 12345;
    for (auto& b : hw) { s = s * 1664525u + 1013904223u; b = (signed char)(s >> 24); }
    for (auto& b : hx) { s = s * 1664525u + 1013904223u; b = (signed char)((s >> 24) & 0x7f); }
    int4* w; signed char *bufs, *bufs2; int* sink;
    CK(cudaMalloc(&w, wbytes)); CK(cudaMalloc(&bufs, (size_t)(L + 1) * K)); CK(cudaMalloc(&bufs2, (size_t)(L + 1) * K));
    CK(cudaMalloc(&sink, 4));
    CK(cudaMemcpy(w, hw.data(), wbytes, cudaMemcpyHostToDevice));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timeit = [&](auto&& fn) {
        std::vector<float> t;
        for (int i = 0; i < 60; ++i) {
            CK(cudaEventRecord(e0, st)); fn(); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (i >= 10) t.push_back(ms);
        }
        return median(t) * 1e3f / L;  // us per op
    };
    // A: one kernel per op, in a graph
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int op = 0; op < L; ++op)
        op_kernel<<<(N + WARPS - 1) / WARPS, 32 * WARPS, 0, st>>>(w + (size_t)op * N * (K / 16),
            reinterpret_cast<const int4*>(bufs + (size_t)op * K), bufs + (size_t)(op + 1) * K, N, K);
    CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CK(cudaMemcpy(bufs, hx.data(), K, cudaMemcpyHostToDevice));
    const float ta = timeit([&] { CK(cudaGraphLaunch(ge, st)); });
    std::vector<signed char> ref(K), got(K);
    CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(ref.data(), bufs + (size_t)L * K, K, cudaMemcpyDeviceToHost));
    // B / C: persistent, as many co-resident blocks as fit
    int sms = 0, per = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    float tb = 0, tc = 0;
    for (int pf = 0; pf < 2; ++pf) {
        void* fn = pf ? (void*)persistent_kernel<true> : (void*)persistent_kernel<false>;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, fn, 32 * WARPS, 0));
        const int blocks = std::min(sms * per, (N + WARPS - 1) / WARPS);
        int n_ = N, k_ = K, l_ = L;
        void* args[] = {(void*)&w, (void*)&bufs2, (void*)&n_, (void*)&k_, (void*)&l_};
        CK(cudaMemcpy(bufs2, hx.data(), K, cudaMemcpyHostToDevice));
        const float t = timeit([&] { CK(cudaLaunchCooperativeKernel(fn, blocks, 32 * WARPS, args, 0, st)); });
        CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(got.data(), bufs2 + (size_t)L * K, K, cudaMemcpyDeviceToHost));
        std::printf("%s: %d blocks (%d per SM x %d SMs), %.2f us per op, output %s\n", pf ? "C persistent + prefetch" : "B persistent",
                    blocks, per, sms, t, std::memcmp(got.data(), ref.data(), K) ? "DIFFERS from A" : "identical to A");
        (pf ? tc : tb) = t;
    }
    const float tf = timeit([&] { stream_kernel<<<sms * 8, 256, 0, st>>>(w, wbytes / 16, sink); });
    const double mb = (double)N * K / 1e6;
    std::printf("N %d K %d L %d (%.2f MB per op): A graph %.2f us/op (%.0f GB/s) | B %.2f | C %.2f | stream floor %.2f us/op (%.0f GB/s)\n",
                N, K, L, mb, ta, mb * 1e3 / ta, tb, tc, tf, mb * 1e3 / tf);
    std::printf("bubble per op over the floor: A %.2f us, B %.2f us, C %.2f us\n", ta - tf, tb - tf, tc - tf);
    return 0;
}
