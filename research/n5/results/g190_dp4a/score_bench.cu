// G190 (4) kill test: DT1F's score phase alone (K tile staged in shared memory, thread (st, sq) = (tile position,
// 32-dim quarter), G query heads), FP16 K + FP32 FMA (today) vs INT8 K + INT8 q + DP4A (per-32 scales), at the
// long-class launch shape (one 256-thread block per SM). Prints ms per arm and the ratio; checksums keep the work live.
// nvcc -O3 -arch=sm_75 -o score_bench score_bench.cu ; ./score_bench [positions] [G]
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#define CK(x) do { cudaError_t e = (x); if (e) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
constexpr int D = 128, BK = 64, NT = 256;

template <int G>
__global__ void __launch_bounds__(NT) score_fp16(const __half* __restrict__ k, const float* __restrict__ q, int ntiles,
                                                 float* __restrict__ out) {
    __shared__ __align__(16) float sq_[G][D];
    __shared__ __align__(16) __half kt[BK * D];
    __shared__ float sp[4][G][BK];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, st = (warp & 1) * 32 + lane, sq = warp >> 1;
    for (int i = tid; i < G * D; i += NT) sq_[i / D][i % D] = q[i];
    float chk = 0.f;
    for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        __syncthreads();
        const uint4* src = reinterpret_cast<const uint4*>(k + (size_t)t * BK * D);
        for (int i = tid; i < BK * D / 8; i += NT) reinterpret_cast<uint4*>(kt)[i] = src[i];
        __syncthreads();
        float kf[32];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 x = reinterpret_cast<const uint4*>(kt)[st * 16 + 4 * sq + i];
            const __half2* h = reinterpret_cast<const __half2*>(&x);
#pragma unroll
            for (int j = 0; j < 4; ++j) { const float2 v = __half22float2(h[j]); kf[8 * i + 2 * j] = v.x; kf[8 * i + 2 * j + 1] = v.y; }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float4* qv = reinterpret_cast<const float4*>(&sq_[g][32 * sq]);
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 qq = qv[i];
                a = fmaf(qq.x, kf[4 * i], a); a = fmaf(qq.y, kf[4 * i + 1], a);
                a = fmaf(qq.z, kf[4 * i + 2], a); a = fmaf(qq.w, kf[4 * i + 3], a);
            }
            sp[sq][g][st] = a;
        }
        __syncthreads();
        if (tid < G * BK / 4) chk += sp[0][tid / BK % G][tid % BK];
    }
    if (chk == 1234.5f) out[blockIdx.x] = chk;
}

template <int G>
__global__ void __launch_bounds__(NT) score_dp4a(const int8_t* __restrict__ k, const __half* __restrict__ ks,
                                                 const int8_t* __restrict__ q, const float* __restrict__ qs, int ntiles,
                                                 float* __restrict__ out) {
    __shared__ __align__(16) int32_t sq_[G][D / 4];
    __shared__ float sqs[G][4];
    __shared__ __align__(16) int8_t kt[BK * D];
    __shared__ float kts[BK][4];
    __shared__ float sp[4][G][BK];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, st = (warp & 1) * 32 + lane, sq = warp >> 1;
    for (int i = tid; i < G * D / 4; i += NT) sq_[i / (D / 4)][i % (D / 4)] = reinterpret_cast<const int32_t*>(q)[i];
    if (tid < G * 4) sqs[tid / 4][tid % 4] = qs[tid];
    float chk = 0.f;
    for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        __syncthreads();
        const uint4* src = reinterpret_cast<const uint4*>(k + (size_t)t * BK * D);
        for (int i = tid; i < BK * D / 16; i += NT) reinterpret_cast<uint4*>(kt)[i] = src[i];
        kts[tid / 4][tid % 4] = __half2float(ks[(size_t)t * BK * 4 + tid]);  // NT == BK * 4
        __syncthreads();
        int32_t kw[8];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 x = reinterpret_cast<const uint4*>(kt)[st * 8 + 2 * sq + i];
            kw[4 * i] = x.x; kw[4 * i + 1] = x.y; kw[4 * i + 2] = x.z; kw[4 * i + 3] = x.w;
        }
        const float kscale = kts[st][sq];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int4* qv = reinterpret_cast<const int4*>(&sq_[g][8 * sq]);
            const int4 q0 = qv[0], q1 = qv[1];
            int s = 0;
            s = __dp4a(q0.x, kw[0], s); s = __dp4a(q0.y, kw[1], s); s = __dp4a(q0.z, kw[2], s); s = __dp4a(q0.w, kw[3], s);
            s = __dp4a(q1.x, kw[4], s); s = __dp4a(q1.y, kw[5], s); s = __dp4a(q1.z, kw[6], s); s = __dp4a(q1.w, kw[7], s);
            sp[sq][g][st] = (float)s * (sqs[g][sq] * kscale);
        }
        __syncthreads();
        if (tid < G * BK / 4) chk += sp[0][tid / BK % G][tid % BK];
    }
    if (chk == 1234.5f) out[blockIdx.x] = chk;
}

template <int G>
void run(int pos) {
    const int ntiles = pos / BK * 2;  // two KV heads, as the 3B
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    const int grid = pr.multiProcessorCount;
    __half* k16; int8_t* k8; __half* ks; float* qf; int8_t* q8; float* qs; float* out;
    const size_t n = (size_t)ntiles * BK * D;
    CK(cudaMalloc(&k16, n * 2)); CK(cudaMalloc(&k8, n)); CK(cudaMalloc(&ks, (size_t)ntiles * BK * 4 * 2));
    CK(cudaMalloc(&qf, G * D * 4)); CK(cudaMalloc(&q8, G * D)); CK(cudaMalloc(&qs, G * 4 * 4)); CK(cudaMalloc(&out, 4096));
    CK(cudaMemset(k16, 0x31, n * 2)); CK(cudaMemset(k8, 3, n)); CK(cudaMemset(ks, 0x31, (size_t)ntiles * BK * 8));
    CK(cudaMemset(qf, 0, G * D * 4)); CK(cudaMemset(q8, 1, G * D)); CK(cudaMemset(qs, 0, G * 16));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto med = [&](auto f) { std::vector<float> t; for (int r = 0; r < 25; ++r) { CK(cudaEventRecord(e0)); f(); CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r >= 5) t.push_back(ms); }
        std::sort(t.begin(), t.end()); return t[t.size() / 2]; };
    const float a = med([&] { score_fp16<G><<<grid, NT>>>(k16, qf, ntiles, out); });
    const float b = med([&] { score_dp4a<G><<<grid, NT>>>(k8, ks, q8, qs, ntiles, out); });
    CK(cudaGetLastError());
    printf("G %d positions %d (x2 KV heads) blocks %d | fp16+FMA %.4f ms (%.1f GB/s of K) | int8+DP4A %.4f ms (%.1f GB/s of K) | "
           "speedup %.2fx\n", G, pos, grid, a, n * 2 / a / 1e6, b, n / b / 1e6, a / b);
}
int main(int argc, char** argv) {
    const int pos = argc > 1 ? atoi(argv[1]) : 32768, G = argc > 2 ? atoi(argv[2]) : 8;
    if (G == 8) run<8>(pos); else run<6>(pos);
    return 0;
}
