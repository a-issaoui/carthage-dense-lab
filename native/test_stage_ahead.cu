// N5 G213 b1: the stage-ahead verify's gate protocol (research/n5/plans/2026-11-10_g213_b1_stage_ahead.md, rounds 14-22).
//   gate:     a one-thread gate kernel (cuda::atomic_ref system-scope acquire load of a host-mapped word) holds the
//             stream until a separate publisher thread writes a payload and release-stores the word after a delay; the
//             two consumers the pass uses (the combine reading the payload zero-copy, an H2D copy of it) read the
//             published bytes, never the earlier ones.
//   protocol: 256 stages in the engine's shape (device input -> D2H -> event -> gate(e_k) -> combine reading the host's
//             result zero-copy); a worker thread completes each stage (event wait, host compute, release store) while
//             the main thread enqueues the next ones. Every combine output equals its stage's expected value.
//   probe:    the engine's process-wide init probe (carthage::stage_ahead_probe) on this context: "on", or under a tool
//             that serialises launches (compute-sanitizer) "launch serialization observed"; a second call is cached.
// A watchdog aborts after 30 s (no hang). Built without the engine's environment checks (the probe is called
// directly), so `compute-sanitizer --tool memcheck build/test_stage_ahead` exercises the gate path the production
// eligibility keeps off under injection (round 5 / resolution 8). Build: make build/test_stage_ahead; run under
// tools/measuring_lock.py run --.
#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <condition_variable>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include "engine_bpts.h"

void launch_stage_gate(uint64_t* word, uint64_t e, cudaStream_t st);
void launch_bpts_combine(const float* yhi, const float* ylo, const __half* bias, __half* y, int M, int N, cudaStream_t st);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

using Ref = cuda::atomic_ref<uint64_t, cuda::thread_scope_system>;
static int fails = 0;
static void expect(bool ok, const std::string& what) {
    if (!ok) { printf("FAIL %s\n", what.c_str()); ++fails; }
}

static float value(int stage, int i) { return (float)((stage * 131 + i * 7) % 2001 - 1000) * 0.25f; }  // exact in fp16

static void test_gate() {
    const int N = 1024;
    uint64_t* word;
    float *payload, *dyhi, *dcopy, *hcopy;
    __half *dout, *hout;
    CK(cudaHostAlloc((void**)&word, 64, cudaHostAllocMapped));
    new (word) uint64_t(0);
    uint64_t* dword;
    CK(cudaHostGetDevicePointer((void**)&dword, word, 0));
    CK(cudaHostAlloc((void**)&payload, N * 4, cudaHostAllocMapped));
    CK(cudaMallocHost((void**)&hcopy, N * 4));
    CK(cudaMallocHost((void**)&hout, N * 2));
    CK(cudaMalloc((void**)&dyhi, N * 4));
    CK(cudaMalloc((void**)&dcopy, N * 4));
    CK(cudaMalloc((void**)&dout, N * 2));
    for (int i = 0; i < N; ++i) payload[i] = -7.f;  // the stale bytes: a read before publication would see them
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaMemsetAsync(dyhi, 0, N * 4, s));
    CK(cudaStreamSynchronize(s));
    // the publisher runs on its own thread, so a launch that blocks until its kernel completes cannot deadlock the test
    std::thread pub([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        for (int i = 0; i < N; ++i) payload[i] = value(1, i);
        Ref(*word).store(1, cuda::memory_order_release);
    });
    const auto t0 = std::chrono::steady_clock::now();
    launch_stage_gate(dword, 1, s);
    CK(cudaGetLastError());
    launch_bpts_combine(dyhi, payload, nullptr, dout, 1, N, s);
    CK(cudaMemcpyAsync(dcopy, payload, N * 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(hout, dout, N * 2, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(hcopy, dcopy, N * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pub.join();
    int bad = 0;
    for (int i = 0; i < N; ++i) {
        const __half want = __float2half(value(1, i));
        bad += memcmp(&hout[i], &want, 2) != 0 || hcopy[i] != value(1, i);
    }
    expect(bad == 0, "gate: both consumers read the published payload (" + std::to_string(bad) + " bad)");
    expect(ms >= 150, "gate: the stream waited for the publication (" + std::to_string(ms) + " ms)");
    printf("gate: released after %.1f ms, payload exact %s\n", ms, bad ? "NO" : "yes");
    CK(cudaStreamDestroy(s));
    CK(cudaFree(dyhi)); CK(cudaFree(dcopy)); CK(cudaFree(dout));
    CK(cudaFreeHost(word)); CK(cudaFreeHost(payload)); CK(cudaFreeHost(hcopy)); CK(cudaFreeHost(hout));
}

__global__ void fill_kernel(float* x, int stage, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (float)((stage * 131 + i * 7) % 2001 - 1000) * 0.25f;
}

// the engine's stage shape; the residual is host-computed from the D2H'd input (x -> x + stage, exact in fp32 / fp16)
static void test_protocol() {
    const int N = 512, STAGES = 256;
    uint64_t* word;
    float *dx, *hx, *hres, *dyhi;
    __half* dout;
    CK(cudaHostAlloc((void**)&word, 64, cudaHostAllocMapped));
    new (word) uint64_t(0);
    uint64_t* dword;
    CK(cudaHostGetDevicePointer((void**)&dword, word, 0));
    CK(cudaMalloc((void**)&dx, N * 4));
    CK(cudaMalloc((void**)&dyhi, N * 4));
    CK(cudaMalloc((void**)&dout, (size_t)STAGES * N * 2));
    CK(cudaMallocHost((void**)&hx, N * 4));    // ha_: overwritten by D2H(k) only after gate(k - 1)
    CK(cudaMallocHost((void**)&hres, N * 4));  // hlo_: written by the host after evq(k), read by combine(k)
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaMemsetAsync(dyhi, 0, N * 4, s));
    cudaEvent_t evq[2];
    for (auto& e : evq) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    std::mutex mu;
    std::condition_variable cv;
    int recorded = -1, done = -1;  // the last stage whose evq record is enqueued / whose word is published
    std::thread worker([&] {
        for (int k = 0; k < STAGES; ++k) {
            {
                std::unique_lock<std::mutex> g(mu);
                cv.wait(g, [&] { return recorded >= k; });
            }
            CK(cudaEventSynchronize(evq[k % 2]));  // its latest record is stage k's: k + 2 is behind gate(k)
            for (int i = 0; i < N; ++i) hres[i] = hx[i] + (float)k;
            Ref(*word).store((uint64_t)k + 1, cuda::memory_order_release);
            {
                std::lock_guard<std::mutex> g(mu);
                done = k;
            }
            cv.notify_all();
        }
    });
    for (int k = 0; k < STAGES; ++k) {
        {  // the engine's bound: at most one stage ahead, so evq[k % 2] is re-recorded only after stage k - 2's wait
            std::unique_lock<std::mutex> g(mu);
            cv.wait(g, [&] { return done >= k - 2; });
        }
        fill_kernel<<<(N + 255) / 256, 256, 0, s>>>(dx, k, N);
        CK(cudaMemcpyAsync(hx, dx, N * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaEventRecord(evq[k % 2], s));
        {
            std::lock_guard<std::mutex> g(mu);
            recorded = k;
        }
        cv.notify_all();
        launch_stage_gate(dword, (uint64_t)k + 1, s);
        CK(cudaGetLastError());
        launch_bpts_combine(dyhi, hres, nullptr, dout + (size_t)k * N, 1, N, s);
    }
    CK(cudaStreamSynchronize(s));
    worker.join();
    std::vector<__half> out((size_t)STAGES * N);
    CK(cudaMemcpy(out.data(), dout, out.size() * 2, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int k = 0; k < STAGES; ++k)
        for (int i = 0; i < N; ++i) {
            const __half want = __float2half(value(k, i) + (float)k);
            bad += memcmp(&out[(size_t)k * N + i], &want, 2) != 0;
        }
    expect(bad == 0, "protocol: every stage's combine read its own residual (" + std::to_string(bad) + " bad)");
    printf("protocol: %d stages, %d mismatches\n", STAGES, bad);
    for (auto& e : evq) CK(cudaEventDestroy(e));
    CK(cudaStreamDestroy(s));
    CK(cudaFree(dx)); CK(cudaFree(dyhi)); CK(cudaFree(dout));
    CK(cudaFreeHost(word)); CK(cudaFreeHost(hx)); CK(cudaFreeHost(hres));
}

static void test_probe() {
    float *yhi, *copy;
    __half* out;
    CK(cudaMalloc((void**)&yhi, 4096 * 4));
    CK(cudaMalloc((void**)&copy, 4096 * 4));
    CK(cudaMalloc((void**)&out, 4096 * 2));
    const bool tool = getenv("CUDA_INJECTION64_PATH") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    const char* why = carthage::stage_ahead_probe(yhi, copy, out);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("probe: %s (%.1f ms), state '%s'\n", why ? why : "ok", ms, carthage::stage_ahead_state());
    if (tool) expect(!why || !strcmp(why, "launch serialization observed"), "probe under a tool: ok or serialization");
    else expect(!why && ms < 100, "probe: ok in < 100 ms");
    const char* again = carthage::stage_ahead_probe(yhi, copy, out);
    expect((again == nullptr) == (why == nullptr), "probe: the cached result is returned for the same context");
    CK(cudaFree(yhi)); CK(cudaFree(copy)); CK(cudaFree(out));
}

int main() {
    std::thread([] {
        std::this_thread::sleep_for(std::chrono::seconds(30));
        printf("FAIL watchdog: 30 s\n");
        fflush(stdout);
        _Exit(3);
    }).detach();
    CK(cudaSetDevice(0));
    test_gate();
    test_protocol();
    test_probe();
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    fflush(stdout);
    _Exit(fails ? 1 : 0);  // the watchdog thread is detached: leave without joining it
}
