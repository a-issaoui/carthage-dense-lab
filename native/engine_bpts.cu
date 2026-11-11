#include "cpu_check.h"
#include "engine_bpts.h"
#include "bpts_layout.h"
#include "json.h"
#include "digest.h"
#include "draft_vocab.h"
#include "trace.h"

#include <cuda.h>  // driver API types only (CUcontext, CUmoduleLoadingMode): entry points via cudaGetDriverEntryPointByVersion
#include <cuda/atomic>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <map>
#include <cmath>
#include <cstring>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>

void launch_quantize_per_token(const __half* x, int32_t* a, float* xs, int32_t* asum, int M, int K, cudaStream_t st);
void launch_quantize_per_token_rot(const __half* x, int32_t* a, float* xs, int32_t* asum, int M, int K, bool rot,
                                   cudaStream_t st);
void launch_qlinear(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                    const __half* scales, const __half* offsets, const __half* bias, __half* y, int M, int N, int K,
                    int group, cudaStream_t st);
bool launch_prefill_attention(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                              const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                              int window, float softcap, cudaStream_t st);
bool launch_decode_attention_rows(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                  const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                  cudaStream_t st);  // O18b (carthage_attention.cu)
bool launch_decode_attention(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                             const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                             cudaStream_t st);
void launch_rms_norm(const __half* x, const __half* w, __half* y, int M, int K, float eps, cudaStream_t st);
void launch_rope_kv(const __half* qp, const __half* kp, const __half* vp, const __half* cosT, const __half* sinT,
                    const int64_t* slot, const int64_t* pos, __half* qo, __half* kc, __half* vc, int S, int H,
                    int KVH, int D, int L, cudaStream_t st);
void launch_silu_mul(const __half* g, const __half* u, __half* out, size_t n, cudaStream_t st);
void launch_add(__half* x, const __half* y, size_t n, cudaStream_t st);
void launch_argmax_prob(const __half* logits, int V, int32_t* idx, float* p, cudaStream_t st);
void launch_argmax(const __half* logits, int R, int V, int32_t* out, float* pv, int* pi, cudaStream_t st);  // V1
void launch_gemv3(bool draft, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* plane,
                  const __half* scales, const __half* offsets, const __half* bias, __half* y16, float* y32, int M,
                  int N, int K, int group, cudaStream_t st);
void launch_gemv4_planes(const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* plane,
                         const uint32_t* lo, const __half* scales, const __half* offsets, const __half* bias,
                         __half* y16, int M, int N, int K, int group, cudaStream_t st);
void launch_rebuild_w4(const uint32_t* plane, const uint8_t* lo_lut, const uint32_t* lo_w, uint32_t* w4, int N, int K,
                       cudaStream_t st);
void launch_bpts_combine(const float* yhi, const float* ylo, const __half* bias, __half* y, int M, int N, cudaStream_t st);
void launch_ger(const uint8_t* lut, const int32_t* a, const float* xs, const __half* scales, float* y, int M, int N,
                int K, cudaStream_t st);
void launch_lo_lut_to_words(const uint8_t* lut, uint32_t* w, int N, int K, cudaStream_t st);
void launch_embed_host(const __half* emb, const int32_t* tok, __half* x, int H, cudaStream_t st);
void launch_embed_host_rows(const __half* emb, const int32_t* tok, __half* x, int M, int H, cudaStream_t st);
void launch_rope_kv_ring_rows(const __half* qp, const __half* kp, const __half* vp, const __half* cosT,
                              const __half* sinT, const int64_t* pos, const int64_t* slot, __half* qo, __half* kr,
                              __half* vr, int M, int H, int KVH, int D, int R, cudaStream_t st);
bool launch_draft_attention_rows(const __half* q, const __half* k, const __half* v, const __half* kr, const __half* vr,
                                 const int64_t* pos, const int64_t* split, const int64_t* slot, __half* out, int M,
                                 int H, int KVH, int Tmax, int R, int D, float scale, cudaStream_t st);
void launch_draft_advance_rows(const int32_t* argmax, const float* prob, int32_t* tok, int64_t* pos, int32_t* step,
                               int32_t* list, float* plist, int M, int chain, cudaStream_t st,
                               const int32_t* map = nullptr);
void launch_rope_kv_ring(const __half* qp, const __half* kp, const __half* vp, const __half* cosT, const __half* sinT,
                         const int64_t* pos, __half* qo, __half* kr, __half* vr, int H, int KVH, int D, int R,
                         cudaStream_t st);
bool launch_draft_attention(const __half* q, const __half* k, const __half* v, const __half* kr, const __half* vr,
                            const int64_t* pos, const int64_t* split, __half* out, int H, int KVH, int Tmax, int R,
                            int D, float scale, cudaStream_t st);
bool launch_draft_attention_gqa(const __half* q, const __half* k, const __half* v, const __half* kr, const __half* vr,
                                const int64_t* pos, const int64_t* split, float* part, __half* out, int H, int KVH,
                                int Tmax, int R, int D, float scale, cudaStream_t st);
int draft_split_parts(int Tmax, int CH);
int draft_split_chunk();
void launch_draft_advance(const int32_t* argmax, const float* prob, int32_t* tok, int64_t* pos, int32_t* step,
                          int32_t* list, float* plist, cudaStream_t st, const int32_t* map = nullptr);
void launch_gather_cols(const uint32_t* src, uint32_t* dst, int R, int V, const int32_t* map, int N, cudaStream_t st);
void launch_gather_cols(const __half* src, __half* dst, int R, int V, const int32_t* map, int N, cudaStream_t st);
void launch_stage_gate(uint64_t* word, uint64_t e, cudaStream_t st);  // N5 G213 b1 (bpts.cu)
void launch_stage_hash(const float* lo, const __half* out, int n, uint64_t* slot, cudaStream_t st);  // TEST ONLY
namespace carthage {
void residual_tables(const int8_t* x, int M, int K, uint8_t* tl, uint8_t* th);
void residual_gemv(const uint8_t* lo, const uint16_t* s16, int N, int K, int M, const uint8_t* tl, const uint8_t* th,
                   const float* xs, float* y);
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)
#ifdef CARTHAGE_DEBUG_LAUNCH  // F7: as engine_internal.h
#define LAUNCH_CHECK() CK(cudaPeekAtLastError())
#else
#define LAUNCH_CHECK() do {} while (0)
#endif
// N5 G213 b1 (round 2 #3 / round 15 #4): no host sync and no compute off st_ while a stage is pending (a gate would
// hold it: deadlock, or a draft kernel beside a spinning gate). Pending only inside forward_verify; checked always (a
// bool), not only in a debug build.
#define SA_IDLE() do { if (sa_terminal_) throw std::runtime_error(std::string("BPTS engine: ") + __func__ + \
                                                                 ": the engine is unusable after a failed stage-ahead drain"); \
                      if (sa_pend_.live) throw std::runtime_error(std::string("BPTS stage-ahead: ") + __func__ + \
                                                                  " while a stage is pending"); } while (0)

namespace carthage {

// ---- N5 G213 b1: the stage-ahead probe, process-wide (research/n5/plans/2026-11-10_g213_b1_stage_ahead.md) ----
// One per process however the engine is linked (this translation unit). The probe runs once per (device, context,
// context id) under g_probe_mu (rounds 9 / 10); results live in a fixed array of 16 process-lifetime records (round
// 15 #3); the lock-free query reads the last published state, an immutable static string (resolution 4: a record's
// text is the record). A post-publication timeout sets the fatal latch: every later init throws before any CUDA work.
using StageWord = cuda::atomic_ref<uint64_t, cuda::thread_scope_system>;  // the only access to an epoch word (round 15)
static_assert(StageWord::required_alignment <= 8 && StageWord::is_always_lock_free, "the epoch word: 8 bytes, lock-free");

namespace {
struct ProbeRec { int dev; CUcontext ctx; unsigned long long id; const char* text; };  // text: "on" / "off: <reason>"
std::mutex g_probe_mu;
ProbeRec g_recs[16];
int g_nrec = 0;
std::atomic<bool> g_fatal{false};
std::atomic<const char*> g_state{"unknown"};
const char kFatalState[] = "fatal: the stage-ahead probe did not complete after its publication";
const char kLatched[] = "BPTS: a previous stage-ahead probe left the CUDA context unusable; restart the process "
                        "(CARTHAGE_STAGE_AHEAD=0 runs the old path)";
const char kTimeout[] = "BPTS stage-ahead probe: the gate did not complete within 1 s of its publication; the CUDA "
                        "context may hold a spinning kernel: restart the process with CARTHAGE_STAGE_AHEAD=0";

// resolution 2 / round 15 #2: the driver entry points, resolved once without linking libcuda
struct DriverFns {
    CUresult (*mode)(CUmoduleLoadingMode*) = nullptr;
    CUresult (*cur)(CUcontext*) = nullptr;
    CUresult (*id)(CUcontext, unsigned long long*) = nullptr;
    const char* missing = nullptr;  // the off reason, a static string
};
const DriverFns& driver_fns() {
    static const DriverFns f = [] {
        DriverFns d;
        auto get = [&d](const char* name, void** fn, const char* why) {
            cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
            if (cudaGetDriverEntryPointByVersion(name, fn, 12000, cudaEnableDefault, &q) != cudaSuccess ||
                q != cudaDriverEntryPointSuccess || !*fn) {
                *fn = nullptr;
                (void)cudaGetLastError();
                if (!d.missing) d.missing = why;
            }
        };
        get("cuModuleGetLoadingMode", (void**)&d.mode, "driver entry point cuModuleGetLoadingMode");
        get("cuCtxGetCurrent", (void**)&d.cur, "driver entry point cuCtxGetCurrent");
        get("cuCtxGetId", (void**)&d.id, "driver entry point cuCtxGetId");
        return d;
    }();
    return f;
}

// N5 G213 b1 (Codex code r3 #2): CUDA reads CUDA_MODULE_LOADING / CUDA_MODULE_DATA_LOADING through getenv when it
// initialises, which may have happened before this engine. If both match the environment the process was exec'd with
// (/proc/self/environ, which setenv / os.environ do not change), every CUDA init in the process saw these values; a
// difference means a variable was changed in-process, perhaps after CUDA started, so getenv cannot be trusted
bool loading_env_changed() {
    FILE* f = fopen("/proc/self/environ", "rb");
    if (!f) return true;
    std::string env;
    char buf[4096];
    for (size_t k; (k = fread(buf, 1, sizeof buf, f)) > 0;) env.append(buf, k);
    fclose(f);
    // Codex code r4 #2: lazy function finalization too, and its exec-time value must not enable it
    for (const char* key : {"CUDA_MODULE_LOADING", "CUDA_MODULE_DATA_LOADING", "CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION"}) {
        const std::string pre = std::string(key) + "=";
        const char* initial = nullptr;
        for (size_t i = 0; i < env.size();) {
            const size_t j = env.find('\0', i);
            const size_t e = j == std::string::npos ? env.size() : j;
            if (env.compare(i, pre.size(), pre) == 0) initial = env.c_str() + i + pre.size();
            i = e + 1;
        }
        const char* now = getenv(key);
        if ((initial == nullptr) != (now == nullptr) || (initial && strcmp(initial, now))) return true;
        if (initial && !strcmp(key, "CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION") && !strcmp(initial, "1")) return true;
    }
    return false;
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// round 22: the publisher thread, the mapped word and the payload are one RAII object; every exit path wakes the
// thread (a still-armed probe is then published by it, so the drain completes), joins it, drains, and only then frees
// - except after the fatal timeout (leak: a gate may still spin, and cudaFree / synchronisation would block on it)
struct Probe {
    static constexpr int N = 1024;
    uint64_t *word = nullptr, *dword = nullptr;
    float *payload = nullptr, *dpayload = nullptr, *hcopy = nullptr;
    __half* hout = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t a = nullptr, b = nullptr, c = nullptr;
    std::thread pub;
    std::mutex m;
    std::condition_variable cv;
    bool wake = false, hang = false, leak = false;
    std::atomic<int> state{0};  // 1 armed -> 2 published by init | 3 published by the fallback (round 22 #3)
    void publish() {  // the single winner's release store (CARTHAGE_TEST_PROBE_HANG=1: skipped, so B never completes)
        if (!hang) StageWord(*word).store(1, cuda::memory_order_release);
    }
    void arm() {  // round 21: unless init publishes first, the publisher does after 2 s (launch serialization)
        state.store(1);
        pub = std::thread([this] {
            std::unique_lock<std::mutex> g(m);
            cv.wait_for(g, std::chrono::seconds(2), [this] { return wake; });
            g.unlock();
            int armed = 1;
            if (state.compare_exchange_strong(armed, 3)) publish();
        });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> g(m);
            wake = true;
        }
        cv.notify_all();
        if (pub.joinable()) pub.join();
    }
    ~Probe() {
        stop();
        if (leak) return;
        if (s) cudaStreamSynchronize(s);
        for (cudaEvent_t e : {a, b, c}) if (e) cudaEventDestroy(e);
        if (s) cudaStreamDestroy(s);
        for (void* p : {(void*)word, (void*)payload, (void*)hcopy, (void*)hout}) if (p) cudaFreeHost(p);
    }
};

// rounds 6 / 7 / 14 / 21 / 22, production-shaped: [event A, gate(word >= 1), event B, the combine reading a host
// payload zero-copy (yhi = 0, no bias: out = half(payload)), an H2D copy of it, event C] on a private stream. A must
// complete, B must stay not-ready for 50 ms while the word is 0, then init publishes and C must complete within 1 s
// (else fatal); both consumers' bytes are compared with the host's. Returns nullptr or the static "off: <reason>".
const char* run_probe(float* yhi, float* copy, __half* out, double* ms) {
    Probe p;
    const char* hg = getenv("CARTHAGE_TEST_PROBE_HANG");
    p.hang = hg && hg[0] == '1';
    const int N = Probe::N;
    CK(cudaHostAlloc((void**)&p.word, 64, cudaHostAllocMapped));
    new (p.word) uint64_t(0);
    CK(cudaHostGetDevicePointer((void**)&p.dword, p.word, 0));
    CK(cudaHostAlloc((void**)&p.payload, N * 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&p.dpayload, p.payload, 0));
    CK(cudaMallocHost((void**)&p.hcopy, N * 4));
    CK(cudaMallocHost((void**)&p.hout, N * 2));
    for (int i = 0; i < N; ++i) p.payload[i] = (float)((i * 37) % 1999 - 999) * 0.125f;  // fully written before arming
    CK(cudaStreamCreateWithFlags(&p.s, cudaStreamNonBlocking));
    for (cudaEvent_t* e : {&p.a, &p.b, &p.c}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    CK(cudaMemsetAsync(yhi, 0, N * 4, p.s));
    CK(cudaStreamSynchronize(p.s));
    const auto t0 = std::chrono::steady_clock::now();
    p.arm();
    CK(cudaEventRecord(p.a, p.s));
    launch_stage_gate(p.dword, 1, p.s);
    CK(cudaGetLastError());
    CK(cudaEventRecord(p.b, p.s));
    launch_bpts_combine(yhi, p.dpayload, nullptr, out, 1, N, p.s);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(copy, p.payload, N * 4, cudaMemcpyHostToDevice, p.s));
    CK(cudaEventRecord(p.c, p.s));
    CK(cudaEventSynchronize(p.a));  // the stream has reached the gate
    bool early = false;
    for (const auto t1 = std::chrono::steady_clock::now(); ms_since(t1) < 50;) {
        const cudaError_t e = cudaEventQuery(p.b);
        if (e == cudaSuccess) { early = true; break; }
        if (e != cudaErrorNotReady) CK(e);
        std::this_thread::yield();
    }
    int armed = 1;
    if (p.state.compare_exchange_strong(armed, 2)) p.publish();
    p.stop();
    bool done = false;
    for (const auto t2 = std::chrono::steady_clock::now(); ms_since(t2) < 1000;) {
        const cudaError_t e = cudaEventQuery(p.c);
        if (e == cudaSuccess) { done = true; break; }
        if (e != cudaErrorNotReady) CK(e);
        std::this_thread::yield();
    }
    if (!done) {  // round 7 #1 / round 8 #2: fatal, every probe resource kept, the latch set before the throw
        p.leak = true;
        g_fatal.store(true);
        throw std::runtime_error(kTimeout);
    }
    CK(cudaMemcpyAsync(p.hout, out, N * 2, cudaMemcpyDeviceToHost, p.s));
    CK(cudaMemcpyAsync(p.hcopy, copy, N * 4, cudaMemcpyDeviceToHost, p.s));
    CK(cudaStreamSynchronize(p.s));
    *ms = ms_since(t0);
    if (p.state.load(std::memory_order_acquire) == 3) return "off: launch serialization observed";
    if (early) return "off: the gate did not block";
    for (int i = 0; i < N; ++i) {
        const __half want = __float2half(p.payload[i]);
        if (memcmp(&p.hout[i], &want, 2) || memcmp(&p.hcopy[i], &p.payload[i], 4)) return "off: probe payload mismatch";
    }
    return nullptr;
}
}  // namespace

const char* stage_ahead_state() { return g_fatal.load() ? kFatalState : g_state.load(std::memory_order_acquire); }

void stage_ahead_check_latch() {
    if (g_fatal.load()) throw std::runtime_error(kLatched);
}

const char* stage_ahead_probe(float* yhi, float* copy, __half* out) {
    std::lock_guard<std::mutex> g(g_probe_mu);
    stage_ahead_check_latch();
    const DriverFns& f = driver_fns();
    if (f.missing) return f.missing;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaFree(nullptr));  // the context exists (cudart creates it lazily)
    CUcontext ctx = nullptr;
    unsigned long long id = 0;
    if (f.cur(&ctx) != CUDA_SUCCESS || !ctx || f.id(ctx, &id) != CUDA_SUCCESS)
        throw std::runtime_error("BPTS stage-ahead probe: no current CUDA context");
    for (int i = 0; i < g_nrec; ++i)
        if (g_recs[i].dev == dev && g_recs[i].ctx == ctx && g_recs[i].id == id) {
            fprintf(stderr, "BPTS stage-ahead probe: cached, %s (device %d, context id %llu)\n", g_recs[i].text, dev, id);
            g_state.store(g_recs[i].text, std::memory_order_release);
            return strcmp(g_recs[i].text, "on") ? g_recs[i].text + 5 : nullptr;
        }
    if (g_nrec == 16) {  // round 15 #3: a 17th key is answered by a static record, never written
        g_state.store("off: probe cache exhausted", std::memory_order_release);
        return "probe cache exhausted";
    }
    double ms = 0;
    const char* off = run_probe(yhi, copy, out, &ms);
    const char* text = off ? off : "on";
    g_recs[g_nrec] = ProbeRec{dev, ctx, id, text};
    ++g_nrec;
    g_state.store(text, std::memory_order_release);
    fprintf(stderr, "BPTS stage-ahead probe: ran, %s in %.1f ms (device %d, context id %llu)\n", text, ms, dev, id);
    return off ? off + 5 : nullptr;
}

#ifdef CARTHAGE_BPTS_TEST_HOOKS
void stage_ahead_test_hold_mutex(bool hold) {
    if (hold) g_probe_mu.lock();
    else g_probe_mu.unlock();
}
#endif

static const int MAXR = 16;    // rows of a verification pass (fp32 partial buffers, host residual buffers)
static const int PREF = BptsEngine::PREFILL_CHUNK;  // rows of a prefill chunk (shared activation buffers)
static const int RING = 64;    // draft KV ring positions (>= the longest speculative lineage, 2K + 2)
static const int CHAIN = 32;   // max draft steps per chain
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

BptsEngine::BptsEngine(const std::string& path, int max_len, int device, double lo_cache_mb, int slots)
    : max_len_(max_len), nslots_(slots) {
    try {
        if (slots < 1 || slots > MAXR) throw std::runtime_error("slots must be 1..16");
        init(path, device, lo_cache_mb);
    } catch (...) {
        release();
        throw;
    }
}

void* BptsEngine::dmalloc(size_t n) {
    void* p;
    CK(cudaMalloc(&p, n));
    dev_allocs_.push_back(p);
    return p;
}

void* BptsEngine::hmalloc(size_t n) {
    void* p;
    CK(cudaMallocHost(&p, n));
    pinned_allocs_.push_back(p);
    return p;
}

// N5 G1: this engine implements one feature set (Qwen2-style: pre-norm RMSNorm, SiLU, RoPE over the full head, no
// window / softcap / q-k norm / scales, dense FFN). A config asking for anything else would load and run wrong, so it
// is refused here, naming the key and value, before any allocation; so is a key this list does not know.
static void check_features(const cj::Value& c) {
    static const char* known[] = {"model_type", "hidden", "heads", "kv_heads", "head_dim", "intermediate", "layers",
                                  "vocab", "eps", "rope_theta", "tie_embeddings", "tied_embeddings", "qkv_bias",
                                  "bos_token_id", "eos_token_ids", "num_experts", "experts_per_tok", "norm_topk_prob",
                                  "qk_norm", "qk_head_norm", "norm_offset", "norm_layout", "act", "embed_scale",
                                  "residual_scale", "attn_scale", "logits_div", "attn_softcap", "final_softcap",
                                  "windows", "local_rope_theta", "fused", "raw", "hadamard",
                                  // N5 G218: tools/convert.py's newer keys, accepted at their neutral value only
                                  "kv_lora_rank", "q_lora_rank", "qk_nope", "qk_rope", "v_head_dim", "qk_permute",
                                  "mlp_bias", "o_bias", "no_rope", "rope_interleave", "shared_expert", "routed_scale",
                                  "moe_layers", "mamba_layers", "ssm_conv", "ssm_dt_limit", "ssm_dt_rank", "ssm_groups",
                                  "ssm_heads", "ssm_inner", "ssm_state"};
    auto refuse = [](const std::string& k, const std::string& v) {
        throw std::runtime_error("BPTS .cbin: config " + k + " = " + v + " is not implemented by this engine");
    };
    for (auto& kv : c.obj)
        if (std::find_if(std::begin(known), std::end(known), [&](const char* n) { return kv.first == n; }) == std::end(known))
            refuse(kv.first, "(unknown key)");
    auto num = [&](const char* k, double want) {
        if (c.has(k) && c[k].kind != cj::Value::Null && c[k].d() != want) refuse(k, std::to_string(c[k].d()));
    };
    auto flag = [&](const char* k) { if (c.has(k) && c[k].kind == cj::Value::Bool && c[k].tf()) refuse(k, "true"); };
    auto null = [&](const char* k) { if (c.has(k) && c[k].kind != cj::Value::Null) refuse(k, "(set)"); };
    num("num_experts", 0); num("experts_per_tok", 0);
    flag("qk_norm"); flag("qk_head_norm"); flag("norm_offset"); flag("fused");
    flag("tie_embeddings"); flag("tied_embeddings");  // the engine reads a separate head tensor
    if (c.has("norm_layout") && c["norm_layout"].s() != "pre") refuse("norm_layout", c["norm_layout"].s());
    if (c.has("act") && c["act"].s() != "silu") refuse("act", c["act"].s());
    num("embed_scale", 1.0); num("residual_scale", 1.0); num("logits_div", 1.0);
    num("attn_softcap", 0.0); num("final_softcap", 0.0);
    null("attn_scale"); null("local_rope_theta");  // the engine uses 1 / sqrt(head_dim) and one RoPE table
    // N5 G218: the newer keys must hold exactly their neutral value (the right kind too)
    auto zero = [&](const char* k) {
        if (c.has(k) && c[k].kind != cj::Value::Null && (c[k].kind != cj::Value::Num || c[k].d() != 0))
            refuse(k, c[k].kind == cj::Value::Num ? std::to_string(c[k].d()) : "(not 0)");
    };
    auto off = [&](const char* k) {
        if (c.has(k) && c[k].kind != cj::Value::Null && (c[k].kind != cj::Value::Bool || c[k].tf()))
            refuse(k, c[k].kind == cj::Value::Bool ? "true" : "(not false)");
    };
    for (const char* k : {"kv_lora_rank", "q_lora_rank", "qk_nope", "qk_rope", "ssm_conv", "ssm_dt_rank", "ssm_groups",
                          "ssm_heads", "ssm_inner", "ssm_state"})
        zero(k);  // no MLA, no SSM
    for (const char* k : {"mlp_bias", "o_bias", "no_rope", "rope_interleave", "shared_expert"}) off(k);
    if (c.has("routed_scale") && c["routed_scale"].kind != cj::Value::Null &&
        (c["routed_scale"].kind != cj::Value::Num || c["routed_scale"].d() != 1.0))
        refuse("routed_scale", c["routed_scale"].kind == cj::Value::Num ? std::to_string(c["routed_scale"].d()) : "(not 1)");
    if (c.has("v_head_dim") && c["v_head_dim"].kind != cj::Value::Null &&
        (c["v_head_dim"].kind != cj::Value::Num || (c["v_head_dim"].d() != 0 && c["v_head_dim"].d() != c["head_dim"].d())))
        refuse("v_head_dim", c["v_head_dim"].kind == cj::Value::Num ? std::to_string(c["v_head_dim"].d()) : "(not a number)");
    if (c.has("qk_permute") && c["qk_permute"].kind != cj::Value::Null &&
        (c["qk_permute"].kind != cj::Value::Str || !c["qk_permute"].s().empty()))
        refuse("qk_permute", c["qk_permute"].kind == cj::Value::Str ? c["qk_permute"].s() : "(not a string)");
    if (c.has("moe_layers") && c["moe_layers"].kind != cj::Value::Null) {
        if (c["moe_layers"].kind != cj::Value::Arr) refuse("moe_layers", "(not a list)");
        for (auto& m : c["moe_layers"].arr)
            if (m.kind != cj::Value::Bool || m.tf()) refuse("moe_layers", "an MoE layer");
    }
    if (c.has("mamba_layers") && c["mamba_layers"].kind != cj::Value::Null &&
        (c["mamba_layers"].kind != cj::Value::Arr || !c["mamba_layers"].arr.empty()))
        refuse("mamba_layers", "(set)");
    if (c.has("ssm_dt_limit") && c["ssm_dt_limit"].kind != cj::Value::Null) {  // neutral: [0, inf] (no clamp)
        const auto& a = c["ssm_dt_limit"];
        if (a.kind != cj::Value::Arr || a.arr.size() != 2 || a.arr[0].kind != cj::Value::Num || a.arr[0].d() != 0 ||
            a.arr[1].kind != cj::Value::Num || !(std::isinf(a.arr[1].d()) && a.arr[1].d() > 0))
            refuse("ssm_dt_limit", "(not [0, inf])");
    }
    if (c.has("windows"))
        for (auto& w : c["windows"].arr)
            if (w.d() != 0) refuse("windows", "a sliding window (" + std::to_string((long long)w.d()) + ")");
    if (c.has("raw") && c["raw"].has("rope_scaling") && c["raw"]["rope_scaling"].kind != cj::Value::Null)
        refuse("raw.rope_scaling", "(set)");  // the RoPE table is the plain one
    const long long D = c["head_dim"].i();
    if (D != 64 && D != 128) refuse("head_dim", std::to_string(D));  // the draft attention's instantiations (bpts.cu)
}

void BptsEngine::init(const std::string& path, int device, double lo_cache_mb) {
    stage_ahead_check_latch();  // N5 G213 b1 (round 8 #2): a fatal probe earlier in this process: no CUDA work at all
    require_cpu_isa("BPTS engine (CPU residual)");  // FOUND_ISSUES E1
    // spin-waiting for the CPU<->GPU hand-offs; must precede context creation (cudaSetDevice creates it on CUDA 12+)
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat sb;
    if (fstat(fd, &sb) != 0) { close(fd); throw std::runtime_error("cannot stat " + path); }  // round-2 C11
    const size_t fsize = sb.st_size;
    const char* base = (const char*)mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) throw std::runtime_error("mmap failed");
    struct MapGuard { const char* p; size_t n; ~MapGuard() { if (p) munmap((void*)p, n); } } map_guard{base, fsize};
    if (fsize < 16 || memcmp(base, "CBIN0001", 8)) throw std::runtime_error("not a .cbin");
    uint64_t hlen;
    memcpy(&hlen, base + 8, 8);
    if (hlen > fsize - 16) throw std::runtime_error("truncated .cbin header");
    const cj::Value h = cj::parse(std::string(base + 16, hlen));
    if (!h.has("bpts")) throw std::runtime_error("not a BPTS .cbin (tools/convert_bpts.py)");
    size_t blob = 16 + hlen;
    blob += (256 - blob % 256) % 256;
    if (blob > fsize) throw std::runtime_error("truncated .cbin file");
    const cj::Value& c = h["config"];
    H_ = c["hidden"].i(); NH_ = c["heads"].i(); KVH_ = c["kv_heads"].i(); D_ = c["head_dim"].i();
    I_ = c["intermediate"].i(); L_ = c["layers"].i(); V_ = c["vocab"].i(); eps_ = (float)c["eps"].d();
    for (auto& e : c["eos_token_ids"].arr) eos.push_back((int)e.i());
    // weights stored as W R (block Hadamard): every layer input is rotated in the quantizer; the head's never
    hadamard_ = c.has("hadamard") && c["hadamard"].kind == cj::Value::Bool && c["hadamard"].tf();
    check_features(c);  // N5 G1: before any allocation and (Codex c3 #2) before the CUDA context
    // N5 G221: the draft vocabulary, validated here before any allocation (bound to this file's bytes [0, blob)); its
    // device copy is gathered LAST in init. An explicit CARTHAGE_DRAFT_VOCAB_N fails closed; one a tuning entry chose
    // (the runtime sets CARTHAGE_DRAFT_VOCAB_SRC=tuning) falls back to the full head, which emits the same tokens
    const char* dv_src = getenv("CARTHAGE_DRAFT_VOCAB_SRC");
    const bool dv_soft = dv_src && !strcmp(dv_src, "tuning");
    try {
        const carthage::DraftVocabCfg dc =
            carthage::draft_vocab_config(getenv("CARTHAGE_DRAFT_VOCAB_N"), getenv("CARTHAGE_DRAFT_VOCAB"), path);
        if (dc.n > 0) {
            carthage::DraftVocab dv = carthage::draft_vocab_load(dc.path, V_, fsize, (const uint8_t*)base, blob, dc.n);
            hdvmap_ = std::move(dv.map);
            dvn_ = dc.n;
            fprintf(stderr, "BPTS draft vocabulary: N %d of %d (%s), %s sha256 %s\n", dvn_, V_,
                    dv_soft ? "tuning" : "explicit", dc.path.c_str(), dv.sha256.c_str());
        }
    } catch (const std::exception& e) {
        if (!dv_soft) throw;
        fprintf(stderr, "BPTS draft vocabulary (tuning) refused, the full head drafts: %s\n", e.what());
        hdvmap_.clear();
        dvn_ = 0;
    }
    if (const cudaError_t e = cudaSetDeviceFlags(cudaDeviceScheduleSpin); e != cudaSuccess) {  // F7: say so, go on
        fprintf(stderr, "BPTS: cudaSetDeviceFlags(spin) failed: %s\n", cudaGetErrorString(e));
        cudaGetLastError();
    }
    CK(cudaSetDevice(device));
    const cj::Value& T = h["tensors"];
    for (auto& [n, t] : T.obj) {  // every tensor must lie inside the file's blob
        const long long o = t["offset"].i(), b = t["nbytes"].i(), bl = (long long)(fsize - blob);
        if (o < 0 || b < 0 || o > bl || b > bl - o) throw std::runtime_error("tensor " + n + " lies outside the file");
    }
    // host tensors: names ending in .lo and the embedding; everything else goes to the GPU arena, and the layers'
    // fp16 group scales are ALSO copied to the host for the CPU residual. `.cs` (fp32 per-64-chunk scales) is not
    // loaded: it holds exactly the group scales repeated per chunk (PREREG_CS1)
    auto ends = [](const std::string& n, const char* suf) {
        const size_t l = strlen(suf);
        return n.size() > l && n.compare(n.size() - l, l, suf) == 0;
    };
    auto is_host = [&](const std::string& n) { return n == "embed" || ends(n, ".lo"); };
    auto host_copy = [&](const std::string& n) { return is_host(n) || (n.rfind("layers.", 0) == 0 && ends(n, ".scales")); };
    size_t gpu = 0, host = 0;
    std::vector<std::pair<std::string, size_t>> goff, hoff;
    for (auto& [n, t] : T.obj) {
        const size_t nb = t["nbytes"].i(), al = (nb + 255) / 256 * 256;
        if (ends(n, ".cs")) continue;
        if (host_copy(n)) { hoff.push_back({n, host}); host += al; }
        if (!is_host(n)) { goff.push_back({n, gpu}); gpu += al; }
    }
    gpu_bytes_ = gpu;
    arena_ = dmalloc(gpu);
    host_.resize(host);
    std::map<std::string, const void*> ptr, hptr;
    for (auto& [n, o] : goff) {
        const cj::Value& t = T[n];
        CK(cudaMemcpy((char*)arena_ + o, base + blob + t["offset"].i(), t["nbytes"].i(), cudaMemcpyHostToDevice));
        ptr[n] = (char*)arena_ + o;
    }
    for (auto& [n, o] : hoff) {
        const cj::Value& t = T[n];
        memcpy(host_.data() + o, base + blob + t["offset"].i(), t["nbytes"].i());
        (is_host(n) ? ptr : hptr)[n] = host_.data() + o;
    }
    munmap((void*)base, fsize);
    map_guard.p = nullptr;
    auto P = [&](const std::string& n) -> const void* { auto it = ptr.find(n); return it == ptr.end() ? nullptr : it->second; };
    // X5 (Codex pre-merge P0): every tensor the engine reads must exist with exactly the bytes its shape implies - a
    // missing or undersized one would be dereferenced (null / out of bounds) on the first prefill, not refused here
    if (H_ <= 0 || NH_ <= 0 || KVH_ <= 0 || D_ <= 0 || I_ <= 0 || L_ <= 0 || V_ <= 0 || NH_ % KVH_ || H_ % 128 || I_ % 128 ||
        (NH_ * D_) % 128)
        throw std::runtime_error("BPTS .cbin: config dimensions are not a BPTS layout");
    auto need_bytes = [&](const std::string& n, long long bytes) {
        if (!T.has(n)) throw std::runtime_error("BPTS .cbin: tensor " + n + " is missing");
        if (T[n]["nbytes"].i() != bytes)
            throw std::runtime_error("BPTS .cbin: tensor " + n + " has " + std::to_string(T[n]["nbytes"].i()) +
                                     " bytes, its shape needs " + std::to_string(bytes));
    };
    const long long H = H_, V = V_, Dl = D_;
    need_bytes("embed", V * H * 2); need_bytes("final_norm", H * 2);
    need_bytes("lm_head.qweight", H / 8 * V * 4); need_bytes("lm_head.scales", H / 128 * V * 2); need_bytes("lm_head.offsets", H / 128 * V * 2);
    if (!T.has("rope_cos") || T["rope_cos"]["shape"].arr.size() != 2 || T["rope_cos"]["shape"][1].i() != D_ ||
        T["rope_cos"]["shape"][0].i() < 1)
        throw std::runtime_error("BPTS .cbin: rope_cos must be [rows, head_dim]");
    need_bytes("rope_cos", T["rope_cos"]["shape"][0].i() * Dl * 2); need_bytes("rope_sin", T["rope_cos"]["shape"][0].i() * Dl * 2);
    auto lin = [&](const std::string& n, int want_n, int want_k) {
        if (!h["linears"].has(n)) throw std::runtime_error("BPTS .cbin: linear " + n + " is missing");
        const cj::Value& m = h["linears"][n];
        BLinear L;
        L.group = m["group"].i(); L.n = m["n"].i(); L.k = m["k"].i();
        if (L.n != want_n || L.k != want_k || L.k % 128 || L.n % 32)
            throw std::runtime_error("BPTS .cbin: linear " + n + " is " + std::to_string(L.n) + " x " + std::to_string(L.k) +
                                     ", the config needs " + std::to_string(want_n) + " x " + std::to_string(want_k));
        const long long ln = L.n, lk = L.k;
        need_bytes(n + ".hi", lk * 3 / 32 * ln * 4); need_bytes(n + ".lo", lk * ln / 8);
        need_bytes(n + ".scales", lk / 128 * ln * 2); need_bytes(n + ".offsets", lk / 128 * ln * 2);
        if (T.has(n + ".bias")) need_bytes(n + ".bias", ln * 2);
        L.hi = (const uint32_t*)P(n + ".hi"); L.scales = (const __half*)P(n + ".scales");
        L.offsets = (const __half*)P(n + ".offsets"); L.bias = (const __half*)P(n + ".bias");
        L.lo = (const uint8_t*)P(n + ".lo");
        if (!L.hi || !L.scales || !L.offsets || !L.lo || L.n <= 0 || L.k <= 0)  // round-2 C8
            throw std::runtime_error("BPTS .cbin: linear " + n + " is missing hi / lo / scales / offsets or has no shape");
        auto hs = hptr.find(n + ".scales");
        L.hs = hs == hptr.end() ? nullptr : (const uint16_t*)hs->second;
        if (L.group != 128) throw std::runtime_error(n + ": the CPU residual reads per-128 group scales; group " + std::to_string(L.group));
        return L;
    };
    for (int i = 0; i < L_; ++i) {
        const std::string p = "layers." + std::to_string(i);
        BLayer B;
        need_bytes(p + ".in_norm", H * 2); need_bytes(p + ".post_norm", H * 2);
        B.in_norm = (const __half*)P(p + ".in_norm"); B.post_norm = (const __half*)P(p + ".post_norm");
        B.q = lin(p + ".q", NH_ * D_, H_); B.k = lin(p + ".k", KVH_ * D_, H_); B.v = lin(p + ".v", KVH_ * D_, H_);
        B.o = lin(p + ".o", H_, NH_ * D_);
        B.gate = lin(p + ".gate", I_, H_); B.up = lin(p + ".up", I_, H_); B.down = lin(p + ".down", H_, I_);
        size_t off = 0;
        for (BLinear* l : {&B.q, &B.k, &B.v, &B.o, &B.gate, &B.up, &B.down}) {
            l->lo_off = off;
            off += ((size_t)l->n * l->k / 8 + 255) / 256 * 256;
        }
        layer_lo_bytes_ = std::max(layer_lo_bytes_, off);  // ring slot size: the largest layer
        layers_.push_back(B);
    }
    // cache the low planes of whole layers (from layer 0) in VRAM while the budget allows
    double budget = lo_cache_mb * 1048576.0;
    size_t lo_free0 = 0, lo_tot = 0;
    cudaMemGetInfo(&lo_free0, &lo_tot);
    for (int i = 0; i < L_ && budget > 0; ++i) {
        size_t need = 0;
        BLinear* ls[7] = {&layers_[i].q, &layers_[i].k, &layers_[i].v, &layers_[i].o, &layers_[i].gate, &layers_[i].up, &layers_[i].down};
        for (auto* l : ls) need += (size_t)(l->k / 32) * l->n * 4;
        if (need > budget) break;
        for (auto* l : ls) {
            std::vector<uint32_t> w = lo_to_gpu_words(l->lo, l->n, l->k);
            uint32_t* d = (uint32_t*)dmalloc(w.size() * 4);
            CK(cudaMemcpy(d, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
            l->lo_gpu = d;
        }
        budget -= need;
        cached_layers = i + 1;
    }
    if (cached_layers > 0) {  // FOUND_ISSUES #5: the budget counts nominal bytes; say what the cache really took
        size_t lo_free1 = 0;
        cudaMemGetInfo(&lo_free1, &lo_tot);
        fprintf(stderr, "BPTS LO cache: %d layers, nominal %.1f MiB of the %.0f MiB budget, device memory taken %.1f MiB "
                        "(cudaMalloc rounding)\n", cached_layers, lo_cache_mb - budget / 1048576.0, lo_cache_mb,
                (double)(lo_free0 - lo_free1) / 1048576.0);
    }
    head_qw_ = (const uint32_t*)P("lm_head.qweight"); head_s_ = (const __half*)P("lm_head.scales");
    head_o_ = (const __half*)P("lm_head.offsets"); final_norm_ = (const __half*)P("final_norm");
    rope_cos_ = (const __half*)P("rope_cos"); rope_sin_ = (const __half*)P("rope_sin");
    embed_ = (const __half*)P("embed");
    if (max_len_ > T["rope_cos"]["shape"][0].i()) {  // X5 L4: a longer table from tools/rope_extend.py, or refuse
        const char* rp = getenv("CARTHAGE_ROPE_TABLE");
        if (!rp) throw std::runtime_error("max_len exceeds the RoPE table (CARTHAGE_ROPE_TABLE: tools/rope_extend.py)");
        const size_t n0 = (size_t)T["rope_cos"]["shape"][0].i(), d = (size_t)D_;
        FILE* f = fopen(rp, "rb");
        if (!f) throw std::runtime_error(std::string("CARTHAGE_ROPE_TABLE: cannot open ") + rp);
        char magic[8];
        uint64_t hd[3];
        const bool ok_head = fread(magic, 1, 8, f) == 8 && memcmp(magic, "ROPEX001", 8) == 0 && fread(hd, 8, 3, f) == 3;
        if (!ok_head || hd[0] < (uint64_t)max_len_ || hd[0] > (1u << 20) || hd[1] != d || hd[2] != n0) {  // rows bounded
            fclose(f);
            throw std::runtime_error("CARTHAGE_ROPE_TABLE: not an extension of this model's table to max_len");
        }
        std::vector<__half> tc(hd[0] * d), ts(hd[0] * d), b0(n0 * d), b1(n0 * d);
        const bool ok = fread(tc.data(), 2, tc.size(), f) == tc.size() && fread(ts.data(), 2, ts.size(), f) == ts.size();
        fclose(f);
        if (!ok) throw std::runtime_error("CARTHAGE_ROPE_TABLE: truncated");
        CK(cudaMemcpy(b0.data(), rope_cos_, b0.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b1.data(), rope_sin_, b1.size() * 2, cudaMemcpyDeviceToHost));
        if (memcmp(b0.data(), tc.data(), b0.size() * 2) || memcmp(b1.data(), ts.data(), b1.size() * 2))
            throw std::runtime_error("CARTHAGE_ROPE_TABLE: its first rows differ from the model's table (refused)");
        // only the max_len rows a position can index (X5 cap policy: the whole file's rows cost a 10,240-row sidecar
        // 8 MiB the VRAM model could not see; device memory now follows max_len, whichever sidecar is given)
        const size_t used = (size_t)max_len_ * d * 2;
        __half* dc = (__half*)dmalloc(used);
        __half* ds = (__half*)dmalloc(used);
        CK(cudaMemcpy(dc, tc.data(), used, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ds, ts.data(), used, cudaMemcpyHostToDevice));
        rope_cos_ = dc;
        rope_sin_ = ds;
    }
    const size_t kvn = (size_t)KVH_ * max_len_ * D_;
    for (int i = 0; i < L_; ++i) {  // [slots, KVH, max_len, D] per layer
        kc_.push_back((__half*)dmalloc(kvn * nslots_ * 2));
        vc_.push_back((__half*)dmalloc(kvn * nslots_ * 2));
    }
    const size_t QO = (size_t)NH_ * D_, KO = (size_t)KVH_ * D_, KM = std::max((size_t)I_, (size_t)H_);
    auto al = [this](void** p, size_t n) { *p = dmalloc(n); };
    auto ah = [this](void** p, size_t n) { *p = hmalloc(n); };
    al((void**)&x_, PREF * H_ * 2); al((void**)&h_, PREF * H_ * 2); al((void**)&y_, PREF * H_ * 2);
    al((void**)&qp_, PREF * QO * 2); al((void**)&kp_, PREF * KO * 2); al((void**)&vp_, PREF * KO * 2);
    al((void**)&q_, PREF * QO * 2); al((void**)&att_, PREF * QO * 2);
    al((void**)&g_, PREF * I_ * 2); al((void**)&u_, PREF * I_ * 2); al((void**)&m_, PREF * I_ * 2);
    al((void**)&logits_, (size_t)MAXR * V_ * 2);
    for (int i = 0; i < 3; ++i) { al((void**)&yhi_[i], MAXR * KM * 4); al((void**)&ylo_[i], MAXR * KM * 4); }
    al((void**)&qa_, PREF * KM); al((void**)&qxs_, PREF * (KM / 64) * 4); al((void**)&qasum_, PREF * (KM / 64) * 4);
    al((void**)&argmax_, MAXR * 4); al((void**)&dprob_, 64);
    // draft chain: its own 1-row activations, KV ring, device-side token / position / split / step
    al((void**)&dx_, H_ * 2); al((void**)&dh_, H_ * 2); al((void**)&dy_, H_ * 2);
    al((void**)&dqp_, QO * 2); al((void**)&dkp_, KO * 2); al((void**)&dvp_, KO * 2);
    al((void**)&dq_, QO * 2); al((void**)&datt_, QO * 2);
    al((void**)&dg_, I_ * 2); al((void**)&du_, I_ * 2); al((void**)&dm_, I_ * 2); al((void**)&dlogits_, V_ * 2);
    al((void**)&dqa_, KM); al((void**)&dqxs_, (KM / 64) * 4); al((void**)&dqasum_, (KM / 64) * 4);
    ds_.resize(nslots_);
    const size_t ringn = (size_t)KVH_ * RING * D_;
    for (int i = 0; i < L_; ++i) {  // one ring buffer per layer, a section per user (batched drafting indexes by slot)
        __half* k = (__half*)dmalloc(ringn * nslots_ * 2);
        __half* v = (__half*)dmalloc(ringn * nslots_ * 2);
        for (int u = 0; u < nslots_; ++u) { ds_[u].kr.push_back(k + u * ringn); ds_[u].vr.push_back(v + u * ringn); }
    }
    for (DraftSlot& d : ds_) {  // per user: the draft chain's device-side state and pinned staging
        al((void**)&d.dtok, 4); al((void**)&d.dstep, 4); al((void**)&d.dpos, 8); al((void**)&d.dsplit, 8);
        al((void**)&d.dlist, CHAIN * 4); al((void**)&d.dplist, CHAIN * 4);
        ah((void**)&d.hci32, 16); ah((void**)&d.hci64, 16); ah((void**)&d.hlist, CHAIN * 4);
        ah((void**)&d.hplist, CHAIN * 4);
        CK(cudaEventCreateWithFlags(&d.done, cudaEventDisableTiming));
    }
    load_slot(0);
    al((void**)&bx_, MAXR * H_ * 2); al((void**)&bh_, MAXR * H_ * 2); al((void**)&by_, MAXR * H_ * 2);
    al((void**)&bqp_, MAXR * QO * 2); al((void**)&bkp_, MAXR * KO * 2); al((void**)&bvp_, MAXR * KO * 2);
    al((void**)&bq_, MAXR * QO * 2); al((void**)&batt_, MAXR * QO * 2);
    al((void**)&bg_, MAXR * I_ * 2); al((void**)&bu_, MAXR * I_ * 2); al((void**)&bm_, MAXR * I_ * 2);
    al((void**)&blogits_, (size_t)MAXR * V_ * 2);
    al((void**)&bqa_, MAXR * KM); al((void**)&bqxs_, MAXR * (KM / 64) * 4); al((void**)&bqasum_, MAXR * (KM / 64) * 4);
    al((void**)&btok_, MAXR * 4); al((void**)&bstep_, 4); al((void**)&bargmax_, MAXR * 4); al((void**)&bprob_, MAXR * 4);
    al((void**)&bpos_, MAXR * 8); al((void**)&bsplit_, MAXR * 8); al((void**)&bslot_, MAXR * 8);
    al((void**)&blist_, MAXR * CHAIN * 4); al((void**)&bplist_, MAXR * CHAIN * 4);
    ah((void**)&hb32_, (MAXR + 1) * 4); ah((void**)&hb64_, 3 * MAXR * 8);
    ah((void**)&hblist_, MAXR * CHAIN * 4); ah((void**)&hbplist_, MAXR * CHAIN * 4);
    CK(cudaEventCreateWithFlags(&bdone_, cudaEventDisableTiming));
    const char* da = getenv("CARTHAGE_DRAFT_ATTN");  // O18a: GQA split-context draft attention; "old" = A/B switch
    if (!(da && !strcmp(da, "old"))) al((void**)&dpart_, (size_t)NH_ * draft_split_parts(max_len_, draft_split_chunk()) * (D_ + 2) * 4);
    const char* bd = getenv("CARTHAGE_BATCH_DRAFT");
    batch_draft_ = !(bd && bd[0] == '0');
    ah((void**)&hdlog_, (size_t)V_ * 2);  // one draft step's logits (speculative sampling)
    ah((void**)&hprob_, 64); al((void**)&slot_, PREF * 8); al((void**)&pos_, PREF * 8);
    al((void**)&w4_stage_, (size_t)I_ * H_ / 2);   // largest matrix (gate/up/down: I x H) at 4 bits
    al((void**)&lo_stage_, (size_t)I_ * H_ / 8);   // its low plane (1 bit)
    CK(cudaHostRegister(host_.data(), host_.size(), cudaHostRegisterDefault));  // page-locked: full-speed PCIe
    host_registered_ = true;
    ah((void**)&ha_, MAXR * KM); ah((void**)&hxs_, MAXR * (KM / 64) * 4);
    for (int i = 0; i < 3; ++i) ah((void**)&hlo_[i], MAXR * KM * 4);
    ah((void**)&hemb_, PREF * H_ * 2); ah((void**)&hrows_, 2 * PREF * 8); ah((void**)&hargmax_, MAXR * 4);
    tl_.resize((size_t)MAXR * KM / 4 * 16); th_.resize(tl_.size());
    int prio_lo, prio_hi;  // verification (the critical path) outranks the concurrent draft chain for SM slots
    CK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    CK(cudaStreamCreateWithPriority(&st_, cudaStreamNonBlocking, prio_hi));
    CK(cudaStreamCreateWithPriority(&dst_, cudaStreamNonBlocking, prio_lo));
    CK(cudaStreamCreateWithFlags(&cst_, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_quant_, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
        CK(cudaEventCreateWithFlags(&ev_ready_[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_free_[i], cudaEventDisableTiming));
    }
    CK(cudaMemset(slot_, 0, PREF * 8));
    stream_idx_.assign(L_, -1);
    const char* zc = getenv("CARTHAGE_ZERO_COPY");  // A/B switch; default on
    zero_copy_ = !(zc && zc[0] == '0');
    // steps drafted during a verification (0 = off). Default 0 since X5 (2026-11-01): on this build, depth 2 lost 1.6%
    // against depth 0 (quiet paired A/B, 4 block pairs all -1.4..-2.2%, research/x5/results/lps_pipe_ab2.log): the
    // chain fills the GPU's idle time during the CPU residual (idle 23.9 -> 0.2 ms per pass) and delays the verify
    // pass's own kernels (wait for the quantized input 11.7 -> 19.1 ms per pass). Exactness is unaffected either way.
    const char* pl = getenv("CARTHAGE_PIPELINE");
    pipe_depth_ = pl ? atoi(pl) : 0;
    const char* o18 = getenv("CARTHAGE_O18B");      // O18b: multi-row verify attention (KEPT 2026-10-16; =0 turns it off)
    o18b_ = !(o18 && o18[0] == '0');
    if (const char* ev = getenv("CARTHAGE_COPY_DRAFT")) copy_k_ = std::max(0, std::min(15, atoi(ev)));
    if (const char* ev = getenv("CARTHAGE_COPY_MIN")) copy_min_ = std::max(1, atoi(ev));
    if (const char* ev = getenv("CARTHAGE_COPY_ADAPT")) copy_adapt_ = atoi(ev) != 0;
    const char* dt = getenv("CARTHAGE_DRAFT_TAU");  // R7b(2): confidence-gated draft length, exact (0 = off)
    draft_tau_ = dt ? (float)atof(dt) : 0.f;
    // V1 buffers only when V1 is on, and LAST in init: the default path keeps its exact allocation trace, and with V1 the
    // trace differs only by these 4 allocations (no renumbering of the others) - the gate's readback rule relies on it
    if (v1_) {
        al((void**)&vam_out_, MAXR * 4); al((void**)&vam_pv_, MAXR * 64 * 4); al((void**)&vam_pi_, MAXR * 64 * 4);
        CK(cudaMallocHost(&vam_host_, MAXR * 4)); pinned_allocs_.push_back(vam_host_);  // freed in release()
    }
    // X5 GER (streamed layers computed as CPU-residual layers; CARTHAGE_GER=0: the full W4 GEMV, A/B): its output
    // buffers LAST, only for a streaming-capable run (allocated when set_stream_layers first streams)
    const char* ge = getenv("CARTHAGE_GER");
    ger_ = !(ge && ge[0] == '0');
    // PF-OV staging LAST as well (the other allocations keep their order)
    const char* po = getenv("CARTHAGE_PF_OVERLAP");
    pf_ov_ = !(po && po[0] == '0');
    if (pf_ov_) {
        al((void**)&lo_stage2_, (size_t)I_ * H_ / 8);
        CK(cudaStreamCreateWithFlags(&pst_, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            CK(cudaEventCreateWithFlags(&pf_ready_[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&pf_free_[i], cudaEventDisableTiming));
        }
    }
    if (dvn_ > 0) {  // N5 G221: LAST, so the default path keeps its exact allocation trace
        const int W = H_ / 8, G = H_ / 128;
        const size_t first = dev_allocs_.size();
        try {
            al((void**)&dvqw_, (size_t)W * dvn_ * 4); al((void**)&dvs_, (size_t)G * dvn_ * 2);
            al((void**)&dvo_, (size_t)G * dvn_ * 2); al((void**)&dvmap_, (size_t)dvn_ * 4);
        } catch (const std::exception& e) {
            if (!dv_soft) throw;
            for (size_t i = first; i < dev_allocs_.size(); ++i) cudaFree(dev_allocs_[i]);
            dev_allocs_.resize(first);
            (void)cudaGetLastError();  // clear the failed cudaMalloc's error, so later checks do not see it
            dvqw_ = nullptr; dvs_ = dvo_ = nullptr; dvmap_ = nullptr; hdvmap_.clear(); dvn_ = 0;
            fprintf(stderr, "BPTS draft vocabulary (tuning): allocation failed, the full head drafts: %s\n", e.what());
        }
        if (dvn_ > 0) {  // a gather error is never recoverable (the context may be unusable): init throws
            CK(cudaMemcpyAsync(dvmap_, hdvmap_.data(), (size_t)dvn_ * 4, cudaMemcpyHostToDevice, st_));
            launch_gather_cols(head_qw_, dvqw_, W, V_, dvmap_, dvn_, st_);
            launch_gather_cols(head_s_, dvs_, G, V_, dvmap_, dvn_, st_);
            launch_gather_cols(head_o_, dvo_, G, V_, dvmap_, dvn_, st_);
            CK(cudaGetLastError());
            CK(cudaStreamSynchronize(st_));
        }
    }
    sa_setup();  // N5 G213 b1: LAST (its pinned word and events; the probe borrows yhi_[0] / ylo_[0] / y_ as scratch)
}

// N5 G213 b1: eligibility (rounds 5, 15-18, 21), the cached probe, then the epoch word. Every rule that fails leaves
// the old path and logs "stage-ahead: off (<reason>)"; the module loading mode is always logged (the startup matrix).
void BptsEngine::sa_setup() {
    if (const char* hp = getenv("CARTHAGE_TEST_STAGE_HASH"); hp && *hp) {  // TEST ONLY: both paths hash every linear
        sa_hash_ = (uint64_t*)dmalloc((size_t)L_ * 7 * 2 * 8);
        sa_hhash_ = (uint64_t*)hmalloc((size_t)L_ * 7 * 2 * 8);
        sa_hfile_ = fopen(hp, "a");
        if (!sa_hfile_) throw std::runtime_error(std::string("CARTHAGE_TEST_STAGE_HASH: cannot open ") + hp);
    }
    const DriverFns& f = driver_fns();
    CUmoduleLoadingMode mode = CU_MODULE_LAZY_LOADING;
    const bool have_mode = f.mode && f.mode(&mode) == CUDA_SUCCESS;
    fprintf(stderr, "BPTS module loading: %s\n", !have_mode ? "unknown" : mode == CU_MODULE_EAGER_LOADING ? "EAGER" : "LAZY");
    auto is = [](const char* k, const char* v) { const char* e = getenv(k); return e && !strcmp(e, v); };
    auto pinned = [](const void* p) {
        cudaPointerAttributes a{};
        const bool ok = cudaPointerGetAttributes(&a, p) == cudaSuccess && a.type == cudaMemoryTypeHost;
        (void)cudaGetLastError();
        return ok;
    };
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp pr{};
    CK(cudaGetDeviceProperties(&pr, dev));
    double cc = pr.major + pr.minor / 10.0;
    if (const char* fc = getenv("CARTHAGE_TEST_FAKE_CC")) cc = atof(fc);  // TEST ONLY: the unsupported-device stub
    const char* sa = getenv("CARTHAGE_STAGE_AHEAD");
    const char* sk = getenv("CARTHAGE_TEST_SKIP_ENV_CHECKS");  // TEST ONLY (round 21): the probe must catch it
    const bool skip_env = sk && sk[0] == '1';
    const char* why = nullptr;
    // opt-in until b1 passes its timed gate (FIXES G213): unset -> off, 0 -> disabled, 1 -> the checks below
    if (!sa) why = "not enabled (CARTHAGE_STAGE_AHEAD=1 opts in)";
    else if (strcmp(sa, "1")) why = "disabled";
    else if (nslots_ > 1) why = "multi-slot";  // round 15 #4: batched drafting runs on dst_ during verification
    else if (pipe_depth_ > 0) why = "pipeline";
    else if (!skip_env && is("CUDA_LAUNCH_BLOCKING", "1")) why = "CUDA_LAUNCH_BLOCKING=1";  // round 5 #1
    else if (!skip_env && getenv("CUDA_INJECTION64_PATH")) why = "injected tool (CUDA_INJECTION64_PATH)";
    else if (is("CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION", "1")) why = "lazy function finalization";  // round 18 #1
    else if (cc < 7.0) why = "compute capability < 7.0";  // round 16 #2: __nanosleep
    else if (f.missing) why = f.missing;
    else if (loading_env_changed()) why = "loading variables changed after process start";
    else if (!have_mode || mode != CU_MODULE_EAGER_LOADING) why = "lazy module loading";  // round 5 #2
    else if (!is("CUDA_MODULE_DATA_LOADING", "EAGER")) why = "lazy data loading";  // rounds 16 / 17
    else if (!pinned(ha_) || !pinned(hxs_) || !pinned(hlo_[0]) || !pinned(hlo_[1]) || !pinned(hlo_[2]) ||
             !pinned(host_.data()))
        why = "unpinned host buffer";  // round 1 #2 / round 2 #3: no copy in the pass may block the host
    if (!why) {
        try {
            why = stage_ahead_probe(yhi_[0], ylo_[0], y_);
        } catch (...) {
            if (g_fatal.load()) sa_terminal_ = true;  // release() keeps everything: a probe gate may still spin
            throw;
        }
    }
    if (why) {
        fprintf(stderr, "BPTS stage-ahead: off (%s)\n", why);
        return;
    }
    CK(cudaHostAlloc((void**)&sa_word_, 64, cudaHostAllocMapped));  // one cache line; 8-byte aligned (round 1 #5)
    pinned_allocs_.push_back(sa_word_);
    new (sa_word_) uint64_t(0);  // round 15: a plain uint64_t, accessed only through StageWord
    sa_epoch_ = 0;
    CK(cudaHostGetDevicePointer((void**)&sa_dword_, sa_word_, 0));
    for (cudaEvent_t& e : sa_evq_) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    if (const char* fd = getenv("CARTHAGE_TEST_FAIL_DRAIN")) sa_fail_drain_ = fd[0] == '1';  // TEST ONLY
    if (const char* fs = getenv("CARTHAGE_TEST_FAIL_STAGE")) {  // TEST ONLY: N:WHERE[,N:WHERE...]
        static const char* where[] = {"wait", "evq", "publish", "flush"};
        for (const char* c = fs; *c;) {
            char* end = nullptr;
            const long n = strtol(c, &end, 10);
            int w = -1;
            if (end != c && *end == ':')
                for (int i = 0; i < 4; ++i)
                    if (!strncmp(end + 1, where[i], strlen(where[i])) && (end[1 + strlen(where[i])] == ',' || !end[1 + strlen(where[i])]))
                        w = i;
            if (w < 0 || n < 0) throw std::runtime_error("CARTHAGE_TEST_FAIL_STAGE: N:wait|evq|publish|flush[,...]");
            sa_fail_.push_back({(int)n, w});
            c = end + 1 + strlen(where[w]);
            if (*c == ',') ++c;
        }
    }
    sa_on_ = true;
    fprintf(stderr, "BPTS stage-ahead: on (eager)\n");
}

// TEST ONLY (CARTHAGE_TEST_FAIL_STAGE): the next injection, if it is this one, throws (each fires once, in order;
// flush ignores the stage number)
void BptsEngine::sa_inject(int ordinal, int where) {
    static const char* name[] = {"wait", "evq", "publish", "flush"};
    if (sa_fail_next_ >= sa_fail_.size()) return;
    const SaFail f = sa_fail_[sa_fail_next_];
    if (f.where != where || (where != 3 && f.n != ordinal)) return;
    ++sa_fail_next_;
    throw std::runtime_error("CARTHAGE_TEST_FAIL_STAGE: injected failure at stage " + std::to_string(f.n) + " (" +
                             name[where] + ")");
}

// TEST ONLY (CARTHAGE_TEST_STAGE_HASH): one (residual input, output) hash pair per linear, stream-ordered on st_
void BptsEngine::sa_hash(const float* lo, const __half* out, int n) {
    if (!sa_hash_ || sa_hslot_ >= L_ * 7) return;
    launch_stage_hash(lo, out, n, sa_hash_ + 2 * sa_hslot_++, st_);
    ++sa_ops_;
}

// the pending stage's CPU half: its quantized input reached the host (evq), the residual, then the release store of
// its epoch as the last host operation (resolution 6), which lets its gate - and everything queued behind it - run
void BptsEngine::sa_complete_pending() {
    if (!sa_pend_.live) return;
    const SaPending p = sa_pend_;
    {
        carthage::trace::Range w("bpts.wait_quant");  // dependency wait: the quantized input reaching the host
        CK(cudaEventSynchronize(sa_evq_[p.ev]));      // its latest record is this stage's (the next one is not yet enqueued)
    }
    sa_inject(p.ordinal, 1);
    carthage::trace::Range cr("bpts.cpu_residual");
    const double t0 = now_ms();
    residual_tables(ha_, p.S, p.K, tl_.data(), th_.data());
    const double t1 = now_ms();
    for (int i = 0; i < p.n; ++i)
        residual_gemv(p.lin[i]->lo, p.lin[i]->hs, p.lin[i]->n, p.K, p.S, tl_.data(), th_.data(), hxs_, hlo_[i]);
    const double t2 = now_ms();
    cr.end();
    cpu_ms_ += t2 - t0;
    prof_[p.prof_stage][0] += t1 - t0;
    prof_[p.prof_stage][1] += t2 - t1;
    sa_inject(p.ordinal, 2);
    const long ops = sa_ops_ - p.ops0;  // round 4 #2: the queue behind one gate is bounded, not assumed
    sa_max_ops_ = std::max(sa_max_ops_, ops);
    if (ops > 64)
        throw std::runtime_error("BPTS stage-ahead: " + std::to_string(ops) + " operations queued behind one gate (> 64)");
    sa_pend_.live = false;
    StageWord(*sa_word_).store(p.epoch, cuda::memory_order_release);
}

// round 2 #1 / round 4 #1: on an exception, publish the greatest enqueued epoch (every gate released: the queued tail
// runs on stale residuals and the pass is discarded; len_ never advanced), then drain st_, cst_, dst_; a failed drain
// makes the engine terminal (every resource kept, every later call refused)
void BptsEngine::sa_abort_and_drain() {
    sa_pend_.live = false;
    StageWord(*sa_word_).store(sa_epoch_, cuda::memory_order_release);
    const cudaError_t a = cudaStreamSynchronize(st_), b = cudaStreamSynchronize(cst_), c = cudaStreamSynchronize(dst_);
    // CARTHAGE_TEST_FAIL_DRAIN (TEST ONLY): the drain is treated as failed after it really ran, to test the terminal
    // state's refusals (Codex code r2 #1)
    if (a != cudaSuccess || b != cudaSuccess || c != cudaSuccess || sa_fail_drain_) {
        sa_terminal_ = true;
        fprintf(stderr, "BPTS stage-ahead: the drain after a failure failed (%s / %s / %s): the engine keeps its resources "
                        "and refuses further calls\n", cudaGetErrorString(a), cudaGetErrorString(b), cudaGetErrorString(c));
    }
}

int BptsEngine::set_stream_layers(int n) {
    SA_IDLE();
    CK(cudaStreamSynchronize(st_));
    CK(cudaStreamSynchronize(cst_));
    const int R = L_ - cached_layers;
    n = std::max(0, std::min(n, R));
    stream_order_.clear();
    stream_idx_.assign(L_, -1);
    prefetched_ = false;
    for (int i = 0; i < n; ++i) {  // evenly spaced, so the copies overlap the CPU layers in between
        const int li = cached_layers + (int)(((long)(2 * i + 1) * R) / (2 * n));
        stream_idx_[li] = (int)stream_order_.size();
        stream_order_.push_back(li);
    }
    if (n > 0 && ger_ && !gylo_[0])
        for (float*& g : gylo_) CK(cudaMalloc(&g, (size_t)MAXR * I_ * 4));  // GER outputs (freed in release())
    for (auto*& r : ring_) {
        if (n > 0 && !r) CK(cudaMalloc(&r, layer_lo_bytes_));
        if (n == 0 && r) { cudaFree(r); r = nullptr; }
    }
    return n;
}

// the j-th streamed layer's low planes -> ring_[j % 2], in 2 MB pieces so the small per-stage transfers of the CPU
// layers interleave with them on the copy engine instead of queueing behind a whole layer
void BptsEngine::issue_stream(int j) {
    if (j >= (int)stream_order_.size()) return;
    const BLayer& B = layers_[stream_order_[j]];
    uint8_t* dst = ring_[j % 2];
    CK(cudaStreamWaitEvent(cst_, ev_free_[j % 2], 0));  // the slot's previous layer has been computed
    for (const BLinear* l : {&B.q, &B.k, &B.v, &B.o, &B.gate, &B.up, &B.down}) {
        const size_t bytes = (size_t)l->n * l->k / 8, piece = 2u << 20;
        for (size_t o = 0; o < bytes; o += piece)
            CK(cudaMemcpyAsync(dst + l->lo_off + o, l->lo + o, std::min(piece, bytes - o), cudaMemcpyHostToDevice, cst_));
    }
    CK(cudaEventRecord(ev_ready_[j % 2], cst_));
}

BptsEngine::~BptsEngine() { release(); }

// frees everything init() / set_stream_layers() allocated (also after a failed init)
void BptsEngine::release() {
    // N5 G213 b1: a terminal engine (a failed drain, or a fatal probe whose gate may still spin: cudaFree and stream
    // syncs would block on it) keeps every resource; so does a release during a call (round 2 #5 / #8)
    if (sa_terminal_ || in_call_.exchange(true)) {
        fprintf(stderr, "BPTS engine: resources kept (%s)\n", sa_terminal_ ? "stage-ahead terminal" : "released during a call");
        // Codex code r1 #1: the device may still read host_ (the registered low planes, zero-copy) behind a gate, and
        // the engine object is destroyed after this returns: move the planes into a holder that is never freed
        if (sa_terminal_) new std::vector<uint8_t>(std::move(host_));  // intentional leak (cppcheck: memleak)
        return;
    }
    if (sa_on_) {  // round 3 #2: publish the greatest epoch, drain st_ / cst_ / dst_ (checked), free only after
        StageWord(*sa_word_).store(sa_epoch_, cuda::memory_order_release);
        const cudaError_t a = cudaStreamSynchronize(st_), b = cudaStreamSynchronize(cst_), c = cudaStreamSynchronize(dst_);
        if (a != cudaSuccess || b != cudaSuccess || c != cudaSuccess) {
            sa_terminal_ = true;
            new std::vector<uint8_t>(std::move(host_));  // as above: never freed (Codex code r1 #1)
            fprintf(stderr, "BPTS engine: resources kept (the stage-ahead drain failed: %s / %s / %s)\n",
                    cudaGetErrorString(a), cudaGetErrorString(b), cudaGetErrorString(c));
            return;
        }
        fprintf(stderr, "BPTS stage-ahead: max %ld operations behind a gate\n", sa_max_ops_);
        sa_on_ = false;
        sa_word_ = sa_dword_ = nullptr;  // freed with pinned_allocs_
    }
    if (sa_hfile_) fclose(sa_hfile_);
    sa_hfile_ = nullptr;
    if (st_) cudaStreamSynchronize(st_);
    if (cst_) cudaStreamSynchronize(cst_);
    if (dst_) cudaStreamSynchronize(dst_);
    if (!ds_.empty()) save_slot();
    for (DraftSlot& d : ds_) {
        if (d.graph) cudaGraphExecDestroy(d.graph);
        if (d.done) cudaEventDestroy(d.done);
    }
    ds_.clear();
    for (auto& g : bgraph_) { if (g) cudaGraphExecDestroy(g); g = nullptr; }
    if (bdone_) cudaEventDestroy(bdone_);
    bdone_ = nullptr;
    draft_graph_ = nullptr;
    chain_done_ = nullptr;
    for (auto* p : dev_allocs_) cudaFree(p);
    for (auto* p : pinned_allocs_) cudaFreeHost(p);
    dev_allocs_.clear();
    pinned_allocs_.clear();
    for (auto*& r : ring_) { if (r) cudaFree(r); r = nullptr; }
    for (float*& g : gylo_) { if (g) cudaFree(g); g = nullptr; }
    if (host_registered_) cudaHostUnregister(host_.data());
    host_registered_ = false;
    for (cudaEvent_t* e : {&ev_quant_, &ev_ready_[0], &ev_ready_[1], &ev_free_[0], &ev_free_[1], &pf_ready_[0], &pf_ready_[1],
                           &pf_free_[0], &pf_free_[1], &sa_evq_[0], &sa_evq_[1]})
        if (*e) { cudaEventDestroy(*e); *e = nullptr; }
    for (cudaStream_t* t : {&st_, &cst_, &dst_, &pst_})
        if (*t) { cudaStreamDestroy(*t); *t = nullptr; }
}

void BptsEngine::embed_rows(const std::vector<int32_t>& ids) {
    for (int32_t id : ids)
        if (id < 0 || id >= V_) throw std::runtime_error("token id out of range");
    SA_IDLE();
    CK(cudaStreamSynchronize(st_));  // hemb_ may still be read by the previous copy
    for (size_t i = 0; i < ids.size(); ++i) memcpy(hemb_ + i * H_, embed_ + (size_t)ids[i] * H_, H_ * 2);
    CK(cudaMemcpyAsync(x_, hemb_, ids.size() * H_ * 2, cudaMemcpyHostToDevice, st_));
}

void BptsEngine::stage_rows(int S) {  // positions len_.. of the selected slot
    for (int i = 0; i < S; ++i) { hrows_[i] = len_ + i; hrows_[PREF + i] = cur_slot_; }
    rows_one_slot_ = true;  // O18b: every row is the selected slot
    CK(cudaMemcpyAsync(pos_, hrows_, S * 8, cudaMemcpyHostToDevice, st_));
    CK(cudaMemcpyAsync(slot_, hrows_ + PREF, S * 8, cudaMemcpyHostToDevice, st_));
}

void BptsEngine::save_slot() {
    DraftSlot& d = ds_[cur_slot_];
    d.kr = kr_; d.vr = vr_; d.dtok = dtok_; d.dstep = dstep_; d.dlist = dlist_; d.dplist = dplist_; d.dpos = dpos_;
    d.dsplit = dsplit_; d.hci32 = hci32_; d.hlist = hlist_; d.hci64 = hci64_; d.hplist = hplist_;
    d.graph = draft_graph_; d.done = chain_done_; d.chain_n = chain_n_; d.len = len_;
}

void BptsEngine::load_slot(int u) {
    const DraftSlot& d = ds_[u];
    kr_ = d.kr; vr_ = d.vr; dtok_ = d.dtok; dstep_ = d.dstep; dlist_ = d.dlist; dplist_ = d.dplist; dpos_ = d.dpos;
    dsplit_ = d.dsplit; hci32_ = d.hci32; hlist_ = d.hlist; hci64_ = d.hci64; hplist_ = d.hplist;
    draft_graph_ = d.graph; chain_done_ = d.done; chain_n_ = d.chain_n; len_ = d.len;
    cur_slot_ = u;
    kv_off_ = (size_t)u * KVH_ * max_len_ * D_;
}

size_t BptsEngine::lo_host_bytes() const {
    size_t b = 0;
    for (const BLayer& B : layers_)
        for (const BLinear* l : {&B.q, &B.k, &B.v, &B.o, &B.gate, &B.up, &B.down})
            if (!l->lo_gpu) b += (size_t)l->n * l->k / 8;
    return b;
}

void BptsEngine::select_slot(int u) {
    if (u < 0 || u >= nslots_) throw std::runtime_error("bad slot");
    if (u == cur_slot_) return;
    save_slot();
    load_slot(u);
}

// GPU: quantize x_in once, launch the 3-bit hi GEMVs; meanwhile the CPU computes the exact 1-bit residuals of the
// same quantized input; then combine = half(hi + lo + bias).
void BptsEngine::split_linears(const __half* x_in, int S, int K, const BLinear* const* lin, __half* const* outs, int n) {
    if (lin[0]->lo_gpu) {  // layer's low planes cached in VRAM: the complete W4 product on the GPU, no CPU
        launch_quantize_per_token_rot(x_in, qa_, qxs_, qasum_, S, K, hadamard_, st_);
        for (int i = 0; i < n; ++i) {
            launch_gemv4_planes(qa_, qxs_, qasum_, lin[i]->hi, lin[i]->lo_gpu, lin[i]->scales, lin[i]->offsets,
                                lin[i]->bias, outs[i], S, lin[i]->n, K, lin[i]->group, st_);
            sa_hash(nullptr, outs[i], S * lin[i]->n);
        }
        sa_ops_ += 1 + n;
        sa_complete_pending();  // N5 G213 b1 (round 1 #8): a pending CPU stage completes at the next split of any path
        return;
    }
    if (cur_ring_ && ger_) {  // X5 GER: a streamed layer computes exactly what the CPU path does (the same gemv3 on the
        // high planes, the CPU residual's arithmetic on the GPU, the same combine): bit-identical to a CPU-residual layer
        launch_quantize_per_token_rot(x_in, qa_, qxs_, qasum_, S, K, hadamard_, st_);
        for (int i = 0; i < n; ++i) {
            launch_gemv3(false, qa_, qxs_, qasum_, lin[i]->hi, lin[i]->scales, lin[i]->offsets, nullptr, nullptr, yhi_[i],
                         S, lin[i]->n, K, lin[i]->group, st_);
            launch_ger(cur_ring_ + lin[i]->lo_off, qa_, qxs_, lin[i]->scales, gylo_[i], S, lin[i]->n, K, st_);
            launch_bpts_combine(yhi_[i], gylo_[i], lin[i]->bias, outs[i], S, lin[i]->n, st_);
            sa_hash(gylo_[i], outs[i], S * lin[i]->n);
        }
        sa_ops_ += 1 + 3 * n;
        sa_complete_pending();
        return;
    }
    if (cur_ring_) {  // low planes streamed over PCIe into the ring: to cached-word layout, then the same GEMV
        launch_quantize_per_token_rot(x_in, qa_, qxs_, qasum_, S, K, hadamard_, st_);
        uint32_t* words = w4_stage_;  // prefill scratch, free during verification
        for (int i = 0; i < n; ++i) {
            launch_lo_lut_to_words(cur_ring_ + lin[i]->lo_off, words, lin[i]->n, K, st_);
            launch_gemv4_planes(qa_, qxs_, qasum_, lin[i]->hi, words, lin[i]->scales, lin[i]->offsets, lin[i]->bias,
                                outs[i], S, lin[i]->n, K, lin[i]->group, st_);
            sa_hash(nullptr, outs[i], S * lin[i]->n);
        }
        sa_ops_ += 1 + 2 * n;
        sa_complete_pending();
        return;
    }
    // the combine reads the residual straight from pinned host memory (zero-copy, unified addressing): no H2D copy
    // that could queue behind PCIe-streamed low planes on the copy engine
    auto combine = [&] {
        for (int i = 0; i < n; ++i) {
            if (!zero_copy_) CK(cudaMemcpyAsync(ylo_[i], hlo_[i], (size_t)S * lin[i]->n * 4, cudaMemcpyHostToDevice, st_));
            launch_bpts_combine(yhi_[i], zero_copy_ ? hlo_[i] : ylo_[i], lin[i]->bias, outs[i], S, lin[i]->n, st_);
            sa_hash(zero_copy_ ? hlo_[i] : ylo_[i], outs[i], S * lin[i]->n);
        }
        sa_ops_ += zero_copy_ ? n : 2 * n;
    };
    launch_quantize_per_token_rot(x_in, qa_, qxs_, qasum_, S, K, hadamard_, st_);
    CK(cudaMemcpyAsync(ha_, qa_, (size_t)S * K, cudaMemcpyDeviceToHost, st_));
    CK(cudaMemcpyAsync(hxs_, qxs_, (size_t)S * (K / 64) * 4, cudaMemcpyDeviceToHost, st_));
    if (sa_on_) {  // N5 G213 b1: quantize -> D2H -> evq(k) -> gemv3(k) -> GATE(e_k) -> combine(k) on st_; the host
        // completes stage k - 1 (its D2H overwrote nothing: D2H(k) sits behind GATE(e_{k-1})) and returns with k pending
        SaPending p;
        for (int i = 0; i < n; ++i) p.lin[i] = lin[i];
        p.n = n; p.S = S; p.K = K; p.prof_stage = prof_stage_; p.ev = sa_k_ & 1; p.ordinal = sa_k_++;
        CK(cudaEventRecord(sa_evq_[p.ev], st_));
        for (int i = 0; i < n; ++i)
            launch_gemv3(false, qa_, qxs_, qasum_, lin[i]->hi, lin[i]->scales, lin[i]->offsets, nullptr, nullptr, yhi_[i],
                         S, lin[i]->n, K, lin[i]->group, st_);
        p.epoch = ++sa_epoch_;
        launch_stage_gate(sa_dword_, p.epoch, st_);
        CK(cudaGetLastError());
        sa_ops_ += 5 + n;  // quantize, 2 D2H, evq, the gemv3s, the gate
        p.ops0 = sa_ops_;
        sa_inject(p.ordinal, 0);
        combine();
        sa_complete_pending();
        p.live = true;
        sa_pend_ = p;
        return;
    }
    CK(cudaEventRecord(ev_quant_, st_));
    for (int i = 0; i < n; ++i)
        launch_gemv3(false, qa_, qxs_, qasum_, lin[i]->hi, lin[i]->scales, lin[i]->offsets, nullptr, nullptr, yhi_[i],
                     S, lin[i]->n, K, lin[i]->group, st_);
    {
        carthage::trace::Range w("bpts.wait_quant");  // dependency wait: the quantized input reaching the host
        CK(cudaEventSynchronize(ev_quant_));  // the quantized input is on the host (the GPU keeps running the GEMVs)
    }
    carthage::trace::Range cr("bpts.cpu_residual");
    const double t0 = now_ms();
    residual_tables(ha_, S, K, tl_.data(), th_.data());
    const double t1 = now_ms();
    for (int i = 0; i < n; ++i)
        residual_gemv(lin[i]->lo, lin[i]->hs, lin[i]->n, K, S, tl_.data(), th_.data(), hxs_, hlo_[i]);
    const double t2 = now_ms();
    cr.end();
    cpu_ms_ += t2 - t0;
    prof_[prof_stage_][0] += t1 - t0;
    prof_[prof_stage_][1] += t2 - t1;
    combine();
}

// N5 G213 b1: the owner guard (round 2 #8), and with stage-ahead on, the flush after the head (no stage is pending when
// forward_verify returns: every caller's host sync follows it) and the abort on any exception
void BptsEngine::forward_verify(int S) {
    if (sa_terminal_) throw std::runtime_error("BPTS engine: a stage-ahead drain failed; the engine is unusable (create a new one)");
    if (in_call_.exchange(true)) throw std::runtime_error("BPTS engine: forward_verify re-entered (one owner per engine)");
    struct Exit { std::atomic<bool>& f; ~Exit() { f.store(false); } } exit_guard{in_call_};
    sa_hslot_ = 0;
    if (sa_on_) {
        sa_k_ = 0;
        try {
            forward_verify_body(S);
            sa_inject(-1, 3);
            sa_complete_pending();
        } catch (...) {
            sa_abort_and_drain();
            throw;
        }
    } else {
        forward_verify_body(S);
    }
    if (sa_hash_) {  // TEST ONLY: this pass's hashes, one line (a host sync only in this test mode)
        CK(cudaMemcpyAsync(sa_hhash_, sa_hash_, (size_t)sa_hslot_ * 16, cudaMemcpyDeviceToHost, st_));
        CK(cudaStreamSynchronize(st_));
        for (int i = 0; i < 2 * sa_hslot_; ++i) fprintf(sa_hfile_, i ? " %016llx" : "%016llx", (unsigned long long)sa_hhash_[i]);
        fputc('\n', sa_hfile_);
        fflush(sa_hfile_);
    }
}

// full W4 model on S rows (positions len_..len_+S-1); logits for all rows. Mirrors runtime/engine.py's layer.
void BptsEngine::forward_verify_body(int S) {
    LAUNCH_CHECK();
    const float scale = (float)(1.0 / std::sqrt((double)D_));
    if (!prefetched_) {
        issue_stream(0);
        issue_stream(1);
    }
    prefetched_ = false;
    for (int li = 0; li < L_; ++li) {
        const BLayer& B = layers_[li];
        const int sj = stream_idx_[li];
        cur_ring_ = nullptr;
        if (sj >= 0) {
            CK(cudaStreamWaitEvent(st_, ev_ready_[sj % 2], 0));
            cur_ring_ = ring_[sj % 2];
            ++sa_ops_;
        }
        launch_rms_norm(x_, B.in_norm, h_, S, H_, eps_, st_);
        ++sa_ops_;  // N5 G213 b1: operations enqueued on st_ (the bound behind a gate, <= 64)
        const BLinear* qkv[3] = {&B.q, &B.k, &B.v};
        __half* qkv_out[3] = {qp_, kp_, vp_};
        prof_stage_ = 0;
        split_linears(h_, S, H_, qkv, qkv_out, 3);
        launch_rope_kv(qp_, kp_, vp_, rope_cos_, rope_sin_, slot_, pos_, q_, kc_[li], vc_[li], S, NH_, KVH_, D_, max_len_, st_);
        // O18b (CARTHAGE_O18B=1): the rows of ONE slot share each K / V load (byte-identical, native/test_o18b_ref.cu)
        const bool rows = o18b_ && rows_one_slot_ &&
                          launch_decode_attention_rows(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH_, KVH_, max_len_, D_, scale, st_);
        if (!rows && !launch_decode_attention(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH_, KVH_, max_len_, D_, scale, st_))
            throw std::runtime_error("BPTS: decode attention unsupported for this head_dim");  // F7
        sa_ops_ += 2;
        const BLinear* o[1] = {&B.o};
        __half* o_out[1] = {y_};
        prof_stage_ = 1;
        split_linears(att_, S, NH_ * D_, o, o_out, 1);
        launch_add(x_, y_, (size_t)S * H_, st_);
        launch_rms_norm(x_, B.post_norm, h_, S, H_, eps_, st_);
        sa_ops_ += 2;
        const BLinear* gu[2] = {&B.gate, &B.up};
        __half* gu_out[2] = {g_, u_};
        prof_stage_ = 2;
        split_linears(h_, S, H_, gu, gu_out, 2);
        launch_silu_mul(g_, u_, m_, (size_t)S * I_, st_);
        ++sa_ops_;
        const BLinear* dn[1] = {&B.down};
        __half* dn_out[1] = {y_};
        prof_stage_ = 3;
        split_linears(m_, S, I_, dn, dn_out, 1);
        launch_add(x_, y_, (size_t)S * H_, st_);
        ++sa_ops_;
        if (sj >= 0) {
            CK(cudaEventRecord(ev_free_[sj % 2], st_));
            ++sa_ops_;
            issue_stream(sj + 2);
        }
    }
    cur_ring_ = nullptr;
    // the planes are static: refill the first two slots for the next pass now, while the draft steps run
    issue_stream(0);
    issue_stream(1);
    prefetched_ = !stream_order_.empty();
    launch_rms_norm(x_, final_norm_, h_, S, H_, eps_, st_);
    launch_quantize_per_token_rot(h_, qa_, qxs_, qasum_, S, H_, false, st_);
    launch_qlinear(4, qa_, qxs_, qasum_, head_qw_, head_s_, head_o_, nullptr, logits_, S, V_, H_, 128, st_);
    sa_ops_ += 3;
}

// One draft step on dst_ (captured once as a graph): the 3-bit model with the midpoint of the dropped bit, input token
// dtok_ at position dpos_; attention over the main cache below dsplit_ and the draft's own ring from there; the
// argmax (+ its probability) is appended to dlist_ and fed back as the next input.
void BptsEngine::forward_draft() {
    const float scale = (float)(1.0 / std::sqrt((double)D_));
    cudaStream_t s = dst_;
    launch_embed_host(embed_, dtok_, dx_, H_, s);
    auto lin = [&](const BLinear& L, const __half* x, int K, __half* y) {
        launch_quantize_per_token_rot(x, dqa_, dqxs_, dqasum_, 1, K, hadamard_, s);
        launch_gemv3(true, dqa_, dqxs_, dqasum_, L.hi, L.scales, L.offsets, L.bias, y, nullptr, 1, L.n, K, L.group, s);
    };
    for (int li = 0; li < L_; ++li) {
        const BLayer& B = layers_[li];
        launch_rms_norm(dx_, B.in_norm, dh_, 1, H_, eps_, s);
        launch_quantize_per_token_rot(dh_, dqa_, dqxs_, dqasum_, 1, H_, hadamard_, s);
        for (auto [L, y] : {std::pair<const BLinear*, __half*>{&B.q, dqp_}, {&B.k, dkp_}, {&B.v, dvp_}})
            launch_gemv3(true, dqa_, dqxs_, dqasum_, L->hi, L->scales, L->offsets, L->bias, y, nullptr, 1, L->n, H_, L->group, s);
        launch_rope_kv_ring(dqp_, dkp_, dvp_, rope_cos_, rope_sin_, dpos_, dq_, kr_[li], vr_[li], NH_, KVH_, D_, RING, s);
        // FOUND_ISSUES E8: a head layout the GQA split kernel lacks falls back to the previous kernel (same tokens:
        // drafting only proposes); throw only when neither supports it
        bool dok = dpart_ && launch_draft_attention_gqa(dq_, kc_[li] + kv_off_, vc_[li] + kv_off_, kr_[li], vr_[li], dpos_,
                                                        dsplit_, dpart_, datt_, NH_, KVH_, max_len_, RING, D_, scale, s);
        if (!dok)
            dok = launch_draft_attention(dq_, kc_[li] + kv_off_, vc_[li] + kv_off_, kr_[li], vr_[li], dpos_, dsplit_, datt_,
                                         NH_, KVH_, max_len_, RING, D_, scale, s);
        if (!dok)
            throw std::runtime_error("draft attention: unsupported head_dim");
        lin(B.o, datt_, NH_ * D_, dy_);
        launch_add(dx_, dy_, H_, s);
        launch_rms_norm(dx_, B.post_norm, dh_, 1, H_, eps_, s);
        launch_quantize_per_token_rot(dh_, dqa_, dqxs_, dqasum_, 1, H_, hadamard_, s);
        launch_gemv3(true, dqa_, dqxs_, dqasum_, B.gate.hi, B.gate.scales, B.gate.offsets, B.gate.bias, dg_, nullptr, 1, I_, H_, B.gate.group, s);
        launch_gemv3(true, dqa_, dqxs_, dqasum_, B.up.hi, B.up.scales, B.up.offsets, B.up.bias, du_, nullptr, 1, I_, H_, B.up.group, s);
        launch_silu_mul(dg_, du_, dm_, I_, s);
        lin(B.down, dm_, I_, dy_);
        launch_add(dx_, dy_, H_, s);
    }
    launch_rms_norm(dx_, final_norm_, dh_, 1, H_, eps_, s);
    launch_quantize_per_token_rot(dh_, dqa_, dqxs_, dqasum_, 1, H_, false, s);
    if (dvn_ > 0) {  // N5 G221: the truncated head; the compact argmax is mapped to its id in draft_advance
        launch_qlinear(4, dqa_, dqxs_, dqasum_, dvqw_, dvs_, dvo_, nullptr, dlogits_, 1, dvn_, H_, 128, s);
        launch_argmax_prob(dlogits_, dvn_, argmax_, dprob_, s);
    } else {
        launch_qlinear(4, dqa_, dqxs_, dqasum_, head_qw_, head_s_, head_o_, nullptr, dlogits_, 1, V_, H_, 128, s);
        launch_argmax_prob(dlogits_, V_, argmax_, dprob_, s);
    }
    launch_draft_advance(argmax_, dprob_, dtok_, dpos_, dstep_, dlist_, dplist_, s, dvn_ > 0 ? dvmap_ : nullptr);
}

// n draft steps from token `tok` at position `pos` (the draft's ring covers positions >= split), asynchronously on
// dst_; finish_chain() returns the drafted tokens

// X5: the draft chains' CUDA graphs are built lazily (per slot, per batch size). One that cannot be instantiated for lack
// of device memory (another process took it after the server started: research/x5/vram_pressure_active.py - before,
// the whole shared round failed) is replaced by launching the captured sequence itself: the same kernels with the same
// arguments, and drafts are verified anyway, so tokens cannot change; instantiation is retried on the next chain.
// CARTHAGE_DRAFT_GRAPH=0 launches without graphs always (A/B: tests/test_bpts_draft_graph.py).
static bool draft_graphs_on() {
    static const bool on = [] { const char* e = getenv("CARTHAGE_DRAFT_GRAPH"); return !(e && e[0] == '0'); }();
    return on;
}
static bool instantiate_or_launch(cudaGraphExec_t* exec, cudaGraph_t g) {  // false: launch the sequence instead
    const cudaError_t e = cudaGraphInstantiate(exec, g, nullptr, nullptr, 0);
    cudaGraphDestroy(g);
    if (e == cudaSuccess) return true;
    *exec = nullptr;
    if (e != cudaErrorMemoryAllocation) CK(e);
    cudaGetLastError();  // not sticky: clear it
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        fprintf(stderr, "BPTS: a draft graph could not be instantiated (out of device memory): drafting without it "
                        "(same kernels; retried on later chains)\n");
    return false;
}

// capture fn (one draft step) on dst_ and instantiate it into *exec; false (and *exec null: the chain launches the
// sequence itself) when there is no device memory for it, or when it takes the device past limit_mib (the server's VRAM
// cap: a graph is optional memory - X5 post_load_growth.py: ~4 MiB each, 2 per slot at most, so lazily built graphs
// could take a multi-slot server past its admitted budget; now they only use what the cap leaves)
static const double GRAPH_MIB = 4.0;  // one draft graph's device memory (MEASURED: prebuilt 1 / 4 / 8 graphs = 4 / 16 / 32)
static double device_used_mib() {
    size_t free_b = 0, total_b = 0;
    return cudaMemGetInfo(&free_b, &total_b) == cudaSuccess ? (double)(total_b - free_b) / 1048576.0 : -1;
}
template <class F>
static bool build_graph(cudaStream_t s, cudaGraphExec_t* exec, F fn, double limit_mib) {
    // checked BEFORE building: a destroyed graph's memory stays with the process (measured: a graph dropped for going
    // past a 3,390 MiB cap left the device at 3,392), so one that would not fit must not be instantiated at all
    double used = limit_mib > 0 ? device_used_mib() : 0;
    if (limit_mib > 0 && (used < 0 || used + GRAPH_MIB > limit_mib)) {  // no reading: fail closed (no graph)
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            fprintf(stderr, "BPTS: a draft graph would take the device past the %.0f MiB cap: drafting without it (same "
                            "kernels; retried later)\n", limit_mib);
        return false;
    }
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    try {
        fn();
    } catch (...) {  // round-2 C6: never leave the stream in capture mode (every later call would fail)
        cudaGraph_t bad = nullptr;
        cudaStreamEndCapture(s, &bad);
        if (bad) cudaGraphDestroy(bad);
        cudaGetLastError();
        throw;
    }
    CK(cudaStreamEndCapture(s, &g));
    if (!instantiate_or_launch(exec, g)) return false;
    if (limit_mib > 0 && ((used = device_used_mib()) < 0 || used > limit_mib)) {  // bigger than GRAPH_MIB: not kept
        cudaGraphExecDestroy(*exec);
        *exec = nullptr;
        fprintf(stderr, "BPTS: a draft graph took more than %.0f MiB: dropped (the device is past the %.0f MiB cap)\n",
                GRAPH_MIB, limit_mib);
        return false;
    }
    return true;
}

bool BptsEngine::build_draft_graph() {
    return build_graph(dst_, &draft_graph_, [this] { forward_draft(); }, graph_limit_mib_);
}
bool BptsEngine::build_rows_graph(int M) {
    return build_graph(dst_, &bgraph_[M], [this, M] { forward_draft_rows(M); }, graph_limit_mib_);
}
// a graph that could not be kept is not rebuilt for the next GRAPH_COOLDOWN chains (each attempt costs a capture)
static const int GRAPH_COOLDOWN = 256;

// X5: every draft graph this engine can use - each slot's single-row chain (the solo path) and the batched chain per
// batch size 1..slots - built now instead of on first use, so their device memory is allocated (and measured by the
// server's post-load admission) before serving, and nothing is allocated after start (research/x5/
// post_load_growth.py: without it, serving grew 16.2 MiB after load at 4 slots - all of it these graphs). Capture
// records the same launches the first use would (fixed buffers; a slot's graph uses that slot's KV offset and ring).
void BptsEngine::prebuild_draft_graphs() {
    if (!draft_graphs_on()) return;
    const int keep = cur_slot_;
    for (int u = 0; u < nslots_; ++u) {
        select_slot(u);
        if (!draft_graph_) build_draft_graph();
    }
    select_slot(keep);
    if (nslots_ > 1)
        for (int M = 1; M <= std::min(nslots_, MAXR); ++M)
            if (!bgraph_[M]) build_rows_graph(M);
    prebuilt_ = true;  // nothing is built after this: a graph that could not be built here runs without one
}

void BptsEngine::start_chain(int32_t tok, int pos, int split, int n) {
    if (n < 1 || n > CHAIN) throw std::runtime_error("bad draft chain length");
    if (pos + n > max_len_) throw std::runtime_error("context overflow");
    SA_IDLE();
    CK(cudaEventSynchronize(chain_done_));  // this slot's previous chain (and its pinned staging copies) are done
    hci32_[0] = tok; hci32_[1] = 0; hci64_[0] = pos; hci64_[1] = split;
    CK(cudaMemcpyAsync(dtok_, &hci32_[0], 4, cudaMemcpyHostToDevice, dst_));
    CK(cudaMemcpyAsync(dstep_, &hci32_[1], 4, cudaMemcpyHostToDevice, dst_));
    CK(cudaMemcpyAsync(dpos_, &hci64_[0], 8, cudaMemcpyHostToDevice, dst_));
    CK(cudaMemcpyAsync(dsplit_, &hci64_[1], 8, cudaMemcpyHostToDevice, dst_));
    if (!draft_graph_ && draft_graphs_on() && !prebuilt_) {
        if (graph_cooldown_ > 0) --graph_cooldown_;
        else if (!build_draft_graph()) graph_cooldown_ = GRAPH_COOLDOWN;
    }
    for (int i = 0; i < n; ++i) {
        if (draft_graph_) CK(cudaGraphLaunch(draft_graph_, dst_));
        else forward_draft();
    }
    CK(cudaMemcpyAsync(hlist_, dlist_, n * 4, cudaMemcpyDeviceToHost, dst_));
    CK(cudaMemcpyAsync(hplist_, dplist_, n * 4, cudaMemcpyDeviceToHost, dst_));
    CK(cudaEventRecord(chain_done_, dst_));
    chain_n_ = n;
}

std::vector<int32_t> BptsEngine::finish_chain() {
    CK(cudaEventSynchronize(chain_done_));
    chain_p_.assign(hplist_, hplist_ + chain_n_);
    return std::vector<int32_t>(hlist_, hlist_ + chain_n_);
}

// R7b(2): draft up to n tokens one step at a time from `tok` at `pos`, stopping after the first token whose draft
// top-1 probability is below draft_tau_ (that token is still verified). Exact: verification decides every token.
void BptsEngine::draft_gated(int32_t tok, int pos, int split, int n, std::vector<int32_t>& props, std::vector<float>& pp) {
    for (int i = 0; i < n; ++i) {
        start_chain(tok, pos + i, split, 1);
        tok = finish_chain()[0];
        props.push_back(tok);
        pp.push_back(chain_p_[0]);
        if (chain_p_[0] < draft_tau_) break;
    }
}

// forward_draft() for M rows (users) at once: every 3-bit plane is read once per step for all rows
void BptsEngine::forward_draft_rows(int M) {
    const float scale = (float)(1.0 / std::sqrt((double)D_));
    cudaStream_t s = dst_;
    launch_embed_host_rows(embed_, btok_, bx_, M, H_, s);
    auto lin = [&](const BLinear& L, const __half* x, int K, __half* y) {
        launch_quantize_per_token_rot(x, bqa_, bqxs_, bqasum_, M, K, hadamard_, s);
        launch_gemv3(true, bqa_, bqxs_, bqasum_, L.hi, L.scales, L.offsets, L.bias, y, nullptr, M, L.n, K, L.group, s);
    };
    for (int li = 0; li < L_; ++li) {
        const BLayer& B = layers_[li];
        launch_rms_norm(bx_, B.in_norm, bh_, M, H_, eps_, s);
        launch_quantize_per_token_rot(bh_, bqa_, bqxs_, bqasum_, M, H_, hadamard_, s);
        for (auto [L, y] : {std::pair<const BLinear*, __half*>{&B.q, bqp_}, {&B.k, bkp_}, {&B.v, bvp_}})
            launch_gemv3(true, bqa_, bqxs_, bqasum_, L->hi, L->scales, L->offsets, L->bias, y, nullptr, M, L->n, H_, L->group, s);
        // ds_[0]'s ring pointers are the base of each layer's ring buffer (sections indexed by slot)
        launch_rope_kv_ring_rows(bqp_, bkp_, bvp_, rope_cos_, rope_sin_, bpos_, bslot_, bq_, ds_[0].kr[li], ds_[0].vr[li],
                                 M, NH_, KVH_, D_, RING, s);
        if (!launch_draft_attention_rows(bq_, kc_[li], vc_[li], ds_[0].kr[li], ds_[0].vr[li], bpos_, bsplit_, bslot_, batt_,
                                         M, NH_, KVH_, max_len_, RING, D_, scale, s))
            throw std::runtime_error("draft attention: unsupported head_dim");
        lin(B.o, batt_, NH_ * D_, by_);
        launch_add(bx_, by_, (size_t)M * H_, s);
        launch_rms_norm(bx_, B.post_norm, bh_, M, H_, eps_, s);
        launch_quantize_per_token_rot(bh_, bqa_, bqxs_, bqasum_, M, H_, hadamard_, s);
        launch_gemv3(true, bqa_, bqxs_, bqasum_, B.gate.hi, B.gate.scales, B.gate.offsets, B.gate.bias, bg_, nullptr, M, I_, H_, B.gate.group, s);
        launch_gemv3(true, bqa_, bqxs_, bqasum_, B.up.hi, B.up.scales, B.up.offsets, B.up.bias, bu_, nullptr, M, I_, H_, B.up.group, s);
        launch_silu_mul(bg_, bu_, bm_, (size_t)M * I_, s);
        lin(B.down, bm_, I_, by_);
        launch_add(bx_, by_, (size_t)M * H_, s);
    }
    launch_rms_norm(bx_, final_norm_, bh_, M, H_, eps_, s);
    launch_quantize_per_token_rot(bh_, bqa_, bqxs_, bqasum_, M, H_, false, s);
    const int NV = dvn_ > 0 ? dvn_ : V_;  // N5 G221: as the single-row draft
    if (dvn_ > 0) launch_qlinear(4, bqa_, bqxs_, bqasum_, dvqw_, dvs_, dvo_, nullptr, blogits_, M, dvn_, H_, 128, s);
    else launch_qlinear(4, bqa_, bqxs_, bqasum_, head_qw_, head_s_, head_o_, nullptr, blogits_, M, V_, H_, 128, s);
    for (int r = 0; r < M; ++r) launch_argmax_prob(blogits_ + (size_t)r * NV, NV, bargmax_ + r, bprob_ + r, s);
    launch_draft_advance_rows(bargmax_, bprob_, btok_, bpos_, bstep_, blist_, bplist_, M, CHAIN, s,
                              dvn_ > 0 ? dvmap_ : nullptr);
}

void BptsEngine::start_chains(const std::vector<ChainReq>& reqs, int n) {
    const int M = (int)reqs.size();
    if (M < 1 || M > MAXR || n < 1 || n > CHAIN) throw std::runtime_error("bad batched draft chain");
    SA_IDLE();
    CK(cudaEventSynchronize(bdone_));  // the previous batch and its pinned staging copies are done
    for (int r = 0; r < M; ++r) {
        if (reqs[r].pos + n > max_len_) throw std::runtime_error("context overflow");
        hb32_[r] = reqs[r].tok;
        hb64_[r] = reqs[r].pos; hb64_[MAXR + r] = reqs[r].split; hb64_[2 * MAXR + r] = reqs[r].slot;
    }
    hb32_[MAXR] = 0;
    CK(cudaMemcpyAsync(btok_, hb32_, M * 4, cudaMemcpyHostToDevice, dst_));
    CK(cudaMemcpyAsync(bstep_, hb32_ + MAXR, 4, cudaMemcpyHostToDevice, dst_));
    CK(cudaMemcpyAsync(bpos_, hb64_, M * 8, cudaMemcpyHostToDevice, dst_));
    CK(cudaMemcpyAsync(bsplit_, hb64_ + MAXR, M * 8, cudaMemcpyHostToDevice, dst_));
    CK(cudaMemcpyAsync(bslot_, hb64_ + 2 * MAXR, M * 8, cudaMemcpyHostToDevice, dst_));
    if (!bgraph_[M] && draft_graphs_on() && !prebuilt_) {
        if (graph_cooldown_ > 0) --graph_cooldown_;
        else if (!build_rows_graph(M)) graph_cooldown_ = GRAPH_COOLDOWN;
    }
    for (int i = 0; i < n; ++i) {
        if (bgraph_[M]) CK(cudaGraphLaunch(bgraph_[M], dst_));
        else forward_draft_rows(M);
    }
    CK(cudaMemcpyAsync(hblist_, blist_, M * CHAIN * 4, cudaMemcpyDeviceToHost, dst_));
    CK(cudaEventRecord(bdone_, dst_));
    bchain_m_ = M;
    bchain_n_ = n;
}

std::vector<std::vector<int32_t>> BptsEngine::finish_chains() {
    CK(cudaEventSynchronize(bdone_));
    std::vector<std::vector<int32_t>> out(bchain_m_);
    for (int r = 0; r < bchain_m_; ++r) out[r].assign(hblist_ + r * CHAIN, hblist_ + r * CHAIN + bchain_n_);
    return out;
}

std::vector<int32_t> BptsEngine::verify_argmax(const std::vector<int32_t>& ids) {
    const int S = (int)ids.size();
    if (S < 1 || S > MAXR || len_ + S > max_len_) throw std::runtime_error("bad verify");
    embed_rows(ids);
    stage_rows(S);
    forward_verify(S);
    launch_argmax(logits_, S, V_, vam_out_, vam_pv_, vam_pi_, st_);
    CK(cudaMemcpyAsync(vam_host_, vam_out_, S * 4, cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    if (gate_digest_on()) {  // G1: the gate-only full readback (same bytes verify() would fold)
        std::vector<__half> hb((size_t)S * V_);
        CK(cudaMemcpy(hb.data(), logits_, hb.size() * 2, cudaMemcpyDeviceToHost));
        dig_ = fnv1a64(hb.data(), hb.size() * 2, dig_);
    }
    len_ += S;
    return std::vector<int32_t>(vam_host_, vam_host_ + S);
}

std::vector<float> BptsEngine::verify(const std::vector<int32_t>& ids) {
    const int S = (int)ids.size();
    if (S < 1 || S > MAXR || len_ + S > max_len_) throw std::runtime_error("bad verify");
    embed_rows(ids);
    stage_rows(S);
    forward_verify(S);
    std::vector<__half> hb((size_t)S * V_);
    CK(cudaMemcpyAsync(hb.data(), logits_, hb.size() * 2, cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    if (gate_digest_on()) dig_ = fnv1a64(hb.data(), hb.size() * 2, dig_);
    len_ += S;
    std::vector<float> out(hb.size());
    for (size_t i = 0; i < hb.size(); ++i) out[i] = __half2float(hb[i]);
    return out;
}

// complete W4 linear on the GPU for a prefill chunk: rebuild the matrix, then the GEMM (M > 16) / GEMV
// PF-OV: copy pf_seq_[i]'s low plane into staging buffer i % 2 on pst_, once the rebuild that last read it is done
void BptsEngine::pf_issue(size_t i) {
    const int b = (int)(i % 2);
    const BLinear& L = *pf_seq_[i];
    CK(cudaStreamWaitEvent(pst_, pf_free_[b], 0));
    CK(cudaMemcpyAsync(b ? lo_stage2_ : lo_stage_, L.lo, (size_t)L.n * L.k / 8, cudaMemcpyHostToDevice, pst_));
    CK(cudaEventRecord(pf_ready_[b], pst_));
}

void BptsEngine::w4_linear(const BLinear& L, int S, int K, __half* out) {
    const uint8_t* lo = lo_stage_;
    if (!L.lo_gpu && pf_ov_) {  // its copy was issued one linear ahead (or at the chunk's start)
        const size_t i = pf_used_++;
        if (i >= pf_seq_.size() || pf_seq_[i] != &L || L.k != K) throw std::runtime_error("BPTS: prefill copy order");  // F7
        const int b = (int)(i % 2);
        lo = b ? lo_stage2_ : lo_stage_;
        CK(cudaStreamWaitEvent(st_, pf_ready_[b], 0));
        launch_rebuild_w4(L.hi, lo, L.lo_gpu, w4_stage_, L.n, K, st_);
        CK(cudaEventRecord(pf_free_[b], st_));
        if (i + 2 < pf_seq_.size()) pf_issue(i + 2);
    } else {
        if (!L.lo_gpu) CK(cudaMemcpyAsync(lo_stage_, L.lo, (size_t)L.n * K / 8, cudaMemcpyHostToDevice, st_));
        launch_rebuild_w4(L.hi, L.lo_gpu ? nullptr : lo_stage_, L.lo_gpu, w4_stage_, L.n, K, st_);
    }
    launch_qlinear(4, qa_, qxs_, qasum_, w4_stage_, L.scales, L.offsets, L.bias, out, S, L.n, K, L.group, st_);
}

void BptsEngine::forward_prefill(int S) {
    LAUNCH_CHECK();
    const float scale = (float)(1.0 / std::sqrt((double)D_));
    if (pf_ov_) {  // PF-OV: this chunk's host low planes in launch order; the first two copies start now
        pf_seq_.clear();
        pf_used_ = 0;
        for (const BLayer& B : layers_)
            for (const BLinear* L : {&B.q, &B.k, &B.v, &B.o, &B.gate, &B.up, &B.down})
                if (!L->lo_gpu) pf_seq_.push_back(L);
        for (size_t i = 0; i < std::min<size_t>(2, pf_seq_.size()); ++i) pf_issue(i);
    }
    for (int li = 0; li < L_; ++li) {
        const BLayer& B = layers_[li];
        launch_rms_norm(x_, B.in_norm, h_, S, H_, eps_, st_);
        launch_quantize_per_token_rot(h_, qa_, qxs_, qasum_, S, H_, hadamard_, st_);
        w4_linear(B.q, S, H_, qp_);
        w4_linear(B.k, S, H_, kp_);
        w4_linear(B.v, S, H_, vp_);
        launch_rope_kv(qp_, kp_, vp_, rope_cos_, rope_sin_, slot_, pos_, q_, kc_[li], vc_[li], S, NH_, KVH_, D_, max_len_, st_);
        // PF-B (results/step5/PREREG_PFB.md): PA1 row tiles for chunks of > 16 rows - byte-identical to
        // decode_attention_kernel's M > 1 path (test_prefill_attn); it refuses smaller passes, which keep that kernel
        if (!launch_prefill_attention(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH_, KVH_, max_len_, D_, scale, 0, 0.f, st_))
            if (!launch_decode_attention(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH_, KVH_, max_len_, D_, scale, st_))
                throw std::runtime_error("BPTS: prefill attention unsupported for this head_dim");  // F7
        launch_quantize_per_token_rot(att_, qa_, qxs_, qasum_, S, NH_ * D_, hadamard_, st_);
        w4_linear(B.o, S, NH_ * D_, y_);
        launch_add(x_, y_, (size_t)S * H_, st_);
        launch_rms_norm(x_, B.post_norm, h_, S, H_, eps_, st_);
        launch_quantize_per_token_rot(h_, qa_, qxs_, qasum_, S, H_, hadamard_, st_);
        w4_linear(B.gate, S, H_, g_);
        w4_linear(B.up, S, H_, u_);
        launch_silu_mul(g_, u_, m_, (size_t)S * I_, st_);
        launch_quantize_per_token_rot(m_, qa_, qxs_, qasum_, S, I_, hadamard_, st_);
        w4_linear(B.down, S, I_, y_);
        launch_add(x_, y_, (size_t)S * H_, st_);
    }
    const __half* xl = x_ + (size_t)(S - 1) * H_;  // logits of the last row only
    launch_rms_norm(xl, final_norm_, h_, 1, H_, eps_, st_);
    launch_quantize_per_token_rot(h_, qa_, qxs_, qasum_, 1, H_, false, st_);
    launch_qlinear(4, qa_, qxs_, qasum_, head_qw_, head_s_, head_o_, nullptr, logits_, 1, V_, H_, 128, st_);
}

std::vector<float> BptsEngine::prefill(const std::vector<int32_t>& ids) {
    if (ids.empty() || len_ + (int)ids.size() > max_len_) throw std::runtime_error("bad prefill");
    // X5 CR1: chunks end on absolute multiples of PREF, so a prefill resumed mid-chunk (class-preserving reuse) lines
    // up with a fresh prefill's chunks from its first boundary on; from len_ 0 (or any aligned len_) as before
    for (size_t s = 0; s < ids.size();) {
        const int S = (int)std::min((size_t)(PREF - len_ % PREF), ids.size() - s);
        embed_rows(std::vector<int32_t>(ids.begin() + s, ids.begin() + s + S));
        stage_rows(S);
        forward_prefill(S);
        len_ += S;
        s += S;
    }
    std::vector<__half> hb(V_);
    CK(cudaMemcpyAsync(hb.data(), logits_, V_ * 2, cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    if (gate_digest_on()) dig_ = fnv1a64(hb.data(), hb.size() * 2, dig_);
    std::vector<float> out(V_);
    for (int i = 0; i < V_; ++i) out[i] = __half2float(hb[i]);
    return out;
}

std::vector<float> BptsEngine::prefill_verify(const std::vector<int32_t>& ids) {
    std::vector<float> lg;
    for (size_t s = 0; s < ids.size(); s += MAXR) {
        std::vector<int32_t> part(ids.begin() + s, ids.begin() + std::min(ids.size(), s + MAXR));
        lg = verify(part);
        lg.erase(lg.begin(), lg.end() - V_);
    }
    return lg;
}

// X5 Track L 3: the tokens that followed the most recent earlier occurrence of the longest suffix of h (>= lmin
// tokens, at most 32), at most k of them, into d; empty when the suffix never occurred before (P1, the dense engine's rule)
static void copy_draft(const std::vector<int32_t>& h, int k, int lmin, std::vector<int32_t>& d) {
    d.clear();
    const int n = (int)h.size();
    for (int L = std::min(32, n - 1); L >= lmin; --L)
        for (int s = n - L - 1; s >= 0; --s) {
            bool m = true;
            for (int j = L - 1; j >= 0 && m; --j) m = h[s + j] == h[n - L + j];
            if (m) { d.assign(h.begin() + s + L, h.begin() + std::min(n, s + L + k)); return; }
        }
}

// N5 G129: the rule of carthage::argmax_greedy (native/sampling.h) and of the device argmax - lowest index of the
// maximum, never a NaN; the old copy started from index 0, so a NaN there won (identical on finite logits). Still a
// copy: this file's own sampling code clashes with sampling.h, and merging the two is H12 / H17.
static int argmax_ptr(const float* l, int V) {
    float best = -3.402823466e38f;
    int b = 0;
    for (int i = 0; i < V; ++i)
        if (l[i] > best) { best = l[i]; b = i; }
    return b;
}
static int argmax_row(const std::vector<float>& v, size_t off, int V) { return argmax_ptr(v.data() + off, V); }

// Exact greedy speculation from `cur` (the model's next token after the prompt). Per pass: K draft tokens, one
// verification pass of K + 1 rows, accept the longest matching prefix + the verifier's own next token. Pipelined:
// while the CPU verifies pass N, the GPU already drafts pass N + 1 from the last draft token (assuming it is all
// accepted); if it is, and the chain's first token equals the verifier's next token, pass N + 1 needs no drafting.
// emit(token) returns false to stop. Returns the number of tokens emitted.
int BptsEngine::speculate(int32_t cur, int max_new, int K, BptsStats& S, const std::function<bool(int32_t)>& emit_out,
                          const std::vector<int32_t>* prompt) {
    auto is_eos = [&](int x) { for (int e : eos) if (x == e) return true; return false; };
    std::vector<int32_t> hist;  // X5 Track L 3: the prompt + every emitted token (the copy drafts' context)
    if (copy_k_ > 0 && prompt) hist = *prompt;
    auto emit = [&](int32_t x) { if (copy_k_ > 0) hist.push_back(x); return emit_out(x); };
    int copy_cur = copy_adapt_ ? std::min(3, copy_k_) : copy_k_;
    int emitted = 0;
    std::vector<int32_t> props;  // this pass's drafts when a chain already produced them
    std::vector<float> pp;       // their draft top-1 probabilities (draft_tau_ gating)
    bool have = false;
    long pass_id = 0;
    while (!is_eos(cur)) {
        ++emitted;
        if (!emit(cur) || emitted >= max_new) break;
        // the context is full: stop as the K0 loop does (it emitted one token more, then its next verification of
        // cur threw "bad verify" - X5, found generating to the last position; the servers cap max_new at the room)
        if (len_ + 1 >= max_len_) break;
        carthage::trace::Range pass_range("bpts.pass");
        const int base = len_;
        int k = std::min(K, std::min(max_new - emitted, max_len_ - len_ - 2));
        if (k <= 0) {
            if (v1_) cur = verify_argmax({cur})[0];
            else { std::vector<float> lg = verify({cur}); cur = argmax_row(lg, 0, V_); }
            have = false;
            continue;
        }
        if (copy_k_ > 0 && !have) {  // X5 Track L 3: an exact copy pass (verified like any draft; no plane draft)
            const int lim = std::min(copy_cur, std::min(max_new - emitted, max_len_ - len_ - 2));
            std::vector<int32_t> d;
            if (lim > 0) copy_draft(hist, lim, copy_min_, d);
            if (!d.empty()) {
                std::vector<int32_t> rows{cur};
                rows.insert(rows.end(), d.begin(), d.end());
                len_ = base;
                std::vector<int32_t> am;
                const double tc = now_ms();
                cpu_ms_ = 0;
                {
                    carthage::trace::Range vr("bpts.verify_copy");
                    if (v1_) am = verify_argmax(rows);
                    else { const std::vector<float> lg = verify(rows); for (int r = 0; r < (int)rows.size(); ++r) am.push_back(argmax_row(lg, (size_t)r * V_, V_)); }
                }
                S.copy_ms += now_ms() - tc;
                S.copy_cpu_ms += cpu_ms_;
                int j = 0;
                while (j < (int)d.size() && am[j] == d[j]) ++j;
                S.passes += 1; S.drafted += (long)d.size(); S.accepted += j; S.copy_passes += 1; S.copy_accepted += j;
                if (copy_adapt_) copy_cur = j == (int)d.size() ? std::min(copy_k_, 2 * copy_cur) : std::max(1, j + 1);
                len_ = base + 1 + j;
                if (carthage::trace::log_on())  // the same fields as a plane-draft pass, marked "copy"
                    carthage::trace::log_line("{\"engine\":\"bpts\",\"pass\":" + std::to_string(pass_id++) + ",\"pos\":" +
                                              std::to_string(base) + ",\"k\":" + std::to_string((int)d.size()) +
                                              ",\"accepted\":" + std::to_string(j) + ",\"copy\":true,\"from_chain\":false"
                                              ",\"chain_hit\":false,\"draft\":" + carthage::trace::ids(rows.begin() + 1, rows.end()) +
                                              ",\"target\":" + carthage::trace::ids(am.begin(), am.end()) + "}");
                bool stop = false;
                for (int i = 0; i < j; ++i) {
                    if (is_eos(rows[1 + i])) { stop = true; break; }
                    ++emitted;
                    if (!emit(rows[1 + i]) || emitted >= max_new) { stop = true; break; }
                }
                if (stop) break;
                cur = am[j];
                continue;
            }
        }
        double t = now_ms();
        const bool had = have;  // this pass's drafts came from the previous pass's chain
        carthage::trace::Range dr("bpts.draft");
        if (have && (int)props.size() > k) { props.resize(k); pp.resize(k); }
        if (draft_tau_ > 0) {  // gated: stop after a low-confidence draft; verify only what was drafted
            if (!have) {
                props.clear(); pp.clear();
                draft_gated(cur, base, base, k, props, pp);
            } else if ((int)props.size() < k && *std::min_element(pp.begin(), pp.end()) >= draft_tau_) {
                draft_gated(props.back(), base + (int)props.size(), base, k - (int)props.size(), props, pp);
            }
            k = (int)props.size();
        } else if (!have) {
            start_chain(cur, base, base, k);
            props = finish_chain();
        } else if ((int)props.size() < k) {  // the chain drafted the first tokens of this pass; draft the rest
            const std::vector<int32_t> more = [&] {
                start_chain(props.back(), base + (int)props.size(), base, k - (int)props.size());
                return finish_chain();
            }();
            props.insert(props.end(), more.begin(), more.end());
        }
        // during the verification, draft ahead: step 1 predicts the verifier's next token (if all k are accepted),
        // steps 2.. the next pass's first drafts; depth is sized to the GPU's idle time during the CPU residual
        const int depth = std::min(pipe_depth_, k + 1);
        const bool pipe = depth > 0 && (int)props.size() == k && base + k + depth < max_len_;
        if (pipe) start_chain(props[k - 1], base + k, base, depth);
        dr.end();
        S.draft_ms += now_ms() - t;
        std::vector<int32_t> rows{cur};
        rows.insert(rows.end(), props.begin(), props.end());
        len_ = base;
        t = now_ms();
        cpu_ms_ = 0;
        std::vector<int32_t> am;  // V1: the verifier's argmax per row
        {
            carthage::trace::Range vr("bpts.verify");
            if (v1_) am = verify_argmax(rows);
            else { const std::vector<float> lg = verify(rows); for (int r = 0; r <= k; ++r) am.push_back(argmax_row(lg, (size_t)r * V_, V_)); }
        }
        S.verify_ms += now_ms() - t;
        S.verify_cpu_ms += cpu_ms_;
        S.passes += 1;
        S.drafted += k;
        int j = 0;
        while (j < k && am[j] == props[j]) ++j;
        S.accepted += j;
        len_ = base + 1 + j;
        const int32_t next = am[j];
        have = false;
        bool hit = false;
        if (pipe) {
            t = now_ms();
            carthage::trace::Range fr("bpts.chain_finish");  // waits for the chain drafted during the verification
            const std::vector<int32_t> ch = finish_chain();
            fr.end();
            S.draft_ms += now_ms() - t;
            if (j == k && ch[0] == next && ch.size() > 1) {  // depth 1 only confirms `next`: nothing to reuse
                props.assign(ch.begin() + 1, ch.end());
                pp.assign(chain_p_.begin() + 1, chain_p_.end());
                have = true;
                hit = true;
                S.chain_hits += 1;
            }
        }
        if (carthage::trace::log_on())  // semantics only: durations come from the profiler's timeline (NVTX ranges)
            carthage::trace::log_line("{\"engine\":\"bpts\",\"pass\":" + std::to_string(pass_id++) + ",\"pos\":" +
                                      std::to_string(base) + ",\"k\":" + std::to_string(k) + ",\"accepted\":" +
                                      std::to_string(j) + ",\"from_chain\":" + (had ? "true" : "false") +
                                      ",\"chain_hit\":" + (hit ? "true" : "false") + ",\"draft\":" +
                                      carthage::trace::ids(rows.begin() + 1, rows.end()) + ",\"target\":" +
                                      carthage::trace::ids(am.begin(), am.end()) + "}");
        bool stop = false;
        for (int i = 0; i < j; ++i) {
            if (is_eos(rows[1 + i])) { stop = true; break; }  // rows: props may now hold the next pass
            ++emitted;
            if (!emit(rows[1 + i]) || emitted >= max_new) { stop = true; break; }
        }
        if (stop) break;
        cur = next;
    }
    S.emitted += emitted;
    return emitted;
}

std::vector<int32_t> BptsEngine::generate(const std::vector<int32_t>& prompt, int max_new, int K, BptsStats* st) {
    BptsStats local;
    BptsStats& S = st ? *st : local;
    reset();
    const double t = now_ms();
    std::vector<float> lg = prefill(prompt);
    S.prefill_ms += now_ms() - t;
    std::vector<int32_t> out;
    if (max_new > 0) speculate(argmax_row(lg, 0, V_), max_new, K, S, [&](int32_t x) { out.push_back(x); return true; }, &prompt);
    return out;
}

// Multi-user greedy speculation (same acceptance rule as speculate(), per user). Per round: finish or draft each
// active user's K proposals, start every user's pipelined chain (they run on the draft stream during the
// verification), one verification pass over all users' rows (each row carries its slot and position), then per-user
// acceptance. Rows are computed independently, so each user's tokens equal a single-user generate().
std::vector<std::vector<int32_t>> BptsEngine::generate_multi(const std::vector<std::vector<int32_t>>& prompts,
                                                              int max_new, int K, MultiStats* st) {
    MultiStats local;
    MultiStats& S = st ? *st : local;
    const int U = (int)prompts.size();
    if (U < 1 || U > nslots_ || U * (K + 1) > MAXR) throw std::runtime_error("generate_multi: users * (K + 1) <= 16");
    auto is_eos = [&](int x) { for (int e : eos) if (x == e) return true; return false; };
    struct User {
        int32_t cur = 0;
        std::vector<int32_t> props, ahead;
        bool have = false, pipe = false, done = false;
        int k = 0, base = 0, depth = 0;
    };
    std::vector<User> us(U);
    std::vector<std::vector<int32_t>> out(U);
    S.token_ms.assign(U, {});
    double t = now_ms();
    for (int u = 0; u < U; ++u) {
        select_slot(u);
        reset();
        us[u].cur = argmax_row(prefill(prompts[u]), 0, V_);
    }
    S.prefill_ms += now_ms() - t;
    const double t0 = now_ms();
    auto emit = [&](int u, int32_t x) {  // false: this user is finished
        if (is_eos(x)) return false;
        out[u].push_back(x);
        S.token_ms[u].push_back(now_ms() - t0);
        S.emitted += 1;
        return (int)out[u].size() < max_new;
    };
    for (int u = 0; u < U; ++u) us[u].done = !emit(u, us[u].cur);
    const int depth_max = pipe_depth_;
    while (true) {
        std::vector<int> act;
        for (int u = 0; u < U; ++u) {  // a user whose slot is full stops (its verify row would be written past max_len)
            if (us[u].done) continue;
            select_slot(u);
            if (len_ >= max_len_) us[u].done = true;
            else act.push_back(u);
        }
        if (act.empty()) break;
        t = now_ms();
        for (int u : act) {  // proposals: enqueue every chain that is still needed, then collect
            User& a = us[u];
            select_slot(u);
            a.k = std::max(0, std::min(K, std::min(max_new - (int)out[u].size(), max_len_ - len_ - 2)));
            if (a.have && (int)a.props.size() > a.k) a.props.resize(a.k);
            if (!a.have) a.props.clear();
            a.base = len_;
        }
        auto from = [&](const User& a) { return a.props.empty() ? a.cur : a.props.back(); };
        // batched: one chain of max(need) steps for all users that need proposals (a user may get extra steps,
        // which only write its own ring ahead of its sequence); per-user chains otherwise
        std::vector<ChainReq> req;
        std::vector<int> who;
        int n = 0;
        for (int u : act) {
            const User& a = us[u];
            const int need = a.k - (int)a.props.size();
            if (need <= 0) continue;
            req.push_back({u, from(a), a.base + (int)a.props.size(), a.base});
            who.push_back(u);
            n = std::max(n, need);
        }
        bool batched = batch_draft_ && !req.empty();
        for (const ChainReq& c : req) batched = batched && c.pos + n <= max_len_;
        if (batched) {
            start_chains(req, n);
            const auto res = finish_chains();
            for (size_t i = 0; i < who.size(); ++i) {
                User& a = us[who[i]];
                const int need = a.k - (int)a.props.size();
                a.props.insert(a.props.end(), res[i].begin(), res[i].begin() + need);
            }
        } else {
            for (int u : who) {
                User& a = us[u];
                select_slot(u);
                start_chain(from(a), len_ + (int)a.props.size(), len_, a.k - (int)a.props.size());
            }
            for (int u : who) {
                select_slot(u);
                const std::vector<int32_t> more = finish_chain();
                us[u].props.insert(us[u].props.end(), more.begin(), more.end());
            }
        }
        // draft ahead for the next round while the CPU verifies this one
        req.clear();
        n = 0;
        for (int u : act) {
            User& a = us[u];
            a.depth = std::min(depth_max, a.k + 1);
            a.pipe = a.depth > 0 && a.k > 0 && a.base + a.k + a.depth < max_len_;
            if (a.pipe) n = std::max(n, a.depth);
        }
        const bool pipe_batched = batch_draft_ && n > 0;
        for (int u : act) {
            User& a = us[u];
            if (!a.pipe) continue;
            if (pipe_batched) {
                if (a.base + a.k + n < max_len_) req.push_back({u, a.props[a.k - 1], a.base + a.k, a.base});
                else a.pipe = false;
            } else {
                select_slot(u);
                start_chain(a.props[a.k - 1], len_ + a.k, len_, a.depth);
            }
        }
        if (pipe_batched && !req.empty()) start_chains(req, n);
        S.draft_ms += now_ms() - t;
        std::vector<int32_t> ids;
        for (int u : act) {
            ids.push_back(us[u].cur);
            ids.insert(ids.end(), us[u].props.begin(), us[u].props.end());
        }
        const int R = (int)ids.size();
        t = now_ms();
        cpu_ms_ = 0;
        embed_rows(ids);  // also waits for st_, so the pinned row staging below is free
        save_slot();      // ds_[u].len is current for every user
        int r = 0;
        for (int u : act)  // each user's rows continue its own sequence in its own cache slot
            for (int i = 0; i <= us[u].k; ++i, ++r) { hrows_[r] = ds_[u].len + i; hrows_[PREF + r] = u; }
        rows_one_slot_ = act.size() == 1;  // O18b: one active user = one slot
        CK(cudaMemcpyAsync(pos_, hrows_, R * 8, cudaMemcpyHostToDevice, st_));
        CK(cudaMemcpyAsync(slot_, hrows_ + PREF, R * 8, cudaMemcpyHostToDevice, st_));
        forward_verify(R);
        std::vector<__half> hb((size_t)R * V_);
        CK(cudaMemcpyAsync(hb.data(), logits_, hb.size() * 2, cudaMemcpyDeviceToHost, st_));
        CK(cudaStreamSynchronize(st_));
        std::vector<float> lg(hb.size());
        for (size_t i = 0; i < hb.size(); ++i) lg[i] = __half2float(hb[i]);
        S.verify_ms += now_ms() - t;
        S.verify_cpu_ms += cpu_ms_;
        S.rounds += 1;
        S.rows += R;
        if (batch_draft_) {  // the draft-ahead batch ran during the verification
            t = now_ms();
            const auto res = req.empty() ? std::vector<std::vector<int32_t>>() : finish_chains();
            S.draft_ms += now_ms() - t;
            for (size_t i = 0; i < req.size(); ++i) {
                User& a = us[req[i].slot];
                a.ahead.assign(res[i].begin(), res[i].begin() + a.depth);
            }
        }
        r = 0;
        for (int u : act) {
            User& a = us[u];
            select_slot(u);
            const size_t off = (size_t)r * V_;
            r += a.k + 1;
            int j = 0;
            while (j < a.k && argmax_row(lg, off + (size_t)j * V_, V_) == a.props[j]) ++j;
            S.drafted += a.k;
            S.accepted += j;
            const int base = len_;
            len_ = base + 1 + j;
            const int32_t next = argmax_row(lg, off + (size_t)j * V_, V_);
            const std::vector<int32_t> rows(a.props.begin(), a.props.begin() + j);
            a.have = false;
            if (a.pipe) {
                std::vector<int32_t> ch;
                if (batch_draft_) {
                    ch = a.ahead;
                } else {
                    t = now_ms();
                    ch = finish_chain();
                    S.draft_ms += now_ms() - t;
                }
                if (j == a.k && ch[0] == next && ch.size() > 1) {
                    a.props.assign(ch.begin() + 1, ch.end());
                    a.have = true;
                }
            }
            bool alive = true;
            for (int32_t x : rows) if (!(alive = emit(u, x))) break;
            if (alive) alive = emit(u, next);
            a.cur = next;
            a.done = !alive;
        }
    }
    S.decode_ms += now_ms() - t0;
    return out;
}

int32_t BptsEngine::batch_join(int slot, const std::vector<int32_t>& prompt, int keep) {
    select_slot(slot);
    if (prompt.empty() || keep < 0 || keep > len_ || keep >= (int)prompt.size()) throw std::runtime_error("batch_join: bad keep");
    if (keep == 0) reset(); else rollback(keep);
    const std::vector<float> lg = prefill(keep == 0 ? prompt : std::vector<int32_t>(prompt.begin() + keep, prompt.end()));
    if (prefill_logits_out) *prefill_logits_out = lg;
    if ((int)busr_.size() < nslots_) busr_.resize(nslots_);
    BatchUser& a = busr_[slot];
    a.cur = argmax_row(lg, 0, V_);
    a.hist = prompt;
    a.hist.push_back(a.cur);
    return a.cur;
}

void BptsEngine::batch_join_begin(int slot, int keep) {
    select_slot(slot);
    if (keep < 0 || keep > len_) throw std::runtime_error("batch_join_begin: bad keep");
    if (keep == 0) reset(); else rollback(keep);
}

bool BptsEngine::batch_join_piece(int slot, const std::vector<int32_t>& prompt, int& pos, int max_rows, int32_t* first) {
    select_slot(slot);
    const int n = (int)prompt.size();
    if (pos != len_ || pos >= n || max_rows <= PREFILL_GEMV_ROWS) throw std::runtime_error("batch_join_piece: bad state");
    const int b = std::min((pos / PREF + 1) * PREF, n);  // the end of the absolute chunk holding pos
    int e = std::min(pos + max_rows, b);
    if (b - e > 0 && b - e <= PREFILL_GEMV_ROWS) e = b;  // no GEMV-sized remnant inside the chunk
    if (e - pos <= PREFILL_GEMV_ROWS && !(pos % PREF == 0 && e == b))
        throw std::runtime_error("batch_join_piece: a <= 16-row piece that is not a whole chunk");
    const std::vector<float> lg = prefill(std::vector<int32_t>(prompt.begin() + pos, prompt.begin() + e));
    pos = e;
    if (pos < n) return false;
    if (prefill_logits_out) *prefill_logits_out = lg;
    if ((int)busr_.size() < nslots_) busr_.resize(nslots_);
    BatchUser& a = busr_[slot];
    a.cur = argmax_row(lg, 0, V_);
    a.hist = prompt;
    a.hist.push_back(a.cur);
    *first = a.cur;
    return true;
}

// One round of generate_multi's scheme without the pipelined chain (depth 0, the default) and with speculate()'s
// copy drafts; per user the same acceptance rule, so each user's tokens are plain greedy's.
std::vector<std::vector<int32_t>> BptsEngine::batch_round(const std::vector<std::pair<int, int>>& users, int K,
                                                          MultiStats* st, std::vector<std::pair<int, int>>* info) {
    MultiStats local;
    MultiStats& S = st ? *st : local;
    struct A { int idx, u, k, base; std::vector<int32_t> props; bool copy; };
    std::vector<std::vector<int32_t>> out(users.size());
    if (info) info->assign(users.size(), {0, 0});
    std::vector<A> act;
    for (size_t i = 0; i < users.size(); ++i) {
        const int u = users[i].first, budget = users[i].second;
        if (u < 0 || u >= (int)busr_.size() || budget < 1) throw std::runtime_error("batch_round: bad user");
        select_slot(u);
        if (len_ >= max_len_) continue;  // full: its next row would be written past max_len (out stays empty)
        act.push_back({(int)i, u, std::max(0, std::min({K, budget, max_len_ - len_ - 2})), len_, {}, false});
    }
    if (act.empty()) return out;
    int rows = 0;
    for (const A& a : act) rows += a.k + 1;
    while (rows > MAXR) {  // too many draft rows for one pass: shorten the longest
        A* m = &act[0];
        for (A& a : act) if (a.k > m->k) m = &a;
        if (m->k == 0) throw std::runtime_error("batch_round: more than 16 users");
        --m->k;
        --rows;
    }
    double t = now_ms();
    for (A& a : act) {  // exact copy drafts (speculate()'s rule) where the context repeats
        if (copy_k_ <= 0 || a.k <= 0) continue;
        std::vector<int32_t> d;
        copy_draft(busr_[a.u].hist, std::min(copy_k_, a.k), copy_min_, d);
        if (!d.empty()) { a.props = d; a.k = (int)d.size(); a.copy = true; }
    }
    std::vector<ChainReq> req;
    std::vector<A*> who;
    int n = 0;
    for (A& a : act) {
        if (a.copy || a.k <= 0) continue;
        req.push_back({a.u, busr_[a.u].cur, a.base, a.base});
        who.push_back(&a);
        n = std::max(n, a.k);
    }
    bool batched = batch_draft_ && !req.empty();
    for (const ChainReq& c : req) batched = batched && c.pos + n <= max_len_;
    if (batched) {
        start_chains(req, n);
        const auto res = finish_chains();
        for (size_t i = 0; i < who.size(); ++i) who[i]->props.assign(res[i].begin(), res[i].begin() + who[i]->k);
    } else {
        for (A* a : who) {
            select_slot(a->u);
            start_chain(busr_[a->u].cur, len_, len_, a->k);
        }
        for (A* a : who) {
            select_slot(a->u);
            a->props = finish_chain();
            a->props.resize(a->k);
        }
    }
    S.draft_ms += now_ms() - t;
    std::vector<int32_t> ids;
    for (const A& a : act) {
        ids.push_back(busr_[a.u].cur);
        ids.insert(ids.end(), a.props.begin(), a.props.end());
    }
    const int R = (int)ids.size();
    t = now_ms();
    cpu_ms_ = 0;
    embed_rows(ids);  // also waits for st_, so the pinned row staging below is free
    save_slot();      // ds_[u].len is current for every user
    int r = 0;
    for (const A& a : act)
        for (int i = 0; i <= a.k; ++i, ++r) { hrows_[r] = ds_[a.u].len + i; hrows_[PREF + r] = a.u; }
    rows_one_slot_ = act.size() == 1;
    CK(cudaMemcpyAsync(pos_, hrows_, R * 8, cudaMemcpyHostToDevice, st_));
    CK(cudaMemcpyAsync(slot_, hrows_ + PREF, R * 8, cudaMemcpyHostToDevice, st_));
    forward_verify(R);
    std::vector<__half> hb((size_t)R * V_);
    CK(cudaMemcpyAsync(hb.data(), logits_, hb.size() * 2, cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    std::vector<float> lg(hb.size());
    for (size_t i = 0; i < hb.size(); ++i) lg[i] = __half2float(hb[i]);
    S.verify_ms += now_ms() - t;
    S.verify_cpu_ms += cpu_ms_;
    S.rounds += 1;
    S.rows += R;
    r = 0;
    for (const A& a : act) {
        select_slot(a.u);
        const size_t off = (size_t)r * V_;
        r += a.k + 1;
        int j = 0;
        while (j < a.k && argmax_row(lg, off + (size_t)j * V_, V_) == a.props[j]) ++j;
        S.drafted += a.k;
        S.accepted += j;
        len_ = a.base + 1 + j;
        const int32_t next = argmax_row(lg, off + (size_t)j * V_, V_);
        if (info) (*info)[a.idx] = {a.k, a.copy ? 1 : 0};
        std::vector<int32_t>& o = out[a.idx];
        o.assign(a.props.begin(), a.props.begin() + j);
        o.push_back(next);
        BatchUser& b = busr_[a.u];
        b.hist.insert(b.hist.end(), o.begin(), o.end());
        b.cur = next;
        S.emitted += (long)o.size();
    }
    return out;
}

std::vector<int32_t> BptsEngine::generate_plain(const std::vector<int32_t>& prompt, int max_new) {
    reset();
    std::vector<float> lg = prefill(prompt);
    std::vector<int32_t> out;
    int cur = argmax_row(lg, 0, V_);
    auto is_eos = [&](int x) { for (int e : eos) if (x == e) return true; return false; };
    while ((int)out.size() < max_new && !is_eos(cur)) {
        out.push_back(cur);
        lg = verify({cur});
        cur = argmax_row(lg, 0, V_);
    }
    return out;
}

namespace {
// A temperature / top-p distribution: the smallest set of most likely tokens whose mass reaches top_p (at least one),
// renormalized — the definition the plain sampler always used. Candidates by partial selection (the top 1024,
// widened only if they do not reach top_p) instead of sorting all ~152k logits every token.
struct Nucleus {
    std::vector<int> id;
    std::vector<double> p;
    std::vector<double> dense;  // p by token id (0 outside the nucleus): O(1) lookups for the residual
    double of(int x) const { return dense[x]; }
};

Nucleus nucleus(const float* l, int V, float T, float top_p) {
    // F8 (cloud review): as native/sampling.h - a NaN would break partial_sort's ordering (UB)
    if (V <= 0 || !(T > 0.f) || !(top_p > 0.f)) throw std::invalid_argument("nucleus: V > 0, T > 0, top_p > 0");
    for (int i = 0; i < V; ++i)
        if (!std::isfinite(l[i])) throw std::invalid_argument("nucleus: non-finite logit");
    const float mx = *std::max_element(l, l + V);
    std::vector<float> e(V);
    double z = 0;
    for (int i = 0; i < V; ++i) { e[i] = std::exp((l[i] - mx) / T); z += e[i]; }
    std::vector<int> idx(V);
    for (int i = 0; i < V; ++i) idx[i] = i;
    auto better = [&](int a, int b) { return e[a] > e[b] || (e[a] == e[b] && a < b); };
    if (top_p >= 1.f) {  // every token: no ordering needed
        Nucleus d;
        d.id = idx;
        d.p.resize(V);
        d.dense.resize(V);
        for (int i = 0; i < V; ++i) d.p[i] = d.dense[i] = e[i] / z;
        return d;
    }
    for (size_t m = std::min<size_t>(V, 1024);; m = std::min<size_t>(V, m * 8)) {
        std::partial_sort(idx.begin(), idx.begin() + m, idx.end(), better);
        double keep = 0;
        size_t n = 0;
        while (n < m && (keep < top_p * z || n == 0)) keep += e[idx[n++]];
        if (keep >= top_p * z || m == (size_t)V) {
            Nucleus d;
            d.dense.assign(V, 0.0);
            for (size_t i = 0; i < n; ++i) {
                d.id.push_back(idx[i]);
                d.p.push_back(e[idx[i]] / keep);
                d.dense[idx[i]] = d.p.back();
            }
            return d;
        }
    }
}
}  // namespace

int BptsEngine::stream(const std::vector<int32_t>& prompt, int max_new, int K, float temperature, float top_p,
                       uint64_t seed, TokenFn on_token, void* user, BptsStats* st, int keep) {
    BptsStats local;
    BptsStats& S = st ? *st : local;
    auto is_eos = [&](int x) { for (int e : eos) if (x == e) return true; return false; };
    if (keep < 0 || keep > len_ || keep >= (int)prompt.size()) throw std::runtime_error("stream: bad keep");
    if (keep == 0) reset(); else rollback(keep);
    double t = now_ms();
    std::vector<float> lg = keep == 0 ? prefill(prompt) : prefill(std::vector<int32_t>(prompt.begin() + keep, prompt.end()));
    if (prefill_logits_out) *prefill_logits_out = lg;
    S.prefill_ms += now_ms() - t;
    int emitted = 0;
    // splitmix64 of the seed: xorshift seeded directly with small consecutive seeds (1, 2, 3, ...) produces strongly
    // correlated first draws (found by the speculative-sampling chi-square test)
    uint64_t rng = seed + 0x9E3779B97F4A7C15ull;
    rng = (rng ^ (rng >> 30)) * 0xBF58476D1CE4E5B9ull;
    rng = (rng ^ (rng >> 27)) * 0x94D049BB133111EBull;
    rng ^= rng >> 31;
    if (!rng) rng = 0x9E3779B97F4A7C15ull;
    auto uniform = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (rng >> 11) * (1.0 / 9007199254740992.0); };
    auto draw = [&](const std::vector<int>& id, const std::vector<double>& p, double total) {
        double r = uniform() * total;
        for (size_t i = 0; i < id.size(); ++i) { r -= p[i]; if (r <= 0 && p[i] > 0) return id[i]; }  // F8: never zero mass
        for (size_t i = id.size(); i-- > 0;) if (p[i] > 0) return id[i];  // rounding left r > 0
        return id.back();
    };
    auto sample = [&](const float* l) -> int {
        if (temperature <= 0) return argmax_ptr(l, V_);  // N5 G130: no per-token copy of V logits
        const Nucleus d = nucleus(l, V_, temperature, top_p);
        return draw(d.id, d.p, 1.0);
    };
    int cur = sample(lg.data());
    if (K <= 0) {  // plain decoding of the verification (W4) model
        while (emitted < max_new && !is_eos(cur)) {
            ++emitted;
            if (!on_token(cur, user) || emitted >= max_new || len_ + 1 >= max_len_) break;
            if (temperature <= 0 && v1_) { cur = verify_argmax({cur})[0]; continue; }  // N5 G23: the device argmax, as speculate()
            lg = verify({cur});
            cur = sample(lg.data());
        }
        S.emitted += emitted;
        return emitted;
    }
    if (temperature <= 0) {
        if (max_new > 0) emitted = speculate(cur, max_new, K, S, [&](int32_t x) { return on_token(x, user); }, &prompt);
        return emitted;
    }
    // Exact speculative sampling (Leviathan et al. 2023): the draft samples each token from its own distribution q;
    // the verifier accepts it with probability min(1, p/q), and at the first rejection samples from the normalized
    // residual max(0, p - q). The emitted tokens are distributed exactly as sampling the verification model.
    if (max_new <= 0) return emitted;  // round-2 C2: the sampled loop emitted cur before checking max_new
    std::vector<float> dl(V_);
    while (!is_eos(cur)) {
        ++emitted;
        if (!on_token(cur, user) || emitted >= max_new) break;
        const int base = len_;
        const int k = std::min(K, std::min(max_new - emitted, max_len_ - len_ - 2));
        if (k <= 0) { lg = verify({cur}); cur = sample(lg.data()); continue; }
        t = now_ms();
        std::vector<int32_t> props;
        std::vector<Nucleus> qs;
        int32_t tok = cur;
        for (int i = 0; i < k; ++i) {  // one draft step at a time: the next input is the sampled token
            start_chain(tok, base + i, base, 1);
            finish_chain();
            CK(cudaMemcpyAsync(hdlog_, dlogits_, (size_t)(dvn_ > 0 ? dvn_ : V_) * 2, cudaMemcpyDeviceToHost, dst_));
            CK(cudaStreamSynchronize(dst_));
            const int NV = dvn_ > 0 ? dvn_ : V_;
            for (int v = 0; v < NV; ++v) dl[v] = __half2float(hdlog_[v]);
            qs.push_back(nucleus(dl.data(), NV, temperature, top_p));
            // N5 G221: the proposal over the kept ids (the rest have probability 0); ascending ids keep nucleus's
            // lower-index tie rule the full head's lower-id rule
            if (dvn_ > 0) carthage::draft_vocab_map_proposal(qs.back(), hdvmap_, V_);
            tok = draw(qs.back().id, qs.back().p, 1.0);
            props.push_back(tok);
        }
        S.draft_ms += now_ms() - t;
        std::vector<int32_t> rows{cur};
        rows.insert(rows.end(), props.begin(), props.end());
        len_ = base;
        t = now_ms();
        lg = verify(rows);
        S.verify_ms += now_ms() - t;
        S.passes += 1;
        S.drafted += k;
        int j = 0;
        int32_t next = -1;
        for (; j < k; ++j) {
            const Nucleus pd = nucleus(lg.data() + (size_t)j * V_, V_, temperature, top_p);
            const double px = pd.of(props[j]), qx = qs[j].of(props[j]);  // qx > 0: the draft sampled it
            if (uniform() < std::min(1.0, px / qx)) continue;
            std::vector<double> r(pd.id.size());
            double zr = 0;
            for (size_t a = 0; a < pd.id.size(); ++a) { r[a] = std::max(0.0, pd.p[a] - qs[j].of(pd.id[a])); zr += r[a]; }
            next = zr > 0 ? draw(pd.id, r, zr) : draw(pd.id, pd.p, 1.0);
            break;
        }
        if (j == k) next = sample(lg.data() + (size_t)k * V_);
        S.accepted += j;
        len_ = base + 1 + j;
        bool stop = false;
        for (int i = 0; i < j; ++i) {
            if (is_eos(props[i])) { stop = true; break; }
            ++emitted;
            if (!on_token(props[i], user) || emitted >= max_new) { stop = true; break; }
        }
        if (stop) break;
        cur = next;
    }
    S.emitted += emitted;
    return emitted;
}

}  // namespace carthage
