#include "cpu_check.h"
#include "engine_bpts.h"
#include "bpts_layout.h"
#include "json.h"
#include "digest.h"
#include "draft_vocab.h"
#include "trace.h"
#include "bpts_score.h"
#include "../kernels/carthage_kv8.cuh"  // KV8_GROUP, DT1R_MAX_ROWS

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <map>
#include <cmath>
#include <cstring>
#include <stdexcept>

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
                              __half* vr, int M, int H, int KVH, int D, int R, cudaStream_t st, bool perm);
bool launch_draft_attention_rows(const __half* q, const __half* k, const __half* v, const __half* kr, const __half* vr,
                                 const int64_t* pos, const int64_t* split, const int64_t* slot, __half* out, int M,
                                 int H, int KVH, int Tmax, int R, int D, float scale, cudaStream_t st);
void launch_draft_advance_rows(const int32_t* argmax, const float* prob, int32_t* tok, int64_t* pos, int32_t* step,
                               int32_t* list, float* plist, int M, int chain, cudaStream_t st,
                               const int32_t* map = nullptr);
void launch_rope_kv_ring(const __half* qp, const __half* kp, const __half* vp, const __half* cosT, const __half* sinT,
                         const int64_t* pos, __half* qo, __half* kr, __half* vr, int H, int KVH, int D, int R,
                         cudaStream_t st, bool perm);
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
// N5 G208 stage 1, the KV8V cache (declared as in native/engine_internal.h, whose CK this file does not take)
bool draft_attention_gqa_shape(int D, int G);
bool launch_draft_attention_gqa_kv8v(const __half* q, const __half* k, const int8_t* v8, const __half* vs,
                                     const __half* kr, const __half* vr, const int64_t* pos, const int64_t* split,
                                     float* part, __half* out, int H, int KVH, int Tmax, int R, int D, float scale,
                                     cudaStream_t st);
bool launch_draft_attention_rows_kv8v(const __half* q, const __half* k, const int8_t* v8, const __half* vs,
                                      const __half* kr, const __half* vr, const int64_t* pos, const int64_t* split,
                                      const int64_t* slot, __half* out, int M, int H, int KVH, int Tmax, int R, int D,
                                      float scale, cudaStream_t st);
void launch_rope_kv8(__half* qp, __half* kp, const __half* vp, const __half* qn, const __half* kn, float eps,
                     const __half* cosT, const __half* sinT, const int64_t* slot, const int64_t* pos, __half* qo,
                     void* kc, void* vc, __half* ksc, __half* vsc, int S, int H, int KVH, int D, int L, bool k8,
                     cudaStream_t st);
bool launch_decode_attention_kv8(const __half* q, const void* k, const void* v, const __half* ksc, const __half* vsc,
                                 const int64_t* slot, const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax,
                                 int D, float scale, int window, float softcap, bool k8, cudaStream_t st);
bool launch_decode_attention_rows_kv8(const __half* q, const void* k, const void* v, const __half* ksc,
                                      const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out, int M,
                                      int H, int KVH, int Tmax, int D, float scale, bool k8, cudaStream_t st);
bool launch_prefill_attention_pa2(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                  const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                  int window, float softcap, bool kv1, bool contiguous, cudaStream_t st);
bool launch_prefill_attention_pa2_kv8(const __half* q, const void* k, const void* v, const __half* ksc,
                                      const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out, int M,
                                      int H, int KVH, int Tmax, int D, float scale, int window, float softcap,
                                      bool contiguous, bool k8, cudaStream_t st);
int dt1_scratch_floats(int H, int P);
int dt1_blocks_per_sm(int H, int KVH, bool rot, bool k8, bool v8);
bool launch_decode_attention_dt1_quant(const __half* q, const void* k, const void* v, const __half* ksc,
                                       const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out,
                                       int32_t* a, float* xs, int32_t* asum, int M, int H, int KVH, int Tmax, int D,
                                       float scale, int window, float softcap, bool rot, bool k8, bool v8, int P,
                                       float* scr, int* cnt, cudaStream_t st, int GB, int TPP);
bool launch_decode_attention_dt1_rows(const __half* q, const void* k, const void* v, const __half* ksc,
                                      const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out, int M,
                                      int H, int KVH, int Tmax, int D, float scale, int window, float softcap, bool rot,
                                      bool k8, bool v8, int PS, int PL, int MINPOS, float* scr, int* cnt,
                                      cudaStream_t st, int TPPS);
void launch_gather_cols(const uint32_t* src, uint32_t* dst, int R, int V, const int32_t* map, int N, cudaStream_t st);
void launch_gather_cols(const __half* src, __half* dst, int R, int V, const int32_t* map, int N, cudaStream_t st);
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

namespace carthage {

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
    if (dmalloc_fail_ > 0 && ++dmalloc_n_ == dmalloc_fail_)  // N5 G208 I.7 fault injection (test hook)
        throw std::runtime_error("CARTHAGE_TEST_DMALLOC_FAIL: device allocation " + std::to_string(dmalloc_n_) + " refused");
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

static bool draft_graphs_on();

// family B's (and so KV8V's) shape: the KV8V draft attention variants exist for it (F.2 point 1, and kvprobe)
bool kv8v_draft_shape(int D, int G) { return (D == 64 || D == 128) && D % KV8_GROUP == 0 && draft_attention_gqa_shape(D, G); }

// N5 G208 F.2 point 2 (and carthage-bpts kvprobe): one probe, the shared part rule
Kv8vProbe kv8v_probe(int NH, int KVH, int D, int minpos_override) {
    Kv8vProbe p;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&p.sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&p.cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&p.cc_minor, cudaDevAttrComputeCapabilityMinor, dev));
    const int G = KVH > 0 && NH % KVH == 0 ? NH / KVH : 0;
    const bool shape = D == 128 && (G == 1 || G == 2 || G == 4 || G == 6 || G == 7 || G == 8);
    p.bps = shape ? dt1_blocks_per_sm(NH, KVH, false, false, true) : 0;  // KV8V: fp16 K, int8 V, no rotation (B.3)
    p.parts = dt1_parts(p.sms, p.bps, KVH, minpos_override);
    p.dt1_capable = shape && p.bps > 0;
    p.kv8_capable = kv8v_draft_shape(D, G);
    return p;
}

// FIXES G285: the families Q6 measured per GPU (cc, SMs) - a measured choice, not derived: A / B decode at 10,240 =
// 1.044 [1.015, 1.053] on the GTX 1650 (research/n5/results/q63/q6/selection.json). Any other GPU keeps B, design
// decision 2's default, until its own Q6 row is added here.
struct AutoFamily { int cc_major, cc_minor, sms; char family; const char* evidence; };
static constexpr AutoFamily kAutoFamily[] = {
    {7, 5, 14, 'A', "cc 7.5, 14 SMs: q63 Q6, A / B 1.044 [1.015, 1.053]"},
};

char kv8v_auto_family(const Kv8vProbe& p, const char** measured) {
    *measured = nullptr;
    for (const AutoFamily& a : kAutoFamily)
        if (a.cc_major == p.cc_major && a.cc_minor == p.cc_minor && a.sms == p.sms) {
            if (a.family == 'A' && !p.dt1_capable) return 'B';  // the measured family cannot run this shape
            *measured = a.evidence;
            return a.family;
        }
    return 'B';
}

// an integer knob's value e (getenv(name)): unset / empty = def, else a decimal integer in [lo, hi] (refused, named)
static long env_long(const char* name, const char* e, long def, long lo, long hi) {
    if (!e || !*e) return def;
    char* end = nullptr;
    const long v = strtol(e, &end, 10);
    if (*end || v < lo || v > hi)
        throw std::runtime_error(std::string(name) + "=" + e + ": expected an integer " + std::to_string(lo) + " .. " + std::to_string(hi));
    return v;
}

// N5 G208 F.1 - F.3, point 1 (before the CUDA context and any allocation): the cache format and every knob that could
// select another reader or writer, each parsed once into a validated value; an unknown spelling is refused, named
void BptsEngine::check_kv_format() {
    const char* kv = getenv("CARTHAGE_BPTS_KV");
    if (kv && *kv && strcmp(kv, "fp16") && strcmp(kv, "kv8v"))
        throw std::runtime_error(std::string("CARTHAGE_BPTS_KV=") + kv + ": unknown value (fp16 | kv8v)");
    kv8v_ = kv && !strcmp(kv, "kv8v");
    const char* fa = getenv("CARTHAGE_BPTS_ATTN");
    if (fa && *fa && strcmp(fa, "auto") && strcmp(fa, "dt1") && strcmp(fa, "kv8"))
        throw std::runtime_error(std::string("CARTHAGE_BPTS_ATTN=") + fa + ": unknown value (auto | dt1 | kv8)");
    const bool want_dt1 = fa && !strcmp(fa, "dt1");
    // auto / unset: provisionally B (the lower-memory value, so the pre-context certificate check stays safe) until
    // the probe resolves the per-GPU measured family (kv8v_auto_family, FIXES G285); kv8 / dt1 force B / A
    family_auto_ = kv8v_ && !want_dt1 && !(fa && !strcmp(fa, "kv8"));
    family_ = kv8v_ ? (want_dt1 ? 'A' : 'B') : 0;
    // G274: the fp16 cache's prefill attention for > 16-row chunks (KV8V always prefills on PA2 kv8)
    const char* pa = getenv("CARTHAGE_BPTS_PREFILL_ATTN");
    if (pa && *pa && strcmp(pa, "pa1") && strcmp(pa, "pa2"))
        throw std::runtime_error(std::string("CARTHAGE_BPTS_PREFILL_ATTN=") + pa + ": unknown value (pa1 | pa2)");
    pa2_prefill_ = !kv8v_ && pa && !strcmp(pa, "pa2");
    minpos_ovr_ = long_min_pos_env();
    dmalloc_fail_ = (int)env_long("CARTHAGE_TEST_DMALLOC_FAIL", getenv("CARTHAGE_TEST_DMALLOC_FAIL"), 0, 0, 1L << 30);
    dmalloc_n_ = 0;
    if (const char* nl = getenv("CARTHAGE_TEST_NAN_LOGITS"); nl && *nl) {  // r[:i], design I.6 / FIXES G243 (test hook)
        char* end = nullptr;
        nan_row_ = strtol(nl, &end, 10);
        long idx = 0;
        if (*end == ':') idx = strtol(end + 1, &end, 10);
        nan_idx_ = idx >= 0 && idx < V_ ? (int)idx : -1;  // checked before the narrowing
        if (*end || nan_row_ < 0 || nan_idx_ < 0)
            throw std::runtime_error(std::string("CARTHAGE_TEST_NAN_LOGITS=") + nl + ": expected r or r:i, 0 <= i < vocab");
    }
    lay_ = KvLayout::make(L_, nslots_, KVH_, max_len_, D_);  // the overflow / int-position refusals, both modes
    if (!kv8v_) return;
    const std::string mode = " (CARTHAGE_BPTS_KV=kv8v)";
    if (const char* da = getenv("CARTHAGE_DRAFT_ATTN"); da && *da) {
        if (!strcmp(da, "old"))
            throw std::runtime_error("CARTHAGE_DRAFT_ATTN=old selects the fp16 draft attention kernel: refused" + mode);
        throw std::runtime_error(std::string("CARTHAGE_DRAFT_ATTN=") + da + ": unknown value (unset | old)");
    }
    if (const char* o = getenv("CARTHAGE_O18B"); o && *o && strcmp(o, "0")) {
        if (!strcmp(o, "1")) throw std::runtime_error("CARTHAGE_O18B=1 selects the fp16 O18b verify reader: refused" + mode);
        throw std::runtime_error(std::string("CARTHAGE_O18B=") + o + ": unknown value (0 | 1)");
    }
    if (pa && !strcmp(pa, "pa1"))
        throw std::runtime_error("CARTHAGE_BPTS_PREFILL_ATTN=pa1 selects the fp16 PA1 prefill reader: refused" + mode);
    const int G = NH_ / KVH_;
    if (!kv8v_draft_shape(D_, G))
        throw std::runtime_error("CARTHAGE_BPTS_KV=kv8v: no KV8V draft attention for head_dim " + std::to_string(D_) + ", G " +
                                 std::to_string(G) + " (refused)");
    if (family_ == 'A' && (D_ != 128 || !(G == 1 || G == 2 || G == 4 || G == 6 || G == 7 || G == 8)))
        throw std::runtime_error("CARTHAGE_BPTS_ATTN=dt1: family A (DT1) needs head_dim 128 and G in {1, 2, 4, 6, 7, 8}; "
                                 "this model has head_dim " + std::to_string(D_) + ", G " + std::to_string(G) + mode);
}

// the memory-affecting knob vector (round 6: derived from the code, every value that changes a device or pinned
// allocation; tests/test_bpts_kv8v_knobs.py checks it against the registry's bpts_memory keys)
void BptsEngine::build_knobs(int dt1_pg, double lo_mb) {
    auto on = [](const char* n) { const char* e = getenv(n); return !(e && e[0] == '0'); };  // the engine's own rule
    const char* pb = getenv("CARTHAGE_PREBUILD_GRAPHS");  // capi_bpts.cpp's rule: on only for "1..."
    knobs_ = {{"kv", kv8v_ ? "kv8v" : "fp16", 0, 0},
              {"family", kv8v_ ? std::string(1, family_) : "none", 0, 0},
              {"dt1_pg", "", (double)dt1_pg, 1},
              {"max_len", "", (double)max_len_, 1},
              {"slots", "", (double)nslots_, 1},
              {"lo_mb", "", lo_mb, 1},
              {"draft_graph", "", draft_graphs_on() ? 1.0 : 0.0, 1},
              {"prebuild_graphs", "", pb && pb[0] == '1' ? 1.0 : 0.0, 1},
              {"graph_limit_mib", "", graph_limit_mib_, 1},
              {"pf_overlap", "", on("CARTHAGE_PF_OVERLAP") ? 1.0 : 0.0, 1},
              {"v1", "", v1_ ? 1.0 : 0.0, 1},
              {"zero_copy", "", on("CARTHAGE_ZERO_COPY") ? 1.0 : 0.0, -1},  // off: device copies of the residual
              {"ger", "", on("CARTHAGE_GER") ? 1.0 : 0.0, 1},
              {"stream_layers", "", (double)stream_layers(), 1},
              {"draft_vocab_n", "", (double)dvn_, 1}};
    std::string j = "{";
    for (const Knob& k : knobs_) {
        char num[64];
        snprintf(num, sizeof num, "%.17g", k.num);
        j += (j.size() > 1 ? ", \"" : "\"") + k.key + "\": " + (k.dir ? std::string(num) : "\"" + k.str + "\"");
    }
    knobs_json_ = j + "}";
}

void BptsEngine::cert_check(bool have_pg) {
    const char* cp = getenv("CARTHAGE_BPTS_CERT");
    if (!cp || !*cp) return;
    FILE* f = fopen(cp, "rb");
    if (!f) throw std::runtime_error(std::string("CARTHAGE_BPTS_CERT: cannot open ") + cp);
    std::string text;
    char buf[4096];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    fclose(f);
    const cj::Value v = cj::parse(text);
    if (!v.has("certified") || v["certified"].kind != cj::Value::Arr || v["certified"].arr.empty())
        throw std::runtime_error(std::string("CARTHAGE_BPTS_CERT: ") + cp + " has no certified vector");
    auto rank = [](const std::string& key, const std::string& x) {  // the string fields' memory order
        return key == "kv" ? (x == "fp16" ? 1 : 0) : (x == "B" ? 0 : 1);
    };
    std::string best;
    size_t best_n = SIZE_MAX;
    for (const cj::Value& e : v["certified"].arr) {
        if (!e.has("knobs") || e["knobs"].kind != cj::Value::Obj) throw std::runtime_error("CARTHAGE_BPTS_CERT: an entry has no knobs");
        const cj::Value& c = e["knobs"];
        std::vector<std::string> bad;
        for (const Knob& k : knobs_) {
            if (k.key == "graph_limit_mib") {  // applied, not compared; but required: a missing one would mean "no limit"
                if (!c.has(k.key) || c[k.key].kind != cj::Value::Num || !(c[k.key].d() >= 0)) bad.push_back(k.key + " (not certified)");
                continue;
            }
            if (k.key == "dt1_pg" && !have_pg) {  // compared after the probe; present in every certified vector
                if (!c.has(k.key)) bad.push_back(k.key + " (not certified)");
                continue;
            }
            if (!c.has(k.key)) { bad.push_back(k.key + " (not certified)"); continue; }
            const cj::Value& x = c[k.key];
            if (k.dir == 0) {
                const std::string cs = x.kind == cj::Value::Str ? x.s() : "?";
                const bool known = k.key == "kv" ? (cs == "fp16" || cs == "kv8v") : (cs == "A" || cs == "B" || cs == "none");
                if (!known) { bad.push_back(k.key + " " + cs + " (not a valid value)"); continue; }
                if (cs != k.str && rank(k.key, k.str) >= rank(k.key, cs)) bad.push_back(k.key + " " + k.str + " (certified " + cs + ")");
            } else {
                const double cn = x.kind == cj::Value::Num ? x.d() : -1e300 * k.dir;
                if (k.dir * (k.num - cn) > 0) {
                    char m[160];
                    snprintf(m, sizeof m, "%s %g (certified %g)", k.key.c_str(), k.num, cn);
                    bad.push_back(m);
                }
            }
        }
        if (bad.empty()) {
            cert_ = true;
            cert_graph_mib_ = c["graph_limit_mib"].d();
            cert_stream_ = c.has("stream_layers") && c["stream_layers"].kind == cj::Value::Num ? (int)c["stream_layers"].d() : 0;
            graph_limit_mib_ = cert_graph_mib_;
            return;
        }
        if (bad.size() < best_n) {
            best_n = bad.size();
            best.clear();
            for (const std::string& b : bad) best += (best.empty() ? "" : ", ") + b;
        }
    }
    throw std::runtime_error(std::string("CARTHAGE_BPTS_CERT=") + cp + ": this knob vector takes more memory than every "
                             "certified one (" + best + "): refused");
}

void BptsEngine::set_graph_limit(double mib) {
    if (cert_) {  // 0 = no limit: above any finite certified limit
        const double want = mib > 0 ? mib : 1e300, have = cert_graph_mib_ > 0 ? cert_graph_mib_ : 1e300;
        if (want > have)
            throw std::runtime_error("CARTHAGE_BPTS_CERT: graph_limit_mib " + std::to_string(mib) + " exceeds the certified " +
                                     std::to_string(cert_graph_mib_));
    }
    graph_limit_mib_ = mib;
}

void BptsEngine::init(const std::string& path, int device, double lo_cache_mb) {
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
    check_kv_format();  // N5 G208 F.2 point 1: the cache format and its knobs, before the context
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
    build_knobs(0, lo_cache_mb);  // N5 G208: the vector (KV8V: the family's DT1 grid follows the probe below)
    if (!kv8v_) fprintf(stderr, "BPTS knobs: %s\n", knobs_json_.c_str());
    fprintf(stderr, "BPTS prefill attention: %s\n", kv8v_ ? "pa2-kv8" : pa2_prefill_ ? "pa2" : "pa1");  // G274
    cert_check(false);            // a memory-increasing deviation from a certified vector: refused before the context
    if (const cudaError_t e = cudaSetDeviceFlags(cudaDeviceScheduleSpin); e != cudaSuccess) {  // F7: say so, go on
        fprintf(stderr, "BPTS: cudaSetDeviceFlags(spin) failed: %s\n", cudaGetErrorString(e));
        cudaGetLastError();
    }
    CK(cudaSetDevice(device));
    if (kv8v_) {  // N5 G208 F.2 point 2: the family probe, after the context and before the arena
        const Kv8vProbe pr = kv8v_probe(NH_, KVH_, D_, minpos_ovr_);
        if (family_auto_) {
            Kv8vProbe id = pr;  // CARTHAGE_TEST_AUTO_GPU=major.minor.sms (test hook): the identity auto looks up, only
            if (const char* t = getenv("CARTHAGE_TEST_AUTO_GPU"); t && *t) {
                const char* p = t;
                long v[3] = {};
                bool ok = true;
                for (int i = 0; i < 3 && ok; ++i) {  // three dot-separated decimals, each range-checked (no %d wrap)
                    char* end = nullptr;
                    errno = 0;
                    v[i] = strtol(p, &end, 10);
                    ok = *p >= '0' && *p <= '9' && end != p && errno == 0 && v[i] >= (i == 1 ? 0 : 1) && v[i] <= 1024 && *end == (i < 2 ? '.' : '\0');
                    p = end + (i < 2);
                }
                if (!ok) throw std::runtime_error(std::string("CARTHAGE_TEST_AUTO_GPU=") + t + ": expected major.minor.sms");
                id.cc_major = (int)v[0], id.cc_minor = (int)v[1], id.sms = (int)v[2];
            }
            const char* measured = nullptr;
            family_ = kv8v_auto_family(id, &measured);
            fprintf(stderr, "BPTS KV8V auto: family %c (%s)\n", family_,
                    measured ? (std::string("measured, ") + measured).c_str() : "unmeasured GPU or shape: B");
        }
        if (family_ == 'A' && !pr.dt1_capable)
            throw std::runtime_error("CARTHAGE_BPTS_ATTN=dt1: family A has no resident DT1 block on this GPU (bps " +
                                     std::to_string(pr.bps) + ")");
        dt1p_ = pr.parts;
        fprintf(stderr, "BPTS KV8V: family %c, SMs %d, bps %d, PS %d, PL %d, MINPOS %d\n", family_, pr.sms, pr.bps,
                dt1p_.PS, dt1p_.PL, dt1p_.MINPOS);
        build_knobs(family_ == 'A' ? std::max(dt1p_.PS, dt1p_.PL) : 0, lo_cache_mb);
        fprintf(stderr, "BPTS knobs: %s\n", knobs_json_.c_str());
        cert_check(true);
    }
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
    host_ = HostBuffer(host, false);  // N5 G327 variant: no advice: advised before the first touch; no zero-fill pass (the copy below writes it)
    std::map<std::string, const void*> ptr, hptr;
    for (auto& [n, o] : goff) {
        const cj::Value& t = T[n];
        CK(cudaMemcpy((char*)arena_ + o, base + blob + t["offset"].i(), t["nbytes"].i(), cudaMemcpyHostToDevice));
        ptr[n] = (char*)arena_ + o;
    }
    for (auto& [n, o] : hoff) {
        const cj::Value& t = T[n];
        const size_t nb = t["nbytes"].i();
        memcpy(host_.data() + o, base + blob + t["offset"].i(), nb);
        memset(host_.data() + o + nb, 0, (nb + 255) / 256 * 256 - nb);  // the alignment gap: zero, as resize left it
        (is_host(n) ? ptr : hptr)[n] = host_.data() + o;
    }
    memset(host_.data() + host, 0, host_.rounded() - host);  // the 2 MB tail: every advised page is touched before the pin
    std::fprintf(stderr, "BPTS host tensors: %.0f MB, huge pages %.0f%%\n", host / 1048576.0,
                 100 * huge_share(host_.data(), host));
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
    if (kv8v_) {  // N5 G208 D.2: three slabs (owned through dev_allocs_), per-layer non-owning views
        kslab_ = dmalloc(lay_.k_bytes());
        vslab_ = dmalloc(lay_.v_bytes());
        sslab_ = dmalloc(lay_.s_bytes());
        for (int i = 0; i < L_; ++i) {
            kc_.push_back((__half*)kslab_ + lay_.layer_kv() * i);
            vc8_.push_back((int8_t*)vslab_ + lay_.layer_kv() * i);
            vs_.push_back((__half*)sslab_ + lay_.layer_s() * i);
        }
    } else {
        const size_t kvn = (size_t)KVH_ * max_len_ * D_;
        for (int i = 0; i < L_; ++i) {  // [slots, KVH, max_len, D] per layer
            kc_.push_back((__half*)dmalloc(kvn * nslots_ * 2));
            vc_.push_back((__half*)dmalloc(kvn * nslots_ * 2));
        }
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
    if (family_ == 'A') {  // N5 G208 G.1 item 13: the DT1 scratch + self-resetting tickets, LAST (family B has none)
        const int PG = std::max(dt1p_.PS, dt1p_.PL);
        dt1scr_ = (float*)dmalloc((size_t)DT1R_MAX_ROWS * dt1_scratch_floats(NH_, PG) * 4);
        dt1cnt_ = (int*)dmalloc((size_t)DT1R_MAX_ROWS * KVH_ * 4);
        CK(cudaMemset(dt1cnt_, 0, (size_t)DT1R_MAX_ROWS * KVH_ * 4));
    }
    CK(cudaDeviceSynchronize());  // G399: the load's blocking copies and memsets have landed before a launch on st_
}

int BptsEngine::set_stream_layers(int n) {
    if (cert_ && n > cert_stream_)
        throw std::runtime_error("CARTHAGE_BPTS_CERT: stream_layers " + std::to_string(n) + " exceeds the certified " +
                                 std::to_string(cert_stream_));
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
    kc_.clear(); vc_.clear(); vc8_.clear(); vs_.clear();  // N5 G208 D.2: the views die with their slabs
    kslab_ = vslab_ = sslab_ = nullptr;
    dt1scr_ = nullptr;
    dt1cnt_ = nullptr;
    dev_allocs_.clear();
    pinned_allocs_.clear();
    for (auto*& r : ring_) { if (r) cudaFree(r); r = nullptr; }
    for (float*& g : gylo_) { if (g) cudaFree(g); g = nullptr; }
    if (host_registered_ && cudaHostUnregister(host_.data()) != cudaSuccess) {
        std::fprintf(stderr, "BPTS: cudaHostUnregister of the host tensors failed; the buffer is kept (not freed)\n");
        host_.abandon();  // freeing memory CUDA may still hold pinned would be a use after free (G334 review r1 #1)
    }
    host_registered_ = false;
    host_ = HostBuffer();  // freed after the unpin (G334); release() may run again (destructor after a failed init)
    for (cudaEvent_t* e : {&ev_quant_, &ev_ready_[0], &ev_ready_[1], &ev_free_[0], &ev_free_[1], &pf_ready_[0], &pf_ready_[1],
                           &pf_free_[0], &pf_free_[1]})
        if (*e) { cudaEventDestroy(*e); *e = nullptr; }
    for (cudaStream_t* t : {&st_, &cst_, &dst_, &pst_})
        if (*t) { cudaStreamDestroy(*t); *t = nullptr; }
}

void BptsEngine::embed_rows(const std::vector<int32_t>& ids) {
    for (int32_t id : ids)
        if (id < 0 || id >= V_) throw std::runtime_error("token id out of range");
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
        for (int i = 0; i < n; ++i)
            launch_gemv4_planes(qa_, qxs_, qasum_, lin[i]->hi, lin[i]->lo_gpu, lin[i]->scales, lin[i]->offsets,
                                lin[i]->bias, outs[i], S, lin[i]->n, K, lin[i]->group, st_);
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
        }
        return;
    }
    if (cur_ring_) {  // low planes streamed over PCIe into the ring: to cached-word layout, then the same GEMV
        launch_quantize_per_token_rot(x_in, qa_, qxs_, qasum_, S, K, hadamard_, st_);
        uint32_t* words = w4_stage_;  // prefill scratch, free during verification
        for (int i = 0; i < n; ++i) {
            launch_lo_lut_to_words(cur_ring_ + lin[i]->lo_off, words, lin[i]->n, K, st_);
            launch_gemv4_planes(qa_, qxs_, qasum_, lin[i]->hi, words, lin[i]->scales, lin[i]->offsets, lin[i]->bias,
                                outs[i], S, lin[i]->n, K, lin[i]->group, st_);
        }
        return;
    }
    launch_quantize_per_token_rot(x_in, qa_, qxs_, qasum_, S, K, hadamard_, st_);
    CK(cudaMemcpyAsync(ha_, qa_, (size_t)S * K, cudaMemcpyDeviceToHost, st_));
    CK(cudaMemcpyAsync(hxs_, qxs_, (size_t)S * (K / 64) * 4, cudaMemcpyDeviceToHost, st_));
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
    // the combine reads the residual straight from pinned host memory (zero-copy, unified addressing): no H2D copy
    // that could queue behind PCIe-streamed low planes on the copy engine
    for (int i = 0; i < n; ++i) {
        if (!zero_copy_) CK(cudaMemcpyAsync(ylo_[i], hlo_[i], (size_t)S * lin[i]->n * 4, cudaMemcpyHostToDevice, st_));
        launch_bpts_combine(yhi_[i], zero_copy_ ? hlo_[i] : ylo_[i], lin[i]->bias, outs[i], S, lin[i]->n, st_);
    }
}

// full W4 model on S rows (positions len_..len_+S-1); logits for all rows. Mirrors runtime/engine.py's layer.
void BptsEngine::forward_verify(int S) {
    LAUNCH_CHECK();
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
        }
        launch_rms_norm(x_, B.in_norm, h_, S, H_, eps_, st_);
        const BLinear* qkv[3] = {&B.q, &B.k, &B.v};
        __half* qkv_out[3] = {qp_, kp_, vp_};
        prof_stage_ = 0;
        split_linears(h_, S, H_, qkv, qkv_out, 3);
        if (capture_) capture_rows(li, S);
        write_kv(li, S);
        attention_rows(li, S, false);
        const BLinear* o[1] = {&B.o};
        __half* o_out[1] = {y_};
        prof_stage_ = 1;
        split_linears(att_, S, NH_ * D_, o, o_out, 1);
        launch_add(x_, y_, (size_t)S * H_, st_);
        launch_rms_norm(x_, B.post_norm, h_, S, H_, eps_, st_);
        const BLinear* gu[2] = {&B.gate, &B.up};
        __half* gu_out[2] = {g_, u_};
        prof_stage_ = 2;
        split_linears(h_, S, H_, gu, gu_out, 2);
        launch_silu_mul(g_, u_, m_, (size_t)S * I_, st_);
        const BLinear* dn[1] = {&B.down};
        __half* dn_out[1] = {y_};
        prof_stage_ = 3;
        split_linears(m_, S, I_, dn, dn_out, 1);
        launch_add(x_, y_, (size_t)S * H_, st_);
        if (sj >= 0) {
            CK(cudaEventRecord(ev_free_[sj % 2], st_));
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
    inject_nan(S);
}

// the cache writer of S staged rows (W1 / W2): fp16 rope_kv, or KV8V's rope_kv8 (k8 false: fp16 K + int8 V, KV1)
void BptsEngine::write_kv(int li, int S) {
    if (kv8v_)
        launch_rope_kv8(qp_, kp_, vp_, nullptr, nullptr, 0.f, rope_cos_, rope_sin_, slot_, pos_, q_, kc_[li], vc8_[li],
                        nullptr, vs_[li], S, NH_, KVH_, D_, max_len_, false, st_);
    else
        launch_rope_kv(qp_, kp_, vp_, rope_cos_, rope_sin_, slot_, pos_, q_, kc_[li], vc_[li], S, NH_, KVH_, D_, max_len_, st_);
}

// The attention of S staged rows (hrows_ / slot_ / pos_) over the main cache (design A, R1 - R4). One family per
// engine (B.1), so every row of a verify pass and the one-row decode run the same per-row arithmetic (K3 == K0).
void BptsEngine::attention_rows(int li, int S, bool prefill) {
    const float scale = (float)(1.0 / std::sqrt((double)D_));
    if (!kv8v_) {
        if (prefill) {
            // G274 (CARTHAGE_BPTS_PREFILL_ATTN=pa2): PA2 for chunks of > 16 rows of one slot (tier reassociation; plain
            // layout: kv1 false); it refuses before any launch otherwise (<= 16 rows, D not 64 / 128), PA1 / decode follow.
            if (pa2_prefill_ && launch_prefill_attention_pa2(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH_, KVH_, max_len_,
                                                             D_, scale, 0, 0.f, false, rows_one_slot_, st_))
                return;
            // PF-B (results/step5/PREREG_PFB.md): PA1 row tiles for chunks of > 16 rows - byte-identical to
            // decode_attention_kernel's M > 1 path (test_prefill_attn); it refuses smaller passes, which keep that kernel
            if (!launch_prefill_attention(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH_, KVH_, max_len_, D_, scale, 0, 0.f, st_))
                if (!launch_decode_attention(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH_, KVH_, max_len_, D_, scale, st_))
                    throw std::runtime_error("BPTS: prefill attention unsupported for this head_dim");  // F7
            return;
        }
        // O18b (CARTHAGE_O18B=1): the rows of ONE slot share each K / V load (byte-identical, native/test_o18b_ref.cu)
        const bool rows = o18b_ && rows_one_slot_ &&
                          launch_decode_attention_rows(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH_, KVH_, max_len_, D_, scale, st_);
        if (!rows && !launch_decode_attention(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH_, KVH_, max_len_, D_, scale, st_))
            throw std::runtime_error("BPTS: decode attention unsupported for this head_dim");  // F7
        return;
    }
    bool ok = false;
    if (S > MAXR) {  // R1: a prefill chunk of > 16 rows, one slot with consecutive positions (stage_rows)
        ok = prefill && rows_one_slot_ &&
             launch_prefill_attention_pa2_kv8(q_, kc_[li], vc8_[li], nullptr, vs_[li], slot_, pos_, att_, S, NH_, KVH_,
                                              max_len_, D_, scale, 0, 0.f, true, false, st_);
    } else if (family_ == 'A') {  // R2 - R4, family A: one-row DT1 attention-only / DT1R, the same part rule (B.3)
        if (S == 1) {
            const int P = hrows_[0] >= dt1p_.MINPOS ? dt1p_.PL : dt1p_.PS;  // the row's position, host-staged
            ok = launch_decode_attention_dt1_quant(q_, kc_[li], vc8_[li], nullptr, vs_[li], slot_, pos_, att_, nullptr,
                                                   nullptr, nullptr, 1, NH_, KVH_, max_len_, D_, scale, 0, 0.f, false,
                                                   false, true, P, dt1scr_, dt1cnt_, st_, 0, 0);
        } else {
            ok = launch_decode_attention_dt1_rows(q_, kc_[li], vc8_[li], nullptr, vs_[li], slot_, pos_, att_, S, NH_, KVH_,
                                                  max_len_, D_, scale, 0, 0.f, false, false, true, dt1p_.PS, dt1p_.PL,
                                                  dt1p_.MINPOS, dt1scr_, dt1cnt_, st_, 0);
        }
    } else {  // family B: kv8-rows for 2 - 4 rows of one slot, else decode_attention_kv8 (M = 1: U 4; M > 1: U 1)
        ok = S >= 2 && rows_one_slot_ &&
             launch_decode_attention_rows_kv8(q_, kc_[li], vc8_[li], nullptr, vs_[li], slot_, pos_, att_, S, NH_, KVH_,
                                              max_len_, D_, scale, false, st_);
        if (!ok)
            ok = launch_decode_attention_kv8(q_, kc_[li], vc8_[li], nullptr, vs_[li], slot_, pos_, att_, S, NH_, KVH_,
                                             max_len_, D_, scale, 0, 0.f, false, st_);
    }
    if (!ok) throw std::runtime_error("BPTS KV8V: no attention kernel for " + std::to_string(S) + " rows (refused)");
}

// CARTHAGE_TEST_NAN_LOGITS=r:i (design I.6, FIXES G243): a NaN at vocabulary index i of the r-th logits row the engine
// produces (prefill() rows and verification rows, counted from 0), on the device before any argmax or readback
void BptsEngine::inject_nan(int rows) {
    if (nan_row_ >= logits_rows_ && nan_row_ < logits_rows_ + rows) {
        static const uint16_t qnan = 0x7E00;
        CK(cudaMemcpyAsync(logits_ + (size_t)(nan_row_ - logits_rows_) * V_ + nan_idx_, &qnan, 2, cudaMemcpyHostToDevice, st_));
        CK(cudaStreamSynchronize(st_));  // the pageable source must outlive the copy
    }
    logits_rows_ += rows;
}

// host copies of logits rows at positions base .. base + rows - 1: the finite check (check_finite_logits) and the
// per-position digests (record_rows, kvtest's K3 == K0 gate)
void BptsEngine::check_rows(const __half* h, int rows, int base) {
    for (int r = 0; r < rows; ++r) {
        const __half* row = h + (size_t)r * V_;
        if (record_rows) row_digests[base + r] = fnv1a64(row, (size_t)V_ * 2, 0xcbf29ce484222325ull);
        if (check_finite_logits) {
            std::vector<float> f(V_);
            for (int v = 0; v < V_; ++v) f[v] = __half2float(row[v]);
            check_finite(f.data(), V_);
        }
    }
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
        launch_rope_kv_ring(dqp_, dkp_, dvp_, rope_cos_, rope_sin_, dpos_, dq_, kr_[li], vr_[li], NH_, KVH_, D_, RING, s, kv8v_);
        // FOUND_ISSUES E8: a head layout the GQA split kernel lacks falls back to the previous kernel (same tokens:
        // drafting only proposes); throw only when neither supports it
        bool dok;
        if (kv8v_) {  // N5 G208 C.2: the KV8V variant only (no fp16 reader of this cache; the shape was checked at init)
            const size_t ko = lay_.slot_kv(cur_slot_), so = lay_.slot_s(cur_slot_);
            dok = launch_draft_attention_gqa_kv8v(dq_, kc_[li] + ko, vc8_[li] + ko, vs_[li] + so, kr_[li], vr_[li], dpos_,
                                                  dsplit_, dpart_, datt_, NH_, KVH_, max_len_, RING, D_, scale, s);
            if (!dok) throw std::runtime_error("BPTS KV8V: no KV8V draft attention for this shape (refused at init)");
        } else {
            dok = dpart_ && launch_draft_attention_gqa(dq_, kc_[li] + kv_off_, vc_[li] + kv_off_, kr_[li], vr_[li], dpos_,
                                                       dsplit_, dpart_, datt_, NH_, KVH_, max_len_, RING, D_, scale, s);
        }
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
    check_ring_span(pos, n, split);  // E.2: before any copy or launch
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
                                 M, NH_, KVH_, D_, RING, s, kv8v_);
        const bool aok = kv8v_ ? launch_draft_attention_rows_kv8v(bq_, kc_[li], vc8_[li], vs_[li], ds_[0].kr[li], ds_[0].vr[li],
                                                                  bpos_, bsplit_, bslot_, batt_, M, NH_, KVH_, max_len_,
                                                                  RING, D_, scale, s)
                               : launch_draft_attention_rows(bq_, kc_[li], vc_[li], ds_[0].kr[li], ds_[0].vr[li], bpos_,
                                                             bsplit_, bslot_, batt_, M, NH_, KVH_, max_len_, RING, D_,
                                                             scale, s);
        if (!aok) throw std::runtime_error("draft attention: unsupported head_dim");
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
    for (const ChainReq& q : reqs) {  // design round 3 #5: every request validated before any staging write or launch
        check_ring_span(q.pos, n, q.split);
        if ((int64_t)q.pos + n > max_len_) throw std::runtime_error("context overflow");
        if (q.slot < 0 || q.slot >= nslots_) throw std::runtime_error("bad slot");
    }
    CK(cudaEventSynchronize(bdone_));  // the previous batch and its pinned staging copies are done
    for (int r = 0; r < M; ++r) {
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

// N5 G208 E.2: draft step i of a chain runs at pos + i and reads ring rows split .. pos + i; two live positions alias
// mod RING iff the live span pos + n - split exceeds RING. A production error in both modes (today's flows: <= 31)
void BptsEngine::check_ring_span(int64_t pos, int n, int64_t split) const {
    if (split < 0 || split > pos)
        throw std::runtime_error("draft ring: split " + std::to_string(split) + " outside [0, " + std::to_string(pos) + "]");
    if (pos + n - split > RING)
        throw std::runtime_error("draft ring: live span " + std::to_string(pos + n - split) + " exceeds " + std::to_string(RING));
}

void BptsEngine::run_chain(int32_t tok, int pos, int split, int n) {
    start_chain(tok, pos, split, n);
    (void)finish_chain();
}

void BptsEngine::run_chains(const std::vector<TestChainReq>& reqs, int n) {
    std::vector<ChainReq> q;
    for (const TestChainReq& r : reqs) q.push_back({r.slot, r.tok, r.pos, r.split});
    start_chains(q, n);
    (void)finish_chains();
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
    if (gate_digest_on() || check_finite_logits || record_rows) {  // G1: the gate-only full readback (verify()'s bytes)
        std::vector<__half> hb((size_t)S * V_);
        CK(cudaMemcpy(hb.data(), logits_, hb.size() * 2, cudaMemcpyDeviceToHost));
        if (gate_digest_on()) dig_ = fnv1a64(hb.data(), hb.size() * 2, dig_);
        check_rows(hb.data(), S, len_);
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
    if (check_finite_logits || record_rows) check_rows(hb.data(), S, len_);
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
        if (capture_) capture_rows(li, S);
        write_kv(li, S);
        attention_rows(li, S, true);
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
    inject_nan(1);  // the one logits row a prefill produces (its last row)
    std::vector<__half> hb(V_);
    CK(cudaMemcpyAsync(hb.data(), logits_, V_ * 2, cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    if (gate_digest_on()) dig_ = fnv1a64(hb.data(), hb.size() * 2, dig_);
    if (check_finite_logits || record_rows) check_rows(hb.data(), 1, len_ - 1);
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

// ---- N5 G208 test-driver hooks (carthage-bpts kvtest, FIXES G242): no effect on any path unless called ----

// FNV-1a of len_ and every cache byte: the main cache (fp16 per-layer K / V, or the three KV8V slabs) and the draft
// ring of every layer and slot. Waits for every stream; changes nothing.
uint64_t BptsEngine::state_digest() {
    for (cudaStream_t t : {st_, dst_, cst_}) CK(cudaStreamSynchronize(t));
    uint64_t h = fnv1a64(&len_, sizeof len_, 0xcbf29ce484222325ull);
    std::vector<uint8_t> buf;
    auto fold = [&](const void* d, size_t n) {
        for (size_t o = 0; o < n; o += 64u << 20) {
            const size_t m = std::min<size_t>(64u << 20, n - o);
            buf.resize(m);
            CK(cudaMemcpy(buf.data(), (const uint8_t*)d + o, m, cudaMemcpyDeviceToHost));
            h = fnv1a64(buf.data(), m, h);
        }
    };
    if (kv8v_) {
        fold(kslab_, lay_.k_bytes());
        fold(vslab_, lay_.v_bytes());
        fold(sslab_, lay_.s_bytes());
    } else {
        for (int li = 0; li < L_; ++li) { fold(kc_[li], lay_.layer_kv() * 2); fold(vc_[li], lay_.layer_kv() * 2); }
    }
    const size_t ringb = (size_t)KVH_ * RING * D_ * nslots_ * 2;
    for (int li = 0; li < L_; ++li) { fold(ds_[0].kr[li], ringb); fold(ds_[0].vr[li], ringb); }
    return h;
}

// the selected slot's rows past len_ in every layer and head (design I.5 T-STALE): K = fp16 1e4; KV8V V codes
// +127 / -127 alternating and scales fp16 1e4 (fp16 mode: V = 1e4). The readers must never see them.
void BptsEngine::poison_stale() {
    for (cudaStream_t t : {st_, dst_, cst_}) CK(cudaStreamSynchronize(t));
    const size_t n = (size_t)(max_len_ - len_);
    if (!n) return;
    const __half big = __float2half(1e4f);
    const std::vector<__half> kp(n * D_, big), sp(n * lay_.NG, big);
    std::vector<int8_t> vp(n * D_);
    for (size_t i = 0; i < vp.size(); ++i) vp[i] = (int8_t)(i % 2 ? -127 : 127);
    for (int li = 0; li < L_; ++li)
        for (int h = 0; h < KVH_; ++h) {
            const size_t r = lay_.row(cur_slot_, h, len_);
            CK(cudaMemcpy(kc_[li] + r * D_, kp.data(), kp.size() * 2, cudaMemcpyHostToDevice));
            if (kv8v_) {
                CK(cudaMemcpy(vc8_[li] + r * D_, vp.data(), vp.size(), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(vs_[li] + r * lay_.NG, sp.data(), sp.size() * 2, cudaMemcpyHostToDevice));
            } else {
                CK(cudaMemcpy(vc_[li] + r * D_, kp.data(), kp.size() * 2, cudaMemcpyHostToDevice));
            }
        }
    CK(cudaDeviceSynchronize());  // G399: small pageable uploads return once staged
}

void BptsEngine::capture_pre_rope(bool on) {
    capture_ = on;
    const size_t n = on ? (size_t)nslots_ * L_ * max_len_ * KVH_ * D_ : 0;
    pre_k_.assign(n, __float2half(0.f));
    pre_v_.assign(n, __float2half(0.f));
}

// kp_ / vp_ (the pre-RoPE K / V of S staged rows, before the writer) -> pre_k_ / pre_v_ at each row's (slot, pos)
void BptsEngine::capture_rows(int li, int S) {
    const size_t KO = (size_t)KVH_ * D_;
    std::vector<__half> k(S * KO), v(S * KO);
    CK(cudaStreamSynchronize(st_));
    CK(cudaMemcpy(k.data(), kp_, k.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(v.data(), vp_, v.size() * 2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < S; ++i) {
        const size_t o = (((size_t)hrows_[PREF + i] * L_ + li) * max_len_ + (size_t)hrows_[i]) * KO;
        std::copy(k.begin() + i * KO, k.begin() + (i + 1) * KO, pre_k_.begin() + o);
        std::copy(v.begin() + i * KO, v.begin() + (i + 1) * KO, pre_v_.begin() + o);
    }
}

// the bytes of rows (layer, slot, pos, head) as stored: K (fp16, D x 2 B), V (KV8V: int8 codes D B + scales; fp16
// mode: the fp16 V row in v8, no scales), and the captured pre-RoPE K / V (natural fp16; empty without capture)
std::vector<std::vector<BptsEngine::KvRow>> BptsEngine::kvdump(int layer, int slot, const std::vector<int>& pos) {
    if (layer < 0 || layer >= L_ || slot < 0 || slot >= nslots_) throw std::runtime_error("kvdump: bad layer or slot");
    for (cudaStream_t t : {st_, dst_, cst_}) CK(cudaStreamSynchronize(t));
    std::vector<std::vector<KvRow>> out;
    const size_t KO = (size_t)KVH_ * D_;
    for (int p : pos) {
        if (p < 0 || p >= max_len_) throw std::runtime_error("kvdump: position outside the cache");
        std::vector<KvRow> heads(KVH_);
        for (int h = 0; h < KVH_; ++h) {
            KvRow& r = heads[h];
            const size_t row = lay_.row(slot, h, p);
            r.k.resize((size_t)D_ * 2);
            CK(cudaMemcpy(r.k.data(), kc_[layer] + row * D_, r.k.size(), cudaMemcpyDeviceToHost));
            if (kv8v_) {
                r.v8.resize(D_);
                r.vs.resize((size_t)lay_.NG * 2);
                CK(cudaMemcpy(r.v8.data(), vc8_[layer] + row * D_, r.v8.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(r.vs.data(), vs_[layer] + row * lay_.NG, r.vs.size(), cudaMemcpyDeviceToHost));
            } else {
                r.v8.resize((size_t)D_ * 2);
                CK(cudaMemcpy(r.v8.data(), vc_[layer] + row * D_, r.v8.size(), cudaMemcpyDeviceToHost));
            }
            if (capture_) {
                const size_t o = (((size_t)slot * L_ + layer) * max_len_ + p) * KO + (size_t)h * D_;
                r.k_pre.assign((const uint8_t*)(pre_k_.data() + o), (const uint8_t*)(pre_k_.data() + o + D_));
                r.v_pre.assign((const uint8_t*)(pre_v_.data() + o), (const uint8_t*)(pre_v_.data() + o + D_));
            }
        }
        out.push_back(std::move(heads));
    }
    return out;
}

}  // namespace carthage
