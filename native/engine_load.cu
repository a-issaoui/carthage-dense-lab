// .cbin loader, placement, allocation (MOD1 pure-move split of native/engine.cu, 2026-10-12)
#include "cpu_check.h"
#include "dt1_parts.h"
#include "dt1_rule.h"
#include "cbin_header.h"
#include "engine_internal.h"
#include "expert_fit.h"
#include "../kernels/carthage_carveout.cuh"

#include <cuda.h>  // the driver API: cuModuleGetLoadingMode

#include <gnu/libc-version.h>
#include <cfloat>
#include <filesystem>
#include <mutex>

int argmax_parts();  // native/ops.cu
namespace carthage {

// N5 G621 b: cudaMalloc's allocation granularity on this device, measured on the path the slab takes, once per process
// and device. Method: the device memory (cudaMemGetInfo deltas) a cudaMalloc of P + 1 bytes takes beyond one of P bytes,
// P a power of two from 64 MiB: a region rounded up to granules g <= P costs P and P + g; while both cost the same the
// granule is above P and P doubles. Two equal readings in a row are required (the context's first allocation, or
// another process allocating between the readings, would change one). The X5 allocation probe measured 2 MiB on the
// GTX 1650 (research/x5/results/alloc_probe_2026-11-02.txt); tests/test_expert_fit.py holds the two equal on this GPU.
static long long measured_alloc_granularity() {
    static std::mutex mu;
    static std::map<int, long long> seen;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    const std::lock_guard<std::mutex> lock(mu);
    if (const auto it = seen.find(dev); it != seen.end()) return it->second;
    const auto cost = [](size_t s) {
        size_t f0 = 0, f1 = 0, t = 0;
        void* p = nullptr;
        CK(cudaDeviceSynchronize());
        CK(cudaMemGetInfo(&f0, &t));
        CK(cudaMalloc(&p, s));
        CK(cudaMemGetInfo(&f1, &t));
        CK(cudaFree(p));
        return (long long)f0 - (long long)f1;
    };
    size_t f = 0, t = 0;
    CK(cudaMemGetInfo(&f, &t));
    long long prev = -1;
    int readings = 0;
    for (size_t P = (size_t)64 << 20; 2 * P + 1 <= f && readings < 8; ++readings) {
        const long long g = cost(P + 1) - cost(P);
        if (g == 0) {  // both in one granule above P
            P *= 2;
            prev = -1;
            continue;
        }
        if (g > 0 && !(g & (g - 1)) && g <= (long long)P && g == prev) return seen[dev] = g;
        prev = g;
    }
    throw std::runtime_error("cudaMalloc granularity: no two equal readings in " + std::to_string(readings) +
                             " (the device memory changed under the measurement, or less than twice the probe is free)");
}

// One layer's host block of CPU experts: 2 MB-aligned, transparent huge pages (the AVX2 kernel streams ~GBs: 4 KB
// pages cost ~25% of CPU-expert time in TLB misses), then page-locked in place with cudaHostRegister so prompts and
// the cache's uploads DMA it directly. Owned by cpu_pinned_.
uint8_t* Engine::expert_block(size_t want) {
    const size_t bytes = (want + (2u << 20) - 1) / (2u << 20) * (2u << 20);
    void* mem = nullptr;
    if (posix_memalign(&mem, 2u << 20, bytes)) throw std::runtime_error("out of host memory for experts");
    madvise(mem, bytes, MADV_HUGEPAGE);
    memset(mem, 0, bytes);  // fault the pages in now (as huge pages where possible)
    if (const cudaError_t re = cudaHostRegister(mem, bytes, cudaHostRegisterDefault); re != cudaSuccess) {
        free(mem);  // round-2 C5: GBs of host RAM leaked per failed load before
        throw std::runtime_error(std::string("cudaHostRegister (expert block): ") + cudaGetErrorString(re));
    }
    cpu_pinned_.push_back(mem);
    cpu_pinned_bytes_ += bytes;
    return (uint8_t*)mem;
}

static std::atomic<long> snap_live_blocks{0};  // N35 stage 6 P2: grid snapshot staging blocks allocated, not freed
long Engine::live_snapshot_blocks() { return snap_live_blocks.load(); }

Engine::Engine(const std::string& path, int n_slots, int max_len, int max_rows, int device, double expert_gpu_mb)
    : n_slots_(n_slots), max_len_(max_len), max_rows_(max_rows), lens_(n_slots, 0), gen_(n_slots, 0),
      kv_epoch_(n_slots, 0), cold_(n_slots, 0), tok_(n_slots) {
    // NaN / inf / a huge budget would reach a double -> long long cast (undefined) in the expert placement below
    if (!(expert_gpu_mb <= 1e12)) throw std::runtime_error("expert_gpu_mb must be <= 1e12 (< 0: auto)");  // NaN too
    const bool expert_auto = expert_gpu_mb < 0.0;  // N5 G360
    if (expert_auto) expert_gpu_mb = 0.0;
    // ---- file: magic | u64 header_len | JSON | pad 256 | blobs
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat sb;
    if (fstat(fd, &sb) != 0) { close(fd); throw std::runtime_error("cannot stat " + path); }  // round-2 C11
    const size_t fsize = sb.st_size;
    void* map = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) throw std::runtime_error("mmap failed");
    // a failure anywhere below releases what was already mapped / allocated (the destructor never runs then)
    struct MapGuard { void* p; size_t n; ~MapGuard() { if (p) munmap(p, n); } } map_guard{map, fsize};
    struct Cleanup { Engine* e; bool armed; ~Cleanup() { if (armed) e->release(); } } cleanup{this, false};
    const char* base = (const char*)map;
    // the header is read and refused on the CPU, before a device is selected (native/cbin_header.h, N35 P4)
    // N35 P6: qwen3_5_moe stays refused (by its `requires`) until every package of the native decode has landed.
    // CARTHAGE_Q35_LAYOUT=1 (tests/test_q35_*.py, test_native_q35_tiny.py) reads the header against the family's
    // full feature list and loads what has landed: the per-layer K / V and recurrent state, rollback and kv_digest
    // (P6), the gated attention (P7), the Gated DeltaNet mixer (P8), the experts and their cache (P9), and the
    // whole pass in forward() (P11). Still refused by name: a rollback to a partial length (Engine::rollback: the
    // recurrent state goes back to 0 only), so prefix reuse and the warm-up that rolls back (P10).
    const bool q35_layout = env_flag("CARTHAGE_Q35_LAYOUT", false);
    const cbin::Header cb = cbin::read_header(base, fsize, fsize,
                                              q35_layout ? &cbin::q35_features() : &cbin::engine_features());
    const cj::Value& h = cb.h;
    const size_t blob_off = cb.blob_off;
    blob_bytes_ = cb.blob_bytes;
    const cj::Value& c = h["config"];
    cfg_.model_type = c["model_type"].s();
    cfg_.hidden = c["hidden"].i32(); cfg_.heads = c["heads"].i32(); cfg_.kv_heads = c["kv_heads"].i32();
    cfg_.head_dim = c["head_dim"].i32(); cfg_.intermediate = c["intermediate"].i32(); cfg_.layers = c["layers"].i32();
    cfg_.vocab = c["vocab"].i32(); cfg_.eps = (float)c["eps"].d(); cfg_.tied = c["tied_embeddings"].tf();
    if (n_slots_ < 1 || max_len_ < 1 || max_rows_ < 1 || cfg_.hidden < 64 || cfg_.hidden % 64 ||
        cfg_.heads < 1 || cfg_.kv_heads < 1 || cfg_.head_dim < 1 || cfg_.intermediate < 64 ||
        cfg_.intermediate % 64 || cfg_.layers < 1 || cfg_.vocab < 1 || !std::isfinite(cfg_.eps) || cfg_.eps <= 0.f)
        throw std::runtime_error("invalid engine or dense-model dimensions");
    if (cfg_.heads % cfg_.kv_heads || (long long)cfg_.heads * cfg_.head_dim > INT_MAX ||
        (long long)cfg_.kv_heads * cfg_.head_dim > INT_MAX)
        throw std::runtime_error("invalid attention dimensions");
    for (auto& e : c["eos_token_ids"].arr) cfg_.eos.push_back(e.i32());
    q35_ = cfg_.model_type == "qwen3_5_moe";
    if (q35_layout != q35_)
        throw std::runtime_error(q35_ ? "qwen3_5_moe: the native decode is not implemented"
                                      : "CARTHAGE_Q35_LAYOUT=1 loads a qwen3_5_moe file only, not " + cfg_.model_type);
    // the family's tensor set, shapes and expert slots, checked whole on the CPU (cbin_header.h check_q35)
    const cbin::Description q35_desc = q35_ ? cbin::describe(cb) : cbin::Description{};
    if (q35_) {
        cfg_.dn_key_heads = c["dn_key_heads"].i32(); cfg_.dn_value_heads = c["dn_value_heads"].i32();
        cfg_.dn_key_dim = c["dn_key_dim"].i32(); cfg_.dn_value_dim = c["dn_value_dim"].i32();
        cfg_.dn_conv = c["dn_conv"].i32(); cfg_.attn_gate = c["attn_gate"].tf();
    }
    static const char* kArchs[] = {"qwen2", "llama", "mistral", "qwen3", "gemma2", "gemma3_text", "phi3", "granite",
                                   "olmo2", "minicpm3", "deepseek_v2", "qwen2_moe", "qwen3_moe", "olmoe", "mixtral",
                                   "gpt_neox", "stablelm"};
    if (!q35_ && std::find_if(std::begin(kArchs), std::end(kArchs), [&](const char* a) { return cfg_.model_type == a; }) ==
                     std::end(kArchs))
        throw std::runtime_error("native runtime: unsupported architecture " + cfg_.model_type);
    // architecture options (absent in files written before they existed: Llama defaults)
    auto num = [&](const char* k, float dflt) {
        if (!c.has(k) || c[k].kind != cj::Value::Num) return dflt;
        const double v = c[k].d();  // finite and float-representable (nan / 1e300 would reach every logit)
        if (!(std::fabs(v) <= FLT_MAX)) throw std::runtime_error(std::string("config ") + k + ": not a finite float");
        return (float)v;
    };
    // integer options: exact and in int range (a double -> int cast of 1.5 truncates, of 1e10 is undefined)
    auto inum = [&](const char* k) { return c.has(k) && c[k].kind == cj::Value::Num ? c[k].i32() : 0; };
    auto flag = [&](const char* k) { return c.has(k) && c[k].kind == cj::Value::Bool && c[k].tf(); };
    cfg_.qk_norm = flag("qk_norm"); cfg_.qk_head_norm = flag("qk_head_norm"); cfg_.hadamard = flag("hadamard");
    cfg_.gelu = c.has("act") && c["act"].s() == "gelu_tanh";
    cfg_.embed_scale = num("embed_scale", 1.f); cfg_.residual_scale = num("residual_scale", 1.f);
    cfg_.attn_scale = num("attn_scale", 0.f); cfg_.logits_div = num("logits_div", 1.f);
    cfg_.attn_softcap = num("attn_softcap", 0.f); cfg_.final_softcap = num("final_softcap", 0.f);
    if (!(cfg_.logits_div > 0.f) || cfg_.attn_scale < 0.f || cfg_.attn_softcap < 0.f || cfg_.final_softcap < 0.f)
        throw std::runtime_error("config: logits_div must be > 0, attn_scale / softcaps >= 0");  // logits_div 0: inf logits
    if (c.has("windows")) for (auto& w : c["windows"].arr) cfg_.windows.push_back(w.i32());
    if (!cfg_.windows.empty() && (int)cfg_.windows.size() != cfg_.layers)
        throw std::runtime_error("windows: one entry per layer required");
    cfg_.kv_lora_rank = inum("kv_lora_rank"); cfg_.q_lora_rank = inum("q_lora_rank");
    cfg_.qk_nope = inum("qk_nope"); cfg_.qk_rope = inum("qk_rope");
    cfg_.v_head_dim = inum("v_head_dim"); cfg_.rope_interleave = flag("rope_interleave");
    // GPT-NeoX options: exactly its combination, and nowhere else (a file claiming them for another family is refused)
    {
        const std::string nk = c.has("norm_kind") ? c["norm_kind"].s() : "rms";
        const bool gated = !c.has("mlp_gated") || flag("mlp_gated");
        const std::string lay = c.has("norm_layout") ? c["norm_layout"].s() : "pre";
        cfg_.neox = cfg_.model_type == "gpt_neox" || cfg_.model_type == "stablelm";
        cfg_.rotary_dim = inum("rotary_dim");
        if (cfg_.neox) {
            const std::string act = c.has("act") ? c["act"].s() : "";
            const bool neox_ok = cfg_.model_type == "gpt_neox" && !gated && act == "gelu" && (lay == "parallel" || lay == "pre");
            const bool stablelm_ok = cfg_.model_type == "stablelm" && gated && act == "silu" && lay == "pre";
            if (nk != "layer" || !(neox_ok || stablelm_ok))
                throw std::runtime_error(cfg_.model_type + ": unsupported option combination (gpt_neox: plain GELU MLP, "
                                         "parallel / pre; stablelm: gated SiLU MLP, pre)");
            cfg_.parallel = lay == "parallel";
            cfg_.ln_gated = gated;
            if (cfg_.model_type == "gpt_neox" && cfg_.kv_heads != cfg_.heads)
                throw std::runtime_error("gpt_neox: multi-head attention only (kv_heads == heads)");
            if (cfg_.rotary_dim < 0 || cfg_.rotary_dim % 2 || cfg_.rotary_dim > cfg_.head_dim)
                throw std::runtime_error("gpt_neox: rotary_dim must be even and at most head_dim");
        } else if (nk != "rms" || !gated || (cfg_.rotary_dim != 0 && !q35_) || lay == "parallel") {
            throw std::runtime_error(cfg_.model_type + ": LayerNorm / plain MLP / partial rotary / parallel layout are "
                                     "implemented for gpt_neox only");
        }
    }
    // every per-row width the static plan multiplies by a row count fits an int, so no allocation size wraps size_t
    if (cfg_.kv_lora_rank < 0 || cfg_.q_lora_rank < 0 || cfg_.qk_nope < 0 || cfg_.qk_rope < 0 || cfg_.v_head_dim < 0 ||
        (long long)cfg_.heads * ((long long)cfg_.qk_nope + cfg_.qk_rope) > INT_MAX ||
        (long long)cfg_.heads * cfg_.v_head_dim > INT_MAX || (long long)cfg_.kv_lora_rank + cfg_.qk_rope > INT_MAX)
        throw std::runtime_error("invalid MLA / v_head_dim dimensions");
    if (c.has("moe") && c["moe"].kind == cj::Value::Obj) {
        const cj::Value& mo = c["moe"];
        cfg_.num_experts = c["num_experts"].i32(); cfg_.experts_per_tok = c["experts_per_tok"].i32();
        cfg_.norm_topk = flag("norm_topk_prob"); cfg_.routed_scale = num("routed_scale", 1.f);
        cfg_.slot_bytes = mo["slot_bytes"].i(); cfg_.moe_inter = mo["inter"].i32(); cfg_.moe_group = mo["group"].i32();
        // a zero-width expert would pass every layout check below and then divide by zero in the VRAM placement
        if (cfg_.num_experts < 1 || cfg_.experts_per_tok < 1 || cfg_.experts_per_tok > cfg_.num_experts ||
            cfg_.moe_inter < 64 || cfg_.slot_bytes <= 0)
            throw std::runtime_error("MoE config: need num_experts >= 1, 1 <= experts_per_tok <= num_experts, "
                                     "inter >= 64, slot_bytes > 0");
        // each MoE layer's E slots lie in the file, so num_experts * slot_bytes cannot overflow (it was a / 0 below)
        if (cfg_.slot_bytes > (long long)(fsize - blob_off) / cfg_.num_experts)
            throw std::runtime_error("MoE config: num_experts * slot_bytes exceeds the file");
        // F1 / F2 (cloud review): the CPU expert kernels take group % 64 == 0, group <= 256 - refuse anything else at
        // load, before any HG1 wait can be queued (it used to throw inside hg1_flush and hang the GPU)
        if (cfg_.moe_group <= 0 || cfg_.moe_group % 64 || cfg_.moe_group > 256 || cfg_.hidden % cfg_.moe_group ||
            cfg_.moe_inter % cfg_.moe_group)
            throw std::runtime_error("MoE expert group " + std::to_string(cfg_.moe_group) + " unsupported (need % 64, <= 256, dividing hidden / inter)");
        // the layout checks below use W4 part sizes: refuse other expert formats first, with the real reason
        cbin::check_expert_bits(mo);
        if (mo["offs"].arr.size() != 9) throw std::runtime_error("MoE expert slot layout: 9 part offsets required");
        for (int i = 0; i < 9; ++i) cfg_.slot_offs[i] = mo["offs"].arr[i].i();
        // F2: every W4 part of an expert slot (gate / up [H -> I], down [I -> H]: qweight, scales, offsets) lies in it
        long long part_sz[9];
        for (int p3 = 0; p3 < 3; ++p3) {
            const long long K = p3 < 2 ? cfg_.hidden : cfg_.moe_inter, N = p3 < 2 ? cfg_.moe_inter : cfg_.hidden;
            const long long sz[3] = {K * N / 2, K / cfg_.moe_group * N * 2, K / cfg_.moe_group * N * 2};
            for (int f = 0; f < 3; ++f) {
                part_sz[3 * p3 + f] = sz[f];
                const long long o = cfg_.slot_offs[3 * p3 + f];  // no o + sz: a huge offset must not overflow (Codex 8b #1)
                if (o < 0 || sz[f] > cfg_.slot_bytes || o > cfg_.slot_bytes - sz[f])
                    throw std::runtime_error("MoE expert slot layout: part " + std::to_string(3 * p3 + f) + " outside the slot");
            }
        }
        for (int a = 0; a < 9; ++a)  // and no two parts overlap (Codex 8b #2)
            for (int b = a + 1; b < 9; ++b)
                if (cfg_.slot_offs[a] < cfg_.slot_offs[b] + part_sz[b] && cfg_.slot_offs[b] < cfg_.slot_offs[a] + part_sz[a])
                    throw std::runtime_error("MoE expert slot layout: parts " + std::to_string(a) + " and " + std::to_string(b) + " overlap");
    }
    const bool mla = cfg_.kv_lora_rank > 0;
    if (!mla) {  // the attention kernels and the KV1 permutation support exactly these head sizes: refuse at load,
                 // not at the first forward after the KV cache was allocated
        static const int kHeadDims[] = {32, 64, 96, 128, 160, 192, 256};
        if (std::find(std::begin(kHeadDims), std::end(kHeadDims), cfg_.head_dim) == std::end(kHeadDims))
            throw std::runtime_error("unsupported head_dim " + std::to_string(cfg_.head_dim));
    }
    // ---- weights -> one device arena
    const cj::Value& T = h["tensors"];
    cbin::check_tensors(h, cb.blob_bytes);  // every tensor inside the blob, dtype x shape = nbytes, none overlapping
    // N5 P5 (f32_norms): the file's weight rows - RMSNorm gains, router and gate rows, RoPE tables - are fp32, all of
    // them, exactly when the header requires the feature (cbin::check_features refuses a file that mixes the two).
    // The fp32 rows run the kernels' fp32 instantiations (dispatch.json norm.f32_gain, route.f32_rows, gate.f32_row,
    // rope.f32_tables); the fused norm + quantiser kernels, the fused RoPE writers and the INT8 caches' writer read
    // fp16 rows only, so they are off or refused for such a file (a property of the file: the same file gives the same
    // kernels on every run). Every refusal here reads the header and the knobs only: no device yet.
    f32w_ = cbin::requires_lists(h, "f32_norms");
    if (f32w_) {
        if (mla || cfg_.neox)
            throw std::runtime_error(cfg_.model_type + ": f32 weight rows (f32_norms) are not implemented for MLA / GPT-NeoX");
        for (auto& [n, t] : T.obj)
            for (const char* s : {".attn_out_norm", ".mlp_out_norm"}) {
                const size_t l = strlen(s);
                if (n.size() > l && n.compare(n.size() - l, l, s) == 0)
                    throw std::runtime_error(n + ": f32 output norms (f32_norms) are not implemented");
            }
        const long long rows = T.has("rope_cos") ? T["rope_cos"]["shape"][0].i() : 0;
        if (max_len_ > rows || T.has("rope_cos_local") || T.has("rope_sin_local"))  // no sidecar, no second table
            throw std::runtime_error("f32 RoPE tables (f32_norms): max_len " + std::to_string(max_len_) + " exceeds the " +
                                     std::to_string(rows) + " stored rows, or a second (local) table: not implemented");
        if (kv8_ || kv8_sim_ || kv8v_mode_ == 1)  // launch_rope_kv8 reads fp16 gains and tables (auto keeps FP16, below)
            throw std::runtime_error("f32 weight rows (f32_norms): the INT8 KV caches are not implemented");
        fuse_nq_ = f2c_ = trw1_ = false;
    }
    const size_t fw = f32w_ ? 4 : 2;            // bytes per value of a weight row
    const char* fdt = f32w_ ? "f32" : "f16";
    // device arena: every tensor except MoE experts (those go to the expert buffer or to the CPU, below)
    auto is_experts = [](const std::string& n) { return n.size() > 8 && n.compare(n.size() - 8, 8, ".experts") == 0; };
    // E2 (exact): MoE models keep the untied embedding table in host RAM by default - the freed VRAM holds more
    // experts (DeepSeek-V2-Lite: 204 MB -> 8th GPU expert layer, +3.4% decode, bit-exact); CARTHAGE_EMBED_HOST=0/1
    {
        const bool eh = env_flag("CARTHAGE_EMBED_HOST", cfg_.num_experts > 0);  // validated for tied models too
        embed_host_ = !cfg_.tied && eh;
    }
    (void)carthage_cs2_on();  // N5 B6: CARTHAGE_CACHECFG is refused at load, even when no CS2 kernel is on this chain
    auto on_host = [&](const std::string& n) { return embed_host_ && (n == "embed.qweight" || n == "embed.scales"); };
    // f32 RoPE tables hold the model's native length: only the first max_len rows go to the device (P5)
    auto dev_bytes = [&](const std::string& n, const cj::Value& t) {
        const size_t bytes = (size_t)t["nbytes"].i(), rows = (size_t)t["shape"][0].i();
        const bool cut = f32w_ && (n == "rope_cos" || n == "rope_sin") && rows > (size_t)max_len_;
        return cut ? bytes / rows * (size_t)max_len_ : bytes;
    };
    std::map<std::string, size_t> dev_off;
    size_t arena_bytes = 0;
    for (auto& [n, t] : T.obj)
        if (!is_experts(n) && !on_host(n)) {
            const size_t bytes = dev_bytes(n, t);
            if (bytes > std::numeric_limits<size_t>::max() - 255)
                throw std::runtime_error("tensor " + n + " is too large to align");
            const size_t aligned = (bytes + 255) / 256 * 256;
            if (aligned > std::numeric_limits<size_t>::max() - arena_bytes)
                throw std::runtime_error("device tensor arena size overflow");
            dev_off[n] = arena_bytes;
            arena_bytes += aligned;
        }
    blob_bytes_ = arena_bytes;
    CK(cudaSetDevice(device));  // the first device call: every refusal above needs no GPU
    if (q35_) {
        // N5 G539: under the driver's lazy module loading a kernel's first launch waits for an idle device, and behind
        // a pending wait_flag (HG1: only this thread releases it) it never returns [measured, research/n5/results/
        // n35/p11]. The mode is fixed when the process initialises CUDA: the launchers ask for EAGER (eager_modules,
        // engine.h); a process that exported LAZY, or initialised CUDA before it could be asked, is refused here.
        CUmoduleLoadingMode mode = CU_MODULE_EAGER_LOADING;
        if (const CUresult r = cuModuleGetLoadingMode(&mode); r != CUDA_SUCCESS)
            throw std::runtime_error(cfg_.model_type + ": cuModuleGetLoadingMode failed (" + std::to_string((int)r) + ")");
        if (mode == CU_MODULE_LAZY_LOADING)
            throw std::runtime_error(cfg_.model_type + ": this process loads its CUDA kernel modules lazily "
                                     "(CUDA_MODULE_LOADING=LAZY, or unset when CUDA was initialised), and a kernel's "
                                     "first launch would then wait forever behind a pending expert job: start the "
                                     "process with CUDA_MODULE_LOADING=EAGER");
    }
    cleanup.armed = true;
    CK(cudaMalloc(&arena_, std::max<size_t>(arena_bytes, 256)));
    for (auto& [n, off] : dev_off)
        CK(cudaMemcpy((char*)arena_ + off, base + blob_off + T[n]["offset"].i(), dev_bytes(n, T[n]), cudaMemcpyHostToDevice));
    auto ptr = [&](const std::string& n) -> const void* {
        auto it = dev_off.find(n);
        return it == dev_off.end() ? nullptr : (const char*)arena_ + it->second;
    };
    auto host_ptr = [&](const std::string& n) -> const uint8_t* {
        return T.has(n) ? (const uint8_t*)(base + blob_off + T[n]["offset"].i()) : nullptr;
    };
    auto lin = [&](const std::string& n) {
        if (!h["linears"].has(n)) return Linear{};
        // EC5 / 5.2d: the bit width selects the kernel, so an unsupported one is refused. Widths, presence and every
        // tensor's size / dtype: cbin::linear_meta (the same checks without a device)
        const cbin::LinearMeta m = cbin::linear_meta(h, n);
        Linear L;
        L.bits = m.bits; L.group = m.group; L.n = m.n; L.k = m.k;
        L.qw = (const uint32_t*)ptr(n + ".qweight");
        L.qh = (const uint32_t*)ptr(n + ".qhigh");
        L.scales = (const __half*)ptr(n + ".scales");
        L.offsets = (const __half*)ptr(n + ".offsets");
        L.bias = (const __half*)ptr(n + ".bias");
        if (L.bits == 8 && L.n % 4)  // N5 B1: correct, but multi-row passes take the generic qgemm_kernel (~1.9x slower)
            fprintf(stderr, "carthage: %s: N %% 4 != 0, multi-row passes use the generic GEMM (~1.9x slower)\n", n.c_str());
        return L;
    };
    lm_head_ = lin("lm_head");
    embed_ = cfg_.tied ? lm_head_ : lin("embed");
    if (embed_.bits != 8 && !(embed_.qh && !embed_host_))
        throw std::runtime_error("embedding lookup needs a W8 table (or a device-resident W5 / W6 one)");
    if (embed_host_) {  // host copies of the table (the mapping is released below)
        const uint8_t* q = host_ptr("embed.qweight");
        const uint8_t* s = host_ptr("embed.scales");
        emb_qw_host_.assign((const int32_t*)q, (const int32_t*)q + (size_t)embed_.k / 4 * embed_.n);
        emb_sc_host_.assign((const uint16_t*)s, (const uint16_t*)s + (size_t)embed_.k / embed_.group * embed_.n);
    }
    final_norm_ = (const __half*)ptr("final_norm");
    final_norm_b_ = (const __half*)ptr("final_norm_b");
    rope_cos_ = (const __half*)ptr("rope_cos");
    rope_sin_ = (const __half*)ptr("rope_sin");
    rope_len_ = T["rope_cos"]["shape"][0].i32();
    rope_cos_l_ = (const __half*)ptr("rope_cos_local");
    rope_sin_l_ = (const __half*)ptr("rope_sin_local");
    // N1: beyond the stored rows a sidecar is needed (loaded after the checks below). N5 G400: without the variable,
    // the candidates are MODEL.rope*.bin next to the cbin (the path as given: a link is not resolved), in name order,
    // through the same checks as a named file.
    const char* rope_env = std::getenv("CARTHAGE_ROPE_TABLE");
    const bool rope_named = rope_env != nullptr;
    std::vector<std::string> rope_paths;
    if (max_len_ > rope_len_ && !rope_named) {
        namespace fs = std::filesystem;
        const fs::path cbin(path);
        const std::string stem = cbin.stem().string() + ".rope";
        std::error_code ec;
        for (const auto& de : fs::directory_iterator(cbin.has_parent_path() ? cbin.parent_path() : fs::path("."), ec)) {
            const std::string name = de.path().filename().string();
            if (name.size() >= stem.size() + 4 && !name.compare(0, stem.size(), stem) &&
                !name.compare(name.size() - 4, 4, ".bin"))
                rope_paths.push_back(de.path().string());
        }
        std::sort(rope_paths.begin(), rope_paths.end());
        if (rope_paths.empty())
            throw std::runtime_error("max_len exceeds the stored RoPE table (a longer one: tools/rope_extend.py, "
                                     "CARTHAGE_ROPE_TABLE or MODEL.rope*.bin next to the model)");
    }
    for (int i = 0; i < cfg_.layers; ++i) {
        const std::string p = "layers." + std::to_string(i);
        LayerW L;
        L.in_norm = (const __half*)ptr(p + ".in_norm");
        L.post_norm = (const __half*)ptr(p + ".post_norm");
        L.in_norm_b = (const __half*)ptr(p + ".in_norm_b");
        L.post_norm_b = (const __half*)ptr(p + ".post_norm_b");
        L.attn_out_norm = (const __half*)ptr(p + ".attn_out_norm");
        L.mlp_out_norm = (const __half*)ptr(p + ".mlp_out_norm");
        L.q_norm = (const __half*)ptr(p + ".q_norm");
        L.k_norm = (const __half*)ptr(p + ".k_norm");
        if (mla) {
            if (cfg_.q_lora_rank) { L.q_a = lin(p + ".q_a"); L.q_b = lin(p + ".q_b"); }
            else L.q = lin(p + ".q");
            L.kv_a = lin(p + ".kv_a");
            L.q_a_norm = (const __half*)ptr(p + ".q_a_norm");
            L.kv_a_norm = (const __half*)ptr(p + ".kv_a_norm");
            L.w_uk = (const __half*)ptr(p + ".w_uk");
            L.w_uv = (const __half*)ptr(p + ".w_uv");
        } else {
            L.q = lin(p + ".q"); L.k = lin(p + ".k"); L.v = lin(p + ".v");
        }
        L.o = lin(p + ".o");
        L.q_gate = lin(p + ".q_gate");  // qwen3_5_moe attention layers only
        L.gate = lin(p + ".gate"); L.up = lin(p + ".up"); L.down = lin(p + ".down");  // absent in MoE layers
        L.router = (const __half*)ptr(p + ".router");
        L.sh_gate = lin(p + ".sh_gate"); L.sh_up = lin(p + ".sh_up"); L.sh_down = lin(p + ".sh_down");
        L.sh_router = (const __half*)ptr(p + ".sh_router");
        if (q35_ && q35_desc.layer_types[i] == "deltanet") {  // N35 P8: the mixer's tensors (set checked by describe)
            L.mixer = Mixer::DeltaNet;
            L.dn_qkv = lin(p + ".dn_qkv"); L.dn_z = lin(p + ".dn_z"); L.dn_out = lin(p + ".dn_out");
            L.dn_a = (const float*)ptr(p + ".dn_a"); L.dn_b = (const float*)ptr(p + ".dn_b");
            L.dn_A_log = (const float*)ptr(p + ".dn_A_log"); L.dn_dt_bias = (const float*)ptr(p + ".dn_dt_bias");
            L.dn_conv = (const float*)ptr(p + ".dn_conv"); L.dn_norm = (const float*)ptr(p + ".dn_norm");
            const int zw = cfg_.dn_value_heads * cfg_.dn_value_dim, qkv = 2 * cfg_.dn_key_heads * cfg_.dn_key_dim + zw;
            // the projections against the scratch planned from the config widths (dn_pre_, dn_z_, dn_o_, y_); the
            // quantiser takes whole 64-wide chunks of the gated norm's output
            if (L.dn_qkv.n != qkv || L.dn_qkv.k != cfg_.hidden || L.dn_z.n != zw || L.dn_z.k != cfg_.hidden ||
                L.dn_out.n != cfg_.hidden || L.dn_out.k != zw || zw % 64 != 0 || !L.dn_a || !L.dn_b || !L.dn_A_log ||
                !L.dn_dt_bias || !L.dn_conv || !L.dn_norm)
                throw std::runtime_error("qwen3_5_moe: " + p + ": the Gated DeltaNet tensors do not match the config "
                                         "(qkv, z, out widths; value heads x value dim a multiple of 64)");
            // the kernels' own limits on this device, before any launch: a refusal after the conv has advanced a
            // slot's window would leave it ahead of the state and the length
            if (const char* why = dn_refusal(cfg_.dn_key_heads, cfg_.dn_key_dim, cfg_.dn_value_heads, cfg_.dn_value_dim,
                                             cfg_.dn_conv))
                throw std::runtime_error("qwen3_5_moe: Gated DeltaNet (key " + std::to_string(cfg_.dn_key_heads) + " x " +
                                         std::to_string(cfg_.dn_key_dim) + ", value " +
                                         std::to_string(cfg_.dn_value_heads) + " x " +
                                         std::to_string(cfg_.dn_value_dim) + ", conv " + std::to_string(cfg_.dn_conv) +
                                         "): " + why);
        }
        if (q35_) {  // what forward's qwen3_5_moe branch reads, refused here: a throw between two layers of a pass
                     // leaves the earlier layers' state ahead of the slot's length (forward's Torn)
            if (!L.router || !L.post_norm)
                throw std::runtime_error("qwen3_5_moe: layer " + std::to_string(i) +
                                         ": a layer without a post norm and an expert block is not implemented");
            if (L.mixer != Mixer::DeltaNet && (!cfg_.attn_gate || !f32w_ || !L.q_gate.qw || !L.q_norm || !L.k_norm))
                throw std::runtime_error("qwen3_5_moe: layer " + std::to_string(i) +
                                         ": gated attention needs attn_gate, f32_norms, q_gate and the head norms");
            // the config's window and soft-cap reach the attention launchers as in the dense layer; a window's own
            // rotary tables (rope_cos_l_) are not read by the gated attention's writer
            if (L.mixer != Mixer::DeltaNet && !cfg_.windows.empty() && cfg_.windows[i] && rope_cos_l_)
                throw std::runtime_error("qwen3_5_moe: layer " + std::to_string(i) +
                                         ": gated attention has no local rotary tables for a sliding window");
        }
        layers_.push_back(L);
    }
    // The byte-size checks in lin() make each individual packed tensor safe.  These semantic checks additionally
    // prove that model-declared matrix shapes fit the statically planned activation buffers.  Without them a damaged
    // header could make a valid-size qweight write beyond qp_/kp_/g_ even though its blob stayed inside the file.
    auto expect_linear = [](const Linear& L, const std::string& name, int n, int k) {
        if (L.n != n || L.k != k)
            throw std::runtime_error(name + ": shape " + std::to_string(L.n) + "x" + std::to_string(L.k) +
                                     ", expected " + std::to_string(n) + "x" + std::to_string(k));
    };
    auto expect_tensor = [&](const std::string& name, size_t bytes, const char* dtype) {
        if (!T.has(name) || (size_t)T[name]["nbytes"].i() != bytes || T[name]["dtype"].s() != dtype)
            throw std::runtime_error(name + ": missing or invalid size/dtype");
    };
    expect_linear(lm_head_, "lm_head", cfg_.vocab, cfg_.hidden);
    expect_linear(embed_, "embed", cfg_.vocab, cfg_.hidden);
    expect_tensor("final_norm", (size_t)cfg_.hidden * fw, fdt);
    // Standard GQA rotates the full attention head.  MLA rotates only qk_rope; MiniCPM3 in particular has
    // head_dim=96 but qk_rope=32, so validating every architecture against head_dim rejects a valid artifact.
    const int rope_dim = mla ? cfg_.qk_rope : ((cfg_.neox || q35_) && cfg_.rotary_dim) ? cfg_.rotary_dim : cfg_.head_dim;
    if (rope_dim < 2 || rope_dim % 2)
        throw std::runtime_error("invalid rotary dimension " + std::to_string(rope_dim));
    expect_tensor("rope_cos", (size_t)rope_len_ * rope_dim * fw, fdt);
    expect_tensor("rope_sin", (size_t)rope_len_ * rope_dim * fw, fdt);
    if (rope_cos_l_ || rope_sin_l_) {
        expect_tensor("rope_cos_local", (size_t)rope_len_ * cfg_.head_dim * 2, "f16");
        expect_tensor("rope_sin_local", (size_t)rope_len_ * cfg_.head_dim * 2, "f16");
    }
    if (max_len_ > rope_len_) {  // N1: the stored table extended by tools/rope_extend.py (the 7B engine's X5 L4 sidecar)
        // The tool computes every row with the engine's own formula, up to the model's native length only, and writes
        // the file only if it reproduces each stored row bit for bit; the stored rows are compared again here.
        if (mla || rope_cos_l_ || rope_sin_l_)
            throw std::runtime_error("CARTHAGE_ROPE_TABLE: not supported for MLA or a second (local) RoPE table");
        // N5 B4: a ':'-separated list, so a target and its draft model (another head_dim) share the variable; each engine
        // takes the first file that passes every check below. One file: exactly the single-file refusals.
        const size_t n0 = (size_t)rope_len_, d = (size_t)rope_dim;
        std::vector<__half> tc, ts;
        auto attempt = [&](const std::string& rp) -> std::string {  // "" = loaded into tc / ts, else the refusal
            FILE* f = std::fopen(rp.c_str(), "rb");
            if (!f) return "CARTHAGE_ROPE_TABLE: cannot open " + rp;
            char magic[8];
            uint64_t hd[3];
            const bool ok_head = std::fread(magic, 1, 8, f) == 8 && !std::memcmp(magic, "ROPEX001", 8) &&
                                 std::fread(hd, 8, 3, f) == 3;
            if (!ok_head || hd[0] < (uint64_t)max_len_ || hd[0] > (1u << 20) || hd[1] != d || hd[2] != n0) {
                std::fclose(f);
                return "CARTHAGE_ROPE_TABLE: not an extension of this model's table to max_len";
            }
            // only the max_len rows a position can index: device memory follows max_len, whichever sidecar is given
            tc.assign((size_t)max_len_ * d, __half());
            ts.assign((size_t)max_len_ * d, __half());
            const bool ok = std::fread(tc.data(), 2, tc.size(), f) == tc.size() &&
                            std::fseek(f, (long)((hd[0] - (uint64_t)max_len_) * d * 2), SEEK_CUR) == 0 &&
                            std::fread(ts.data(), 2, ts.size(), f) == ts.size();
            std::fclose(f);
            if (!ok) return "CARTHAGE_ROPE_TABLE: truncated";
            if (std::memcmp(tc.data(), host_ptr("rope_cos"), n0 * d * 2) || std::memcmp(ts.data(), host_ptr("rope_sin"), n0 * d * 2))
                return "CARTHAGE_ROPE_TABLE: its first rows differ from the model's table (refused)";
            return "";
        };
        std::vector<std::string>& paths = rope_paths;
        const std::string list = rope_named ? rope_env : "";
        for (size_t at = 0, end; rope_named && at <= list.size(); at = end + 1) {
            end = std::min(list.find(':', at), list.size());
            paths.push_back(list.substr(at, end - at));
        }
        std::string why;
        for (const auto& p : paths)
            if ((why = attempt(p)).empty()) {
                if (!rope_named) fprintf(stderr, "carthage: RoPE table extended to max_len %d by %s\n", max_len_, p.c_str());
                break;
            }
        if (!why.empty() && !rope_named)  // G400: none of the files found next to the model passes: the refusal above
            throw std::runtime_error("max_len exceeds the stored RoPE table (a longer one: tools/rope_extend.py, "
                                     "CARTHAGE_ROPE_TABLE or MODEL.rope*.bin next to the model; last tried: " + why + ")");
        if (!why.empty())
            throw std::runtime_error(paths.size() == 1 ? why : "CARTHAGE_ROPE_TABLE: no file of the list extends this "
                                                               "model's table to max_len (last: " + why + ")");
        CK(cudaMalloc((void**)&rope_ext_cos_, tc.size() * 2));
        CK(cudaMalloc((void**)&rope_ext_sin_, ts.size() * 2));
        CK(cudaMemcpy(rope_ext_cos_, tc.data(), tc.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(rope_ext_sin_, ts.data(), ts.size() * 2, cudaMemcpyHostToDevice));
        rope_cos_ = rope_ext_cos_;
        rope_sin_ = rope_ext_sin_;
    }
    // Shapes the static activation plan relies on beyond the dense q/k/v/o/MLP set: MoE shared experts and MLA.
    for (int i = 0; i < cfg_.layers; ++i) {
        const std::string p = "layers." + std::to_string(i);
        const LayerW& L = layers_[i];
        // a router marks an MoE layer, whose buffers exist only with an MoE config (a 0-byte router passed the size check)
        if (L.router && !cfg_.num_experts) throw std::runtime_error(p + ": router without an MoE config");
        if (L.sh_gate.n || L.sh_up.n || L.sh_down.n) {  // g_ / u_ / m_ are sized from sh_gate.n (or wider)
            if (!L.router) throw std::runtime_error(p + ": shared expert without a router");
            const int si = L.sh_gate.n;
            expect_linear(L.sh_gate, p + ".sh_gate", si, cfg_.hidden);
            expect_linear(L.sh_up, p + ".sh_up", si, cfg_.hidden);
            expect_linear(L.sh_down, p + ".sh_down", cfg_.hidden, si);
            if (L.sh_router) expect_tensor(p + ".sh_router", (size_t)cfg_.hidden * fw, fdt);
        }
        if (mla && L.router) expect_tensor(p + ".router", (size_t)cfg_.num_experts * cfg_.hidden * 2, "f16");
        if (mla && !L.router) {
            expect_linear(L.gate, p + ".gate", cfg_.intermediate, cfg_.hidden);
            expect_linear(L.up, p + ".up", cfg_.intermediate, cfg_.hidden);
            expect_linear(L.down, p + ".down", cfg_.hidden, cfg_.intermediate);
        }
    }
    if (mla) {
        const int R = cfg_.kv_lora_rank, DR = cfg_.qk_rope, DN = cfg_.qk_nope, DV = cfg_.v_head_dim, NH = cfg_.heads;
        if (DN < 1 || DV < 1 || cfg_.q_lora_rank < 0)
            throw std::runtime_error("MLA: invalid qk_nope / v_head_dim / q_lora_rank");
        for (int i = 0; i < cfg_.layers; ++i) {
            const std::string p = "layers." + std::to_string(i);
            const LayerW& L = layers_[i];
            if (cfg_.q_lora_rank) {
                expect_linear(L.q_a, p + ".q_a", cfg_.q_lora_rank, cfg_.hidden);
                expect_linear(L.q_b, p + ".q_b", NH * (DN + DR), cfg_.q_lora_rank);
                expect_tensor(p + ".q_a_norm", (size_t)cfg_.q_lora_rank * 2, "f16");
            } else {
                expect_linear(L.q, p + ".q", NH * (DN + DR), cfg_.hidden);
            }
            expect_linear(L.kv_a, p + ".kv_a", R + DR, cfg_.hidden);
            expect_linear(L.o, p + ".o", cfg_.hidden, NH * DV);
            expect_tensor(p + ".kv_a_norm", (size_t)R * 2, "f16");
            expect_tensor(p + ".w_uk", (size_t)NH * DN * R * 2, "f16");
            expect_tensor(p + ".w_uv", (size_t)NH * DV * R * 2, "f16");
        }
    }
    if (!mla && !q35_) {  // (qwen3_5_moe: no q / k / v / o on a DeltaNet layer; describe() checked its linears)
        const int qn = cfg_.heads * cfg_.head_dim, kvn_out = cfg_.kv_heads * cfg_.head_dim;
        for (int i = 0; i < cfg_.layers; ++i) {
            const std::string p = "layers." + std::to_string(i);
            const LayerW& L = layers_[i];
            expect_linear(L.q, p + ".q", qn, cfg_.hidden);
            expect_linear(L.k, p + ".k", kvn_out, cfg_.hidden);
            expect_linear(L.v, p + ".v", kvn_out, cfg_.hidden);
            expect_linear(L.o, p + ".o", cfg_.hidden, qn);
            if (!L.router) {
                if (!cfg_.neox || cfg_.ln_gated) expect_linear(L.gate, p + ".gate", cfg_.intermediate, cfg_.hidden);
                else if (L.gate.qw) throw std::runtime_error(p + ".gate: a plain (gpt_neox) MLP has no gate");
                expect_linear(L.up, p + ".up", cfg_.intermediate, cfg_.hidden);
                expect_linear(L.down, p + ".down", cfg_.hidden, cfg_.intermediate);
            }
            for (const char* suffix : {".in_norm", ".post_norm"})
                if (T.has(p + suffix)) expect_tensor(p + suffix, (size_t)cfg_.hidden * fw, fdt);
            for (const char* suffix : {".attn_out_norm", ".mlp_out_norm"})  // fp16 only (branch_out)
                if (T.has(p + suffix)) expect_tensor(p + suffix, (size_t)cfg_.hidden * 2, "f16");
            if (cfg_.neox)  // forward() reads every one of these: absent would be a null read
                for (const char* suffix : {".in_norm", ".in_norm_b", ".post_norm", ".post_norm_b"})
                    expect_tensor(p + suffix, (size_t)cfg_.hidden * 2, "f16");
            if ((cfg_.qk_norm || cfg_.qk_head_norm) && !(L.q_norm && L.k_norm))  // forward() would read a null weight
                throw std::runtime_error(p + ": qk_norm / qk_head_norm set but q_norm / k_norm missing");
            if (L.q_norm || L.k_norm) {
                const size_t qke = cfg_.qk_head_norm ? (size_t)cfg_.head_dim : (size_t)qn;
                const size_t kke = cfg_.qk_head_norm ? (size_t)cfg_.head_dim : (size_t)kvn_out;
                expect_tensor(p + ".q_norm", qke * fw, fdt);
                expect_tensor(p + ".k_norm", kke * fw, fdt);
            }
            if (L.router) expect_tensor(p + ".router", (size_t)cfg_.num_experts * cfg_.hidden * fw, fdt);
        }
    }
    // ---- MoE experts: the last layers that fit expert_gpu_mb keep all experts in VRAM (slot format, grouped kernels);
    // the others are converted to the CPU kernel's layout (runtime/moe.py _place_cpu does the same). A file that
    // stores that layout (N35 P9: the header's moe.layout "cpu") is copied into the host blocks as it is: no scan, no
    // conversion, and no whole GPU layer (its slots are not the grouped kernels' format; the cache serves the GPU)
    if (cfg_.num_experts) {
        const bool stored_cpu = q35_desc.moe_layout == "cpu";
        require_cpu_isa("MoE engine (CPU experts)");  // FOUND_ISSUES E1
        const int E = cfg_.num_experts, Hd = cfg_.hidden, Ie = cfg_.moe_inter, g = cfg_.moe_group;
        std::vector<int> moe;
        for (int i = 0; i < cfg_.layers; ++i) if (layers_[i].router) moe.push_back(i);
        const long long per_layer = (long long)E * cfg_.slot_bytes;
        // N5 G360: with the budget on auto NE1 is the default on the libm its GPU expf port is validated against
        // (ne1_setup's warning: a stable input); elsewhere auto keeps every expert on the CPU (the same bits)
        const bool ne1_libm = strcmp(gnu_get_libc_version(), "2.39") == 0;
        ne1_ = env_flag("CARTHAGE_NE1", expert_auto && ne1_libm);
        ne1_auto_ = expert_auto && ne1_;
        // N5 G621 b: the automatic fit (expert_fit) counts its allocations in cudaMalloc's granules, measured here once
        // per process and device (the probe takes and frees a few 64 MiB buffers); an explicit budget never probes.
        // TEST ONLY: CARTHAGE_TEST_ALLOC_GRAN replaces the measurement (a model whose whole cache is below one granule)
        if (ne1_auto_) {
            const char* tg = std::getenv("CARTHAGE_TEST_ALLOC_GRAN");
            if (tg) {
                char* end = nullptr;
                const long long tgv = std::strtoll(tg, &end, 10);
                if (!*tg || *end || tgv < 512 || tgv > (1LL << 30) || (tgv & (tgv - 1)))
                    throw std::runtime_error("CARTHAGE_TEST_ALLOC_GRAN: a power of two from 512 to 2^30 bytes");
                alloc_gran_ = tgv;
            } else {
                alloc_gran_ = measured_alloc_granularity();
            }
            fprintf(stderr, "carthage: cudaMalloc granularity %lld B (%s)\n", alloc_gran_,
                    tg ? "CARTHAGE_TEST_ALLOC_GRAN" : "measured");
        }
        if (expert_auto && !ne1_)
            fprintf(stderr, "carthage: expert budget auto -> every expert on the CPU (%s)\n",
                    ne1_libm ? "CARTHAGE_NE1=0" : "NE1 is validated against glibc 2.39 only");
        // NE1: no whole GPU layers - every layer keeps host experts; the VRAM budget becomes the NE1 cache (below)
        const int n_gpu = ne1_ ? 0 : (int)std::min<long long>(moe.size(), (long long)(expert_gpu_mb * 1048576.0) / per_layer);
        if (n_gpu && stored_cpu)
            throw std::runtime_error("experts stored in the CPU layout: whole expert layers on the GPU are not "
                                     "implemented (expert_gpu_mb needs CARTHAGE_NE1=1, the per-expert cache)");
        if (n_gpu) CK(cudaMalloc(&expert_buf_, (size_t)n_gpu * per_layer));
        const long long* o = cfg_.slot_offs;
        for (int li : moe) {  // F2: each layer's expert blob is exactly E slots
            const std::string en = "layers." + std::to_string(li) + ".experts";
            if (!T.has(en) || T[en]["nbytes"].i() != per_layer)
                throw std::runtime_error(en + ": missing, or size != num_experts * slot_bytes");
        }
        // symmetric quantization (every offset == -8 * scale, e.g. GPTQ sym): the CPU layout drops the offsets
        // (the kernel recomputes them exactly) - fewer bytes per decoded token, same bits
        moe_sym_ = stored_cpu ? q35_desc.moe_symmetric : std::getenv("CARTHAGE_MOE_STORE_OFFSETS") == nullptr;
        for (size_t j = 0; j < moe.size() && moe_sym_ && !stored_cpu; ++j) {
            const uint8_t* ex = host_ptr("layers." + std::to_string(moe[j]) + ".experts");
            for (int e = 0; ex && e < E && moe_sym_; ++e)
                for (int p3 = 0; p3 < 3 && moe_sym_; ++p3) {
                    const int64_t n = (int64_t)(p3 < 2 ? Hd / g : Ie / g) * (p3 < 2 ? Ie : Hd);
                    const uint8_t* sl = ex + (size_t)e * cfg_.slot_bytes;
                    moe_sym_ = cm_offsets_symmetric((const uint16_t*)(sl + o[3 * p3 + 1]),
                                                    (const uint16_t*)(sl + o[3 * p3 + 2]), n);
                }
        }
        if (stored_cpu) {  // the header's own offsets, checked against the layout below by cbin::describe
            expert_raw_bytes_ = q35_desc.raw_bytes;
            std::copy(std::begin(q35_desc.raw_off), std::end(q35_desc.raw_off), raw_off_);
        } else {  // CPU layout of one expert (fp16 scales / offsets, offsets absent when symmetric):
                  // [gate w | up w | down w | gate s | gate o | up s | up o | down s | down o]
            expert_raw_bytes_ = cbin::cpu_expert_layout((size_t)Hd, (size_t)Ie, (size_t)g, moe_sym_, raw_off_);
        }
        for (size_t j = 0; j < moe.size(); ++j) {
            LayerW& L = layers_[moe[j]];
            const uint8_t* ex = host_ptr("layers." + std::to_string(moe[j]) + ".experts");
            if (!ex) throw std::runtime_error("MoE layer without experts");
            if ((int)j >= (int)moe.size() - n_gpu) {
                L.gpu_slot0 = ((int)j - ((int)moe.size() - n_gpu)) * E;
                CK(cudaMemcpy(expert_buf_ + (size_t)L.gpu_slot0 * cfg_.slot_bytes, ex, per_layer, cudaMemcpyHostToDevice));
                continue;
            }
            uint8_t* blk = expert_block((size_t)E * expert_raw_bytes_);
            L.cpu_raw = blk;
            if (stored_cpu) memcpy(blk, ex, (size_t)per_layer);  // the E slots, as stored
            for (int e = 0; e < E; ++e) {
                const uint8_t* sl = ex + (size_t)e * cfg_.slot_bytes;
                uint8_t* raw = blk + (size_t)e * expert_raw_bytes_;
                std::array<W4Cpu, 3> P;
                for (int p3 = 0; p3 < 3; ++p3) {  // gate [H -> Ie], up [H -> Ie], down [Ie -> H]
                    const int64_t K = p3 < 2 ? Hd : Ie, N = p3 < 2 ? Ie : Hd;
                    uint8_t* w = raw + raw_off_[p3];
                    uint16_t* sc = (uint16_t*)(raw + raw_off_[3 + 2 * p3]);
                    uint16_t* of = moe_sym_ ? nullptr : (uint16_t*)(raw + raw_off_[4 + 2 * p3]);
                    if (!stored_cpu)
                        cm_to_cpu_layout((const int32_t*)(sl + o[3 * p3]), (const uint16_t*)(sl + o[3 * p3 + 1]),
                                         (const uint16_t*)(sl + o[3 * p3 + 2]), K, N, g, w, sc, of);
                    P[p3] = W4Cpu{w, sc, of, N, K, g};
                }
                L.cpu_experts.push_back(P);
            }
        }
    }
    munmap(map, fsize);
    map_guard.p = nullptr;
    // ---- KV cache + activations (static plan)
    // MLA: one latent cache per layer [NS, L, kv_lora_rank + qk_rope], no V cache
    const size_t kv_rows = (size_t)n_slots_ * max_len_;
    const size_t kv_w = mla ? (size_t)cfg_.kv_lora_rank + cfg_.qk_rope : (size_t)cfg_.kv_heads * cfg_.head_dim;
    if (kv_rows > std::numeric_limits<size_t>::max() / 2 / kv_w)  // the byte sizes below (<= 2 bytes per value)
        throw std::runtime_error("KV cache size overflows size_t");
    const size_t kvn = kv_rows * kv_w;
    if (kv8v_mode_ == 2) {  // auto: KV8V for long-context engines the INT8 cache supports; an explicit CARTHAGE_KV8=1 wins
        bool windows = false;
        for (int w : cfg_.windows) windows |= w > 0;
        // the KV8 refusal below, plus CARTHAGE_KV8_SIM (which needs the FP16 cache)
        const bool supported = !mla && !windows && kv1_ && !o19_ && !kv8_sim_ && !cfg_.neox && !f32w_ &&
                               (cfg_.head_dim == 64 || cfg_.head_dim == 128);
        // N5 G4: auto's measured win is the DT1 path (head_dim 128, a G DT1 instantiates); elsewhere the INT8 cache
        // falls to the per-position kernel (3.6x slower than DT1 at 4K for G 3 / 5), so auto keeps FP16 there
        const bool dt1_path = dt1_ && cfg_.head_dim == 128 &&
                              dt1_blocks_per_sm(cfg_.heads, cfg_.kv_heads, cfg_.hadamard, false, true) > 0;
        kv8v_ = !kv8_ && supported && dt1_path && max_len_ >= KV8V_AUTO_MIN_LEN;
        fprintf(stderr, "carthage: CARTHAGE_KV8V=auto -> %s cache (max_len %d, threshold %d%s)\n",
                kv8v_ ? "KV8V" : kv8_ ? "KV8" : "FP16", max_len_, KV8V_AUTO_MIN_LEN,
                !supported ? ", INT8 cache not supported by this model / configuration"
                           : !dt1_path ? ", no DT1 path for this head_dim / GQA ratio (the INT8 cache would be slower)" : "");
    }
    if (kv8v_) {
        if (kv8_) throw std::runtime_error("CARTHAGE_KV8=1 and CARTHAGE_KV8V=1 are exclusive");
        kv8_ = true;
    }
    if (cfg_.neox && (cfg_.hadamard || cfg_.intermediate < cfg_.hidden))  // neox_layer neither rotates nor has room
        throw std::runtime_error(cfg_.model_type + ": Hadamard-rotated weights / intermediate < hidden are not implemented");
    if (cfg_.neox) {  // the GPT-NeoX layer writes the FP16 cache only (rope_kv_partial); the final LayerNorm needs its shift
        if (kv8_ || kv8_sim_) throw std::runtime_error(cfg_.model_type + ": the INT8 KV caches are not implemented for this family");
        expect_tensor("final_norm_b", (size_t)cfg_.hidden * 2, "f16");
    }
    if (kv8_) {  // refuse what the INT8 cache does not cover, before allocating it
        bool windows = false;
        for (int w : cfg_.windows) windows |= w > 0;
        if (mla || windows || !kv1_ || o19_ || (cfg_.head_dim != 64 && cfg_.head_dim != 128))
            throw std::runtime_error("CARTHAGE_KV8=1 / CARTHAGE_KV8V=1 need dense attention without sliding windows, head_dim 64 / 128, "
                                     "the KV1 layout and CARTHAGE_O19 off");
    }
    if (kv8_sim_ && (kv8_ || mla || !kv1_ || (cfg_.head_dim != 64 && cfg_.head_dim != 128)))
        throw std::runtime_error("CARTHAGE_KV8_SIM needs the FP16 KV1 cache (CARTHAGE_KV8 off), no MLA, head_dim 64 / 128");
    const size_t k_elem = kv8_ && !kv8v_ ? 1 : 2, v_elem = kv8_ ? 1 : 2;  // bytes per cached value
    kc_bytes_ = kvn * k_elem; vc_bytes_ = mla ? 0 : kvn * v_elem;
    kv_cap_ = max_len_;
    {  // N5 G400: a window whose cache cannot fit is refused with what fits, not by cudaMalloc (the loop below's bytes)
        const size_t scales = kv8_ ? kvn / KV8_GROUP * 2 * (kv8v_ ? 1 : 2) : 0;
        for (int i = 0; i < cfg_.layers; ++i) kv_layers_ += has_kv(i);  // kv.attn_layers: no cache on a DeltaNet layer
        dn_layers_ = cfg_.layers - kv_layers_;
        if (dn_layers_) {
            pass_slots_.assign(n_slots_, 0);
            torn_.assign(n_slots_, 0);
        }
        if (dn_layers_) {  // S and the conv's window of one layer, every slot (fp32)
            const size_t qkv = 2 * (size_t)cfg_.dn_key_heads * cfg_.dn_key_dim + (size_t)cfg_.dn_value_heads * cfg_.dn_value_dim;
            dn_s_bytes_ = (size_t)n_slots_ * cfg_.dn_value_heads * cfg_.dn_key_dim * cfg_.dn_value_dim * 4;
            dn_win_bytes_ = (size_t)n_slots_ * qkv * (cfg_.dn_conv - 1) * 4;
        }
        const double need = (double)kv_layers_ * (double)(kc_bytes_ + vc_bytes_ + scales) +
                            (double)dn_layers_ * (double)(dn_s_bytes_ + dn_win_bytes_);
        size_t f, t;
        CK(cudaMemGetInfo(&f, &t));
        if (need > (double)f)  // the cache is linear in max_len; the activations come after it: an upper bound
            throw std::runtime_error("max_len " + std::to_string(max_len_) + ": the KV cache needs " +
                                     std::to_string((long long)(need / 1048576.0)) + " MiB and " +
                                     std::to_string((long long)(f >> 20)) + " MiB of device memory are free; at most " +
                                     std::to_string((long long)((double)max_len_ * (double)f / need)) + " positions fit");
    }
    for (int i = 0; i < cfg_.layers; ++i) {
        __half *k, *v = nullptr;
        if (!has_kv(i)) {  // (never with an INT8 cache: refused above, so ks_ / vs_ stay per layer too)
            kc_.push_back(nullptr); vc_.push_back(nullptr);
            continue;
        }
        CK(cudaMalloc(&k, kvn * k_elem)); CK(cudaMemset(k, 0, kvn * k_elem));
        if (!mla) { CK(cudaMalloc(&v, kvn * v_elem)); CK(cudaMemset(v, 0, kvn * v_elem)); }
        kc_.push_back(k); vc_.push_back(v);
        if (kv8_) {
            const size_t ns = kvn / KV8_GROUP;  // one scale per KV8_GROUP stored values of a (slot, kv head, position) row
            __half *a = nullptr, *b;
            if (!kv8v_) { CK(cudaMalloc(&a, ns * 2)); CK(cudaMemset(a, 0, ns * 2)); }
            CK(cudaMalloc(&b, ns * 2)); CK(cudaMemset(b, 0, ns * 2));
            ks_.push_back(a); vs_.push_back(b);
        }
    }
    dn_s_.assign(dn_layers_ ? cfg_.layers : 0, nullptr);
    dn_win_.assign(dn_layers_ ? cfg_.layers : 0, nullptr);
    for (int i = 0; dn_layers_ && i < cfg_.layers; ++i) {  // after the K / V (the VRAM model's `state` group), zero
        if (has_kv(i)) continue;
        CK(cudaMalloc(&dn_s_[i], dn_s_bytes_)); CK(cudaMemset(dn_s_[i], 0, dn_s_bytes_));
        CK(cudaMalloc(&dn_win_[i], dn_win_bytes_)); CK(cudaMemset(dn_win_[i], 0, dn_win_bytes_));
    }
    size_t iw = std::max((size_t)cfg_.intermediate, (size_t)cfg_.moe_inter);  // round-2 C1: the widest MLP any layer runs
    for (const auto& L : layers_) iw = std::max(iw, (size_t)L.sh_gate.n);  // (shared expert can exceed intermediate)
    const size_t R = max_rows_, H = cfg_.hidden, Iw = iw;
    const size_t QO = std::max((size_t)cfg_.heads * cfg_.head_dim, (size_t)cfg_.heads * cfg_.v_head_dim);
    const size_t KO = (size_t)cfg_.kv_heads * cfg_.head_dim;
    // N35 P8: the DeltaNet output projection quantises the gated norm's output (value heads x value dim wide)
    const size_t DZ = dn_layers_ ? (size_t)cfg_.dn_value_heads * cfg_.dn_value_dim : 0;
    const size_t Kmax = std::max(std::max(std::max(H, Iw), QO), DZ);
    auto al = [](void** p, size_t n) { CK(cudaMalloc(p, n)); };
    al((void**)&x_, R * H * 2); al((void**)&h_, R * H * 2); al((void**)&y_, R * H * 2);
    al((void**)&qp_, R * QO * 2); al((void**)&kp_, R * KO * 2); al((void**)&vp_, R * KO * 2);
    al((void**)&q_, R * QO * 2); al((void**)&att_, R * QO * 2);
    al((void**)&g_, R * Iw * 2); al((void**)&u_, R * Iw * 2); al((void**)&m_, R * Iw * 2);
    al((void**)&logits_, (size_t)GRAPH_MAX_ROWS * 2 * cfg_.vocab * 2);  // up to 16 rows of logits
    // N5 G171: the fp32 copy logits_to_host scales / soft-caps into, allocated here (not on the first request) so the
    // post-load VRAM admission measures it; only models with logits scaling or a final soft-cap use it
    if (cfg_.logits_div != 1.f || cfg_.final_softcap > 0.f) al((void**)&logits32_, (size_t)GRAPH_MAX_ROWS * 2 * cfg_.vocab * 4);
    // F9: the MoE grouped path also quantises up to MOE_ROWS * k rows of width moe_inter into this scratch
    const size_t QN = std::max(R * Kmax, (size_t)MOE_ROWS * cfg_.experts_per_tok * cfg_.moe_inter);
    al((void**)&qa_, QN); al((void**)&qxs_, QN / 64 * 4); al((void**)&qasum_, QN / 64 * 4);
    // ids / slot / pos share one allocation laid out exactly like the pinned host_rows_ ([3][R] 8-byte rows; ids
    // occupy the first 4 bytes of each 8): stage_rows then needs one 2-D copy per pass instead of three.
    al((void**)&rows_dev_, 3 * R * 8);
    ids_ = (int32_t*)rows_dev_; slot_ = rows_dev_ + R; pos_ = rows_dev_ + 2 * R;
    al((void**)&argmax_, 64 * 4);
    al((void**)&am_pv_, 64 * argmax_parts() * 4); al((void**)&am_pi_, 64 * argmax_parts() * 4);  // [64 rows][ARGMAX_P]
    if (embed_host_) {
        const size_t kw = (size_t)embed_.k / 4, kg = (size_t)embed_.k / embed_.group;
        al((void**)&emb_qw_dev_, R * kw * 4); al((void**)&emb_sc_dev_, R * kg * 2); al((void**)&emb_iota_, R * 4);
        std::vector<int32_t> io(R);
        for (size_t i = 0; i < R; ++i) io[i] = (int32_t)i;
        CK(cudaMemcpy(emb_iota_, io.data(), R * 4, cudaMemcpyHostToDevice));
        CK(cudaMallocHost(&emb_qw_stage_, R * kw * 4));
        CK(cudaMallocHost(&emb_sc_stage_, R * kg * 2));
    }
    if (dn_layers_) {  // N35 P8: the mixer's scratch, from the config widths (the VRAM model's `dn_scratch` group)
        const std::vector<size_t> b = dn_scratch_bytes();
        al((void**)&dn_pre_, b[0]); al((void**)&dn_c_, b[1]); al((void**)&dn_z_, b[2]); al((void**)&dn_beta_, b[3]);
        al((void**)&dn_decay_, b[4]); al((void**)&dn_out_, b[5]); al((void**)&dn_o_, b[6]);
    }
    if (mla) {
        al((void**)&mqa_, R * std::max(cfg_.q_lora_rank, 1) * 2);
        al((void**)&mq_, R * cfg_.heads * (cfg_.qk_nope + cfg_.qk_rope) * 2);
        al((void**)&mkv_, R * (cfg_.kv_lora_rank + cfg_.qk_rope) * 2);
        al((void**)&mc_, R * cfg_.kv_lora_rank * 2);
    }
    if (cfg_.num_experts) {  // MoE scratch, sized for one <= 16-row sub-chunk
        cm_default_threads();
        const int E = cfg_.num_experts, k = cfg_.experts_per_tok, Pm = MOE_ROWS * k;
        al((void**)&meta_, (size_t)(3 * E + 2 * Pm) * 4); al((void**)&moe_h_, (size_t)Pm * cfg_.moe_inter * 2);
        al((void**)&moe_y_, (size_t)Pm * H * 4);
        al((void**)&moe_y16_, (size_t)MOE_ROWS * H * 2); al((void**)&sg_, R * 4);  // shared-expert gates: up to R rows (batched path)
        CK(cudaMallocHost(&host_meta_, (size_t)(3 * E + 2 * Pm) * 4));
        CK(cudaMallocHost(&host_moe_, (size_t)MOE_ROWS * H * 4 * 2));  // [h (fp16) | out (fp32)]
        // batched (prompt) path: routing for up to R rows, per-expert row lists, gathered rows, staging slots
        moe_prof_on_ = getenv("CARTHAGE_MOE_PROF") != nullptr;
        const char* bm = getenv("CARTHAGE_MOE_BATCH_MIN");
        if (bm) {
            char* end = nullptr;
            const long v = std::strtol(bm, &end, 10);
            if (end == bm || *end || v < 1 || v > INT_MAX) throw std::runtime_error("CARTHAGE_MOE_BATCH_MIN must be >= 1");
            moe_batch_min_ = (int)v;
        }
        al((void**)&probs_, R * E * 4); al((void**)&ridx_, R * k * 4); al((void**)&rw_, R * k * 4);
        al((void**)&moe_out_, R * H * 4);
        CK(cudaMallocHost(&host_rw_, R * k * 4)); CK(cudaMallocHost(&host_ridx_, R * k * 4));
        al((void**)&brow_, R * k * 4); al((void**)&bw_, R * k * 4);
        CK(cudaMallocHost(&host_brow_, R * k * 4)); CK(cudaMallocHost(&host_bw_, R * k * 4));
        al((void**)&bh_, R * H * 2); al((void**)&bexp_y_, R * H * 2);
        // G366 d: the buffers of the other pieces of a prefill group (engine.h Piece). 3 = the smallest count that
        // splits every run of two or more full passes into groups of two or three, each bound by its expert work
        // and not by the stream (plans/2026-11-14_g366d_shared_stream.md); MLA and GPT-NeoX layers are not grouped.
        if (const char* sh = getenv("CARTHAGE_MOE_SHARE")) {
            char* end = nullptr;
            const long v = std::strtol(sh, &end, 10);
            if (end == sh || *end || v < 1 || v > 64) throw std::runtime_error("CARTHAGE_MOE_SHARE must be 1..64");
            share_ = (int)v;
        }
        if (cfg_.kv_lora_rank || cfg_.neox) share_ = 1;
        pc_.assign(share_, Piece{x_, h_, y_, moe_out_, brow_, bw_, rows_dev_, emb_qw_dev_, emb_sc_dev_, 0, false, false, false});
        for (int p = 1; p < share_; ++p) {
            Piece& pb = pc_[p];
            al((void**)&pb.x, R * H * 2); al((void**)&pb.h, R * H * 2); al((void**)&pb.y, R * H * 2);
            al((void**)&pb.moe_out, R * H * 4);
            al((void**)&pb.brow, R * k * 4); al((void**)&pb.bw, R * k * 4);
            al((void**)&pb.rows, 3 * R * 8);
            if (embed_host_) {
                al((void**)&pb.emb_qw, R * ((size_t)embed_.k / 4) * 4);
                al((void**)&pb.emb_sc, R * ((size_t)embed_.k / embed_.group) * 2);
            }
        }
        grp_h_.resize(share_);
        CK(cudaStreamCreateWithFlags(&cst_, cudaStreamNonBlocking));
        if (cfg_.moe_inter % 128 || H % 128)
            throw std::runtime_error("native MoE prompt path: hidden / expert width must be multiples of 128");
        const char* rn = getenv("CARTHAGE_MOE_RING");
        if (rn) ring_n_ = std::max(2, atoi(rn));
        bool any_cpu = false;
        for (auto& L : layers_) any_cpu |= L.router && L.gpu_slot0 < 0;
        if (!any_cpu) ring_n_ = 0;
        if (ring_n_) al((void**)&ring_raw_, (size_t)ring_n_ * expert_raw_bytes_);
        ring_ready_.resize(ring_n_); ring_free_.resize(ring_n_);
        for (int i = 0; i < ring_n_; ++i) {
            CK(cudaEventCreateWithFlags(&ring_ready_[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ring_free_[i], cudaEventDisableTiming));
        }
        for (int i = 0; i < 2; ++i) al((void**)&stage_slot_[i], (size_t)cfg_.slot_bytes);
    }
    CK(cudaMallocHost(&host_rows_, 3 * R * 8));
    memset(host_rows_, 0, 3 * R * 8);  // the staging copy moves whole 8-byte ids slots: never uninitialized bytes
    CK(cudaMallocHost(&host_argmax_, 64 * 4));
    CK(cudaMallocHost(&host_logits_, (size_t)GRAPH_MAX_ROWS * 2 * cfg_.vocab * 2));
    if (dn_layers_) {  // N35 stage 6 P2: the grid snapshots' staging, before any expert fit: host only, 0 device bytes
        // 2g whole blocks (engine.h snap_stage_: a group takes at most one per piece, g, and at most the previous
        // group's g are still owned when it is planned); each its own cudaMallocHost, so state_save's pinned check and
        // the one-sync contract hold on every buffer (round 2)
        const size_t pieces = std::max<size_t>(1, pc_.size()), g = 2 * pieces;
        snap_stage_.assign(g, nullptr);
        snap_ev_.assign(g, nullptr);
        snap_busy_.assign(g, 0);
        snap_rec_.assign(g, 0);
        snap_of_.assign(pieces, -1);
        // a throw from here on runs the constructor's cleanup (release), which frees every block and event made so far
        // (Codex round 4 item 3). TEST ONLY (CARTHAGE_TEST_FAULT): snap_alloc_throw:N, the Nth block's allocation of
        // the process throws in its place
        static const char* const alloc_arg = state_fault("snap_alloc_throw");
        static const long alloc_at = alloc_arg ? std::atol(alloc_arg) : 0;
        static long allocs = 0;
        snap_pend_.reserve(g);  // planning pushes a pending record before it marks a block owned: never reallocates
        for (size_t i = 0; i < g; ++i) {
            if (alloc_at && ++allocs == alloc_at) throw std::runtime_error("test fault: snap_alloc_throw");
            CK(cudaMallocHost(&snap_stage_[i], state_bytes()));
            ++snap_live_blocks;
            CK(cudaEventCreateWithFlags(&snap_ev_[i], cudaEventDisableTiming));
        }
        snap_off_.assign(cfg_.layers, 0);
        for (int i = 0, k = 0; i < cfg_.layers; ++i)
            if (dn_s_[i]) {
                snap_off_[i] = (size_t)k++ * (dn_s_bytes_ + dn_win_bytes_) / n_slots_;
                snap_last_dn_ = i;
            }
        for (auto& t : tok_) t.assign(max_len_, 0);
        fprintf(stderr, "carthage: grid snapshots: %zu x %zu B = %zu B (%.1f MiB) pinned host staging, 0 device bytes\n",
                g, state_bytes(), g * state_bytes(), g * state_bytes() / 1048576.0);
        // N35 stage 6 P4: the group-start state of a cancellable group no grid snapshot covers (engine.h set_stop)
        CK(cudaMallocHost(&cancel_ckpt_, state_bytes()));
        fprintf(stderr, "carthage: cancel checkpoint: %zu B (%.1f MiB) pinned host, 0 device bytes\n", state_bytes(),
                state_bytes() / 1048576.0);
    }
    CK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming));
    CK(cudaEventRecord(staged_, st_));
    if (const char* p = std::getenv("CARTHAGE_STAGE_DEBUG")) {
        stage_debug_ = fopen(p, "w");
        if (!stage_debug_) throw std::runtime_error(std::string("cannot open CARTHAGE_STAGE_DEBUG output ") + p);
        use_graphs = false;  // host copies and synchronisation are illegal during graph capture
        const int written = fprintf(stage_debug_,
                "{\"record\":\"config\",\"trace_version\":2,\"model_type\":\"%s\",\"layers\":%d,"
                "\"hidden\":%d,\"intermediate\":%d,\"vocab\":%d,\"max_rows\":%d,"
                "\"fuse_nq\":%s,\"f2a\":%s,\"f2b\":%s,\"f2c\":%s,\"kv1\":%s,"
                "\"nq1\":%s,\"nq_ilv\":%s,\"att_qfuse\":%s,\"pair_silufuse\":%s,\"pair_prefetch\":%s,"
                "\"o_resfuse\":%s,\"d_resfuse\":%s,\"res_splitk\":%s,\"head_argmax\":%s,\"pa2\":%s}\n",
                cfg_.model_type.c_str(), cfg_.layers, cfg_.hidden, cfg_.intermediate, cfg_.vocab, max_rows_,
                fuse_nq_ ? "true" : "false", f2a_ ? "true" : "false", f2b_ ? "true" : "false",
                f2c_ ? "true" : "false", kv1_ ? "true" : "false", nq1_ ? "true" : "false",
                nq_ilv_ ? "true" : "false", att_qfuse_ ? "true" : "false", pair_silufuse_ ? "true" : "false",
                "false",  // pair_prefetch / res_splitk: removed research paths, kept as constant keys (trace v2 schema)
                o_resfuse_ ? "true" : "false", d_resfuse_ ? "true" : "false", "false",
                head_argmax_ ? "true" : "false", pa2_ ? "true" : "false");
        if (written < 0 || fflush(stage_debug_) != 0)
            throw std::runtime_error("failed to write stage-debug config record");
    }
    if (const char* p = std::getenv("CARTHAGE_QUANT_DUMP")) {
        quant_dump_ = fopen(p, "wb");
        if (!quant_dump_) throw std::runtime_error(std::string("cannot open CARTHAGE_QUANT_DUMP output ") + p);
        use_graphs = false;  // exact device-to-host records synchronize after each selected quantizer stage
    }
    // O19 scratch LAST and only when on: the default path keeps its exact allocation trace
    if (x5_vatt_ && kv1_) al((void**)&x5_part_, (size_t)verify_attention_part_floats(cfg_.heads, cfg_.head_dim) * 4);
    if (o19_) al((void**)&o19_part_, (size_t)o19_part_floats(cfg_.heads, max_len_, cfg_.head_dim) * 4);
    if (o20_ && cfg_.kv_lora_rank) al((void**)&o20_scratch_, (size_t)o20_scratch_floats(max_len_) * 4);  // O20, last
    if (pair_silufuse_ && !cfg_.num_experts && cfg_.intermediate % 64 == 0) {  // U06d-3, last: one row of [I] + tickets
        const size_t I = (size_t)cfg_.intermediate;
        al((void**)&qa2_, I); al((void**)&qxs2_, I / 64 * 4); al((void**)&qasum2_, I / 64 * 4); al((void**)&silu_cnt_, I / 64 * 4);
        CK(cudaMemset(silu_cnt_, 0, I / 64 * 4));
        CK(cudaDeviceSynchronize());  // zeroed before the first launch on st_ (a non-blocking stream)
    }
    if ((o_resfuse_ || d_resfuse_) && !cfg_.num_experts) {
        al((void**)&resfuse_cnt_, 4);
        CK(cudaMemset(resfuse_cnt_, 0, 4));
        CK(cudaDeviceSynchronize());
    }
    if (trw1_ && !mla) {
        al((void**)&trw_cnt_, (size_t)(cfg_.heads + 2 * cfg_.kv_heads) * 4);
        CK(cudaMemset(trw_cnt_, 0, (size_t)(cfg_.heads + 2 * cfg_.kv_heads) * 4));
        CK(cudaDeviceSynchronize());
    }
    if (as1_ && !mla) {  // AS1 scratch: per-warp states of every head + self-resetting per-head tickets
        al((void**)&as1_scr_, (size_t)as1_scratch_floats(cfg_.heads, std::max(cfg_.head_dim, 128)) * 4);  // G613: the gated head dims
        al((void**)&as1_cnt_, (size_t)cfg_.heads * 4);
        CK(cudaMemset(as1_cnt_, 0, (size_t)cfg_.heads * 4));
        CK(cudaDeviceSynchronize());
    }
    // N5 G196: the FP16 (DT1F) schedule from the cost model (native/dt1_rule.h; reference and coefficients
    // tools/dt1_rule.py; research/n5/plans/2026-11-09_dynamic_selection.md): the short class's GB / parts / tiles per
    // part, the switch to the long class and its parts, from the SM count, the DRAM peak and each GB's blocks per SM
    // (occupancy API) - stable inputs only, so the same GPU and model give the same tokens. Eligible: a compiled G >= 2
    // (MHA measured faster on the production kernel). Replaces the per-GPU tables kDt1fShort / kLongMinPos.
    Dt1fSchedule dt1f_sched;
    if (dt1_ && kv1_ && !kv8_ && !mla && cfg_.kv_heads > 0 && cfg_.heads % cfg_.kv_heads == 0) {
        int dev = 0, sms = 0, khz = 0, bus = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        CK(cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev));
        CK(cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev));
        const int gq = cfg_.heads / cfg_.kv_heads;
        int bps[dt1_rule::kNGbs] = {};
        for (int i = 0; i < dt1_rule::kNGbs; ++i) {
            const int gb = dt1_rule::kGbs[i];
            if (gb <= gq && gq % gb == 0)
                bps[i] = dt1_blocks_per_sm(gb * cfg_.kv_heads, cfg_.kv_heads, cfg_.hadamard, false, false);
        }
        dt1f_sched = dt1f_schedule(sms, khz, bus, bps, cfg_.heads, cfg_.kv_heads);
    }
    if (dt1f_auto_) {  // on wherever the rule has a schedule and the kernel's limits hold (FIXES A1 / A14 / G196)
        bool windowed = false;
        for (int w : cfg_.windows) windowed |= w != 0;
        dt1f_ = dt1f_sched.ok && !cfg_.neox && cfg_.head_dim == 128 && cfg_.attn_softcap == 0.f && !windowed;
    }
    // the position from which one-row decode runs the long class: the rule's switch on the DT1F path (0: no long
    // class, so max_len_: no position reaches it, as with CARTHAGE_LONG_MIN_POS >= max_len), else 1,024; an explicit
    // CARTHAGE_LONG_MIN_POS wins
    if (long_min_pos_ == 0)
        long_min_pos_ = dt1f_ && dt1f_sched.ok ? (dt1f_sched.sw > 0 ? dt1f_sched.sw : max_len_) : 1024;
    if (dt1_ && (kv8_ || (dt1f_ && kv1_ && !mla))) {  // DT1 scratch: per-part states of every head + self-resetting per-KV-head tickets
        int dev = 0, sms = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        // one full wave of resident blocks (dt1_blocks_per_sm); the one part rule both engines use (dt1_parts.h, G231;
        // MINPOS stays this engine's long_min_pos_ above)
        const int bps = kv8_ ? dt1_blocks_per_sm(cfg_.heads, cfg_.kv_heads, cfg_.hadamard, !kv8v_, true)
                             : dt1_blocks_per_sm(cfg_.heads, cfg_.kv_heads, cfg_.hadamard, false, false);  // FP16 (A1)
        const Dt1Parts dp = dt1_parts(sms, bps, cfg_.kv_heads, long_min_pos_);
        dt1_parts_short_ = dp.PS;
        dt1_parts_long_ = dp.PL;
        dt1f_parts_short_ = dt1_parts_short_;
        if (dt1f_ && dt1f_sched.ok && !kv8_) {  // the FP16 classes from the G196 rule above
            dt1_gb_short_ = dt1f_sched.gb_short;
            dt1f_parts_short_ = dt1f_sched.parts_short;
            dt1f_tpp_short_ = dt1f_sched.tpp_short;
            dt1_parts_long_ = dt1f_sched.parts_long;
            fprintf(stderr, "carthage: DT1F schedule (G196 rule): short GB %d, at most %d parts, one per %d tiles; "
                            "long from position %d, %d parts\n", dt1_gb_short_, dt1f_parts_short_, dt1f_tpp_short_,
                    long_min_pos_, dt1_parts_long_);
        }
        // DT1R_MAX_ROWS rows: the multi-row DT1 (row r at offset r); the one-row launch uses row 0
        al((void**)&dt1_scr_, (size_t)DT1R_MAX_ROWS *
                                  dt1_scratch_floats(cfg_.heads, std::max({dt1_parts_short_, dt1f_parts_short_, dt1_parts_long_})) * 4);
        // tickets: KVH per row for DT1R; up to H for one row split over blocks (A14: KVH x G / GB)
        const size_t ncnt = std::max((size_t)DT1R_MAX_ROWS * cfg_.kv_heads, (size_t)cfg_.heads);
        al((void**)&dt1_cnt_, ncnt * 4);
        CK(cudaMemset(dt1_cnt_, 0, ncnt * 4));
        CK(cudaDeviceSynchronize());
    }
    // N5 D18: CARTHAGE_DT1F_GB overrides the short class's query heads per block (A/B and the in-graph sweep only; every
    // GB is bit-identical to the whole group, A14). Refused at load when it cannot act (B6: a knob that is never read
    // must not pass silently): no FP16 short class on this model, or a GB that is not compiled or does not divide GQ.
    if (const char* e = std::getenv("CARTHAGE_DT1F_GB"); e && *e) {
        const int gq = cfg_.heads / std::max(1, cfg_.kv_heads);
        char* end = nullptr;
        const long gb = std::strtol(e, &end, 10);
        const bool compiled = gb == 1 || gb == 2 || gb == 4 || gb == 6 || gb == 7 || gb == 8;
        if (!(dt1_ && dt1f_ && dt1f_sched.ok && kv1_ && !kv8_ && !mla))
            throw std::runtime_error("CARTHAGE_DT1F_GB needs the DT1F FP16 short class (a G196 schedule for this GPU and shape)");
        if (*end || !compiled || gb > gq || gq % gb)
            throw std::runtime_error("CARTHAGE_DT1F_GB must be a compiled GB (1, 2, 4, 6, 7, 8) dividing H / KVH = " + std::to_string(gq));
        if (dt1_blocks_per_sm((int)gb * cfg_.kv_heads, cfg_.kv_heads, cfg_.hadamard, false, false) < 1)
            throw std::runtime_error("CARTHAGE_DT1F_GB=" + std::to_string(gb) + " has no resident block on this GPU");  // Codex G196 #3
        dt1_gb_short_ = (int)gb;
    }
    if (head_argmax_) {
        al((void**)&head_argmax_cnt_, 4);
        CK(cudaMemset(head_argmax_cnt_, 0, 4));
        CK(cudaDeviceSynchronize());
    }
    // G399: the load's blocking copies and memsets run on the default stream, which st_ (non-blocking) is not
    // ordered against; a small pageable upload returns once staged: all of it has landed before the first launch
    CK(cudaDeviceSynchronize());
    // G191 step 2b: the one-row GEMV variant per linear shape, timed on these weights (or read from the per-GPU cache)
    // before any graph is captured; every variant gives the same bytes, so this choice changes speed only
    {
        std::map<std::tuple<int, int, int, int>, GemvTuneShape> by;
        auto add = [&](const Linear& L) {
            if (!L.qw || L.qh || (L.bits != 4 && L.bits != 8) || L.n <= 0 || L.k <= 0) return;
            GemvTuneShape& sh = by[{L.bits, L.n, L.k, L.group}];
            sh.bits = L.bits; sh.n = L.n; sh.k = L.k; sh.group = L.group;
            sh.inst.push_back({L.qw, L.scales, L.offsets, L.bias});
        };
        for (const LayerW& L : layers_)
            for (const Linear* q : {&L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}) add(*q);
        add(lm_head_);  // the sampling path's head GEMV (Codex 2b r1 #3)
        std::vector<GemvTuneShape> shapes;
        for (auto& kv : by) shapes.push_back(std::move(kv.second));
        gemv_tune(shapes, qa_, qxs_, qasum_, (int)R, st_);
    }
    // N5 G360: the NE1 expert cache comes after every other allocation, so a budget that does not fit is refused by
    // name instead of failing the KV allocation; on auto it stays empty until expert_fit
    if (ne1_) {
        ne1_setup();
        if (!ne1_auto_) {
            const long long want = (long long)(expert_gpu_mb * 1048576.0) / (long long)expert_raw_bytes_;
            const long long nblk = std::min<long long>(want, (long long)ne1_routers_ * cfg_.num_experts);
            ne1_fit(nblk);  // refuses a cache above the free device memory by name (G360)
        }
    }
    cleanup.armed = false;
}

long long Engine::expert_fit(double cap_mib) {
    const auto held = [this] { return ne1_adapt_ ? (long long)ne1_owner_.size() - ne1_floor_ : (long long)ne1_static_n_; };
    if (!ne1_auto_) return held();
    if (!(cap_mib >= 0.0 && cap_mib <= 1e9)) throw std::runtime_error("expert_fit: cap_mib must be in [0, 1e9]");
    if (ne1_calls_ || ne1_picks_ || std::any_of(lens_.begin(), lens_.end(), [](int n) { return n > 0; })) throw std::runtime_error("expert_fit: the engine has already run a pass");
    if (alloc_gran_ <= 0) throw std::runtime_error("expert_fit: the allocation granularity was not measured at load");
    // N5 G621 b: one plan (native/expert_fit.h, mirrored by tools/carthage_cost/moe.py fit_plan): the device after the
    // cache's allocation, in whole granules, stays at or below the cap. The slab (kv_slab_fit) holds the cache and the
    // fp16 KV at max_len in one allocation and frees the fixed KV buffers first
    long long target = (long long)(cap_mib * 1048576.0), block = (long long)expert_raw_bytes_;
    long long all = (long long)ne1_routers_ * cfg_.num_experts, kept = (long long)(kv_pos_bytes() * (size_t)max_len_);
    std::vector<long long> bufs;
    for (const auto* v : {&kc_, &vc_})
        for (const __half* q : *v)
            if (q) bufs.push_back((long long)kc_bytes_);
    size_t f = 0, t = 0;
    CK(cudaMemGetInfo(&f, &t));
    long long used = (long long)(t - f), free_b = (long long)f;
    // TEST ONLY (tests/test_expert_fit.py): CARTHAGE_TEST_FIT_DRY="target used free block all buf nbuf" replaces the
    // measured device and the model's sizes (nbuf KV buffers of buf bytes, the slab keeping them all), prints the plan
    // this function makes from them with the measured granularity and this engine's slab scope, and places nothing
    const char* dry = std::getenv("CARTHAGE_TEST_FIT_DRY");
    if (dry) {
        long long buf = 0, nbuf = 0;
        char tail = 0;
        if (std::sscanf(dry, "%lld %lld %lld %lld %lld %lld %lld %c", &target, &used, &free_b, &block, &all, &buf, &nbuf,
                        &tail) != 7 || nbuf < 0 || nbuf > 4096 || buf < 0)
            throw std::runtime_error("CARTHAGE_TEST_FIT_DRY: expected 'target used free block all buf nbuf'");
        bufs.assign((size_t)nbuf, buf);
        kept = buf * nbuf;
    }
    ExpertFitPlan p = expert_fit_plan(target, used, free_b, block, alloc_gran_, all, bufs, kept, kv_slab_scope());
    if (dry) {
        fprintf(stderr, "expert_fit: TEST dry plan %lld blocks, %s (granularity %lld B)\n", p.blocks,
                p.slab ? "slab" : "alone", alloc_gran_);
        ne1_auto_ = false;
        return p.blocks;
    }
    if (!p.slab || !kv_slab_fit(p.blocks)) {
        if (p.slab) {  // the device refused the slab: the fixed layout is back, measured again, the cache alone
            CK(cudaMemGetInfo(&f, &t));
            p = expert_fit_plan(target, (long long)(t - f), (long long)f, block, alloc_gran_, all, bufs, kept, false);
        }
        ne1_fit(p.blocks);  // throws with the cache still empty (its allocation comes first)
    }
    ne1_auto_ = false;
    return held();  // a static placement file shorter than the room holds fewer
}

Engine::~Engine() { release(); }

void Engine::release() {
    if (hg1_flag_) *(volatile unsigned*)hg1_flag_ = hg1_seq_;  // F1: a queued wait_flag must not block the frees below
    for (auto& g : graphs_) cudaGraphExecDestroy(g.second);
    if (xdet_dev_) cudaFree(xdet_dev_);  // N5 E52's debug trace
    xdet_dev_ = nullptr;
    for (size_t p = 1; p < pc_.size(); ++p)  // the other pieces' buffers (the members below are piece 0's)
        for (void* q : {(void*)pc_[p].x, (void*)pc_[p].h, (void*)pc_[p].y, (void*)pc_[p].moe_out, (void*)pc_[p].brow,
                        (void*)pc_[p].bw, (void*)pc_[p].rows, (void*)pc_[p].emb_qw, (void*)pc_[p].emb_sc})
            if (q) cudaFree(q);
    if (moe_passes_)
        fprintf(stderr, "MoE prefill: %lld batched passes on %lld expert streams\n", moe_passes_, moe_streams_);
    if (kv_slab_) {  // G380 b: kc_ / vc_ and the cache are views into the slab
        if (kv_grows_ + kv_shrinks_)
            fprintf(stderr, "KV: %lld growths, %lld shrinks, %lld expert blocks evicted, %.0f ms\n", kv_grows_, kv_shrinks_,
                    kv_evicted_, kv_ms_);
        kc_.clear(); vc_.clear();
        ne1_cache_ = nullptr;
        cudaFree(kv_slab_);
        kv_slab_ = nullptr;
    }
    for (auto* p : kc_) cudaFree(p);
    for (auto* p : vc_) cudaFree(p);
    for (auto* p : dn_s_) cudaFree(p);
    for (auto* p : dn_win_) cudaFree(p);
    for (void* p : {(void*)dn_pre_, (void*)dn_c_, (void*)dn_z_, (void*)dn_beta_, (void*)dn_decay_, (void*)dn_out_,
                    (void*)dn_o_})
        cudaFree(p);
    for (auto* p : ks_) cudaFree(p);
    for (auto* p : vs_) cudaFree(p);
    for (void* p : {(void*)x_, (void*)h_, (void*)y_, (void*)qp_, (void*)kp_, (void*)vp_, (void*)q_, (void*)att_,
                    (void*)g_, (void*)u_, (void*)m_, (void*)logits_, (void*)logits32_, (void*)qa_, (void*)qxs_, (void*)qasum_,
                    (void*)rows_dev_, (void*)argmax_, (void*)am_pv_, (void*)am_pi_, (void*)mqa_, (void*)mq_, (void*)mkv_,
                    (void*)mc_, (void*)expert_buf_, (void*)probs_, (void*)ridx_, (void*)rw_, (void*)meta_, (void*)moe_h_,
                    (void*)moe_y_, (void*)moe_out_, (void*)moe_y16_, (void*)sg_, arena_, (void*)emb_qw_dev_,
                    (void*)emb_sc_dev_, (void*)emb_iota_, (void*)o19_part_, (void*)x5_part_, (void*)o20_scratch_,
                    (void*)qa2_, (void*)qxs2_, (void*)qasum2_, (void*)silu_cnt_, (void*)resfuse_cnt_, (void*)trw_cnt_, (void*)as1_scr_, (void*)as1_cnt_,
                    (void*)dt1_scr_, (void*)dt1_cnt_,
                    (void*)head_argmax_cnt_, (void*)rope_ext_cos_, (void*)rope_ext_sin_})
        if (p) cudaFree(p);
    for (void* p : {(void*)host_meta_, (void*)host_rw_, (void*)host_ridx_, (void*)host_moe_, (void*)hg1_flag_, (void*)host_brow_,
                    (void*)host_bw_, (void*)emb_qw_stage_, (void*)emb_sc_stage_})
        if (p) cudaFreeHost(p);
    for (void* p : cpu_pinned_) { cudaHostUnregister(p); free(p); }
    for (void* p : {(void*)brow_, (void*)bw_, (void*)bh_, (void*)bexp_y_, (void*)ring_raw_, (void*)stage_slot_[0],
                    (void*)stage_slot_[1]})
        if (p) cudaFree(p);
    for (auto e : {copy_t0_, copy_t1_, pass_t0_}) if (e) cudaEventDestroy(e);  // CARTHAGE_MOE_PROF events
    for (auto e : ring_ready_) cudaEventDestroy(e);
    for (auto e : ring_free_) cudaEventDestroy(e);
    if (cst_) cudaStreamDestroy(cst_);
    if (host_rows_) cudaFreeHost(host_rows_);
    if (host_argmax_) cudaFreeHost(host_argmax_);
    if (host_logits_) cudaFreeHost(host_logits_);
    // N35 stage 6 P2: the grid snapshots' staging. TEST ONLY (CARTHAGE_TEST_FAULT): snap_alloc_leak, left allocated
    static const bool leak = state_fault("snap_alloc_leak");
    for (char*& p : snap_stage_)
        if (p && !leak) {
            cudaFreeHost(p);
            p = nullptr;
            --snap_live_blocks;
        }
    if (cancel_ckpt_) {
        cudaFreeHost(cancel_ckpt_);
        cancel_ckpt_ = nullptr;
    }
    for (auto& e : snap_ev_)
        if (e && !leak) {
            cudaEventDestroy(e);
            e = nullptr;
        }
    if (staged_) cudaEventDestroy(staged_);
    if (hg1_ev_) cudaEventDestroy(hg1_ev_);
    for (void* p : {(void*)ne1_cache_, (void*)ne1_tab_, (void*)ne1_a_, (void*)ne1_xs_, (void*)ne1_as_, (void*)ne1_g_,
                    (void*)ne1_u_, (void*)ne1_y_})
        if (p) cudaFree(p);
    if (ne1_hy_) cudaFreeHost(ne1_hy_);
    if (ne1_tab_)
        fprintf(stderr, "NE1: %lld routed experts served from the cache, %lld picks, %lld uploads\n", ne1_hits_,
                ne1_picks_, ne1_uploads_);
    if (ne1_rows_picks_)
        fprintf(stderr, "NE1 rows: %lld of %lld routed expert rows of 2..16-row passes served from the cache (%lld of "
                        "%lld distinct experts), %.0f ms waiting for the GPU rows\n",
                ne1_rows_hits_, ne1_rows_picks_, ne1_rows_bhits_, ne1_rows_blocks_, ne1_rows_wait_ms_);
    if (ne1_ev_) cudaEventDestroy(ne1_ev_);
    if (st_) cudaStreamDestroy(st_);
    if (stage_debug_) { fclose(stage_debug_); stage_debug_ = nullptr; }
    if (quant_dump_) { fclose(quant_dump_); quant_dump_ = nullptr; }
}

size_t Engine::vram_bytes() const {
    size_t f, t;
    CK(cudaMemGetInfo(&f, &t));
    return t - f;
}

}  // namespace carthage
