// MoE: routing, CPU / GPU experts, shared expert, expert stream ring (MOD1 pure-move split of native/engine.cu, 2026-10-12)
#include <gnu/libc-version.h>
#include "engine_internal.h"
#include "digest.h"

#include <climits>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include <atomic>

namespace carthage {
// TEST ONLY (N5 G420 / G421): CARTHAGE_TEST_FAULT=SITE:N throws once, at the Nth time SITE is reached in this
// process (sites: hg1_init, hg1_before_wait, hg1_after_wait, hg1_cpu); unset: one cached pointer comparison per call
static void test_fault(const char* site) {
    static const char* spec = std::getenv("CARTHAGE_TEST_FAULT");
    static long hits = 0;
    if (!spec) return;
    const char* colon = std::strchr(spec, ':');
    const size_t n = colon ? (size_t)(colon - spec) : std::strlen(spec);
    if (std::strncmp(spec, site, n) != 0 || site[n] != 0) return;
    if (++hits == (colon ? std::atol(colon + 1) : 1)) throw std::runtime_error(std::string("test fault: ") + site);
}
}  // namespace carthage

namespace carthage {

// Routed experts (+ the gated shared expert) of h [S, H] into y_, in <= 16-row sub-chunks; mirrors runtime/moe.py:
// GPU layers run the grouped kernels on the resident slots (_run_grouped), CPU layers the shared CPU expert routine
// (_cpu_forward); both accumulate in fp32 and round to fp16 once.
void Engine::moe_block(const LayerW& L, const __half* h, int S) {
    if (S >= moe_batch_min_) {
        moe_block_batch(L, &h, 1, S);
        return;
    }
    const int H = cfg_.hidden, E = cfg_.num_experts, k = cfg_.experts_per_tok, Ie = cfg_.moe_inter;
    for (int s0 = 0; s0 < S; s0 += MOE_ROWS) {
        const int M = std::min(MOE_ROWS, S - s0);
        const __half* hs = h + (size_t)s0 * H;
        __half* ys = y_ + (size_t)s0 * H;
        if (!launch_moe_route_w(f32w_, hs, L.router, M, E, H, k, cfg_.norm_topk, cfg_.routed_scale, probs_, ridx_, rw_, st_))
            throw std::runtime_error("moe_route: unsupported sizes");
        CK(cudaMemcpyAsync(host_ridx_, ridx_, (size_t)M * k * 4, cudaMemcpyDeviceToHost, st_));
        CK(cudaMemcpyAsync(host_rw_, rw_, (size_t)M * k * 4, cudaMemcpyDeviceToHost, st_));
        const bool on_gpu = L.gpu_slot0 >= 0;
        __half* host_h = (__half*)host_moe_;
        float* host_out = host_moe_ + MOE_ROWS * H;  // after the fp16 h region (MOE_ROWS * H halves)
        if (!on_gpu) CK(cudaMemcpyAsync(host_h, hs, (size_t)M * H * 2, cudaMemcpyDeviceToHost, st_));
        // HG1 (results/step5/PREREG_HG1.md): one row on a CPU-expert layer -> queue the hoisted shared expert, the GPU
        // wait for this layer's experts and everything after it; the experts run at the next hg1_flush(), once the next
        // layer's head is queued (same kernels, same order, same buffers; + wait_flag). CARTHAGE_HG1=0: today's path.
        static const bool hg1 = [] {
            const char* e = std::getenv("CARTHAGE_HG1");
            if (e && !strcmp(e, "0")) return false;
            int d = 0, wd = 0;  // FOUND_ISSUES E2 (corrected): this laptop's GPU REPORTS a run-time limit even with no
            // display (PRIME offload), and turning HG1 off there changed the certified MoE path. HG1's spin lasts one
            // layer's CPU-expert time (milliseconds), far below a watchdog's seconds: keep it, say so once.
            if (cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&wd, cudaDevAttrKernelExecTimeout, d) == cudaSuccess &&
                wd)
                fprintf(stderr, "HG1: this GPU reports a kernel run-time limit; the HG1 spin is bounded by one layer's "
                                "CPU-expert time (CARTHAGE_HG1=0 turns it off)\n");
            return true;
        }();
        // G356 c: the 2..16-row pass (a lookup verify) takes the same path, its resident experts' rows on the GPU
        // (CARTHAGE_ROWS_HG1=0: one row only, as before)
        static const int hg1_rows = [] { const char* e = std::getenv("CARTHAGE_ROWS_HG1"); return e && !strcmp(e, "0") ? 1 : MOE_ROWS; }();
        if (hg1 && S <= hg1_rows && !on_gpu) {
            if (!hg1_ev_) {  // first use (lazy: with CARTHAGE_HG1=0 nothing is allocated - the gate's check A); the
                             // event is made last, so a failed step is retried on the next use (N5 G421)
                if (!hg1_flag_) {
                    CK(cudaHostAlloc((void**)&hg1_flag_, 64, cudaHostAllocMapped));  // flag + error word
                    hg1_flag_[0] = hg1_flag_[1] = 0;
                }
                test_fault("hg1_init");
                CK(cudaHostGetDevicePointer((void**)&hg1_flag_dev_, hg1_flag_, 0));
                CK(cudaEventCreateWithFlags(&hg1_ev_, cudaEventDisableTiming));
            }
            hg1_flush();  // the previous layer: its GPU tail is queued before this layer's D2H copies (buffer order)
            CK(cudaEventRecord(hg1_ev_, st_));
            // N5 G420: a throw before the job is registered (hg1_L_) clears ne1_pending_ (else the next direct
            // cpu_experts would combine this failed layer's stale rows) and, once the wait kernel is queued, releases
            // it (else nothing writes the flag and the next stream sync never returns)
            struct Undo {
                Engine& e;
                bool armed = true, waiting = false;
                ~Undo() {
                    if (!armed) return;
                    e.ne1_pending_ = false;
                    if (!waiting) return;
                    std::atomic_thread_fence(std::memory_order_release);  // as hg1_flush's release
                    *(volatile unsigned*)e.hg1_flag_ = e.hg1_seq_;
                }
            } undo{*this};
            // NE1: this layer's resident routed experts on the GPU (device routing), y back to the host before the wait
            const int li = layer_index(L);
            ne1_pending_ = ne1_ && ne1_layer_n_[li] > 0;
            if (ne1_pending_) {
                long long off[9];
                for (int i = 0; i < 9; ++i) off[i] = (long long)raw_off_[i];
                if (moe_sym_) off[4] = off[6] = off[8] = -1;
                if (!launch_ne1_experts(hs, M, H, Ie, cfg_.moe_group, k, ne1_cache_, (long long)expert_raw_bytes_, off,
                                        ne1_tab_ + (size_t)li * E, ridx_, ne1_a_, ne1_xs_, ne1_as_, ne1_g_, ne1_u_,
                                        ne1_y_, st_))
                    throw std::runtime_error("NE1: unsupported expert shapes");
                CK(cudaMemcpyAsync(ne1_hy_, ne1_y_, (size_t)M * k * H * 4, cudaMemcpyDeviceToHost, st_));
                CK(cudaEventRecord(ne1_ev_, st_));
            }
            if (L.sh_gate.n) shared_expert_compute(L, hs, M);
            test_fault("hg1_before_wait");
            launch_wait_flag(hg1_flag_dev_, ++hg1_seq_, hg1_flag_dev_ + 1, st_);
            undo.waiting = true;
            test_fault("hg1_after_wait");
            CK(cudaMemcpyAsync(moe_out_, host_out, (size_t)M * H * 4, cudaMemcpyHostToDevice, st_));
            launch_f32_to_f16(moe_out_, ys, (size_t)M * H, st_);
            if (L.sh_gate.n) shared_expert_add(L, ys, M);
            hg1_L_ = &L;
            hg1_M_ = M;
            undo.armed = false;
            continue;
        }
        hg1_flush();
        auto t0 = std::chrono::steady_clock::now();
        CK(cudaStreamSynchronize(st_));  // waits for everything queued before (attention, router)
        auto t1 = std::chrono::steady_clock::now();
        // MOE1: on CPU-expert layers the shared expert's compute is queued here, so the GPU runs it while the CPU
        // experts run; it reads only hs and its own buffers (none touched by the CPU branch, f32_to_f16 or the H2D
        // copy), and its add stays after f32_to_f16 below -> same values, same order of the add -> byte-identical
        const bool hoist = !on_gpu && L.sh_gate.n;
        if (hoist) shared_expert_compute(L, hs, M);
        moe_prof_[0] += std::chrono::duration<double, std::milli>(t1 - t0).count();
        moe_prof_[3] += 1;
        if (route_dump) {  // cost-model routing statistics: [M, k, M*k expert ids] per MoE layer call, layers in order
            const int32_t hdr[2] = {M, k};
            fwrite(hdr, 4, 2, route_dump);
            fwrite(host_ridx_, 4, (size_t)M * k, route_dump);
        }
        std::vector<int>& uni = moe_uni_;  // per-call scratch, capacity reused (no per-layer allocations)
        uni.assign(host_ridx_, host_ridx_ + M * k);
        std::sort(uni.begin(), uni.end());
        uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
        if (on_gpu) {
            std::vector<int>& mexp = moe_mexp_;
            std::vector<int>& prow = moe_prow_;
            std::vector<int>& pwidx = moe_pwidx_;
            mexp.clear(); prow.clear(); pwidx.clear();
            int max_rows = 1;
            for (int e : uni) {
                int cnt = 0;
                const int start = (int)prow.size();
                for (int r = 0; r < M; ++r)
                    for (int j = 0; j < k; ++j)
                        if (host_ridx_[r * k + j] == e) { prow.push_back(r); pwidx.push_back(r * k + j); ++cnt; break; }
                mexp.insert(mexp.end(), {L.gpu_slot0 + e, start, cnt});
                max_rows = std::max(max_rows, cnt);
            }
            const int n_exp = (int)uni.size(), P = (int)prow.size();
            int* hm = host_meta_;
            std::copy(mexp.begin(), mexp.end(), hm);
            std::copy(prow.begin(), prow.end(), hm + mexp.size());
            std::copy(pwidx.begin(), pwidx.end(), hm + mexp.size() + P);
            CK(cudaMemcpyAsync(meta_, hm, (mexp.size() + 2 * P) * 4, cudaMemcpyHostToDevice, st_));
            quantize(hs, M, H, false);
            launch_moe_gate_up(qa_, qxs_, qasum_, expert_buf_, cfg_.slot_bytes, cfg_.slot_offs, meta_, n_exp, max_rows,
                               moe_h_, Ie, H, cfg_.moe_group, st_);
            quantize(moe_h_, P, Ie, false);
            launch_moe_down(qa_, qxs_, qasum_, expert_buf_, cfg_.slot_bytes, cfg_.slot_offs, meta_, n_exp, max_rows,
                            moe_y_, H, Ie, cfg_.moe_group, st_);
            CK(cudaMemsetAsync(moe_out_, 0, (size_t)M * H * 4, st_));
            launch_moe_combine(moe_y_, rw_, meta_, n_exp, P, moe_out_, M, H, st_);
        } else {
            cpu_experts(L, M);
            moe_prof_[1] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            CK(cudaMemcpyAsync(moe_out_, host_out, (size_t)M * H * 4, cudaMemcpyHostToDevice, st_));
        }
        launch_f32_to_f16(moe_out_, ys, (size_t)M * H, st_);
        if (hoist) shared_expert_add(L, ys, M);
        else if (L.sh_gate.n) shared_expert(L, hs, ys, M);
    }
}

// CPU branch of moe_block: the routed experts of host_h's M rows into host_out (routing already on the host)
void Engine::cpu_experts(const LayerW& L, int M) {
    const int H = cfg_.hidden, k = cfg_.experts_per_tok;
    const __half* host_h = (const __half*)host_moe_;
    float* host_out = host_moe_ + MOE_ROWS * H;
    const bool pend = ne1_pending_;  // this call's only: cleared here, so a throw below leaves no stale state
    ne1_pending_ = false;
    std::vector<int>& uni = cx_uni_;  // cpu_experts' own scratch (moe_block's moe_uni_ is a separate buffer)
    uni.assign(host_ridx_, host_ridx_ + M * k);
    std::sort(uni.begin(), uni.end());
    uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
    std::vector<float>& hf = cx_hf_;
    hf.resize((size_t)M * H);
    for (size_t i = 0; i < hf.size(); ++i) hf[i] = __half2float(host_h[i]);
    std::fill(host_out, host_out + (size_t)M * H, 0.f);
    // CF1 (results/step5/PREREG_CF1.md): one row -> every routed expert in two OpenMP regions, bit-identical to
    // the per-expert loop below (CARTHAGE_CF1=0 keeps the loop)
    static const bool cf1 = [] { const char* e = std::getenv("CARTHAGE_CF1"); return !(e && !strcmp(e, "0")); }();
    bool done = false;
    if (cf1 && M == 1) {
        std::vector<const W4Cpu*>& ex = cx_ex_;
        std::vector<float>& wts = cx_wts_;
        std::vector<const float*>& yg = cx_yg_;  // NE1: a resident expert's y_e from the GPU (same numerics), else here
        ex.clear(); wts.clear(); yg.clear();
        const int* tab = pend ? ne1_tab_h_.data() + (size_t)layer_index(L) * cfg_.num_experts : nullptr;
        for (int e : uni) {
            int jj = 0;
            for (int j = 0; j < k; ++j)
                if (host_ridx_[j] == e) { wts.push_back(host_rw_[j]); jj = j; break; }
            const auto& P = L.cpu_experts[e];
            ex.insert(ex.end(), {&P[0], &P[1], &P[2]});
            yg.push_back(tab && tab[e] >= 0 ? ne1_hy_ + (size_t)jj * H : nullptr);
            ne1_hits_ += yg.back() != nullptr;
        }
        auto wait = [](void* ev) { CK(cudaEventSynchronize(*(cudaEvent_t*)ev)); };
        done = tab ? cm_experts_accumulate_row_y(hf.data(), H, (int)uni.size(), ex.data(), wts.data(), yg.data(),
                                                 host_out, wait, &ne1_ev_)
                   : cm_experts_accumulate_row(hf.data(), H, (int)uni.size(), ex.data(), wts.data(), host_out);
    }
    // Rows (N5 G385): 2..47 rows -> the experts in one OpenMP region, one expert per thread, combined in ascending
    // expert order: bit-identical to the per-expert loop below (CARTHAGE_ROWS=0 keeps the loop). G356 c: a resident
    // expert's rows come from the GPU (NE1, same numerics) and only the others are computed here
    static const bool rows_par = [] { const char* e = std::getenv("CARTHAGE_ROWS"); return !(e && !strcmp(e, "0")); }();
    if (rows_par && M > 1) {
        std::vector<const W4Cpu*>& ex = cx_ex_;
        std::vector<int64_t>& rows = cx_rows_;
        std::vector<int64_t>& off = cx_off_;
        std::vector<float>& wts = cx_wts_;
        std::vector<const float*>& yg = cx_yg_;
        ex.clear(); rows.clear(); wts.clear(); yg.clear(); off.assign(1, 0);
        const int* tab = pend ? ne1_tab_h_.data() + (size_t)layer_index(L) * cfg_.num_experts : nullptr;
        for (int e : uni) {
            for (int r = 0; r < M; ++r)
                for (int j = 0; j < k; ++j)
                    if (host_ridx_[r * k + j] == e) {
                        rows.push_back(r);
                        wts.push_back(host_rw_[r * k + j]);
                        yg.push_back(tab && tab[e] >= 0 ? ne1_hy_ + (size_t)(r * k + j) * H : nullptr);
                        break;
                    }
            const auto& P = L.cpu_experts[e];
            ex.insert(ex.end(), {&P[0], &P[1], &P[2]});
            off.push_back((int64_t)rows.size());
        }
        auto wait = [](void* self) {
            Engine* e = (Engine*)self;
            const auto t0 = std::chrono::steady_clock::now();
            CK(cudaEventSynchronize(e->ne1_ev_));
            e->ne1_rows_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        done = tab ? cm_experts_accumulate_rows(hf.data(), H, (int)uni.size(), ex.data(), rows.data(), wts.data(),
                                                off.data(), host_out, yg.data(), wait, this)
                   : cm_experts_accumulate_rows(hf.data(), H, (int)uni.size(), ex.data(), rows.data(), wts.data(),
                                                off.data(), host_out);
        if (done && tab) {
            ne1_rows_picks_ += (long long)rows.size();
            for (const float* p : yg) ne1_rows_hits_ += p != nullptr;
            ne1_rows_blocks_ += (long long)uni.size();
            for (size_t e = 0; e < uni.size(); ++e) ne1_rows_bhits_ += off[e + 1] > off[e] && yg[off[e]] != nullptr;
        }
    }
    if (!done)
    for (int e : uni) {  // ascending experts, rows ascending (runtime/moe.py _cpu_forward)
        std::vector<int64_t>& rows = cx_rows_;
        std::vector<float>& wts = cx_wts_;
        rows.clear(); wts.clear();
        for (int r = 0; r < M; ++r)
            for (int j = 0; j < k; ++j)
                if (host_ridx_[r * k + j] == e) { rows.push_back(r); wts.push_back(host_rw_[r * k + j]); break; }
        const auto& P = L.cpu_experts[e];
        cm_expert_accumulate(hf.data(), H, rows.data(), (int64_t)rows.size(), wts.data(), P[0], P[1], P[2],
                             host_out);
    }
}

// HG1: run the pending one-row layer's CPU experts once its routing is on the host, then release the GPU's wait_flag
void Engine::hg1_flush() {
    if (!hg1_L_) return;
    auto t0 = std::chrono::steady_clock::now();
    CK(cudaEventSynchronize(hg1_ev_));  // the pending layer's router + D2H copies
    auto t1 = std::chrono::steady_clock::now();
    moe_prof_[0] += std::chrono::duration<double, std::milli>(t1 - t0).count();
    moe_prof_[3] += 1;
    if (route_dump) {
        const int32_t hdr[2] = {hg1_M_, cfg_.experts_per_tok};
        fwrite(hdr, 4, 2, route_dump);
        fwrite(host_ridx_, 4, (size_t)hg1_M_ * cfg_.experts_per_tok, route_dump);
    }
    try {
        test_fault("hg1_cpu");  // F1's hook, now one of CARTHAGE_TEST_FAULT's sites (N5 G420: one mechanism)
        cpu_experts(*hg1_L_, hg1_M_);
    } catch (...) {  // F1 (cloud review): never leave the GPU spinning in wait_flag - release it, then fail
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile unsigned*)hg1_flag_ = hg1_seq_;
        hg1_L_ = nullptr;
        throw;
    }
    moe_prof_[1] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    // G359: host_ridx_ is this layer's only until the release (the next layer's D2H is queued behind the wait)
    if (ne1_ && hg1_M_ == 1) {
        ne1_picks_ += cfg_.experts_per_tok;
        if (ne1_adapt_) ne1_plan(layer_index(*hg1_L_));
    }
    std::atomic_thread_fence(std::memory_order_release);  // host_out before the flag (x86: stores in order)
    *(volatile unsigned*)hg1_flag_ = hg1_seq_;
    hg1_L_ = nullptr;
    // the uploads go to the end of the compute stream: after this layer's NE1 kernels (queued before its wait), before
    // the next NE1 launch and any batched pass's reads of the cache (both queued after this flush returns)
    if (!ne1_promo_.empty()) ne1_apply();
    if (*(volatile unsigned*)(hg1_flag_ + 1) == 1) {  // diagnostic only: the GPU kept waiting, the output is intact
        fprintf(stderr, "HG1: a GPU wait for CPU experts exceeded 10 s\n");
        hg1_flag_[1] = 2;
    }
}

// G359 (engine.h): the policy on one one-row layer call, host side only. The replay: tools/moe_route_stats.py adaptive().
void Engine::ne1_plan(int li) {
    const int E = cfg_.num_experts, k = cfg_.experts_per_tok;
    std::vector<int>& c = ne1_cand_;
    c.clear();
    for (int j = 0; j < k; ++j) {  // a row's routed experts are distinct (top-k)
        const int id = li * E + host_ridx_[j];
        ++ne1_cnt_[id];
        if (ne1_tab_h_[id] < 0) c.push_back(id);
    }
    std::sort(c.begin(), c.end(), [&](int a, int b) { return ne1_cnt_[a] != ne1_cnt_[b] ? ne1_cnt_[a] > ne1_cnt_[b] : a < b; });
    for (int x : c) {
        if (ne1_floor_ >= (int)ne1_owner_.size()) break;  // G380 b: the blocks below the floor are under the KV
        int v = ne1_floor_;
        long long least = LLONG_MAX;  // the least used block, the lowest index on a tie; an empty block counts -1
        for (int b = ne1_floor_; b < (int)ne1_owner_.size(); ++b) {
            const long long key = ne1_owner_[b] < 0 ? -1 : (long long)ne1_cnt_[ne1_owner_[b]];
            if (key < least) { least = key; v = b; }
        }
        if ((long long)ne1_cnt_[x] - least < ne1_margin_) break;  // the candidates' counts only fall from here
        const int old = ne1_owner_[v];
        if (old >= 0) { ne1_tab_h_[old] = -1; --ne1_layer_n_[old / E]; }
        ne1_owner_[v] = x;
        ne1_tab_h_[x] = v;
        ++ne1_layer_n_[li];
        ne1_promo_.push_back({x, old, v});
    }
    if (++ne1_calls_ % ((long long)ne1_half_life_ * ne1_routers_) == 0)
        for (uint32_t& n : ne1_cnt_) n >>= 1;
}

void Engine::ne1_apply() {
    const int E = cfg_.num_experts;
    try {
        for (const Ne1Promo& p : ne1_promo_) {
            CK(cudaMemcpyAsync(ne1_cache_ + (size_t)p.block * expert_raw_bytes_,
                               layers_[p.id / E].cpu_raw + (size_t)(p.id % E) * expert_raw_bytes_, expert_raw_bytes_,
                               cudaMemcpyHostToDevice, st_));
            launch_ne1_tab_set(ne1_tab_, p.old, p.id, p.block, st_);
            LAUNCH_CHECK();
        }
    } catch (...) {  // the host tables are ahead of the device: the cache is never read again (CPU experts only)
        ne1_ = ne1_adapt_ = false;
        ne1_promo_.clear();
        throw;
    }
    ne1_uploads_ += (long long)ne1_promo_.size();
    ne1_promo_.clear();
}

// shared expert: SiLU(gate) * up -> down, scaled by sigmoid(h . w_gate) (Qwen2-MoE) or ungated (DeepSeek-V2),
// added to y (M rows; M > 16 uses bexp_y_)
void Engine::shared_expert(const LayerW& L, const __half* h, __half* y, int M) {
    const int H = cfg_.hidden;
    __half* sh = M <= MOE_ROWS ? moe_y16_ : bexp_y_;
    quantize(h, M, H, cfg_.hadamard);
    linear_q(L.sh_gate, g_, M);
    linear_q(L.sh_up, u_, M);
    launch_silu_mul(g_, u_, m_, (size_t)M * L.sh_gate.n, st_);
    linear(L.sh_down, m_, sh, M, cfg_.hadamard);
    if (!L.sh_router) { launch_add(y, sh, (size_t)M * H, st_); return; }
    launch_gate_sigmoid_w(f32w_, h, L.sh_router, M, H, sg_, st_);
    launch_add_gated(y, sh, sg_, M, H, st_);
}

// MOE1 split of shared_expert: the identical launches in the identical order, the add deferred
void Engine::shared_expert_compute(const LayerW& L, const __half* h, int M) {
    const int H = cfg_.hidden;
    __half* sh = M <= MOE_ROWS ? moe_y16_ : bexp_y_;
    quantize(h, M, H, cfg_.hadamard);
    linear_q(L.sh_gate, g_, M);
    linear_q(L.sh_up, u_, M);
    launch_silu_mul(g_, u_, m_, (size_t)M * L.sh_gate.n, st_);
    linear(L.sh_down, m_, sh, M, cfg_.hadamard);
    if (L.sh_router) launch_gate_sigmoid_w(f32w_, h, L.sh_router, M, H, sg_, st_);
}

void Engine::shared_expert_add(const LayerW& L, __half* y, int M) {
    const int H = cfg_.hidden;
    __half* sh = M <= MOE_ROWS ? moe_y16_ : bexp_y_;
    if (!L.sh_router) launch_add(y, sh, (size_t)M * H, st_);
    else launch_add_gated(y, sh, sg_, M, H, st_);
}

// one expert on n gathered rows of h: gate / up (GEMM) -> SiLU * up -> down, weighted scatter-add into moe_out_
void Engine::run_expert(const uint8_t* slot, const int* rows, const float* w, int n, const __half* h) {
    const int H = cfg_.hidden, Ie = cfg_.moe_inter, g = cfg_.moe_group;
    const long long* o = cfg_.slot_offs;
    launch_gather_rows(h, rows, n, H, bh_, st_);
    quantize(bh_, n, H, false);
    launch_qlinear(4, qa_, qxs_, qasum_, (const uint32_t*)(slot + o[0]), (const __half*)(slot + o[1]),
                   (const __half*)(slot + o[2]), nullptr, g_, n, Ie, H, g, st_);
    launch_qlinear(4, qa_, qxs_, qasum_, (const uint32_t*)(slot + o[3]), (const __half*)(slot + o[4]),
                   (const __half*)(slot + o[5]), nullptr, u_, n, Ie, H, g, st_);
    launch_silu_mul(g_, u_, m_, (size_t)n * Ie, st_);
    quantize(m_, n, Ie, false);
    launch_qlinear(4, qa_, qxs_, qasum_, (const uint32_t*)(slot + o[6]), (const __half*)(slot + o[7]),
                   (const __half*)(slot + o[8]), nullptr, bexp_y_, n, H, Ie, g, st_);
    launch_scatter_add_weighted(moe_out_, bexp_y_, rows, w, n, H, st_);
}

// Prompt path (S >= moe_batch_min_ rows): route every row at once, then each touched expert once over all its rows on
// the GPU. GPU layers read their resident slots; CPU layers stream each expert's CPU layout over PCIe (double buffered:
// expert j+1 is copied while expert j computes) and convert it to the slot format on the GPU.
void Engine::report_stream(FILE* f) {
    if (!copy_t0_) return;
    CK(cudaDeviceSynchronize());
    float a = 0, b = 0;
    CK(cudaEventElapsedTime(&a, pass_t0_, copy_t0_));
    CK(cudaEventElapsedTime(&b, pass_t0_, copy_t1_));
    fprintf(f, "  expert stream: %zu copies of %.2f MB, started at %.0f ms, last copy done at %.0f ms (%.2f GB/s over its "
            "span)\n", jobs_.size(), expert_raw_bytes_ / 1048576.0, a, b,
            jobs_.size() * expert_raw_bytes_ / 1e9 / ((b - a) / 1e3));
}

int Engine::layer_index(const LayerW& L) const { return (int)(&L - layers_.data()); }

// engine.h: one layer's block alone. The input goes where forward's norm leaves it (h_), the block runs as forward
// calls it, and the pending one-row job is flushed and joined here instead of at the next layer's head: the same
// kernels on the same buffers in the same order. A batched pass streams every layer's experts in layer order from
// the first MoE layer on (ring_start), so batched calls come as whole passes: that layer first, the others in order.
Engine::MoeDebug Engine::debug_moe_layer(int layer, const std::vector<uint16_t>& rows, int S) {
    const int H = cfg_.hidden, k = cfg_.experts_per_tok;
    // checked on this family only (the block on rows the test chooses); the shipped families are tested through forward
    if (!q35_) throw std::runtime_error("debug_moe_layer: the qwen3_5_moe test entry (CARTHAGE_Q35_LAYOUT=1) only");
    if (layer < 0 || layer >= cfg_.layers || !layers_[layer].router)
        throw std::runtime_error("debug_moe_layer: not a MoE layer");
    if (S < 1 || S > max_rows_ || rows.size() != (size_t)S * H)
        throw std::runtime_error("debug_moe_layer: 1..max_rows rows of hidden fp16 values");
    const LayerW& L = layers_[layer];
    int first = 0;
    while (!layers_[first].router) ++first;
    CK(cudaMemcpyAsync(h_, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice, st_));
    CK(cudaStreamSynchronize(st_));  // rows is the caller's pageable memory
    if (S >= moe_batch_min_) {  // N5 G593 (i): any other order is refused here, by name
        if (layer != first && layer != dbg_next_)
            throw std::runtime_error("debug_moe_layer: a batched call out of pass order (layer " +
                                     std::to_string(layer) + "): a pass starts at the first MoE layer, " +
                                     std::to_string(first) + ", and takes the others in order, nothing between");
        if (layer == first) ring_start();
        int next = layer + 1;
        while (next < cfg_.layers && !layers_[next].router) ++next;
        dbg_next_ = next < cfg_.layers ? next : -1;
    } else {
        dbg_next_ = -1;  // a row-wise call ends the batched pass
    }
    moe_block(L, h_, S);
    hg1_flush();
    CK(cudaStreamSynchronize(st_));
    MoeDebug out;
    out.y.resize((size_t)S * H);
    CK(cudaMemcpy(out.y.data(), y_, out.y.size() * 2, cudaMemcpyDeviceToHost));
    if (S <= MOE_ROWS || S >= moe_batch_min_) {  // between the two the route buffers hold the last sub-chunk only
        out.ids.resize((size_t)S * k);
        out.w.resize((size_t)S * k);
        CK(cudaMemcpy(out.ids.data(), ridx_, out.ids.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out.w.data(), rw_, out.w.size() * 4, cudaMemcpyDeviceToHost));
    }
    return out;
}

uint64_t Engine::expert_block_fnv(int layer) const {
    if (layer < 0 || layer >= cfg_.layers || !layers_[layer].cpu_raw)
        throw std::runtime_error("expert_block_fnv: not a layer with host experts");
    return fnv1a64(layers_[layer].cpu_raw, (size_t)cfg_.num_experts * expert_raw_bytes_);
}

// queue every expert of every CPU MoE layer in execution order and start copying (the copy engine then runs ahead of
// the compute, across attention and GPU-resident layers, as far as the ring allows)
void Engine::ring_start() {
    hg1_flush();  // G359: a pending one-row job may still replace cache blocks; the table below is the pass's
    jobs_.clear();
    next_issue_ = next_consume_ = 0;
    if (!ring_n_) return;
    for (int li = 0; li < cfg_.layers; ++li)
        if (layers_[li].router && layers_[li].gpu_slot0 < 0)
            for (int e = 0; e < cfg_.num_experts; ++e)  // a block resident in the NE1 cache is read there, not streamed
                if (!ne1_ || ne1_tab_h_[(size_t)li * cfg_.num_experts + e] < 0) jobs_.emplace_back(li, e);
    for (int b = 0; b < ring_n_; ++b) CK(cudaEventRecord(ring_free_[b], st_));
    if (moe_prof_on_) {
        if (!copy_t0_) { CK(cudaEventCreate(&copy_t0_)); CK(cudaEventCreate(&copy_t1_)); CK(cudaEventCreate(&pass_t0_)); }
        CK(cudaEventRecord(copy_t0_, cst_));
        CK(cudaEventRecord(pass_t0_, st_));
    }
    ring_issue();
}

void Engine::ring_issue() {
    while (next_issue_ < jobs_.size() && next_issue_ < next_consume_ + ring_n_) {
        const size_t q = next_issue_++;
        const int b = (int)(q % ring_n_);
        const auto [li, e] = jobs_[q];
        CK(cudaStreamWaitEvent(cst_, ring_free_[b], 0));
        CK(cudaMemcpyAsync(ring_raw_ + (size_t)b * expert_raw_bytes_, layers_[li].cpu_raw + (size_t)e * expert_raw_bytes_,
                           expert_raw_bytes_, cudaMemcpyHostToDevice, cst_));
        CK(cudaEventRecord(ring_ready_[b], cst_));
        if (moe_prof_on_ && next_issue_ == jobs_.size()) CK(cudaEventRecord(copy_t1_, cst_));
    }
}

// G366 d: n pieces (forward's group; one outside a group) share the layer's experts: each piece is routed and
// bucketed into its own buffers (use_piece), then every expert is waited for and converted once and run for each piece
// that routed rows to it. A piece's launches, inputs and order are those of its own pass.
void Engine::use_piece(int p) {
    const Piece& c = pc_[p];
    x_ = c.x; h_ = c.h; y_ = c.y; moe_out_ = c.moe_out; brow_ = c.brow; bw_ = c.bw;
    rows_dev_ = c.rows; ids_ = (int32_t*)rows_dev_; slot_ = rows_dev_ + max_rows_; pos_ = rows_dev_ + 2 * max_rows_;
    emb_qw_dev_ = c.emb_qw; emb_sc_dev_ = c.emb_sc;
    rows_contiguous_ = c.contiguous; long_rows_ = c.long_rows;
}

void Engine::moe_block_batch(const LayerW& L, const __half* const* hs, int n, int S) {
    hg1_flush();  // F1: a pending one-row job never crosses a batched layer (no-op when nothing is pending)
    const int H = cfg_.hidden, E = cfg_.num_experts, k = cfg_.experts_per_tok, Ie = cfg_.moe_inter, g = cfg_.moe_group;
    auto sel = [&](int p) {
        if (!grp_n_) return;
        use_piece(p);
        S = pc_[p].S;
    };
    if ((int)pstart_.size() < n) pstart_.resize(n);
    std::vector<int> fill;
    for (int p = 0; p < n; ++p) {
        sel(p);
        if (!launch_moe_route_w(f32w_, hs[p], L.router, S, E, H, k, cfg_.norm_topk, cfg_.routed_scale, probs_, ridx_, rw_, st_))
            throw std::runtime_error("moe_route: unsupported sizes");
        CK(cudaMemcpyAsync(host_ridx_, ridx_, (size_t)S * k * 4, cudaMemcpyDeviceToHost, st_));
        CK(cudaMemcpyAsync(host_rw_, rw_, (size_t)S * k * 4, cudaMemcpyDeviceToHost, st_));
        auto t0 = std::chrono::steady_clock::now();
        // also ends the previous piece's bucket copies: the pinned host_brow_ / host_bw_ are rewritten below
        CK(cudaStreamSynchronize(st_));
        moe_prof_[0] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        moe_prof_[3] += 1;
        std::vector<int>& start = pstart_[p];
        start.assign(E + 1, 0);
        fill.assign(E, 0);
        for (int i = 0; i < S * k; ++i) ++start[host_ridx_[i] + 1];
        for (int e = 0; e < E; ++e) start[e + 1] += start[e];
        for (int r = 0; r < S; ++r)  // rows ascending within each expert
            for (int j = 0; j < k; ++j) {
                const int e = host_ridx_[r * k + j], q = start[e] + fill[e]++;
                host_brow_[q] = r;
                host_bw_[q] = host_rw_[r * k + j];
            }
        CK(cudaMemcpyAsync(brow_, host_brow_, (size_t)S * k * 4, cudaMemcpyHostToDevice, st_));
        CK(cudaMemcpyAsync(bw_, host_bw_, (size_t)S * k * 4, cudaMemcpyHostToDevice, st_));
        CK(cudaMemsetAsync(moe_out_, 0, (size_t)S * H * 4, st_));
    }
    auto routed = [&](int e) {  // some piece routed rows to expert e
        for (int p = 0; p < n; ++p) if (pstart_[p][e + 1] > pstart_[p][e]) return true;
        return false;
    };
    auto run = [&](const uint8_t* slot, int e) {
        for (int p = 0; p < n; ++p) {
            const std::vector<int>& start = pstart_[p];
            if (start[e + 1] == start[e]) continue;
            sel(p);
            run_expert(slot, brow_ + start[e], bw_ + start[e], start[e + 1] - start[e], hs[p]);
        }
    };
    cudaEvent_t pe[4] = {};
    if (moe_prof_on_) {
        for (auto& e : pe) CK(cudaEventCreate(&e));
        CK(cudaEventRecord(pe[0], st_));
    }
    if (L.gpu_slot0 >= 0) {
        for (int e = 0; e < E; ++e) if (routed(e)) run(expert_buf_ + (size_t)(L.gpu_slot0 + e) * cfg_.slot_bytes, e);
    } else {
        // consume this layer's jobs in order: every expert of the layer not resident in the NE1 cache was queued
        // (routing was unknown then); a resident block has the same bytes in the cache (no promotion during a pass:
        // only one-row calls replace blocks, and ring_start flushed the last one)
        const long long* o = cfg_.slot_offs;
        const int li = layer_index(L);
        int conv = 0;
        for (int e = 0; e < E; ++e) {
            const int rb = ne1_ ? ne1_tab_h_[(size_t)li * E + e] : -1;
            const bool use = routed(e);
            if (rb >= 0 && !use) continue;
            int b = -1;
            if (rb < 0) {
                const size_t q = next_consume_++;
                if (q >= jobs_.size() || jobs_[q] != std::make_pair(li, e))
                    throw std::runtime_error("MoE stream out of order");
                b = (int)(q % ring_n_);
            }
            if (use) {
                if (b >= 0) CK(cudaStreamWaitEvent(st_, ring_ready_[b], 0));
                const uint8_t* raw = b >= 0 ? ring_raw_ + (size_t)b * expert_raw_bytes_
                                            : ne1_cache_ + (size_t)rb * expert_raw_bytes_;
                uint8_t* slot = stage_slot_[conv ^= 1];
                for (int p3 = 0; p3 < 3; ++p3) {  // CPU layout -> slot format (lossless)
                    const int K = p3 < 2 ? H : Ie, N = p3 < 2 ? Ie : H;
                    launch_cpu_to_gpu_w4(raw + raw_off_[p3], (const __half*)(raw + raw_off_[3 + 2 * p3]),
                                         moe_sym_ ? nullptr : (const __half*)(raw + raw_off_[4 + 2 * p3]), N, K, K / g,
                                         (int32_t*)(slot + o[3 * p3]), (__half*)(slot + o[3 * p3 + 1]),
                                         (__half*)(slot + o[3 * p3 + 2]), st_);
                }
                if (b >= 0) CK(cudaEventRecord(ring_free_[b], st_));  // the raw slot is free once converted
                run(slot, e);
            } else {
                CK(cudaStreamWaitEvent(st_, ring_ready_[b], 0));  // untouched: release after its copy landed
                CK(cudaEventRecord(ring_free_[b], st_));
            }
            ring_issue();
        }
    }
    if (moe_prof_on_) CK(cudaEventRecord(pe[1], st_));
    for (int p = 0; p < n; ++p) {
        sel(p);
        launch_f32_to_f16(moe_out_, y_, (size_t)S * H, st_);
    }
    if (moe_prof_on_) CK(cudaEventRecord(pe[2], st_));
    for (int p = 0; p < n && L.sh_gate.n; ++p) {
        sel(p);
        shared_expert(L, hs[p], y_, S);
    }
    if (moe_prof_on_) {
        CK(cudaEventRecord(pe[3], st_));
        CK(cudaEventSynchronize(pe[3]));
        float a = 0, b = 0;
        CK(cudaEventElapsedTime(&a, pe[0], pe[1]));
        CK(cudaEventElapsedTime(&b, pe[2], pe[3]));
        moe_prof_[L.gpu_slot0 >= 0 ? 4 : 5] += a;
        moe_prof_[6] += b;
        for (auto& e : pe) cudaEventDestroy(e);
    }
}



// NE1 cache: (layer, expert) blocks in the CPU layout, copied from the host experts. Placement: CARTHAGE_NE1_PLACEMENT
// = a file of "layer expert" lines in priority order (MOE6's popularity lists), else whole layers from the last one
// down (today's GPU-layer set). Any placement gives the same output (the cache only moves work to the GPU).
void Engine::ne1_setup() {
    // FOUND_ISSUES B6: the GPU expf port (kernels/carthage_ne1.cu) was validated bit-for-bit against glibc 2.39's expf on
    // all 2^32 inputs (test_ne1_expf); NE1's placement invariance (a resident expert == the CPU expert, bit for bit)
    // holds only for that libm - on another glibc say so instead of silently diverging
    if (strcmp(gnu_get_libc_version(), "2.39") != 0)
        fprintf(stderr, "ne1 warning: glibc %s, the GPU expf port was validated against 2.39 - re-run native/test_ne1_expf "
                        "before trusting NE1 placement invariance on this machine\n", gnu_get_libc_version());
    const int E = cfg_.num_experts, k = cfg_.experts_per_tok, H = cfg_.hidden, I = cfg_.moe_inter;
    const int NL = (int)layers_.size();
    ne1_tab_h_.assign((size_t)NL * E, -1);
    ne1_layer_n_.assign(NL, 0);
    for (const LayerW& L : layers_) ne1_routers_ += L.router != nullptr;
    auto env_pos = [](const char* name, const char* e, int def) {
        if (!e || !*e) return def;
        char* end = nullptr;
        const long v = strtol(e, &end, 10);
        if (*end || v < 1 || v > 1000000) throw std::runtime_error(std::string(name) + "='" + e + "': expected 1..1000000");
        return (int)v;
    };
    ne1_margin_ = env_pos("CARTHAGE_NE1_MARGIN", std::getenv("CARTHAGE_NE1_MARGIN"), ne1_margin_);
    ne1_half_life_ = env_pos("CARTHAGE_NE1_HALF_LIFE", std::getenv("CARTHAGE_NE1_HALF_LIFE"), ne1_half_life_);
    ne1_cand_.reserve(k); ne1_promo_.reserve(k);  // ne1_plan runs while the GPU waits on the flag: no allocation there
    auto al = [this](void** p, size_t b) {
        CK(cudaMalloc(p, std::max<size_t>(b, 256)));
        ne1_alloc_.push_back(std::max<size_t>(b, 256));
    };
    al((void**)&ne1_cache_, 0);  // empty until ne1_fit: no layer has a resident expert, no kernel reads it
    al((void**)&ne1_tab_, ne1_tab_h_.size() * 4);
    CK(cudaMemcpy(ne1_tab_, ne1_tab_h_.data(), ne1_tab_h_.size() * 4, cudaMemcpyHostToDevice));
    const size_t S = (size_t)MOE_ROWS * k, KM = S * std::max(H, I);  // the slots of one <= 16-row pass (G356 c)
    al((void**)&ne1_a_, KM); al((void**)&ne1_xs_, KM / 64 * 4); al((void**)&ne1_as_, KM / 64 * 4);
    al((void**)&ne1_g_, S * I * 4); al((void**)&ne1_u_, S * I * 4); al((void**)&ne1_y_, S * H * 4);
    CK(cudaHostAlloc((void**)&ne1_hy_, S * H * 4, cudaHostAllocDefault));
    CK(cudaEventCreateWithFlags(&ne1_ev_, cudaEventDisableTiming));
    CK(cudaDeviceSynchronize());  // G399: the table has landed before a launch on st_
}

void Engine::ne1_fit(long long nblk, uint8_t* slab, int floor) {
    const int E = cfg_.num_experts, NL = (int)layers_.size();
    const bool adapt = env_flag("CARTHAGE_NE1_ADAPT", true) && nblk > 0;  // G359 (engine.h)
    std::vector<std::pair<int, int>> want;
    if (const char* pf = std::getenv("CARTHAGE_NE1_PLACEMENT")) {
        std::ifstream f(pf);
        if (!f) throw std::runtime_error(std::string("NE1 placement file: ") + pf);
        int ln = 0;
        for (std::string line; std::getline(f, line);) {  // exactly "layer expert" per non-empty line (Codex r2 #4)
            ++ln;
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            std::istringstream a(line);
            int l, e;
            std::string rest;
            if (!(a >> l >> e) || (a >> rest))
                throw std::runtime_error("NE1 placement: line " + std::to_string(ln) + " is not 'layer expert'");
            if (l < 0 || l >= NL || !layers_[l].router || e < 0 || e >= E)
                throw std::runtime_error("NE1 placement: bad pair " + std::to_string(l) + " " + std::to_string(e));
            want.push_back({l, e});
        }
    } else {
        for (int l = NL - 1; l >= 0; --l)
            if (layers_[l].router)
                for (int e = 0; e < E; ++e) want.push_back({l, e});
    }
    std::vector<int> tab(ne1_tab_h_.size(), -1), layer_n(NL, 0);
    int n = 0;
    for (auto [l, e] : want) {
        if (n >= nblk - floor) break;
        if (tab[(size_t)l * E + e] >= 0) continue;  // a duplicate line
        tab[(size_t)l * E + e] = slab ? (int)nblk - 1 - n : n;  // G380 b: the slab's blocks fill from the top
        ++n;
        layer_n[l] += 1;
    }
    const int cap = adapt ? (int)nblk : n;  // adaptive: the whole budget, the blocks past n are filled in use
    std::vector<uint32_t> cnt(adapt ? tab.size() : 0, 0);  // every host allocation before the device state changes
    std::vector<int> owner(adapt ? cap : 0, -1);
    for (size_t id = 0; id < tab.size() && adapt; ++id)
        if (tab[id] >= 0) owner[tab[id]] = (int)id;
    size_t free_b, total_b;
    CK(cudaMemGetInfo(&free_b, &total_b));
    if (!slab && (size_t)cap * expert_raw_bytes_ > free_b)  // G360: by name, not a raw out of memory (the blocks it would hold)
        throw std::runtime_error("expert budget: " + std::to_string(cap) + " blocks (" +
                                 std::to_string((size_t)cap * expert_raw_bytes_ >> 20) + " MiB) exceed the " +
                                 std::to_string(free_b >> 20) + " MiB free on the device after the engine's other "
                                 "allocations (lower CARTHAGE_EXPERT_GPU_MB)");
    uint8_t* cache = slab;
    if (!slab) CK(cudaMalloc((void**)&cache, std::max<size_t>((size_t)cap * expert_raw_bytes_, 256)));
    // from here nothing throws before the engine's state is whole again (G360: a failed fit leaves the empty cache)
    cudaError_t st = cudaSuccess;
    for (int l = 0; l < NL && st == cudaSuccess; ++l)
        for (int e = 0; e < E && st == cudaSuccess; ++e)
            if (const int b = tab[(size_t)l * E + e]; b >= 0)
                st = cudaMemcpy(cache + (size_t)b * expert_raw_bytes_, layers_[l].cpu_raw + (size_t)e * expert_raw_bytes_,
                                expert_raw_bytes_, cudaMemcpyHostToDevice);
    if (st == cudaSuccess) st = cudaMemcpy(ne1_tab_, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice);
    if (st != cudaSuccess) {
        cudaMemcpy(ne1_tab_, ne1_tab_h_.data(), ne1_tab_h_.size() * 4, cudaMemcpyHostToDevice);  // the old (empty) table
        if (!slab) cudaFree(cache);
        throw std::runtime_error(std::string("NE1 cache upload: ") + cudaGetErrorString(st));
    }
    cudaFree(ne1_cache_);
    ne1_cache_ = cache;
    if (!slab) ne1_alloc_[0] = std::max<size_t>((size_t)cap * expert_raw_bytes_, 256);
    ne1_tab_h_.swap(tab);
    ne1_layer_n_.swap(layer_n);
    ne1_adapt_ = adapt;
    ne1_static_n_ = adapt ? 0 : n;
    ne1_cnt_.swap(cnt);
    ne1_owner_.swap(owner);
    cudaDeviceSynchronize();  // G399: the blocks and the table have landed before a launch on st_ (nothing throws here)
    fprintf(stderr, "NE1: %d expert blocks (%.1f MiB) resident over %d layers\n", n, n * expert_raw_bytes_ / 1048576.0,
            (int)std::count_if(ne1_layer_n_.begin(), ne1_layer_n_.end(), [](int c) { return c > 0; }));
    if (n < nblk && !adapt)  // FOUND_ISSUES #4: a placement file shorter than the budget leaves VRAM unused - never silently
        fprintf(stderr, "ne1 warning: the placement lists %d distinct pairs, the budget holds %lld blocks - %lld blocks "
                        "(%.1f MiB) of the expert budget stay unused\n", n, nblk, nblk - n,
                (nblk - n) * expert_raw_bytes_ / 1048576.0);
}

// ---- N5 G380 b (engine.h): the elastic boundary between the KV and the expert cache
int Engine::ne1_floor_for(int cap) const {
    const size_t kv = kv_pos_bytes() * (size_t)cap;
    return kv <= kv_off0_ ? 0 : (int)((kv - kv_off0_ + expert_raw_bytes_ - 1) / expert_raw_bytes_);
}

void Engine::kv_place() {
    const size_t buf = (size_t)cfg_.kv_heads * kv_cap_ * cfg_.head_dim * 2;  // today's order: K then V of each layer
    for (size_t i = 0, j = 0; i < kc_.size(); ++i) {  // j: the caches in layer order (none on a DeltaNet layer)
        if (!has_kv(i)) continue;
        kc_[i] = (__half*)(kv_slab_ + 2 * j * buf);
        vc_[i] = (__half*)(kv_slab_ + (2 * j + 1) * buf);
        ++j;
    }
    kc_bytes_ = vc_bytes_ = buf;
}

int Engine::kv_step() const {
    int step = 1024;  // positions (FIXES G394: chosen, not measured); the tests cross boundaries with a small one
    if (const char* s = std::getenv("CARTHAGE_KV_STEP")) step = atoi(s);
    return step;
}

bool Engine::kv_slab_scope() const {
    const int step = kv_step();
    bool windows = false;
    for (int w : cfg_.windows) windows |= w > 0;
    // the scope: the fitted adaptive cache, the fp16 KV of one slot, no graph (a captured graph bakes kc_ and the
    // stride; MoE engines capture none), no scratch sized by max_len (O19 / O20). tools/carthage_cost/moe.py fit_state
    // mirrors it
    return !(kv_slab_ || !env_flag("CARTHAGE_KV_ELASTIC", true) || !env_flag("CARTHAGE_NE1_ADAPT", true) ||
             std::getenv("CARTHAGE_NE1_PLACEMENT") || n_slots_ != 1 || kv8_ || kv8_sim_ || cfg_.kv_lora_rank ||
             windows || o19_ || o20_ || !graphs_.empty() || step < 1 || step >= max_len_);
}

bool Engine::kv_slab_eligible(long long nblk) const {  // a cache that does not hold every expert
    return kv_slab_scope() && nblk >= 1 && nblk < (long long)ne1_routers_ * cfg_.num_experts;
}

bool Engine::kv_slab_fit(long long nblk) {
    if (!kv_slab_eligible(nblk)) return false;
    const long long all = (long long)ne1_routers_ * cfg_.num_experts;
    const int step = kv_step();
    const size_t B = expert_raw_bytes_, pos_b = kv_pos_bytes(), fixed = kc_bytes_;
    const size_t bytes = pos_b * (size_t)max_len_ + (size_t)nblk * B;  // what the fixed layout holds at this budget
    const auto fixed_layout = [&] {  // back to one zeroed buffer per cache; kv_dead_ until every buffer is back
        kc_bytes_ = vc_bytes_ = fixed;
        kv_cap_ = max_len_;
        kv_dead_ = true;
        for (auto* v : {&kc_, &vc_})
            for (size_t i = 0; i < v->size(); ++i) {
                __half*& q = (*v)[i];
                q = nullptr;
                if (!has_kv(i)) continue;
                CK(cudaMalloc(&q, fixed)); CK(cudaMemset(q, 0, fixed));
            }
        CK(cudaDeviceSynchronize());  // G399: zeroed before a launch on st_
        kv_dead_ = false;
    };
    for (auto* v : {&kc_, &vc_})
        for (__half*& q : *v) { cudaFree(q); q = nullptr; }  // no pass has run (expert_fit): they hold zeros
    uint8_t* slab = nullptr;
    if (cudaMalloc((void**)&slab, bytes) != cudaSuccess) {
        cudaGetLastError();
        fprintf(stderr, "KV: the device refused one slab of %zu MiB, the fixed layout stays\n", bytes >> 20);
        fixed_layout();
        return false;
    }
    // the rows are not zeroed: every row is written before a kernel reads it (T is clamped to pos + 1)
    kv_slab_ = slab; kv_slab_bytes_ = bytes;
    kv_step_ = kv_cap_ = step;
    kv_top_ = 0;
    const long long P = std::min<long long>(all, (long long)((bytes - pos_b * (size_t)step) / B));
    kv_off0_ = (bytes - (size_t)P * B) / 256 * 256;  // the blocks keep cudaMalloc's alignment
    ne1_floor_ = ne1_floor_for(kv_cap_);
    kv_place();
    try {
        ne1_fit(P, kv_slab_ + kv_off0_, ne1_floor_);
    } catch (...) {
        cudaFree(kv_slab_);
        kv_slab_ = nullptr;
        kv_slab_bytes_ = kv_off0_ = 0;
        ne1_floor_ = 0;
        fixed_layout();
        throw;
    }
    fprintf(stderr, "KV: elastic in steps of %d positions, %lld expert blocks at %d positions, %lld at %d\n", step,
            P - ne1_floor_, kv_cap_, P - std::min<long long>(P, ne1_floor_for(max_len_)), max_len_);
    return true;
}

void Engine::kv_resize(int cap, int live) {
    if (hg1_L_ || !ne1_promo_.empty()) throw std::runtime_error("kv_resize: an expert job is pending");
    const auto t0 = std::chrono::steady_clock::now();
    const int E = cfg_.num_experts, old = kv_cap_, P = (int)ne1_owner_.size();
    const size_t hb = (size_t)cfg_.head_dim * 2, items = (size_t)kv_layers_ * 2 * cfg_.kv_heads, n = (size_t)live * hb;
    try {
        CK(cudaDeviceSynchronize());  // nothing reads the cache or the rows while they move
        // item it = one (buffer, kv head): live rows at it * stride. A chunk no longer than the item's shift never
        // overlaps its own source, and the order keeps every unmoved item whole: growth runs from the last item
        // and each item's end (new start >= every earlier item's old end), a shrink from the first and its start
        if (cap > old) {
            const int nf = std::min(ne1_floor_for(cap), P);
            bool evicted = false;
            for (int b = ne1_floor_; b < nf; ++b) {
                const int id = ne1_owner_[b];
                if (id < 0) continue;
                ne1_tab_h_[id] = -1;  // its count stays: the policy may bring it back into another block
                --ne1_layer_n_[id / E];
                ne1_owner_[b] = -1;
                ++kv_evicted_;
                evicted = true;
            }
            ne1_floor_ = nf;
            if (evicted)  // on st_ like the moves: a pageable copy returns once staged, not once it has landed
                CK(cudaMemcpyAsync(ne1_tab_, ne1_tab_h_.data(), ne1_tab_h_.size() * 4, cudaMemcpyHostToDevice, st_));
            for (size_t it = items - 1; it >= 1; --it) {
                const size_t shift = it * (size_t)(cap - old) * hb;
                uint8_t* s = kv_slab_ + it * (size_t)old * hb;
                for (size_t o = n; o > 0;) {
                    const size_t c = std::min(o, shift);
                    o -= c;
                    CK(cudaMemcpyAsync(s + shift + o, s + o, c, cudaMemcpyDeviceToDevice, st_));
                }
            }
            ++kv_grows_;
        } else {
            for (size_t it = 1; it < items; ++it) {
                const size_t shift = it * (size_t)(old - cap) * hb;
                uint8_t* s = kv_slab_ + it * (size_t)old * hb;
                for (size_t o = 0; o < n;) {
                    const size_t c = std::min(n - o, shift);
                    CK(cudaMemcpyAsync(s - shift + o, s + o, c, cudaMemcpyDeviceToDevice, st_));
                    o += c;
                }
            }
            ne1_floor_ = std::min(ne1_floor_for(cap), P);  // the freed blocks are empty: the policy takes them first
            ++kv_shrinks_;
        }
        // G397: the moves are queued on the compute stream. A device-to-device cudaMemcpy returns before the copy
        // is done and the default stream does not order it against st_, so the next pass read rows not yet moved
        CK(cudaStreamSynchronize(st_));
    } catch (...) {
        kv_dead_ = true;
        throw;
    }
    kv_cap_ = cap;
    kv_place();
    kv_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Engine::kv_reserve(long long need, bool request_start) {
    if (kv_dead_) throw std::runtime_error("the KV was lost in a failed resize or fit: reload the engine");
    if (!kv_slab_) return;
    const long long step = kv_step_;
    const int want = (int)std::min<long long>(max_len_, (std::max(need, 1LL) + step - 1) / step * step);
    if (!request_start) {  // inside a request: growth only, every row a pass of this request wrote moves
        if (want > kv_cap_) kv_resize(want, std::min(kv_top_, kv_cap_));
        return;
    }
    kv_top_ = lens_[0];  // the rows past the committed length are rewritten before they are read
    const int roomy = (int)std::min<long long>(max_len_, want + step);  // a shrink leaves one step for the reply
    if (want > kv_cap_) kv_resize(want, lens_[0]);
    else if (roomy < kv_cap_) kv_resize(roomy, lens_[0]);
}

void Engine::kv_state(long long out[6]) const {
    out[0] = kv_slab_ != nullptr;
    out[1] = kv_cap_;
    out[2] = ne1_adapt_ ? (long long)ne1_owner_.size() - ne1_floor_ : (long long)ne1_static_n_;
    out[3] = kv_grows_; out[4] = kv_shrinks_; out[5] = kv_evicted_;
}

}  // namespace carthage
