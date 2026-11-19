// dense / MLA forward, graphs, logits, prefill / step / greedy APIs (MOD1 pure-move split of native/engine.cu, 2026-10-12)
#include "engine_internal.h"
#include "digest.h"
#include "sampling.h"
#include "trace.h"
#include <cxxabi.h>
#include <new>
#include <thread>

namespace carthage {

void Engine::xdet_mark(const char* stage, int layer, const __half* x, size_t n) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(st_, &cs));
    if (cs != cudaStreamCaptureStatusNone) return;  // a captured graph never carries a hash launch (Codex xdet r1 #1)
    if ((int)xdet_marks_.size() >= xdet_cap_) { ++xdet_dropped_; return; }
    launch_xdet_hash(x, n, xdet_dev_ + xdet_marks_.size(), st_);
    xdet_marks_.emplace_back(layer, stage);
}

void Engine::xdet_begin(int cap) {
    if (cap < 1) throw std::invalid_argument("xdet_begin: cap must be positive");
    if (cap != xdet_cap_) {
        if (xdet_dev_) CK(cudaFree(xdet_dev_));
        xdet_dev_ = nullptr;
        xdet_cap_ = 0;
        CK(cudaMalloc(&xdet_dev_, (size_t)cap * sizeof(unsigned long long)));
        xdet_cap_ = cap;
    }
    CK(cudaMemsetAsync(xdet_dev_, 0, (size_t)cap * sizeof(unsigned long long), st_));
    xdet_marks_.clear();
    xdet_dropped_ = 0;
}

std::vector<std::tuple<int, std::string, uint64_t>> Engine::xdet_end(int* dropped) {
    std::vector<std::tuple<int, std::string, uint64_t>> out;
    if (!xdet_dev_) throw std::runtime_error("xdet_end: no trace was begun");
    std::vector<unsigned long long> h(xdet_marks_.size());
    if (!h.empty()) CK(cudaMemcpyAsync(h.data(), xdet_dev_, h.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    for (size_t i = 0; i < h.size(); ++i) out.emplace_back(xdet_marks_[i].first, xdet_marks_[i].second, h[i]);
    if (dropped) *dropped = xdet_dropped_;
    CK(cudaFree(xdet_dev_));
    xdet_dev_ = nullptr;
    xdet_cap_ = 0;
    xdet_marks_.clear();
    return out;
}

void Engine::debug_half(const char* stage, int layer, const __half* x, size_t n) {
    if (xdet_prefill_) xdet_mark(stage, layer, x, n);  // N5 E52: async, in stream order; the path is unchanged
    if (!stage_debug_) return;
    LAUNCH_CHECK();
    hg1_flush();
    std::vector<__half> host(n);
    CK(cudaMemcpyAsync(host.data(), x, n * sizeof(__half), cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    uint64_t hash = 1469598103934665603ull;
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(host.data());
    for (size_t i = 0; i < n * sizeof(__half); ++i) { hash ^= raw[i]; hash *= 1099511628211ull; }
    size_t finite = 0, nan = 0, inf = 0;
    double sum = 0.0, l2 = 0.0;
    float lo = INFINITY, hi = -INFINITY;
    for (__half h : host) {
        const float v = __half2float(h);
        if (std::isnan(v)) { ++nan; continue; }
        if (!std::isfinite(v)) { ++inf; continue; }
        ++finite; sum += v; l2 += (double)v * v; lo = std::min(lo, v); hi = std::max(hi, v);
    }
    const int written = fprintf(stage_debug_,
            "{\"record\":\"tensor\",\"seq\":%llu,\"layer\":%d,\"stage\":\"%s\",\"dtype\":\"f16\","
            "\"count\":%zu,\"finite\":%zu,\"nan\":%zu,\"inf\":%zu,\"min\":%.9g,\"max\":%.9g,"
            "\"mean\":%.12g,\"l2\":%.12g,\"fnv64\":\"%016llx\"}\n",
            (unsigned long long)stage_debug_seq_++, layer, stage, n, finite, nan, inf,
            finite ? lo : 0.f, finite ? hi : 0.f, finite ? sum / finite : 0.0, std::sqrt(l2),
            (unsigned long long)hash);
    if (written < 0 || fflush(stage_debug_) != 0) throw std::runtime_error("failed to write stage-debug tensor record");
    if (nan || inf) throw std::runtime_error(std::string("non-finite values after stage ") + stage);
}

void Engine::debug_quant(const char* stage, uint32_t dump_stage, int layer, const int32_t* a, const float* xs,
                         const int32_t* asum, int S, int K) {
    constexpr int CHUNK = 64;
    const bool write_dump = quant_dump_ && dump_stage != 0;
    if (!stage_debug_ && !write_dump) return;
    if (!stage || S < 1 || K < CHUNK || K % CHUNK || dump_stage > 2)
        throw std::runtime_error("invalid quantized-stage dump shape");
    LAUNCH_CHECK();
    hg1_flush();
    const size_t code_bytes = (size_t)S * K;
    const size_t nchunks = code_bytes / CHUNK;
    std::vector<int8_t> codes(code_bytes);
    std::vector<float> scales(nchunks);
    std::vector<int32_t> sums(nchunks);
    CK(cudaMemcpyAsync(codes.data(), a, code_bytes, cudaMemcpyDeviceToHost, st_));
    CK(cudaMemcpyAsync(scales.data(), xs, nchunks * sizeof(float), cudaMemcpyDeviceToHost, st_));
    CK(cudaMemcpyAsync(sums.data(), asum, nchunks * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    size_t bad_sums = 0, bad_scales = 0, zero_scales = 0;
    int code_lo = 127, code_hi = -128;
    float scale_lo = INFINITY, scale_hi = -INFINITY;
    for (int8_t q : codes) { code_lo = std::min(code_lo, (int)q); code_hi = std::max(code_hi, (int)q); }
    for (size_t c = 0; c < nchunks; ++c) {
        int32_t sum = 0;
        for (int j = 0; j < CHUNK; ++j) sum += codes[c * CHUNK + j];
        bad_sums += sum != sums[c];
        bad_scales += !std::isfinite(scales[c]) || scales[c] < 0.f;
        zero_scales += scales[c] == 0.f;
        if (std::isfinite(scales[c])) {
            scale_lo = std::min(scale_lo, scales[c]);
            scale_hi = std::max(scale_hi, scales[c]);
        }
    }
    auto hash_bytes = [](const void* p, size_t n) {
        uint64_t h = 1469598103934665603ull;
        const uint8_t* q = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= q[i]; h *= 1099511628211ull; }
        return h;
    };
    if (stage_debug_) {
        const int written = fprintf(stage_debug_,
                "{\"record\":\"quant\",\"seq\":%llu,\"layer\":%d,\"stage\":\"%s\","
                "\"dtype\":\"i8_per64\",\"rows\":%d,\"width\":%d,\"code_count\":%zu,"
                "\"chunk_count\":%zu,\"code_min\":%d,\"code_max\":%d,\"scale_min\":%.9g,"
                "\"scale_max\":%.9g,\"zero_scales\":%zu,\"bad_scales\":%zu,\"sum_mismatches\":%zu,"
                "\"codes_fnv64\":\"%016llx\",\"scales_fnv64\":\"%016llx\",\"sums_fnv64\":\"%016llx\"}\n",
                (unsigned long long)stage_debug_seq_++, layer, stage, S, K, code_bytes, nchunks, code_lo, code_hi,
                nchunks && std::isfinite(scale_lo) ? scale_lo : 0.f,
                nchunks && std::isfinite(scale_hi) ? scale_hi : 0.f, zero_scales, bad_scales, bad_sums,
                (unsigned long long)hash_bytes(codes.data(), codes.size()),
                (unsigned long long)hash_bytes(scales.data(), scales.size() * sizeof(float)),
                (unsigned long long)hash_bytes(sums.data(), sums.size() * sizeof(int32_t)));
        if (written < 0 || fflush(stage_debug_) != 0)
            throw std::runtime_error("failed to write stage-debug quant record");
    }
    if (bad_sums || bad_scales)
        throw std::runtime_error(std::string("corrupt quantized state after stage ") + stage);
    if (!write_dump) return;
    // Little-endian v1 record: magic, version, sequence, stage (1=MLP input, 2=down input), signed layer bits,
    // rows, K, chunks/row, code bytes, scale/sum count; then int8 codes, fp32 scales, and int32 sums.
    const uint32_t hdr[10] = {0x51443841u, 1u, (uint32_t)quant_dump_seq_++, dump_stage, (uint32_t)layer,
                              (uint32_t)S, (uint32_t)K, (uint32_t)(K / CHUNK), (uint32_t)code_bytes,
                              (uint32_t)nchunks};
    if (fwrite(hdr, sizeof(uint32_t), 10, quant_dump_) != 10 ||
        fwrite(codes.data(), 1, code_bytes, quant_dump_) != code_bytes ||
        fwrite(scales.data(), sizeof(float), nchunks, quant_dump_) != nchunks ||
        fwrite(sums.data(), sizeof(int32_t), nchunks, quant_dump_) != nchunks)
        throw std::runtime_error("failed to write quantized-stage record");
    if (fflush(quant_dump_) != 0) throw std::runtime_error("failed to flush quantized-stage record");
}

void Engine::rollback(int slot, int n, const void* src) {
    if (slot < 0 || slot >= n_slots_ || n < 0 || n > lens_[slot]) throw std::runtime_error("bad rollback");
    if (src) {  // N35 stage 6 P1: the state the slot had at n; a load that throws leaves the length and a torn slot
        if (!dn_layers_) throw std::runtime_error("rollback with a state: the model has no recurrent state");
        state_load(slot, src);
    } else if (dn_layers_) {  // N35 P6: the recurrent state is the whole prefix folded: no way back but 0
        if (n && n != lens_[slot])
            throw std::runtime_error("rollback to " + std::to_string(n) + " of " + std::to_string(lens_[slot]) +
                                     ": a slot with recurrent state (Gated DeltaNet) goes back to 0 only");
        if (!n) dn_zero(slot);  // also at length 0: a fresh sequence starts from zero (runtime/engine.py layer())
    }
    // N35 stage 6 P2 (GridSnap's identity): 0 starts a new sequence; below the length, the rows from n on are written
    // again after this (a new K / V epoch); the cold rows stop at n
    if (!n) new_sequence(slot);
    else if (n < lens_[slot]) ++kv_epoch_[slot];
    cold_[slot] = std::min(cold_[slot], n);
    lens_[slot] = n;
    // N5 G423: the rows above n are dead (rewritten before they are read), so a later elastic growth need not move
    // them (kv_resize moves [0, min(kv_top_, kv_cap_))); one slot only: kv_top_ is the elastic slab's (G380 b)
    if (n_slots_ == 1) kv_top_ = std::min(kv_top_, n);
}

std::pair<float*, size_t> Engine::dn_span(int layer, int slot, bool window) const {
    check_slot(slot);
    if (layer < 0 || layer >= (int)dn_s_.size() || !dn_s_[layer])
        throw std::runtime_error("layer " + std::to_string(layer) + " has no recurrent state");
    const size_t n = (window ? dn_win_bytes_ : dn_s_bytes_) / 4 / n_slots_;
    return {(window ? dn_win_[layer] : dn_s_[layer]) + (size_t)slot * n, n};
}

// A slot's S and conv window on every DeltaNet layer, zeroed on the compute stream (after the passes queued on it)
void Engine::dn_zero(int slot) {
    // TEST ONLY (N35 P10, the mutants of tests/test_q35_serving_state.py): CARTHAGE_TEST_FAULT=dn_keep_state or
    // dn_keep_window leaves S or the conv window as the last sequence left it, the stale state a reset must not keep;
    // dn_zero_throw:N throws in the Nth call after its first memset (N5 G593 (h), tests/test_native_q35_tiny.py)
    static const char* const fault = std::getenv("CARTHAGE_TEST_FAULT");
    static const long throw_at = fault && !std::strncmp(fault, "dn_zero_throw:", 14) ? std::atol(fault + 14) : 0;
    static long calls = 0;
    const bool fail = throw_at && ++calls == throw_at;
    const int kept = !fault ? -1 : !std::strcmp(fault, "dn_keep_state") ? 0 : !std::strcmp(fault, "dn_keep_window") ? 1 : -1;
    if (!torn_.empty()) torn_[slot] = 1;  // torn until every memset is issued: a zeroing that throws leaves it so
    for (size_t i = 0; i < dn_s_.size(); ++i)
        for (const bool window : {false, true}) {
            if (!dn_s_[i] || (int)window == kept) continue;
            const auto [p, n] = dn_span((int)i, slot, window);
            CK(cudaMemsetAsync(p, 0, n * 4, st_));
            if (fail) throw std::runtime_error("test fault: dn_zero_throw");
        }
    if (!torn_.empty()) torn_[slot] = 0;  // every memset issued: the state is whole again (forward's Torn)
}

// TEST ONLY (N35 stage 6 P1, tests/test_q35_snapshots.py): a CARTHAGE_TEST_FAULT value of the state block, which may
// be joined to a SITE:N one with a comma. Returns the text after "name:" ("" for the bare name), nullptr if absent.
const char* state_fault(const char* name) {
    const size_t len = std::strlen(name);
    for (const char* p = std::getenv("CARTHAGE_TEST_FAULT"); p;) {
        const size_t n = std::strcspn(p, ",");
        if (n >= len && !std::strncmp(p, name, len) && (n == len || p[len] == ':')) return n == len ? "" : p + len + 1;
        p = p[n] ? p + n + 1 : nullptr;
    }
    return nullptr;
}

// A slot's DeltaNet buffers to dst or from src (one of the two), on the compute stream, one sync (none with sync false:
// the caller orders the copies, stage 6 P2's snap_copy). TEST ONLY mutants and fault (CARTHAGE_TEST_FAULT), whole
// copies only: state_skip_window, a load leaves the windows as they are;
// state_skip_layer, a save skips the first DeltaNet layer; state_keep_torn, a load leaves the slot torn; state_slot0,
// every copy on slot 0's buffers; state_extra_sync, a sync after each copy; state_no_cleanup, a throw returns without
// waiting for the copies queued; state_load_throw:N, the Nth step of the process's loads (each copy, then the sync)
// throws in its place
void Engine::dn_copy(int slot, int layer, bool window, void* dst, const void* src, bool sync) {
    static const bool skip_window = state_fault("state_skip_window"), skip_layer = state_fault("state_skip_layer"),
                      keep_torn = state_fault("state_keep_torn"), slot0 = state_fault("state_slot0"),
                      extra_sync = state_fault("state_extra_sync"), no_cleanup = state_fault("state_no_cleanup");
    static const char* const throw_arg = state_fault("state_load_throw");
    static const long throw_at = throw_arg ? std::atol(throw_arg) : 0;
    static long steps = 0;
    check_slot(slot);
    if (!dst == !src) throw std::runtime_error("dn_copy: one of dst and src");
    const bool whole = layer < 0, load = whole && src;
    const auto step = [&] {
        if (load && throw_at && ++steps == throw_at) throw std::runtime_error("test fault: state_load_throw");
    };
    try {
        if (load && !torn_.empty()) torn_[slot] = 1;  // torn from the first copy until the sync completes
        size_t off = 0;
        bool first = true;
        for (size_t i = 0; i < dn_s_.size(); ++i) {
            if (!dn_s_[i] || (!whole && (int)i != layer)) continue;
            for (const bool w : {false, true}) {
                if (!whole && w != window) continue;
                const auto [p, n] = dn_span((int)i, whole && slot0 ? 0 : slot, w);
                if (!(whole && (src ? w && skip_window : first && skip_layer))) {
                    step();
                    if (dst) CK(cudaMemcpyAsync(static_cast<char*>(dst) + off, p, n * 4, cudaMemcpyDeviceToHost, st_));
                    else CK(cudaMemcpyAsync(p, static_cast<const char*>(src) + off, n * 4, cudaMemcpyHostToDevice, st_));
                    if (whole && extra_sync) CK(cudaStreamSynchronize(st_));
                }
                off += n * 4;
            }
            first = false;
        }
        step();
        if (sync) CK(cudaStreamSynchronize(st_));  // the host bytes are the caller's
        if (load && !torn_.empty() && !keep_torn) torn_[slot] = 0;  // every byte is on the device: whole again
    } catch (...) {
        // no queued copy outlives the call; the error thrown is the first one
        if (!(whole && no_cleanup)) (void)cudaStreamSynchronize(st_);
        throw;
    }
}

// The block's host bytes must be page-locked (cudaMallocHost / cudaHostRegister): a copy to or from pageable memory is
// synchronous to the host, so the one-sync contract holds only on pinned bytes. P3's host snapshot store allocates
// each whole buffer with cudaMallocHost for this reason. Checked before the slot is marked: the first and the last
// byte (a buffer registered on its first page only is refused). Not covered: a range pinned at both ends with
// unpinned pages in its middle (two registrations around a gap); its copy fails with the slot left torn.
static void require_pinned(const void* p, size_t bytes, const char* what) {
    for (const char* b : {static_cast<const char*>(p), static_cast<const char*>(p) + bytes - 1}) {
        cudaPointerAttributes a{};
        const cudaError_t e = cudaPointerGetAttributes(&a, b);
        if (e != cudaSuccess) (void)cudaGetLastError();  // a query: no error left behind for the next call
        if (e != cudaSuccess || a.type != cudaMemoryTypeHost)
            throw std::runtime_error(std::string(what) + ": the host buffer is not page-locked (cudaMallocHost or "
                                     "cudaHostRegister) over its whole range");
    }
}

void Engine::state_save(int slot, void* dst) {
    if (!dn_layers_) throw std::runtime_error("state_save: the model has no recurrent state");
    check_slot(slot);
    if (!torn_.empty() && torn_[slot])  // a failed pass left the state ahead of the length: a snapshot of it would be a mixed state
        throw std::runtime_error("state_save: slot " + std::to_string(slot) + " is torn (a pass or a load failed "
                                 "midway); reset the slot first");
    require_pinned(dst, state_bytes(), "state_save");
    dn_copy(slot, -1, false, dst, nullptr);
}

void Engine::state_load(int slot, const void* src) {
    if (!dn_layers_) throw std::runtime_error("state_load: the model has no recurrent state");
    require_pinned(src, state_bytes(), "state_load");
    dn_copy(slot, -1, false, nullptr, src);
}

// N35 stage 6 P2: one layer's part of a grid snapshot, queued on the compute stream after the piece's mixer on that
// layer: its S and window into the piece's staging block at the layer's offset (state_save's layout), no sync. After
// the last DeltaNet layer's copies the staging buffer's event is recorded: the host takes the bytes once it has
// completed (snap_settle). TEST ONLY (CARTHAGE_TEST_FAULT): snap_extra_sync, a sync per snapshot; snap_copy_throw:N,
// the Nth copy of a layer before the last DeltaNet one is queued behind a 300 ms host sleep and the pass then throws
// (Codex P2 item 1: copies in flight, no event recorded); snap_hold, the event left to prefill_rows (after the group).
static void CUDART_CB snap_sleep(void* ms) { std::this_thread::sleep_for(std::chrono::milliseconds((intptr_t)ms)); }

void Engine::snap_copy(int piece, int layer) {
    static const bool extra_sync = state_fault("snap_extra_sync"), hold = state_fault("snap_hold");
    static const char* const throw_arg = state_fault("snap_copy_throw");
    static const long throw_at = throw_arg ? std::atol(throw_arg) : 0;
    static long early = 0;
    const bool fault = layer != snap_last_dn_ && throw_at && ++early == throw_at;
    if (fault) CK(cudaLaunchHostFunc(st_, snap_sleep, (void*)(intptr_t)300));
    const int b = snap_of_[piece];
    char* const dst = snap_stage_[b] + snap_off_[layer];
    dn_copy(snap_slot_, layer, false, dst, nullptr, false);
    dn_copy(snap_slot_, layer, true, dst + dn_s_bytes_ / n_slots_, nullptr, false);
    if (fault) throw std::runtime_error("test fault: snap_copy_throw");
    if (layer != snap_last_dn_ || hold) return;
    CK(cudaEventRecord(snap_ev_[b], st_));
    snap_rec_[b] = 1;
    if (extra_sync) CK(cudaStreamSynchronize(st_));
}

// Takes the pending snapshots, in position order, whose copies have ended: the event of each queried, never waited
// for unless `wait` (take_grid_snapshots, or the next call over records nobody took), then counted in snap_waits_.
// A block whose event is not recorded yet (its pass still queuing) stops the sweep. Transactional per snapshot (Codex
// round 3 item 2): the record is built whole (its 65.9 MB state copy may throw), then published, and only then is its
// block freed together with its pending record erased; a throw leaves that snapshot pending and its block owned.
// TEST ONLY (CARTHAGE_TEST_FAULT): snap_assign_throw:N, std::bad_alloc in place of the Nth state copy of the process;
// snap_harvest_eager, the round 2 order (the block freed before the copy, the pending records erased at the end).
void Engine::snap_settle(bool wait) {
    static const bool eager = state_fault("snap_harvest_eager");
    static const char* const throw_arg = state_fault("snap_assign_throw");
    static const long throw_at = throw_arg ? std::atol(throw_arg) : 0;
    static long copies = 0;
    size_t done = 0;  // the mutant's processed entries
    while (done < snap_pend_.size()) {
        SnapPend& p = snap_pend_[done];
        if (!snap_rec_[p.block]) break;
        const cudaError_t q = cudaEventQuery(snap_ev_[p.block]);
        if (q == cudaErrorNotReady) {
            if (!wait) break;
            ++snap_waits_;
            CK(cudaEventSynchronize(snap_ev_[p.block]));
        } else {
            CK(q);
        }
        if (eager) snap_busy_[p.block] = snap_rec_[p.block] = 0;
        GridSnap r;
        r.call = p.call; r.slot = p.slot; r.pos = p.pos; r.grid = p.grid; r.gen = p.gen; r.kv_epoch = p.kv_epoch;
        if (throw_at && ++copies == throw_at) throw std::bad_alloc();
        r.state.assign(snap_stage_[p.block], snap_stage_[p.block] + state_bytes());
        r.ids = p.ids;
        r.hash = fnv1a64(r.ids.data(), r.ids.size() * 4);
        grid_snaps_.push_back(std::move(r));
        if (eager) {
            ++done;
            continue;
        }
        snap_busy_[p.block] = snap_rec_[p.block] = 0;
        snap_pend_.erase(snap_pend_.begin());
    }
    snap_pend_.erase(snap_pend_.begin(), snap_pend_.begin() + (long)done);
}

// A call that throws or is stopped: every copy of this call into an owned block has ended before the block is freed,
// by its event when each of them has one, else (a pass that threw between its first and its last DeltaNet layer) by
// a sync of the compute stream; this call's records are dropped. Earlier calls' staged snapshots stay owned and
// deliverable. TEST ONLY (CARTHAGE_TEST_FAULT): snap_keep, the records kept; snap_discard_event, the events only (the
// first version: an unrecorded event does not wait).
void Engine::snap_discard() {
    static const bool keep = state_fault("snap_keep"), event_only = state_fault("snap_discard_event");
    bool unrecorded = false;
    for (const SnapPend& p : snap_pend_)
        if (p.call == snap_call_) unrecorded |= !snap_rec_[p.block];
    if (unrecorded && !event_only) {
        (void)cudaStreamSynchronize(st_);
    } else {
        for (const SnapPend& p : snap_pend_)
            if (p.call == snap_call_) (void)cudaEventSynchronize(snap_ev_[p.block]);
    }
    for (const SnapPend& p : snap_pend_)
        if (p.call == snap_call_) snap_busy_[p.block] = snap_rec_[p.block] = 0;
    std::fill(snap_of_.begin(), snap_of_.end(), -1);
    if (keep) return;
    const uint64_t call = snap_call_;
    snap_pend_.erase(std::remove_if(snap_pend_.begin(), snap_pend_.end(),
                                    [call](const SnapPend& p) { return p.call == call; }),
                     snap_pend_.end());
    grid_snaps_.erase(std::remove_if(grid_snaps_.begin(), grid_snaps_.end(),
                                     [call](const GridSnap& r) { return r.call == call; }),
                      grid_snaps_.end());
}

// Codex round 4 item 1: the 2g staging bound needs each layer's MoE routing sync between groups; a model with a layer
// without MoE could fill every block within one request, so it is refused by name (every DeltaNet family shipped, KAT,
// has MoE on every layer). TEST ONLY (CARTHAGE_TEST_FAULT): snap_no_moe, the check sees no MoE layer;
// snap_no_moe_check, the check skipped.
void Engine::set_grid_snapshots(bool on) {
    static const bool pretend = state_fault("snap_no_moe"), skip = state_fault("snap_no_moe_check");
    const bool all_moe = !pretend && std::all_of(layers_.begin(), layers_.end(),
                                                 [](const LayerW& L) { return L.router != nullptr; });
    if (on && !all_moe && !skip)
        throw std::runtime_error("grid snapshots: refused unless every layer has MoE (the staging bound relies on "
                                 "each MoE layer's routing sync between groups)");
    grid_snaps_on_ = on;
}

// Never waits (Codex round 2 item 1): the records whose copies have ended; the rest stay staged and owned
// (grid_snapshots_pending, wait_grid_snapshots). TEST ONLY (CARTHAGE_TEST_FAULT): snap_take_wait, it waits for them.
std::vector<Engine::GridSnap> Engine::take_grid_snapshots() {
    static const bool take_wait = state_fault("snap_take_wait");
    snap_settle(take_wait);
    std::vector<GridSnap> r;
    r.swap(grid_snaps_);
    return r;
}

std::vector<float> Engine::dn_get(int layer, int slot, bool window) {
    std::vector<float> v(dn_span(layer, slot, window).second);
    dn_copy(slot, layer, window, v.data(), nullptr);
    return v;
}

void Engine::dn_set(int layer, int slot, bool window, const std::vector<float>& v) {
    const size_t n = dn_span(layer, slot, window).second;
    if (v.size() != n) throw std::runtime_error("dn_set: " + std::to_string(n) + " floats expected");
    dn_copy(slot, layer, window, nullptr, v.data());
}

void Engine::debug_set_len(int slot, int n) {
    check_slot(slot);
    if (n < 0 || n > max_len_) throw std::runtime_error("debug_set_len: length out of range");
    lens_[slot] = n;
}

std::vector<Engine::LayerBytes> Engine::layer_bytes() const {
    std::vector<LayerBytes> out(cfg_.layers);
    for (int i = 0; i < cfg_.layers; ++i) {
        if (kc_[i]) out[i].k = kc_bytes_;
        if (vc_[i]) out[i].v = vc_bytes_;
        if (!dn_s_.empty() && dn_s_[i]) { out[i].state = dn_s_bytes_; out[i].window = dn_win_bytes_; }
    }
    return out;
}

std::vector<size_t> Engine::dn_scratch_bytes() const {
    if (!dn_layers_) return {};
    const size_t R = max_rows_, vh = cfg_.dn_value_heads, z = vh * cfg_.dn_value_dim;
    const size_t qkv = 2 * (size_t)cfg_.dn_key_heads * cfg_.dn_key_dim + z;
    return {R * qkv * 2, R * qkv * 4, R * z * 2, R * vh * 4, R * vh * 4, R * z * 4, R * z * 2};
}

// N35 P8: the Gated DeltaNet mixer (runtime/engine.py deltanet_mix; dispatch.json mixer.deltanet, dn.*). Convention a:
// INT8 activations into the three projections, fp16 out of them; the gates, the conv, the state and the gated norm
// in fp32. The kernels take a slot's rows of the pass in order, token by token, except the step's whole grid chunks
// in a pass of one slot at consecutive positions (rows_contiguous_: N5 G614 b, mixer.deltanet.chunked).
void Engine::dn_mixer(const LayerW& L, int li, int S) {
    const int H = cfg_.hidden, KH = cfg_.dn_key_heads, DK = cfg_.dn_key_dim, VH = cfg_.dn_value_heads;
    const int DV = cfg_.dn_value_dim;
    quantize(h_, S, H, cfg_.hadamard);  // one quantisation for the q | k | v and the z projections
    if (L.dn_qkv.qh || L.dn_z.qh ||
        !launch_qlinear_pair(L.dn_qkv.bits, L.dn_z.bits, qa_, qxs_, qasum_, L.dn_qkv.qw, L.dn_qkv.scales,
                             L.dn_qkv.offsets, L.dn_qkv.bias, dn_pre_, L.dn_qkv.n, L.dn_z.qw, L.dn_z.scales,
                             L.dn_z.offsets, L.dn_z.bias, dn_z_, L.dn_z.n, S, L.dn_qkv.k, L.dn_z.k, L.dn_qkv.group,
                             L.dn_z.group, st_)) {
        linear_q(L.dn_qkv, dn_pre_, S);
        linear_q(L.dn_z, dn_z_, S);
    }
    launch_dn_gates(h_, L.dn_a, L.dn_b, L.dn_A_log, L.dn_dt_bias, S, VH, H, dn_beta_, dn_decay_, st_);
    // neither refuses here: the load checked both (dn_refusal), so the window never advances without the state
    if (!launch_dn_conv(dn_pre_, L.dn_conv, dn_win_[li], slot_, dn_c_, S, KH, DK, VH, DV, cfg_.dn_conv, st_) ||
        !launch_dn_step(dn_c_, dn_beta_, dn_decay_, dn_s_[li], slot_, rows_contiguous_ ? pos_ : nullptr, dn_out_, S, KH,
                        DK, VH, DV, st_))
        throw std::runtime_error("qwen3_5_moe: layer " + std::to_string(li) + ": a Gated DeltaNet launch refused "
                                 "after the load's check");
    launch_dn_gated_norm(dn_out_, dn_z_, L.dn_norm, dn_o_, S, VH, DV, cfg_.eps, st_);
    linear(L.dn_out, dn_o_, y_, S, cfg_.hadamard);
}

Engine::DnDebug Engine::dn_debug(int layer, const std::vector<int>& slots, const std::vector<__half>& h) {
    const size_t S = slots.size(), H = cfg_.hidden;
    if (layer < 0 || layer >= cfg_.layers || layers_[layer].mixer != Mixer::DeltaNet)
        throw std::runtime_error("dn_debug: layer " + std::to_string(layer) + " is not a Gated DeltaNet layer");
    if (S == 0 || S > (size_t)max_rows_ || h.size() != S * H)
        throw std::runtime_error("dn_debug: 1 to " + std::to_string(max_rows_) + " rows of " + std::to_string(H) + " values");
    std::vector<int64_t> sl(S);
    for (size_t i = 0; i < S; ++i) { check_slot(slots[i]); sl[i] = slots[i]; }
    CK(cudaMemcpyAsync(slot_, sl.data(), S * 8, cudaMemcpyHostToDevice, st_));
    CK(cudaMemcpyAsync(h_, h.data(), S * H * 2, cudaMemcpyHostToDevice, st_));
    CK(cudaStreamSynchronize(st_));  // sl and h are pageable
    rows_contiguous_ = false;  // no positions staged: the serial step (G614 b's chunked path needs pos_)
    dn_mixer(layers_[layer], layer, (int)S);
    const size_t vh = cfg_.dn_value_heads, z = vh * cfg_.dn_value_dim;
    const size_t qkv = 2 * (size_t)cfg_.dn_key_heads * cfg_.dn_key_dim + z;
    DnDebug d;
    auto get = [&](auto& v, const void* p, size_t n) {
        v.resize(S * n);
        CK(cudaMemcpyAsync(v.data(), p, v.size() * sizeof(v[0]), cudaMemcpyDeviceToHost, st_));
    };
    get(d.pre, dn_pre_, qkv); get(d.z, dn_z_, z); get(d.o, dn_o_, z); get(d.y, y_, H);
    get(d.beta, dn_beta_, vh); get(d.decay, dn_decay_, vh); get(d.c, dn_c_, qkv); get(d.out, dn_out_, z);
    CK(cudaStreamSynchronize(st_));
    LAUNCH_CHECK();
    return d;
}

// q, k and v of a layer on the staged quantisation (qa_ / qxs_ / qasum_) into qp_ / kp_ / vp_, the one selection of
// the dense layer and the gated attention. True when TRI1 took all three in one M = 1 launch (byte-identical);
// otherwise q and k go as a pair where they share bits / group (step 5.2c M1), else as two launches, and v on its own.
bool Engine::qkv(const LayerW& L, int S) {
    if (!L.q.qh && !L.k.qh && !L.v.qh &&
        launch_qlinear_tri(L.q.bits, L.k.bits, L.v.bits, qa_, qxs_, qasum_, L.q.qw, L.q.scales, L.q.offsets, L.q.bias,
                           qp_, L.q.n, L.k.qw, L.k.scales, L.k.offsets, L.k.bias, kp_, L.k.n, L.v.qw, L.v.scales,
                           L.v.offsets, L.v.bias, vp_, L.v.n, S, L.q.k, L.k.k, L.v.k, L.q.group, L.k.group, L.v.group,
                           st_))
        return true;
    if (!launch_qlinear_pair(L.q.bits, L.k.bits, qa_, qxs_, qasum_, L.q.qw, L.q.scales, L.q.offsets, L.q.bias, qp_,
                             L.q.n, L.k.qw, L.k.scales, L.k.offsets, L.k.bias, kp_, L.k.n, S, L.q.k, L.k.k, L.q.group,
                             L.k.group, st_)) {
        linear_q(L.q, qp_, S);
        linear_q(L.k, kp_, S);
    }
    linear_q(L.v, vp_, S);
    return false;
}

// N35 P7: a qwen3_5_moe attention layer's mixer on the S staged rows, x_ in, x_ += o(att * sigmoid(gate)) out.
//   h = RMSNorm(x); q, k, v, gate = W h on one quantisation; per-head RMSNorm of q and k and the rotary over the first
//   rotary_dim of each head, K / V written (one launch); attention; att *= sigmoid(gate); y = O att; x += y
// The path is forced: the fused attention + quantiser launches and ORF1 do not know the gate (dispatch.json attn.gate),
// so the layer takes PA2 above 16 rows at head dim 256 (G614 a, attn.gate.pa2: the gate is applied after it), else
// PA1 above 16 rows, else AS1's attention-only launcher for one row from long_min_pos (G613), else the per-row kernel,
// at any head_dim they accept.
// The gate rows land in qp_, free once the writer has rotated q into q_.
void Engine::gated_attention(int li, int S) {
    const LayerW& L = layers_[li];
    const int H = cfg_.hidden, NH = cfg_.heads, KVH = cfg_.kv_heads, D = cfg_.head_dim;
    const int R = cfg_.rotary_dim ? cfg_.rotary_dim : D;
    const float scale = cfg_.attn_scale > 0.f ? cfg_.attn_scale : (float)(1.0 / std::sqrt((double)D));
    // the layer's tensors, f32_norms and a window without local rotary tables are checked at load (engine_load.cu),
    // the head size too: the attention launchers' refusal below is not reached, and a throw would tear the slot (Torn)
    const int window = cfg_.windows.empty() ? 0 : cfg_.windows[li];
    debug_half("layer_input", li, x_, (size_t)S * H);
    launch_rms_norm_w(f32w_, x_, L.in_norm, h_, S, H, cfg_.eps, st_);
    quantize(h_, S, H, cfg_.hadamard);
    qkv(L, S);
    launch_rope_kv_norm_f32(qp_, kp_, vp_, reinterpret_cast<const float*>(L.q_norm),
                            reinterpret_cast<const float*>(L.k_norm), cfg_.eps,
                            reinterpret_cast<const float*>(rope_cos_), reinterpret_cast<const float*>(rope_sin_), slot_,
                            pos_, q_, kc_[li], vc_[li], S, NH, KVH, D, R, kv_cap_, kv1_, st_);
    linear_q(L.q_gate, qp_, S);  // still the layer input's quantisation
    if (!(D == 256 && pa2_ && launch_prefill_attention_pa2(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH, KVH, kv_cap_, D,
                                                           scale, window, cfg_.attn_softcap, kv1_, rows_contiguous_, st_)) &&
        !(pa1_ && (kv1_ ? launch_prefill_attention_kv1 : launch_prefill_attention)(q_, kc_[li], vc_[li], slot_, pos_, att_, S,
                                                                                   NH, KVH, kv_cap_, D, scale, window, cfg_.attn_softcap, st_)) &&
        !(as1_ && long_rows_ && kv1_ && launch_decode_attention_as1(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH, KVH, kv_cap_, D,
                                                                    scale, window, cfg_.attn_softcap, AS1_PARTS, as1_scr_, as1_cnt_, st_)) &&  // G613
        !(kv1_ ? launch_decode_attention_kv1 : launch_decode_attention_ext)(q_, kc_[li], vc_[li], slot_, pos_, att_, S,
                                                                           NH, KVH, kv_cap_, D, scale, window, cfg_.attn_softcap, st_))
        throw std::runtime_error("qwen3_5_moe: unsupported head_dim");
    launch_attn_gate(att_, qp_, (size_t)S * NH * D, st_);
    debug_half("attention", li, att_, (size_t)S * NH * D);
    linear(L.o, att_, y_, S, cfg_.hadamard);
    debug_half("attention_projection", li, y_, (size_t)S * H);
    launch_add(x_, y_, (size_t)S * H, st_);
    debug_half("attention_residual", li, x_, (size_t)S * H);
}

Engine::AttentionRows Engine::debug_attention(int layer, int slot, int start, const std::vector<uint16_t>& x) {
    check_slot(slot);
    const size_t H = (size_t)cfg_.hidden, QO = (size_t)cfg_.heads * cfg_.head_dim;
    if (!q35_ || layer < 0 || layer >= cfg_.layers || layers_[layer].mixer != Mixer::Attention)
        throw std::runtime_error("debug_attention: a qwen3_5_moe attention layer expected");
    if (x.empty() || x.size() % H) throw std::runtime_error("debug_attention: x must be [rows, hidden]");
    const size_t S = x.size() / H;
    std::vector<int64_t> pos(S);
    for (size_t i = 0; i < S; ++i) pos[i] = start + (int64_t)i;
    stage_rows(std::vector<int32_t>(S, 0), std::vector<int64_t>(S, slot), pos);  // checks the rows and the positions
    CK(cudaMemcpyAsync(x_, x.data(), x.size() * 2, cudaMemcpyHostToDevice, st_));
    CK(cudaStreamSynchronize(st_));  // x is pageable and the caller's
    gated_attention(layer, (int)S);
    AttentionRows out{std::vector<uint16_t>(S * QO), std::vector<uint16_t>(S * H), std::vector<uint16_t>(S * H)};
    CK(cudaMemcpyAsync(out.att.data(), att_, out.att.size() * 2, cudaMemcpyDeviceToHost, st_));
    CK(cudaMemcpyAsync(out.y.data(), y_, out.y.size() * 2, cudaMemcpyDeviceToHost, st_));
    CK(cudaMemcpyAsync(out.x.data(), x_, out.x.size() * 2, cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    LAUNCH_CHECK();
    return out;
}

// rot: block-Hadamard rotation of the input (Hadamard-quantized models: every layer linear; never the head)
void Engine::quantize(const __half* x, int S, int K, bool rot) {
    launch_quantize_per_token_rot(x, qa_, qxs_, qasum_, S, K, rot, st_);
}

void Engine::linear_q(const Linear& L, __half* y, int S) { linear_q(L, y, S, qa_, qxs_, qasum_); }

// U06d-3: the same GEMV on another quantised activation buffer (qa2_ / qxs2_ / qasum2_)
void Engine::linear_q(const Linear& L, __half* y, int S, const int32_t* a, const float* xs, const int32_t* asum) {
    if (L.qh) {  // 5.2d: W5 / W6
        launch_qlinear_hb(L.bits, a, xs, asum, L.qw, L.qh, L.scales, L.offsets, L.bias, y, S, L.n, L.k, L.group, st_);
        return;
    }
    launch_qlinear(L.bits, a, xs, asum, L.qw, L.scales, L.offsets, L.bias, y, S, L.n, L.k, L.group, st_);
}

void Engine::linear(const Linear& L, const __half* x, __half* y, int S, bool rot) {
    quantize(x, S, L.k, rot);
    linear_q(L, y, S);
}

// Mirrors CarthageEngine._forward (rows path): embed -> per layer [RMSNorm, q/k/v on one quantization, (q/k norm),
// RoPE + KV write, per-row attention (window / soft-cap), x += o(att) (branch norm, residual scale), RMSNorm,
// gate/up on one quantization, SiLU|GELU * up, x += down(m)] -> final norm -> lm_head. Rows are staged in
// ids_/slot_/pos_. The Llama layout takes exactly the original sequence of kernels (bit-exact with the oracle).
void Engine::forward(int S, bool last_only, bool produce_logits) {
    LAUNCH_CHECK();
    // N35 P11: a pass that throws between two layers has advanced the earlier layers' recurrent state and conv
    // window while the slot's length stays, and a retry would advance them twice. Its slots are torn until
    // reset() / rollback(slot, 0) zeroes them (dn_zero); stage_rows refuses a torn slot by name. K / V need
    // nothing: the rows above the length are rewritten before they are read.
    struct Torn {
        Engine& e;
        const int live = std::uncaught_exceptions();
        ~Torn() {
            if (std::uncaught_exceptions() <= live) return;
            for (size_t i = 0; i < e.pass_slots_.size(); ++i)
                if (e.pass_slots_[i]) e.torn_[i] = 1;
        }
    } torn{*this};
    head_argmax_ran_ = false;  // head() sets it when the fused head wrote argmax_
    // An enabled one-row fusion that its launcher refuses would silently measure the unfused path: say so
    // once per engine and fusion (single-row passes only; prefill legitimately uses the multi-row kernels).
    auto refused = [&](const char* what, unsigned bit) {
        if (S != 1 || (warned_fallbacks_ & bit)) return;
        warned_fallbacks_ |= bit;
        fprintf(stderr, "carthage: %s is enabled but its launcher refused this model/shape; the unfused path runs\n", what);
    };
    const int H = cfg_.hidden, NH = cfg_.heads, KVH = cfg_.kv_heads, D = cfg_.head_dim, I = cfg_.intermediate;
    const float scale = cfg_.attn_scale > 0.f ? cfg_.attn_scale : (float)(1.0 / std::sqrt((double)D));
    // G366 d: a group of P staged pieces (prefill_rows) runs layer by layer, piece after piece, so the pieces share
    // each layer's expert stream. A piece's launches are those of its own pass, on its own buffers (engine.h Piece);
    // piece p + 1 reads the KV rows piece p wrote in the same layer, queued before it on the one compute stream.
    const int P = grp_n_ ? grp_n_ : 1;
    if (cfg_.num_experts && S >= moe_batch_min_) {
        ring_start();  // prompt pass: start streaming CPU-layer experts now
        moe_passes_ += P;
        ++moe_streams_;
    }
    bool add_pending = false;  // F2b below
    int cur = 0;
    auto piece = [&](int p) {  // the launches that follow are piece p's
        if (!grp_n_) return;
        pc_[cur].pending = add_pending;
        cur = p;
        use_piece(p);
        S = pc_[p].S;
        add_pending = pc_[p].pending;
    };
    for (int pi = 0; pi < P; ++pi) {
        piece(pi);
        if (embed_host_)  // the pass's gathered columns (stage_rows): same kernel, same values, V = S
            launch_embed_w8(emb_qw_dev_, emb_sc_dev_, emb_iota_, x_, S, H, S, embed_.group, st_);
        else
            embed_.qh ? launch_embed_hb(embed_.bits, embed_.qw, embed_.qh, embed_.scales, embed_.offsets, ids_, x_, S, H,
                                        embed_.n, embed_.group, st_)
                      : launch_embed_w8((const int32_t*)embed_.qw, embed_.scales, ids_, x_, S, H, embed_.n, embed_.group, st_);
        if (cfg_.embed_scale != 1.f)  // the Python engine multiplies by the scale as an fp16 tensor
            launch_scale(x_, __half2float(__float2half(cfg_.embed_scale)), (size_t)S * H, st_);
        debug_half("embedding", -1, x_, (size_t)S * H);
    }
    auto dump_x = [&] {
        if (!dump) return;
        hg1_flush();
        std::vector<__half> hb((size_t)S * H);
        CK(cudaMemcpyAsync(hb.data(), x_, hb.size() * 2, cudaMemcpyDeviceToHost, st_));
        CK(cudaStreamSynchronize(st_));
        if (fwrite(hb.data(), 2, hb.size(), dump) != hb.size())
            throw std::runtime_error("failed to write hidden-state dump");
    };
    // F2b: a plain residual add (no output norm, no residual scale) is left PENDING and done by the next
    // norm + quantise launch (add_rms_norm_quant_kernel) when that launch covers the same rows; flush_add() runs it
    // as its own launch wherever anything else reads x_ first. Off under the hidden-state dump (it reads x_).
    auto flush_add = [&] {
        if (add_pending) launch_add(x_, y_, (size_t)S * H, st_);
        add_pending = false;
    };
    auto branch_out = [&](const __half* norm) {  // y_ -> optional output norm, residual scale, x_ += y_
        if (norm) launch_rms_norm(y_, norm, y_, S, H, cfg_.eps, st_);  // fp16 only: refused at load in a f32_norms file
        if (cfg_.residual_scale != 1.f) launch_scale(y_, cfg_.residual_scale, (size_t)S * H, st_);
        if (f2b_ && fuse_nq_ && !dump && !stage_debug_ && !norm && cfg_.residual_scale == 1.f) add_pending = true;
        else launch_add(x_, y_, (size_t)S * H, st_);
    };
    auto norm_quant = [&](const __half* w, bool rot) {  // x_ (+ pending y_) -> RMSNorm h_ + quantise, all S rows
        if (add_pending) {
            if (!(nq1_ && ((nq_ilv_ && launch_add_rms_norm_quant_ilv(x_, y_, w, h_, qa_, qxs_, qasum_, S, H, cfg_.eps, rot, st_)) ||  // U06d-5
                           launch_add_rms_norm_quant_nq1(x_, y_, w, h_, qa_, qxs_, qasum_, S, H, cfg_.eps, rot, st_))))
                launch_add_rms_norm_quant(x_, y_, w, h_, qa_, qxs_, qasum_, S, H, cfg_.eps, rot, st_);
        }
        else launch_rms_norm_quant(x_, w, h_, qa_, qxs_, qasum_, S, H, cfg_.eps, rot, st_);
        add_pending = false;
    };
    // The tail every MoE layer shares, whatever its mixer: x_ += the expert block (+ the gated shared expert) on the
    // post-norm rows hm. In a group the block runs once over the pieces, after every piece's mixer half, and each
    // piece then takes its add.
    auto moe_tail = [&](const LayerW& L, const __half* hm, int pi) {
        if (P > 1) {
            grp_h_[pi] = hm;
            if (pi + 1 < P) return;
            moe_block_batch(L, grp_h_.data(), P, S);
            for (int p = 0; p < P; ++p) {
                piece(p);
                launch_add(x_, y_, (size_t)S * H, st_);
            }
            return;
        }
        moe_block(L, hm, S);
        launch_add(x_, y_, (size_t)S * H, st_);
    };
    // N35 stage 6 P2: a piece taking a grid snapshot (snap_of_, prefill_rows) has this layer's state copied right after
    // its mixer, before the next piece's mixer advances the layer. TEST ONLY (CARTHAGE_TEST_FAULT): snap_after_next,
    // each copy queued after the next piece's mixer instead (the group's last piece, which has none, after its own)
    static const bool after_next = state_fault("snap_after_next");
    const bool snaps = std::any_of(snap_of_.begin(), snap_of_.end(), [](int b) { return b >= 0; });
    auto grid_snap = [&](int li, int pi) {
        if (!snaps) return;
        const int q = after_next ? pi - 1 : pi;
        if (q >= 0 && snap_of_[q] >= 0) snap_copy(q, li);
        if (after_next && pi == P - 1 && snap_of_[pi] >= 0) snap_copy(pi, li);
    };
    bool layer_q_ready = false, final_q_ready = false;
    for (int li = 0; li < cfg_.layers; ++li) {
        const LayerW& L = layers_[li];
        for (int pi = 0; pi < P; ++pi) {  // (the body keeps the layer's indentation: one piece outside a group)
        piece(pi);
        // N35 P6 / P11: a qwen3_5_moe layer: the mixer by the layer's type, then the MoE tail. A DeltaNet layer runs
        // on its recurrent state (dn_s_ / dn_win_), an attention layer on its K / V with the output gate (never the
        // dense attention chain below: dispatch.json has !cfg_.attn_gate on its entries); every other family takes
        // the code below.
        if (L.mixer == Mixer::DeltaNet || cfg_.attn_gate) {  // (the layer's tensors are checked at load)
            dump_x();
            flush_add();
            if (L.mixer == Mixer::DeltaNet) {  // P8: norm, the mixer on the slots' state, residual
                debug_half("layer_input", li, x_, (size_t)S * H);
                launch_rms_norm_w(f32w_, x_, L.in_norm, h_, S, H, cfg_.eps, st_);
                dn_mixer(L, li, S);
                grid_snap(li, pi);
                debug_half("attention_projection", li, y_, (size_t)S * H);
                launch_add(x_, y_, (size_t)S * H, st_);
                debug_half("attention_residual", li, x_, (size_t)S * H);
            } else {
                gated_attention(li, S);  // P7: the same four steps, on the K / V
            }
            launch_rms_norm_w(f32w_, x_, L.post_norm, h_, S, H, cfg_.eps, st_);
            moe_tail(L, h_, pi);
            continue;
        }
        if (cfg_.neox) {  // GPT-NeoX: its own layer (no fused paths; x_ in, x_ out)
            dump_x();
            debug_half("layer_input", li, x_, (size_t)S * H);
            neox_layer(L, li, S, scale);
            if (dt1f_) refused("CARTHAGE_DT1F", 128u);  // Codex c2 #1: the NeoX layer has its own attention
            debug_half("layer_output", li, x_, (size_t)S * H);
            continue;
        }
        const int window = cfg_.windows.empty() ? 0 : cfg_.windows[li];
        const bool local = window && rope_cos_l_;
        dump_x();
        debug_half("layer_input", li, x_, (size_t)S * H);
        const __half* hin = layer_q_ready ? h_ : x_;  // DRF1 may have prepared this layer's input
        bool oq_done = false;    // U06d-1: the attention launch also quantised att_ for o_proj
        bool qdone = layer_q_ready;  // step 5.2b-2 / DRF1: input quantisation is ready
        layer_q_ready = false;
        if (!qdone && L.in_norm && fuse_nq_ && !cfg_.kv_lora_rank) {
            norm_quant(L.in_norm, cfg_.hadamard);
            hin = h_;
            qdone = true;
        } else if (!qdone && (flush_add(), L.in_norm)) {
            launch_rms_norm_w(f32w_, x_, L.in_norm, h_, S, H, cfg_.eps, st_);
            hin = h_;
        }
        bool dt1f_ran = false;  // N5 A1: the FP16 DT1 one-row launch ran (else the opt-in was refused)
        if (cfg_.kv_lora_rank) {  // MLA (runtime/engine.py _mla, kernels/carthage_mla.cu)
            const int R = cfg_.kv_lora_rank, DR = cfg_.qk_rope;
            quantize(hin, S, H, cfg_.hadamard);  // q_a and kv_a share the attention input's quantization
            if (cfg_.q_lora_rank) linear_q(L.q_a, mqa_, S);
            else linear_q(L.q, mq_, S);
            linear_q(L.kv_a, mkv_, S);
            if (cfg_.q_lora_rank) {
                launch_rms_norm(mqa_, L.q_a_norm, mqa_, S, cfg_.q_lora_rank, MLA_NORM_EPS, st_);
                linear(L.q_b, mqa_, mq_, S, cfg_.hadamard);
            }
            CK(cudaMemcpy2DAsync(mc_, (size_t)R * 2, mkv_, (size_t)(R + DR) * 2, (size_t)R * 2, S,
                                 cudaMemcpyDeviceToDevice, st_));
            launch_rms_norm(mc_, L.kv_a_norm, mc_, S, R, MLA_NORM_EPS, st_);
            launch_mla_cache_write(mc_, mkv_, rope_cos_, rope_sin_, slot_, pos_, kc_[li], S, R, DR, kv_cap_,
                                   cfg_.rope_interleave, st_);
            if (!(o20_ && long_rows_ && o20_scratch_ &&  // O20: long-context single row
                  launch_mla_attention_o20(mq_, rope_cos_, rope_sin_, kc_[li], L.w_uk, L.w_uv, slot_, pos_, att_, o20_scratch_,
                                           S, NH, cfg_.qk_nope, DR, cfg_.v_head_dim, R, kv_cap_, scale, cfg_.rope_interleave, st_)) &&
                !launch_mla_attention(mq_, rope_cos_, rope_sin_, kc_[li], L.w_uk, L.w_uv, slot_, pos_, att_, S, NH,
                                      cfg_.qk_nope, DR, cfg_.v_head_dim, R, kv_cap_, scale, cfg_.rope_interleave, st_))
                throw std::runtime_error("MLA: unsupported sizes");
        } else {
            if (!qdone) quantize(hin, S, H, cfg_.hadamard);
            debug_quant("attention_input_quant", 0, li, qa_, qxs_, qasum_, S, H);
            // step 5.2c M1: Q and K in one launch where they share bits / group (same activation, same per-column math)
            // TRW1: tri + the cache writer below in one launch, where the writer would be one of the fused ones
            // (per-head q / k norm or none; KV1 FP16, KV8 or KV8V cache). Not under stage debug: q / k are normalised
            // in place before the projection records would be written.
            const bool head_norm = cfg_.qk_head_norm && !cfg_.qk_norm && (kv8_ || f2c_);
            const bool trw = trw1_ && trw_cnt_ && !stage_debug_ && S == 1 && !L.q.qh && !L.k.qh && !L.v.qh &&
                             (head_norm || (!cfg_.qk_head_norm && !cfg_.qk_norm)) && (kv8_ || kv1_) &&
                             launch_qlinear_tri_rope(L.q.bits, L.k.bits, L.v.bits, qa_, qxs_, qasum_, L.q.qw, L.q.scales,
                                                     L.q.offsets, L.q.bias, qp_, L.q.n, L.k.qw, L.k.scales, L.k.offsets,
                                                     L.k.bias, kp_, L.k.n, L.v.qw, L.v.scales, L.v.offsets, L.v.bias,
                                                     vp_, L.v.n, S, L.q.k, L.k.k, L.v.k, L.q.group, L.k.group,
                                                     L.v.group, head_norm ? L.q_norm : nullptr,
                                                     head_norm ? L.k_norm : nullptr, cfg_.eps,
                                                     local ? rope_cos_l_ : rope_cos_, local ? rope_sin_l_ : rope_sin_,
                                                     slot_, pos_, q_, kc_[li], vc_[li], kv8_ ? ks_[li] : nullptr,
                                                     kv8_ ? vs_[li] : nullptr, NH, KVH, D, kv_cap_,
                                                     !kv8_ ? 0 : kv8v_ ? 2 : 1, trw_cnt_, st_);
            if (trw1_ && !trw) refused("CARTHAGE_TRW1", 64u);
            const bool tri = !trw && qkv(L, S);  // TRI1, else the q / k pair or two launches, then v
            if (!trw && !tri) refused("TRI1 fused q/k/v projection (bits / group / format)", 32u);
            debug_half("q_projection", li, qp_, (size_t)S * L.q.n);
            debug_half("k_projection", li, kp_, (size_t)S * L.k.n);
            debug_half("v_projection", li, vp_, (size_t)S * L.v.n);
            if (trw) {
            } else if (kv8_ && cfg_.qk_head_norm && !cfg_.qk_norm) {  // KV8: per-head q / k norm + RoPE + INT8 cache write
                launch_rope_kv8(qp_, kp_, vp_, L.q_norm, L.k_norm, cfg_.eps, local ? rope_cos_l_ : rope_cos_,
                                local ? rope_sin_l_ : rope_sin_, slot_, pos_, q_, kc_[li], vc_[li], ks_[li], vs_[li], S,
                                NH, KVH, D, kv_cap_, !kv8v_, st_);
            } else if (cfg_.qk_head_norm && !cfg_.qk_norm && f2c_ && D <= 256) {  // F2c: per-head q / k norm in the RoPE launch (Codex: qk_norm wins)
                (kv1_ ? launch_rope_kv_norm_kv1 : launch_rope_kv_norm)(qp_, kp_, vp_, L.q_norm, L.k_norm, cfg_.eps, local ? rope_cos_l_ : rope_cos_,
                                    local ? rope_sin_l_ : rope_sin_, slot_, pos_, q_, kc_[li], vc_[li], S, NH, KVH, D,
                                    kv_cap_, st_);
            } else {
                if (cfg_.qk_norm) {            // over the whole projection
                    launch_rms_norm_w(f32w_, qp_, L.q_norm, qp_, S, NH * D, cfg_.eps, st_);
                    launch_rms_norm_w(f32w_, kp_, L.k_norm, kp_, S, KVH * D, cfg_.eps, st_);
                } else if (cfg_.qk_head_norm) {  // over each head
                    launch_rms_norm_w(f32w_, qp_, L.q_norm, qp_, S * NH, D, cfg_.eps, st_);
                    launch_rms_norm_w(f32w_, kp_, L.k_norm, kp_, S * KVH, D, cfg_.eps, st_);
                }
                if (kv8_)
                    launch_rope_kv8(qp_, kp_, vp_, nullptr, nullptr, cfg_.eps, local ? rope_cos_l_ : rope_cos_,
                                    local ? rope_sin_l_ : rope_sin_, slot_, pos_, q_, kc_[li], vc_[li], ks_[li],
                                    vs_[li], S, NH, KVH, D, kv_cap_, !kv8v_, st_);
                else if (f32w_)  // f32 tables (the loader refuses the local table and the fused writers with them)
                    launch_rope_kv_f32(qp_, kp_, vp_, reinterpret_cast<const float*>(rope_cos_),
                                       reinterpret_cast<const float*>(rope_sin_), slot_, pos_, q_, kc_[li], vc_[li], S, NH,
                                       KVH, D, kv_cap_, kv1_, st_);
                else
                (kv1_ ? launch_rope_kv_kv1 : launch_rope_kv)(qp_, kp_, vp_, local ? rope_cos_l_ : rope_cos_, local ? rope_sin_l_ : rope_sin_, slot_,
                               pos_, q_, kc_[li], vc_[li], S, NH, KVH, D, kv_cap_, st_);
            }
            if (kv8_sim_) launch_kv8_sim(kc_[li], vc_[li], slot_, pos_, S, KVH, D, kv_cap_, kv8_sim_, st_);
            if (kv8_) {  // INT8 cache readers: PA2 for prompt chunks, fused decode + quantiser, else per-row
                const bool done =
                    (pa2_ && launch_prefill_attention_pa2_kv8(q_, kc_[li], vc_[li], ks_[li], vs_[li], slot_, pos_, att_, S, NH,
                                                     KVH, kv_cap_, D, scale, window, cfg_.attn_softcap,
                                                     rows_contiguous_, !kv8v_, st_)) ||
                    (dt1_ && att_qfuse_ && S == 1 && L.o.k == NH * D &&
                     (oq_done = launch_decode_attention_dt1_quant(q_, kc_[li], vc_[li], ks_[li], vs_[li], slot_, pos_,
                                                                  att_, qa_, qxs_, qasum_, S, NH, KVH, kv_cap_, D,
                                                                  scale, window, cfg_.attn_softcap, cfg_.hadamard,
                                                                  !kv8v_, true, long_rows_ ? dt1_parts_long_ : dt1_parts_short_,
                                                                  dt1_scr_, dt1_cnt_, st_))) ||
                    (att_qfuse_ && S == 1 && L.o.k == NH * D &&
                     (oq_done = launch_decode_attention_kv8_quant(q_, kc_[li], vc_[li], ks_[li], vs_[li], slot_, pos_,
                                                                  att_, qa_, qxs_, qasum_, S, NH, KVH, kv_cap_, D,
                                                                  scale, window, cfg_.attn_softcap, cfg_.hadamard,
                                                                  !kv8v_, st_))) ||
                    // DT1R: 2 - 16 decode rows (speculative verify, batches), each bit-identical to one-row DT1
                    (dt1_ && att_qfuse_ && S > 1 && S <= DT1R_MAX_ROWS && L.o.k == NH * D &&
                     launch_decode_attention_dt1_rows(q_, kc_[li], vc_[li], ks_[li], vs_[li], slot_, pos_, att_, S, NH,
                                                      KVH, kv_cap_, D, scale, window, cfg_.attn_softcap, cfg_.hadamard,
                                                      !kv8v_, true, dt1_parts_short_, dt1_parts_long_, long_min_pos_,
                                                      dt1_scr_, dt1_cnt_, st_)) ||
                    launch_decode_attention_kv8(q_, kc_[li], vc_[li], ks_[li], vs_[li], slot_, pos_, att_, S, NH, KVH,
                                                kv_cap_, D, scale, window, cfg_.attn_softcap, !kv8v_, st_);
                if (!done) throw std::runtime_error("KV8: unsupported attention shape");
            } else if (  // N5 A1 / A2: DT1 on the FP16 KV1 cache, opt-in. First, so every 1 - DT1R_MAX_ROWS-row
                       // decode pass is DT1 / DT1R (each row bit-identical to one-row DT1): speculation stays exact
                       // whatever else is enabled. The two launchers refuse the same shapes, M aside.
                       !(dt1f_ && dt1_ && kv1_ && att_qfuse_ && S == 1 && L.o.k == NH * D &&
                         (oq_done = dt1f_ran = launch_decode_attention_dt1_quant(q_, kc_[li], vc_[li], nullptr, nullptr, slot_, pos_,
                                                                      att_, qa_, qxs_, qasum_, S, NH, KVH, kv_cap_, D,
                                                                      scale, window, cfg_.attn_softcap, cfg_.hadamard,
                                                                      false, false, long_rows_ ? dt1_parts_long_ : dt1f_parts_short_,
                                                                      dt1_scr_, dt1_cnt_, st_, long_rows_ ? 0 : dt1_gb_short_,
                                                                      long_rows_ ? 0 : dt1f_tpp_short_))) &&
                       !(dt1f_ && dt1_ && kv1_ && att_qfuse_ && S > 1 && S <= DT1R_MAX_ROWS && L.o.k == NH * D &&
                         launch_decode_attention_dt1_rows(q_, kc_[li], vc_[li], nullptr, nullptr, slot_, pos_, att_, S, NH,
                                                          KVH, kv_cap_, D, scale, window, cfg_.attn_softcap,
                                                          cfg_.hadamard, false, false, dt1f_parts_short_, dt1_parts_long_,
                                                          long_min_pos_, dt1_scr_, dt1_cnt_, st_, dt1f_tpp_short_)) &&
                       !(x5_vatt_ && kv1_ && launch_verify_attention_kv1(q_, kc_[li], vc_[li], slot_, pos_, x5_part_, att_, S, NH,
                                                                     KVH, kv_cap_, D, scale, window, cfg_.attn_softcap,
                                                                     st_)) &&
                       !(pa2_ && launch_prefill_attention_pa2(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH, KVH, kv_cap_, D,
                                                       scale, window, cfg_.attn_softcap, kv1_, rows_contiguous_, st_)) &&
                !(pa1_ && (kv1_ ? launch_prefill_attention_kv1 : launch_prefill_attention)(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH, KVH, kv_cap_, D,
                                                   scale, window, cfg_.attn_softcap, st_)) &&
                !(o19_ && long_rows_ && kv1_ &&  // O19: long-context single row (split parts + merge)
                  launch_decode_attention_split_kv1(q_, kc_[li], vc_[li], slot_, pos_, o19_part_, att_, S, NH, KVH, kv_cap_,
                                                    D, scale, window, cfg_.attn_softcap, st_)) &&
                // AS1: the same fused attention + quantiser, each head split over AS1_PARTS blocks (long context)
                !(as1_ && long_rows_ && att_qfuse_ && kv1_ && S == 1 && L.o.k == NH * D &&
                  (oq_done = launch_decode_attention_as1_quant(q_, kc_[li], vc_[li], slot_, pos_, att_, qa_, qxs_, qasum_,
                                                               S, NH, KVH, kv_cap_, D, scale, window, cfg_.attn_softcap,
                                                               cfg_.hadamard, AS1_PARTS, as1_scr_, as1_cnt_, st_))) &&
                // U06d-1: single row, KV1 cache, o_proj reads exactly the [NH D] attention output -> attention + its
                // quantiser in one launch (att_ still written); else the attention here and the quantiser in linear()
                !(att_qfuse_ && kv1_ && S == 1 && L.o.k == NH * D &&
                  (oq_done = launch_decode_attention_kv1_quant(q_, kc_[li], vc_[li], slot_, pos_, att_, qa_, qxs_, qasum_, S, NH,
                                                               KVH, kv_cap_, D, scale, window, cfg_.attn_softcap,
                                                               cfg_.hadamard, st_))) &&
                !(kv1_ ? launch_decode_attention_kv1 : launch_decode_attention_ext)(q_, kc_[li], vc_[li], slot_, pos_, att_, S, NH, KVH, kv_cap_, D, scale,
                                             window, cfg_.attn_softcap, st_))
                throw std::runtime_error("unsupported head_dim");
        }
        if (dt1f_ && !kv8_ && !dt1f_ran) refused("CARTHAGE_DT1F", 128u);
        debug_half("attention", li, att_, (size_t)S * L.o.k);
        if (oq_done) debug_quant("attention_output_quant", 0, li, qa_, qxs_, qasum_, S, L.o.k);
        // ORF1: the fused O GEMV may overwrite qa_ only after its last-block ticket proves every GEMV block has
        // finished reading the attention quantisation. Its tail also performs the residual add and prepares the MLP
        // quantisation, replacing branch_out + norm_quant below.
        const bool o_res_done = o_resfuse_ && oq_done && S == 1 && !L.o.qh && L.post_norm && !L.router &&
                                !L.attn_out_norm && cfg_.residual_scale == 1.f && fuse_nq_ && f2b_ &&
                                launch_qlinear_resnorm_quant(L.o.bits, qa_, qxs_, qasum_, L.o.qw, L.o.scales,
                                                             L.o.offsets, L.o.bias, y_, S, L.o.n, L.o.k, L.o.group,
                                                             x_, L.post_norm, h_, qa_, qxs_, qasum_, cfg_.eps,
                                                             cfg_.hadamard, resfuse_cnt_, st_);
        if (o_resfuse_ && !o_res_done) refused("CARTHAGE_O_RESFUSE", 1u);
        if (!o_res_done) {
            if (oq_done) linear_q(L.o, y_, S);  // U06d-1: qa_ / qxs_ / qasum_ already hold quantize(att_)
            else {
                linear(L.o, att_, y_, S, cfg_.hadamard);
                debug_quant("attention_output_quant", 0, li, qa_, qxs_, qasum_, S, L.o.k);
            }
        }
        debug_half("attention_projection", li, y_, (size_t)S * H);
        if (!o_res_done) branch_out(L.attn_out_norm);
        debug_half("attention_residual", li, x_, (size_t)S * H);
        const __half* hm = o_res_done ? h_ : x_;
        bool mq = o_res_done;
        if (!o_res_done && L.post_norm && fuse_nq_ && !L.router) {
            norm_quant(L.post_norm, cfg_.hadamard);
            hm = h_;
            mq = true;
        } else if (!o_res_done && (flush_add(), L.post_norm)) {
            launch_rms_norm_w(f32w_, x_, L.post_norm, h_, S, H, cfg_.eps, st_);
            hm = h_;
        }
        if (L.router) {  // MoE layer (runtime/engine.py: x = x + experts(h) [+ gated shared expert])
            moe_tail(L, hm, pi);
            continue;
        }
        if (!mq) quantize(hm, S, H, cfg_.hadamard);
        debug_quant("mlp_input_quant", 1, li, qa_, qxs_, qasum_, S, H);
        // step 5.2c M1: gate and up in one launch (same activation, same per-column math); CARTHAGE_GEMV_PAIR=qk
        // keeps them separate (diagnostic attribution of the two merges)
        static const bool gu_pair = [] { const char* e = std::getenv("CARTHAGE_GEMV_PAIR"); return !(e && !strcmp(e, "qk")); }();
        // U06d-3 (PREREG_U06E): one row -> gate + up + silu_mul_quant in ONE launch (quantised into qa2_: the pair still
        // reads qa_ while it runs), then the down GEMV on qa2_; else the pair + F2a below
        if (pair_silufuse_ && silu_cnt_ && gu_pair && S == 1 && !cfg_.gelu && f2a_ && I % 64 == 0 && L.gate.n == I &&
            L.up.n == I && L.down.k == I &&
            launch_qlinear_pair_silu_quant(L.gate.bits, L.up.bits, qa_, qxs_, qasum_, L.gate.qw, L.gate.scales,
                                           L.gate.offsets, L.gate.bias, g_, L.gate.n, L.up.qw, L.up.scales, L.up.offsets,
                                           L.up.bias, u_, L.up.n, S, L.gate.k, L.up.k, L.gate.group, L.up.group, m_, qa2_,
                                           qxs2_, qasum2_, silu_cnt_, cfg_.hadamard, st_)) {
            debug_half("mlp_gate", li, g_, (size_t)S * I);
            debug_half("mlp_up", li, u_, (size_t)S * I);
            debug_half("mlp_activation", li, m_, (size_t)S * I);
            debug_quant("mlp_activation_quant", 2, li, qa2_, qxs2_, qasum2_, S, I);
            const __half* next_norm = li + 1 < cfg_.layers ? layers_[li + 1].in_norm : final_norm_;
            const bool d_res_done = d_resfuse_ && next_norm && !L.down.qh && !L.mlp_out_norm &&
                                    cfg_.residual_scale == 1.f && fuse_nq_ && f2b_ &&
                                    launch_qlinear_resnorm_quant(L.down.bits, qa2_, qxs2_, qasum2_, L.down.qw,
                                                                 L.down.scales, L.down.offsets, L.down.bias, y_, S,
                                                                 L.down.n, L.down.k, L.down.group, x_, next_norm, h_,
                                                                 qa_, qxs_, qasum_, cfg_.eps,
                                                                 li + 1 < cfg_.layers ? cfg_.hadamard : false,
                                                                 resfuse_cnt_, st_);
            if (d_resfuse_ && !d_res_done) refused("CARTHAGE_D_RESFUSE", 2u);
            if (!d_res_done) linear_q(L.down, y_, S, qa2_, qxs2_, qasum2_);
            debug_half("mlp_down", li, y_, (size_t)S * H);
            if (!d_res_done) branch_out(L.mlp_out_norm);
            else if (li + 1 < cfg_.layers) layer_q_ready = true;
            else final_q_ready = true;
            debug_half("layer_output", li, x_, (size_t)S * H);
            continue;
        }
        if (pair_silufuse_) refused("CARTHAGE_PAIR_SILUFUSE", 4u);
        if (d_resfuse_) refused("CARTHAGE_D_RESFUSE (reachable only through the CARTHAGE_PAIR_SILUFUSE path)", 16u);
        if (!gu_pair || !launch_qlinear_pair(L.gate.bits, L.up.bits, qa_, qxs_, qasum_, L.gate.qw,
                                                       L.gate.scales, L.gate.offsets, L.gate.bias, g_, L.gate.n,
                                                       L.up.qw, L.up.scales, L.up.offsets, L.up.bias, u_, L.up.n, S,
                                                       L.gate.k, L.up.k, L.gate.group, L.up.group, st_)) {
            linear_q(L.gate, g_, S);
            linear_q(L.up, u_, S);
        }
        debug_half("mlp_gate", li, g_, (size_t)S * I);
        debug_half("mlp_up", li, u_, (size_t)S * I);
        if (!cfg_.gelu && f2a_ && I % 64 == 0) {  // F2a: silu_mul + quantise in one launch, then the down GEMV
            launch_silu_mul_quant(g_, u_, m_, qa_, qxs_, qasum_, S, I, cfg_.hadamard, st_);
            debug_half("mlp_activation", li, m_, (size_t)S * I);
            debug_quant("mlp_activation_quant", 2, li, qa_, qxs_, qasum_, S, I);
            linear_q(L.down, y_, S);
        } else {
            if (cfg_.gelu) launch_gelu_mul(g_, u_, m_, (size_t)S * I, st_);
            else launch_silu_mul(g_, u_, m_, (size_t)S * I, st_);
            debug_half("mlp_activation", li, m_, (size_t)S * I);
            if (quant_dump_) {
                quantize(m_, S, I, cfg_.hadamard);
                debug_quant("mlp_activation_quant", 2, li, qa_, qxs_, qasum_, S, I);
                linear_q(L.down, y_, S);
            } else {
                linear(L.down, m_, y_, S, cfg_.hadamard);
            }
        }
        debug_half("mlp_down", li, y_, (size_t)S * H);
        branch_out(L.mlp_out_norm);
        debug_half("layer_output", li, x_, (size_t)S * H);
        }
        // N35 stage 6 P4: a cancellable prefill group reads the stop after each MoE layer, on the host right after the
        // layer's routing sync (moe_block_batch); the caller returns the slot to the group's start. TEST ONLY
        // (CARTHAGE_TEST_FAULT): stop_knob_only, the flag not read here (only the stop_in_group knob)
        static const bool knob_only = state_fault("stop_knob_only");
        if (cancel_pass_ && L.router &&
            ((!knob_only && stop_ && stop_->load(std::memory_order_relaxed)) || li + 1 == stop_at_layer_)) {
            stopped_layers_ = li + 1;
            hg1_flush();
            CK(cudaPeekAtLastError());
            return;
        }
    }
    // PH1: a non-final prefill chunk contributes KV rows but its vocabulary logits are dead.  In the accepted
    // fused-down configuration the final residual/RMSNorm/A8 epilogue has already run above; deliberately leave it
    // untouched.  Without that fusion, x_/h_ are scratch overwritten by the next chunk's embedding launch, so the
    // pending final residual and final RMSNorm are dead as well.  MoE host work must still be joined before return.
    if (!produce_logits) {
        hg1_flush();
        CK(cudaPeekAtLastError());  // release builds too: a rejected launch configuration is not reported by a sync
        return;
    }
    const __half* xl = last_only ? x_ + (size_t)(S - 1) * H : x_;
    const int R = last_only ? 1 : S;
    if (R != S) flush_add();  // the fused add covers only the norm's rows; every row of x_ gets its add
    dump_x();
    auto head = [&] {
        if (head_argmax_ && R == 1 && !lm_head_.qh &&
            launch_qlinear_head_argmax(lm_head_.bits, qa_, qxs_, qasum_, lm_head_.qw, lm_head_.scales,
                                        lm_head_.offsets, lm_head_.bias, logits_, lm_head_.n, lm_head_.k,
                                        lm_head_.group, am_pv_, am_pi_, argmax_, head_argmax_cnt_, st_)) {
            head_argmax_ran_ = true;
            return;
        }
        if (head_argmax_ && R == 1) refused("CARTHAGE_HEAD_ARGMAX", 8u);
        linear_q(lm_head_, logits_, R);
    };
    if (cfg_.neox) {  // final LayerNorm with its shift, then the head on its quantisation
        launch_layer_norm(xl, final_norm_, final_norm_b_, h_, R, H, cfg_.eps, st_);
        debug_half("final_norm", cfg_.layers, h_, (size_t)R * H);
        quantize(h_, R, H, false);
        debug_quant("final_norm_quant", 0, cfg_.layers, qa_, qxs_, qasum_, R, H);
        head();
    } else if (final_q_ready) {
        debug_half("final_norm", cfg_.layers, h_, (size_t)R * H);
        debug_quant("final_norm_quant", 0, cfg_.layers, qa_, qxs_, qasum_, R, H);
        head();
    } else if (fuse_nq_) {
        if (add_pending) norm_quant(final_norm_, false);  // R == S here (flushed above otherwise), xl == x_
        else launch_rms_norm_quant(xl, final_norm_, h_, qa_, qxs_, qasum_, R, H, cfg_.eps, false, st_);
        debug_half("final_norm", cfg_.layers, h_, (size_t)R * H);
        debug_quant("final_norm_quant", 0, cfg_.layers, qa_, qxs_, qasum_, R, H);
        head();
    } else {
        launch_rms_norm_w(f32w_, xl, final_norm_, h_, R, H, cfg_.eps, st_);
        debug_half("final_norm", cfg_.layers, h_, (size_t)R * H);
        quantize(h_, R, H, false);
        debug_quant("final_norm_quant", 0, cfg_.layers, qa_, qxs_, qasum_, R, H);
        head();
    }
    debug_half("logits", cfg_.layers, logits_, (size_t)R * cfg_.vocab);
    hg1_flush();  // HG1: no pending CPU-expert job crosses a forward() call
    CK(cudaPeekAtLastError());  // release builds too: a rejected launch configuration is not reported by a sync
}


// runtime/engine.py's gpt_neox branch, step for step and with the same row-wise kernels (the Python oracle calls the
// shared LayerNorm / GELU kernels; rope_kv_partial and the per-row attention match its _rope and decode_attention):
//   h = LN1(x); q, k, v = W h + b (one quantisation of h); RoPE over the first R of each head; attention; y = O att + b
//   parallel:   x = (mlp(LN2(x)) + y) + x        sequential: x = x + y; x = x + mlp(LN2(x))
// with mlp(h) = down(gelu_erf(up(h))) (gpt_neox) or down(silu(gate(h)) * up(h)) on one quantisation of h (stablelm,
// the oracle's generic branch). g_ (S x I, I >= H checked at load) holds the MLP output.
void Engine::neox_layer(const LayerW& L, int li, int S, float scale) {
    const int H = cfg_.hidden, NH = cfg_.heads, KVH = cfg_.kv_heads, D = cfg_.head_dim, I = cfg_.intermediate;
    const int R = cfg_.rotary_dim ? cfg_.rotary_dim : D;
    const size_t n = (size_t)S * H;
    launch_layer_norm(x_, L.in_norm, L.in_norm_b, h_, S, H, cfg_.eps, st_);
    quantize(h_, S, H, false);
    linear_q(L.q, qp_, S);
    linear_q(L.k, kp_, S);
    linear_q(L.v, vp_, S);
    launch_rope_kv_partial(qp_, kp_, vp_, rope_cos_, rope_sin_, slot_, pos_, q_, kc_[li], vc_[li], S, NH, KVH, D, R,
                           kv_cap_, kv1_, st_);
    if (!(kv1_ ? launch_decode_attention_kv1 : launch_decode_attention_ext)(q_, kc_[li], vc_[li], slot_, pos_, att_, S,
                                                                           NH, KVH, kv_cap_, D, scale, 0, 0.f, st_))
        throw std::runtime_error("gpt_neox: unsupported head_dim");
    debug_half("attention", li, att_, (size_t)S * NH * D);
    linear(L.o, att_, y_, S, false);
    if (!cfg_.parallel) launch_add(x_, y_, n, st_);
    launch_layer_norm(x_, L.post_norm, L.post_norm_b, h_, S, H, cfg_.eps, st_);  // parallel: LN2 of the layer input
    if (cfg_.ln_gated) {
        quantize(h_, S, H, false);
        linear_q(L.gate, g_, S);
        linear_q(L.up, u_, S);
        launch_silu_mul(g_, u_, m_, (size_t)S * I, st_);
    } else {
        linear(L.up, h_, u_, S, false);
        launch_gelu_erf(u_, m_, (size_t)S * I, st_);
    }
    linear(L.down, m_, g_, S, false);
    if (cfg_.parallel) launch_add(g_, y_, n, st_);  // mlp + attn, as transformers sums them
    launch_add(x_, g_, n, st_);
}

void Engine::stage_rows(const std::vector<int32_t>& ids, const std::vector<int64_t>& slots,
                        const std::vector<int64_t>& pos) {
    const size_t S = ids.size();
    if (S == 0 || S > (size_t)max_rows_) throw std::runtime_error("rows per pass out of range");
    if (slots.size() != S || pos.size() != S) throw std::runtime_error("row metadata length mismatch");
    for (size_t i = 0; i < S; ++i) {
        const int32_t id = ids[i];
        if (id < 0 || id >= cfg_.vocab) throw std::runtime_error("token id out of range");
        if (slots[i] < 0 || slots[i] >= n_slots_) throw std::runtime_error("row slot out of range");
        if (pos[i] < 0 || pos[i] >= max_len_) throw std::runtime_error("row position out of range");
    }
    if (!pass_slots_.empty()) {  // recurrent state (Gated DeltaNet): forward's Torn
        std::fill(pass_slots_.begin(), pass_slots_.end(), 0);
        for (const int64_t s : slots) {
            if (torn_[s])
                throw std::runtime_error("slot " + std::to_string(s) + ": a pass failed midway and left the recurrent "
                                         "state ahead of the length; reset the slot (or roll it back to 0) first");
            pass_slots_[s] = 1;
        }
    }
    if (kv_slab_ || kv_dead_) {  // G380 b: the stride covers every row of this pass before any of them is written
        int64_t top = 0;
        for (const int64_t p : pos) top = std::max(top, p + 1);
        kv_reserve(top, false);
        kv_top_ = std::max(kv_top_, (int)top);
    }
    if (stage_debug_) {
        auto hash_bytes = [](const void* p, size_t n) {
            uint64_t h = 1469598103934665603ull;
            const uint8_t* q = static_cast<const uint8_t*>(p);
            for (size_t i = 0; i < n; ++i) { h ^= q[i]; h *= 1099511628211ull; }
            return h;
        };
        const int written = fprintf(stage_debug_,
                "{\"record\":\"rows\",\"seq\":%llu,\"count\":%zu,\"position_min\":%lld,"
                "\"position_max\":%lld,\"ids_fnv64\":\"%016llx\",\"slots_fnv64\":\"%016llx\","
                "\"positions_fnv64\":\"%016llx\"}\n",
                (unsigned long long)stage_debug_seq_++, S, (long long)*std::min_element(pos.begin(), pos.end()),
                (long long)*std::max_element(pos.begin(), pos.end()),
                (unsigned long long)hash_bytes(ids.data(), S * sizeof(ids[0])),
                (unsigned long long)hash_bytes(slots.data(), S * sizeof(slots[0])),
                (unsigned long long)hash_bytes(pos.data(), S * sizeof(pos[0])));
        if (written < 0 || fflush(stage_debug_) != 0) throw std::runtime_error("failed to write stage-debug row record");
    }
    // the previous pass's async copies may still be reading the pinned staging buffer: wait before overwriting it
    CK(cudaEventSynchronize(staged_));
    int32_t* hid = (int32_t*)host_rows_;
    int64_t* hs = host_rows_ + max_rows_;
    int64_t* hp = host_rows_ + 2 * max_rows_;
    for (size_t i = 0; i < S; ++i) { hid[i] = ids[i]; hs[i] = slots[i]; hp[i] = pos[i]; }
    long_rows_ = S == 1 && pos[0] >= long_min_pos_;  // O19
    rows_contiguous_ = true;  // PA2's precondition
    for (size_t i = 1; i < S && rows_contiguous_; ++i) rows_contiguous_ = slots[i] == slots[0] && pos[i] == pos[0] + (int64_t)i;
    // one copy of the three rows' first S entries (the ids row moves S * 8 bytes: its unused upper half is ignored)
    const size_t pitch = (size_t)max_rows_ * 8;
    CK(cudaMemcpy2DAsync(rows_dev_, pitch, host_rows_, pitch, S * 8, 3, cudaMemcpyHostToDevice, st_));
    if (embed_host_) {  // gather the tokens' embedding columns into [K/4, S] / [K/g, S]
        const size_t kw = (size_t)embed_.k / 4, kg = (size_t)embed_.k / embed_.group, V = embed_.n;
        for (size_t k = 0; k < kw; ++k)
            for (size_t i = 0; i < S; ++i) emb_qw_stage_[k * S + i] = emb_qw_host_[k * V + (size_t)ids[i]];
        for (size_t g = 0; g < kg; ++g)
            for (size_t i = 0; i < S; ++i) emb_sc_stage_[g * S + i] = emb_sc_host_[g * V + (size_t)ids[i]];
        CK(cudaMemcpyAsync(emb_qw_dev_, emb_qw_stage_, kw * S * 4, cudaMemcpyHostToDevice, st_));
        CK(cudaMemcpyAsync(emb_sc_dev_, emb_sc_stage_, kg * S * 2, cudaMemcpyHostToDevice, st_));
    }
    CK(cudaEventRecord(staged_, st_));
}

bool Engine::graph_eligible(int S, bool last_only) const {
    // MoE routing and the hidden-state dump both synchronize with the host, which a stream capture forbids
    return use_graphs && !dump && !last_only && S <= GRAPH_MAX_ROWS && !cfg_.num_experts;
}

cudaGraphExec_t Engine::graph_for(int S) {
    // O19 / O20: the attention kernel depends on the context length class -> one graph per (rows, long-context)
    // N5 A11: AS1 refuses head_dim != 128 and softcap models outright (byte-identical to kv1_quant either way), so as1_
    // alone captures no second, identical long-context graph for them
    const bool as1_long = as1_ && cfg_.attn_softcap == 0.f &&
                          (cfg_.head_dim == 128 || (cfg_.attn_gate && (cfg_.head_dim == 64 || cfg_.head_dim == 256)));  // G613
    const bool dt1f_long = dt1f_ && kv1_ && !cfg_.neox && cfg_.head_dim == 128 && cfg_.attn_softcap == 0.f;  // Codex c2 #2
    const int key = 2 * S + ((o19_ || o20_ || as1_long || ((kv8_ || dt1f_long) && dt1_)) && long_rows_ ? 1 : 0);
    auto it = graphs_.find(key);
    if (it == graphs_.end()) {  // capture once per key; kernels read rows from device buffers
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        try {
            forward(S, false);
        } catch (...) {  // round-2 C6: never leave the stream in capture mode (every later call would fail)
            cudaGraph_t bad = nullptr;
            cudaStreamEndCapture(st_, &bad);
            if (bad) cudaGraphDestroy(bad);
            cudaGetLastError();
            throw;
        }
        CK(cudaStreamEndCapture(st_, &g));
        if (trace::log_on())  // N5 G6: tests check that no capture happens inside a request
            trace::log_line("{\"engine\":\"dense\",\"event\":\"graph_capture\",\"key\":" + std::to_string(key) + "}");
        cudaGraphExec_t ex;
        const cudaError_t ie = cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        CK(ie);
        it = graphs_.emplace(key, ex).first;
        graph_head_argmax_[key] = head_argmax_ran_;  // capture ran forward() on the host; replays do not
    }
    head_argmax_ran_ = graph_head_argmax_.at(key);
    return it->second;
}

// N5 H28: the plan is the launch sequence itself: forward(S) captured as graph_for captures it (nothing runs), then
// each kernel node's symbol, grid, block, shared memory, registers and resident blocks per SM, and the tensors its pointer
// arguments name (weights by layer and projection, with their exact bytes; KV caches by layer). One record per launch,
// in launch order, the greedy argmax included; tools/carthage_cost reads it, and tests/test_launch_plan.py holds it equal to an nsys capture.
std::string Engine::launch_plan(int S, bool long_ctx) {
    if (cfg_.num_experts) throw std::runtime_error("launch_plan: MoE routing synchronizes with the host (no capture)");
    if (S < 1 || S > max_rows_) throw std::runtime_error("launch_plan: rows out of range");
    if (long_ctx && S != 1) throw std::runtime_error("launch_plan: the long-context class is one-row only");  // Codex #6
    struct Tensor { uint64_t bytes; int layer; std::string name; };
    std::map<const void*, Tensor> ts;
    auto lin = [&](const Linear& l, int li, const std::string& nm) {
        if (!l.qw) return;
        const uint64_t nk = (uint64_t)l.n * l.k, groups = l.group ? nk / l.group : 0;
        ts[l.qw] = {nk * (l.bits < 8 ? 4 : 8) / 8, li, nm};  // W5 / W6 pack their low 4 bits here, the rest in qh
        if (l.qh) ts[l.qh] = {nk * (l.bits - 4) / 8, li, nm};
        if (l.scales) ts[l.scales] = {groups * 2, li, nm};
        if (l.offsets) ts[l.offsets] = {groups * 2, li, nm};
        if (l.bias) ts[l.bias] = {(uint64_t)l.n * 2, li, nm};
    };
    const uint64_t H2 = (uint64_t)cfg_.hidden * (f32w_ ? 4 : 2);  // a gain row: fp16, or fp32 in a f32_norms file
    for (int li = 0; li < (int)layers_.size(); ++li) {
        const LayerW& L = layers_[li];
        const std::pair<const Linear*, const char*> ls[] = {{&L.q, "q"}, {&L.k, "k"}, {&L.v, "v"}, {&L.o, "o"},
            {&L.gate, "gate"}, {&L.up, "up"}, {&L.down, "down"}, {&L.q_a, "q_a"}, {&L.q_b, "q_b"}, {&L.kv_a, "kv_a"}};
        for (auto& [l, nm] : ls) lin(*l, li, nm);
        const std::pair<const __half*, const char*> ns[] = {{L.in_norm, "in_norm"}, {L.post_norm, "post_norm"},
            {L.attn_out_norm, "attn_out_norm"}, {L.mlp_out_norm, "mlp_out_norm"}};
        for (auto& [w, nm] : ns) if (w) ts[w] = {H2, li, nm};
        if (L.q_norm) ts[L.q_norm] = {0, li, "q_norm"};  // per head or per projection: its bytes are not counted
        if (L.k_norm) ts[L.k_norm] = {0, li, "k_norm"};
        if (li < (int)kc_.size()) { ts[kc_[li]] = {0, li, "k_cache"}; ts[vc_[li]] = {0, li, "v_cache"}; }
    }
    lin(lm_head_, -1, "head");
    lin(embed_, -1, "embed");
    if (final_norm_) ts[final_norm_] = {H2, -1, "final_norm"};
    struct Restore {  // the host state forward() reads, restored on every exit (Codex #5)
        Engine& e;
        bool lr, rc, ha;
        ~Restore() { e.long_rows_ = lr; e.rows_contiguous_ = rc; e.head_argmax_ran_ = ha; }
    } restore{*this, long_rows_, rows_contiguous_, head_argmax_ran_};
    long_rows_ = long_ctx;
    rows_contiguous_ = true;  // one request's rows: the case PA2 and the graphs serve
    cudaGraph_t g = nullptr;
    CK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
    try {
        forward(S, false);
        greedy_argmax(S);  // a greedy pass: decode_greedy / verify_greedy / step_greedy follow forward with it
    } catch (...) {
        cudaGraph_t bad = nullptr;
        cudaStreamEndCapture(st_, &bad);
        if (bad) cudaGraphDestroy(bad);
        cudaGetLastError();
        throw;
    }
    CK(cudaStreamEndCapture(st_, &g));
    struct Graph { cudaGraph_t g; ~Graph() { cudaGraphDestroy(g); } } owned{g};
    // launch order from the dependencies, not the enumeration order (Codex #1): one stream's capture is a chain
    size_t n = 0;
    CK(cudaGraphGetNodes(g, nullptr, &n));
    std::vector<cudaGraphNode_t> all(n), nodes;
    CK(cudaGraphGetNodes(g, all.data(), &n));
    for (cudaGraphNode_t nd : all) {
        size_t deps = 0;
        CK(cudaGraphNodeGetDependencies(nd, nullptr, nullptr, &deps));
        if (deps == 0) nodes.push_back(nd);
    }
    if (n && nodes.size() != 1) throw std::runtime_error("launch_plan: the captured graph is not one chain");
    while (n && nodes.size() < n) {
        size_t m = 0;
        CK(cudaGraphNodeGetDependentNodes(nodes.back(), nullptr, nullptr, &m));
        if (m != 1) throw std::runtime_error("launch_plan: the captured graph is not one chain");
        cudaGraphNode_t next;
        CK(cudaGraphNodeGetDependentNodes(nodes.back(), &next, nullptr, &m));
        nodes.push_back(next);
    }
    std::string js = "{\"plan_version\": 1, \"rows\": " + std::to_string(S) + ", \"long_ctx\": " + (long_ctx ? "true" : "false") +
                     ", \"layers\": " + std::to_string(layers_.size()) + ", \"long_min_pos\": " + std::to_string(long_min_pos_) +
                     ", \"launches\": [";  // long_min_pos: the release gate's shipped rows straddle it (N5 G180)
    int k = 0;
    for (size_t i = 0; i < n; ++i) {
        cudaGraphNodeType ty;
        CK(cudaGraphNodeGetType(nodes[i], &ty));
        if (ty != cudaGraphNodeTypeKernel) continue;  // memset / memcpy nodes carry no kernel (none expected)
        cudaKernelNodeParams p;
        CK(cudaGraphKernelNodeGetParams(nodes[i], &p));
        const char* mangled = nullptr;
        CK(cudaFuncGetName(&mangled, p.func));
        int st = 0;
        char* dm = abi::__cxa_demangle(mangled, nullptr, nullptr, &st);
        std::string name = st == 0 && dm ? dm : mangled;
        free(dm);
        cudaFuncAttributes fa;
        CK(cudaFuncGetAttributes(&fa, p.func));
        int bps = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, p.func, (int)(p.blockDim.x * p.blockDim.y * p.blockDim.z),
                                                        p.sharedMemBytes));
        size_t np = 0;
        CK(cudaFuncGetParamCount(p.func, &np));
        uint64_t wbytes = 0;
        int layer = -2;
        std::string tensors;
        for (size_t a = 0; a < np; ++a) {
            size_t off = 0, sz = 0;
            CK(cudaFuncGetParamInfo(p.func, a, &off, &sz));
            if (sz != sizeof(void*)) continue;
            const auto it = ts.find(*(void* const*)p.kernelParams[a]);
            if (it == ts.end()) continue;
            wbytes += it->second.bytes;
            if (layer == -2) layer = it->second.layer;
            const std::string tn = (it->second.layer >= 0 ? "L" + std::to_string(it->second.layer) + "." : "") + it->second.name;
            if (tensors.find("\"" + tn + "\"") == std::string::npos) tensors += (tensors.empty() ? "\"" : ", \"") + tn + "\"";
        }
        std::string bare = name.rfind("void ", 0) == 0 ? name.substr(5) : name;  // Codex #2: the return type, namespaces
        bare = bare.substr(0, bare.find_first_of("<("));
        if (const size_t ns = bare.rfind("::"); ns != std::string::npos) bare = bare.substr(ns + 2);
        if (bare.rfind("embed", 0) == 0 && embed_.n) {  // a gather: S of its V columns, not the table (the tied head reads it all)
            // one column's footprint in every tensor of the embedding (Codex #3: the W5 / W6 plane and the offsets too)
            const uint64_t ek = embed_.k, eg = embed_.group ? ek / embed_.group : 0;
            wbytes = (uint64_t)S * (ek * (embed_.bits < 8 ? 4 : 8) / 8 + (embed_.qh ? ek * (embed_.bits - 4) / 8 : 0) +
                                    (embed_.scales ? eg * 2 : 0) + (embed_.offsets ? eg * 2 : 0) + (embed_.bias ? 2 : 0));
        }
        std::string esc;
        for (char c : name) { if (c == '"' || c == '\\') esc += '\\'; esc += c; }
        js += std::string(k++ ? ",\n  " : "\n  ") + "{\"kernel\": \"" + esc + "\", \"grid\": [" + std::to_string(p.gridDim.x) +
              ", " + std::to_string(p.gridDim.y) + ", " + std::to_string(p.gridDim.z) + "], \"block\": [" +
              std::to_string(p.blockDim.x) + ", " + std::to_string(p.blockDim.y) + ", " + std::to_string(p.blockDim.z) +
              "], \"regs\": " + std::to_string(fa.numRegs) + ", \"smem\": " +
              std::to_string(fa.sharedSizeBytes + p.sharedMemBytes) + ", \"blocks_per_sm\": " + std::to_string(bps) +
              ", \"layer\": " + std::to_string(layer == -2 ? -1 : layer) + ", \"tensors\": [" + tensors +
              "], \"weight_bytes\": " + std::to_string(wbytes) + "}";
    }
    return js + "\n]}\n";
}

void Engine::warm_decode_graph() {
    // Capture records launches without executing them, so this touches no KV row or slot state: it only moves the
    // one-row decode graphs' capture + instantiation out of the first request - the short class and (N5 G6) the
    // long-context class (one more graph only for a model that has one; graph_for keys it like a request would).
    if (!graph_eligible(1, false)) return;
    const bool saved = long_rows_;
    try {
        long_rows_ = false;
        graph_for(1);
        if (max_len_ > long_min_pos_) { long_rows_ = true; graph_for(1); }
    } catch (...) { long_rows_ = saved; throw; }
    long_rows_ = saved;
}

void Engine::warm_rows_graphs(int rows) {
    const bool saved = long_rows_;
    long_rows_ = false;  // multi-row passes have no long-context class (long_rows_ is S == 1 only)
    try {
        for (int S = 2; S <= std::min(rows, GRAPH_MAX_ROWS); ++S)
            if (graph_eligible(S, false)) graph_for(S);
    } catch (...) { long_rows_ = saved; throw; }
    long_rows_ = saved;
}

void Engine::run_rows(int S, bool last_only) {
    if (!graph_eligible(S, last_only)) {
        trace::Range r("dense.forward_eager");  // work outside the CUDA graphs (rows > GRAPH_MAX_ROWS, MoE, dumps)
        forward(S, last_only);
        return;
    }
    trace::Range r("dense.graph_replay");  // host side of one graph launch (the kernels follow on the GPU timeline)
    CK(cudaGraphLaunch(graph_for(S), st_));
}

std::vector<float> Engine::logits_to_host(int R) {
    std::vector<float> out;
    logits_to_host(R, out);
    return out;
}

void Engine::logits_to_host(int R, std::vector<float>& out) {
    if (R < 1 || R > 2 * GRAPH_MAX_ROWS) throw std::runtime_error("logits_to_host: 1..16 rows");
    const size_t n = (size_t)R * cfg_.vocab;
    out.resize(n);  // a caller-owned buffer is reused: no vocabulary-sized allocation per sampled token
    if (cfg_.logits_div != 1.f || cfg_.final_softcap > 0.f) {
        // Granite logits_scaling, Gemma 2 final soft-capping: fp32 on the device, as the Python engine applies them
        // (both keep the argmax, so the device-side greedy path skips them)
        if (!logits32_) throw std::runtime_error("logits_to_host: logits32_ not allocated at load (N5 G171)");
        launch_final_logits(logits_, logits32_, n, cfg_.logits_div, cfg_.final_softcap, st_);
        CK(cudaMemcpyAsync(out.data(), logits32_, n * 4, cudaMemcpyDeviceToHost, st_));
        CK(cudaStreamSynchronize(st_));
        return;
    }
    CK(cudaMemcpyAsync(host_logits_, logits_, n * 2, cudaMemcpyDeviceToHost, st_));
    {
        trace::Range w("dense.host_sync");  // dependency wait: the host blocks until the step's logits exist
        CK(cudaStreamSynchronize(st_));
    }
    for (size_t i = 0; i < n; ++i) out[i] = __half2float(host_logits_[i]);
}

// the greedy token of each of R rows into argmax_, unless the fused head already wrote it (head_argmax_ran_)
void Engine::greedy_argmax(int R) {
    if (!head_argmax_ran_) launch_argmax(logits_, R, cfg_.vocab, argmax_, am_pv_, am_pi_, st_);
}

int32_t Engine::argmax_to_host() {
    greedy_argmax(1);
    CK(cudaMemcpyAsync(host_argmax_, argmax_, 4, cudaMemcpyDeviceToHost, st_));
    {
        trace::Range w("dense.host_sync");  // dependency wait: the host blocks until the step's token exists
        CK(cudaStreamSynchronize(st_));
    }
    return host_argmax_[0];
}

bool Engine::prefill_rows(int slot, const std::vector<int32_t>& ids, int chunk, bool final_head, bool align,
                          bool stoppable) {
    // N35 stage 6 P2: a new call; earlier calls' staged snapshots stay owned, taken once their copies have ended (no
    // wait, Codex round 2 item 2). TEST ONLY (CARTHAGE_TEST_FAULT): snap_start_wait, it waits for them (round 1).
    static const bool start_wait = state_fault("snap_start_wait");
    ++snap_call_;
    if (!snap_pend_.empty()) snap_settle(start_wait);
    if (slot < 0 || slot >= n_slots_ || ids.empty() || chunk < 1) throw std::runtime_error("bad prefill");
    if (lens_[slot] + (long long)ids.size() > max_len_) throw std::runtime_error("context overflow");
    // every id before the first chunk: a bad id in a later chunk must not leave earlier chunks committed (lens_)
    for (const int32_t id : ids)
        if (id < 0 || id >= cfg_.vocab) throw std::runtime_error("token id out of range");
    kv_reserve(lens_[slot] + (long long)ids.size(), true);  // G380 b: once for the whole prompt; a request may shrink
    chunk = std::min(chunk, max_rows_);
    std::vector<size_t> cut{0};  // the pieces' bounds in ids
    while (cut.back() < ids.size()) {
        size_t n = std::min((size_t)chunk, ids.size() - cut.back());
        if (align) n = std::min(n, (size_t)chunk - (size_t)((lens_[slot] + (long long)cut.back()) % chunk));
        cut.push_back(cut.back() + n);
    }
    const size_t parts = cut.size() - 1;
    // Debug/dump modes define records through final_norm/logits for every forward call, so retain the old path.
    // CARTHAGE_PREFILL_SKIP_INTERMEDIATE_HEAD=0 is the exact A/B escape hatch; default is the optimized path.
    const bool every_head = dump || stage_debug_ || quant_dump_ || !prefill_skip_intermediate_head_;
    // G366 d: consecutive batched pieces run as groups of up to share_ on one expert stream (forward). A run one
    // longer than a group splits evenly (2 + 2, not 3 + 1): a lone piece would pay a whole stream for itself.
    // Not with CARTHAGE_D_RESFUSE: a dense layer's fused epilogue leaves the next layer's quantised input in the
    // scratch every piece shares (Codex G366 d #1).
    const bool share = pc_.size() > 1 && !every_head && !xdet_dev_ && !d_resfuse_;
    auto batched = [&](size_t i) { return (int)(cut[i + 1] - cut[i]) >= moe_batch_min_; };
    struct Grp {  // the engine is back on its own buffers on every exit
        Engine& e;
        ~Grp() {
            if (!e.grp_n_) return;
            e.grp_n_ = 0;
            e.use_piece(0);
        }
    } grp{*this};
    // N35 stage 6 P2: this call's grid snapshots (GridSnap). A call that throws or is stopped keeps none of them
    // (review round 1 item 6), its in-flight copies ended first (round 1 item 2, Codex P2 item 1: snap_discard).
    // TEST ONLY (CARTHAGE_TEST_FAULT): snap_off_grid, a snapshot at every piece end; snap_group_only, none of a
    // group's last piece; snap_hold:MS, each group's events recorded after it behind a host sleep of MS ms (copies
    // that no host sync follows before the next group); snap_block, the harvest waits for them (the first version).
    static const bool off_grid = state_fault("snap_off_grid"), group_only = state_fault("snap_group_only"),
                      block = state_fault("snap_block");
    static const char* const hold_arg = state_fault("snap_hold");
    static const long hold_ms = hold_arg ? std::atol(hold_arg) : 0;
    struct Snaps {
        Engine& e;
        const int live = std::uncaught_exceptions();
        ~Snaps() {
            if (std::uncaught_exceptions() > live) e.snap_discard();
        }
    } snaps{*this};
    const bool take = grid_snaps_on_ && !snap_stage_.empty();
    const int grid = max_rows_;  // R: the largest pass, the C ABI's FRESH_CHUNK (stage 5: the shipped piece)
    if (take) {  // the blocks one group of this request can hold at once against the free ones: refused before any work
        size_t cells = 0;
        for (size_t i = 0, at = lens_[slot], cold = cold_[slot]; i < parts; at += cut[i + 1] - cut[i], ++i)
            if (off_grid || (cut[i + 1] - cut[i] == (size_t)grid && at % (size_t)grid == 0 && cold == at)) {
                ++cells;
                if (!off_grid) cold = at + grid;
            }
        const size_t need = std::min(cells, std::max<size_t>(1, pc_.size()));
        const size_t free = (size_t)std::count(snap_busy_.begin(), snap_busy_.end(), 0);
        if (need > free)
            throw std::runtime_error("grid snapshots: " + std::to_string(free) + " of " +
                                     std::to_string(snap_busy_.size()) + " staging blocks free, " +
                                     std::to_string(need) + " needed by this request; refused (staged snapshots of "
                                     "earlier requests are still owned)");
    }
    // N35 stage 6 P4 (engine.h set_stop): TEST ONLY (CARTHAGE_TEST_FAULT) stop_in_group:L and stop_no_restore
    static const char* const in_group_arg = state_fault("stop_in_group");
    static const int in_group = in_group_arg ? std::max(0, std::atoi(in_group_arg)) : 0;
    static const bool no_restore = state_fault("stop_no_restore");
    stop_layer_ = 0;
    int groups = 0;
    for (size_t i = 0; i < parts;) {
        // N5 G410: between groups (a group is one forward); the rows of the groups done stay, lens_ says how many
        if (stoppable && ((stop_ && stop_->load(std::memory_order_relaxed)) ||
                          (stop_after_ >= 0 && groups >= stop_after_ + (in_group > 0)))) {
            snap_discard();
            return true;
        }
        ++groups;
        size_t g = 1;
        if (share && batched(i)) {
            size_t run = 1;
            while (i + run < parts && batched(i + run)) ++run;
            const size_t pm = pc_.size();
            g = run <= pm ? run : pm >= 3 && run - pm == 1 ? pm - 1 : pm;
        }
        trace::Range pr("dense.prefill_chunk");
        if (g > 1) grp_n_ = (int)g;
        size_t rows = 0;
        for (size_t j = 0; j < g; ++j) {
            const size_t s = cut[i + j], n = cut[i + j + 1] - s;
            std::vector<int32_t> part(ids.begin() + s, ids.begin() + s + n);
            std::vector<int64_t> sl(n, slot), pos(n);
            for (size_t r = 0; r < n; ++r) pos[r] = lens_[slot] + rows + r;
            if (g > 1) use_piece((int)j);
            stage_rows(part, sl, pos);
            if (g > 1) {
                Piece& c = pc_[j];
                c.S = (int)n; c.contiguous = rows_contiguous_; c.long_rows = long_rows_; c.pending = false;
            }
            rows += n;
        }
        // which pieces complete a whole grid cell on cold rows (G581: the state a cold prefill of that prefix has);
        // each takes a free staging block (2g of them: engine.h snap_stage_ states the bound)
        int cold = cold_[slot];
        if (take) snap_settle(false);  // the earlier groups' snapshots whose copies have ended: no wait
        for (size_t j = 0, at = lens_[slot]; j < g; at += cut[i + j + 1] - cut[i + j], ++j) {
            const size_t n = cut[i + j + 1] - cut[i + j];
            const bool cell = n == (size_t)grid && at % (size_t)grid == 0 && (size_t)cold == at;
            if (cell) cold = (int)(at + n);
            if (!take || !(cell || off_grid) || (group_only && j + 1 == g)) continue;
            const auto free = std::find(snap_busy_.begin(), snap_busy_.end(), 0);
            if (free == snap_busy_.end())  // the bound above broken: refused by name, never a wait
                throw std::runtime_error("grid snapshots: all " + std::to_string(snap_busy_.size()) +
                                         " staging blocks still owned");
            const int b = (int)(free - snap_busy_.begin());
            // the pending record first (capacity reserved at load): a throw leaves the block free (Codex round 4 item 2)
            snap_pend_.push_back({b, slot, (int)(at + n), grid, gen_[slot], kv_epoch_[slot], snap_call_, {}});
            snap_busy_[b] = 1;
            snap_rec_[b] = 0;
            snap_of_[j] = b;
        }
        snap_slot_ = slot;
        const bool produce_logits = (i + g == parts && final_head) || every_head;
        struct Xdet {  // N5 E52: the trace records eager prefill passes only, and stops recording on any exit
            bool& on;
            ~Xdet() { on = false; }
        } xdet{xdet_prefill_};
        xdet_prefill_ = xdet_dev_ != nullptr;
        // N35 stage 6 P4: a batched group may stop after any MoE layer (forward); its start state is then loaded back
        // from this call's grid snapshot at lens_ when the previous group took one, else from a copy queued now (on the
        // compute stream, before the group's first launch: no sync)
        struct Cancel {
            Engine& e;
            ~Cancel() { e.cancel_pass_ = false; e.stop_at_layer_ = 0; e.stopped_layers_ = 0; }
        } cancel{*this};
        cancel_pass_ = stoppable && batched(i) && (stop_ || stop_after_ >= 0);
        stop_at_layer_ = cancel_pass_ && in_group && stop_after_ >= 0 && groups - 1 == stop_after_ ? in_group : 0;
        const void* start = nullptr;
        if (cancel_pass_ && dn_layers_) {
            start = group_start_state(slot, lens_[slot]);
            if (!start) {
                dn_copy(slot, -1, false, cancel_ckpt_, nullptr, false);
                start = cancel_ckpt_;
            }
        }
        forward(g > 1 ? pc_[0].S : (int)rows, true, produce_logits);
        if (g > 1) {
            grp_n_ = 0;
            use_piece(0);
        }
        if (stopped_layers_) {  // nothing of the group is committed: lens_, cold_ and tok_ stay at its start
            stop_layer_ = stopped_layers_;
            // one sync, on this path only (dn_copy's default): the slot is marked torn while the copies are queued and
            // whole again after them, so the next prefill on it resumes from the group's start
            if (start && !no_restore) dn_copy(slot, -1, false, nullptr, start, true);
            snap_discard();
            return true;
        }
        for (size_t j = 0, at = lens_[slot]; j < g; ++j) {  // the prompt ids at their positions (GridSnap::ids)
            const size_t n = cut[i + j + 1] - cut[i + j];
            if (!tok_[slot].empty())
                std::copy(ids.begin() + cut[i + j], ids.begin() + cut[i + j] + n, tok_[slot].begin() + at);
            at += n;
        }
        lens_[slot] += rows;  // the group is committed before its snapshots are taken (a failure below drops them)
        cold_[slot] = cold;
        for (size_t j = 0; j < g && take; ++j) {  // (snap_of_ is empty without DeltaNet layers)
            const int b = snap_of_[j];
            if (b < 0) continue;
            for (SnapPend& p : snap_pend_)  // the prefix ids now, while they are the slot's (GridSnap::ids)
                if (p.block == b && p.call == snap_call_)
                    p.ids.assign(tok_[slot].begin(), tok_[slot].begin() + p.pos);
            if (hold_ms && !snap_rec_[b]) {
                CK(cudaLaunchHostFunc(st_, snap_sleep, (void*)(intptr_t)hold_ms));
                CK(cudaEventRecord(snap_ev_[b], st_));
                snap_rec_[b] = 1;
            }
            snap_of_[j] = -1;
        }
        // the host takes a snapshot once its event has completed, never waiting here: the group's own syncs (each
        // MoE layer's routing sync) follow every copy, so the query finds it done; a copy no sync has covered yet
        // stays owned in staging until a later group's check or take_grid_snapshots
        if (take) snap_settle(block);
        i += g;
    }
    return false;
}

// N35 stage 6 P4: the state block of this call's grid snapshot at pos on slot (the state after rows [0, pos)), still in
// its staging block or already taken from it; nullptr when the call took none there. The staging bytes are read by a
// copy queued after the ones that wrote them, on the same stream.
const void* Engine::group_start_state(int slot, int pos) const {
    for (const SnapPend& p : snap_pend_)
        if (p.call == snap_call_ && p.slot == slot && p.pos == pos) return snap_stage_[p.block];
    for (const GridSnap& r : grid_snaps_)
        if (r.call == snap_call_ && r.slot == slot && r.pos == pos && r.state.size() == state_bytes()) return r.state.data();
    return nullptr;
}

// N35 stage 6 P2 (Codex round 3 item 1): a request's grid snapshots are published only when the whole call succeeds;
// a throw after prefill_rows (the read-back) discards them, its blocks freed. TEST ONLY (CARTHAGE_TEST_FAULT):
// prefill_readback_throw:N, the Nth read-back of prefill / prefill_greedy in the process throws in its place;
// snap_publish_failed, the snapshots kept (round 2).
struct Engine::SnapRequest {
    Engine& e;
    const int live = std::uncaught_exceptions();
    explicit SnapRequest(Engine& en) : e(en) {
        static const char* const arg = state_fault("prefill_readback_throw");
        static const long at = arg ? std::atol(arg) : 0;
        static long n = 0;
        if (at && ++n == at) {
            e.snap_discard_unless_kept();
            throw std::runtime_error("test fault: prefill_readback_throw");
        }
    }
    SnapRequest(const SnapRequest&) = delete;
    SnapRequest& operator=(const SnapRequest&) = delete;
    ~SnapRequest() {
        if (std::uncaught_exceptions() > live) e.snap_discard_unless_kept();
    }
};

void Engine::snap_discard_unless_kept() {
    static const bool kept = state_fault("snap_publish_failed");
    if (!kept) snap_discard();
}

std::vector<float> Engine::prefill(int slot, const std::vector<int32_t>& ids, int chunk, bool align) {
    prefill_stopped_ = false;
    if ((prefill_stopped_ = prefill_rows(slot, ids, chunk, true, align, true))) return {};
    const SnapRequest request(*this);
    return logits_to_host(1);
}

int32_t Engine::prefill_greedy(int slot, const std::vector<int32_t>& ids, int chunk, bool align) {
    prefill_stopped_ = false;
    if ((prefill_stopped_ = prefill_rows(slot, ids, chunk, true, align, true))) return -1;
    const SnapRequest request(*this);
    if (cfg_.logits_div != 1.f || cfg_.final_softcap > 0.f) {
        // Exactly the historical argmax of the transformed fp32 logits: a saturating soft-cap can make distinct fp16
        // logits equal after the transform, and that tie must resolve as before (lowest index of the capped values).
        std::vector<float> lg;
        logits_to_host(1, lg);
        return argmax_greedy(lg.data(), (int)lg.size());
    }
    return argmax_to_host();
}

void Engine::decode_logits(int slot, int32_t token, std::vector<float>& out) {
    check_slot(slot);
    if (lens_[slot] >= max_len_) throw std::runtime_error("context overflow");
    stage_rows({token}, {slot}, {lens_[slot]});
    run_rows(1, false);
    lens_[slot] += 1;
    logits_to_host(1, out);
}

void Engine::prefill_kv(int slot, const std::vector<int32_t>& ids, int chunk, bool align) {
    prefill_rows(slot, ids, chunk, false, align);
}

std::vector<float> Engine::step(const std::vector<std::pair<int, std::vector<int32_t>>>& batch) {
    std::vector<int32_t> ids;
    std::vector<int64_t> sl, pos;
    std::vector<bool> seen(n_slots_, false);
    for (auto& [slot, toks] : batch) {
        if (slot < 0 || slot >= n_slots_ || seen[slot] || toks.empty()) throw std::runtime_error("bad step batch");
        if (lens_[slot] + (int)toks.size() > max_len_) throw std::runtime_error("context overflow");
        seen[slot] = true;
        for (size_t i = 0; i < toks.size(); ++i) { ids.push_back(toks[i]); sl.push_back(slot); pos.push_back(lens_[slot] + i); }
    }
    if ((int)ids.size() > 2 * GRAPH_MAX_ROWS) throw std::runtime_error("step supports at most 16 rows");
    stage_rows(ids, sl, pos);
    run_rows((int)ids.size(), false);
    for (auto& [slot, toks] : batch) lens_[slot] += toks.size();
    return logits_to_host((int)ids.size());
}

std::vector<int32_t> Engine::step_greedy(const std::vector<std::pair<int, int32_t>>& batch) {
    // serving decode: one token per slot, argmax on the device (no full-logits copy), B token ids back
    std::vector<int32_t> ids;
    std::vector<int64_t> sl, pos;
    std::vector<bool> seen(n_slots_, false);
    for (auto& [slot, tok] : batch) {
        if (slot < 0 || slot >= n_slots_ || seen[slot]) throw std::runtime_error("bad step_greedy batch");
        seen[slot] = true;
        if (lens_[slot] + 1 > max_len_) throw std::runtime_error("context overflow");
        ids.push_back(tok); sl.push_back(slot); pos.push_back(lens_[slot]);
    }
    const int R = (int)ids.size();
    if (R < 1 || R > 2 * GRAPH_MAX_ROWS) throw std::runtime_error("step_greedy: 1..16 rows");
    stage_rows(ids, sl, pos);
    run_rows(R, false);
    greedy_argmax(R);
    CK(cudaMemcpyAsync(host_argmax_, argmax_, R * 4, cudaMemcpyDeviceToHost, st_));
    {
        trace::Range w("dense.host_sync");  // dependency wait: the host blocks until the rows' tokens exist
        CK(cudaStreamSynchronize(st_));
    }
    for (auto& [slot, tok] : batch) lens_[slot] += 1;
    return std::vector<int32_t>(host_argmax_, host_argmax_ + R);
}

uint64_t Engine::logits_digest(int R, uint64_t h) {
    std::vector<__half> lg((size_t)R * cfg_.vocab);
    CK(cudaMemcpyAsync(lg.data(), logits_, lg.size() * 2, cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    return fnv1a64(lg.data(), lg.size() * 2, h);
}

uint64_t Engine::kv_digest(uint64_t h) {
    CK(cudaStreamSynchronize(st_));  // N5 G425: the blocking copies below run on the default stream, unordered with st_
    if (cfg_.num_experts > 0 && !kv8_ && !cfg_.kv_lora_rank && n_slots_ == 1) {
        // G380 b: an MoE engine's committed rows, by (buffer, head, position): the same bytes in the fixed layout
        // (stride max_len) and the elastic one (stride kv_cap), so the two compare
        const size_t hb = (size_t)cfg_.head_dim * 2, n = (size_t)lens_[0] * hb, stride = (size_t)kv_cap_ * hb;
        std::vector<unsigned char> b(n);
        for (size_t i = 0; n && i < kc_.size(); ++i)
            for (const __half* p : {kc_[i], vc_[i]})
                for (int hd = 0; p && hd < cfg_.kv_heads; ++hd) {  // (no cache on a DeltaNet layer)
                    CK(cudaMemcpy(b.data(), (const uint8_t*)p + hd * stride, n, cudaMemcpyDeviceToHost));
                    h = fnv1a64(b.data(), n, h);
                }
        return dn_digest(h);
    }
    std::vector<unsigned char> b(std::max(kc_bytes_, vc_bytes_));
    const size_t ns = kv8_ ? kc_bytes_ / (kv8v_ ? 2 : 1) / KV8_GROUP * 2 : 0;  // KV8: one fp16 scale per group
    for (size_t i = 0; i < kc_.size(); ++i)
        for (const auto& [p, n] : {std::pair<const void*, size_t>{kc_[i], kc_bytes_}, {vc_[i], vc_bytes_},
                                   {kv8_ ? ks_[i] : nullptr, ns}, {kv8_ ? vs_[i] : nullptr, ns}}) {
            if (!p) continue;  // MLA: no value cache; KV8V: no key scales
            CK(cudaMemcpyAsync(b.data(), p, n, cudaMemcpyDeviceToHost, st_));
            CK(cudaStreamSynchronize(st_));
            h = fnv1a64(b.data(), n, h);
        }
    return dn_digest(h);
}

// N35 P6: every slot's recurrent state after the K / V, layer by layer (S, then the conv's window). No DeltaNet
// layer: h unchanged, so the other families' digests are what they were.
uint64_t Engine::dn_digest(uint64_t h) {
    std::vector<unsigned char> b(std::max(dn_s_bytes_, dn_win_bytes_));
    for (size_t i = 0; i < dn_s_.size(); ++i)
        for (const auto& [p, n] : {std::pair<const void*, size_t>{dn_s_[i], dn_s_bytes_}, {dn_win_[i], dn_win_bytes_}}) {
            if (!p) continue;
            CK(cudaMemcpyAsync(b.data(), p, n, cudaMemcpyDeviceToHost, st_));
            CK(cudaStreamSynchronize(st_));
            h = fnv1a64(b.data(), n, h);
        }
    return h;
}

std::vector<int32_t> Engine::verify_greedy(int slot, const std::vector<int32_t>& toks) {
    check_slot(slot);
    const int R = (int)toks.size();
    if (R < 1 || R > 2 * GRAPH_MAX_ROWS) throw std::runtime_error("verify_greedy: 1..16 rows");
    if (lens_[slot] + R > max_len_) throw std::runtime_error("context overflow");
    std::vector<int64_t> sl(R, slot), pos(R);
    for (int i = 0; i < R; ++i) pos[i] = lens_[slot] + i;
    stage_rows(toks, sl, pos);
    run_rows(R, false);
    ++(graph_eligible(R, false) ? graph_verify_passes_ : eager_verify_passes_);  // G162: run_rows returned = submitted
    max_verify_rows_ = std::max(max_verify_rows_, (uint64_t)R);
    greedy_argmax(R);
    CK(cudaMemcpyAsync(host_argmax_, argmax_, R * 4, cudaMemcpyDeviceToHost, st_));
    {
        trace::Range w("dense.host_sync");  // dependency wait: the host blocks until the rows' tokens exist
        CK(cudaStreamSynchronize(st_));
    }
    lens_[slot] += R;
    return std::vector<int32_t>(host_argmax_, host_argmax_ + R);
}

int Engine::decode_greedy(int slot, int32_t token) {
    check_slot(slot);
    if (lens_[slot] >= max_len_) throw std::runtime_error("context overflow");
    stage_rows({token}, {slot}, {lens_[slot]});
    run_rows(1, false);
    const int32_t tok = argmax_to_host();
    lens_[slot] += 1;
    return tok;
}

}  // namespace carthage
