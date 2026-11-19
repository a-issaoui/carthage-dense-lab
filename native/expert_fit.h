// N5 G621 b: the expert-cache fit, the one formula Engine::expert_fit uses (and tools/carthage_cost/moe.py fit_plan
// mirrors, held equal by tests/test_expert_fit.py). Host arithmetic only, no device call: every input is a measured
// or derived byte count the caller states.
//
// The worst-case device cost of one cudaMalloc of S bytes (Codex round 2, N5 G621 b): S >= one granule g takes its own
// region, rounded up to a multiple of g (the X5 allocation probe, research/x5/results/alloc_probe_2026-11-02.txt
// [measured]); below g it is sub-allocated in shared g chunks, and a new one may need a fresh chunk, so it is charged
// one whole granule. Freeing gives back for certain only the regions a buffer owned whole: a sub-granule buffer's
// chunk may hold other allocations, so it is credited nothing. g is cudaMalloc's granularity on this device, measured
// at load when the automatic fit will run (Engine::alloc_gran_, engine_load.cu measured_alloc_granularity).
//
// The slab (kv_slab_fit) replaces the fixed KV buffers by one allocation of the KV at max_len (`kept`) plus n blocks;
// the device must end at or below `target` (the server's cap less its reserve, the same two numbers its post-load
// admission adds: server_main.cpp). Out of the slab's scope (Engine::kv_slab_eligible) the cache is allocated alone.
// Before G621 the engine took n = floor((target - used) / block) and assumed the slab cost exactly the bytes it held:
// on KAT at max_len 24,576 the slab (480 MiB + 1,058 blocks = 2,166.19 MiB) took 2,168 MiB, 1.81 MiB above the target.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace carthage {

// the device bytes one new cudaMalloc of s bytes may take: whole granules, one at least (0 for nothing)
inline long long device_cost(long long s, long long gran) { return s > 0 ? (s + gran - 1) / gran * gran : 0; }

// what freeing the KV buffers gives back for certain: the regions of those of at least one granule, whole; nothing for
// a sub-granule buffer
inline long long kv_freed_granules(const std::vector<long long>& bufs, long long gran) {
    long long n = 0;
    for (long long b : bufs)
        if (b >= gran) n += device_cost(b, gran);
    return n;
}

// the most blocks n in [0, all] with used - freed + device_cost(kept + n x block) <= target, within what is free
// (0 when nothing fits, or on a non-positive block or granule)
inline long long expert_fit_blocks(long long target, long long used, long long free, long long block, long long gran,
                                   long long all, long long kept, long long freed) {
    if (block <= 0 || gran <= 0 || all <= 0) return 0;
    const long long room = std::min(target - used, free) + freed;  // never above what is free
    if (room < 0) return 0;
    const long long whole = room / gran * gran;  // the new allocation is whole granules
    return whole > kept ? std::min((whole - kept) / block, all) : 0;
}

// the device is above its target before the fit, even after what the fit can free (Codex round 4): no cache keeps it
// under the cap, so the load must stop; over: the bytes above the target
struct ExpertFitRefused : std::runtime_error {
    long long over;
    ExpertFitRefused(const std::string& what, long long by) : std::runtime_error(what), over(by) {}
};

struct ExpertFitPlan {
    long long blocks = 0;
    bool slab = false;  // the cache and the KV in one slab (else the cache alone, the KV buffers kept)
};

// Engine::expert_fit's choice: of the slab (in its scope, at most all - 1 blocks: kv_slab_eligible) and the cache
// alone, the one with more blocks, the slab on a tie. bufs: the fixed KV buffers' sizes; kept: the slab's KV at
// max_len (their sum in the fp16 layout)
inline ExpertFitPlan expert_fit_plan(long long target, long long used, long long free, long long block, long long gran,
                                     long long all, const std::vector<long long>& bufs, long long kept, bool scope) {
    if (block <= 0 || gran <= 0 || all <= 0) return {};
    // what the fit can free at most: the slab's KV regions less the slab's own KV (in its scope; nothing alone)
    const long long freeable = scope ? std::max(0LL, kv_freed_granules(bufs, gran) - device_cost(kept, gran)) : 0;
    if (used - freeable > target) {
        constexpr double M = 1048576.0;
        char m[384];
        std::snprintf(m, sizeof m, "expert fit: the device holds %.1f MiB before the expert cache, %.1f MiB over the "
                      "target of %.1f MiB after what the fit can free (%.1f MiB): the load must stop (lower --max-len "
                      "or raise the cap)", (double)used / M, (double)(used - freeable - target) / M, (double)target / M,
                      (double)freeable / M);
        throw ExpertFitRefused(m, used - freeable - target);
    }
    const long long alone = expert_fit_blocks(target, used, free, block, gran, all, 0, 0);
    if (scope) {
        const long long n = std::min(expert_fit_blocks(target, used, free, block, gran, all, kept,
                                                       kv_freed_granules(bufs, gran)), all - 1);
        if (n >= 1 && n >= alone) return {n, true};
    }
    return {alone, false};
}

}  // namespace carthage
