// CPU tests of native/expert_fit.h, the expert-cache fit (N5 G621 b). Exit 0 iff every check passes.
// `test_expert_fit eval`: one plan per stdin line "target used free block gran all kept scope nbuf buf...", printed as
// "blocks slab|alone" (tests/test_expert_fit.py holds tools/carthage_cost/moe.py fit_plan equal to it).
#include "expert_fit.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { printf("FAIL %s\n", msg); ++fails; } else printf("ok   %s\n", msg); } while (0)

using carthage::device_cost;
using carthage::expert_fit_plan;
using carthage::ExpertFitPlan;
using carthage::kv_freed_granules;

static constexpr long long MIB = 1 << 20, G = 2 * MIB;

struct Case {
    long long target, used, free, block, gran, all;
    std::vector<long long> bufs;
    long long kept;
    bool scope;
};

static ExpertFitPlan plan(const Case& c) {
    return expert_fit_plan(c.target, c.used, c.free, c.block, c.gran, c.all, c.bufs, c.kept, c.scope);
}

// the worst case after the plan (Codex round 2): what the device held, less the regions the freed KV buffers owned
// whole (a sub-granule buffer gives nothing back: its chunk may hold other allocations), plus the new allocation in
// whole granules (a sub-granule one may need a fresh chunk)
static long long after(const Case& c, long long n, bool slab) {
    long long freed = 0;
    if (slab)
        for (long long b : c.bufs) freed += b >= c.gran ? (b + c.gran - 1) / c.gran * c.gran : 0;
    const long long s = (slab ? c.kept : 0) + n * c.block;
    return c.used - freed + (s > 0 ? (s + c.gran - 1) / c.gran * c.gran : 0);
}

static bool fits(const Case& c, long long n, bool slab) {
    return after(c, n, slab) <= c.target && after(c, n, slab) - c.used <= c.free;
}

int main(int argc, char** argv) {
    if (argc == 2 && !strcmp(argv[1], "eval")) {
        Case c{};
        int scope = 0, nbuf = 0;
        while (scanf("%lld %lld %lld %lld %lld %lld %lld %d %d", &c.target, &c.used, &c.free, &c.block, &c.gran, &c.all,
                     &c.kept, &scope, &nbuf) == 9 && nbuf >= 0) {
            c.bufs.assign((size_t)nbuf, 0);
            for (long long& b : c.bufs)
                if (scanf("%lld", &b) != 1) return 2;
            c.scope = scope != 0;
            try {
                const ExpertFitPlan p = plan(c);
                printf("%lld %s\n", p.blocks, p.slab ? "slab" : "alone");
            } catch (const carthage::ExpertFitRefused& e) {
                printf("refused %lld\n", e.over);
            }
        }
        return 0;
    }
    // KAT-Coder at max_len 24,576 under the server's default cap (research/n5/results/n35/e2e_preflight/refused_startup.log):
    // cap 3,600 MiB less the 16 MiB reserve; 20 KV buffers of 24 MiB (10 attention layers, K and V); one block
    // 1,671,168 B (tests/test_carthage_cost_moe.py, from the header); the device held 1,897.8 MiB before the fit
    // [measured twice: 3,585.8 - (2,168 - 480) with the auto fit, 3,571.8 - 1,674 with the explicit 1,050 blocks]
    Case kat{3584 * MIB, 1897 * MIB + 8 * MIB / 10, 3721 * MIB, 1671168, G, 40 * 256,
             std::vector<long long>(20, 24 * MIB), 480 * MIB, true};
    const long long old = (kat.target - kat.used) / kat.block;  // the formula before G621
    CHECK(old == 1058 && after(kat, old, true) > kat.target, "KAT: the old fit's 1,058 blocks leave the device above the target");
    const long long slab = kat.kept + old * kat.block;
    CHECK(device_cost(slab, kat.gran) - slab == 1900544 && after(kat, old, true) - kat.target == 1887436,
          "KAT: the slab's rounding to a granule (1.8125 MiB) less the fit's 0.0125 MiB slack: 1.8 MiB above, as measured");
    const ExpertFitPlan p = plan(kat);
    CHECK(p.blocks == 1057 && p.slab, "KAT: the plan is 1,057 blocks in the slab");
    CHECK(fits(kat, p.blocks, true) && !fits(kat, p.blocks + 1, true), "KAT: the most blocks that keep the device at or below the target");
    CHECK(kat.target - after(kat, p.blocks, true) < kat.block + kat.gran, "KAT: less than a block and a granule left unused");
    Case out = kat;
    out.scope = false;  // a sliding window, kv8, two slots...: the fixed layout stays, the cache alone
    const ExpertFitPlan a = plan(out);
    CHECK(!a.slab && fits(out, a.blocks, false) && !fits(out, a.blocks + 1, false), "out of the slab's scope: the cache alone");
    // Codex round 2 P0 #1: a 1 MiB allocation, four 1 MiB KV buffers, 1 MiB more: the KV shares its chunks with the
    // others, so freeing it gives nothing back for certain; target 103 MiB over 100 MiB in use
    Case four{103 * MIB, 100 * MIB, 3000 * MIB, MIB, G, 64, std::vector<long long>(4, MIB), 4 * MIB, true};
    CHECK(kv_freed_granules(four.bufs, G) == 0, "sub-granule KV buffers are credited nothing");
    CHECK(plan(four).blocks == 2 && !plan(four).slab && after(four, 2, false) <= four.target,
          "four 1 MiB buffers: no slab, the cache alone in the one whole granule the room holds, at most 103 MiB");
    CHECK(kv_freed_granules({3 * MIB, MIB, MIB / 2}, G) == 4 * MIB, "a region whole, the sub-granule buffers nothing");
    // Codex round 3 P1: the slab reaching every expert is capped at all - 1 (the slab's scope), not dropped for a cache
    // alone that holds none: four 3 MiB KV regions (16 MiB freed), 12 MiB kept, no room besides
    Case edge{100 * MIB, 100 * MIB, 16 * MIB, MIB, G, 4, std::vector<long long>(4, 3 * MIB), 12 * MIB, true};
    CHECK(plan(edge).blocks == 3 && plan(edge).slab && fits(edge, 3, true), "a slab of every expert but one: {3, slab}");
    // Codex round 4: the device already above its target before the fit (104 MiB used, target 102 MiB, nothing the fit
    // can free): refused by name, 2.0 MiB over, the load must stop - never {0, alone} with the device over the cap
    Case over{102 * MIB, 104 * MIB, 3000 * MIB, MIB, G, 64, {}, 0, true};
    std::string why;
    long long by = 0;
    try { plan(over); } catch (const carthage::ExpertFitRefused& e) { why = e.what(); by = e.over; }
    CHECK(by == 2 * MIB && why.find("2.0 MiB over") != std::string::npos && why.find("the load must stop") != std::string::npos,
          "the device above its target before the fit: refused by name, 2.0 MiB over");
    Case regions = over;  // the slab could free the KV regions, less the slab's own KV: 8 MiB of regions, 4 MiB kept
    regions.bufs.assign(2, 4 * MIB);
    regions.kept = 4 * MIB;
    CHECK(plan(regions).blocks == 2 && plan(regions).slab && after(regions, 2, true) == regions.target,
          "what the fit can free brings the device under the target: no refusal, a 2-block slab at exactly 102 MiB");
    regions.kept = 8 * MIB;
    by = 0;
    try { plan(regions); } catch (const carthage::ExpertFitRefused& e) { by = e.over; }
    CHECK(by == 2 * MIB, "a slab keeping all it frees frees nothing: refused");
    // Codex round 2 P0 #2: 1 MiB of slack over 100 MiB: a sub-granule cache may need a fresh 2 MiB chunk
    Case slack{101 * MIB, 100 * MIB, 3000 * MIB, 61440, G, 16, {}, 0, true};
    CHECK(device_cost(1, G) == G && device_cost(0, G) == 0, "a new allocation below one granule costs one granule");
    CHECK(plan(slack).blocks == 0, "1 MiB of slack: no block (a sub-granule cache is charged a whole granule)");
    // a sweep of used values across four granules, block sizes on and off the granule, KV layouts, granules
    bool ok = true, tight = true;
    for (long long gran : {G, 64 * 1024LL, 4 * MIB})
        for (long long blk : {1671168LL, 2506752LL, 61440LL, 4 * MIB, 3 * MIB + 7})
            for (const std::vector<long long>& bufs : {std::vector<long long>{}, std::vector<long long>(20, 24 * MIB),
                                                       std::vector<long long>(4, MIB), std::vector<long long>{3 * MIB / 2}})
                for (long long u = 1800 * MIB; u < 1808 * MIB; u += 64 * 1024 + 3) {
                    Case c = kat;
                    c.gran = gran;
                    c.block = blk;
                    c.bufs = bufs;
                    c.kept = 0;
                    for (long long b : bufs) c.kept += b;
                    c.used = u;
                    const ExpertFitPlan q = plan(c);
                    ok &= q.blocks >= 0 && q.blocks <= c.all && (q.blocks == 0 || fits(c, q.blocks, q.slab));
                    tight &= q.blocks == c.all || !fits(c, q.blocks + 1, q.slab);
                }
    CHECK(ok, "a sweep: the plan never leaves the device above the target");
    CHECK(tight, "a sweep: one block more never fits");
    // the tiny models' caches: room for 3.5 blocks in whole 4 KiB granules gives 3 (tests/test_ne1_adaptive.py under
    // CARTHAGE_TEST_ALLOC_GRAN=4096), in 2 MiB granules none
    Case tiny{100 * MIB + 7 * 61440 / 2, 100 * MIB, 3000 * MIB, 61440, 4096, 16, {}, 0, true};
    CHECK(plan(tiny).blocks == 3, "room for 3.5 blocks in 4 KiB granules gives 3");
    tiny.gran = G;
    CHECK(plan(tiny).blocks == 0, "room for 3.5 blocks below one 2 MiB granule gives none");
    tiny.target = tiny.used + 1000 * MIB;
    CHECK(plan(tiny).blocks == 16 && !plan(tiny).slab, "every expert: the cache alone, never more");
    tiny.target = tiny.used - 1;
    bool refused = false;
    try { plan(tiny); } catch (const carthage::ExpertFitRefused& e) { refused = e.over == 1; }
    CHECK(refused, "a target below the memory in use: refused, 1 B over");
    tiny.target = tiny.used + 1000 * MIB;
    tiny.free = tiny.block * 2;
    CHECK(plan(tiny).blocks == 0, "never above what is free: two blocks below one granule hold none");
    tiny.gran = 4096;
    CHECK(plan(tiny).blocks == 2, "never above what is free: two blocks in 4 KiB granules");
    tiny.block = 0;
    CHECK(plan(tiny).blocks == 0, "a zero block: 0");
    printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
