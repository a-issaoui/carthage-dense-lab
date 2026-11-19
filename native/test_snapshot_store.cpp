// CPU tests of native/snapshot_store.h, the host store of a recurrent slot's grid snapshots (N35 stage 6 P3). Exit 0
// iff every check passes. `test_snapshot_store MUTANT` runs the same checks with one TEST ONLY mutant on
// (evict_pinned, evict_keep_index, key_ignores=FIELD): tests/test_snapshot_store.py requires each to fail its check.
#include "snapshot_store.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using carthage::SnapshotKey;
using carthage::SnapshotStore;

static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { printf("FAIL %s\n", msg); ++fails; } else printf("ok   %s\n", msg); } while (0)

static long long allocs = 0, live = 0;
static void* test_alloc(size_t n) { ++allocs; ++live; return std::malloc(n); }
static void test_release(void* p) { --live; std::free(p); }

static SnapshotKey base_key() {
    SnapshotKey k;
    k.model = "model-a"; k.binary = "bin-a"; k.grid = 4; k.group = 3; k.batch_min = 48; k.row_class = 16;
    k.layout = "dn2:S64+W16:fp32"; k.kv_format = "fp16"; k.device = "sm75"; k.knobs = "CARTHAGE_X=1";
    return k;
}

static std::vector<int32_t> ids(int n, int seed = 1) {
    std::vector<int32_t> v((size_t)n);
    for (int i = 0; i < n; ++i) v[(size_t)i] = (seed + 7 * i) % 97;
    return v;
}

static std::vector<char> block(size_t n, char c) { return std::vector<char>(n, c); }

int main(int argc, char** argv) {
    SnapshotStore::Faults f;
    if (argc > 1) {
        const std::string m = argv[1];
        if (m == "evict_pinned") f.evict_pinned = true;
        else if (m == "evict_keep_index") f.evict_keep_index = true;
        else if (m == "leak_on_throw") f.leak_on_throw = true;
        else if (m.rfind("key_ignores=", 0) == 0) f.key_ignores = m.substr(12);
        else { printf("unknown mutant %s\n", m.c_str()); return 2; }
    }
    const SnapshotStore::Alloc A{test_alloc, test_release};
    const size_t EB = 64;
    const SnapshotKey K = base_key();
    const std::vector<int32_t> P = ids(16);

    {  // the key: every field takes part, the version leads
        const std::string s = K.serialise();
        CHECK(s.rfind("v" + std::to_string(SnapshotKey::VERSION) + ";", 0) == 0, "the serialised key starts with its version");
        for (const char* field : {"model=", "binary=", "grid=", "group=", "batch_min=", "row_class=", "layout=",
                                  "kv_format=", "device=", "knobs="})
            CHECK(s.find(std::string(";") + field) != std::string::npos, field);
    }
    {  // a key differing in any one field is a miss
        struct Mut { const char* name; void (*apply)(SnapshotKey&); };
        const Mut muts[] = {
            {"model", [](SnapshotKey& k) { k.model = "model-b"; }},
            {"binary", [](SnapshotKey& k) { k.binary = "bin-b"; }},
            {"grid", [](SnapshotKey& k) { k.grid = 8; }},
            {"group", [](SnapshotKey& k) { k.group = 1; }},
            {"batch_min", [](SnapshotKey& k) { k.batch_min = 17; }},
            {"row_class", [](SnapshotKey& k) { k.row_class = 8; }},
            {"layout", [](SnapshotKey& k) { k.layout = "dn2:S64+W8:fp32"; }},
            {"kv_format", [](SnapshotKey& k) { k.kv_format = "kv8"; }},
            {"device", [](SnapshotKey& k) { k.device = "sm86"; }},
            {"knobs", [](SnapshotKey& k) { k.knobs = "CARTHAGE_X=2"; }},
        };
        SnapshotStore s(EB, 4 * EB, A, f);
        const auto b = block(EB, 1);
        CHECK(s.put(K, P.data(), 8, b.data()), "put within the cap");
        CHECK(s.find(K, P.data(), 8) != nullptr, "the same key, position and ids is a hit");
        for (const Mut& m : muts) {
            SnapshotKey k2 = K;
            m.apply(k2);
            CHECK(s.find(k2, P.data(), 8) == nullptr, (std::string("a key differing in ") + m.name + " is a miss").c_str());
        }
    }
    {  // exact ids: one id changed below pos is a miss, above pos is not looked at; another position is a miss
        SnapshotStore s(EB, 4 * EB, A, f);
        const auto b = block(EB, 2);
        s.put(K, P.data(), 8, b.data());
        std::vector<int32_t> q = P;
        q[3] ^= 1;
        CHECK(s.find(K, q.data(), 8) == nullptr, "one prefix id changed is a miss");
        q = P;
        q[12] ^= 1;
        CHECK(s.find(K, q.data(), 8) != nullptr, "an id past the position is not part of the entry");
        CHECK(s.find(K, P.data(), 12) == nullptr, "another position is a miss");
        const auto* e = s.find(K, P.data(), 8);
        CHECK(e && std::memcmp(e->bytes, b.data(), EB) == 0, "the bytes are the ones published");
    }
    {  // the ledger: nothing allocated past the cap; a refused admission is counted; eviction is LRU, never pinned
        allocs = 0;
        SnapshotStore s(EB, 2 * EB, A, f);
        const auto b1 = block(EB, 1), b2 = block(EB, 2), b3 = block(EB, 3);
        s.set_pin(4);
        CHECK(s.put(K, P.data(), 4, b1.data()) && s.put(K, P.data(), 8, b2.data()), "two entries in a cap of two");
        CHECK(s.ledger_bytes() == 2 * EB && allocs == 2, "the ledger charges both buffers");
        CHECK(s.put(K, P.data(), 12, b3.data()), "a third publication evicts");
        CHECK(allocs == 2 && s.ledger_bytes() <= s.cap_bytes(), "no allocation past the cap");
        CHECK(s.find(K, P.data(), 4) != nullptr, "the pinned entry is never evicted");
        CHECK(s.find(K, P.data(), 8) == nullptr && s.stats().evicted == 1, "the unpinned one was evicted, counted");
        const auto* e12 = s.find(K, P.data(), 12);
        CHECK(e12 && std::memcmp(e12->bytes, b3.data(), EB) == 0, "the new entry holds its own bytes");
        CHECK(s.find(K, P.data(), 8) == nullptr, "an evicted entry's index is gone with it");
        s.drop_above(4);
        s.set_pin(-1);
        CHECK(s.put(K, P.data(), 8, b2.data()) && s.put(K, P.data(), 12, b3.data()), "refilled after invalidation");
        s.find(K, P.data(), 8);  // 8 is now the more recently used
        CHECK(s.put(K, P.data(), 16, b1.data()), "a publication evicts the least recently used");
        CHECK(s.find(K, P.data(), 12, false) == nullptr && s.find(K, P.data(), 8, false) != nullptr,
              "LRU: the entry used least recently went first");
    }
    {  // only pinned entries and a full cap: refused, counted, never allocated
        allocs = 0;
        SnapshotStore s(EB, 1 * EB, A, f);
        const auto b = block(EB, 5);
        s.set_pin(4);
        s.put(K, P.data(), 4, b.data());
        CHECK(!s.put(K, P.data(), 8, b.data()) || f.evict_pinned, "a full store of pinned entries refuses");
        CHECK(s.stats().refused == (f.evict_pinned ? 0 : 1) && allocs == 1, "the refusal is counted, nothing allocated");
        CHECK(s.find(K, P.data(), 4) != nullptr, "the pinned entry is kept when the cap refuses");
    }
    {  // invalidation removes pinned entries too; the cap lowered evicts; zero cap refuses all
        SnapshotStore s(EB, 4 * EB, A, f);
        const auto b = block(EB, 6);
        s.set_pin(4);
        for (int p : {4, 8, 12}) s.put(K, P.data(), p, b.data());
        s.drop_above(8);
        CHECK(s.entries().size() == 2 && s.stats().invalidated == 1, "drop_above removes the entries past it");
        s.drop_above(0);
        CHECK(s.entries().empty(), "drop_above(0) removes the pinned entry too (its K / V rows are rewritten)");
        CHECK(s.ledger_bytes() == 3 * EB, "the buffers stay charged as spares");
        for (int p : {4, 8, 12}) s.put(K, P.data(), p, b.data());
        CHECK(s.set_cap(EB) && s.entries().size() == 1 && s.entries()[0].pos == 4 && s.ledger_bytes() <= EB,
              "a lower cap evicts the unpinned entries to it");
        CHECK(!s.set_cap(0) && s.cap_bytes() == EB && s.entries().size() == 1 && s.ledger_bytes() <= s.cap_bytes(),
              "a cap below the pinned bytes is refused: the cap and the pin unchanged, the ledger within it");
        CHECK(!s.put(K, P.data(), 16, b.data()) && s.ledger_bytes() <= s.cap_bytes(), "a full store of pins admits nothing");
    }
    {  // a failing allocator: refused, counted, no entry
        SnapshotStore s(EB, 4 * EB, {[](size_t) -> void* { return nullptr; }, test_release}, f);
        const auto b = block(EB, 7);
        CHECK(!s.put(K, P.data(), 4, b.data()) && s.stats().alloc_failed == 1 && s.entries().empty(),
              "an allocation failure is a counted refusal");
    }
    {  // Codex P3 review (P1): a throw after put took its buffer (a new one, a spare, an evicted entry's) loses none
        allocs = 0;
        SnapshotStore s(EB, 2 * EB, A, f);
        const auto b = block(EB, 8);
        SnapshotStore::Faults thrower = f;
        thrower.throw_after_take = true;
        auto throws = [&](int pos) {
            s.set_faults(thrower);
            bool threw = false;
            try { s.put(K, P.data(), pos, b.data()); } catch (const std::exception&) { threw = true; }
            s.set_faults(f);
            return threw;
        };
        const size_t l0 = s.ledger_bytes();
        CHECK(throws(4) && s.entries().empty() && s.ledger_bytes() == l0 && live == 0,
              "a throw after a new buffer: released, the ledger unchanged");
        s.put(K, P.data(), 4, b.data());
        s.put(K, P.data(), 8, b.data());
        s.drop_above(4);  // 8's buffer becomes a spare
        const size_t l1 = s.ledger_bytes();
        CHECK(throws(12) && s.entries().size() == 1 && s.ledger_bytes() == l1,
              "a throw after a spare: back with the spares, the ledger unchanged");
        s.put(K, P.data(), 8, b.data());  // the spare reused: the store is full
        const size_t l2 = s.ledger_bytes();
        const long long live2 = live;
        CHECK(throws(12) && s.ledger_bytes() == l2 && live == live2 && s.entries().size() == 1,
              "a throw after an eviction: the evicted buffer kept as a spare, the ledger unchanged");
        CHECK(s.put(K, P.data(), 12, b.data()) && allocs == 3, "the next put reuses it, no allocation");
    }
    {  // Codex r2 #2: a pinned entry under a zero cap, invalidated: its buffer is not kept as a spare past the cap
        SnapshotStore s(EB, EB, A, f);
        const auto b = block(EB, 9);
        s.set_pin(4);
        s.put(K, P.data(), 4, b.data());
        s.drop_above(0);  // the pinned entry invalidated: its buffer a spare
        CHECK(s.set_cap(0) && s.ledger_bytes() == 0, "a lowered cap releases the spares past it");
        CHECK(!s.put(K, P.data(), 8, b.data()) && s.ledger_bytes() == 0 && s.entries().empty(),
              "a spare counts against the cap: under a zero cap the next put is refused, the ledger at 0");
    }
    {  // Codex r2 #3: an allocation failure is a refused admission too
        SnapshotStore s(EB, 4 * EB, {[](size_t) -> void* { return nullptr; }, test_release}, f);
        const auto b = block(EB, 7);
        s.put(K, P.data(), 4, b.data());
        CHECK(s.stats().refused == 1 && s.stats().alloc_failed == 1, "an allocation failure is counted in refused");
    }
    {  // Codex r2 #1: staged blocks are in the ledger; the peak never passes the cap
        SnapshotStore s(EB, 4 * EB, A, f);
        const auto b = block(EB, 10);
        for (int p : {4, 8, 12, 16}) s.put(K, P.data(), p, b.data());
        s.drop_above(0);  // four spares
        CHECK(s.reserve_staged(3) && s.ledger_bytes() == 4 * EB,
              "staging frees the spares it needs: three staged + one entry of copy headroom (Codex r6 #2)");
        for (int p : {4, 8, 12}) {
            s.put_staged(K, P.data(), p, b.data());
            CHECK(s.ledger_bytes() <= s.cap_bytes(), "a destination and its staged source both charged, within the cap");
            s.staged_freed();
        }
        CHECK(s.entries().size() == 3 && s.ledger_bytes() == 3 * EB && s.peak_bytes() <= s.cap_bytes(),
              "published from staging: the ledger and its peak at most the cap");
        CHECK(s.reserve_staged(2) && s.entries().size() == 1 && s.stats().evicted == 2,
              "staging evicts the least recently used entries it needs");
        s.release_staged(2);
        s.set_pin(12);
        CHECK(!s.reserve_staged(3) && s.stats().refused == 3 && s.ledger_bytes() <= s.cap_bytes(),
              "staging past a pinned entry is refused, counted per block");
        CHECK(s.peak_bytes() <= s.cap_bytes(), "the peak stayed at or under the cap throughout");
    }
    {  // Codex r3 #2: a metadata allocation that fails is a refused admission, not an exception
        SnapshotStore s(EB, 4 * EB, A, f);
        const auto b = block(EB, 11);
        SnapshotStore::Faults meta = f;
        meta.meta_bad_alloc = true;
        s.set_faults(meta);
        bool threw = false, ok = true;
        try { ok = s.put(K, P.data(), 4, b.data()); } catch (const std::exception&) { threw = true; }
        CHECK(!threw && !ok && s.stats().alloc_failed == 1 && s.stats().refused == 1 && s.ledger_bytes() == 0,
              "a bad_alloc in put's metadata: false, counted in alloc_failed and refused, nothing held");
        s.set_faults(f);
        CHECK(s.put(K, P.data(), 4, b.data()), "the next put succeeds");
    }
    {  // Codex r4 #1: a bad_alloc in find's key serialisation: a miss (find) and a counted refusal (put), no throw
        SnapshotStore s(EB, 4 * EB, A, f);
        const auto b = block(EB, 12);
        s.put(K, P.data(), 4, b.data());
        SnapshotStore::Faults ff = f;
        ff.find_bad_alloc = true;
        s.set_faults(ff);
        bool threw = false, hit = true, ok = true;
        try { hit = s.find(K, P.data(), 4) != nullptr; } catch (const std::exception&) { threw = true; }
        CHECK(!threw && !hit, "a bad_alloc in find: a miss, no throw");
        threw = false;
        try { ok = s.put(K, P.data(), 8, b.data()); } catch (const std::exception&) { threw = true; }
        CHECK(!threw && !ok && s.stats().refused >= 1 && s.entries().size() == 1,
              "a bad_alloc while put looks up its key: a counted refusal, no throw");
        s.set_faults(f);
    }
    {  // Codex r4 #3: invalidation allocates nothing: with the spares at capacity it releases the buffers instead
        SnapshotStore s(EB, 4 * EB, A, f);
        const auto b = block(EB, 13);
        for (int p : {4, 8, 12}) s.put(K, P.data(), p, b.data());
        SnapshotStore::Faults gf = f;
        gf.spare_growth_throws = true;
        s.set_faults(gf);
        bool threw = false;
        try { s.drop_above(0); } catch (const std::exception&) { threw = true; }
        CHECK(!threw && s.entries().empty() && s.ledger_bytes() <= s.cap_bytes(),
              "drop_above with no spare capacity: no throw, every entry gone");
        threw = false;
        for (int p : {4, 8, 12}) s.put(K, P.data(), p, b.data());
        try { s.clear(); } catch (const std::exception&) { threw = true; }
        CHECK(!threw && s.entries().empty(), "clear with no spare capacity: no throw");
        s.set_faults(f);
    }
    {  // Codex r5 #1: destruction allocates nothing: a store destroyed under allocation failure releases every buffer
        auto* s = new SnapshotStore(EB, 4 * EB, A, f);
        const auto b = block(EB, 14);
        for (int p : {4, 8, 12}) s->put(K, P.data(), p, b.data());
        s->drop_above(4);  // one entry, two spares
        SnapshotStore::Faults df = f;
        df.dtor_bad_alloc = true;
        s->set_faults(df);
        delete s;  // an exception here would terminate the process (a destructor is noexcept)
        CHECK(live == 0, "a store destroyed under allocation failure releases every buffer");
    }
    {  // Codex r7 #2: entries are charged their state plus the most their ids and key can take
        const size_t M = 16 * sizeof(int32_t) + 2 * K.serialise().size();
        SnapshotStore s(EB, 2 * (EB + M), A, f, M);
        const auto b = block(EB, 15);
        CHECK(s.slot_bytes() == EB + M, "the charge per entry is the state plus the metadata bound");
        s.put(K, P.data(), 4, b.data());
        s.put(K, P.data(), 8, b.data());
        const size_t live_bytes = 2 * EB + s.meta_live_bytes();
        CHECK(s.ledger_bytes() == 2 * (EB + M) && live_bytes <= s.ledger_bytes(), "the ledger bounds every live byte");
        CHECK(s.put(K, P.data(), 12, b.data()) && s.entries().size() == 2 && s.stats().evicted == 1,
              "a third entry evicts: two charged entries fill the cap");
        SnapshotStore small(EB, 4 * (EB + 8), A, f, 8);
        CHECK(!small.put(K, P.data(), 16, b.data()) && small.stats().refused == 1,
              "an entry whose metadata exceeds the bound is refused");
    }
    CHECK(live == 0, "every buffer released with its store");
    {  // D2's budget formula
        const size_t E = 65863680;  // KAT's state block [calc]
        CHECK(carthage::snapshot_cap_entries(10ull << 30, 2ull << 30, E, 24576, 512, 1) == 49, "24,576 rows: the grid + 1");
        CHECK(carthage::snapshot_cap_entries(2ull << 30, 1ull << 30, E, 24576, 512, 1) == (1ull << 30) / E,
              "a small host: the headroom");
        CHECK(carthage::snapshot_cap_entries(1ull << 30, 2ull << 30, E, 24576, 512, 1) == 0, "negative headroom clamps to 0");
        CHECK(carthage::snapshot_cap_entries(10ull << 30, 0, E, 4096, 512, 0) == 8, "4,096 rows: 8 grid points");
    }
    printf("%s: %d failed\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
