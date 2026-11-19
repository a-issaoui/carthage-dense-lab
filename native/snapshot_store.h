// N35 stage 6 P3 (research/n5/plans/2026-11-18_kat_stage6_snapshots_reuse_cancel.md P3, D2, review rounds 1 to 4):
// the host store of a recurrent slot's grid snapshots. Bytes and keys only: no engine, no CUDA, no math. The caller
// (native/capi_dense.cpp) gives it a host allocator (cudaMallocHost / cudaFreeHost there: each entry one whole pinned
// buffer, so Engine::state_load's pinned check holds on every byte, G612 b) and the cap in bytes.
//
// An entry is the state block after rows [0, pos) of a prompt: its key (SnapshotKey::serialise, every field that
// decides the state's bytes), its position, the exact prefix ids (compared id for id before any restore, round 2
// item 8; the FNV-1a hash is only an index) and the bytes. One byte ledger (round 1 item 3) charges every buffer the
// store holds, entries and recycled ones; nothing is allocated past the cap: an admission the cap refuses is a named,
// counted miss. Eviction when full: the least recently used entry (published or restored) that is not pinned; a
// pinned entry is never evicted (D2: the frozen prefix). Invalidation is separate from eviction: drop_above(p) removes
// every entry past p, pinned ones too (their K / V rows on the device are about to be rewritten, G607 d).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace carthage {

// The configuration a snapshot is valid for (D5, review round 2 item 7). Every field takes part in the serialised
// key; a key that differs in any of them is a miss, never a conversion. VERSION moves when a field is added, removed
// or changes meaning: entries of another version never match.
struct SnapshotKey {
    static constexpr int VERSION = 1;
    std::string model;      // the model's content digest, or its stated stand-in (snapshot_model_id, G600 a)
    std::string binary;     // sha256 of the binary holding the engine code (the library or the server executable)
    int grid = 0;           // R: the pass size and the snapshot grid (Engine max_rows, the C ABI's FRESH_CHUNK)
    int group = 0;          // g: pieces per batched group (CARTHAGE_MOE_SHARE)
    int batch_min = 0;      // rows from which a pass takes the batched MoE path (the batch threshold)
    int row_class = 0;      // rows up to which a pass takes the row-wise kernels (GEMV_MAXM)
    std::string layout;     // the state block's layout: DeltaNet layers, S and window bytes, fp32
    std::string kv_format;  // the K / V cache format (fp16 / kv8 / kv8v)
    std::string device;     // the GPU (compute capability and name): kernels and tunings are chosen by it
    std::string knobs;      // every CARTHAGE_* variable of the process, sorted (a superset of the numerics knobs)
    std::string serialise() const;
};

// D2's budget, in entries: min(max_len / grid + pinned, floor((available - reserve) / entry_bytes)), the headroom
// clamped at 0 (round 1 item 3). The reserve is the caller's stated bound.
size_t snapshot_cap_entries(size_t available, size_t reserve, size_t entry_bytes, int max_len, int grid, int pinned);

class SnapshotStore {
  public:
    struct Alloc {
        void* (*alloc)(size_t) = nullptr;  // whole buffers; null on failure (counted, a refused admission)
        void (*release)(void*) = nullptr;
        // called right after each successful allocation with the bytes of the entry being made (its buffer and its
        // metadata: Codex r6 #2, r7 #2; the caller samples the bytes it holds there, the moment a destination buffer and
        // its staged source coexist); may be null
        void (*observe)(void*, size_t) = nullptr;
        void* ctx = nullptr;
    };
    // TEST ONLY mutants (tests/test_snapshot_store.py, tests/test_q35_reuse.py through CARTHAGE_TEST_FAULT):
    // evict_pinned, eviction may take a pinned entry; evict_keep_index, an evicted entry's index is kept on its
    // recycled buffer; key_ignores, a field name whose difference is ignored by the comparison ("grid", "binary", ...);
    // throw_after_take, a fault site: put throws right after it took a buffer (the cleanup under test); leak_on_throw,
    // that cleanup skipped
    struct Faults {
        bool evict_pinned = false, evict_keep_index = false;
        bool throw_after_take = false, leak_on_throw = false;  // put throws once it holds a buffer; ... and drops it
        bool meta_bad_alloc = false;  // put's metadata allocation throws std::bad_alloc (a refused admission)
        bool find_bad_alloc = false;  // find's key serialisation throws std::bad_alloc (Codex r4 #1)
        bool dtor_bad_alloc = false;  // an allocation in the destructor fails (Codex r5 #1: there is none)
        bool spare_growth_throws = false;  // growing the spares throws std::bad_alloc (Codex r4 #3)
        std::string key_ignores;
    };
    struct Entry {
        std::string key;
        int pos = 0;
        uint64_t hash = 0;           // fnv1a64 of ids (the index)
        std::vector<int32_t> ids;    // rows [0, pos)
        void* bytes = nullptr;       // entry_bytes, the caller's allocator
        bool pinned = false;
        uint64_t used = 0;           // the tick of its publication or its last restore
    };
    struct Stats {
        long long published = 0, evicted = 0, refused = 0, invalidated = 0, alloc_failed = 0;
    };

    // entry_bytes: one state buffer; meta_bytes: the most an entry's ids and key can take, 0 not charged (Codex r7 #2: every entry,
    // spare and staged block is charged entry_bytes + meta_bytes, slot_bytes(), so the ledger bounds every live byte)
    SnapshotStore(size_t entry_bytes, size_t cap_bytes, Alloc alloc, Faults faults, size_t meta_bytes = 0);
    SnapshotStore(size_t entry_bytes, size_t cap_bytes, Alloc alloc) : SnapshotStore(entry_bytes, cap_bytes, alloc, Faults()) {}
    ~SnapshotStore();
    SnapshotStore(const SnapshotStore&) = delete;
    SnapshotStore& operator=(const SnapshotStore&) = delete;

    // the entry for (key, pos, ids[0, pos)), exact ids, or null; a hit counts as a use when `touch`
    const Entry* find(const SnapshotKey& key, const int32_t* ids, int pos, bool touch = true);
    // publish the state after ids[0, pos): copies entry_bytes from src (an existing entry for the same key, position
    // and ids is replaced in place). False when the cap refuses it (counted in refused) or an allocation fails, the
    // buffer's or the metadata's (counted in alloc_failed and refused).
    bool put(const SnapshotKey& key, const int32_t* ids, int pos, const void* src);
    void drop_above(int pos);  // invalidate every entry with position > pos (pinned ones too); allocates nothing
    void clear() { drop_above(-1); }
    // the frozen prefix: an entry at exactly this position is pinned, now and when published (-1: none)
    void set_pin(int pos);
    // lower or raise the cap; unpinned entries past it are evicted. False, the cap unchanged, when it is below the
    // pinned entries' and the staged blocks' bytes: pins are never dropped by a cap (ledger_bytes() <= cap_bytes())
    bool set_cap(size_t cap_bytes);
    void set_faults(Faults f) { faults_ = std::move(f); }  // TEST ONLY (tests/test_snapshot_store.py)

    const std::vector<Entry>& entries() const { return entries_; }
    size_t entry_bytes() const { return entry_bytes_; }
    size_t slot_bytes() const { return slot_; }  // the ledger's charge per entry (and per spare or staged block)
    size_t cap_bytes() const { return cap_; }
    // every byte the reuse path holds: entries, spares and the staged blocks the caller charged (reserve_staged); never
    // past the cap, except by pinned entries a lowered cap keeps
    size_t ledger_bytes() const { return (entries_.size() + spare_.size()) * slot_ + staged_ + headroom_; }
    size_t peak_bytes() const { return peak_; }  // the ledger's highest value since creation
    size_t spare_count() const { return spare_.size(); }
    size_t meta_live_bytes() const;  // the entries' ids and keys as held (capacities)
    // Codex r2 #1: blocks a request will hold outside the store before it publishes them (the engine's harvested grid
    // snapshots) are charged here first: spares are freed, then least recently used unpinned entries evicted, until
    // they fit under the cap, with one entry of copy headroom (Codex r6 #2); false (counted in refused) when only
    // pinned entries are left in the way. put_staged publishes one of them into a buffer the headroom pays for, while
    // its source (the caller's) is still charged; staged_freed after the caller frees that source turns its charge
    // into the next headroom, so the bytes held never pass the cap; release_staged drops what was not published.
    bool reserve_staged(size_t blocks);
    void release_staged(size_t blocks);
    bool put_staged(const SnapshotKey& key, const int32_t* ids, int pos, const void* src);
    void staged_freed();  // after put_staged, once the caller has released that block's source
    const Stats& stats() const { return stats_; }

  private:
    size_t entry_bytes_, slot_, cap_;
    Alloc alloc_;
    Faults faults_;
    std::vector<Entry> entries_;
    std::vector<void*> spare_;  // buffers of dropped entries, reused before any new allocation (still charged)
    int pin_ = -1;
    size_t staged_ = 0, headroom_ = 0, peak_ = 0, pending_meta_ = 0;
    void trim();  // spares released until the ledger is at or under the cap
    void reserve_spares() noexcept;  // spare_'s capacity for cap / entry_bytes buffers (drop_above never allocates)
    Entry* find_key(const std::string& key, const int32_t* ids, int pos, bool touch);  // find, the key serialised
    void note();  // the peak
    uint64_t tick_ = 0;
    Stats stats_;
    void* take_buffer(bool* fresh);  // a spare, a new one within the cap (*fresh), or an evicted entry's; null: refused
    bool same_key(const std::string& a, const std::string& b) const;
};

}  // namespace carthage
