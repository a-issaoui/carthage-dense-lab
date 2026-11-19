// N35 stage 6 P3: the host store of a recurrent slot's grid snapshots (native/snapshot_store.h). Bytes and keys only.
#include "snapshot_store.h"

#include "digest.h"

#include <algorithm>
#include <cstring>
#include <new>
#include <stdexcept>

namespace carthage {

std::string SnapshotKey::serialise() const {
    return "v" + std::to_string(VERSION) + ";model=" + model + ";binary=" + binary + ";grid=" + std::to_string(grid) +
           ";group=" + std::to_string(group) + ";batch_min=" + std::to_string(batch_min) +
           ";row_class=" + std::to_string(row_class) + ";layout=" + layout + ";kv_format=" + kv_format +
           ";device=" + device + ";knobs=" + knobs;
}

size_t snapshot_cap_entries(size_t available, size_t reserve, size_t entry_bytes, int max_len, int grid, int pinned) {
    if (!entry_bytes || grid <= 0 || max_len < 0 || pinned < 0) return 0;
    const size_t headroom = available > reserve ? available - reserve : 0;
    return std::min((size_t)(max_len / grid) + (size_t)pinned, headroom / entry_bytes);
}

SnapshotStore::SnapshotStore(size_t entry_bytes, size_t cap_bytes, Alloc alloc, Faults faults, size_t meta_bytes)
    : entry_bytes_(entry_bytes), slot_(entry_bytes + meta_bytes), cap_(cap_bytes), alloc_(alloc),
      faults_(std::move(faults)) {
    reserve_spares();
}

// room for every buffer the cap allows as a spare, so drop_above / clear never grow the vector (a failure here only
// means fewer buffers are kept for reuse: drop_above releases what does not fit)
void SnapshotStore::reserve_spares() noexcept {
    try {
        if (slot_) spare_.reserve(cap_ / slot_ + 1);
    } catch (const std::bad_alloc&) {
        ++stats_.alloc_failed;
    }
}

// Codex r5 #1: allocation-free (a destructor is noexcept): each buffer released in place, once (under the TEST ONLY
// evict_keep_index mutant an entry may share its buffer with a later entry or a spare)
SnapshotStore::~SnapshotStore() {
    for (size_t i = 0; i < entries_.size(); ++i) {
        void* p = entries_[i].bytes;
        bool later = std::find(spare_.begin(), spare_.end(), p) != spare_.end();
        for (size_t j = i + 1; j < entries_.size() && !later; ++j) later = entries_[j].bytes == p;
        if (p && !later && alloc_.release) alloc_.release(p);
    }
    for (void* p : spare_)
        if (p && alloc_.release) alloc_.release(p);
}

// the serialised keys equal, field by field (key_ignores, a TEST ONLY mutant, skips one field by name)
bool SnapshotStore::same_key(const std::string& a, const std::string& b) const {
    if (faults_.key_ignores.empty()) return a == b;
    auto fields = [&](const std::string& s) {
        std::vector<std::string> out;
        for (size_t i = 0; i <= s.size();) {
            const size_t j = std::min(s.find(';', i), s.size());
            const std::string f = s.substr(i, j - i);
            if (f.rfind(faults_.key_ignores + "=", 0) != 0) out.push_back(f);
            i = j + 1;
        }
        return out;
    };
    return fields(a) == fields(b);
}

// Codex r4 #1: running out of host memory while serialising the key is a miss (counted in alloc_failed), never a throw
const SnapshotStore::Entry* SnapshotStore::find(const SnapshotKey& key, const int32_t* ids, int pos, bool touch) {
    if (pos <= 0 || !ids) return nullptr;
    try {
        if (faults_.find_bad_alloc) throw std::bad_alloc();
        return find_key(key.serialise(), ids, pos, touch);
    } catch (const std::bad_alloc&) {
        ++stats_.alloc_failed;
        return nullptr;
    }
}

SnapshotStore::Entry* SnapshotStore::find_key(const std::string& k, const int32_t* ids, int pos, bool touch) {
    const uint64_t h = fnv1a64(ids, (size_t)pos * sizeof(int32_t));
    for (Entry& e : entries_) {
        if (e.pos != pos || e.hash != h || !same_key(e.key, k)) continue;
        if (std::memcmp(e.ids.data(), ids, (size_t)pos * sizeof(int32_t)) != 0) continue;  // exact, id for id
        if (touch) e.used = ++tick_;
        return &e;
    }
    return nullptr;
}

void* SnapshotStore::take_buffer(bool* fresh) {
    *fresh = false;
    if (!spare_.empty()) {
        void* p = spare_.back();
        spare_.pop_back();
        return p;
    }
    if (ledger_bytes() + slot_ <= cap_) {  // a new buffer, charged before it exists: never past the cap
        void* p = alloc_.alloc ? alloc_.alloc(entry_bytes_) : nullptr;
        *fresh = p != nullptr;
        if (p && alloc_.observe) alloc_.observe(alloc_.ctx, entry_bytes_ + pending_meta_);
        if (!p) { ++stats_.alloc_failed; ++stats_.refused; }  // a refused admission, counted as one (Codex r2 #3)
        return p;
    }
    // full: the least recently used entry that is not pinned gives its buffer
    auto victim = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it)
        if ((!it->pinned || faults_.evict_pinned) && (victim == entries_.end() || it->used < victim->used)) victim = it;
    if (victim == entries_.end()) {
        ++stats_.refused;
        return nullptr;
    }
    void* p = victim->bytes;
    ++stats_.evicted;
    if (faults_.evict_keep_index) victim->used = ++tick_;  // the mutant: the index stays, on a buffer about to change
    else entries_.erase(victim);
    return p;
}

bool SnapshotStore::put(const SnapshotKey& key, const int32_t* ids, int pos, const void* src) {
    if (pos <= 0 || !ids || !src) return false;
    std::string k;
    try {  // Codex r4 #1: the lookup's key serialisation inside the same guard as the metadata below
        if (faults_.find_bad_alloc) throw std::bad_alloc();
        k = key.serialise();
    } catch (const std::bad_alloc&) {
        ++stats_.alloc_failed;
        ++stats_.refused;
        return false;
    }
    if (Entry* old = find_key(k, ids, pos, false)) {  // the same state again: its bytes replaced in place
        std::memcpy(old->bytes, src, entry_bytes_);
        old->used = ++tick_;
        ++stats_.published;
        return true;
    }
    // Codex P3 review (P1): everything that can throw (the key, the ids, the vectors' growth) is done before a buffer is
    // taken; a throw after it (TEST ONLY throw_after_take) hands the buffer back: a new one released, a spare or an
    // evicted entry's returned to the spares, so the ledger is as it was and no buffer belongs to nobody
    // Codex r3 #2: running out of host memory for the metadata is a refused admission, never an exception
    Entry e;
    try {
        if (faults_.meta_bad_alloc) throw std::bad_alloc();
        e.key = std::move(k);
        e.ids.assign(ids, ids + pos);
        entries_.reserve(entries_.size() + 1);
        spare_.reserve(spare_.size() + 1);
    } catch (const std::bad_alloc&) {
        ++stats_.alloc_failed;
        ++stats_.refused;
        return false;
    }
    e.pos = pos;
    e.hash = fnv1a64(ids, (size_t)pos * sizeof(int32_t));
    e.pinned = pos == pin_;
    pending_meta_ = e.ids.capacity() * sizeof(int32_t) + e.key.capacity();
    if (slot_ > entry_bytes_ && entry_bytes_ + pending_meta_ > slot_) {  // Codex r7 #2: past its charge: refused
        ++stats_.refused;
        return false;
    }
    bool fresh = false;
    void* buf = take_buffer(&fresh);
    if (!buf) return false;
    try {
        if (faults_.throw_after_take) throw std::runtime_error("test fault: throw_after_take");
        e.bytes = buf;
        e.used = ++tick_;
        std::memcpy(buf, src, entry_bytes_);
        entries_.push_back(std::move(e));  // capacity reserved: no reallocation, no throw
        note();
    } catch (...) {
        if (!faults_.leak_on_throw) {  // TEST ONLY leak_on_throw: the first version, the buffer dropped
            if (fresh) {
                if (alloc_.release) alloc_.release(buf);
            } else {
                spare_.push_back(buf);  // capacity reserved above
            }
        }
        throw;
    }
    ++stats_.published;
    return true;
}

void SnapshotStore::drop_above(int pos) {
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->pos > pos) {
            if (std::none_of(entries_.begin(), entries_.end(),
                             [&](const Entry& o) { return &o != &*it && o.bytes == it->bytes; })) {
                // Codex r4 #3: invalidation allocates nothing: a spare only into reserved capacity, else released
                // (TEST ONLY spare_growth_throws: the capacity treated as full)
                if (spare_.size() < spare_.capacity() && !faults_.spare_growth_throws) spare_.push_back(it->bytes);
                else if (alloc_.release) alloc_.release(it->bytes);
            }
            ++stats_.invalidated;
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
    trim();  // a spare counts against the cap: none is kept past it (Codex r2 #2)
}

void SnapshotStore::trim() {
    while (!spare_.empty() && ledger_bytes() > cap_) {
        if (alloc_.release) alloc_.release(spare_.back());
        spare_.pop_back();
    }
}

void SnapshotStore::note() { peak_ = std::max(peak_, ledger_bytes()); }

size_t SnapshotStore::meta_live_bytes() const {
    size_t b = 0;
    for (const Entry& e : entries_) b += e.ids.capacity() * sizeof(int32_t) + e.key.capacity();
    return b;
}

// Codex r6 #2: with blocks staged, one more entry of copy headroom is kept, so a staged block's destination buffer
// is charged before its own charge is dropped (put_staged takes the headroom; staged_freed gives it back)
bool SnapshotStore::reserve_staged(size_t blocks) {
    if (!blocks) return true;
    const size_t want = blocks * slot_ + (headroom_ ? 0 : slot_);
    for (;;) {
        const size_t held = (entries_.size() + spare_.size()) * slot_ + staged_ + headroom_;
        if (held + want <= cap_) break;
        if (!spare_.empty()) {  // spares go first, then the least recently used entry that is not pinned
            if (alloc_.release) alloc_.release(spare_.back());
            spare_.pop_back();
            continue;
        }
        auto victim = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it)
            if (!it->pinned && (victim == entries_.end() || it->used < victim->used)) victim = it;
        if (victim == entries_.end()) {
            stats_.refused += (long long)blocks;
            return false;
        }
        if (alloc_.release) alloc_.release(victim->bytes);
        entries_.erase(victim);
        ++stats_.evicted;
    }
    staged_ += blocks * slot_;
    headroom_ = slot_;
    note();
    return true;
}

void SnapshotStore::release_staged(size_t blocks) {
    staged_ -= std::min(staged_, blocks * slot_);
    if (!staged_) headroom_ = 0;
}

bool SnapshotStore::put_staged(const SnapshotKey& key, const int32_t* ids, int pos, const void* src) {
    headroom_ = 0;  // the copy headroom pays for the destination; the source's own charge stays until staged_freed
    return put(key, ids, pos, src);
}

void SnapshotStore::staged_freed() {
    staged_ -= std::min(staged_, slot_);  // the source is gone: its charge becomes the next copy's headroom
    headroom_ = staged_ ? slot_ : 0;
    note();
}

void SnapshotStore::set_pin(int pos) {
    pin_ = pos;
    for (Entry& e : entries_) e.pinned = e.pos == pin_;
}

bool SnapshotStore::set_cap(size_t cap_bytes) {
    // Codex r3 #1: the cap is hard and pins are kept: a cap below the pinned entries and the staged blocks is refused
    // (the cap unchanged), so ledger_bytes() <= cap_bytes() holds after every call
    size_t floor_bytes = staged_ + headroom_;
    for (const Entry& e : entries_) floor_bytes += e.pinned ? slot_ : 0;
    if (cap_bytes < floor_bytes) return false;
    cap_ = cap_bytes;
    reserve_spares();
    trim();
    while (ledger_bytes() > cap_) {
        auto victim = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it)
            if (!it->pinned && (victim == entries_.end() || it->used < victim->used)) victim = it;
        if (victim == entries_.end()) break;  // unreachable: the pinned and staged bytes fit, checked above
        if (alloc_.release) alloc_.release(victim->bytes);
        entries_.erase(victim);
        ++stats_.evicted;
    }
    return true;
}

}  // namespace carthage
