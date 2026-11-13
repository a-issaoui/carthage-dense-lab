// N5 G334 / G327: host memory on transparent huge pages, one implementation (plans/2026-11-13_g334_host_buffer.md).
// 2 MB-aligned, the size rounded up to 2 MB, MADV_HUGEPAGE before the first touch: on a host whose THP defrag is
// `madvise` (this one), only advised memory is compacted at fault time; anything else faults in 4 KB pages, and
// memory pinned later (cudaHostRegister) is never collapsed. The owner fills every page it will register, then pins;
// unpinning stays the owner's job and comes before the buffer is freed. Linux only (as the engines).
#pragma once

#include <sys/mman.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace carthage {

class HostBuffer {
public:
    static constexpr size_t kHuge = size_t(2) << 20;

    HostBuffer() = default;
    // huge = false: aligned, no advice (no fault-time compaction; THP `always` may still back pages)
    explicit HostBuffer(size_t bytes, bool huge = true) {
        if (bytes == 0 || bytes > SIZE_MAX - (kHuge - 1)) throw std::runtime_error("HostBuffer: size out of range");
        const size_t rounded = (bytes + kHuge - 1) / kHuge * kHuge;
        void* p = nullptr;
        if (posix_memalign(&p, kHuge, rounded) != 0) throw std::runtime_error("HostBuffer: out of host memory");
        if (huge) madvise(p, rounded, MADV_HUGEPAGE);  // advice: a host without THP keeps 4 KB pages, same bytes
        p_ = static_cast<uint8_t*>(p);
        bytes_ = bytes;
        rounded_ = rounded;
    }
    ~HostBuffer() { std::free(p_); }
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;
    HostBuffer(HostBuffer&& o) noexcept : p_(o.p_), bytes_(o.bytes_), rounded_(o.rounded_) {
        o.p_ = nullptr;
        o.bytes_ = o.rounded_ = 0;
    }
    HostBuffer& operator=(HostBuffer&& o) noexcept {
        if (this != &o) {
            std::free(p_);
            p_ = o.p_;
            bytes_ = o.bytes_;
            rounded_ = o.rounded_;
            o.p_ = nullptr;
            o.bytes_ = o.rounded_ = 0;
        }
        return *this;
    }
    // give up ownership without freeing: for memory CUDA may still hold pinned (a failed cudaHostUnregister)
    void abandon() {
        p_ = nullptr;
        bytes_ = rounded_ = 0;
    }
    uint8_t* data() const { return p_; }
    size_t size() const { return bytes_; }        // the bytes asked for
    size_t rounded() const { return rounded_; }   // the 2 MB multiple allocated (and advised)

private:
    uint8_t* p_ = nullptr;
    size_t bytes_ = 0, rounded_ = 0;
};

// AnonHugePages / Size over the mappings of /proc/self/smaps that overlap [p, p + n), -1 when unreadable. smaps counts
// per mapping, so a mapping that extends past the range is counted whole: exact for a HostBuffer (its own mapping).
inline double huge_share(const void* p, size_t n) {
    std::ifstream in("/proc/self/smaps");
    if (!in) return -1;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p), hi = lo + n;
    std::string line;
    bool in_range = false;
    double size_kb = 0, huge_kb = 0;
    while (std::getline(in, line)) {
        uintptr_t a = 0, b = 0;
        char dash = 0;
        std::istringstream head(line);
        if (head >> std::hex >> a >> dash >> b && dash == '-') {
            in_range = a < hi && b > lo;
            continue;
        }
        if (!in_range) continue;
        double kb = 0;
        std::istringstream f(line.substr(line.find(':') + 1));
        if (line.rfind("Size:", 0) == 0 && f >> kb) size_kb += kb;
        if (line.rfind("AnonHugePages:", 0) == 0 && f >> kb) huge_kb += kb;
    }
    return size_kb > 0 ? huge_kb / size_kb : -1;
}

}  // namespace carthage
