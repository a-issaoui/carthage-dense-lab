// Carthage tracer (research/x5/PLAN.md, L-PS2 step 0 (a)): NVTX ranges for the profiler's timeline (nsys correlates
// them with CUDA kernels and CPU threads in one clock domain) and an optional semantic event log. Off by default:
// NVTX v3 is header-only and a range costs a few nanoseconds with no profiler attached; the log is written only when
// CARTHAGE_TRACE names a file. The log carries what happened (passes, drafts, targets), never durations: every
// duration, overlap and wait is read from the profiler's timeline.
#pragma once
#include <nvtx3/nvToolsExt.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace carthage::trace {

// RAII NVTX range; end() closes it early (once).
class Range {
public:
    explicit Range(const char* name) { nvtxRangePushA(name); }
    ~Range() { end(); }
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
    void end() {
        if (open_) { nvtxRangePop(); open_ = false; }
    }

private:
    bool open_ = true;
};

inline FILE* log_file() {
    static FILE* f = [] {
        const char* p = std::getenv("CARTHAGE_TRACE");
        return p && *p ? std::fopen(p, "a") : nullptr;
    }();
    return f;
}
inline bool log_on() { return log_file() != nullptr; }
inline void log_line(const std::string& json) {
    static std::mutex mu;
    std::lock_guard<std::mutex> g(mu);
    if (FILE* f = log_file()) { std::fputs(json.c_str(), f); std::fputc('\n', f); std::fflush(f); }
}
template <class It>
std::string ids(It a, It b) {
    std::string s = "[";
    for (It i = a; i != b; ++i) s += (i == a ? "" : ",") + std::to_string(*i);
    return s + "]";
}

}  // namespace carthage::trace
