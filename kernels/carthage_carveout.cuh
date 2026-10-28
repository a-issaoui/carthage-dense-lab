// CS2 (S2, 2026-10-28): the one-row decode kernels prefer the larger shared-memory carveout. Measured on the GTX 1650
// (reports/performance/cs2_*): device-wide, the preference made one-row decode +0.3-0.5% faster at 128-1,024 context
// and prefill 0.2-0.5% slower, so it is set per kernel on the decode-graph kernels only. A carveout preference changes
// no arithmetic and, here, no kernel's resident-block count (DT1's part count included): outputs are byte-identical
// (release gate). CARTHAGE_CACHECFG=0 keeps the driver default (A/B only); any other value but 1 is refused.
#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdlib>
#include <cstring>

inline bool carthage_cs2_on() {
    static const bool on = [] {
        const char* e = std::getenv("CARTHAGE_CACHECFG");
        if (e && std::strcmp(e, "0") && std::strcmp(e, "1")) throw std::runtime_error("CARTHAGE_CACHECFG must be 0 or 1");
        return !(e && !std::strcmp(e, "0"));
    }();
    return on;
}

// A failed attribute call costs only the preference; its own error is cleared so a later launch check does not report
// it. A CUDA error already pending is left alone (the call is skipped): the caller's check must still see it.
inline void carthage_cs2(const void* f) {
    if (!carthage_cs2_on() || cudaPeekAtLastError() != cudaSuccess) return;
    if (cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess)
        (void)cudaGetLastError();
}

// once per launch site (each site names one kernel instantiation)
#define CS2_ONCE(...) do { static const bool cs2_done_ = (carthage_cs2(reinterpret_cast<const void*>(&__VA_ARGS__)), true); \
                           (void)cs2_done_; } while (0)
