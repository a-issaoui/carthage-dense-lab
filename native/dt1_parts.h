// N5 G208 stage 1 (design C.5, FIXES G231): the one DT1 part-count rule, shared by the dense engine (native/
// engine_load.cu) and the 7B BPTS engine (native/engine_bpts.cu). Host only.
//   PS (short class) = max(1, SMs / (2 KVH));
//   PL (long class)  = min(32, max(1, bps) * SMs / KVH): one full wave of resident blocks (a partial second wave cost
//                      10 - 15%, test_dt1_ref bench); bps = dt1_blocks_per_sm of the kernel the engine launches;
//   MINPOS           = the position from which one-row decode runs PL parts: the override (CARTHAGE_LONG_MIN_POS, or
//                      the dense engine's own schedule) when > 0, else 1,024.
// The inputs are stable (GPU, model shape, knob), so the same host and config always get the same parts (the sum order).
#pragma once
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

struct Dt1Parts {
    int PS, PL, MINPOS;
};

inline Dt1Parts dt1_parts(int sms, int bps, int KVH, int minpos_override) {
    const int kvh = std::max(1, KVH);
    return {std::max(1, sms / (2 * kvh)), std::min(32, std::max(1, std::max(1, bps) * sms / kvh)),
            minpos_override > 0 ? minpos_override : 1024};
}

// CARTHAGE_LONG_MIN_POS (the minpos_override of both engines, one parser): unset / empty / "auto" -> 0 (each engine's
// default), else a position 1 .. 16,777,216; anything else is refused
inline int long_min_pos_env() {
    const char* e = std::getenv("CARTHAGE_LONG_MIN_POS");
    if (!e || !*e || !std::strcmp(e, "auto")) return 0;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (*end || v < 1 || v > (1 << 24))
        throw std::runtime_error(std::string("CARTHAGE_LONG_MIN_POS='") + e + "': expected auto or a position 1 .. 16777216");
    return (int)v;
}
