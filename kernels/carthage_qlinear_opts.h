// Launch-policy options of the fused head-argmax and residual GEMV launchers.  The Engine snapshots them once at
// construction (options_from_env) so eager passes and captured graphs always use the same configuration; invalid
// values throw instead of silently dropping the fusion.  Tests construct them directly.
#pragma once
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string>

struct HeadArgmaxOpts {
    int nc = 2;                 // CARTHAGE_HEAD_NC: 2 or 4 columns per lane
    bool chunk_split = false;   // CARTHAGE_HEAD_CHUNK_SPLIT=1: HA2 research kernel
    bool active_warps = false;  // CARTHAGE_HEAD_ACTIVE_WARPS=1: HA3 research kernel
};

struct ResnormOpts {
    int balanced = 0;     // CARTHAGE_RES_BALANCED: 0, 1 (RB1) or 2 (RB2)
    int ilp = 0;          // CARTHAGE_RES_ILP: 0, 2 (RI2) or 3 (RP3)
    bool splitk = false;  // CARTHAGE_RES_SPLITK=1: SK1 (needs the split partial buffer)
};

namespace carthage_opts {
// Unset -> def. Set -> must be one of the allowed integers (whole string), else throws naming the variable.
inline int env_choice(const char* name, int def, std::initializer_list<int> allowed) {
    const char* e = std::getenv(name);
    if (!e || !*e) return def;  // unset or exported empty: the default
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    bool ok = end != e && *end == '\0';
    if (ok) {
        ok = false;
        for (int a : allowed) ok |= v == a;
    }
    if (!ok) throw std::runtime_error(std::string(name) + "='" + e + "' is not a supported value");
    return (int)v;
}
}  // namespace carthage_opts

inline HeadArgmaxOpts head_argmax_opts_from_env() {
    using carthage_opts::env_choice;
    HeadArgmaxOpts o;
    o.nc = env_choice("CARTHAGE_HEAD_NC", 2, {2, 4});
    o.chunk_split = env_choice("CARTHAGE_HEAD_CHUNK_SPLIT", 0, {0, 1}) == 1;
    o.active_warps = env_choice("CARTHAGE_HEAD_ACTIVE_WARPS", 0, {0, 1}) == 1;
    return o;
}

inline ResnormOpts resnorm_opts_from_env() {
    using carthage_opts::env_choice;
    ResnormOpts o;
    o.balanced = env_choice("CARTHAGE_RES_BALANCED", 0, {0, 1, 2});
    o.ilp = env_choice("CARTHAGE_RES_ILP", 0, {0, 2, 3});
    o.splitk = env_choice("CARTHAGE_RES_SPLITK", 0, {0, 1}) == 1;
    return o;
}
