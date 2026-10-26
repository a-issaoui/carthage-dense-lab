// HWT1b (docs/HWTUNE.md): OpenMP settings for an engine started WITHOUT any (a direct run, not the harness / launcher).
// libgomp reads OMP_* when it is loaded, before main(), so the settings are applied by re-executing the binary once:
// execv(/proc/self/exe, the original argv) with the original environment plus the OMP_* keys of L0. Contract:
//   - any OMP_NUM_THREADS / OMP_WAIT_POLICY / OMP_PROC_BIND / OMP_PLACES already set -> nothing (explicit wins);
//   - CARTHAGE_HWTUNE=0 -> nothing (A/B switch);
//   - CARTHAGE_OMP_REEXEC already set (we are the re-executed process, or a loop) -> nothing, never exec again;
//   - exec failure -> one stderr line, run on with libgomp's defaults (inference always starts).
// exec keeps the PID: exit status and signals are the process's own. L0 = every allowed logical CPU except one core's
// hardware threads (left to the engine's spinning host thread), ACTIVE wait, unbound - same rule as
// tools/hwprofile/tuning.py l0() (tests/test_hwtune.py). Validated per-machine tuning entries are applied by the Python
// launchers (tuning.apply), which can check their keys; this header only ever applies L0.
#pragma once
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

namespace carthage {

inline int hwtune_l0_threads() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return 0;
    const int n = CPU_COUNT(&set);
    int first = -1;
    for (int i = 0; i < CPU_SETSIZE && first < 0; ++i)
        if (CPU_ISSET(i, &set)) first = i;
    int width = 1;  // the ALLOWED hardware threads of the first allowed CPU's core (FOUND_ISSUES #28)
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(first) + "/topology/thread_siblings_list");
    std::string list;
    if (first >= 0 && f && std::getline(f, list) && !list.empty()) {  // a cpulist: "0,6" or "0-1"
        width = 0;
        size_t p = 0;
        while (p < list.size()) {
            const size_t q = std::min(list.find(',', p), list.size());
            const std::string part = list.substr(p, q - p);
            const size_t dash = part.find('-');
            const int lo = atoi(part.c_str()), hi = dash == std::string::npos ? lo : atoi(part.c_str() + dash + 1);
            for (int c = lo; c <= hi; ++c)
                if (c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &set)) ++width;
            p = q + 1;
        }
        if (width < 1) width = 1;
    }
    const int reserve = std::min(width, n - 1);  // never fewer than one worker
    return n - reserve > 0 ? n - reserve : 1;
}

// Call first in main(). Returns only if no re-exec happened (or it failed).
inline void hwtune_apply(char** argv) {
    static const char* keys[] = {"OMP_NUM_THREADS", "OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES"};
    for (const char* k : keys)
        if (getenv(k)) return;
    const char* off = getenv("CARTHAGE_HWTUNE");
    if (off && !strcmp(off, "0")) return;
    if (getenv("CARTHAGE_OMP_REEXEC")) {
        fprintf(stderr, "hwtune: re-executed but OMP settings still missing - running with the OpenMP defaults\n");
        return;
    }
    const int t = hwtune_l0_threads();
    if (t < 1) {
        fprintf(stderr, "hwtune: cannot read the CPU affinity - running with the OpenMP defaults\n");
        return;
    }
    auto restore = [] {  // libgomp is already loaded: leave the environment as it was (Codex r1 #6)
        unsetenv("OMP_NUM_THREADS");
        unsetenv("OMP_WAIT_POLICY");
        unsetenv("CARTHAGE_OMP_REEXEC");
    };
    if (setenv("OMP_NUM_THREADS", std::to_string(t).c_str(), 1) || setenv("OMP_WAIT_POLICY", "ACTIVE", 1) ||
        setenv("CARTHAGE_OMP_REEXEC", "1", 1)) {  // Codex r2 #5: never exec with a partial environment
        restore();
        fprintf(stderr, "hwtune: setenv failed - running with the OpenMP defaults\n");
        return;
    }
#ifdef HWTUNE_TEST
    const char* exe = getenv("CARTHAGE_HWTUNE_EXE");  // test builds only (Codex r2 #2): an exec target that fails
    execv(exe ? exe : "/proc/self/exe", argv);
#else
    execv("/proc/self/exe", argv);
#endif
    fprintf(stderr, "hwtune: re-exec failed (%s) - running with the OpenMP defaults\n", strerror(errno));
    restore();
}

}  // namespace carthage
