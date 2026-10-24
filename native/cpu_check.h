// FOUND_ISSUES E1: the CPU kernels (kernels/cpu_moe.cpp, native/cpu_residual.cpp) are AVX2 / FMA / F16C intrinsics with
// no scalar path; on a CPU without them the engine died with SIGILL (and the served worker reported "CUDA state
// unknown"). Engines that run CPU kernels call this first: a clear error instead of an illegal instruction.
#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace carthage {
inline void require_cpu_isa(const char* who) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    std::string miss;
    if (!__builtin_cpu_supports("avx2")) miss += " avx2";
    if (!__builtin_cpu_supports("fma")) miss += " fma";
    if (!__builtin_cpu_supports("f16c")) miss += " f16c";
    if (std::getenv("CARTHAGE_TEST_ISA_MISSING")) miss += " avx2 (test hook)";  // T2: the refusal path is testable
    if (!miss.empty())
        throw std::runtime_error(std::string(who) + ": this CPU lacks" + miss + " - the CPU kernels need AVX2 + FMA + F16C");
#else
    throw std::runtime_error(std::string(who) + ": the CPU kernels are x86-64 AVX2 only");
#endif
}
}  // namespace carthage
