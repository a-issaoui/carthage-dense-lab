// N5 G334: tests/test_host_buffer.py's probe for native/host_buffer.h (CPU only).
//   host_buffer_probe MB      allocate MB megabytes, fill them, print alignment, sizes and the huge-page share as JSON
//   host_buffer_probe bad     the size checks: 0 and SIZE_MAX both throw; a move transfers the buffer (no double free)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include "../../native/host_buffer.h"

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string a = argv[1];
    if (a == "bad") {
        int threw = 0;
        for (size_t n : {size_t(0), SIZE_MAX}) {
            try {
                carthage::HostBuffer b(n);
            } catch (const std::runtime_error&) {
                ++threw;
            }
        }
        carthage::HostBuffer x(1);
        carthage::HostBuffer y(std::move(x));  // both destructors run at the end: a double free would abort here
        std::printf("{\"threw\": %d, \"moved_to\": %zu}\n", threw, y.rounded());
        return 0;
    }
    const size_t n = (size_t)std::atol(a.c_str()) << 20;
    carthage::HostBuffer b(n);
    std::memset(b.data(), 1, b.rounded());  // every page touched after the advice, as the owners do
    std::printf("{\"aligned\": %s, \"size\": %zu, \"rounded\": %zu, \"huge_share\": %.4f}\n",
                reinterpret_cast<uintptr_t>(b.data()) % carthage::HostBuffer::kHuge == 0 ? "true" : "false", b.size(),
                b.rounded(), carthage::huge_share(b.data(), b.size()));
    return 0;
}
