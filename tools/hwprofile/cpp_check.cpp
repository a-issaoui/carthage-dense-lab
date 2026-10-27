// Cross-language check (DESIGN §10 R4): prints the facts the C++ loader read, as canonical JSON (sorted keys).
#include "../../native/hwprofile.h"
#include <cstdio>
#include <string>

static std::string esc(const std::string& s) {  // JSON string escaping
    std::string o;
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    return o;
}

int main(int argc, char** argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s PROFILE.json\n", argv[0]); return 2; }
    const auto p = carthage::HwProfile::load(argv[1]);
    printf("{\"gpus\":[");
    for (size_t i = 0; i < p.gpus.size(); ++i) {
        const auto& g = p.gpus[i];
        printf("%s{\"cc\":[%d,%d],\"isa\":{\"bf16\":%s,\"dp4a\":%s,\"fp8\":%s,\"tensor_cores\":%s},\"l2_bytes\":%lld,"
               "\"max_threads_per_sm\":%d,\"name\":\"%s\",\"regs_per_sm\":%d,\"sms\":%d,\"smem_per_sm_bytes\":%lld,"
               "\"uuid\":\"%s\",\"vram_bytes\":%lld,\"warp\":%d}",
               i ? "," : "", g.cc_major, g.cc_minor, g.bf16 ? "true" : "false", g.dp4a ? "true" : "false",
               g.fp8 ? "true" : "false", g.tensor_cores ? "true" : "false", g.l2_bytes, g.max_threads_per_sm,
               esc(g.name).c_str(), g.regs_per_sm, g.sms, g.smem_per_sm_bytes, esc(g.uuid).c_str(), g.vram_bytes, g.warp);
    }
    printf("],\"vram_cap_bytes\":%lld,\"vram_margin_bytes\":%lld}\n", p.vram_cap_bytes, p.vram_margin_bytes);
    return 0;
}
