// Hardware profile v2 loader for the native engines (docs/phase4/DESIGN.md §2, §10 R4). Read-only; the engines get
// hardware facts only through this struct (P4-1b wires it in). Canonical units: bytes, Hz, integer counts.
#pragma once
#include "json.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace carthage {

struct GpuFacts {
    std::string uuid, name;
    int cc_major = 0, cc_minor = 0, sms = 0, warp = 0, max_threads_per_sm = 0, regs_per_sm = 0;
    long long smem_per_sm_bytes = 0, l2_bytes = 0, vram_bytes = 0;
    bool dp4a = false, tensor_cores = false, bf16 = false, fp8 = false;
};

struct HwProfile {
    int version = 0;
    std::vector<GpuFacts> gpus;
    long long vram_cap_bytes = -1;  // -1: declared none
    long long vram_margin_bytes = 0;

    static HwProfile load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("hwprofile: cannot open " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        const cj::Value v = cj::Parser(ss.str()).parse();
        HwProfile p;
        p.version = (int)v["profile_version"].i();
        if (p.version != 2) throw std::runtime_error("hwprofile: unsupported profile_version");
        for (const auto& g : v["devices"]["gpus"].arr) {
            GpuFacts x;
            x.uuid = g["uuid"].s(); x.name = g["name"].s();
            x.cc_major = (int)g["cc"][0].i(); x.cc_minor = (int)g["cc"][1].i();
            x.sms = (int)g["sms"].i(); x.warp = (int)g["warp"].i();
            x.max_threads_per_sm = (int)g["max_threads_per_sm"].i(); x.regs_per_sm = (int)g["regs_per_sm"].i();
            x.smem_per_sm_bytes = g["smem_per_sm_bytes"].i(); x.l2_bytes = g["l2_bytes"].i(); x.vram_bytes = g["vram_bytes"].i();
            const cj::Value& isa = g["isa"];
            x.dp4a = isa["dp4a"].tf(); x.tensor_cores = isa["tensor_cores"].tf(); x.bf16 = isa["bf16"].tf(); x.fp8 = isa["fp8"].tf();
            p.gpus.push_back(x);
        }
        const cj::Value& pol = v["policy"];
        p.vram_cap_bytes = pol["vram_cap_bytes"].kind == cj::Value::Null ? -1 : pol["vram_cap_bytes"].i();
        p.vram_margin_bytes = pol["vram_margin_bytes"].i();
        return p;
    }
};

}  // namespace carthage
