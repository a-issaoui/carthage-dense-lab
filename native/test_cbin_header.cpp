// CPU tests of native/cbin_header.h, the .cbin header read before any device is selected (N35 stage 4, package P4).
// Exit 0 iff every check passes. tests/test_cbin_header_native.py runs the same reader on files.
#include "cbin_header.h"

#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { printf("FAIL %s\n", msg); ++fails; } else printf("ok   %s\n", msg); } while (0)

// magic | u64 header_len | JSON | pad 256 | `blob` zero bytes
static std::string file_of(const std::string& json, size_t blob = 0) {
    std::string f = "CBIN0001";
    const uint64_t n = json.size();
    f.append((const char*)&n, 8);
    f += json;
    f.resize((f.size() + 255) / 256 * 256 + blob);
    return f;
}

// the refusal's message, "" when the header is accepted
static std::string refusal(const std::string& f, const std::vector<std::string>* impl) {
    try { cbin::read_header(f.data(), f.size(), f.size(), impl); } catch (const std::exception& e) { return e.what(); }
    return "";
}

static std::string tensors_refusal(const std::string& json, size_t blob) {
    try { cbin::check_tensors(cj::parse(json), blob); } catch (const std::exception& e) { return e.what(); }
    return "";
}

static bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

int main() {
    {  // the expert offset map on the KAT header's values (hidden 2048, inter 512, group 128, with offsets)
        const long long offs[9] = {0, 1572864, 1589248, 524288, 1605632, 1622016, 1048576, 1638400, 1654784};
        const long long want[9] = {0, 524288, 1048576, 1572864, 1589248, 1605632, 1622016, 1638400, 1654784};
        long long got[9];
        cbin::map_expert_offs(offs, got);
        bool same = true, identity = true;
        for (int i = 0; i < 9; ++i) { same &= got[i] == want[i]; identity &= offs[i] == want[i]; }
        CHECK(same, "header offs[3 * part + field] -> weights x3, then scales / offsets per part");
        CHECK(!identity, "the identity copy is a different layout (this test fails on it)");
        size_t raw[9];
        const size_t bytes = cbin::cpu_expert_layout(2048, 512, 128, false, raw);
        bool canon = bytes == 1671168;
        for (int i = 0; i < 9; ++i) canon &= (long long)raw[i] == want[i];
        CHECK(canon, "the mapped header offsets are the CPU layout (slot 1,671,168 B)");
        const size_t sym_want[9] = {0, 524288, 1048576, 1572864, 1589248, 1589248, 1605632, 1605632, 1622016};
        bool sym = cbin::cpu_expert_layout(2048, 512, 128, true, raw) == 1622016;
        for (int i = 0; i < 9; ++i) sym &= raw[i] == sym_want[i];
        CHECK(sym, "symmetric slots carry no offsets (slot 1,622,016 B)");
    }
    const std::vector<std::string>& eng = cbin::engine_features();
    const std::vector<std::string>& q35 = cbin::q35_features();
    CHECK(refusal(file_of(R"({"format": 1})"), &eng).empty(), "a format-1 header without requires is accepted");
    CHECK(refusal(file_of(R"({"format": 1, "requires": []})"), &eng).empty(), "an empty requires list is accepted");
    CHECK(refusal("CBIN0002" + std::string(300, ' '), &eng) == "not a .cbin v1 file", "bad magic");
    CHECK(refusal(std::string("CBIN0001"), &eng) == "not a .cbin v1 file", "shorter than its fixed part");
    {
        std::string f = file_of(R"({"format": 1})");
        f.resize(20);
        CHECK(refusal(f, &eng) == "truncated .cbin header", "truncated header");
        f = file_of(R"({"format": 1})");
        f.resize(16 + 13);  // the JSON is whole, its padding is not
        CHECK(refusal(f, &eng) == "truncated .cbin file", "truncated padding");
        f = file_of(R"({"format": 1})");
        std::string err;  // only the head of a longer file was read
        try { cbin::read_header(f.data(), 20, f.size(), &eng); } catch (const std::exception& e) { err = e.what(); }
        CHECK(err == "truncated .cbin header", "fewer bytes in hand than the header");
    }
    CHECK(refusal(file_of(R"({"format": 2})"), &eng) == ".cbin header: format must be 1 (docs/FORMAT.md)", "format 2");
    CHECK(refusal(file_of(R"({"format": 1, "requires": "x"})"), &eng) == ".cbin header: requires must be a list",
          "requires must be a list");
    CHECK(refusal(file_of(R"({"format": 1, "requires": ["paged_kv"]})"), &eng) ==
              ".cbin header: unsupported required feature 'paged_kv'", "one unknown feature, by name");
    CHECK(refusal(file_of(R"({"format": 1, "requires": [7]})"), &eng) ==
              ".cbin header: unsupported required feature (not a string)", "a non-string entry");
    CHECK(refusal(file_of(R"({"format": 1, "requires": [7]})"), nullptr) ==
              ".cbin header: unsupported required feature (not a string)", "a non-string entry, form check only");
    CHECK(refusal(file_of(R"({"format": 1, "requires": ["f32_norms", "paged_kv", "zz"]})"), &q35) ==
              ".cbin header: unsupported required feature 'paged_kv', 'zz'", "every missing feature is named");
    CHECK(refusal(file_of(R"({"format": 1, "requires": ["f32_norms", "partial_layers"], "partial_layers": 2})"), &q35) ==
              ".cbin header: unsupported required feature 'partial_layers'", "partial_layers refused by name");
    CHECK(refusal(file_of(R"({"format": 1, "requires": ["f32_norms"]})"), &q35).empty(), "an implemented feature");
    CHECK(refusal(file_of(R"({"format": 1, "requires": ["anything"]})"), nullptr).empty(), "no reader: the form only");
    CHECK(refusal(file_of(R"({"format": 1, "blob_sha256": "ABC"})"), &eng) ==
              ".cbin header: blob_sha256 must be 64 lowercase hex digits", "blob_sha256 form");
    // a feature in use and its requires entry go together
    CHECK(has(refusal(file_of(R"({"format": 1, "config": {"moe": {"layout": "cpu"}}})"), nullptr),
              "uses 'moe_cpu_slots' but requires does not list it"), "CPU slots without moe_cpu_slots");
    CHECK(has(refusal(file_of(R"({"format": 1, "requires": ["moe_cpu_slots"], "config": {"moe": {"layout": "gpu"}}})"), nullptr),
              "requires lists 'moe_cpu_slots' but the header does not use it"), "moe_cpu_slots on GPU packing");
    CHECK(has(refusal(file_of(R"({"format": 1, "config": {"moe": {"layout": "x"}}})"), nullptr), "config.moe.layout must be"),
          "unknown expert layout");
    CHECK(has(refusal(file_of(R"({"format": 1, "config": {"layer_types": ["deltanet"]}})"), nullptr),
              "uses 'layer_types'"), "layer_types without its entry");
    CHECK(has(refusal(file_of(R"({"format": 1, "config": {"attn_gate": true}})"), nullptr), "uses 'attn_gate'"),
          "attn_gate without its entry");
    CHECK(has(refusal(file_of(R"({"format": 1, "config": {}, "partial_layers": 2})"), nullptr), "uses 'partial_layers'"),
          "partial_layers without its entry");
    CHECK(refusal(file_of(R"({"format": 1, "config": {"layer_types": [], "attn_gate": false, "moe": {}}})"), &eng).empty(),
          "the shipped families' config (empty layer_types, no gate, GPU packing) is accepted");
    // the tensor table
    CHECK(tensors_refusal(R"({"tensors": {"a": {"offset": 0, "nbytes": 8, "dtype": "f32", "shape": [2]}}})", 256).empty(),
          "a tensor inside the blob");
    CHECK(tensors_refusal(R"({"tensors": {"a": {"offset": 256, "nbytes": 8, "dtype": "f32", "shape": [2]}}})", 256) ==
              "tensor a lies outside the file", "a tensor past the blob");
    CHECK(tensors_refusal(R"({"tensors": {"a": {"offset": 8, "nbytes": 8, "dtype": "f32", "shape": [2]}}})", 256) ==
              "tensor a offset is not 256-byte aligned", "an unaligned tensor");
    CHECK(tensors_refusal(R"({"tensors": {"a": {"offset": 0, "nbytes": 8, "dtype": "f16", "shape": [2]}}})", 256) ==
              "tensor a: shape x dtype is not nbytes", "f16 declared on f32 bytes");
    CHECK(tensors_refusal(R"({"tensors": {"a": {"offset": 0, "nbytes": 512, "dtype": "u8", "shape": [512]},
                                           "b": {"offset": 256, "nbytes": 8, "dtype": "f32", "shape": [2]}}})", 1024) ==
              "tensors overlap", "overlapping tensors");
    {  // one W4 matrix, 4 x 128, group 128, with offsets
        const char* ok = R"({"linears": {"w": {"bits": 4, "group": 128, "n": 4, "k": 128}}, "tensors": {
            "w.qweight": {"nbytes": 256, "dtype": "i32"}, "w.scales": {"nbytes": 8, "dtype": "f16"},
            "w.offsets": {"nbytes": 8, "dtype": "f16"}}})";
        const cbin::LinearMeta m = cbin::linear_meta(cj::parse(ok), "w");
        CHECK(m.bits == 4 && m.group == 128 && m.n == 4 && m.k == 128 && m.has_offsets && !m.has_bias, "a W4 matrix");
        std::string err, bad = ok;
        bad.replace(bad.find("\"nbytes\": 8, \"dtype\": \"f16\""), 27, "\"nbytes\": 8, \"dtype\": \"f32\"");
        try { cbin::linear_meta(cj::parse(bad), "w"); } catch (const std::exception& e) { err = e.what(); }
        CHECK(err == "w.scales: dtype must be f16", "f32 scales refused");
    }
    printf(fails ? "FAILED: %d\n" : "all cbin header checks passed\n", fails);
    return fails ? 1 : 0;
}
