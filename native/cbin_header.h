// The .cbin header read and checked on the CPU, before any device is selected (N35 stage 4, package P4; N5 G510, G522,
// G523). No CUDA: g++ compiles it alone (build/cbin_header, native/test_cbin_header.cpp), and native/engine_load.cu
// calls the same functions. Two older readers remain: native/engine_bpts.cu and native/carthage_native.cpp (G528).
//   read_header     magic | u64 header_len | JSON, `format`, the `requires` list against what a reader implements,
//                   `blob_sha256`'s form, the features a header uses against its `requires`
//   check_tensors   every tensor inside the blob, aligned, dtype x shape = nbytes, none overlapping
//   linear_meta     one quantised matrix: widths and the size / dtype of each of its tensors
//   cpu_expert_layout, map_expert_offs   one expert in the CPU kernel layout, and the header's nine offsets in the
//                   engine's order
//   describe        the validated description of a file (the qwen3_5_moe family is checked in full here)
#pragma once
#include "json.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cbin {

struct Header {
    cj::Value h;            // the header's JSON
    size_t header_len = 0;  // its bytes
    size_t blob_off = 0;    // file offset of the blob region (the header padded to 256)
    size_t blob_bytes = 0;  // file bytes from there
};

// Features beyond the format-1 baseline that native/engine_load.cu implements; every other listed one is refused.
// f32_norms (N5 P5): fp32 RMSNorm gains, router and gate rows and RoPE tables, on the dense and MoE layers the engine
// already runs (tests/test_q35_f32_weights.py); qwen3_5_moe stays refused by its other four features.
inline const std::vector<std::string>& engine_features() {
    static const std::vector<std::string> f = {"f32_norms"};
    return f;
}

// What a complete reader of the qwen3_5_moe family implements (tools/convert_q35.py writes these; `partial_layers`
// marks a file cut by --layers, which no reader runs): the engine's own features plus the family's four.
inline const std::vector<std::string>& q35_features() {
    static const std::vector<std::string> f = [] {
        std::vector<std::string> v = {"layer_types", "attn_gate", "partial_rotary", "moe_cpu_slots"};
        v.insert(v.end(), engine_features().begin(), engine_features().end());
        return v;
    }();
    return f;
}

inline bool requires_lists(const cj::Value& h, const std::string& name) {
    if (!h.has("requires") || h["requires"].kind != cj::Value::Arr) return false;
    for (auto& r : h["requires"].arr)
        if (r.kind == cj::Value::Str && r.str == name) return true;
    return false;
}

// Mandatory features: every entry the reader does not implement is refused by name instead of being ignored and
// misread. `implemented` null: the list's form only (a list of strings).
inline void check_requires(const cj::Value& h, const std::vector<std::string>* implemented) {
    if (!h.has("requires")) return;
    if (h["requires"].kind != cj::Value::Arr) throw std::runtime_error(".cbin header: requires must be a list");
    std::string missing;
    std::set<std::string> seen;
    for (auto& r : h["requires"].arr)
        if (r.kind == cj::Value::Str && !seen.insert(r.str).second)
            throw std::runtime_error(".cbin header: requires lists '" + r.str + "' twice");
    for (auto& r : h["requires"].arr) {
        if (r.kind == cj::Value::Str && implemented &&
            std::find(implemented->begin(), implemented->end(), r.str) != implemented->end())
            continue;
        if (r.kind == cj::Value::Str && !implemented) continue;
        missing += (missing.empty() ? "" : ", ") + (r.kind == cj::Value::Str ? "'" + r.str + "'" : std::string("(not a string)"));
    }
    if (!missing.empty()) throw std::runtime_error(".cbin header: unsupported required feature " + missing);
}

// The float rows `f32_norms` covers: RMSNorm gains, router and gate rows, RoPE tables.
inline bool is_weight_row(const std::string& n) {
    if (n == "final_norm" || n == "rope_cos" || n == "rope_sin" || n == "rope_cos_local" || n == "rope_sin_local") return true;
    for (const char* s : {".in_norm", ".post_norm", ".q_norm", ".k_norm", ".attn_out_norm", ".mlp_out_norm", ".dn_norm",
                          ".router", ".sh_router"}) {
        const size_t l = strlen(s);
        if (n.size() > l && n.compare(n.size() - l, l, s) == 0) return true;
    }
    return false;
}

// A header that uses a feature lists it, and the reverse: a reader that trusted `requires` alone would misread a file
// whose list was cut (CPU-layout expert slots pass every size check of the GPU packing, G522).
inline void check_features(const cj::Value& h) {
    if (!h.has("config") || h["config"].kind != cj::Value::Obj) return;  // the reader's own refusal follows
    const cj::Value& c = h["config"];
    auto flag = [&](const char* k) { return c.has(k) && c[k].kind == cj::Value::Bool && c[k].tf(); };
    std::string layout = "gpu";
    if (c.has("moe") && c["moe"].kind == cj::Value::Obj && c["moe"].has("layout")) {
        const cj::Value& l = c["moe"]["layout"];
        if (l.kind != cj::Value::Str || (l.str != "gpu" && l.str != "cpu"))
            throw std::runtime_error(".cbin header: config.moe.layout must be \"gpu\" or \"cpu\"");
        layout = l.str;
    }
    const std::pair<const char*, bool> uses[] = {
        {"layer_types", c.has("layer_types") && c["layer_types"].kind == cj::Value::Arr && !c["layer_types"].arr.empty()},
        {"attn_gate", flag("attn_gate")},
        {"moe_cpu_slots", layout == "cpu"},
        {"partial_layers", h.has("partial_layers")}};
    for (auto& [name, used] : uses)
        if (used != requires_lists(h, name))
            throw std::runtime_error(std::string(".cbin header: ") +
                                     (used ? "the header uses '" : "requires lists '") + name +
                                     (used ? "' but requires does not list it" : "' but the header does not use it"));
    // f32_norms, every family: the weight rows are fp32, all of them, exactly when the header lists the feature (a
    // reader of fp16 rows would read half of a fp32 one); a file that mixes the two is refused by the tensor's name
    if (!h.has("tensors") || h["tensors"].kind != cj::Value::Obj) return;  // the reader's own refusal follows
    const bool f32 = requires_lists(h, "f32_norms");
    for (auto& [n, t] : h["tensors"].obj) {
        if (!is_weight_row(n) || t.kind != cj::Value::Obj || !t.has("dtype") || t["dtype"].kind != cj::Value::Str) continue;
        if ((t["dtype"].str == "f32") != f32)
            throw std::runtime_error(".cbin header: " + n + ": dtype " + t["dtype"].str +
                                     (f32 ? ", but requires lists 'f32_norms' (every weight row is f32)"
                                          : ", but requires does not list 'f32_norms'"));
    }
}

// file: magic | u64 header_len | JSON | pad 256 | blobs. `base` holds the first `have` bytes of a file of `fsize`
// bytes (the header is enough: the blobs are never read here). `implemented`: see check_requires.
inline Header read_header(const char* base, size_t have, size_t fsize, const std::vector<std::string>* implemented) {
    if (fsize < 16 || have < 16 || memcmp(base, "CBIN0001", 8) != 0) throw std::runtime_error("not a .cbin v1 file");
    uint64_t hlen;
    memcpy(&hlen, base + 8, 8);
    if (hlen > fsize - 16 || hlen > have - 16) throw std::runtime_error("truncated .cbin header");
    Header hd;
    hd.h = cj::parse(std::string(base + 16, hlen));
    hd.header_len = hlen;
    hd.blob_off = 16 + hlen;
    hd.blob_off += (256 - hd.blob_off % 256) % 256;
    if (hd.blob_off > fsize) throw std::runtime_error("truncated .cbin file");
    hd.blob_bytes = fsize - hd.blob_off;
    const cj::Value& h = hd.h;
    // docs/FORMAT.md: format 1 is the only layout this reader knows; a later one is refused, not misread
    if (!h.has("format") || h["format"].kind != cj::Value::Num || h["format"].i() != 1)
        throw std::runtime_error(".cbin header: format must be 1 (docs/FORMAT.md)");
    check_requires(h, implemented);
    // the payload checksum is checked by `carthage-native verify`, not on this start path; its form is checked here
    if (h.has("blob_sha256")) {
        const cj::Value& s = h["blob_sha256"];
        if (s.kind != cj::Value::Str || s.str.size() != 64 ||
            s.str.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error(".cbin header: blob_sha256 must be 64 lowercase hex digits");
    }
    check_features(h);
    return hd;
}

inline void check_tensors(const cj::Value& h, size_t blob_bytes) {
    const cj::Value& T = h["tensors"];
    std::vector<std::pair<long long, long long>> spans;
    for (auto& [n, t] : T.obj) {  // every tensor must lie inside the file's blob
        const long long o = t["offset"].i(), b = t["nbytes"].i(), blob = (long long)blob_bytes;
        if (o < 0 || b < 0 || o > blob || b > blob - o) throw std::runtime_error("tensor " + n + " lies outside the file");
        if (o % 256)  // the writer aligns every blob; host-side typed reads (embed / experts) rely on it
            throw std::runtime_error("tensor " + n + " offset is not 256-byte aligned");
        // V3 fuzzer: the declared dtype and shape describe exactly nbytes (a header edited in one field is refused)
        const std::string dt = t["dtype"].s();
        const long long es = dt == "f16" ? 2 : dt == "f32" || dt == "i32" ? 4 : dt == "u8" || dt == "i8" ? 1 : 0;
        if (!es) throw std::runtime_error("tensor " + n + ": unsupported dtype " + dt);
        if (t["shape"].kind != cj::Value::Arr || t["shape"].arr.empty())
            throw std::runtime_error("tensor " + n + ": shape must be a non-empty list");
        long long elems = 1;
        for (auto& d : t["shape"].arr) {
            const long long v = d.i();
            if (v < 1 || elems > b / v) throw std::runtime_error("tensor " + n + ": shape does not match its size");
            elems *= v;
        }
        if (b % es || elems != b / es) throw std::runtime_error("tensor " + n + ": shape x dtype is not nbytes");
        spans.push_back({o, b});
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i)  // V3 fuzzer: a shifted offset reading part of a neighbour
        if (spans[i - 1].first + spans[i - 1].second > spans[i].first) throw std::runtime_error("tensors overlap");
}

struct LinearMeta {
    int bits = 0, group = 0, n = 0, k = 0;
    bool has_offsets = false, has_bias = false;
};

// One quantised matrix of `linears`: its widths, and every one of its tensors at the size and dtype they imply.
inline LinearMeta linear_meta(const cj::Value& h, const std::string& n) {
    const cj::Value& m = h["linears"][n];
    const cj::Value& T = h["tensors"];
    LinearMeta L;
    L.bits = m["bits"].i32(); L.group = m["group"].i32(); L.n = m["n"].i32(); L.k = m["k"].i32();
    L.has_offsets = T.has(n + ".offsets"); L.has_bias = T.has(n + ".bias");
    // the entry's own flags, where it carries them, agree with the tensor table: a deleted offsets tensor would turn
    // an asymmetric W4 matrix into the symmetric format (P4 review)
    if ((m.has("has_offsets") && m["has_offsets"].tf() != L.has_offsets) || (m.has("has_bias") && m["has_bias"].tf() != L.has_bias))
        throw std::runtime_error(n + ": has_offsets / has_bias disagree with the tensor table");
    // EC5 / 5.2d: the bit width selects the kernel, so an unsupported one must not silently run another format
    const bool hb = L.bits == 5 || L.bits == 6;
    if (L.bits != 4 && L.bits != 8 && !hb)
        throw std::runtime_error(n + ": unsupported bits " + std::to_string(L.bits) + " (4, 5, 6, 8)");
    // presence from the file's tensor table: a host-resident embedding (E2) is not in the device arena
    if (!T.has(n + ".qweight") || !T.has(n + ".scales") || hb != T.has(n + ".qhigh"))
        throw std::runtime_error(n + ": missing qweight / scales, or qhigh present iff bits 5 / 6 violated");
    // every tensor's size is checked (no out-of-bounds reads; F2: W4 / W8 too, and K % group - the kernels drop tails)
    if (L.n < 1 || L.k < 1 || L.group < 64 || L.group % 64 || L.k % L.group)
        throw std::runtime_error(n + ": needs group % 64 == 0 and K % group == 0");
    const size_t N = L.n, K = L.k;
    auto need = [&](const std::string& t, size_t bytes) {
        if ((size_t)T[n + t]["nbytes"].i() != bytes)
            throw std::runtime_error(n + t + ": " + std::to_string(T[n + t]["nbytes"].i()) + " bytes, expected " + std::to_string(bytes));
        // V3 fuzzer: packed codes are i32 words, scales / offsets / bias f16 (same-width f32 / i32 would load)
        const char* dt = t == ".qweight" || t == ".qhigh" ? "i32" : "f16";
        if (T[n + t]["dtype"].s() != dt) throw std::runtime_error(n + t + ": dtype must be " + dt);
    };
    need(".qweight", K / 8 * N * (hb ? 4 : L.bits));  // K % 64 == 0: exact, and K * N * 8 could wrap size_t
    need(".scales", K / L.group * N * 2);
    if (L.has_offsets) need(".offsets", K / L.group * N * 2);
    if (L.has_bias) need(".bias", N * 2);
    if (hb) {  // offsets are part of the W5 / W6 format
        if (!L.has_offsets || L.n % 4) throw std::runtime_error(n + ": W5 / W6 needs offsets and N % 4 == 0");
        need(".qhigh", K / 64 * (L.bits == 6 ? 4 : 2) * N * 4);
    } else if (L.bits == 4 && L.n % 4) {
        // Offset-less W4 is the signed symmetric format: unsigned code q stores q_signed + 8 and the kernels
        // reconstruct offset = -8 * scale. Asymmetric W4 continues to carry an explicit offsets tensor.
        throw std::runtime_error(n + ": W4 needs N % 4 == 0");
    }
    return L;
}

// CPU layout of one expert (fp16 scales / offsets, offsets absent when symmetric):
// [gate w | up w | down w | gate s | gate o | up s | up o | down s | down o]. raw_off: gate / up / down w, then s, o
// per part (native/engine.h raw_off_); returns the slot's bytes, padded to 256.
inline size_t cpu_expert_layout(size_t hidden, size_t inter, size_t group, bool symmetric, size_t raw_off[9]) {
    const size_t wb = inter * hidden / 2, s_gu = inter * (hidden / group) * 2, s_d = hidden * (inter / group) * 2;
    const size_t o_gu = symmetric ? 0 : s_gu, o_d = symmetric ? 0 : s_d;
    raw_off[0] = 0; raw_off[1] = wb; raw_off[2] = 2 * wb;
    raw_off[3] = 3 * wb; raw_off[4] = raw_off[3] + s_gu; raw_off[5] = raw_off[4] + o_gu;
    raw_off[6] = raw_off[5] + s_gu; raw_off[7] = raw_off[6] + o_gu; raw_off[8] = raw_off[7] + s_d;
    return (raw_off[8] + o_d + 255) / 256 * 256;
}

// The header's nine offsets are offs[3 * part + field] (part: gate, up, down; field: weights, scales, offsets;
// tools/carthage_cost/moe.py expert_cpu_offs); the engine's are weights x3, then scales and offsets per part. They are
// not the same order: an identity copy reads the gate scales as the up weights (G523).
inline void map_expert_offs(const long long offs[9], long long raw_off[9]) {
    for (int p = 0; p < 3; ++p) {
        raw_off[p] = offs[3 * p];
        raw_off[3 + 2 * p] = offs[3 * p + 1];
        raw_off[4 + 2 * p] = offs[3 * p + 2];
    }
}

// The expert parts' bit widths: a list, one entry per part present, every one 4 (the slot layout is W4 sizes). A
// value that is not a list has no entries, and must not pass as "nothing but W4" (P4 review).
inline void check_expert_bits(const cj::Value& mo) {
    const cj::Value& b = mo["bits"];
    if (b.kind != cj::Value::Arr || b.arr.empty()) throw std::runtime_error("MoE config: bits must be a non-empty list");
    for (auto& v : b.arr)
        if (v.i() != 4) throw std::runtime_error("native MoE: W4 experts only");
}

struct Description {
    std::string family;
    int layers = 0;
    std::vector<std::string> layer_types;  // one per layer ("attention" where the header has no `layer_types`)
    std::vector<std::string> required;     // the header's `requires`
    long long partial_layers = -1;         // a file cut by --layers holds this many; -1: whole
    std::map<std::string, LinearMeta> linears;
    bool moe = false;
    std::string moe_layout;                // "gpu" (re-laid at load) or "cpu" (the CPU kernel's slots, as stored)
    bool moe_symmetric = false;            // from the header (a "gpu" file: decided by the loader's scan, false here)
    long long slot_bytes = 0;
    long long offs[9] = {};                // the header's order
    size_t raw_off[9] = {};                // the engine's order ("cpu" only)
    size_t raw_bytes = 0;
    bool family_checked = false;           // the per-layer tensor set and shapes were checked here (qwen3_5_moe)
};

namespace detail {

inline void expect_linear(const Description& d, const std::string& name, long long n, long long k) {
    auto it = d.linears.find(name);
    if (it == d.linears.end()) throw std::runtime_error(name + ": missing");
    if (it->second.n != n || it->second.k != k)
        throw std::runtime_error(name + ": shape " + std::to_string(it->second.n) + "x" + std::to_string(it->second.k) +
                                 ", expected " + std::to_string(n) + "x" + std::to_string(k));
}

// A float tensor of this family: fp32 at exactly this shape (the engine's fp16 paths would read half of it).
inline void expect_f32(const cj::Value& T, const std::string& name, const std::vector<long long>& shape) {
    if (!T.has(name)) throw std::runtime_error(name + ": missing");
    const cj::Value& t = T[name];
    if (t["dtype"].s() != "f32") throw std::runtime_error(name + ": dtype must be f32 (f32_norms), found " + t["dtype"].s());
    bool same = t["shape"].arr.size() == shape.size();
    for (size_t i = 0; same && i < shape.size(); ++i) same = t["shape"].arr[i].i() == shape[i];
    if (!same) throw std::runtime_error(name + ": invalid shape");
}

// qwen3_5_moe (KAT): DeltaNet and gated-attention layers, an MoE block with a shared expert in every layer, fp32
// gains / routers / RoPE rows, experts stored in the CPU kernel layout.
inline void check_q35(const cj::Value& h, size_t blob_bytes, Description& d) {
    const cj::Value& c = h["config"];
    const cj::Value& T = h["tensors"];
    for (const std::string& f : q35_features())  // partial_rotary follows rotary_dim, below
        if (f != "partial_rotary" && !requires_lists(h, f))
            throw std::runtime_error("qwen3_5_moe: requires does not list '" + f + "'");
    const long long H = c["hidden"].i32(), NH = c["heads"].i32(), KVH = c["kv_heads"].i32(), D = c["head_dim"].i32();
    const long long V = c["vocab"].i32();
    const double eps = c["eps"].d();
    // `intermediate` is not read: every layer is MoE, so no dense MLP has that width
    if (H < 64 || H % 64 || NH < 1 || KVH < 1 || D < 1 || NH % KVH || d.layers < 1 || V < 1 || !std::isfinite(eps) ||
        eps <= 0 || NH * D > INT_MAX)
        throw std::runtime_error("qwen3_5_moe: invalid model dimensions");
    if (d.layer_types.size() != (size_t)d.layers) throw std::runtime_error("layer_types: one entry per layer required");
    for (const std::string& t : d.layer_types)
        if (t != "deltanet" && t != "attention") throw std::runtime_error("layer_types: unknown layer type '" + t + "'");
    const long long R = c["rotary_dim"].i32();
    if (R < 0 || R % 2 || R > D) throw std::runtime_error("qwen3_5_moe: rotary_dim must be even and at most head_dim");
    if ((R != 0) != requires_lists(h, "partial_rotary"))
        throw std::runtime_error("qwen3_5_moe: rotary_dim and the 'partial_rotary' entry of requires disagree");
    const long long KH = c["dn_key_heads"].i32(), VH = c["dn_value_heads"].i32(), KD = c["dn_key_dim"].i32();
    const long long VD = c["dn_value_dim"].i32(), CK = c["dn_conv"].i32();
    if (KH < 1 || VH < 1 || KD < 1 || VD < 1 || CK < 1 || VH % KH || 2 * KH * KD + VH * VD > INT_MAX)
        throw std::runtime_error("qwen3_5_moe: invalid DeltaNet dimensions");
    // the conv's window holds its last dn_conv - 1 input columns (runtime/engine.py): one tap leaves none
    if (CK < 2) throw std::runtime_error("qwen3_5_moe: dn_conv must be at least 2");
    // MoE: the CPU kernel layout, exactly as cpu_expert_layout places it
    if (!d.moe || d.moe_layout != "cpu") throw std::runtime_error("qwen3_5_moe: experts must be stored in the CPU layout");
    // the family's files carry the offsets (tools/convert_q35.py); the offset-less slot has no reader here
    if (d.moe_symmetric)
        throw std::runtime_error("qwen3_5_moe: symmetric expert slots (moe.symmetric) are not implemented");
    // the family renormalises the routed weights (runtime/engine.py); the engine reads the flag, default off
    if (!c.has("norm_topk_prob") || !c["norm_topk_prob"].tf())
        throw std::runtime_error("qwen3_5_moe: norm_topk_prob must be true");
    const cj::Value& mo = c["moe"];
    const long long E = c["num_experts"].i32(), topk = c["experts_per_tok"].i32();
    const long long Ie = mo["inter"].i32(), g = mo["group"].i32();
    if (E < 1 || topk < 1 || topk > E || Ie < 64 || d.slot_bytes <= 0)
        throw std::runtime_error("MoE config: need num_experts >= 1, 1 <= experts_per_tok <= num_experts, "
                                 "inter >= 64, slot_bytes > 0");
    if (d.slot_bytes > (long long)blob_bytes / E) throw std::runtime_error("MoE config: num_experts * slot_bytes exceeds the file");
    if (g <= 0 || g % 64 || g > 256 || H % g || Ie % g)
        throw std::runtime_error("MoE expert group " + std::to_string(g) + " unsupported (need % 64, <= 256, dividing hidden / inter)");
    check_expert_bits(mo);
    // every layer of this family is MoE, and none is MLA: fields the engine reads later are refused here, by name
    if (mo["layers"].kind != cj::Value::Arr || mo["layers"].arr.size() != (size_t)d.layers)
        throw std::runtime_error("qwen3_5_moe: moe.layers needs one entry per layer");
    for (auto& v : mo["layers"].arr)
        if (!v.tf()) throw std::runtime_error("qwen3_5_moe: every layer is MoE");
    if (c["kv_lora_rank"].i() != 0 || c["q_lora_rank"].i() != 0)
        throw std::runtime_error("qwen3_5_moe: kv_lora_rank and q_lora_rank must be 0");
    if (c["eos_token_ids"].kind != cj::Value::Arr || c["eos_token_ids"].arr.empty())
        throw std::runtime_error("qwen3_5_moe: eos_token_ids must be a non-empty list");
    for (auto& e : c["eos_token_ids"].arr)
        if (e.i() < 0 || e.i() >= V) throw std::runtime_error("qwen3_5_moe: eos_token_ids outside the vocabulary");
    size_t want[9];
    const size_t want_bytes = cpu_expert_layout((size_t)H, (size_t)Ie, (size_t)g, false, want);
    long long got[9];
    map_expert_offs(d.offs, got);
    for (int p = 0; p < 3; ++p) {
        if (got[p] != (long long)want[p] || got[3 + 2 * p] != (long long)want[3 + 2 * p] ||
            got[4 + 2 * p] != (long long)want[4 + 2 * p])
            throw std::runtime_error("MoE expert slot layout: part " + std::to_string(p) + " is not at the CPU layout's offsets");
    }
    if ((size_t)d.slot_bytes != want_bytes)
        throw std::runtime_error("MoE expert slot layout: slot_bytes " + std::to_string(d.slot_bytes) + ", the CPU layout has " +
                                 std::to_string(want_bytes));
    std::copy(want, want + 9, d.raw_off);
    d.raw_bytes = want_bytes;
    // weights
    const std::string emb = c["tied_embeddings"].tf() ? "lm_head" : "embed";
    expect_linear(d, "lm_head", V, H);
    expect_linear(d, emb, V, H);
    if (d.linears.at(emb).bits != 8) throw std::runtime_error("embedding lookup needs a W8 table");
    expect_f32(T, "final_norm", {H});
    const long long rope_dim = R ? R : D;
    if (!T.has("rope_cos") || T["rope_cos"]["shape"].arr.empty()) throw std::runtime_error("rope_cos: missing");
    const long long rows = T["rope_cos"]["shape"][0].i();
    expect_f32(T, "rope_cos", {rows, rope_dim});
    expect_f32(T, "rope_sin", {rows, rope_dim});
    const long long present = d.partial_layers < 0 ? d.layers : d.partial_layers;
    if (present < 1 || present > d.layers) throw std::runtime_error("partial_layers: must be 1 .. layers");
    for (long long i = 0; i < present; ++i) {
        const std::string p = "layers." + std::to_string(i);
        expect_f32(T, p + ".in_norm", {H});
        expect_f32(T, p + ".post_norm", {H});
        if (d.layer_types[i] == "attention") {
            expect_linear(d, p + ".q", NH * D, H);
            if (c["attn_gate"].tf()) expect_linear(d, p + ".q_gate", NH * D, H);
            expect_linear(d, p + ".k", KVH * D, H);
            expect_linear(d, p + ".v", KVH * D, H);
            expect_linear(d, p + ".o", H, NH * D);
            expect_f32(T, p + ".q_norm", {D});
            expect_f32(T, p + ".k_norm", {D});
        } else {
            expect_linear(d, p + ".dn_qkv", 2 * KH * KD + VH * VD, H);
            expect_linear(d, p + ".dn_z", VH * VD, H);
            expect_linear(d, p + ".dn_out", H, VH * VD);
            expect_f32(T, p + ".dn_a", {VH, H});
            expect_f32(T, p + ".dn_b", {VH, H});
            expect_f32(T, p + ".dn_A_log", {VH});
            expect_f32(T, p + ".dn_dt_bias", {VH});
            expect_f32(T, p + ".dn_conv", {2 * KH * KD + VH * VD, CK});
            expect_f32(T, p + ".dn_norm", {VD});
        }
        expect_f32(T, p + ".router", {E, H});
        expect_f32(T, p + ".sh_router", {H});
        auto sh = d.linears.find(p + ".sh_gate");
        if (sh == d.linears.end()) throw std::runtime_error(p + ".sh_gate: missing");
        const long long si = sh->second.n;
        expect_linear(d, p + ".sh_gate", si, H);
        expect_linear(d, p + ".sh_up", si, H);
        expect_linear(d, p + ".sh_down", H, si);
        const std::string en = p + ".experts";
        if (!T.has(en) || T[en]["dtype"].s() != "u8" || T[en]["nbytes"].i() != E * d.slot_bytes)
            throw std::runtime_error(en + ": missing, or size != num_experts * slot_bytes");
    }
    d.family_checked = true;
}

}  // namespace detail

// The validated description of a file. Every family: the tensor table, each quantised matrix, the expert slot keys.
// qwen3_5_moe: also the per-layer tensor set, shapes and dtypes (the other families' are checked by the engine's
// loader, after this).
inline Description describe(const Header& hd) {
    const cj::Value& h = hd.h;
    const cj::Value& c = h["config"];
    check_tensors(h, hd.blob_bytes);
    Description d;
    d.family = c["model_type"].s();
    d.layers = c["layers"].i32();
    // correctness bound: every layer owns at least one tensor (and the list below is one string per layer)
    if (d.layers < 1 || (size_t)d.layers > h["tensors"].obj.size())
        throw std::runtime_error("config.layers: must be 1 .. the number of tensors");
    if (h.has("requires"))
        for (auto& r : h["requires"].arr) d.required.push_back(r.s());
    if (h.has("partial_layers")) d.partial_layers = h["partial_layers"].i();
    if (c.has("layer_types") && c["layer_types"].kind == cj::Value::Arr && !c["layer_types"].arr.empty()) {
        for (auto& t : c["layer_types"].arr) d.layer_types.push_back(t.s());
    } else {
        d.layer_types.assign((size_t)d.layers, "attention");
    }
    for (auto& [n, m] : h["linears"].obj) {
        (void)m;
        d.linears[n] = linear_meta(h, n);
    }
    if (c.has("moe") && c["moe"].kind == cj::Value::Obj) {
        const cj::Value& mo = c["moe"];
        d.moe = true;
        d.moe_layout = mo.has("layout") ? mo["layout"].s() : "gpu";
        d.slot_bytes = mo["slot_bytes"].i();
        if (mo["offs"].arr.size() != 9) throw std::runtime_error("MoE expert slot layout: 9 part offsets required");
        for (int i = 0; i < 9; ++i) d.offs[i] = mo["offs"].arr[i].i();
        if (d.moe_layout == "cpu") d.moe_symmetric = mo["symmetric"].tf();  // from the header, not from a scan
    }
    if (d.family == "qwen3_5_moe") detail::check_q35(h, hd.blob_bytes, d);
    return d;
}

}  // namespace cbin
