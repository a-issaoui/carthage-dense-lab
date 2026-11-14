// N5 G221: the 7B BPTS draft vocabulary (research/n5/plans/2026-11-10_g221_draft_head.md). The draft head drafts with
// the lm_head columns of N token ids only; verify keeps the full head, so the emitted tokens never change. The ids are
// the first N of the sidecar's ranking (tools/make_draftvocab.py: corpus frequency interleaved with id order, G221 (4);
// layout there), sorted ascending, so the compact
// argmax's lowest-index tie rule is the full head's lowest-id rule on the kept set. Host only, no CUDA.
#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "sha256.h"

namespace carthage {

struct DraftVocabCfg {
    int n = 0;         // 0: off (the full head drafts, today's path)
    std::string path;  // the sidecar when n > 0
};

// The configuration matrix (plan, Codex round 3 #5): N unset and path unset -> off; N = 0 -> off, the path never
// opened; N positive, a multiple of 64 -> that N with the path, or <cbin stem>.draftvocab.bin; anything else (empty,
// non-numeric, negative, not a multiple of 64, a path without N) throws. N <= V is checked by the loader.
inline DraftVocabCfg draft_vocab_config(const char* n_env, const char* path_env, const std::string& cbin) {
    DraftVocabCfg c;
    if (!n_env) {
        if (path_env) throw std::runtime_error("CARTHAGE_DRAFT_VOCAB set without CARTHAGE_DRAFT_VOCAB_N");
        return c;
    }
    char* end = nullptr;
    errno = 0;
    const long n = strtol(n_env, &end, 10);
    if (!(*n_env >= '0' && *n_env <= '9') || *end || errno || n < 0 || n > (1L << 30) || n % 64)
        throw std::runtime_error(std::string("CARTHAGE_DRAFT_VOCAB_N: not 0 or a positive multiple of 64: '") + n_env +
                                 "'");
    c.n = (int)n;
    if (c.n == 0) return c;
    if (path_env) {
        if (!*path_env) throw std::runtime_error("CARTHAGE_DRAFT_VOCAB: empty path");
        c.path = path_env;
    } else {
        const size_t dot = cbin.size() >= 5 && cbin.compare(cbin.size() - 5, 5, ".cbin") == 0 ? cbin.size() - 5
                                                                                               : cbin.size();
        c.path = cbin.substr(0, dot) + ".draftvocab.bin";
    }
    return c;
}

struct DraftVocab {
    std::vector<int32_t> map;  // n token ids, strictly ascending
    std::string sha256;        // of the whole sidecar file (logged)
};

inline uint32_t dv_u32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }

// Validates everything before the caller allocates (plan, Codex round 1 #1): exact size, version 1, count == V, every id
// in [0, V) once, the manifest hash, and the binding to the loaded .cbin (its size and the sha256 of its bytes
// [0, data offset)); then the first n ids, sorted ascending. Throws std::runtime_error with the reason.
inline DraftVocab draft_vocab_load(const std::string& path, int V, uint64_t cbin_size, const uint8_t* cbin_index,
                                   size_t cbin_index_len, int n) {
    auto fail = [&](const std::string& why) { throw std::runtime_error("draft vocabulary " + path + ": " + why); };
    if (n <= 0 || n % 64 || n > V) fail("N " + std::to_string(n) + " is not a multiple of 64 in [64, V]");
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) fail(std::string("cannot open: ") + strerror(errno));
    std::vector<uint8_t> raw;
    uint8_t buf[1 << 16];
    for (size_t k; (k = fread(buf, 1, sizeof buf, f)) > 0;) raw.insert(raw.end(), buf, buf + k);
    const bool err = ferror(f);
    fclose(f);
    if (err) fail("read error");
    constexpr size_t HEADER = 96;
    if (raw.size() < HEADER || memcmp(raw.data(), "CDVOCAB1", 8)) fail("not a draft-vocabulary sidecar");
    const uint32_t ver = dv_u32(&raw[8]), fv = dv_u32(&raw[12]), count = dv_u32(&raw[16]), mlen = dv_u32(&raw[20]);
    uint64_t csize;
    memcpy(&csize, &raw[24], 8);
    const uint64_t off = HEADER + ((uint64_t)mlen + 3) / 4 * 4;
    if (ver != 1) fail("version " + std::to_string(ver));
    if (fv != (uint32_t)V || count != (uint32_t)V) fail("V / count do not match the model's vocabulary");
    if (off + 4ull * count != raw.size()) fail("size does not match its header");
    Sha256 ms;
    ms.update(&raw[HEADER], mlen);
    std::string want_m;
    for (int i = 0; i < 32; ++i) { char h[3]; snprintf(h, 3, "%02x", raw[64 + i]); want_m += h; }
    if (ms.hex() != want_m) fail("manifest hash mismatch");
    if (csize != cbin_size) fail("built for another .cbin (size)");
    Sha256 is;
    is.update(cbin_index, cbin_index_len);
    std::string want_i;
    for (int i = 0; i < 32; ++i) { char h[3]; snprintf(h, 3, "%02x", raw[32 + i]); want_i += h; }
    if (is.hex() != want_i) fail("built for another .cbin (header / index hash)");
    std::vector<uint8_t> seen((size_t)V, 0);
    std::vector<int32_t> ids(count);
    memcpy(ids.data(), &raw[off], 4ull * count);
    for (int32_t id : ids) {
        if (id < 0 || id >= V || seen[(size_t)id]) fail("ids out of range or duplicated");
        seen[(size_t)id] = 1;
    }
    DraftVocab d;
    d.map.assign(ids.begin(), ids.begin() + n);
    std::sort(d.map.begin(), d.map.end());
    Sha256 fs;
    fs.update(raw.data(), raw.size());
    d.sha256 = fs.hex();
    return d;
}

// The sampled path's proposal over the kept ids (G221): q's compact ids become token ids and its dense table (p by id)
// is rebuilt at width V, 0 outside the kept set. Q has id (ints), p (doubles) and dense (doubles).
template <class Q>
void draft_vocab_map_proposal(Q& q, const std::vector<int32_t>& map, int V) {
    std::vector<double> dense((size_t)V, 0.0);
    for (size_t a = 0; a < q.id.size(); ++a) {
        q.id[a] = map.at((size_t)q.id[a]);
        dense[(size_t)q.id[a]] = q.p[a];
    }
    q.dense.swap(dense);
}

}  // namespace carthage
