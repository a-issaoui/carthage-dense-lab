// build/cbin_header FILE [--reader engine|family|FEATURE,FEATURE...]: a .cbin header read and validated on the CPU
// (native/cbin_header.h, the parser the engine's loader uses), printed as JSON. Only the header's bytes are read, never
// the blobs. Exit 1 with the refusal on stderr when the header itself is invalid; a reader that does not implement
// the file's `requires` is reported in "reader" (the header is still described). tests/test_cbin_header_native.py.
#include "cbin_header.h"

#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

static std::string quote(const std::string& s) {
    std::string o = "\"";
    for (unsigned char ch : s) {
        if (ch == '"' || ch == '\\') { o += '\\'; o += (char)ch; }
        else if (ch < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", ch); o += b; }
        else o += (char)ch;
    }
    return o + "\"";
}

template <class It, class F> static std::string join(It a, It b, F item) {
    std::string o;
    for (It i = a; i != b; ++i) o += (o.empty() ? "" : ", ") + item(*i);
    return o;
}

// "layers.12.q" -> "q": the per-layer tensors of one kind form a class
static std::string klass(const std::string& n) {
    if (n.compare(0, 7, "layers.") != 0) return n;
    const size_t dot = n.find('.', 7);
    return dot == std::string::npos ? n : n.substr(dot + 1);
}

int main(int argc, char** argv) {
    std::string path, reader = "family";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reader" && i + 1 < argc) reader = argv[++i];
        else if (path.empty() && a.compare(0, 2, "--") != 0) path = a;
        else path.clear(), i = argc;
    }
    if (path.empty()) {
        fprintf(stderr, "usage: cbin_header FILE [--reader engine|family|FEATURE,FEATURE...]\n");
        return 2;
    }
    std::vector<std::string> impl;
    if (reader == "family") impl = cbin::q35_features();
    else if (reader == "engine") impl = cbin::engine_features();
    else
        for (size_t p = 0; p <= reader.size();) {
            const size_t q = std::min(reader.find(',', p), reader.size());
            if (q > p) impl.push_back(reader.substr(p, q - p));
            p = q + 1;
        }
    try {
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct Close { int fd; ~Close() { close(fd); } } closer{fd};
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size < 0) throw std::runtime_error("cannot stat " + path);
        const size_t fsize = (size_t)st.st_size;
        std::string buf(std::min<size_t>(fsize, 16), '\0');
        auto fill = [&](size_t from) {  // the file's bytes [from, buf.size())
            for (size_t at = from; at < buf.size();) {
                const ssize_t r = pread(fd, &buf[at], buf.size() - at, (off_t)at);
                if (r <= 0) throw std::runtime_error("cannot read " + path);
                at += (size_t)r;
            }
        };
        fill(0);
        if (buf.size() == 16 && memcmp(buf.data(), "CBIN0001", 8) == 0) {
            uint64_t hlen;
            memcpy(&hlen, buf.data() + 8, 8);
            if (hlen <= fsize - 16) { buf.resize(16 + hlen); fill(16); }  // else: read_header refuses the length
        }
        const cbin::Header hd = cbin::read_header(buf.data(), buf.size(), fsize, nullptr);
        const cbin::Description d = cbin::describe(hd);
        std::string refused;
        try { cbin::check_requires(hd.h, &impl); } catch (const std::exception& e) { refused = e.what(); }

        std::map<std::string, int> type_n;
        for (auto& t : d.layer_types) ++type_n[t];
        // quantised matrices by class: bits, group, offsets present -> count
        std::map<std::string, std::map<std::string, int>> widths, dtypes;
        std::set<std::string> parts;  // the tensors that belong to a matrix
        for (auto& [n, m] : d.linears) {
            ++widths[klass(n)]["{\"bits\": " + std::to_string(m.bits) + ", \"group\": " + std::to_string(m.group) +
                               ", \"offsets\": " + (m.has_offsets ? "true" : "false")];
            for (const char* s : {".qweight", ".qhigh", ".scales", ".offsets", ".bias"}) parts.insert(n + s);
        }
        for (auto& [n, t] : hd.h["tensors"].obj)
            if (!parts.count(n)) ++dtypes[klass(n)][t["dtype"].s()];
        using Counts = std::pair<const std::string, int>;
        using Classes = std::pair<const std::string, std::map<std::string, int>>;
        auto count = [](const Counts& kv) { return quote(kv.first) + ": " + std::to_string(kv.second); };

        printf("{\"header_bytes\": %zu, \"blob_offset\": %zu, \"file_bytes\": %zu, \"tensors\": %zu, \"linears\": %zu,\n",
               hd.header_len, hd.blob_off, fsize, hd.h["tensors"].obj.size(), d.linears.size());
        printf(" \"family\": %s, \"layers\": %d, \"family_checked\": %s, \"partial_layers\": %s,\n", quote(d.family).c_str(),
               d.layers, d.family_checked ? "true" : "false",
               d.partial_layers < 0 ? "null" : std::to_string(d.partial_layers).c_str());
        printf(" \"layer_type_counts\": {%s},\n", join(type_n.begin(), type_n.end(), count).c_str());
        printf(" \"layer_types\": [%s],\n", join(d.layer_types.begin(), d.layer_types.end(), quote).c_str());
        printf(" \"requires\": [%s],\n", join(d.required.begin(), d.required.end(), quote).c_str());
        printf(" \"widths\": {%s},\n", join(widths.begin(), widths.end(), [](const Classes& kv) {
            return quote(kv.first) + ": [" + join(kv.second.begin(), kv.second.end(), [](const Counts& v) {
                return v.first + ", \"count\": " + std::to_string(v.second) + "}"; }) + "]"; }).c_str());
        printf(" \"dtypes\": {%s},\n", join(dtypes.begin(), dtypes.end(), [&](const Classes& kv) {
            return quote(kv.first) + ": {" + join(kv.second.begin(), kv.second.end(), count) + "}"; }).c_str());
        if (d.moe) {
            auto num = [](long long v) { return std::to_string(v); };
            printf(" \"moe\": {\"layout\": %s, \"symmetric\": %s, \"slot_bytes\": %lld, \"offs\": [%s]", quote(d.moe_layout).c_str(),
                   d.moe_symmetric ? "true" : "false", d.slot_bytes, join(d.offs, d.offs + 9, num).c_str());
            if (d.raw_bytes)  // the engine's order (native/engine.h raw_off_), for a checked CPU layout
                printf(", \"raw_off\": [%s], \"raw_bytes\": %zu", join(d.raw_off, d.raw_off + 9, num).c_str(), d.raw_bytes);
            printf("},\n");
        } else {
            printf(" \"moe\": null,\n");
        }
        printf(" \"reader\": {\"name\": %s, \"implements\": [%s], \"accepted\": %s, \"refusal\": %s}}\n", quote(reader).c_str(),
               join(impl.begin(), impl.end(), quote).c_str(), refused.empty() ? "true" : "false",
               refused.empty() ? "null" : quote(refused).c_str());
    } catch (const std::exception& e) {
        fprintf(stderr, "cbin_header: %s\n", e.what());
        return 1;
    }
    return 0;
}
