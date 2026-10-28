// ROADMAP R1: host-only driver of native/tokenizer.h for tests/test_tokenizer_native.py (no CUDA).
//   build/tokenize TOKENIZER_JSON encode [--no-special]   stdin: JSON array of strings  -> stdout: array of id arrays
//   build/tokenize TOKENIZER_JSON decode [--skip-special]  stdin: JSON array of id arrays -> stdout: array of strings
// A text the tokenizer refuses (invalid UTF-8) gives null in its slot; any other failure exits 1 with the message.
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>

#include "tokenizer.h"

namespace {

void put_json_string(std::string& o, const std::string& s) {
    o += '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    o += '"';
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc >= 3 ? argv[2] : "";
    if (mode != "encode" && mode != "decode") {
        std::fprintf(stderr, "usage: %s TOKENIZER_JSON encode [--no-special] | decode [--skip-special]\n", argv[0]);
        return 2;
    }
    const std::string opt = argc > 3 ? argv[3] : "";
    const bool flag = opt == (mode == "encode" ? "--no-special" : "--skip-special");
    if (argc > 4 || (argc == 4 && !flag)) {
        std::fprintf(stderr, "unknown option %s\n", opt.c_str());
        return 2;
    }
    try {
        const auto tk = carthage::tok::Tokenizer::from_file(argv[1]);
        const std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
        const cj::Value v = cj::parse(in);
        std::string out = "[";
        for (size_t i = 0; i < v.arr.size(); ++i) {
            if (i) out += ',';
            if (mode == "encode") {
                std::vector<int32_t> ids;
                try {
                    ids = tk.encode(v[i].s(), !flag);
                } catch (const std::invalid_argument&) {
                    out += "null";
                    continue;
                }
                out += '[';
                for (size_t k = 0; k < ids.size(); ++k) { if (k) out += ','; out += std::to_string(ids[k]); }
                out += ']';
            } else {
                std::vector<int32_t> ids;
                for (const cj::Value& x : v[i].arr) ids.push_back(x.i32());
                put_json_string(out, tk.decode(ids, flag));
            }
        }
        out += "]\n";
        std::fwrite(out.data(), 1, out.size(), stdout);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tokenize: %s\n", e.what());
        return 1;
    }
    return 0;
}
