// ROADMAP R1: host-only driver of native/chat_template.h for tests/test_chat_template_native.py (no CUDA).
//   build/chat_template   stdin: JSON array of {"template": str, "context": {...}}
//                         stdout: JSON array of {"text": str} or {"error": str}, one per input
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>

#include "chat_template.h"

int main() {
    try {
        const std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
        const cj::Value v = cj::parse(in);
        std::string out = "[";
        for (size_t i = 0; i < v.arr.size(); ++i) {
            if (i) out += ',';
            std::string r;
            try {
                const carthage::tmpl::Template t(v[i]["template"].s());
                const carthage::tmpl::Value ctx = carthage::tmpl::from_json(v[i]["context"]);
                if (ctx.kind != carthage::tmpl::Value::Map) throw carthage::tmpl::TemplateError("chat template: context must be an object");
                carthage::tmpl::json_str(r, t.render(*ctx.m), false);
                out += "{\"text\": " + r + "}";
            } catch (const std::invalid_argument& e) {  // TemplateError, or text that is not valid UTF-8
                carthage::tmpl::json_str(r, e.what(), false);
                out += "{\"error\": " + r + "}";
            }
        }
        out += "]\n";
        std::fwrite(out.data(), 1, out.size(), stdout);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chat_template: %s\n", e.what());
        return 1;
    }
    return 0;
}
