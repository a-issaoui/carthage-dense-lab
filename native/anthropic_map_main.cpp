// Host-only driver of native/anthropic_map.h for tests/test_server_messages.py (no CUDA), like build/chat_template.
//   build/anthropic_map   stdin: JSON array of cases; stdout: JSON array, one result per case (the module docstring of
//                         tests/test_server_messages.py fixes the protocol):
//     {"op": "render", "template": T, "body": B}  -> {"context": C, "text": S} | {"error": {"status", "type", "message"}}
//     {"op": "family", "template": T}             -> {"family": "hermes" | "xml" | "none"}
//     {"op": "parse", "family": F, "tools": [...], "tool_choice": "auto" | "none", "chunks": [str], "finish": "eos" | "length"}
//                                                 -> {"blocks": [...], "stop_reason", "rejected": [reason], "text_deltas": [str]}
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>

#include "anthropic_map.h"

namespace am = carthage::anthropic;

namespace {

std::string error(int status, const std::string& type, const std::string& message) {
    return "{\"error\": {\"status\": " + std::to_string(status) + ", \"type\": " + am::quote(type) + ", \"message\": " +
           am::quote(message) + "}}";
}

std::string render(const cj::Value& c) {
    const std::string& src = c["template"].s();
    try {
        const am::Mapped m = am::map_request(c["body"], am::family(src), false);
        const std::string ctx = m.context();
        const carthage::tmpl::Value v = carthage::tmpl::from_json(cj::parse(ctx));  // as the server's ctok_chat reads it
        return "{\"context\": " + ctx + ", \"text\": " + am::quote(carthage::tmpl::Template(src).render(*v.m)) + "}";
    } catch (const am::MapError& e) {
        return error(e.status, e.type, e.what());
    } catch (const std::invalid_argument& e) {  // TemplateError: the template refused this context
        return error(400, "invalid_request_error", e.what());
    }
}

std::string parse(const cj::Value& c) {
    am::Parser p(am::map_tools(c["tools"], nullptr), c["tool_choice"].s() != "none", c["family"].s() == "hermes");
    std::vector<am::Block> blocks;
    std::string deltas;
    auto take = [&](const std::vector<am::Event>& ev) {
        for (const am::Event& e : ev) {
            am::apply(blocks, e);
            if (e.kind == am::Event::TextDelta) deltas += (deltas.empty() ? "" : ", ") + am::quote(e.text);
        }
    };
    for (const cj::Value& s : c["chunks"].arr) take(p.feed(s.s()));
    take(p.finish(c["finish"].s() == "length" ? am::Finish::length : am::Finish::eos));
    std::string out = "{\"blocks\": [";
    for (size_t i = 0; i < blocks.size(); ++i) out += (i ? ", " : "") + blocks[i].json();
    return out + "], \"stop_reason\": " + am::quote(p.stop_reason()) + ", \"rejected\": [" +
           (p.rejected().empty() ? "" : am::quote(p.rejected())) + "], \"text_deltas\": [" + deltas + "]}";
}

}  // namespace

int main() {
    try {
        const std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
        const cj::Value v = cj::parse(in);
        std::string out = "[";
        for (size_t i = 0; i < v.arr.size(); ++i) {
            const cj::Value& c = v[i];
            const std::string& op = c["op"].s();
            if (i) out += ",\n";
            if (op == "render") out += render(c);
            else if (op == "family") out += "{\"family\": " + am::quote(am::family(c["template"].s())) + "}";
            else if (op == "parse") out += parse(c);
            else throw std::runtime_error("unknown op " + op);
        }
        out += "]\n";
        std::fwrite(out.data(), 1, out.size(), stdout);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "anthropic_map: %s\n", e.what());
        return 1;
    }
    return 0;
}
