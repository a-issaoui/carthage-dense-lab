// Host-only driver of native/anthropic_map.h for tests/test_server_messages.py (no CUDA), like build/chat_template.
//   build/anthropic_map   stdin: JSON array of cases; stdout: JSON array, one result per case (the module docstring of
//                         tests/test_server_messages.py fixes the protocol):
//     {"op": "render", "template": T, "body": B}  -> {"context": C, "text": S} | {"error": {"status", "type", "message"}}
//     {"op": "family", "template": T}             -> {"family": "hermes" | "xml" | "none"}
//     {"op": "parse", "family": F, "tools": [...], "tool_choice": "auto" | "none", "chunks": [str], "finish": "eos" | "length"}
//                                                 -> {"blocks": [...], "stop_reason", "rejected": [reason], "text_deltas": [str]}
//     {"op": "think", "open": bool, "chunks": [str], "cuts": [byte offset]}  (the thinking split, N5 G437 a; cuts,
//                                                 optional: feed the joined chunks cut at these byte offsets instead)
//                                                 -> {"thinking", "answer", "closed", "thinking_deltas": [str],
//                                                     "answer_deltas": [str], "invalid_deltas": n} (deltas that are
//                                                    not valid UTF-8 are counted, and printed with U+FFFD)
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
    am::Parser p(am::map_tools(c["tools"], nullptr), c["tool_choice"].s() != "none", c["family"].s());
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

std::string think(const cj::Value& c) {
    am::ThinkSplit t(c["open"].tf());
    std::string thinking, answer, deltas, answers;
    int invalid = 0;
    auto delta = [&](std::string& list, const std::string& d) {
        if (d.empty()) return;
        const std::string shown = carthage::text::lossy(d);
        invalid += shown != d;
        list += (list.empty() ? "" : ", ") + am::quote(shown);
    };
    auto take = [&](const am::ThinkSplit::Out& o) {
        thinking += o.thinking;
        answer += o.answer;
        delta(deltas, o.thinking);
        delta(answers, o.answer);
    };
    if (c.has("cuts")) {
        std::string all;
        for (const cj::Value& s : c["chunks"].arr) all += s.s();
        size_t at = 0;
        for (const cj::Value& k : c["cuts"].arr) {
            const size_t to = (size_t)k.i32();
            if (to < at || to > all.size()) throw std::runtime_error("think: cuts must ascend within the text");
            take(t.feed(all.substr(at, to - at)));
            at = to;
        }
        take(t.feed(all.substr(at)));
    } else {
        for (const cj::Value& s : c["chunks"].arr) take(t.feed(s.s()));
    }
    take(t.finish());
    return "{\"thinking\": " + am::quote(thinking) + ", \"answer\": " + am::quote(answer) + ", \"closed\": " +
           (t.closed() ? "true" : "false") + ", \"thinking_deltas\": [" + deltas + "], \"answer_deltas\": [" + answers +
           "], \"invalid_deltas\": " + std::to_string(invalid) + "}";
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
            else if (op == "think") out += think(c);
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
