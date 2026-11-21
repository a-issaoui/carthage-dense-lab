// Host-only driver of native/anthropic_map.h for tests/test_server_messages.py (no CUDA), like build/chat_template.
//   build/anthropic_map   stdin: JSON array of cases; stdout: JSON array, one result per case (the module docstring of
//                         tests/test_server_messages.py fixes the protocol):
//     {"op": "render", "template": T, "body": B}  -> {"context": C, "text": S} | {"error": {"status", "type", "message"}}
//                                                 with "stagnation_note": "on" | "off" (N5 G707; optional "edit_tools",
//                                                 "readonly_tools": [name]) the result gains "stagnant": [[message
//                                                 index, block index, n]], the results that carry a note (off: none),
//                                                 "compared": the payload bytes the detector compared, and "steps":
//                                                 its id and result lookups; an option
//                                                 of another kind is that case's error, type "invalid_case"
//     {"op": "family", "template": T}             -> {"family": "hermes" | "xml" | "none"}
//     {"op": "parse", "family": F, "tools": [...], "tool_choice": "auto" | "none", "chunks": [str], "finish": "eos" | "length"}
//                                                 -> {"blocks": [...], "stop_reason", "rejected": [reason], "text_deltas": [str],
//                                                     "cut": the call the length limit cut | null,
//                                                     "terminal_cut": Parser::terminal_cut of the joined chunks,
//                                                     from its offset on | null (cut is this at "length")}
//     render, parse and reply take an optional "truncated_call": "note" | "end" | "raw" (am::Cut, default raw; end:
//     the reply mode after the bound, for render the same as note); render also returns "reordered", "cut_notes" and
//     "cut_run" (am::cut_run of the body); reply also returns "cut" as parse does
//     {"op": "think", "template": T, "mode": "open" | "maybe" | "off", "chunks": [str], "cuts": [byte offset]}
//                                                 (the thinking split, N5 G437 a; its tags are read from T; cuts,
//                                                 optional: feed the joined chunks cut at these byte offsets instead)
//                                                 -> {"thinking", "answer", "closed", "thinking_deltas": [str],
//                                                     "answer_deltas": [str], "invalid_deltas": n} (deltas that are
//                                                    not valid UTF-8 are counted, and printed with U+FFFD)
//     {"op": "reply", "template": T, "mode", "tools", "tool_choice", "chunks", "cuts", "finish", "drop_tail": bytes}
//                                                 (the server's whole reply path: the split, then the parser;
//                                                 drop_tail: the text loses its last bytes, a stream cut mid-character)
//                                                 -> {"blocks", "stop_reason", "rejected", "invalid_deltas",
//                                                     "events": [[kind, index, text]]}
#include <cstdio>
#include <iostream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include "anthropic_map.h"
#include "stagnation.h"

namespace am = carthage::anthropic;

namespace {

std::string error(int status, const std::string& type, const std::string& message) {
    return "{\"error\": {\"status\": " + std::to_string(status) + ", \"type\": " + am::quote(type) + ", \"message\": " +
           am::quote(message) + "}}";
}

// "truncated_call": "note" selects am::Cut::note (the server's --truncated-call note), "end" am::Cut::end (its reply
// mode once the bound is reached), absent or "raw": am::Cut::raw
am::Cut cut_of(const cj::Value& c) {
    if (!c.has("truncated_call")) return am::Cut::raw;
    const std::string& v = c["truncated_call"].s();
    if (v != "note" && v != "end" && v != "raw") throw std::runtime_error("truncated_call must be note, end or raw");
    return v == "note" ? am::Cut::note : v == "end" ? am::Cut::end : am::Cut::raw;
}

std::string render(const cj::Value& c) {
    const std::string& src = c["template"].s();
    // N5 G707: "stagnation_note" is the server's --stagnation-note, with its --edit-tools and --readonly-tools; an
    // option of the wrong kind is this case's error, the batch goes on
    if (c.has("stagnation_note") && (c["stagnation_note"].kind != cj::Value::Str ||
                                     (c["stagnation_note"].str != "on" && c["stagnation_note"].str != "off")))
        return error(400, "invalid_case", "stagnation_note must be \"on\" or \"off\"");
    // N5 G765: "stagnation_cycle" is the server's --stagnation-cycle
    if (c.has("stagnation_cycle") && (c["stagnation_cycle"].kind != cj::Value::Str ||
                                      (c["stagnation_cycle"].str != "on" && c["stagnation_cycle"].str != "off")))
        return error(400, "invalid_case", "stagnation_cycle must be \"on\" or \"off\"");
    for (const char* k : {"edit_tools", "readonly_tools"}) {
        bool ok = !c.has(k) || c[k].kind == cj::Value::Arr;
        if (ok && c.has(k))
            for (const cj::Value& n : c[k].arr) ok = ok && n.kind == cj::Value::Str;
        if (!ok) return error(400, "invalid_case", std::string(k) + " must be a list of strings");
    }
    try {
        // N5 G629: "tool_result_order": "client" maps the tool results as sent (the server's --tool-result-order)
        if (c.has("tool_result_order") && c["tool_result_order"].s() != "call" && c["tool_result_order"].s() != "client")
            throw std::runtime_error("tool_result_order must be call or client");
        const auto names = [&](const char* k, std::set<std::string> d) {
            if (!c.has(k)) return d;
            d.clear();
            for (const cj::Value& n : c[k].arr) d.insert(n.s());
            return d;
        };
        std::vector<am::Stagnant> found;
        size_t compared = 0, steps = 0;
        if (c.has("stagnation_note") && c["stagnation_note"].s() == "on")
            found = am::stagnant(c["body"], names("edit_tools", {"Edit", "MultiEdit", "NotebookEdit", "Write"}),
                                 names("readonly_tools", {"Read", "Glob", "Grep"}), &compared, &steps);
        std::vector<am::Cycle> cyc;
        if (c.has("stagnation_cycle") && c["stagnation_cycle"].s() == "on")
            cyc = am::cycles(c["body"], names("edit_tools", {"Edit", "MultiEdit", "NotebookEdit", "Write"}));
        const am::ResultNotes notes = am::stagnation_notes(found, cyc);
        const am::Mapped m = am::map_request(c["body"], am::format_of(src), false,
                                             !c.has("tool_result_order") || c["tool_result_order"].s() == "call",
                                             cut_of(c), &notes);
        std::string stagnant;
        for (const am::Stagnant& s : found)
            stagnant += (stagnant.empty() ? "[" : ", [") + std::to_string(s.msg) + ", " + std::to_string(s.block) + ", " +
                        std::to_string(s.n) + "]";
        std::string cycles;
        for (const am::Cycle& s : cyc)
            cycles += (cycles.empty() ? "[" : ", [") + std::to_string(s.msg) + ", " + std::to_string(s.block) + ", " +
                      std::to_string(s.k) + "]";
        const std::string ctx = m.context();
        const carthage::tmpl::Value v = carthage::tmpl::from_json(cj::parse(ctx));  // as the server's ctok_chat reads it
        return "{\"context\": " + ctx + ", \"text\": " + am::quote(carthage::tmpl::Template(src).render(*v.m)) +
               ", \"reordered\": " + std::to_string(m.reordered) + ", \"cut_notes\": " + std::to_string(m.cut_notes) +
               ", \"cut_run\": " + std::to_string(am::cut_run(c["body"])) +
               (c.has("stagnation_note")
                    ? ", \"stagnant\": [" + stagnant + "], \"compared\": " + std::to_string(compared) +
                          ", \"steps\": " + std::to_string(steps)
                    : "") +
               (c.has("stagnation_cycle") ? ", \"cycles\": [" + cycles + "]" : "") + "}";
    } catch (const am::MapError& e) {
        return error(e.status, e.type, e.what());
    } catch (const std::invalid_argument& e) {  // TemplateError: the template refused this context
        return error(400, "invalid_request_error", e.what());
    }
}

std::string parse(const cj::Value& c) {
    am::Parser p(am::map_tools(c["tools"], nullptr), c["tool_choice"].s() != "none", c["family"].s(), am::Dups::keep,
                 cut_of(c));
    std::vector<am::Block> blocks;
    std::string deltas;
    auto take = [&](const std::vector<am::Event>& ev) {
        for (const am::Event& e : ev) {
            am::apply(blocks, e);
            if (e.kind == am::Event::TextDelta) deltas += (deltas.empty() ? "" : ", ") + am::quote(e.text);
        }
    };
    std::string all;  // the reply's bytes, for the invariant cut == terminal_cut (checked by the tests' seam())
    for (const cj::Value& s : c["chunks"].arr) all += s.s();
    const size_t tc = p.terminal_cut(all);
    for (const cj::Value& s : c["chunks"].arr) take(p.feed(s.s()));
    take(p.finish(c["finish"].s() == "length" ? am::Finish::length : am::Finish::eos));
    std::string out = "{\"blocks\": [";
    for (size_t i = 0; i < blocks.size(); ++i) out += (i ? ", " : "") + blocks[i].json();
    return out + "], \"stop_reason\": " + am::quote(p.stop_reason()) + ", \"rejected\": [" +
           (p.rejected().empty() ? "" : am::quote(p.rejected())) + "], \"text_deltas\": [" + deltas + "], \"cut\": " +
           (p.cut() ? am::quote(p.cut_text()) : "null") + ", \"terminal_cut\": " +
           (tc == std::string::npos ? "null" : am::quote(all.substr(tc))) + "}";
}

am::Think mode_of(const cj::Value& c) {
    const std::string& m = c["mode"].s();
    if (m != "open" && m != "maybe" && m != "off") throw std::runtime_error("mode must be open, maybe or off");
    return m == "open" ? am::Think::open : m == "maybe" ? am::Think::maybe : am::Think::off;
}

// the case's text to fn, chunk by chunk, or cut at its byte offsets
template <class F>
void feed_all(const cj::Value& c, F fn) {
    if (!c.has("cuts") && !c.has("drop_tail")) {
        for (const cj::Value& s : c["chunks"].arr) fn(s.s());
        return;
    }
    std::string all;
    for (const cj::Value& s : c["chunks"].arr) all += s.s();
    if (c.has("drop_tail")) all.resize(all.size() - std::min(all.size(), (size_t)c["drop_tail"].i32()));
    size_t at = 0;
    if (c.has("cuts"))
        for (const cj::Value& k : c["cuts"].arr) {
            const size_t to = (size_t)k.i32();
            if (to < at || to > all.size()) throw std::runtime_error("cuts must ascend within the text");
            fn(all.substr(at, to - at));
            at = to;
        }
    fn(all.substr(at));
}

std::string think(const cj::Value& c) {
    am::ThinkSplit t(am::format_of(c["template"].s()), mode_of(c));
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
    feed_all(c, [&](const std::string& s) { take(t.feed(s)); });
    take(t.finish());
    return "{\"thinking\": " + am::quote(thinking) + ", \"answer\": " + am::quote(answer) + ", \"closed\": " +
           (t.closed() ? "true" : "false") + ", \"thinking_deltas\": [" + deltas + "], \"answer_deltas\": [" + answers +
           "], \"invalid_deltas\": " + std::to_string(invalid) + "}";
}

std::string reply(const cj::Value& c) {
    am::Reply r(am::map_tools(c["tools"], nullptr), c["tool_choice"].s() != "none", am::format_of(c["template"].s()), mode_of(c),
               am::Dups::keep, cut_of(c));
    static const char* const kinds[] = {"start", "delta", "stop", "tool", "think_start", "think_delta", "think_stop"};
    std::vector<am::Block> blocks;
    std::string events;
    int invalid = 0;
    auto take = [&](const std::vector<am::Event>& ev) {
        for (const am::Event& e : ev) {
            am::apply(blocks, e);
            invalid += carthage::text::lossy(e.text) != e.text;
            events += (events.empty() ? "[" : ", [") + am::quote(kinds[e.kind]) + ", " + std::to_string(e.index) + ", " +
                      am::quote(carthage::text::lossy(e.text)) + "]";
        }
    };
    feed_all(c, [&](const std::string& s) { take(r.feed(s)); });
    take(r.finish(c["finish"].s() == "length" ? am::Finish::length : am::Finish::eos));
    std::string out = "{\"blocks\": [";
    for (size_t i = 0; i < blocks.size(); ++i) {
        invalid += carthage::text::lossy(blocks[i].text) != blocks[i].text;
        out += (i ? ", " : "") + (invalid ? std::string("{}") : blocks[i].json());
    }
    return out + "], \"stop_reason\": " + am::quote(r.stop_reason()) + ", \"rejected\": [" +
           (r.rejected().empty() ? "" : am::quote(r.rejected())) + "], \"invalid_deltas\": " + std::to_string(invalid) +
           ", \"events\": [" + events + "], \"cut\": " + (r.cut() ? am::quote(carthage::text::lossy(r.cut_text())) : "null") +
           "}";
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
            else if (op == "reply") out += reply(c);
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
