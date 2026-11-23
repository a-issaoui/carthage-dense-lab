// Carthage as a Claude Code backend: the pure parts of the native Anthropic POST /v1/messages endpoint
// (research/n5/results/claude_backend/design.md 3.2-3.4), host-testable like chat_template.h: build/anthropic_map drives
// them for tests/test_server_messages.py, native/server_main.cpp serves them.
//   map_request  an Anthropic Messages body -> the chat-template context (OpenAI-style messages + function tools, which
//                the model's own template renders) and the generation options; anything outside the mapping is refused
//                (MapError: a 400 naming the field), never dropped
//   family       the tool-call format of a chat template, from its text (never the model name): hermes / xml / none
//   Format       everything the output side needs from the template text, read once (format_of): the tool-call tag
//                and the line that follows it, the thinking tags, whether the template reads enable_thinking; and
//                the thinking mode of one request, from the end of its rendered prompt
//   ThinkSplit   reasoning apart from the answer, on any chunking; Reply composes it with the Parser (a template
//                without thinking runs the Parser alone, event for event)
//   Parser       the strict, fail-closed Hermes output parser over the detokenized stream: text streams as it comes
//                (a suffix that could start a call is held back), everything from the first call on is buffered and
//                becomes tool_use blocks when the turn ends; anything invalid goes out as its raw text with a reason
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "chat_template.h"
#include "json.h"
#include "textstream.h"

namespace carthage::anthropic {

using tmpl::Value;

struct MapError : std::invalid_argument {  // a refused request: HTTP status + Anthropic error type
    int status;
    std::string type;
    explicit MapError(const std::string& m, int s = 400, std::string t = "invalid_request_error")
        : std::invalid_argument(m), status(s), type(std::move(t)) {}
};
[[noreturn]] inline void refuse(const std::string& m) { throw MapError(m); }

// json.dumps(v, ensure_ascii=False) in key order; tight: separators=(",", ":")
inline std::string dump(const Value& v, bool tight = false) {
    std::string o;
    tmpl::json_dump(o, v, false, -1, false, 0, tight);
    return o;
}
inline std::string quote(const std::string& s) {
    std::string o;
    tmpl::json_str(o, s, false);
    return o;
}

inline std::string random_hex(int n) {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    static const char* hex = "0123456789abcdef";
    std::string s;
    for (int i = 0; i < n; ++i) s += hex[rng() & 15];
    return s;
}

// ---------------------------------------------------------------- the reply format, read from the template's text

// The tags a chat template can write around a reply's parts: the one copy the parser, the thinking split and the
// format detection share. A template uses a tag when its text holds it (never the model's name).
inline const std::string CALL_OPEN = "<tool_call>", CALL_CLOSE = "</tool_call>", FN_OPEN = "<function=", PARAM_OPEN = "<parameter=",
                         THINK_OPEN = "<think>", THINK_CLOSE = "</think>";
inline const char* const SIGNATURE = "carthage";  // a thinking block's signature: constant, never checked on the way back

// The tool-call format of a chat template, from its text (design 3.3): "xml" (Qwen3-Coder: <function=NAME> with one
// <parameter=KEY> element per argument, inside <tool_call> tags), "hermes" (a JSON object in <tool_call> tags: Qwen2.5,
// Qwen3), "none" (the template renders no tools: tools are refused)
inline std::string family(const std::string& src) {
    if (src.find(PARAM_OPEN) != std::string::npos) return "xml";
    if (src.find(CALL_OPEN) != std::string::npos) return "hermes";
    return "none";
}

// Where a reply starts relative to the thinking block (N5 G437): off = no block (the template declares none, or the
// prompt closed it: enable_thinking false); open = the prompt ends inside it (KAT-Coder-V2.5); maybe = the model
// opens it itself, or does not (Qwen3: the prompt ends at the assistant header)
enum class Think { off, open, maybe };

struct Format {
    std::string family = "none";
    std::string think_open, think_close;  // "": the template declares no thinking block
    std::string call_open, call_line;     // a call the model writes: the tag, then (after whitespace) how its body starts
    std::string call_close;               // and the tag that ends it
    bool enable_kwarg = false;            // the template reads enable_thinking
    bool thinking() const { return !think_close.empty(); }
    Think mode(const std::string& prompt) const {  // from the rendered prompt's end, never assumed per model
        if (!thinking()) return Think::off;
        const size_t e = prompt.find_last_not_of(" \t\r\n");
        const auto ends = [&](const std::string& t) {
            return e != std::string::npos && e + 1 >= t.size() && prompt.compare(e + 1 - t.size(), t.size(), t) == 0;
        };
        return ends(think_open) ? Think::open : ends(think_close) ? Think::off : Think::maybe;
    }
};
inline Format format_of(const std::string& text) {
    std::string src;  // without its {# comments #}: a tag a comment mentions is not one the template writes
    for (size_t at = 0; at < text.size();) {
        const size_t a = text.find("{#", at), b = a == std::string::npos ? a : text.find("#}", a + 2);
        src.append(text, at, std::min(a, text.size()) - at);
        at = b == std::string::npos ? text.size() : b + 2;
    }
    Format f;
    f.family = family(src);
    if (f.family != "none") {
        f.call_open = CALL_OPEN;
        f.call_close = CALL_CLOSE;
        f.call_line = f.family == "xml" ? FN_OPEN : "{";
    }
    if (src.find(THINK_OPEN) != std::string::npos && src.find(THINK_CLOSE) != std::string::npos) {
        f.think_open = THINK_OPEN;
        f.think_close = THINK_CLOSE;
        f.enable_kwarg = src.find("enable_thinking") != std::string::npos;
    }
    return f;
}

// ---------------------------------------------------------------- the request mapping (design 3.2)

struct Tool {  // a callable tool: rendered (not defer_loading), so the model was told about it
    std::string name;
    cj::Value schema;  // its input_schema
};

// Truncated tool-call recovery (--truncated-call, research/n5/plans/2026-11-20_truncated_call_recovery.md): what a
// reply's parser does with a tool call the reply's length limit cut (finish length inside an open call or a partial
// call opener: max_tokens, or the N5 G640 stop).
//   raw   the unfinished call is served as its raw text and no prompt gets a note: the server before the rule, kept
//         as the explicit flag value for reference runs (the pure default, so the parser tables are unchanged).
//   note  the unfinished call is never served, as a call or as text. Alone, the reply is the text before it and one
//         mark (stop_reason max_tokens). After complete calls, those calls are served (stop_reason tool_use) and the
//         text block before them ends with the mark of that shape. The request that returns the reply gets the note
//         of the shape (CUT_NOTE, CUT_NOTE_AFTER) after the user message that follows it.
//   end   the bound was reached (the server: cut_run of the request >= --truncated-call-notes): no call of the reply
//         is served, the reply is its text and CUT_END, stop_reason end_turn. It carries no mark, so it resets the run.
enum class Cut { raw, note, end };

// The mark that ends the text of a cut reply: constant text around the cut call's byte count and the FNV-1a 32 of its
// bytes (cut_ref), so the same cut reply maps to the same message on every request (the warm and the prefix reuse
// hold, a rerun gives the same prompt) and two different cut calls are two different messages (the N5 G532 repeat
// check compares assistant messages). No secret: a reply that copies a mark costs one spurious note (the plan's limit).
inline const std::string CUT_HEAD = "[carthage: the tool call was cut off after ",
                         CUT_HEAD_AFTER = "[carthage: one more tool call, after the calls of this reply, was cut off after ",
                         CUT_MID = " bytes, before it was complete, and was not run; ref ";
inline std::string cut_ref(const std::string& raw) {
    unsigned long h = 2166136261UL;
    for (const unsigned char ch : raw) h = ((h ^ ch) * 16777619UL) & 0xffffffffUL;
    std::string ref(8, '0');
    for (size_t k = 8; k-- > 0; h >>= 4) ref[k] = "0123456789abcdef"[h & 15];
    return ref;
}
// after: the reply's complete calls are served with it (they ran; only the cut one did not)
inline std::string cut_mark(const std::string& raw, bool after = false) {
    return (after ? CUT_HEAD_AFTER : CUT_HEAD) + std::to_string(raw.size()) + CUT_MID + cut_ref(raw) + "]";
}
// whether text ends with a mark, exactly as cut_mark writes one: 0 no, 1 the mark of a call cut alone, 2 the mark of
// a call cut after complete calls
inline int cut_marked(const std::string& text) {
    for (int kind = 1; kind <= 2; ++kind) {
        const std::string& head = kind == 1 ? CUT_HEAD : CUT_HEAD_AFTER;
        const size_t at = text.rfind(head);
        if (at == std::string::npos) continue;
        size_t i = at + head.size();
        const size_t digits = i;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') ++i;
        if (i == digits || text.compare(i, CUT_MID.size(), CUT_MID) != 0) continue;
        i += CUT_MID.size();
        const size_t hex = i;
        while (i < text.size() && ((text[i] >= '0' && text[i] <= '9') || (text[i] >= 'a' && text[i] <= 'f'))) ++i;
        if (i - hex == 8 && i + 1 == text.size() && text[i] == ']') return kind;
    }
    return 0;
}
// The notes the model reads after a cut reply. They name no tool: the tools are the client's.
inline const char* const CUT_NOTE =
    "<system-reminder>Your previous tool call was cut off before it was complete, because the reply reached its length "
    "limit. It was not executed: nothing ran and nothing changed. Send the call again, shorter. Put long code or long "
    "text in a file with the file-writing tool, then run or use that file.</system-reminder>";
inline const char* const CUT_NOTE_AFTER =
    "<system-reminder>The last tool call of your previous reply was cut off before it was complete, because the reply "
    "reached its length limit. Only that unfinished call was not executed. The calls before it in that reply ran: their "
    "results are above, do not run them again. Send the unfinished call again, shorter. Put long code or long text in "
    "a file with the file-writing tool, then run or use that file.</system-reminder>";
// The text that ends a reply under Cut::end (one sentence, no mark)
inline const char* const CUT_END =
    "The tool call could not be completed: the reply reached its length limit inside the call again, so no tool call of "
    "this reply was run and the turn ends here.";
// whether an assistant message's content (a string or its blocks, as map_request accepted it) is a cut reply as this
// server served it: its text blocks together end with a mark, and the mark's shape is the message's (1: no tool_use
// block; 2: at least one). 0 otherwise. Only assistant messages are asked: a user message or a tool result that
// holds a mark or a <tool_call> tag is text.
inline int cut_reply(const cj::Value& content) {
    if (content.kind == cj::Value::Str) return cut_marked(content.str) == 1 ? 1 : 0;
    if (content.kind != cj::Value::Arr) return 0;
    std::string text;
    bool called = false;
    for (const cj::Value& blk : content.arr) {
        called = called || blk["type"].str == "tool_use";
        if (blk["type"].str == "text") text += blk["text"].str;
    }
    const int kind = cut_marked(text);
    return kind == (called ? 2 : 1) ? kind : 0;
}
// The bound's count: the cut replies in a row at the tail of the request's own history, walking back over the
// assistant messages until one that is no cut reply (a reply with complete calls and no cut, a text reply, the
// CUT_END reply). A reply of complete calls and a cut one counts. Messages of other roles are passed over. Nothing
// is kept between requests. b is a body map_request accepted.
inline int cut_run(const cj::Value& b) {
    int n = 0;
    const cj::Value& ms = b["messages"];
    for (size_t i = ms.arr.size(); i-- > 0;) {
        const cj::Value& x = ms.arr[i];
        if (x["role"].str != "assistant") continue;
        if (!cut_reply(x["content"])) break;
        ++n;
    }
    return n;
}

struct Mapped {
    std::string model;
    long long max_tokens = -1;  // -1: absent (count_tokens takes none)
    bool stream = false;
    bool calls = true;  // false: tool_choice none (tools are still rendered; a call is rejected, design 3.4)
    double temperature = NAN, top_p = NAN;  // NAN: absent
    std::vector<std::string> stops;
    tmpl::List messages, tools;  // the template context's messages and function tools
    std::vector<Tool> callable;
    long long top_k = 0;  // 0: absent or off
    std::vector<std::string> ignored;  // N5 G411: the body's unknown keys, as paths (no effect; counted by the server)
    int thinking = -1;  // the body's `thinking` on a template that reads enable_thinking: 0 disabled, 1 enabled, -1 unsaid
    bool edited = false;  // N5 G695: the history holds a successful call of an edit tool (set by the server, am::edited)
    int result_run = 0;  // N5 G771: am::repeat_run of the history under --repeat-turn-results same, else 0 (set by the server)
    int reordered = 0;  // N5 G629: user messages whose tool results were put in call order (result_order)
    int cut_notes = 0;  // --truncated-call note: the notes this mapping wrote (one per answered cut reply)
    Cut cut = Cut::raw;  // --truncated-call: this request's reply mode (set by the server: the flag and its bound)
    // --end-gate on (native/end_gate.h; set by the server, a function of the history): the blocks this request may
    // feed, without the call opening ("" none), and their picks (the metric's label). gate_prefix: the request after a
    // spare, whose answer starts with gate_repeat; otherwise gate_repeat arms the spare of an answer the guard would end
    std::string gate_stop, gate_repeat;
    const char* gate_stop_pick = "";
    const char* gate_repeat_pick = "";
    bool gate_prefix = false;
    int gate_open_rows = 0;  // the turn's rows open or stale and not named by a block (the open-at-end counter)

    std::string messages_json() const {  // the messages array's members (the server's chat context form)
        std::string o;
        for (size_t i = 0; i < messages.size(); ++i) o += (i ? ", " : "") + dump(messages[i]);
        return o;
    }
    std::string tools_json() const {  // the template kwarg `"tools": [...]`, "" without tools
        return tools.empty() ? "" : "\"tools\": " + dump(Value::list(tools));
    }
    std::string kwargs_json() const {  // every template kwarg of this request: the tools and enable_thinking
        std::string k = tools_json();
        if (thinking >= 0) k += std::string(k.empty() ? "" : ", ") + "\"enable_thinking\": " + (thinking ? "true" : "false");
        return k;
    }
    std::string context() const {
        const std::string t = kwargs_json();
        return "{\"messages\": [" + messages_json() + "], \"add_generation_prompt\": true" + (t.empty() ? "" : ", " + t) + "}";
    }
};

inline const char* const BILLING = "x-anthropic-billing-header:";  // changes per CLI version: dropped (it breaks reuse)

inline void only_keys(const cj::Value& o, std::initializer_list<const char*> keys, const std::string& at) {
    for (const auto& k : o.keys)
        if (std::find_if(keys.begin(), keys.end(), [&](const char* x) { return k == x; }) == keys.end())
            refuse(at + k + ": Extra inputs are not permitted");
}

// N5 G411: an open list (the gateway protocol: clients add body fields and broke strict gateways twice): a key not in
// keys is recorded in *ignored (at + key) and has no effect; a key in refused changes the meaning and is refused
inline void open_keys(const cj::Value& o, std::initializer_list<const char*> keys, const std::string& at,
                      std::vector<std::string>* ignored, std::initializer_list<const char*> refused = {}) {
    for (const auto& k : o.keys) {
        if (std::find_if(keys.begin(), keys.end(), [&](const char* x) { return k == x; }) != keys.end()) continue;
        if (std::find_if(refused.begin(), refused.end(), [&](const char* x) { return k == x; }) != refused.end())
            refuse(at + k + ": not served here (it changes what the request means)");
        if (ignored) ignored->push_back(at + k);
    }
}

inline std::string str_field(const cj::Value& o, const char* k, const std::string& at) {
    if (!o.has(k)) refuse(at + k + ": Field required");
    if (o[k].kind != cj::Value::Str) refuse(at + k + ": Input should be a valid string");
    return o[k].str;
}

// a content block's type, after the checks every block shares
inline std::string block_type(const cj::Value& b, const std::string& at) {
    if (b.kind != cj::Value::Obj) refuse(at.substr(0, at.size() - 1) + ": Input should be a valid dictionary");
    const std::string t = str_field(b, "type", at);
    if ((t == "image" || t == "document") && (!b.has("source") || b["source"].kind != cj::Value::Obj))
        refuse(at + "source: Field required");
    if (b.has("cache_control") && b["cache_control"].kind != cj::Value::Obj)  // ignored for semantics (reuse is automatic)
        refuse(at + "cache_control: Input should be a valid dictionary");
    return t;
}
[[noreturn]] inline void bad_block(const std::string& t, const std::string& at, const std::string& where) {
    refuse(at + "type: '" + t + "' blocks are not supported " + where);
}

// N5 G406: an image or a document (Claude Code's Read of one) is one line of text in its place: the model reads text
// only, and a refusal would end the session (the block stays in the history); its own line, so it never fuses with the
// text around it
inline const char* omitted(const std::string& t) {
    return t == "image" ? "\n[image omitted: this model reads text only]\n"
         : t == "document" ? "\n[document omitted: this model reads text only]\n" : nullptr;
}

inline std::string text_block(const cj::Value& b, const std::string& at) {
    only_keys(b, {"type", "text", "cache_control"}, at);
    return str_field(b, "text", at);
}

// a str, or a list of text blocks joined with sep (the top-level system: "\n"; inside a message: "", the OpenAI
// content-part rule); billing: drop the billing line (top-level system only)
inline std::string text_of(const cj::Value& c, const char* sep, const std::string& at, bool billing = false) {
    if (c.kind == cj::Value::Str) return billing && c.str.rfind(BILLING, 0) == 0 ? "" : c.str;
    if (c.kind != cj::Value::Arr) refuse(at.substr(0, at.size() - 1) + ": Input should be a valid string or list");
    std::string o;
    bool first = true;
    for (size_t i = 0; i < c.arr.size(); ++i) {
        const std::string bat = at + std::to_string(i) + ".";
        const std::string t = block_type(c.arr[i], bat);
        if (t != "text" && !omitted(t)) bad_block(t, bat, "here (text only)");
        const std::string s = omitted(t) ? omitted(t) : text_block(c.arr[i], bat);
        if (billing && s.rfind(BILLING, 0) == 0) continue;
        o += (first ? "" : sep) + s;
        first = false;
    }
    return o;
}

inline Value msg(const std::string& role, const std::string& content) {
    return Value::dict({{"role", Value::str(role)}, {"content", Value::str(content)}});
}

// Anthropic tools -> the rendered function tools and the callable list; defer_loading tools are neither
inline std::vector<Tool> map_tools(const cj::Value& ts, tmpl::List* rendered, std::vector<std::string>* ignored = nullptr) {
    if (ts.kind != cj::Value::Arr) refuse("tools: Input should be a valid list");
    std::vector<Tool> out;
    for (size_t i = 0; i < ts.arr.size(); ++i) {
        const cj::Value& t = ts.arr[i];
        const std::string at = "tools." + std::to_string(i) + ".";
        if (t.kind != cj::Value::Obj) refuse(at.substr(0, at.size() - 1) + ": Input should be a valid dictionary");
        open_keys(t, {"name", "description", "input_schema", "defer_loading", "cache_control", "type"}, at, ignored);
        if (t.has("type") && (t["type"].kind != cj::Value::Str || t["type"].str != "custom"))
            refuse(at + "type: only custom (client) tools are served");
        const std::string name = str_field(t, "name", at);
        if (name.empty()) refuse(at + "name: must not be empty");
        if (t.has("description")) str_field(t, "description", at);
        if (!t.has("input_schema")) refuse(at + "input_schema: Field required");
        if (t["input_schema"].kind != cj::Value::Obj) refuse(at + "input_schema: Input should be a valid dictionary");
        if (t.has("defer_loading") && t["defer_loading"].kind != cj::Value::Bool) refuse(at + "defer_loading: Input should be a valid boolean");
        for (size_t k = 0; k < i; ++k)
            if (ts.arr[k].has("name") && ts.arr[k]["name"].kind == cj::Value::Str && ts.arr[k]["name"].str == name)
                refuse(at + "name: tool '" + name + "' is listed twice");
        if (t.has("defer_loading") && t["defer_loading"].b) continue;  // never rendered, so never callable
        tmpl::Dict f = {{"name", Value::str(name)}};
        if (t.has("description")) f.emplace_back("description", Value::str(t["description"].str));
        f.emplace_back("parameters", tmpl::from_json(t["input_schema"]));
        if (rendered) rendered->push_back(Value::dict({{"type", Value::str("function")}, {"function", Value::dict(std::move(f))}}));
        out.push_back({name, t["input_schema"]});
    }
    return out;
}

// An assistant message's content blocks -> the template message: text + tool_use -> content + tool_calls; thinking ->
// reasoning_content where the template declares a thinking block (reasoning: N5 G437 b), else dropped;
// redacted_thinking always skipped. The request mapping and the warm of a reply (reply_message_json) share it, so a
// warmed turn renders as the next request's will.
inline Value assistant_message(const cj::Value& c, const std::string& cat, bool reasoning) {
    std::string text, thought;
    tmpl::List calls;
    for (size_t k = 0; k < c.arr.size(); ++k) {
        const cj::Value& blk = c.arr[k];
        const std::string bat = cat + std::to_string(k) + ".";
        const std::string t = block_type(blk, bat);
        if (t == "text") {
            text += text_block(blk, bat);
        } else if (t == "tool_use") {
            only_keys(blk, {"type", "id", "name", "input", "cache_control"}, bat);
            str_field(blk, "id", bat);
            const std::string name = str_field(blk, "name", bat);
            if (!blk.has("input") || blk["input"].kind != cj::Value::Obj) refuse(bat + "input: Input should be a valid dictionary");
            calls.push_back(Value::dict({{"type", Value::str("function")},
                                         {"function", Value::dict({{"name", Value::str(name)},
                                                                   {"arguments", tmpl::from_json(blk["input"])}})}}));
        } else if (t == "thinking") {
            only_keys(blk, {"type", "thinking", "signature", "cache_control"}, bat);
            if (reasoning) thought += (thought.empty() ? "" : "\n") + str_field(blk, "thinking", bat);
        } else if (t == "redacted_thinking") {
            only_keys(blk, {"type", "data", "cache_control"}, bat);
        } else {
            bad_block(t, bat, "in an assistant message");
        }
    }
    Value a = msg("assistant", text);
    if (!thought.empty()) a.m->emplace_back("reasoning_content", Value::str(thought));
    if (!calls.empty()) a.m->emplace_back("tool_calls", Value::list(std::move(calls)));
    return a;
}

// A Messages body -> the template context and the options (design 3.2). fmt: this model's reply format (tools are
// rendered for the hermes and xml families; `thinking` sets enable_thinking where the template reads it, G302); count:
// count_tokens (max_tokens optional). Throws MapError (or tmpl::TemplateError for an
// integer outside 64 bits).
// N5 G629 (--tool-result-order call): the order in which user message ms[i]'s content blocks are mapped, as indices
// into its content. A client that runs the calls of one assistant message concurrently returns their tool_result
// blocks in completion order, which varies between runs of the same conversation; the prompt then differs and so does
// a greedy reply. The canonical order is the order of the calls. The rule, all or nothing per message:
//   - the calls are the tool_use blocks of the nearest earlier assistant message, with only system messages between;
//   - the message is reordered only if it holds at least two tool_result blocks, every one carries a string
//     tool_use_id, no two carry the same id, the calls' ids are pairwise distinct and every result's id is one of them
//     (a subset of the calls is enough);
//   - then the positions the tool_result blocks occupy receive those blocks sorted by their call's position; every
//     other block (text) keeps its own index, so the text runs before, between and after the results are unchanged.
// Anything else (an unmatched or repeated id, one result, no assistant message before it) is the identity: the
// client's order. Never throws on a malformed body (map_request refuses those by name afterwards); *moved is set when
// the order returned is not the identity.
// result_calls is the id rule alone, for any number of results (N5 G707: native/stagnation.h pairs each result with
// its call through it): per tool_result of ms[i], in block order, (the call's position among the assistant message's
// tool_use blocks, the result's block index), and *asst the index of that assistant message; empty when the rule does
// not hold. One id lookup per call and per result (a hash of the call ids), whatever their number; *steps, if given,
// counts them (tests: the seam's "steps").
inline std::vector<std::pair<size_t, size_t>> result_calls(const cj::Value& ms, size_t i, size_t* asst,
                                                           size_t* steps = nullptr) {
    if (!ms.arr[i].has("content") || ms.arr[i]["content"].kind != cj::Value::Arr) return {};
    const cj::Value& c = ms.arr[i]["content"];
    const auto str_at = [](const cj::Value& v, const char* k) -> const std::string* {
        return v.has(k) && v[k].kind == cj::Value::Str ? &v[k].str : nullptr;
    };
    const auto is = [&](const cj::Value& v, const char* k, const char* want) {
        const std::string* s = str_at(v, k);
        return s && *s == want;
    };
    size_t a = i;  // the assistant message whose calls these answer is ms[a - 1]
    while (a > 0 && is(ms.arr[a - 1], "role", "system")) --a;
    if (a == 0 || !is(ms.arr[a - 1], "role", "assistant")) return {};
    const cj::Value& x = ms.arr[a - 1];
    if (!x.has("content") || x["content"].kind != cj::Value::Arr) return {};
    std::unordered_map<std::string_view, size_t> calls;  // tool_use id -> its position in call order
    for (const cj::Value& blk : x["content"].arr) {
        if (!is(blk, "type", "tool_use")) continue;
        const std::string* id = str_at(blk, "id");
        if (!id) return {};
        if (steps) ++*steps;
        if (!calls.emplace(*id, calls.size()).second) return {};
    }
    std::vector<char> answered(calls.size(), 0);
    std::vector<std::pair<size_t, size_t>> by_call;
    for (size_t k = 0; k < c.arr.size(); ++k) {
        if (!is(c.arr[k], "type", "tool_result")) continue;
        const std::string* id = str_at(c.arr[k], "tool_use_id");
        if (!id) return {};
        if (steps) ++*steps;
        const auto at = calls.find(*id);
        if (at == calls.end() || answered[at->second]) return {};
        answered[at->second] = 1;
        by_call.emplace_back(at->second, k);
    }
    *asst = a - 1;
    return by_call;
}

inline std::vector<size_t> result_order(const cj::Value& ms, size_t i, bool call_order, bool* moved) {
    const cj::Value& c = ms.arr[i]["content"];
    std::vector<size_t> ord(c.arr.size());
    for (size_t k = 0; k < ord.size(); ++k) ord[k] = k;
    *moved = false;
    if (!call_order) return ord;
    size_t asst = 0;
    std::vector<std::pair<size_t, size_t>> by_call = result_calls(ms, i, &asst);
    if (by_call.size() < 2) return ord;
    std::vector<size_t> slots;  // the positions of the tool_result blocks, ascending
    for (const auto& p : by_call) slots.push_back(p.second);
    std::sort(by_call.begin(), by_call.end());  // the positions are distinct: no tie to break
    for (size_t n = 0; n < slots.size(); ++n) {
        ord[slots[n]] = by_call[n].second;
        *moved = *moved || by_call[n].second != slots[n];
    }
    return ord;
}

// N5 G707: text the server appends to tool results when it renders the prompt, by (message index, block index) as the
// client sent them (native/stagnation.h builds it; the client's history is never changed). On a user text block (G802:
// --ledger server's list in the request; a string content is block 0) the text is appended as it is, no separator.
using ResultNotes = std::map<std::pair<size_t, size_t>, std::string>;

// call_order: N5 G629, the tool results of one user message in the order of their calls (result_order); false: as sent
// cut: other than Cut::raw, the note of a cut reply (cut_reply: CUT_NOTE or CUT_NOTE_AFTER) is written at the end of
// the user message that follows it, after all its tool results: as the last line of that message's closing text, or
// as one user message when it ends with a tool result. On every request that holds that reply, so the prompt of a
// history is the same on every later turn (raw: none)
// notes: N5 G707, each rendered as a final text block of its tool result would be (N5 G416: on its own line)
inline Mapped map_request(const cj::Value& b, const Format& fmt, bool count, bool call_order = true,
                          Cut cut = Cut::raw, const ResultNotes* notes = nullptr) {
    const std::string& family = fmt.family;
    if (b.kind != cj::Value::Obj) refuse("the request body must be a JSON object");
    // used, then the Claude Code fields accepted and ignored by name (no effect on a non-thinking model)
    Mapped m;
    open_keys(b, {"model", "messages", "max_tokens", "system", "tools", "tool_choice", "stream", "stop_sequences",
                  "temperature", "top_p", "top_k", "metadata", "thinking", "context_management", "output_config"}, "",
              &m.ignored, {"mcp_servers", "container"});
    m.model = str_field(b, "model", "");
    if (fmt.enable_kwarg && b.has("thinking") && b["thinking"].kind == cj::Value::Obj && b["thinking"].has("type") &&
        b["thinking"]["type"].kind == cj::Value::Str) {  // any other shape: no effect, as before
        const std::string& t = b["thinking"]["type"].str;
        m.thinking = t == "disabled" ? 0 : t == "enabled" || t == "adaptive" ? 1 : -1;
    }
    if (b.has("max_tokens")) {
        const cj::Value& v = b["max_tokens"];
        if (v.kind != cj::Value::Num || !v.is_int || !v.int_exact || v.ival < 1)
            refuse("max_tokens: Input should be an integer greater than or equal to 1");
        m.max_tokens = v.ival;
    } else if (!count) {
        refuse("max_tokens: Field required");
    }
    if (b.has("stream")) {
        if (b["stream"].kind != cj::Value::Bool) refuse("stream: Input should be a valid boolean");
        m.stream = b["stream"].b;
    }
    if (b.has("top_k")) {
        const cj::Value& v = b["top_k"];
        if (v.kind != cj::Value::Num || !v.is_int || !v.int_exact || v.ival < 0)
            refuse("top_k: Input should be an integer greater than or equal to 0");
        m.top_k = v.ival;
    }
    for (const char* k : {"temperature", "top_p"}) {
        if (!b.has(k)) continue;
        const cj::Value& v = b[k];
        if (v.kind != cj::Value::Num || !std::isfinite(v.num)) refuse(std::string(k) + ": Input should be a valid number");
        (std::string(k) == "temperature" ? m.temperature : m.top_p) = v.num;
    }
    // (0, 0.001) is refused as on the OpenAI routes (server_main.cpp parse_request, serving/app.py _temperature: a
    // near-zero temperature overflows the softmax)
    if (!std::isnan(m.temperature) && (m.temperature < 0 || m.temperature > 1 || (m.temperature > 0 && m.temperature < 1e-3)))
        refuse("temperature: must be 0 (greedy) or in [0.001, 1]");
    if (!std::isnan(m.top_p) && !(m.top_p > 0 && m.top_p <= 1)) refuse("top_p: Input should be in (0, 1]");
    if (b.has("stop_sequences")) {
        const cj::Value& v = b["stop_sequences"];
        if (v.kind != cj::Value::Arr) refuse("stop_sequences: Input should be a valid list");
        for (const cj::Value& s : v.arr) {
            if (s.kind != cj::Value::Str) refuse("stop_sequences: Input should be a list of strings");
            m.stops.push_back(s.str);
        }
    }
    if (b.has("tool_choice")) {
        const cj::Value& v = b["tool_choice"];
        if (v.kind != cj::Value::Obj) refuse("tool_choice: Input should be a valid dictionary");
        only_keys(v, {"type", "name", "disable_parallel_tool_use"}, "tool_choice.");
        const std::string t = str_field(v, "type", "tool_choice.");
        if (t == "any" || t == "tool")
            refuse("tool_choice: '" + t + "' needs constrained decoding, which this server does not have (use auto or none)");
        if (t != "auto" && t != "none") refuse("tool_choice.type: must be auto, none, any or tool");
        if (v.has("name")) refuse("tool_choice.name: only for type tool");
        if (v.has("disable_parallel_tool_use") && (v["disable_parallel_tool_use"].kind != cj::Value::Bool || v["disable_parallel_tool_use"].b))
            refuse("tool_choice.disable_parallel_tool_use: one call per turn cannot be enforced here (omit it or set false)");
        m.calls = t == "auto";
    }
    if (b.has("system")) m.messages.push_back(msg("system", text_of(b["system"], "\n", "system.", true)));
    if (!b.has("messages")) refuse("messages: Field required");
    const cj::Value& ms = b["messages"];
    if (ms.kind != cj::Value::Arr) refuse("messages: Input should be a valid list");
    if (ms.arr.empty()) refuse("messages: at least one message is required");
    int cut_open = 0;  // the shape (cut_reply) of a cut reply before this message whose note is not written yet
    const auto cut_note = [&] {
        const int shape = cut_open;
        cut_open = 0;
        ++m.cut_notes;
        return std::string(shape == 2 ? CUT_NOTE_AFTER : CUT_NOTE);
    };
    for (size_t i = 0; i < ms.arr.size(); ++i) {
        const cj::Value& x = ms.arr[i];
        const std::string at = "messages." + std::to_string(i) + ".";
        if (x.kind != cj::Value::Obj) refuse(at.substr(0, at.size() - 1) + ": Input should be a valid dictionary");
        open_keys(x, {"role", "content", "output_config"}, at, &m.ignored);  // output_config: Claude Code's
        const std::string role = str_field(x, "role", at);
        if (role != "user" && role != "assistant" && role != "system") refuse(at + "role: must be user, assistant or system");
        if (!x.has("content")) refuse(at + "content: Field required");
        const cj::Value& c = x["content"];
        const std::string cat = at + "content.";
        if (role == "assistant" && i + 1 == ms.arr.size())
            refuse(at + "role: a final assistant message (prefill) is not served");
        if (role == "system" || c.kind == cj::Value::Str) {  // a system message in place (the template renders it)
            std::string t = text_of(c, "\n", cat);  // N5 G416: blocks of one message on their own lines
            // N5 G446: Claude Code sends an empty system message after the first user turn under a claude- model name
            // only (cc_trace claudealias); it says nothing, so the prompt does not depend on the name
            if (role == "system" && t.empty()) continue;
            if (role == "user" && notes && notes->count({i, 0})) t += notes->at({i, 0});
            if (role == "user" && cut_open) t += (t.empty() ? "" : "\n") + cut_note();
            m.messages.push_back(msg(role, std::move(t)));
            if (role == "assistant" && cut != Cut::raw && cut_reply(c)) cut_open = cut_reply(c);
            continue;
        }
        if (c.kind != cj::Value::Arr) refuse(at + "content: Input should be a valid string or list");
        // an empty assistant turn is this server's own empty reply sent back (immediate EOS, whitespace only): an
        // empty turn, as the warm renders it; an empty user turn says nothing
        if (c.arr.empty() && role == "user") refuse(at + "content: at least one content block is required");
        if (role == "assistant") {
            m.messages.push_back(assistant_message(c, cat, fmt.thinking()));
            if (cut != Cut::raw && cut_reply(c)) cut_open = cut_reply(c);
            continue;
        }
        // user: each run of text blocks -> a user message, each tool_result -> a tool message, in block order (the
        // tool results among themselves in call order, N5 G629; a refusal names the block's index as the client sent it)
        std::string run;
        bool in_run = false, moved = false;
        const std::vector<size_t> ord = result_order(ms, i, call_order, &moved);
        m.reordered += moved;
        for (size_t k : ord) {
            const cj::Value& blk = c.arr[k];
            const std::string bat = cat + std::to_string(k) + ".";
            const std::string t = block_type(blk, bat);
            if (t == "text" || omitted(t)) {
                // N5 G416: one newline between the blocks of a run (a <system-reminder> block and the prompt were glued)
                if (in_run) run += "\n";
                run += omitted(t) ? omitted(t) : text_block(blk, bat);
                if (t == "text" && notes && notes->count({i, k})) run += notes->at({i, k});
                in_run = true;
                continue;
            }
            if (t != "tool_result") bad_block(t, bat, "in a user message");
            if (in_run) m.messages.push_back(msg("user", run));
            run.clear();
            in_run = false;
            only_keys(blk, {"type", "tool_use_id", "content", "is_error", "cache_control"}, bat);
            str_field(blk, "tool_use_id", bat);
            std::string out = blk.has("content") ? text_of(blk["content"], "\n", bat + "content.") : "";  // G416
            if (notes && notes->count({i, k})) out += "\n" + notes->at({i, k});
            if (blk.has("is_error") && blk["is_error"].kind != cj::Value::Bool) refuse(bat + "is_error: Input should be a valid boolean");
            m.messages.push_back(msg("tool", blk.has("is_error") && blk["is_error"].b ? "Error: " + out : out));
        }
        if (cut_open) {  // after every tool result of this message (N5 G416: on its own line of a closing text)
            run += (in_run ? "\n" : "") + cut_note();
            in_run = true;
        }
        if (in_run) m.messages.push_back(msg("user", run));
    }
    if (b.has("tools")) m.callable = map_tools(b["tools"], &m.tools, &m.ignored);
    if (!m.tools.empty() && family != "hermes" && family != "xml")
        refuse("tools: this model's chat template has no tool-call format this server parses (family " + family + ")");
    return m;
}

// N5 G532 (--repeat-turn nudge): how many of the conversation's last assistant turns are the same tool calls with the
// same results, compared as token ids (encode: the server's tokenizer, never the text itself). A tool turn is an
// assistant message with at least one tool_use whose every call has its tool_result in the user messages that follow
// it (before the next assistant message); its key is, per call in order, the ids of the call's name, of its input
// (compact JSON, the client's key order) and of its result as the template receives it ("Error: " + text when
// is_error). The tool_use ids (fresh per call) and any text are not compared. 0 when the last assistant message is no
// tool turn. b is a body map_request accepted (its shapes are checked there).
inline int repeat_run(const cj::Value& b, const std::function<std::vector<int32_t>(const std::string&)>& encode) {
    using Key = std::vector<std::vector<int32_t>>;
    const cj::Value& ms = b["messages"];
    std::vector<Key> turns;
    for (size_t i = 0; i < ms.arr.size(); ++i) {
        const cj::Value& x = ms.arr[i];
        if (x["role"].str != "assistant") continue;
        Key key;
        std::vector<std::string> ids;
        if (x["content"].kind == cj::Value::Arr)
            for (const cj::Value& blk : x["content"].arr)
                if (blk["type"].str == "tool_use") {
                    ids.push_back(blk["id"].str);
                    key.push_back(encode(blk["name"].str));
                    key.push_back(encode(dump(tmpl::from_json(blk["input"]), true)));
                }
        std::vector<std::pair<std::string, std::string>> results;  // tool_use_id -> the mapped result text
        for (size_t j = i + 1; j < ms.arr.size() && ms.arr[j]["role"].str != "assistant"; ++j) {
            const cj::Value& c = ms.arr[j]["content"];
            if (c.kind != cj::Value::Arr) continue;
            for (const cj::Value& blk : c.arr) {
                if (blk["type"].str != "tool_result") continue;
                const std::string out = blk.has("content") ? text_of(blk["content"], "\n", "") : "";
                results.emplace_back(blk["tool_use_id"].str, blk.has("is_error") && blk["is_error"].b ? "Error: " + out : out);
            }
        }
        for (size_t k = 0; k < ids.size(); ++k) {
            const auto r = std::find_if(results.begin(), results.end(), [&](const auto& p) { return p.first == ids[k]; });
            if (r == results.end()) { key.clear(); break; }
            key.insert(key.begin() + 3 * k + 2, encode(r->second));
        }
        turns.push_back(ids.empty() ? Key() : std::move(key));
    }
    if (turns.empty() || turns.back().empty()) return 0;
    int run = 0;
    for (auto t = turns.rbegin(); t != turns.rend() && *t == turns.back(); ++t) ++run;
    return run;
}

// ---------------------------------------------------------------- the output parser (design 3.4)

enum class Finish { eos, length, stop_sequence };

struct Event {  // what the Anthropic writers send (the SSE frames, or the blocks of one JSON message)
    // Stop closes the open text block; a ToolUse is whole; Think*: the thinking block (always index 0, N5 G437 a)
    enum Kind { TextStart, TextDelta, Stop, ToolUse, ThinkStart, ThinkDelta, ThinkStop } kind;
    int index = 0;
    std::string text, id, name, input;  // *Delta: text; ToolUse: id, name, input (compact JSON, the model's key order)
};

struct Block {  // a content block rebuilt from the events
    bool tool = false;
    std::string text, id, name, input;
    bool thinking = false;
    std::string json() const {
        if (thinking) return "{\"type\": \"thinking\", \"thinking\": " + quote(text) + ", \"signature\": " + quote(SIGNATURE) + "}";
        return tool ? "{\"type\": \"tool_use\", \"id\": " + quote(id) + ", \"name\": " + quote(name) + ", \"input\": " + input + "}"
                    : "{\"type\": \"text\", \"text\": " + quote(text) + "}";
    }
};
inline void apply(std::vector<Block>& blocks, const Event& e) {
    if (e.kind == Event::TextStart) blocks.push_back({});
    else if (e.kind == Event::TextDelta || e.kind == Event::ThinkDelta) blocks.back().text += e.text;
    else if (e.kind == Event::ToolUse) blocks.push_back({true, "", e.id, e.name, e.input});
    else if (e.kind == Event::ThinkStart) blocks.push_back({false, "", "", "", "", true});
}

// the reply's message as the client sends it back (its content blocks) mapped as the next request will map it: the
// assistant turn H03-T's warm renders (a rejected call stays its raw text, as the client returns it)
inline std::string reply_message_json(const std::vector<Block>& blocks, bool reasoning) {
    std::string c = "[";
    for (size_t i = 0; i < blocks.size(); ++i) c += (i ? ", " : "") + blocks[i].json();
    return dump(assistant_message(cj::parse(c + "]"), "reply.", reasoning));
}

// N5 G695: whether the conversation holds a successful edit: a tool_use of an assistant message whose name is in
// `tools` and whose own tool_result (by tool_use_id, in the user messages before the next assistant message) is no
// error. A call with no result, a result under another id, an id that another call of the same message also carries
// (whose result it is cannot be told) or more than one result for the id proves nothing. b is a body map_request accepted.
// N5 G735 (followup, --edit-evidence followup): also when a call of a `tools` tool failed (its one result is an error)
// and a call of a later assistant message, of a tool outside `tools` and `readonly`, succeeded by the same test: the
// file was changed another way (T0, results/n37/g735_t0: 25 of 30 such runs pass, against 12 of 58 with neither).
// last_edit (the end gate, native/end_gate.h): the same rule, from message `from` on, as the index of the assistant
// message that holds the last such call (-1: none); edited() is last_edit() >= 0 over the whole conversation.
inline long last_edit(const cj::Value& b, const std::set<std::string>& tools, const std::set<std::string>& readonly = {},
                      bool followup = false, size_t from = 0) {
    const cj::Value& ms = b["messages"];
    // 1: the call (its id unique in its message) has exactly one result before the next assistant message and it is
    // no error; 0: exactly one and it is an error; -1: anything else.
    const auto result = [&](size_t i, const cj::Value& call) {
        int same = 0;
        for (const cj::Value& o : ms.arr[i]["content"].arr) same += o["type"].str == "tool_use" && o["id"].str == call["id"].str;
        if (same != 1) return -1;
        int results = 0, ok = 0;
        for (size_t j = i + 1; j < ms.arr.size() && ms.arr[j]["role"].str != "assistant"; ++j) {
            const cj::Value& c = ms.arr[j]["content"];
            if (c.kind != cj::Value::Arr) continue;
            for (const cj::Value& r : c.arr) {
                if (r["type"].str != "tool_result" || r["tool_use_id"].str != call["id"].str) continue;
                ++results;
                ok += !(r.has("is_error") && r["is_error"].b);
            }
        }
        return results == 1 ? ok : -1;
    };
    bool failed = false;  // an edit tool's call failed in an earlier assistant message (followup only)
    long last = -1;
    for (size_t i = from; i < ms.arr.size(); ++i) {
        const cj::Value& x = ms.arr[i];
        if (x["role"].str != "assistant" || x["content"].kind != cj::Value::Arr) continue;
        bool failed_here = false;
        for (const cj::Value& call : x["content"].arr) {
            if (call["type"].str != "tool_use") continue;
            const std::string& name = call["name"].str;
            if (tools.count(name)) {
                const int r = result(i, call);
                if (r == 1) last = (long)i;
                failed_here |= r == 0;
            } else if (followup && failed && !readonly.count(name) && result(i, call) == 1) {
                last = (long)i;
            }
        }
        failed |= failed_here;
    }
    return last;
}
inline bool edited(const cj::Value& b, const std::set<std::string>& tools, const std::set<std::string>& readonly = {},
                   bool followup = false) {
    return last_edit(b, tools, readonly, followup) >= 0;
}

// N5 G532 (--repeat-turn, Codex P0 on the breaker): the request's last assistant message as the template context holds
// it ("" when there is none). The server compares it with its previous answer mapped the same way (reply_message_json,
// the tool_use ids not kept): an answer is a repeat only in the conversation whose history ends with that answer.
inline std::string last_assistant_json(const tmpl::List& messages) {
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        const Value* role = it->find("role");
        if (role && role->kind == Value::Str && role->s == "assistant") return dump(*it);
    }
    return "";
}

// N5 G532 (Codex on the merge, #2): the run of identical assistant messages at the tail of the request's own history
// (compared among themselves as the template context holds them; the messages of other roles between them are
// passed over). 0 without an assistant message. The repeat count is this, never a counter kept between requests.
inline int assistant_tail_run(const tmpl::List& messages) {
    int run = 0;
    std::string last;
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        const Value* role = it->find("role");
        if (!role || role->kind != Value::Str || role->s != "assistant") continue;
        std::string cur = dump(*it);
        if (run && cur != last) break;
        if (!run) last = std::move(cur);
        ++run;
    }
    return run;
}

// N5 G771 (--repeat-turn-results same): the breaker's count. tail: assistant_tail_run; results: repeat_run, or 0 when
// the rule is off. An identical answer counts only with an identical result: the smaller of the two. A tail that is
// no complete tool turn (results 0: text only, or a call without its result) has no result to compare and keeps tail.
inline int result_aware_run(int tail, int results) { return results > 0 ? std::min(tail, results) : tail; }

// N5 G695 a (--dup-calls): what a reply's parser does with a call that is the call right before it again (the same
// tool, the same input as the compact JSON the block carries). keep: every call is a block. drop: the copy is no
// block (the first one wins), counted in Parser::dup_dropped. A copy with another call between it and its first
// occurrence is kept: that call may have changed what the second run sees (a test, an edit, the test again).
// required (N5 G773): as drop, and a call is also a copy when the tool and the values of every property the tool's
// schema requires are the same (compared as JSON values, whatever the key order); the other properties (Bash's
// `description`) are outside the comparison. A tool whose schema requires nothing keeps the whole-input comparison.
// drop_anywhere is TEST ONLY (CARTHAGE_TEST_FAULT dup_calls_anywhere): the mutant that drops those too.
enum class Dups { keep, drop, required, drop_anywhere };

class Parser {
  public:
    // calls: false = tool_choice none (every call rejected); family: "hermes" / "xml" parse calls in <tool_call> tags,
    // anything else parses none (all text); dups: see Dups (the pure default keeps every call)
    // cut: see Cut (the pure default serves a cut call as its raw text)
    Parser(std::vector<Tool> tools, bool calls, const std::string& family, Dups dups = Dups::keep, Cut cut = Cut::raw)
        : tools_(std::move(tools)), calls_(calls), hermes_(family == "hermes" || family == "xml"), xml_(family == "xml"),
          dups_(dups), cut_mode_(cut) {}

    // TEXT: stream all but a held-back tail (trailing whitespace and a suffix that could start the open tag: a
    // whitespace-only run before a call is held, not dropped, so a rejection can restore it). From the first open tag
    // on, everything is buffered until finish().
    std::vector<Event> feed(const std::string& s) {
        std::vector<Event> ev;
        if (in_call_) { tail_ += s; return ev; }
        pending_ += s;
        const size_t at = open_at(pending_);
        if (at != std::string::npos) {
            const size_t body = end_of_text(pending_, at);
            text(ev, pending_.substr(0, body));
            held_ = pending_.substr(body, at - body);
            tail_ = pending_.substr(at);
            pending_.clear();
            in_call_ = true;
            return ev;
        }
        size_t hold = 0;
        for (const std::string* o : {&OPEN, &FN_OPEN}) {
            if (!(o == &OPEN ? hermes_ : xml_)) continue;
            for (size_t n = std::min(o->size() - 1, pending_.size()); n > hold; --n)
                if (pending_.compare(pending_.size() - n, n, *o, 0, n) == 0) { hold = n; break; }
        }
        const size_t cut = end_of_text(pending_, pending_.size() - hold);
        text(ev, pending_.substr(0, cut));
        pending_.erase(0, cut);
        return ev;
    }

    // The turn ended (EOS, the length limit or a stop string): the buffered calls become tool_use blocks when every one
    // is valid and only whitespace follows; else the whole buffered tail goes out as text (never a guessed or repaired
    // call; a bare opener after text is dropped) and rejected() names the first reason.
    std::vector<Event> finish(Finish f) {
        std::vector<Event> ev;
        finish_ = f;
        // --truncated-call, the invariant: for every reply the length limit ended, cut() == (terminal_cut(the reply's
        // buffered bytes) != npos). It is computed here, once, before any call is parsed, so no exit of the parsing
        // below (a rejection, tool_choice none, a release, the mode) can lose it.
        const size_t at = terminal_cut(in_call_ ? tail_ : pending_);
        const bool is_cut = f == Finish::length && at != std::string::npos;
        if (!in_call_) {
            // pending_ holds no whole opener here: `at` is a held partial opener of >= 2 characters ("<t", "<tool_ca")
            // at the end: out as text, recorded (the model began a call it never wrote). A lone "<" is common text
            // (code, comparisons, HTML), and <tool_call> is one token in Qwen2.5 / Qwen3, so a real call never stops
            // at its first character.
            if (at != std::string::npos) rejected_ = "unterminated";
            // --truncated-call: the length limit fell inside the opener of a call. It is a cut call like any other
            // (never served as text under note / end; the whitespace held before it is dropped)
            if (is_cut) {
                was_cut_ = true;
                cut_text_ = pending_.substr(at);
                if (cut_mode_ != Cut::raw) {
                    cut_out(ev, "", false);
                    return ev;
                }
            }
            const bool blank = pending_.find_first_not_of(WS) == std::string::npos;
            if (!blank || open_) text(ev, pending_);  // no whitespace-only text block
            close(ev);
            return ev;
        }
        // a cut reply: the cut call leaves tail_ before the calls are parsed, so what stands before it is parsed as
        // the whole reply it is (its calls valid, rejected or text; prose never released into the cut call)
        std::string rest;
        if (is_cut) {
            rest = tail_.substr(at);
            tail_.erase(at);
        }
        std::vector<Event> uses;
        size_t pos = 0;
        while (rejected_.empty()) {
            pos = std::min(tail_.find_first_not_of(WS, pos), tail_.size());
            if (pos == tail_.size()) break;
            // an XML call may come without its opening tag (N5 G364: Qwen3-Coder omits it often; its reference
            // parser starts a call at <function=): the body then starts here, the structural close stays required
            const bool bare = xml_ && tail_.compare(pos, FN_OPEN.size(), FN_OPEN) == 0;
            if (!bare && tail_.compare(pos, OPEN.size(), OPEN) != 0) {
                // N5 G415: prose went on after a quoted tag or a quoted whole call: calls end an answer, so what
                // prose follows is prose too (Codex), up to the next call start
                if (release(pos)) { uses.clear(); pos = 0; continue; }
                rejected_ = "text_after_call";
                break;
            }
            if (!calls_) { rejected_ = "tool_choice_none"; break; }
            const size_t end = call_end(tail_, bare ? pos : pos + OPEN.size());
            if (end == std::string::npos) {
                if (uses.empty() && release(pos)) { pos = 0; continue; }  // N5 G415
                rejected_ = "unterminated";
                break;
            }
            Event u{Event::ToolUse, 0, "", "", "", ""};
            const size_t body = bare ? pos : pos + OPEN.size();
            const std::string inner = tail_.substr(body, end - body);
            rejected_ = xml_ ? validate_xml(inner, &u) : validate(inner, &u);
            if (!rejected_.empty() && uses.empty() && release(pos)) {  // N5 G415: a tag quoted in prose
                pos = 0;
                continue;
            }
            uses.push_back(std::move(u));
            pos = end + CLOSE.size();
        }
        // --truncated-call: the length limit ended the reply inside a call (terminal_cut). Under note / end it is
        // never served, as a call or as text; calls are held until here, so a stream never carried a byte of it.
        // What stands before it: whole valid calls (note serves them, with the mark of that shape, below; end serves
        // none), or anything else (nothing, a rejected call, text after a call, the calls of tool_choice none): that
        // is the text it would be without the cut, and the reply's text ends with the mark of a call cut alone (no
        // call of the reply runs). rejected() is "unterminated" for every cut reply. Under raw the cut is recorded
        // the same (cut(), cut_text(): the counter and the diagnosis file) and the whole reply is its text, as before
        // the rule.
        const bool cut = is_cut && cut_mode_ != Cut::raw;
        if (is_cut) {
            const bool ran = rejected_.empty() && !uses.empty();
            was_cut_ = true;
            cut_text_ = rest;
            rejected_ = "unterminated";
            if (!cut) {
                tail_ += rest;
            } else if (!ran || cut_mode_ == Cut::end) {
                const std::string before = ran ? held_ : held_ + tail_;
                cut_out(ev, before.substr(0, end_of_text(before, before.size())), false);
                return ev;
            }
        }
        if (!rejected_.empty() && !cut) {
            // N5 G368: a bare opener ending an answer (Qwen3-Coder writes the tag, then stops) is no text to show: the
            // answer ends where its text did, the rejection stays counted. An answer of nothing else stays its raw text.
            const bool bare_end = open_ && tail_.compare(0, OPEN.size(), OPEN) == 0 &&
                                  tail_.find_first_not_of(WS, OPEN.size()) == std::string::npos;
            if (!bare_end) text(ev, held_ + tail_);
            close(ev);
            return ev;
        }
        // the text before the call, exactly as written (a whitespace-only run had no block; released prose has one)
        // (--truncated-call note, a call cut after these calls: the text block before them ends with the mark)
        if (cut) cut_out(ev, held_.substr(0, end_of_text(held_, held_.size())), true);
        else if (open_ || held_.find_first_not_of(WS) != std::string::npos) text(ev, held_);
        close(ev);
        // N5 G695 a: the one place a validated call becomes a block, before its index and id exist, so both writers
        // (blocks_of and the stream), the warm and the repeat check see the same calls, indexes stay contiguous and
        // no block is sent that is dropped later (calls are held until here). The first call is always kept, so
        // called_ and stop_reason tool_use hold.
        const size_t first = ev.size();
        for (Event& u : uses) {
            const auto same = [&](const Event& k) {
                return k.name == u.name && (k.input == u.input || (dups_ == Dups::required && same_required(k, u)));
            };
            if (dups_ == Dups::drop_anywhere ? std::any_of(ev.begin() + first, ev.end(), same)
                                             : (dups_ == Dups::drop || dups_ == Dups::required) && ev.size() > first &&
                                                   same(ev.back())) {
                ++dup_dropped_;
                continue;
            }
            u.index = index_++;
            u.id = "toolu_" + random_hex(24);
            ev.push_back(std::move(u));
        }
        called_ = true;
        return ev;
    }

    // --truncated-call, the ONE classification of where a reply ends (finish() consults it once, on every finish,
    // before parsing; nothing else decides whether a reply is cut): the offset in s (the reply's bytes: all of them,
    // or from its first call opener on, or its held end when it has none: the same call either way) where the call
    // the reply ends inside starts, npos if it ends inside none. The definition: the reply ends inside a byte
    // sequence that is a proper prefix of a call the parser accepts structurally (name and schema validity not
    // required). It depends on the bytes and the family only: not on tool_choice, the mode, or whether the calls
    // before are valid. Opener by opener: one with its structural close (the parser's: close_at / xml_close_at) is
    // passed over, whole, whatever it holds; one without, whose bytes to the end are the start of a call
    // (call_prefix), is where the cut call starts; one without, followed by anything else, is a tag quoted in prose.
    // With no such opener, a reply that ends with the first 2 or more characters of an opener (less than all of
    // it) ends inside that opener.
    size_t terminal_cut(const std::string& s) const {
        if (!hermes_) return std::string::npos;
        size_t pos = 0;
        for (;;) {
            size_t p = s.find(OPEN, pos);
            if (xml_) p = std::min(p, s.find(FN_OPEN, pos));
            if (p == std::string::npos) break;
            const size_t body = s.compare(p, OPEN.size(), OPEN) != 0 ? p : p + OPEN.size();
            const size_t end = xml_ ? xml_close_at(s, body) : close_at(s, body);
            if (end == std::string::npos) {
                if (call_prefix(s, body)) return p;
                pos = p + 1;
                continue;
            }
            pos = end + CLOSE.size();
        }
        for (const std::string* o : {&OPEN, &FN_OPEN}) {
            if (o != &OPEN && !xml_) continue;
            for (size_t n = std::min(o->size() - 1, s.size() - pos); n >= 2; --n)
                if (s.compare(s.size() - n, n, *o, 0, n) == 0) return s.size() - n;
        }
        return std::string::npos;
    }
    const std::string& rejected() const { return rejected_; }  // after finish(): "" or the reason (the metric label)
    int dup_dropped() const { return dup_dropped_; }  // after finish(): the calls dropped as copies (N5 G695 a)
    bool cut() const { return was_cut_; }  // after finish(): the length limit ended the reply inside a tool call
    const std::string& cut_text() const { return cut_text_; }  // that call's generated bytes (the server's stderr line)
    const char* stop_reason() const {  // after finish()
        if (called_) return "tool_use";
        if (ended_) return "end_turn";  // Cut::end: the bound ended the turn
        return finish_ == Finish::eos ? "end_turn" : finish_ == Finish::length ? "max_tokens" : "stop_sequence";
    }

  private:
    // N5 G415: the candidate at pos (before any call was accepted) is prose that quotes a tag when another call start
    // follows it: everything before that start becomes text (held_), and the scan restarts there; false: none follows
    bool release(size_t pos) {
        size_t next = std::string::npos;
        for (const std::string* o : {&OPEN, &FN_OPEN})
            if (o == &OPEN || xml_) next = std::min(next, tail_.find(*o, pos + 1));
        if (next == std::string::npos) return false;
        held_ += tail_.substr(0, next);
        tail_.erase(0, next);
        rejected_.clear();
        return true;
    }
    // where the call whose body starts at `body` closes in s (the close tag), npos if it never does
    size_t call_end(const std::string& s, size_t body) const {
        size_t end = xml_ ? xml_close_at(s, body) : close_at(s, body);
        if (xml_ && end == std::string::npos) end = s.find(CLOSE, body);  // closed but malformed
        return end;
    }
    inline static const std::string& OPEN = CALL_OPEN, &CLOSE = CALL_CLOSE;  // the shared tags (FN_OPEN: the namespace's)
    inline static const std::string FN_END = "</function>", PA_END = "</parameter>";
    static constexpr const char* WS = " \t\r\n";
    std::vector<Tool> tools_;
    bool calls_, hermes_, xml_;  // hermes_: the family has <tool_call> calls (hermes or xml); xml_: their body is XML
    std::string pending_, held_, tail_;
    bool in_call_ = false, open_ = false, called_ = false;
    int index_ = 0;
    Dups dups_;
    Cut cut_mode_;
    bool was_cut_ = false, ended_ = false;
    std::string cut_text_;
    int dup_dropped_ = 0;
    Finish finish_ = Finish::eos;
    std::string rejected_;

    // the first close tag at or after from outside a JSON string (a call's argument may quote the tag itself), npos if
    // none: an unclosed string runs to the end, so the call is unterminated (never cut inside an argument)
    static size_t close_at(const std::string& s, size_t from) {
        bool in_str = false;
        for (size_t i = from; i < s.size(); ++i) {
            if (in_str) {
                if (s[i] == '\\') ++i;  // the escaped character, a quote included
                else if (s[i] == '"') in_str = false;
            } else if (s[i] == '"') {
                in_str = true;
            } else if (s.compare(i, CLOSE.size(), CLOSE) == 0) {
                return i;
            }
        }
        return std::string::npos;
    }
    // an XML call's structural close: the first </tool_call> that follows a </function> with only whitespace between
    // (a value may contain either tag's text; Codex xml r3), npos if none
    static size_t xml_close_at(const std::string& s, size_t from) {
        for (size_t f = s.find(FN_END, from); f != std::string::npos; f = s.find(FN_END, f + 1)) {
            const size_t nx = s.find_first_not_of(WS, f + FN_END.size());
            if (nx != std::string::npos && s.compare(nx, CLOSE.size(), CLOSE) == 0) return nx;
        }
        return std::string::npos;
    }
    // where the first call opens: <tool_call>, or in the XML family a <function= before it
    size_t open_at(const std::string& s) const {
        const size_t a = hermes_ ? s.find(OPEN) : std::string::npos;
        return xml_ ? std::min(a, s.find(FN_OPEN)) : a;
    }
    static size_t end_of_text(const std::string& s, size_t n) {  // n, less the whitespace before it
        while (n > 0 && std::string(WS).find(s[n - 1]) != std::string::npos) --n;
        return n;
    }
    void text(std::vector<Event>& ev, const std::string& s) {
        if (s.empty()) return;
        if (!open_) { ev.push_back({Event::TextStart, index_, "", "", "", ""}); open_ = true; }
        ev.push_back({Event::TextDelta, index_, s, "", "", ""});
    }
    // the end of a cut reply's text: `before`, then the mark of cut_text_ (after: the reply's calls are served), or
    // under Cut::end the sentence that ends the turn; the text block is closed
    void cut_out(std::vector<Event>& ev, const std::string& before, bool after) {
        text(ev, before);
        ended_ = cut_mode_ == Cut::end;
        text(ev, (open_ ? "\n\n" : "") + (ended_ ? std::string(CUT_END) : cut_mark(cut_text_, after)));
        close(ev);
    }
    void close(std::vector<Event>& ev) {
        if (!open_) return;
        ev.push_back({Event::Stop, index_++, "", "", "", ""});
        open_ = false;
    }
    static bool finite(const cj::Value& v) {  // NaN / Infinity (which cj reads) are not JSON
        if (v.kind == cj::Value::Num) return std::isfinite(v.num) && (!v.is_int || v.int_exact);
        for (const cj::Value& x : v.arr) if (!finite(x)) return false;
        for (const auto& kv : v.obj) if (!finite(kv.second)) return false;
        return true;
    }
    static bool is_type(const cj::Value& v, const std::string& t) {  // JSON Schema's type names (a bool is no integer)
        if (t == "string") return v.kind == cj::Value::Str;
        if (t == "integer") return v.kind == cj::Value::Num && v.num == std::floor(v.num);  // by value: 1.0 and 1e0 too
        if (t == "number") return v.kind == cj::Value::Num;
        if (t == "boolean") return v.kind == cj::Value::Bool;
        if (t == "array") return v.kind == cj::Value::Arr;
        if (t == "object") return v.kind == cj::Value::Obj;
        if (t == "null") return v.kind == cj::Value::Null;
        return true;  // not a type this check knows: no constraint
    }
    static bool type_ok(const cj::Value& t, const cj::Value& v) {  // a schema `type`: a name or a list of names
        if (t.kind == cj::Value::Str) return is_type(v, t.str);
        if (t.kind != cj::Value::Arr) return true;
        return std::any_of(t.arr.begin(), t.arr.end(), [&](const cj::Value& x) { return x.kind == cj::Value::Str && is_type(v, x.str); });
    }
    static bool same_value(const cj::Value& a, const cj::Value& b) {  // two JSON values, objects whatever their key order
        if (a.kind != b.kind) return false;
        switch (a.kind) {
            case cj::Value::Null: return true;
            case cj::Value::Bool: return a.b == b.b;
            // integers past 2^53 are told apart by their exact value; 1 and 1.0 are one value
            case cj::Value::Num: return a.int_exact && b.int_exact ? a.ival == b.ival : a.num == b.num;
            case cj::Value::Str: return a.str == b.str;
            case cj::Value::Arr:
                return a.arr.size() == b.arr.size() && std::equal(a.arr.begin(), a.arr.end(), b.arr.begin(), same_value);
            case cj::Value::Obj:
                return a.obj.size() == b.obj.size() &&
                       std::equal(a.obj.begin(), a.obj.end(), b.obj.begin(), [](const auto& x, const auto& y) {
                           return x.first == y.first && same_value(x.second, y.second);
                       });
        }
        return false;
    }
    // N5 G773 (Dups::required): two validated calls of one tool with the same value for every property the tool's
    // schema requires. false when the schema names no required property (the caller's whole-input comparison stands).
    bool same_required(const Event& a, const Event& b) const {
        const auto tool = std::find_if(tools_.begin(), tools_.end(), [&](const Tool& t) { return t.name == a.name; });
        if (tool == tools_.end() || !tool->schema.has("required") || tool->schema["required"].kind != cj::Value::Arr) return false;
        try {
            const cj::Value x = cj::parse(a.input), y = cj::parse(b.input);
            bool any = false;
            for (const cj::Value& r : tool->schema["required"].arr) {
                if (r.kind != cj::Value::Str) continue;
                if (!x.has(r.str) || !y.has(r.str) || !same_value(x[r.str], y[r.str])) return false;
                any = true;
            }
            return any;
        } catch (const std::exception&) {
            return false;
        }
    }
    // one call's inner text: exactly one {"name", "arguments"} object, a rendered tool, every required property, the
    // top-level types of the schema. "" = valid (u filled), else the reason.
    std::string validate(const std::string& inner, Event* u) const {
        cj::Value v;
        try {
            v = cj::parse(inner);
        } catch (const std::exception&) {
            return "malformed_json";
        }
        if (v.kind != cj::Value::Obj || v.keys.size() != 2 || !v.has("name") || !v.has("arguments") ||
            v["name"].kind != cj::Value::Str || !finite(v))
            return "malformed_json";
        const auto tool = std::find_if(tools_.begin(), tools_.end(), [&](const Tool& t) { return t.name == v["name"].str; });
        if (tool == tools_.end()) return "unknown_tool";
        const cj::Value& args = v["arguments"];
        if (args.kind != cj::Value::Obj) return "not_an_object";
        return check(*tool, args, u);
    }
    // the schema checks of a call's arguments (both families): every required property, the top-level types
    std::string check(const Tool& tool_, const cj::Value& args, Event* u) const {
        const Tool* tool = &tool_;
        const cj::Value& s = tool->schema;
        if (s.has("required") && s["required"].kind == cj::Value::Arr)
            for (const cj::Value& r : s["required"].arr)
                if (r.kind == cj::Value::Str && !args.has(r.str)) return "missing_required";
        const cj::Value* props = s.has("properties") && s["properties"].kind == cj::Value::Obj ? &s["properties"] : nullptr;
        for (const auto& k : args.keys) {
            if (!props || !props->has(k)) continue;
            const cj::Value& p = (*props)[k];
            bool ok = true;
            if (p.has("type")) {
                ok = type_ok(p["type"], args[k]);
            } else {
                // anyOf / oneOf whose branches all carry a type: at least one (anyOf) / exactly one (oneOf) must match;
                // a branch without one ($ref, enum) leaves the property unchecked (the client validates its own input)
                for (const char* comb : {"anyOf", "oneOf"}) {
                    if (!p.has(comb) || p[comb].kind != cj::Value::Arr) continue;
                    const auto& br = p[comb].arr;
                    if (br.empty() || !std::all_of(br.begin(), br.end(), [](const cj::Value& x) { return x.has("type"); })) continue;
                    const auto hits = std::count_if(br.begin(), br.end(), [&](const cj::Value& x) { return type_ok(x["type"], args[k]); });
                    ok = std::string(comb) == "oneOf" ? hits == 1 : hits >= 1;
                    if (!ok) break;
                }
            }
            if (!ok) return "wrong_type";
        }
        u->name = tool->name;
        u->input = dump(tmpl::from_json(args), true);
        return "";
    }

    // 2: tag is at s[at]; 1: s ends inside it (with what is there of it, nothing included); 0: neither
    static int tag_at(const std::string& s, size_t at, const std::string& tag) {
        const size_t n = std::min(tag.size(), s.size() - at);
        if (s.compare(at, n, tag, 0, n) != 0) return 0;
        return n == tag.size() ? 2 : 1;
    }
    // whether s from k is the start of an XML call's end (</function>, whitespace, </tool_call>) that the end of s cut
    static bool cut_close(const std::string& s, size_t k) {
        const int m = tag_at(s, k, FN_END);
        if (m != 2) return m == 1;
        return tag_at(s, std::min(s.find_first_not_of(WS, k + FN_END.size()), s.size()), CLOSE) == 1;
    }
    // --truncated-call: whether s from `body` (what follows a call opener) to its end is the start of a call that
    // the end of s cut: a proper prefix of a body the parser accepts structurally, then its close tag. hermes:
    // whitespace, then nothing, or a JSON object the end cut (cj::prefix, the parser's JSON reader), or a whole one,
    // whitespace and the start of the close tag. xml: xml_walk in its prefix mode.
    bool call_prefix(const std::string& s, size_t body) const {
        const size_t i = std::min(s.find_first_not_of(WS, body), s.size());
        if (xml_) {
            std::string name;
            std::vector<std::pair<std::string, std::string>> params;
            return xml_walk(s, i, s.size(), false, &name, &params);
        }
        if (i == s.size()) return true;
        if (s[i] != '{') return false;
        const cj::Prefix r = cj::prefix(s, i);
        if (r.kind != cj::Prefix::whole) return r.kind == cj::Prefix::ended;
        return tag_at(s, std::min(s.find_first_not_of(WS, r.end), s.size()), CLOSE) == 1;
    }
    // The ONE walk of an XML call's structure, from its <function= at s[i]: the name, then <parameter=KEY>VALUE
    // </parameter> elements (whitespace between). Two modes.
    // whole: the call's text ends at lim (where its </function> stands): true iff s[i, lim) is exactly that
    // structure; name and params are filled (validate_xml).
    // prefix (whole false, lim = s.size()): true iff s from i is the start of such a call that the end of s cut:
    // every place where the text runs out is accepted, every wrong byte is not (inside a value no byte is wrong).
    bool xml_walk(const std::string& s, size_t i, size_t lim, bool whole, std::string* name,
                  std::vector<std::pair<std::string, std::string>>* params) const {
        static const std::string &FN = FN_OPEN, &PA = PARAM_OPEN;
        const int fn = tag_at(s, i, FN);
        if (fn != 2) return !whole && fn == 1;
        const size_t gt = s.find('>', i + FN.size());
        *name = s.substr(i + FN.size(), gt == std::string::npos ? gt : gt - i - FN.size());
        if (name->find_first_of("<\n") != std::string::npos) return false;
        if (gt == std::string::npos) return !whole;
        if (name->empty()) return false;
        size_t k = gt + 1;
        for (;;) {
            k = s.find_first_not_of(WS, k);
            if (k == std::string::npos || k >= lim) return true;
            const int pa = tag_at(s, k, PA);
            if (pa != 2) return !whole && (pa == 1 || cut_close(s, k));
            const size_t kg = s.find('>', k + PA.size());
            std::string key = s.substr(k + PA.size(), kg == std::string::npos ? kg : kg - k - PA.size());
            if (key.find_first_of("<\n") != std::string::npos) return false;
            if (kg == std::string::npos) return !whole;
            if (kg >= lim || key.empty()) return false;
            for (const auto& p : *params) if (p.first == key) return false;
            // the structural close: the first </parameter> followed (after whitespace) by the next <parameter= or by
            // the end of the body, so a value may contain the tag's text (Codex xml r2; the reference cuts at the first)
            size_t ve = kg + 1;
            for (;; ++ve) {
                ve = s.find(PA_END, ve);
                if (ve == std::string::npos) return !whole;  // prefix: the end of s cut the value
                if (ve > lim) return false;
                const size_t nx = s.find_first_not_of(WS, ve + PA_END.size());
                if (nx == std::string::npos) {
                    if (whole) break;
                    return true;
                }
                if (nx >= lim || tag_at(s, nx, PA) == 2) break;
                if (!whole && (tag_at(s, nx, PA) == 1 || cut_close(s, nx))) return true;
            }
            std::string val = s.substr(kg + 1, ve - kg - 1);
            if (!val.empty() && val.front() == '\n') val.erase(0, 1);
            if (!val.empty() && val.back() == '\n') val.pop_back();
            params->emplace_back(std::move(key), std::move(val));
            k = ve + PA_END.size();
        }
    }

    // MoE step: one XML call's inner text, exactly as Qwen3-Coder's template writes it: <function=NAME> then
    // <parameter=KEY>VALUE</parameter> elements (whitespace between) then </function>. A value loses one leading and one
    // trailing newline (the template's); it converts by its property's schema type as the model's reference parser
    // does for well-formed values (qwen3coder_tool_parser.py _convert_param_value): "null" -> null, string as is,
    // integer, number (integral -> integer), boolean (true / false, any case), object / array as JSON; a property the
    // schema does not declare, or declares without a type, stays a string unless it is JSON matching one of its
    // anyOf / oneOf types. A value that does not convert, a duplicate key or any other shape is rejected (the
    // reference would degrade it to a string or guess; this server never repairs a call).
    std::string validate_xml(const std::string& inner, Event* u) const {
        const size_t i = inner.find_first_not_of(WS);
        const size_t j = inner.find_last_not_of(WS);
        if (i == std::string::npos || j + 1 < FN_END.size() ||
            inner.compare(j + 1 - FN_END.size(), FN_END.size(), FN_END) != 0)
            return "malformed_call";
        std::string name;
        std::vector<std::pair<std::string, std::string>> params;
        if (!xml_walk(inner, i, j + 1 - FN_END.size(), true, &name, &params)) return "malformed_call";
        const auto tool = std::find_if(tools_.begin(), tools_.end(), [&](const Tool& t) { return t.name == name; });
        if (tool == tools_.end()) return "unknown_tool";
        const cj::Value& s = tool->schema;
        const cj::Value* props = s.has("properties") && s["properties"].kind == cj::Value::Obj ? &s["properties"] : nullptr;
        cj::Value args;
        args.kind = cj::Value::Obj;
        for (const auto& [key, val] : params) {
            cj::Value v;
            if (!convert(props && props->has(key) ? &(*props)[key] : nullptr, val, &v)) return "wrong_type";
            args.keys.push_back(key);
            args.obj[key] = v;
        }
        return check(*tool, args, u);
    }
    static std::string lower(std::string x) {
        for (char& c : x) c = (char)std::tolower((unsigned char)c);
        return x;
    }
    static bool parse_json(const std::string& s, cj::Value* out) {
        try {
            *out = cj::parse(s);
        } catch (const std::exception&) {
            return false;
        }
        return finite(*out);
    }
    static cj::Value str_value(const std::string& s) {
        cj::Value v;
        v.kind = cj::Value::Str;
        v.str = s;
        return v;
    }
    // false: the value does not convert to its declared type
    static bool convert(const cj::Value* prop, const std::string& val, cj::Value* out) {
        if (lower(val) == "null") { out->kind = cj::Value::Null; return true; }
        if (prop && prop->has("type") && (*prop)["type"].kind == cj::Value::Arr) {  // a type list (e.g. nullable): the
            for (const cj::Value& ty : (*prop)["type"].arr) {                        // first type the value converts to
                if (ty.kind != cj::Value::Str) continue;
                cj::Value one;
                one.kind = cj::Value::Obj;
                one.keys = {"type"};
                one.obj["type"] = ty;
                if (lower(ty.str) != "null" && convert(&one, val, out)) return true;
            }
            return false;
        }
        const std::string type = prop && prop->has("type") && (*prop)["type"].kind == cj::Value::Str ? lower((*prop)["type"].str) : "";
        if (type == "string") { *out = str_value(val); return true; }
        // Python int() / float() strip surrounding whitespace; the number syntax itself is checked here (decimal only)
        const size_t nb = val.find_first_not_of(" \t\r\n"), ne = val.find_last_not_of(" \t\r\n");
        std::string num = nb == std::string::npos ? "" : val.substr(nb, ne - nb + 1);
        for (size_t q = 1; q + 1 < num.size(); ++q)  // Python's digit grouping: one '_' between two digits (Codex xml r4)
            if (num[q] == '_' && std::isdigit((unsigned char)num[q - 1]) && std::isdigit((unsigned char)num[q + 1])) num.erase(q--, 1);
        if (type == "integer") {  // an optional sign then digits (leading zeros allowed), 64-bit here
            const size_t d = !num.empty() && (num[0] == '-' || num[0] == '+') ? 1 : 0;
            if (d >= num.size() || num.find_first_not_of("0123456789", d) != std::string::npos) return false;
            errno = 0;
            const long long x = std::strtoll(num.c_str(), nullptr, 10);
            return errno == 0 && parse_json(std::to_string(x), out);
        }
        if (type == "number") {
            if (!decimal(num)) return false;
            const double x = std::strtod(num.c_str(), nullptr);
            if (!std::isfinite(x)) return false;
            if (x == std::floor(x) && std::fabs(x) < 9007199254740992.0) return parse_json(std::to_string((long long)x), out);
            return parse_json(dump_number(x), out);
        }
        if (type == "boolean") {
            const std::string b = lower(val);
            if (b != "true" && b != "false") return false;
            out->kind = cj::Value::Bool;
            out->b = b == "true";
            return true;
        }
        if (type == "object" || type == "array") {
            return parse_json(val, out) && out->kind == (type == "object" ? cj::Value::Obj : cj::Value::Arr);
        }
        // undeclared, untyped or an unknown type: a string, unless it is JSON that one of its anyOf / oneOf types accepts
        cj::Value j;
        if (prop && parse_json(val, &j) && j.kind != cj::Value::Str)
            for (const char* comb : {"anyOf", "oneOf"})
                if (prop->has(comb) && (*prop)[comb].kind == cj::Value::Arr)
                    for (const cj::Value& br : (*prop)[comb].arr)
                        if (br.has("type") && type_ok(br["type"], j)) { *out = j; return true; }
        *out = str_value(val);
        return true;
    }
    static bool decimal(const std::string& s) {  // [+-] digits [. digits] [e [+-] digits], at least one digit before e
        size_t i = 0, digits = 0;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        while (i < s.size() && std::isdigit((unsigned char)s[i])) ++i, ++digits;
        if (i < s.size() && s[i] == '.') { ++i; while (i < s.size() && std::isdigit((unsigned char)s[i])) ++i, ++digits; }
        if (!digits) return false;
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            const size_t k = i;
            while (i < s.size() && std::isdigit((unsigned char)s[i])) ++i;
            if (i == k) return false;
        }
        return i == s.size();
    }
    static std::string dump_number(double x) {  // the shortest text that reads back as x
        char buf[32];
        for (int p = 1; p <= 17; ++p) {
            std::snprintf(buf, sizeof buf, "%.*g", p, x);
            if (std::strtod(buf, nullptr) == x) break;
        }
        return buf;
    }
};

// The thinking split of generated text (N5 G437 a), ahead of the Parser, for a template that declares a thinking block
// (Format: its tags come from the template's text). mode: Think::open = the prompt left the block open, so the model
// writes its reasoning first, then the close tag, then the answer; maybe = the reply opens the block itself, or is all
// answer; off passes everything through as the answer.
//   thinking  the text up to the close tag, trimmed as the template trims reasoning_content when it renders the turn
//             back (leading whitespace dropped; trailing whitespace and a suffix that could start a tag are held back)
//   answer    what follows the close tag and the separator a template writes after it (at most two newlines: an
//             answer's own indentation is kept), a close repeated right there dropped too
//   a call inside the reasoning (N5 G521): the tool-call tag followed, after whitespace, by the line the template
//             writes next (`<function=`, or `{` in the hermes family) is undecided until the first of
//               the call's end tag   -> a call: the reasoning ends before it and the call is the answer (it parses as
//                                       in any answer); calls that follow it directly are the answer too, and a close
//                                       tag right after them (whitespace around it) is dropped
//               the close tag        -> prose that quoted a call: all of it is reasoning
//               the end of the turn  -> reasoning (a call without its end tag never parses)
//             The tag without that line is prose at once. The undecided text is held back whole, so the hold is
//             bounded by the call's size (at most the turn's max_tokens) and leaves as reasoning when the turn ends.
// A block the limit cut before its close is all thinking. No chunking changes thinking or answer: a chunk that ends
// inside a UTF-8 sequence is held back to its last whole character (text::complete_prefix), so every delta is valid
// UTF-8; bytes the stream never completes leave as U+FFFD, as the detokenizer's own flush writes them.
class ThinkSplit {
  public:
    struct Out { std::string thinking, answer; };
    ThinkSplit(const Format& f, Think mode)
        : st_(!f.thinking() || mode == Think::off ? Answer : mode == Think::open ? Thinking : Start),
          open_(f.think_open), close_(f.think_close), call_(f.call_open), line_(f.call_line), call_end_(f.call_close) {}
    bool closed() const { return closed_; }  // a close tag was read
    bool thinking() const { return st_ == Thinking; }

    Out feed(const std::string& chunk) {
        carry_ += chunk;
        const size_t whole = text::complete_prefix(carry_);
        const std::string s = carry_.substr(0, whole);
        carry_.erase(0, whole);
        return take(s);
    }

    // cut_call (--truncated-call, the length limit ended the reply): a call still undecided inside the reasoning (its
    // tag and the start of its line, no end tag) is the answer's, where the Parser classifies it as a cut call;
    // false: it leaves as reasoning, as before. With a parser, the undecided call is one only when its bytes are a
    // cut call by the parser's own classification (Parser::terminal_cut: the one definition, under every mode);
    // anything else is reasoning.
    Out finish(bool cut_call = false, std::string* open = nullptr, const Parser* parser = nullptr) {
        Out o = take(text::lossy(carry_));
        carry_.clear();
        if (st_ == Thinking) {
            const size_t at = open_call(parser);
            if (open) *open = pend_.substr(at);  // the undecided call, "" if none, wherever it is served
            const size_t call = cut_call ? at : pend_.size();
            size_t end = call;
            while (end > 0 && is_ws(pend_[end - 1])) --end;
            emit(o, pend_.substr(0, end));
            o.answer += pend_.substr(call);
        } else if (st_ != Answer) o.answer += pend_;  // a partial tag (or an unfinished call) at the very end is text
        pend_.clear();
        st_ = Answer;
        return o;
    }

  private:
    Out take(const std::string& s) {
        Out o;
        if (st_ == Answer) { o.answer = s; return o; }
        pend_ += s;
        if (st_ == Start) {  // the reply opens the block itself, after whitespace, or it has none
            const size_t b = std::min(pend_.find_first_not_of(WS), pend_.size());
            const size_t n = std::min(open_.size(), pend_.size() - b);
            if (pend_.compare(b, n, open_, 0, n) != 0) {
                o.answer = std::move(pend_);
                pend_.clear();
                st_ = Answer;
                return o;
            }
            if (n < open_.size()) return o;  // undecided
            pend_.erase(0, b + n);
            st_ = Thinking;
        }
        if (st_ == Thinking) {
            const size_t c = pend_.find(close_);
            size_t call = std::string::npos, call_end = 0, hold = pend_.size();  // a call before the close; one undecided
            for (size_t k = call_.empty() ? std::string::npos : pend_.find(call_); k < c; k = pend_.find(call_, k + 1)) {
                const size_t b = std::min(pend_.find_first_not_of(WS, k + call_.size()), pend_.size());
                const size_t n = std::min(line_.size(), pend_.size() - b);
                if (pend_.compare(b, n, line_, 0, n) != 0) continue;  // the tag in prose
                const size_t e = n == line_.size() ? pend_.find(call_end_, b + n) : std::string::npos;
                if (e < c) {
                    call = k;
                    call_end = e + call_end_.size();
                } else if (c == std::string::npos) hold = k;  // neither end yet
                break;  // (a close before the call's end: prose that quoted a call)
            }
            if (call != std::string::npos) {
                size_t end = call;
                while (end > 0 && is_ws(pend_[end - 1])) --end;
                emit(o, pend_.substr(0, end));
                o.answer = pend_.substr(call, call_end - call);
                pend_.erase(0, call_end);
                st_ = AfterCall;
            } else if (c == std::string::npos) {  // hold trailing whitespace and a possible start of either tag
                size_t keep = std::min(hold, pend_.size() - std::max(partial(pend_, close_), partial(pend_, call_)));
                while (keep > 0 && is_ws(pend_[keep - 1])) --keep;
                emit(o, pend_.substr(0, keep));
                pend_.erase(0, keep);
                return o;
            } else {
                size_t end = c;
                while (end > 0 && is_ws(pend_[end - 1])) --end;
                emit(o, pend_.substr(0, end));
                close_at(c);
            }
        }
        while (st_ == AfterCall) {  // more calls, then the block's close tag, are not the answer's text
            const size_t b = std::min(pend_.find_first_not_of(WS), pend_.size());
            if (starts(b, close_)) {
                close_at(b);
            } else if (starts(b, call_)) {
                const size_t e = pend_.find(call_end_, b);
                if (e == std::string::npos) return o;  // undecided: held to the call's end
                o.answer += pend_.substr(0, e + call_end_.size());
                pend_.erase(0, e + call_end_.size());
            } else if (std::max(partial(pend_, close_), partial(pend_, call_)) == pend_.size() - b) {
                return o;  // undecided: whitespace, or the start of either tag
            } else {
                st_ = Answer;
            }
        }
        while (st_ == AfterClose) {
            for (; sep_ > 0 && !pend_.empty() && pend_[0] == '\n'; --sep_) pend_.erase(0, 1);
            if (starts(0, close_)) close_at(0);  // a repeated close
            else if (partial(pend_, close_) == pend_.size()) return o;  // undecided: nothing yet, or a close forming
            else st_ = Answer;
        }
        o.answer += pend_;
        pend_.clear();
        return o;
    }
    bool starts(size_t at, const std::string& tag) const { return !tag.empty() && pend_.compare(at, tag.size(), tag) == 0; }
    // where the undecided call of take() starts in pend_ (the first call tag followed, after whitespace, by what is
    // there of its line), pend_.size() if none. With a parser: the first such tag whose bytes to the end are a cut
    // call (terminal_cut puts the cut at the tag).
    size_t open_call(const Parser* parser) const {
        for (size_t k = call_.empty() ? std::string::npos : pend_.find(call_); k != std::string::npos;
             k = pend_.find(call_, k + 1)) {
            const size_t b = std::min(pend_.find_first_not_of(WS, k + call_.size()), pend_.size());
            const size_t n = std::min(line_.size(), pend_.size() - b);
            // the tag begins a line (a tag inside a sentence is quoted); n == 0: the tag ends the reply (after
            // whitespace): nothing of a call's line is there, it is reasoning
            size_t j = k;
            while (j > 0 && (pend_[j - 1] == ' ' || pend_[j - 1] == '\t')) --j;
            // (the whitespace before a held tag is held with it: j == 0 is the start of the block only when
            // no reasoning went out before)
            const bool line = j == 0 ? !started_ : pend_[j - 1] == '\n';
            if (line && n > 0 && pend_.compare(b, n, line_, 0, n) == 0 &&
                (!parser || parser->terminal_cut(pend_.substr(k)) == 0))
                return k;
        }
        return pend_.size();
    }
    void close_at(size_t at) {  // the close tag at pend_[at]: what follows it is the answer, after the separator
        pend_.erase(0, at + close_.size());
        closed_ = true;
        sep_ = 2;
        st_ = AfterClose;
    }

    enum { Start, Thinking, AfterCall, AfterClose, Answer } st_;
    bool closed_ = false, started_ = false;
    int sep_ = 0;  // newlines of the separator after the close tag still to drop
    std::string pend_, carry_;  // undecided text; the bytes of an incomplete trailing character
    const std::string open_, close_, call_, line_, call_end_;  // the template's tags (Format)
    static constexpr const char* WS = " \t\r\n";
    static bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
    // the length of the longest suffix of s that is a proper prefix of tag
    static size_t partial(const std::string& s, const std::string& tag) {
        if (tag.empty()) return 0;
        for (size_t k = std::min(s.size(), tag.size() - 1); k > 0; --k)
            if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
        return 0;
    }
    void emit(Out& o, std::string t) {
        if (!started_) t.erase(0, std::min(t.find_first_not_of(WS), t.size()));
        if (t.empty()) return;
        started_ = true;
        o.thinking += t;
    }
};

// A reply's generated text -> the writers' events: the thinking split, then the Parser on the answer. One thinking
// block at index 0 when the reply has reasoning (the parser's blocks then follow from 1); a template without a
// thinking block, or a prompt that closed it, runs the Parser alone, event for event as before.
class Reply {
  public:
    Reply(std::vector<Tool> tools, bool calls, const Format& f, Think mode, Dups dups = Dups::keep, Cut cut = Cut::raw)
        : split_(f, mode), parser_(std::move(tools), calls, f.family, dups, cut),
          split_on_(f.thinking() && mode != Think::off), cut_on_(cut != Cut::raw) {}

    std::vector<Event> feed(const std::string& s) { return split_on_ ? route(split_.feed(s)) : parser_.feed(s); }
    std::vector<Event> finish(Finish f) {
        std::vector<Event> ev;
        if (split_on_) {
            // --truncated-call: a call the length limit cut inside an unclosed thinking block is detected under
            // every mode. note / end hand it to the parser (a cut call); raw leaves it reasoning, as before the
            // rule, and records it here (the counter and the diagnosis file).
            std::string open;
            ev = route(split_.finish(cut_on_ && f == Finish::length, &open, &parser_));
            if (!cut_on_ && f == Finish::length) think_cut_ = std::move(open);
        }
        answer(ev, parser_.finish(f));
        return ev;
    }
    const std::string& rejected() const {
        return parser_.rejected().empty() && !think_cut_.empty() ? UNTERMINATED : parser_.rejected();
    }
    int dup_dropped() const { return parser_.dup_dropped(); }
    bool cut() const { return parser_.cut() || !think_cut_.empty(); }
    const std::string& cut_text() const { return parser_.cut() ? parser_.cut_text() : think_cut_; }
    const char* stop_reason() const { return parser_.stop_reason(); }

  private:
    std::vector<Event> route(const ThinkSplit::Out& o) {
        std::vector<Event> ev;
        if (!o.thinking.empty()) {
            if (!thought_) ev.push_back({Event::ThinkStart, 0, "", "", "", ""});
            thought_ = true;
            ev.push_back({Event::ThinkDelta, 0, o.thinking, "", "", ""});
        }
        if (thought_ && !stopped_ && !split_.thinking()) {  // closed, by its tag, a call or the end
            ev.push_back({Event::ThinkStop, 0, "", "", "", ""});
            stopped_ = true;
        }
        if (!o.answer.empty()) answer(ev, parser_.feed(o.answer));
        return ev;
    }
    void answer(std::vector<Event>& ev, std::vector<Event> more) {
        for (Event& e : more) {
            e.index += thought_ ? 1 : 0;
            ev.push_back(std::move(e));
        }
    }
    ThinkSplit split_;
    Parser parser_;
    const bool split_on_, cut_on_;
    bool thought_ = false, stopped_ = false;
    std::string think_cut_;  // raw: the call the length limit cut inside the thinking block (served as reasoning)
    inline static const std::string UNTERMINATED = "unterminated";
};

// a whole answer through the reply's split and parser: its blocks (the non-streaming writer and the warm)
inline std::vector<Block> blocks_of(Reply& r, const std::string& text, Finish f) {
    std::vector<Block> blocks;
    for (const Event& e : r.feed(text)) apply(blocks, e);
    for (const Event& e : r.finish(f)) apply(blocks, e);
    return blocks;
}

}  // namespace carthage::anthropic
