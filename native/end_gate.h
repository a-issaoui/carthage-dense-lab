// The end gate and its requirement ledger (FINAL_SPEC 2026-11-22, stage 1a; register row "the end gate", G791): what
// one /v1/messages request's history says about the current user turn, and the one block the server may feed when the
// model ends the turn (C1, its own stop after an edit) or when the repeat guard would end it (C2). Pure and
// host-testable, no engine and no I/O: build/anthropic_map drives it for tests/test_server_end_gate.py (op end_gate,
// rows as explicit input: the T0 replay's data), native/server_main.cpp under --end-gate on.
// The server sees the conversation, never the workspace: every sentence it writes states what the history shows.
//   turn      t0, the last user message with a text block that is no <system-reminder> and no tool_result; rows, runs,
//             markers, the edit epoch and the budgets count from it
//   run       a tool_use of a --run-tools tool with its one result, paired by result_calls (the id rule G629 and G707
//             share); cmd is its input's `command` string, else its canonical input without a top-level description
//   epoch     last_edit: the assistant message of the turn's last successful edit (am::last_edit, edited()'s rule)
//   marker    a block the server fed, as the client sends it back: "[Carthage end check: T n/B(, Rk)] " at a line start,
//             then the fixed first sentence of U, F or N, in an assistant message with a tool_use after that text
//   failing   the latest run after the epoch that ended with an error status, with a non-empty output that is more
//             than the client's exit-status line, not bound to a marker, whose error names the stated behaviour does
//             not name, and that no later run of the same cmd ended clean
//   fact (N1) a name on an error line of a failing output that an edit added, no edit removed and no successful edit
//             or read used in a path: a note on that result (a function of the history up to it: prefix-stable)
// Every row (the requirement list, stage 1b) comes from the caller; with none the gate states facts only (N, F, N1).
// Never throws: a body the mapping would refuse gives an empty ledger and no note (map_request names the fault).
#pragma once

#include <algorithm>
#include <cctype>
#include <cstring>
#include <cstddef>
#include <exception>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "anthropic_map.h"
#include "sha256.h"

namespace carthage::anthropic {

struct GateCfg {
    std::set<std::string> edit_tools = {"Edit", "MultiEdit", "NotebookEdit", "Write"}, readonly_tools = {"Read", "Glob", "Grep"};
    std::set<std::string> run_tools = {"Bash"};  // --run-tools
    bool followup = false;                       // --edit-evidence followup (G735), as last_edit() takes it
    int budget = 1;                              // --end-gate-budget: per trigger (stop, repeat), per turn
    size_t out_max = 1200;                       // --end-gate-out: bytes of a quoted output (a stated bound, H3)
    // the spec's 2.5 rule as the T0 replay applied it (M6, 2026-11-22): a word stays when its row-firing rate on failing
    // task-runs exceeds its rate on passing ones ("any" left: 0.28 passing > 0.22 failing); the seam's "universal"
    // input replaces the list
    std::vector<std::string> universal = {"whatever", "always", "never", "every", "each", "no", "none"};
};

enum class RowStatus { open, stale, shown, failed };
inline const char* status_name(RowStatus s) {
    return s == RowStatus::open ? "open" : s == RowStatus::stale ? "stale" : s == RowStatus::shown ? "shown" : "failed";
}
struct Row {
    int id = 0;                          // R{id}, the list's numbering
    std::string text;                    // verbatim
    std::vector<std::string> universal;  // the universal words it holds, in the order they first occur
    std::string error_name;              // its first error name (FooError, BarException) or ""
    bool error_word = false;             // error_name, or a whole word raise, raises, error or exception
    std::vector<std::string> literals;   // the rig's LITERAL matches, in order, distinct
    RowStatus status = RowStatus::open;
    bool spent = false;                  // a counted marker names R{id}
    std::vector<size_t> literal_runs;    // runs after the epoch holding a literal (evidence; never a suppressor in stage 1)
};
struct Run {
    size_t msg = 0, block = 0;            // the tool_result's position (the ResultNotes key)
    size_t call_msg = 0, call_block = 0;  // the tool_use's
    std::string cmd, out;
    bool is_error = false;
    bool bound = false;  // the first tool_use of an assistant message holding a counted marker
};
struct Fact { std::string token, path; };
enum class Trigger { stop, repeat };
struct Marker {
    Trigger t = Trigger::stop;
    int n = 0, of = 0, row = 0;  // row 0: rowless
    size_t msg = 0, block = 0, at = 0;  // the assistant message, its text block, the marker's offset in it
    char kind = 'U';                    // the template whose first sentence follows: U, F or N
};
struct Ledger {
    size_t t0 = 0;
    std::vector<Row> rows;
    std::vector<Run> runs;  // in history order, from t0
    long last_edit = -1;    // message index (am::last_edit from t0), -1 if none
    std::vector<std::string> edited_paths;  // path-like fields of the turn's successful edit calls, distinct, in order
    std::optional<size_t> failing, last_run;  // indices into runs
    std::optional<Fact> fact;                 // for failing
    std::vector<Marker> markers;              // counted markers from t0
    bool marker_unanswered = false;
    std::set<std::string> quoted;  // sha256 of each {out} a counted marker block quoted
};
enum class Pick { none, failed, universal, noedit };
inline const char* pick_name(Pick p) {
    return p == Pick::failed ? "failed" : p == Pick::universal ? "universal" : p == Pick::noedit ? "noedit" : "none";
}
struct Choice {
    Pick kind = Pick::none;
    int row = 0;
    std::optional<size_t> run;
};
struct FactNote { size_t msg, block; std::string text; };

// T0R's known-failure prefix (tools/t0_replay.py KNOWN_FAILURES[0]): a Bash output that is this line alone states an
// exit status and nothing else (grep's exit 1 on no match is behaviour, not a failure)
inline constexpr const char* kExitStatusLine = "Exit code";
inline const std::string kMarkHead = "[Carthage end check: ";
// the fixed first sentences after the marker: a marker counts only when one of them follows it
inline const std::string kFirstF = "This command, executed after the last edit, ended with an error status";
inline const std::string kFirstN = "The same reply was given";
inline const std::string kFilesLine = "\nFiles changed by edit calls in this session: ";

inline std::string clip(const std::string& out, size_t out_max);  // below: fact_of reads the clipped output

namespace gate {

inline bool word(unsigned char c) { return std::isalnum(c) || c == '_' || c >= 0x80; }  // \w (a UTF-8 byte: a letter)
inline bool ident_start(unsigned char c) { return std::isalpha(c) || c == '_'; }
inline bool ident(unsigned char c) { return std::isalnum(c) || c == '_'; }
inline std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}
inline std::string sha(const std::string& s) {
    Sha256 h;
    h.update(s.data(), s.size());
    return h.hex();
}

// [A-Za-z_][A-Za-z0-9_]*, as Python's finditer finds them, in order
inline std::vector<std::string> tokens(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        if (!ident_start((unsigned char)s[i])) { ++i; continue; }
        size_t j = i + 1;
        while (j < s.size() && ident((unsigned char)s[j])) ++j;
        out.push_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}
inline bool has_token(const std::string& s, const std::string& t) {
    for (size_t at = s.find(t); at != std::string::npos; at = s.find(t, at + 1)) {
        const bool left = at == 0 || !ident((unsigned char)s[at - 1]);
        const bool right = at + t.size() >= s.size() || !ident((unsigned char)s[at + t.size()]);
        if (left && right) return true;
    }
    return false;
}

// \b[A-Z][A-Za-z]*(?:Error|Exception)\b, in order
inline std::vector<std::string> error_names(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (!std::isupper((unsigned char)s[i]) || (i && word((unsigned char)s[i - 1]))) continue;
        size_t j = i + 1;
        while (j < s.size() && std::isalpha((unsigned char)s[j])) ++j;
        if (j < s.size() && word((unsigned char)s[j])) { i = j; continue; }
        const std::string w = s.substr(i, j - i);
        const auto ends = [&](const std::string& e) { return w.size() > e.size() && w.compare(w.size() - e.size(), e.size(), e) == 0; };
        if (ends("Error") || ends("Exception")) out.push_back(w);
        i = j;
    }
    return out;
}

// the first whole-word, case-insensitive occurrence of w (a word or a phrase) in s, npos if none
inline size_t find_word(const std::string& low, const std::string& w, size_t from = 0) {
    const std::string lw = lower(w);
    for (size_t at = low.find(lw, from); at != std::string::npos; at = low.find(lw, at + 1)) {
        const bool left = at == 0 || !word((unsigned char)low[at - 1]);
        const bool right = at + lw.size() >= low.size() || !word((unsigned char)low[at + lw.size()]);
        if (left && right) return at;
    }
    return std::string::npos;
}

// An error line: an error name, or one of the words compilers and runtimes use (a stated definition; English only,
// register R16)
inline bool error_line(const std::string& line) {
    static const char* const words[] = {"error", "cannot", "can't", "unable", "unresolved", "undefined", "undeclared",
                                        "not found", "no such", "does not exist"};
    if (!error_names(line).empty()) return true;
    const std::string low = lower(line);
    for (const char* w : words)
        if (find_word(low, w) != std::string::npos) return true;
    return false;
}

inline std::vector<std::string> lines(const std::string& s) {
    std::vector<std::string> out;
    for (size_t at = 0;;) {
        const size_t e = s.find('\n', at);
        out.push_back(s.substr(at, e == std::string::npos ? std::string::npos : e - at));
        if (e == std::string::npos) return out;
        at = e + 1;
    }
}

// the rig's LITERAL (research/n5/results/claude_backend/e2e1/e2e1.py):
//   -?\d+|"[^"]*"|'[^']*'|`[^`]*`|\w+\([^)]*\)   as Python's finditer, in order, distinct
inline std::vector<std::string> literals(const std::string& s) {
    std::vector<std::string> out;
    const auto add = [&](std::string x) { if (std::find(out.begin(), out.end(), x) == out.end()) out.push_back(std::move(x)); };
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        const size_t d = c == '-' ? i + 1 : i;
        if (d < s.size() && std::isdigit((unsigned char)s[d])) {
            size_t j = d;
            while (j < s.size() && std::isdigit((unsigned char)s[j])) ++j;
            add(s.substr(i, j - i));
            i = j;
            continue;
        }
        if (c == '"' || c == '\'' || c == '`') {
            const size_t e = s.find((char)c, i + 1);
            if (e != std::string::npos) {
                add(s.substr(i, e + 1 - i));
                i = e + 1;
                continue;
            }
        }
        if (word(c)) {
            size_t j = i;
            while (j < s.size() && word((unsigned char)s[j])) ++j;
            if (j < s.size() && s[j] == '(') {
                const size_t e = s.find(')', j + 1);
                if (e != std::string::npos) {
                    add(s.substr(i, e + 1 - i));
                    i = e + 1;
                    continue;
                }
            }
        }
        ++i;
    }
    return out;
}
// what a literal is looked for as in a command or an output: a quoted one without its quotes
inline std::string literal_value(const std::string& l) {
    if (l.size() >= 2 && (l[0] == '"' || l[0] == '\'' || l[0] == '`') && l.back() == l[0]) return l.substr(1, l.size() - 2);
    return l;
}

inline size_t utf8_back(const std::string& s, size_t n) {  // n moved back to a character boundary
    while (n > 0 && n < s.size() && ((unsigned char)s[n] & 0xC0) == 0x80) --n;
    return n;
}
inline size_t utf8_fwd(const std::string& s, size_t n) {
    while (n < s.size() && ((unsigned char)s[n] & 0xC0) == 0x80) ++n;
    return n;
}

// a result's text as the template receives it, without the is_error prefix ("" when it holds no text)
inline std::string result_text(const cj::Value& res) {
    if (!res.has("content")) return "";
    try {
        return text_of(res["content"], "\n", "");
    } catch (const std::exception&) {
        return "";
    }
}

// the user message's text (its text blocks joined, as the mapping joins them)
inline std::string message_text(const cj::Value& m) {
    if (!m.has("content")) return "";
    const cj::Value& c = m["content"];
    if (c.kind == cj::Value::Str) return c.str;
    std::string o;
    if (c.kind != cj::Value::Arr) return o;
    for (const cj::Value& b : c.arr)
        if (b.has("type") && b["type"].kind == cj::Value::Str && b["type"].str == "text" && b.has("text") &&
            b["text"].kind == cj::Value::Str)
            o += (o.empty() ? "" : "\n") + b["text"].str;
    return o;
}

// One call of the history with its paired result (result_calls: the id rule of G629 and G707)
struct Call {
    size_t msg = 0, block = 0, res_msg = 0, res_block = 0;
    const cj::Value* call = nullptr;
    const cj::Value* res = nullptr;  // null: no paired result (or an is_error the mapping refuses)
    bool error = false;
    const std::string& name() const { return (*call)["name"].str; }
    const cj::Value& input() const { return (*call)["input"]; }
    int ok() const { return res ? !error : -1; }  // 1 no error, 0 error, -1 unpaired
};
// The calls of the assistant messages from `from` on, in message then block order (the third consumer of the history
// walk stagnant() and cycles() make; register row R9 plans one shared walk)
inline std::vector<Call> calls(const cj::Value& b, size_t from) {
    std::vector<Call> out;
    const cj::Value& ms = b["messages"];
    const auto is = [](const cj::Value& v, const char* k, const char* want) {
        return v.has(k) && v[k].kind == cj::Value::Str && v[k].str == want;
    };
    for (size_t i = from; i < ms.arr.size(); ++i) {
        const cj::Value& x = ms.arr[i];
        if (!is(x, "role", "assistant") || !x.has("content") || x["content"].kind != cj::Value::Arr) continue;
        size_t u = i + 1, asst = 0;
        while (u < ms.arr.size() && is(ms.arr[u], "role", "system")) ++u;
        std::vector<std::pair<size_t, size_t>> pairs;
        if (u < ms.arr.size() && is(ms.arr[u], "role", "user")) pairs = result_calls(ms, u, &asst);
        const size_t none = (size_t)-1;
        std::vector<size_t> block(x["content"].arr.size(), none);
        for (const auto& pr : pairs) block[pr.first] = pr.second;
        size_t pos = 0;
        for (size_t k = 0; k < x["content"].arr.size(); ++k) {
            const cj::Value& call = x["content"].arr[k];
            if (!is(call, "type", "tool_use")) continue;
            const size_t p = pos++;
            if (!call.has("name") || call["name"].kind != cj::Value::Str || !call.has("input")) continue;
            Call c;
            c.msg = i;
            c.block = k;
            c.call = &call;
            if (block[p] != none) {
                const cj::Value& r = ms.arr[u]["content"].arr[block[p]];
                if (!r.has("is_error") || r["is_error"].kind == cj::Value::Bool) {
                    c.res = &r;
                    c.res_msg = u;
                    c.res_block = block[p];
                    c.error = r.has("is_error") && r["is_error"].b;
                }
            }
            out.push_back(c);
        }
    }
    return out;
}

// the string fields of a call's input whose key ends in "path" (no tool schema is assumed)
inline std::vector<std::string> paths_of(const cj::Value& in) {
    std::vector<std::string> out;
    if (in.kind != cj::Value::Obj) return out;
    for (const std::string& k : in.keys)
        if (k.size() >= 4 && k.compare(k.size() - 4, 4, "path") == 0 && in[k].kind == cj::Value::Str) out.push_back(in[k].str);
    return out;
}
// an edit's added text (new_string, content) or removed text (old_string), at the top level and in edits[]
inline std::string edit_text(const cj::Value& in, bool added) {
    std::string o;
    static const std::vector<std::string> add = {"new_string", "content"}, del = {"old_string"};
    const auto take = [&](const cj::Value& v) {
        if (v.kind != cj::Value::Obj) return;
        for (const std::string& k : added ? add : del)
            if (v.has(k) && v[k].kind == cj::Value::Str) o += v[k].str + "\n";
    };
    take(in);
    if (in.kind == cj::Value::Obj && in.has("edits") && in["edits"].kind == cj::Value::Arr)
        for (const cj::Value& e : in["edits"].arr) take(e);
    return o;
}

inline std::string cmd_of(const cj::Value& in) {
    if (in.kind == cj::Value::Obj && in.has("command") && in["command"].kind == cj::Value::Str) return in["command"].str;
    Value v = tmpl::from_json(in);
    if (v.kind == Value::Map)  // Claude Code's Bash `description` (a reworded one is the same command; R14)
        v.m->erase(std::remove_if(v.m->begin(), v.m->end(), [](const auto& kv) { return kv.first == "description"; }),
                   v.m->end());
    std::string s;
    tmpl::json_dump(s, v, false, -1, true, 0, true);
    return s;
}

// the user messages that start a turn: a text block that is no <system-reminder>, and no tool_result
inline bool turn_message(const cj::Value& m) {
    if (!m.has("role") || m["role"].kind != cj::Value::Str || m["role"].str != "user" || !m.has("content")) return false;
    const cj::Value& c = m["content"];
    static const std::string rem = "<system-reminder>";
    if (c.kind == cj::Value::Str) return c.str.compare(0, rem.size(), rem) != 0;
    if (c.kind != cj::Value::Arr) return false;
    bool text = false;
    for (const cj::Value& b : c.arr) {
        if (!b.has("type") || b["type"].kind != cj::Value::Str) continue;
        if (b["type"].str == "tool_result") return false;
        if (b["type"].str == "text" && b.has("text") && b["text"].kind == cj::Value::Str &&
            b["text"].str.compare(0, rem.size(), rem) != 0)
            text = true;
    }
    return text;
}

inline bool before(size_t m1, size_t b1, size_t m2, size_t b2) { return m1 < m2 || (m1 == m2 && b1 < b2); }

// The history walked once: the calls from message 0 and the runs among them
struct Walk {
    std::vector<Call> calls;
    std::vector<Run> runs;
};
inline Walk walk(const cj::Value& b, const GateCfg& cfg) {
    Walk w;
    w.calls = calls(b, 0);
    for (const Call& c : w.calls) {
        if (!cfg.run_tools.count(c.name()) || !c.res) continue;
        Run r;
        r.msg = c.res_msg;
        r.block = c.res_block;
        r.call_msg = c.msg;
        r.call_block = c.block;
        r.cmd = cmd_of(c.input());
        r.out = result_text(*c.res);
        r.is_error = c.error;
        w.runs.push_back(std::move(r));
    }
    return w;
}

// Where a name sits in an error message (the T0 replay's fix of N1, 2026-11-22: 9 of 11 notes on passing runs took
// prose words or words of echoed source lines). Structural, no language list:
//   quoted   the text of a '...', "..." or `...` span (an opening ' right after a word character is an apostrophe);
//   a file   a colon-separated field that is one word holding a '.' or a '/', as its stem (gcc's "main.c:1:10: fatal
//            error: shapes.h: No such file" names shapes); a location prefix is none (a field followed by an all-digit
//            field, "main.c:3:5:", or ending in "(digits", "src/a.ts(3,22)");
//   detail   on an indented line under the error line, the last word of its last colon-separated field when that
//            field has at most two words (javac's "  symbol:   variable shapes").
// The error line's own unquoted words, its last field included, are message text ("ValueError: invalid string").
inline void named_spans(const std::string& line, bool detail, std::vector<std::string>* out) {
    for (size_t i = 0; i < line.size(); ++i) {
        const char q = line[i];
        if (q != '\'' && q != '"' && q != '`') continue;
        if (q == '\'' && i && word((unsigned char)line[i - 1])) continue;
        const size_t e = line.find(q, i + 1);
        if (e == std::string::npos) break;
        // a name, a module or a path names something; a span with any other character is a quoted value (T0 run 2:
        // "Invalid path: 'a.b[1].c'" quotes the input, not a missing name)
        const std::string span = line.substr(i + 1, e - i - 1);
        if (std::all_of(span.begin(), span.end(), [](char c) {
                return std::isalnum((unsigned char)c) || c == '_' || c == '.' || c == '/' || c == '-';
            }))
            out->push_back(span);
        i = e;
    }
    std::vector<std::string> fields;
    for (size_t at = 0;;) {
        const size_t e = line.find(':', at);
        fields.push_back(line.substr(at, e == std::string::npos ? std::string::npos : e - at));
        if (e == std::string::npos) break;
        at = e + 1;
    }
    const auto split = [](const std::string& f) {
        std::vector<std::string> ws;
        for (size_t at = f.find_first_not_of(" \t"); at != std::string::npos; at = f.find_first_not_of(" \t", at)) {
            const size_t e = std::min(f.find_first_of(" \t", at), f.size());
            ws.push_back(f.substr(at, e - at));
            at = e;
        }
        return ws;
    };
    const auto digits = [&](const std::string& f) {
        const std::vector<std::string> ws = split(f);
        return ws.size() == 1 && std::all_of(ws[0].begin(), ws[0].end(), [](char c) { return std::isdigit((unsigned char)c); });
    };
    for (size_t k = 0; k < fields.size(); ++k) {
        const std::vector<std::string> ws = split(fields[k]);
        if (ws.size() != 1 || ws[0].find_first_of("./") == std::string::npos) continue;
        const size_t paren = ws[0].find('(');
        if ((k + 1 < fields.size() && digits(fields[k + 1])) ||
            (paren != std::string::npos && paren + 1 < ws[0].size() && std::isdigit((unsigned char)ws[0][paren + 1])))
            continue;  // a location: file:line, file(line,col)
        const size_t slash = ws[0].find_last_of('/');
        const std::string base = ws[0].substr(slash == std::string::npos ? 0 : slash + 1);
        const std::string stem = base.substr(0, base.find('.'));
        if (!stem.empty()) out->push_back(stem);
    }
    if (detail && fields.size() > 1) {
        const std::vector<std::string> ws = split(fields.back());
        if (!ws.empty() && ws.size() <= 2) out->push_back(ws.back());
    }
}

// The name fact of run r (2.5), its turn starting at t0: a token named in an error message of r's output (named_spans
// of an error line and of the indented lines under it; a line found in an edit's added text or a read result is
// echoed source and skipped) that an edit before r added, that no edit before r removed and that no successful edit
// or read before r had in a path; never an error name (an exception's type is the message's kind, not a name it lacks)
inline std::optional<Fact> fact_of(const cj::Value& b, const Walk& w, const Run& r, size_t t0, const GateCfg& cfg) {
    if (!r.is_error) return std::nullopt;
    std::map<std::string, std::string> added;  // token -> the path of the first edit that added it
    std::set<std::string> removed, used;
    std::vector<std::string> source;  // the added texts and the read results before r
    for (const Call& c : w.calls) {
        if (c.msg < t0 || !before(c.msg, c.block, r.call_msg, r.call_block)) continue;
        const bool edit = cfg.edit_tools.count(c.name()) > 0;
        if (edit)
            for (std::string& t : tokens(edit_text(c.input(), false))) removed.insert(std::move(t));
        if (c.ok() != 1 || (!edit && !cfg.readonly_tools.count(c.name()))) continue;
        const std::vector<std::string> ps = paths_of(c.input());
        for (const std::string& p : ps)
            for (std::string& t : tokens(p)) used.insert(std::move(t));
        if (edit) {
            source.push_back(edit_text(c.input(), true));
            for (std::string& t : tokens(source.back())) added.emplace(std::move(t), ps.empty() ? c.name() : ps[0]);
        } else {
            source.push_back(result_text(*c.res));
        }
    }
    // a source frame's gutter ("    5 |     code", gcc and clang) is no part of the line it shows
    const auto ungutter = [](const std::string& line) {
        size_t i = line.find_first_not_of(" \t");
        if (i == std::string::npos) return line;
        while (i < line.size() && std::isdigit((unsigned char)line[i])) ++i;
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        return i < line.size() && line[i] == '|' ? line.substr(i + 1) : line;
    };
    const auto echo = [&](const std::string& line) {
        const size_t a = line.find_first_not_of(" \t\r"), e = line.find_last_not_of(" \t\r");
        if (a == std::string::npos) return true;  // blank: nothing named
        const std::string s = line.substr(a, e + 1 - a);
        return std::any_of(source.begin(), source.end(), [&](const std::string& x) { return x.find(s) != std::string::npos; });
    };
    std::vector<std::string> cand;  // the named tokens, in output order, distinct
    bool in_block = false;          // under an error line: its indented lines are its details
    for (const std::string& line : lines(clip(r.out, cfg.out_max))) {  // the clipped output: linear in out_max
        const bool indented = !line.empty() && (line[0] == ' ' || line[0] == '\t');
        const bool err = error_line(line);
        if (!err && !(in_block && indented)) {
            in_block = false;
            continue;
        }
        in_block = true;
        const std::string shown = ungutter(line);
        if (echo(shown)) continue;
        std::vector<std::string> spans;
        named_spans(shown, !err, &spans);
        for (const std::string& sp : spans)
            for (std::string& t : tokens(sp))
                if (t.size() >= 2 && error_names(t).empty() && std::find(cand.begin(), cand.end(), t) == cand.end())
                    cand.push_back(std::move(t));  // a one-character token is an index or a step, never a name
    }
    if (cand.empty()) return std::nullopt;
    std::vector<std::string> ok;
    for (const std::string& t : cand)
        if (added.count(t) && !removed.count(t) && !used.count(t)) ok.push_back(t);
    if (ok.empty()) return std::nullopt;
    // the texts before r: message t0 and each tool_result from t0 before r
    std::vector<std::string> texts;
    const cj::Value& ms = b["messages"];
    if (t0 < ms.arr.size()) texts.push_back(message_text(ms.arr[t0]));
    for (size_t i = t0; i <= r.msg && i < ms.arr.size(); ++i) {
        const cj::Value& m = ms.arr[i];
        if (!m.has("content") || m["content"].kind != cj::Value::Arr) continue;
        for (size_t k = 0; k < m["content"].arr.size(); ++k) {
            const cj::Value& blk = m["content"].arr[k];
            if (!before(i, k, r.msg, r.block) || !blk.has("type") || blk["type"].kind != cj::Value::Str ||
                blk["type"].str != "tool_result")
                continue;
            texts.push_back(result_text(blk));
        }
    }
    size_t best = 0, best_n = (size_t)-1;
    for (size_t k = 0; k < ok.size(); ++k) {  // fewest earlier texts, then longest, then first in the output
        size_t n = 0;
        for (const std::string& t : texts) n += has_token(t, ok[k]);
        if (n < best_n || (n == best_n && ok[k].size() > ok[best].size())) {
            best = k;
            best_n = n;
        }
    }
    return Fact{ok[best], added.at(ok[best])};
}

inline bool exit_only(const std::string& out) {
    const size_t a = out.find_first_not_of(" \t\r\n"), e = out.find_last_not_of(" \t\r\n");
    if (a == std::string::npos) return false;
    const std::string s = out.substr(a, e + 1 - a), head = std::string(kExitStatusLine) + " ";
    if (s.compare(0, head.size(), head) != 0 || s.size() == head.size()) return false;
    return std::all_of(s.begin() + (long)head.size(), s.end(), [](char c) { return std::isdigit((unsigned char)c); });
}

// A counted marker at offset `at` of text s (2.3): the head, the trigger, n/B, an optional row, then a first sentence
inline bool parse_marker(const std::string& s, size_t at, Marker* m) {
    if (s.compare(at, kMarkHead.size(), kMarkHead) != 0) return false;
    size_t p = at + kMarkHead.size();
    Marker r;
    if (s.compare(p, 5, "stop ") == 0) { r.t = Trigger::stop; p += 5; }
    else if (s.compare(p, 7, "repeat ") == 0) { r.t = Trigger::repeat; p += 7; }
    else return false;
    const auto num = [&](int* v) {
        const size_t a = p;
        while (p < s.size() && std::isdigit((unsigned char)s[p]) && p - a < 6) ++p;
        if (p == a || (p < s.size() && std::isdigit((unsigned char)s[p]))) return false;
        *v = std::stoi(s.substr(a, p - a));
        return true;
    };
    if (!num(&r.n) || s.compare(p, 1, "/") != 0) return false;
    ++p;
    if (!num(&r.of)) return false;
    if (s.compare(p, 3, ", R") == 0) {
        p += 3;
        if (!num(&r.row)) return false;
    }
    if (s.compare(p, 2, "] ") != 0) return false;
    p += 2;
    const std::string u = "Requirement R" + std::to_string(r.row) + ", word for word:";
    if (r.row && s.compare(p, u.size(), u) == 0) r.kind = 'U';
    else if (s.compare(p, kFirstF.size(), kFirstF) == 0) r.kind = 'F';
    else if (s.compare(p, kFirstN.size(), kFirstN) == 0) r.kind = 'N';
    else return false;
    r.at = at;
    *m = r;
    return true;
}

}  // namespace gate

// {out}: the output whole when it fits out_max bytes; else its first line, a count of the lines left out, and the tail
// on line boundaries (a tail line longer than the room left keeps its end). Every kept line is a substring of out.
inline std::string clip(const std::string& out, size_t out_max) {
    if (out.size() <= out_max) return out;
    std::string s = out;
    while (!s.empty() && s.back() == '\n') s.pop_back();
    if (s.size() <= out_max) return s;
    const std::vector<std::string> ls = gate::lines(s);
    if (ls.size() == 1) return s.substr(gate::utf8_fwd(s, s.size() - out_max));
    const std::string first = ls[0].substr(0, gate::utf8_back(ls[0], std::min(ls[0].size(), out_max / 2)));
    const size_t fixed = first.size() + 18 + std::to_string(ls.size()).size();  // + "\n[... N lines ...]\n"
    const size_t room = out_max > fixed ? out_max - fixed : 0;
    std::vector<std::string> tail;
    size_t used = 0;
    for (size_t k = ls.size() - 1; k >= 1; --k) {
        const size_t need = ls[k].size() + (tail.empty() ? 0 : 1);
        if (used + need > room) break;
        tail.insert(tail.begin(), ls[k]);
        used += need;
    }
    if (tail.empty()) {
        const std::string& last = ls.back();
        tail.push_back(last.substr(gate::utf8_fwd(last, last.size() - std::min(last.size(), room))));
    }
    std::string o = first + "\n[... " + std::to_string(ls.size() - 1 - tail.size()) + " lines ...]\n";
    for (size_t k = 0; k < tail.size(); ++k) o += (k ? "\n" : "") + tail[k];
    return o;
}
// {cmd}: whole when it fits out_max bytes, else its first line (cut there) and " [...]"
inline std::string cmd_slot(const std::string& cmd, size_t out_max) {
    if (cmd.size() <= out_max) return cmd;
    const std::string line = cmd.substr(0, cmd.find('\n'));
    return line.substr(0, gate::utf8_back(line, std::min(line.size(), out_max))) + " [...]";
}

inline size_t turn_start(const cj::Value& body) {
    if (!body.has("messages") || body["messages"].kind != cj::Value::Arr) return 0;
    const cj::Value& ms = body["messages"];
    for (size_t i = ms.arr.size(); i-- > 0;)
        if (gate::turn_message(ms.arr[i])) return i;
    return 0;
}

inline Row make_row(int id, const std::string& text, const GateCfg& cfg) {
    Row r;
    r.id = id;
    r.text = text;
    const std::string low = gate::lower(text);
    std::vector<std::pair<size_t, std::string>> found;
    // a universal word counts in lowercase, or capitalised where a sentence starts (the text's start, or after . ! ? or
    // : and spaces): elsewhere a capitalised form is a name of the code (T0 run 2: Python's None armed "none")
    const auto counts = [&](size_t at, const std::string& w) {
        if (text.compare(at, w.size(), w) == 0) return true;
        if (!std::isupper((unsigned char)text[at]) || text.compare(at + 1, w.size() - 1, w, 1, w.size() - 1) != 0) return false;
        size_t p = at;
        while (p > 0 && (text[p - 1] == ' ' || text[p - 1] == '\t' || text[p - 1] == '\n')) --p;
        return p == 0 || (p < at && std::strchr(".!?:", text[p - 1]) != nullptr);
    };
    for (const std::string& w : cfg.universal) {
        if (w.empty()) continue;
        const std::string lw = gate::lower(w);
        for (size_t at = gate::find_word(low, lw); at != std::string::npos;
             at = gate::find_word(low, lw, at + 1)) {
            if (counts(at, lw)) {
                found.emplace_back(at, w);
                break;
            }
        }
    }
    std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (auto& f : found) r.universal.push_back(std::move(f.second));
    const std::vector<std::string> names = gate::error_names(text);
    r.error_name = names.empty() ? "" : names[0];
    r.error_word = !r.error_name.empty();
    for (const char* w : {"raise", "raises", "error", "exception"}) r.error_word = r.error_word || gate::find_word(low, w) != std::string::npos;
    r.literals = gate::literals(text);
    return r;
}

// The U bound-call criterion (2.6; a metric and the T1 rule, never a suppressor): 1 when the bound command holds two
// distinct literals of the row, or one and the row's error name; 0 when not; -1 (n/a) when the row has no literal
inline int u_criterion(const Row& r, const std::string& cmd) {
    if (r.literals.empty()) return -1;
    int n = 0;
    for (const std::string& l : r.literals) {
        const std::string v = gate::literal_value(l);
        n += !v.empty() && cmd.find(v) != std::string::npos;
    }
    return n >= 2 || (n == 1 && !r.error_name.empty() && gate::has_token(cmd, r.error_name)) ? 1 : 0;
}

namespace gate {

// the {out} a counted marker block quoted, parsed back (2.3 `quoted`): after its "$ {cmd}" line (the longest run's
// cmd that matches there, else the line), up to the fixed text that follows {out} in F or N
inline std::optional<std::string> quoted_out(const std::string& s, const Marker& m, const std::vector<Run>& runs,
                                             size_t out_max) {
    const size_t d = s.find("\n$ ", m.at);
    if (d == std::string::npos || m.kind == 'U') return std::nullopt;
    const size_t st = d + 1;
    size_t os = std::string::npos;
    for (const Run& r : runs) {
        const std::string q = "$ " + cmd_slot(r.cmd, out_max) + "\n";
        if (s.compare(st, q.size(), q) == 0 && (os == std::string::npos || st + q.size() > os)) os = st + q.size();
    }
    if (os == std::string::npos) {
        const size_t nl = s.find('\n', st);
        if (nl == std::string::npos) return std::nullopt;
        os = nl + 1;
    }
    size_t e;
    if (m.kind == 'F') {
        e = s.rfind(kFilesLine);
    } else {
        e = s.rfind("\nThen: the file edit");
        if (e != std::string::npos && m.row) e = s.rfind("\nRequirement R" + std::to_string(m.row) + ", word for word: ", e);
        if (e != std::string::npos && e > 0) {
            const size_t f = s.rfind("\nThe name \"", e - 1);
            if (f != std::string::npos && f + 1 >= os &&
                s.substr(f, e - f).find("\" in this error is in text an edit inserted (to ") != std::string::npos)
                e = f;
        }
    }
    if (e == std::string::npos || e < os) return std::nullopt;
    return s.substr(os, e - os);
}

}  // namespace gate

inline std::string fact_text(const Fact& f) {
    return "The name \"" + f.token + "\" in this error is in text an edit inserted (to " + f.path +
           "); no successful file edit or file opening in this session used a path containing \"" + f.token + "\".";
}

// The ledger of one request's history (2.3); rows: (id, text) of the turn's requirement list
inline Ledger ledger(const cj::Value& b, const std::vector<std::pair<int, std::string>>& rows, const GateCfg& cfg) {
    Ledger l;
    try {
        if (!b.has("messages") || b["messages"].kind != cj::Value::Arr) return {};
        const cj::Value& ms = b["messages"];
        l.t0 = turn_start(b);
        l.last_edit = last_edit(b, cfg.edit_tools, cfg.readonly_tools, cfg.followup, l.t0);
        const gate::Walk w = gate::walk(b, cfg);
        for (const Run& r : w.runs)
            if (r.call_msg >= l.t0) l.runs.push_back(r);
        for (const gate::Call& c : w.calls)
            if (c.msg >= l.t0 && c.ok() == 1 && cfg.edit_tools.count(c.name()))
                for (std::string& p : gate::paths_of(c.input()))
                    if (std::find(l.edited_paths.begin(), l.edited_paths.end(), p) == l.edited_paths.end())
                        l.edited_paths.push_back(std::move(p));
        for (const auto& [id, text] : rows) l.rows.push_back(make_row(id, text, cfg));
        // counted markers: one per assistant message, the first; the message has a tool_use after its text block
        long last_asst = -1;
        for (size_t i = l.t0; i < ms.arr.size(); ++i) {
            const cj::Value& x = ms.arr[i];
            if (!x.has("role") || x["role"].kind != cj::Value::Str || x["role"].str != "assistant") continue;
            last_asst = (long)i;
            if (!x.has("content") || x["content"].kind != cj::Value::Arr) continue;
            const auto& c = x["content"].arr;
            long last_use = -1;
            for (size_t k = 0; k < c.size(); ++k)
                if (c[k].has("type") && c[k]["type"].kind == cj::Value::Str && c[k]["type"].str == "tool_use") last_use = (long)k;
            bool found = false;
            for (size_t k = 0; (long)k < last_use && !found; ++k) {
                if (!c[k].has("type") || c[k]["type"].kind != cj::Value::Str || c[k]["type"].str != "text" ||
                    !c[k].has("text") || c[k]["text"].kind != cj::Value::Str)
                    continue;
                const std::string& s = c[k]["text"].str;
                for (size_t at = 0;;) {  // each line start
                    Marker m;
                    if (gate::parse_marker(s, at, &m)) {
                        m.msg = i;
                        m.block = k;
                        l.markers.push_back(m);
                        found = true;
                        break;
                    }
                    const size_t nl = s.find('\n', at);
                    if (nl == std::string::npos) break;
                    at = nl + 1;
                }
            }
            if (!found) continue;
            for (size_t k = 0; k < c.size(); ++k) {  // the bound run: the message's first tool_use, if it is a run
                if (!c[k].has("type") || c[k]["type"].kind != cj::Value::Str || c[k]["type"].str != "tool_use") continue;
                for (Run& r : l.runs)
                    if (r.call_msg == i && r.call_block == k) r.bound = true;
                break;
            }
        }
        if (last_asst >= 0 && !l.markers.empty() && l.markers.back().msg == (size_t)last_asst) {
            l.marker_unanswered = true;
            for (size_t j = (size_t)last_asst + 1; j < ms.arr.size() && l.marker_unanswered; ++j) {
                const cj::Value& m = ms.arr[j];
                if (!m.has("content") || m["content"].kind != cj::Value::Arr) continue;
                for (const cj::Value& blk : m["content"].arr)
                    if (blk.has("type") && blk["type"].kind == cj::Value::Str && blk["type"].str == "tool_result")
                        l.marker_unanswered = false;
            }
        }
        for (const Marker& m : l.markers) {
            const std::string& s = ms.arr[m.msg]["content"].arr[m.block]["text"].str;
            if (const auto out = gate::quoted_out(s, m, l.runs, cfg.out_max)) l.quoted.insert(gate::sha(*out));
        }
        // statuses (reporting only in stage 1), spent, literal evidence
        const auto after = [&](const Run& r) { return l.last_edit < 0 || (long)r.call_msg > l.last_edit; };
        for (Row& row : l.rows) {
            const Run* bound = nullptr;
            for (const Marker& m : l.markers) {
                if (m.row != row.id) continue;
                row.spent = true;
                for (const Run& r : l.runs)
                    if (r.bound && r.call_msg == m.msg) bound = &r;
            }
            row.status = !bound ? RowStatus::open
                       : !after(*bound) ? RowStatus::stale
                       : bound->is_error && !row.error_word ? RowStatus::failed : RowStatus::shown;
            for (size_t k = 0; k < l.runs.size(); ++k) {
                if (!after(l.runs[k])) continue;
                for (const std::string& lit : row.literals) {
                    const std::string v = gate::literal_value(lit);
                    if (!v.empty() && (l.runs[k].cmd.find(v) != std::string::npos || l.runs[k].out.find(v) != std::string::npos)) {
                        row.literal_runs.push_back(k);
                        break;
                    }
                }
            }
        }
        if (!l.runs.empty()) l.last_run = l.runs.size() - 1;
        // failing (2.5): the stated behaviour is message t0, the rows and the successful readonly results before the run
        const std::string t0text = l.t0 < ms.arr.size() ? gate::message_text(ms.arr[l.t0]) : "";
        for (size_t k = l.runs.size(); k-- > 0;) {
            const Run& r = l.runs[k];
            if (!after(r)) break;
            if (!r.is_error || r.out.empty() || r.bound || gate::exit_only(r.out)) continue;
            bool stated = false;
            for (const std::string& name : gate::error_names(r.out)) {
                stated = stated || gate::has_token(t0text, name);
                for (const Row& row : l.rows) stated = stated || gate::has_token(row.text, name);
                for (const gate::Call& c : w.calls)
                    if (!stated && c.msg >= l.t0 && c.ok() == 1 && cfg.readonly_tools.count(c.name()) &&
                        gate::before(c.msg, c.block, r.call_msg, r.call_block))
                        stated = gate::has_token(gate::result_text(*c.res), name);
            }
            if (stated) continue;
            bool clean = false;
            for (size_t j = k + 1; j < l.runs.size(); ++j) clean = clean || (l.runs[j].cmd == r.cmd && !l.runs[j].is_error);
            if (clean) continue;
            l.failing = k;
            break;
        }
        if (l.failing) l.fact = gate::fact_of(b, w, l.runs[*l.failing], l.t0, cfg);
    } catch (const std::exception&) {  // as stagnant(): map_request names the fault
        return {};
    }
    return l;
}

inline std::optional<Fact> name_fact(const cj::Value& body, const Ledger& l, size_t run, const GateCfg& cfg) {
    try {
        return gate::fact_of(body, gate::walk(body, cfg), l.runs.at(run), l.t0, cfg);
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

inline int markers_of(const Ledger& l, Trigger t) {
    return (int)std::count_if(l.markers.begin(), l.markers.end(), [&](const Marker& m) { return m.t == t; });
}

// 2.6: C1 (stop) names a universal row only, and only after an edit; C2 (repeat) names the file change with no edit
// (N), the failing run after one (F). None past the trigger's budget or while a fed block has no answer yet.
inline Choice choose(const Ledger& l, Trigger t, const GateCfg& cfg) {
    Choice c;
    if (l.marker_unanswered || markers_of(l, t) >= cfg.budget) return c;
    if (t == Trigger::stop) {
        if (l.last_edit < 0) return c;
        for (const bool need_error : {true, false}) {
            for (const Row& r : l.rows) {
                if (r.universal.empty() || r.spent || (r.status != RowStatus::open && r.status != RowStatus::stale) ||
                    (need_error && !r.error_word) || (c.row && c.row < r.id))
                    continue;
                c = {Pick::universal, r.id, std::nullopt};
            }
            if (c.row) return c;
        }
        return c;
    }
    if (l.last_edit < 0) {
        const std::optional<size_t> run = l.failing ? l.failing : l.last_run;
        if (!run) return c;  // nothing to quote: the guard ends the turn as before the gate
        c = {Pick::noedit, 0, run};
        for (const Row& r : l.rows)
            if (!r.spent && (!c.row || r.id < c.row)) c.row = r.id;
        return c;
    }
    if (l.failing && !l.quoted.count(gate::sha(clip(l.runs[*l.failing].out, cfg.out_max))))
        return {Pick::failed, 0, l.failing};
    return c;
}

// The block (2.6) without the call opening; repeats: {r}, the identical answers so far
inline std::string gate_text(const Ledger& l, const Choice& c, Trigger t, const GateCfg& cfg, int repeats) {
    if (c.kind == Pick::none) return "";
    const Row* row = nullptr;
    for (const Row& r : l.rows)
        if (r.id == c.row) row = &r;
    const std::string k = std::to_string(c.row);
    const std::string mark = kMarkHead + (t == Trigger::stop ? "stop " : "repeat ") + std::to_string(markers_of(l, t) + 1) +
                             "/" + std::to_string(cfg.budget) + (row ? ", R" + k : "") + "] ";
    const std::string said = row ? "Requirement R" + k + ", word for word: \"" + row->text + "\"" : "";
    if (c.kind == Pick::universal) {
        if (!row) return "";
        std::string words;
        for (const std::string& w : row->universal) words += (words.empty() ? "\"" : ", \"") + w + "\"";
        return mark + said + "\nIts words " + words + " cover more than one case.\n" +
               "Then: one command that runs the changed code on inputs that differ in what those words range over, "
               "including one input that combines two of its conditions" +
               (row->error_word ? " and one whose required result is the error it states" : "") +
               ", printing each input beside its raw result. If this needs a new file, place it where the project's build "
               "and tests do not load it, and erase it after.";
    }
    if (!c.run) return "";  // failed and noedit always name a run (choose)
    const size_t at = *c.run;
    const Run& r = l.runs.at(at);
    const bool is_failing = l.failing == at;
    const std::string quote = "\n$ " + cmd_slot(r.cmd, cfg.out_max) + "\n" + clip(r.out, cfg.out_max) + "\n";
    const std::string fact = is_failing && l.fact ? fact_text(*l.fact) + "\n" : "";
    if (c.kind == Pick::failed) {
        std::string files;
        for (const std::string& p : l.edited_paths) files += (files.empty() ? "" : ", ") + p.substr(p.find_last_of('/') + 1);
        return mark + kFirstF + ", and no later execution of the same command ended without one:" + quote.substr(0, quote.size() - 1) +
               kFilesLine + files + ".\n" + fact +
               "Then: one command that shows which is wrong: the command, the reading of the request, or the code "
               "(including a file the code needs).";
    }
    return mark + kFirstN + " " + std::to_string(repeats) + " times and no file has been changed in this session. " +
           (is_failing ? "A command executed in this session that ended with an error status, and its output:"
                       : "The last command and its output:") +
           quote + fact +
           (row ? said + "\nThen: the file edit this requirement needs, not another look at the same output."
                : "Then: the file edit the request needs, not another look at the same output.");
}

// N1 (2.5): the fact sentence on every result of a failing run at which it holds, each from its own turn's start (a
// function of the messages up to the result: the prompt of one request stays a byte prefix of the next). Appended
// after the stagnation notes already in `notes`, as stagnation_notes() joins its two.
inline std::vector<FactNote> fact_notes(const cj::Value& b, const GateCfg& cfg, ResultNotes& notes) {
    std::vector<FactNote> out;
    try {
        if (!b.has("messages") || b["messages"].kind != cj::Value::Arr) return {};
        const cj::Value& ms = b["messages"];
        const gate::Walk w = gate::walk(b, cfg);
        std::vector<size_t> t0_at(ms.arr.size() + 1, 0);  // the turn start of the messages before index i
        for (size_t i = 0; i < ms.arr.size(); ++i) t0_at[i + 1] = gate::turn_message(ms.arr[i]) ? i : t0_at[i];
        for (const Run& r : w.runs) {
            if (!r.is_error) continue;
            const size_t t0 = t0_at[r.msg];
            if (r.call_msg < t0) continue;
            if (const auto f = gate::fact_of(b, w, r, t0, cfg)) out.push_back({r.msg, r.block, fact_text(*f)});
        }
    } catch (const std::exception&) {
        return {};
    }
    for (const FactNote& f : out) {
        std::string& n = notes[{f.msg, f.block}];
        n += (n.empty() ? "" : " ") + f.text;
    }
    return out;
}

}  // namespace carthage::anthropic
