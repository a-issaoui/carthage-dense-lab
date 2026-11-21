// N5 G707, the stagnation note of POST /v1/messages (research/n5/plans/2026-11-20_g707_stagnation_note.md): which tool
// results of a conversation repeat an earlier call and its result with nothing new tried between the two, and the
// sentence the server appends to them in the rendered prompt (map_request's `notes`). Pure and host-testable:
// build/anthropic_map drives it for tests/test_server_stagnation.py, native/server_main.cpp under --stagnation-note.
// The server sees the conversation, never the workspace: the rule proves "nothing new was tried", not "nothing
// changed", and the note says only that.
//
// Rule D2. The calls are the tool_use blocks of the assistant messages, in message then block order.
//   key      the tool's name and its input through the server's JSON writer, keys sorted at every depth
//   result   paired by result_order's id rule, all or nothing per user message (result_calls); a call of a message
//            that fails the rule has no result
//   payload  is_error and the content as the client sent it, complete, compared byte for byte; the cache_control of
//            a content block is left out (Claude Code moves its markers between requests, and the note of a result
//            must not depend on the request that carries it)
//   Call j is stagnant if an earlier call i has the same key and an equal payload, and between i and j there is
//     (a) no successful call (a result that is no error) of an edit tool, and
//     (b) no call of a tool outside the readonly tools whose key first appears after i.
//   n = the number of such earlier calls + 1.
// As computed: a barrier is a call that is (a), or the first appearance of a key of a tool in neither list; i counts
// when it is at or after the last barrier before j. An edit tool is governed by (a) alone (a failed edit is no
// barrier); an edit-tool call with no paired result is a barrier (unknown outcome: fewer notes, never more).
// One walk: per (key, payload) the count of its calls since the last barrier, found by hash and confirmed by byte
// equality on a hash match only; a barrier empties the table and keeps its own call. Each payload is serialised,
// hashed and compared once, whatever the number of earlier occurrences, and each call finds its result in one lookup.
// The verdict on a result depends on the messages up to it only, so the prompt of one request stays a byte prefix
// of the next one's. Never throws: a body the mapping would refuse gets no note (map_request names the fault).
#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "anthropic_map.h"

namespace carthage::anthropic {

struct Stagnant {  // one result that gets a note
    size_t msg, block;  // the tool_result's message and block index, as the client sent them
    int n;              // the occurrence number: 2 at the first repeat
};

// The three texts by n. N5 G707, measured on the D2 replay of 17 E2E-2 rows (research/n5/results/n37/stagnation_t0,
// the plan's table): a second occurrence is in 6 passing runs, so it gets the fact alone; a third in none (10 failing
// runs), so it gets the directive; from the fourth the count (2 failing runs reach 8).
inline int stagnation_level(int n) { return std::min(n, 4) - 1; }  // 1, 2, 3: the counter's label
inline std::string stagnation_note(int n) {
    std::string s = "[Same call and same result as before; no file was edited and no new command was run between them.]";
    if (n >= 3) s += " Do something different: edit, run another check, or say what blocks you.";
    if (n >= 4) s += " This is repeat " + std::to_string(n - 1) + ".";
    return s;
}

// The stagnant results of a Messages body that carry a text (a string content, or a list with a text block: the note
// is that result's last text; a result with no text block is compared and listed nowhere), in call order.
// compared (tests: the seam's "compared"): the payload bytes handed to a byte comparison, the detector's cost in
// bytes; steps (the seam's "steps"): the id and result lookups of the pairing, its cost in calls.
inline std::vector<Stagnant> stagnant(const cj::Value& b, const std::set<std::string>& edit_tools,
                                      const std::set<std::string>& readonly_tools, size_t* compared = nullptr,
                                      size_t* steps = nullptr) {
    std::vector<Stagnant> out;
    try {
        if (!b.has("messages") || b["messages"].kind != cj::Value::Arr) return {};
        const cj::Value& ms = b["messages"];
        const auto is = [](const cj::Value& v, const char* k, const char* want) {
            return v.has(k) && v[k].kind == cj::Value::Str && v[k].str == want;
        };
        struct Count { const std::string* key; std::string payload; int n; };
        std::map<size_t, std::vector<Count>> counts;  // hash of (key, payload) -> the calls since the last barrier
        std::set<std::string> keys;                   // every key called so far (a Count points into it)
        for (size_t i = 0; i < ms.arr.size(); ++i) {
            const cj::Value& x = ms.arr[i];
            if (!is(x, "role", "assistant") || !x.has("content") || x["content"].kind != cj::Value::Arr) continue;
            size_t u = i + 1, asst = 0;  // the message that answers these calls: the next one that is no system message
            while (u < ms.arr.size() && is(ms.arr[u], "role", "system")) ++u;
            std::vector<std::pair<size_t, size_t>> pairs;
            if (u < ms.arr.size() && is(ms.arr[u], "role", "user")) pairs = result_calls(ms, u, &asst, steps);
            const size_t none = (size_t)-1;
            // call position -> its result's block index in ms[u]: one lookup per call, whatever their number
            std::vector<size_t> block(x["content"].arr.size(), none);
            for (const auto& pr : pairs) block[pr.first] = pr.second;
            size_t pos = 0;  // among the tool_use blocks, as result_calls counts them
            for (const cj::Value& call : x["content"].arr) {
                if (!is(call, "type", "tool_use")) continue;
                const size_t p = pos++;
                if (!call.has("name") || call["name"].kind != cj::Value::Str || !call.has("input")) continue;
                const std::string& name = call["name"].str;
                std::string key = quote(name);
                tmpl::json_dump(key, tmpl::from_json(call["input"]), false, -1, true, 0, true);
                const auto ins = keys.insert(std::move(key));  // .second: this key's first appearance
                const std::string* const kp = &*ins.first;
                if (steps) ++*steps;
                const cj::Value* res = block[p] != none ? &ms.arr[u]["content"].arr[block[p]] : nullptr;
                bool error = false, text = false;
                std::string payload;
                size_t h = 0, hit = 0;  // the hash of (key, payload) and its entry's index in counts[h]
                if (res && res->has("is_error")) {
                    if ((*res)["is_error"].kind != cj::Value::Bool) res = nullptr;  // refused by the mapping
                    else error = (*res)["is_error"].b;
                }
                if (res) {
                    payload = error ? "E" : "R";
                    if (res->has("content")) {
                        Value c = tmpl::from_json((*res)["content"]);
                        text = c.kind == Value::Str;
                        if (c.kind == Value::Lst)
                            for (Value& blk : *c.l) {
                                if (blk.kind != Value::Map) continue;
                                const Value* t = blk.find("type");
                                text = text || (t && t->kind == Value::Str && t->s == "text");
                                blk.m->erase(std::remove_if(blk.m->begin(), blk.m->end(),
                                                            [](const auto& kv) { return kv.first == "cache_control"; }),
                                             blk.m->end());
                            }
                        payload += dump(c, true);
                    }
                    h = std::hash<std::string>()(payload);
                    h ^= std::hash<const std::string*>()(kp) + 0x9e3779b9u + (h << 6) + (h >> 2);
                    std::vector<Count>& slot = counts[h];
                    for (; hit < slot.size(); ++hit) {  // byte equality only here, on a hash match
                        if (slot[hit].key != kp || slot[hit].payload.size() != payload.size()) continue;
                        if (compared) *compared += payload.size();
                        if (slot[hit].payload == payload) break;
                    }
                    if (hit == slot.size()) slot.push_back({kp, std::move(payload), 0});
                    const int n = ++slot[hit].n;
                    if (n > 1 && text) out.push_back({u, block[p], n});
                }
                // (a): a successful edit, and with no paired result the outcome is unknown: an edit;
                // (b): the first appearance of a command
                const bool barrier = edit_tools.count(name) ? !(res && error) : !readonly_tools.count(name) && ins.second;
                if (barrier) {  // nothing before it counts any more; the barrier's own call does, once
                    std::vector<Count> own;
                    if (res) own.push_back({kp, std::move(counts[h][hit].payload), 1});
                    counts.clear();
                    if (res) counts[h] = std::move(own);
                }
            }
        }
    } catch (const std::exception&) {  // a value the writer cannot hold (an integer outside 64 bits): map_request refuses it
        return {};
    }
    return out;
}

// N5 G765, the cycle note (--stagnation-cycle on; research/n5/results/n37/t0_ledger/prediction.md, rule D2'): rule D2
// above compares one call with its result; a model that alternates between two commands whose output differs each
// time, or that meets a new command on the way (a barrier under (b)), repeats whole answers without a directive.
//   answer   an assistant message with at least one tool call; its signature is its calls' keys, in order (results
//            are not compared); an assistant message with no call empties the window
//   edit     an answer with a successful call of an edit tool (or one with no paired result: unknown outcome, fewer
//            notes, never more) ends the epoch: the answers after it are a new one
//   A cycle of period k (2 to 8, the smallest that holds) ends at answer t when the signatures of the last k answers
//   equal those of the k before them and the last k are all inside the epoch. The first cycle of an epoch gets the
//   sentence, on the result of the last call of answer t (in call order) whose result carries a text; later ones
//   none (one sentence per epoch).
// Measured on 622 recorded task-runs: 23 fire, all failing (timeouts), none passing; k = 2 covers the 23.
// As rule D2, the verdict depends on the messages up to the result only, and the sentence says what the server saw.
struct Cycle {
    size_t msg, block;  // the tool_result that carries the sentence, as the client sent it
    int k;              // the period, in answers
    std::string first;  // the first call of the repeated block: its tool and its input, capped
};

inline constexpr int kCycleMax = 8;      // the longest period looked for (the recorded cycles: 2; undo's longest: 6)
inline constexpr size_t kCycleQuote = 120;  // bytes of the quoted call (one line of a terminal; the call is in the prompt in full)

inline std::string cycle_note(const Cycle& c) {
    const std::string k = std::to_string(c.k);
    return "[The last " + k + " answers made the same calls as the " + k + " before them, starting with " + c.first +
           ", and no edit call succeeded among them. The same calls give the same results. Do something different: "
           "change the code, run a different check, or say what blocks you.]";
}

inline std::vector<Cycle> cycles(const cj::Value& b, const std::set<std::string>& edit_tools) {
    std::vector<Cycle> out;
    try {
        if (!b.has("messages") || b["messages"].kind != cj::Value::Arr) return {};
        const cj::Value& ms = b["messages"];
        const auto is = [](const cj::Value& v, const char* k, const char* want) {
            return v.has(k) && v[k].kind == cj::Value::Str && v[k].str == want;
        };
        struct Answer { std::string sig, first; };
        std::vector<Answer> seq;  // the answers since the last assistant message with no call
        size_t epoch = 0;         // the answers of seq inside the current epoch (at its end)
        bool fired = false;       // this epoch has its sentence
        for (size_t i = 0; i < ms.arr.size(); ++i) {
            const cj::Value& x = ms.arr[i];
            if (!is(x, "role", "assistant")) continue;
            size_t u = i + 1, asst = 0;
            while (u < ms.arr.size() && is(ms.arr[u], "role", "system")) ++u;
            std::vector<std::pair<size_t, size_t>> pairs;
            if (u < ms.arr.size() && is(ms.arr[u], "role", "user")) pairs = result_calls(ms, u, &asst);
            const size_t none = (size_t)-1;
            const size_t blocks = x.has("content") && x["content"].kind == cj::Value::Arr ? x["content"].arr.size() : 0;
            std::vector<size_t> block(blocks, none);
            for (const auto& pr : pairs) block[pr.first] = pr.second;
            Answer a;
            bool edited = false;
            size_t pos = 0, last = none;  // last: the result block of the last call whose result carries a text
            for (size_t c = 0; c < blocks; ++c) {
                const cj::Value& call = x["content"].arr[c];
                if (!is(call, "type", "tool_use")) continue;
                const size_t p = pos++;
                if (!call.has("name") || call["name"].kind != cj::Value::Str || !call.has("input")) continue;
                const std::string& name = call["name"].str;
                std::string in;
                tmpl::json_dump(in, tmpl::from_json(call["input"]), false, -1, true, 0, true);
                if (a.sig.empty()) a.first = name + " " + in;
                a.sig += quote(name) + in + "\n";  // a quoted name and a JSON value hold no raw newline
                const cj::Value* res = block[p] != none ? &ms.arr[u]["content"].arr[block[p]] : nullptr;
                bool error = false;
                if (res && res->has("is_error")) {
                    if ((*res)["is_error"].kind != cj::Value::Bool) res = nullptr;  // refused by the mapping
                    else error = (*res)["is_error"].b;
                }
                if (edit_tools.count(name) && !(res && error)) edited = true;
                if (res && res->has("content")) {
                    const cj::Value& rc = (*res)["content"];
                    bool text = rc.kind == cj::Value::Str;
                    if (rc.kind == cj::Value::Arr)
                        for (const cj::Value& blk : rc.arr) text = text || is(blk, "type", "text");
                    if (text) last = block[p];
                }
            }
            if (a.sig.empty()) {  // no call: the model spoke, the window starts again
                seq.clear();
                epoch = 0;
                continue;
            }
            seq.push_back(std::move(a));
            if (edited) {
                epoch = 0;
                fired = false;
                continue;
            }
            ++epoch;
            if (fired || last == none) continue;
            const size_t t = seq.size();
            for (size_t k = 2; k <= (size_t)kCycleMax && 2 * k <= t && k <= epoch; ++k) {
                bool same = true;
                for (size_t d = 0; d < k && same; ++d) same = seq[t - 1 - d].sig == seq[t - 1 - d - k].sig;
                if (!same) continue;
                std::string first = seq[t - k].first;
                if (first.size() > kCycleQuote) {  // cut on a character boundary (the writer's output is valid UTF-8)
                    size_t n = kCycleQuote;
                    while (n > 0 && ((unsigned char)first[n] & 0xC0) == 0x80) --n;
                    first = first.substr(0, n) + "...";
                }
                out.push_back({u, last, (int)k, std::move(first)});
                fired = true;
                break;
            }
        }
    } catch (const std::exception&) {  // as stagnant(): map_request names the fault
        return {};
    }
    return out;
}

// The text per result: rule D2's note, then the cycle's sentence where one result has both.
inline ResultNotes stagnation_notes(const std::vector<Stagnant>& found, const std::vector<Cycle>& cyc = {}) {
    ResultNotes notes;
    for (const Stagnant& s : found) notes[{s.msg, s.block}] = stagnation_note(s.n);
    for (const Cycle& c : cyc) {
        std::string& n = notes[{c.msg, c.block}];
        n += (n.empty() ? "" : " ") + cycle_note(c);
    }
    return notes;
}

}  // namespace carthage::anthropic
