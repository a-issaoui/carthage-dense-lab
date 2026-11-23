// ROADMAP R2a: carthage-server, the single-slot OpenAI-compatible server without Python: the C++ twin of
// serving/app.py on the same C ABI (cdense_* engine, ctok_* tokenizer and chat templates). The same endpoints,
// validation, refusals, admission, auth, limits and response formats; tests/test_server_native.py runs the same
// requests through both servers and compares them.
//
//   build/carthage-server --model-dir DIR --cbin FILE [--api-key-file F | --insecure-local] [--host 127.0.0.1]
//                         [--port 8000] [--max-len 4096] [--model-id ID] [--max-queue 8] [--rate-per-minute 120]
//                         [--max-tokens-cap 4096] [--trusted-proxy ADDR]... [--max-n 8] [--reuse 0|64|512] [--warm]
//                         [--vram-cap-mib N] [--vram-reserve-mib 16]: refuse to serve when the device memory in use
//                         after load + the reserve exceeds the cap (default VRAM_KILL_MB, else the smallest cap of the
//                         tools/hardware_profiles entries with this GPU's UUID, else refuse to start; 0 = not enforced)
//                         [--plan FILE]: the 7B configuration (slots, max_len, LO cache, streamed layers, prefill piece,
//                         reserve) from tools/serve_plan.py (a measured preset or the budget), checked against the model
//                         header, GPU, cap and flags, the live device before load and the engine's measured allocation
//                         after (and the model header again); every GPU start writes ONE "carthage-server: startup {json}"
//                         stderr line: decision, stage (plan / tokenizer / cap / pre-load / load / post-load), reason, cap
//                         and its source, the configuration, device MiB before / after load, engine measured / predicted
//   --reuse A: EC1 v1 prompt-prefix reuse at alignment A (default 64 since N5 G271, 0 = off; on a family with
//   recurrent state any nonzero A reuses on the snapshot grid R = 512, N35 stage 6 P3, and --warm is refused there,
//   off by default with one stderr line; 512 is exact by construction; 64 only when
//   results/step5/ec1v1/validated_identity.json, written by tools/ec1v1_validate.py after the exactness suites pass,
//   holds this executable's sha256, else 512). --warm (X5 H03, needs --reuse; on by default since N5 G271): after a single-choice request,
//   when no request arrives within --warm-delay-ms (default 200), re-prefill its prompt + answer so the next turn
//   prefills only its new tail (a request arriving during the warm waits for that prefill); --no-warm turns it off
//   again (the last flag wins). One stderr line at startup states the effective rule (N5 G271): reuse off / cr1 /
//   chunk256 / align64 / align512, and the warm's delay or false (a --bpts-slots > 1 handle has no warm). --bpts [--bpts-k 3] [--lo-cache-mb 240] [--bpts-slots 1] [--bpts-stream-layers 0]: CBIN is a 7B BPTS artifact (GPU
//   high planes + CPU residual, exact self-speculation); greedy and temperature / top_p only; --reuse 64 on it means
//   class-preserving reuse (X5 CR1), any other value whole 256-row prefill chunks (the AG1-PC rule); --bpts-slots N
//   (X5 P3): N sequences of --max-len each, concurrent greedy requests decode in shared verification rounds (exact per
//   request; a sampled request runs alone; no idle warm); --bpts-stream-layers N streams N non-cached layers' low planes
//   over PCIe per verification (X5 BT-PCIe: a numerics configuration like --lo-cache-mb). --lookup K [--lookup-ngram N]: exact prompt-lookup drafts for plain greedy
//   requests (K drafts per pass, -K adaptive up to K; ngram 0 = the longest earlier repeat of the suffix; X5 P1
//   measured K = -16 with ngram 0; the recommended policy is `--lookup -7 --lookup-ngram 0` (N5 A8): every verify pass <= 8 rows stays in the
//   dense CUDA graphs, x2.06 / x1.60 on the Qwen2.5 1.5B / 3B); the tokens are plain greedy's (tests/test_dense_lookup.py). Chat requests warm the history as the next request's template will
//   render it (H03-T: messages + the answer + a following user turn, cut before that turn's content).
//   --spec-policy FILE (N5 G163): the exact speculation recorded for this GPU and model (tools/hardware_profiles/
//   spec_policy.json, carthage-spec-policy/1: lookup K / ngram and a draft model at K, e.g. the 3B's lookup -7:0 + the
//   0.5B at K 3; with both, lookup drafts first and the draft model only when lookup finds no match: N5 G157c). No
//   entry: no speculation. A draft is served only from a recorded entry, never a free K (the 8-row graph rule); it
//   loads with the model, so the post-load admission counts it. The tokens are plain greedy's either way; the
//   startup summary names the choice and its evidence.
//   --fake-engine TEXT [--fake-delay-ms N] [--fake-prefill-ms N] [--fake-vocab V]: no GPU; the engine streams TEXT's tokens
//   then EOS (--fake-prefill-ms: per 512-row prompt piece after the reused rows, stoppable by a cancel, N5 G410)
//   [--fake-reply-ids A,B,..;C,..]: the replies as token ids instead, one list per run in turn (N35 stage 6 P5's tests)
//   On a family with recurrent state and reuse on (N35 stage 6 P5) the reuse line also states the grid R, the snapshot
//   store's capacity in bytes and the disk prefix (off), and /metrics reports the store (cdense_reuse_stats): snapshots
//   taken (published), restores, reuse_miss, the store's bytes (its byte ledger), refused and evicted. Every engine: an
//   answer that repeats the one before it (on /v1/messages: equal to the request's own last assistant message as the
//   next request maps it; elsewhere: its token ids equal the server's previous answer's) is counted in carthage_repeat_turn_total with one
//   stderr line. --repeat-turn off|count|end|nudge (N5 G532; default end, N5 G645; count: the detection alone; off:
//   none): end serves such an answer on /v1/messages as an end of turn (its text kept, its tool calls dropped, one
//   notice text block appended, stop_reason end_turn; carthage_repeat_turn_ended_total) once --repeat-turn-after N
//   (default 2, every mode but off) answers in a row are identical, the new one included: the run is counted in the
//   request's own history, no counter is kept between requests; nudge appends one reminder as user text
//   after the last tool result when the request's last N tool turns are the same calls
//   with the same results by token ids (carthage_repeat_nudge_total). The startup line names it ("repeat_turn").
//   --repeat-turn-unedited hold|remind|end (N5 G695, G719; default hold; mode end only): what end does while no call
//   of an --edit-tools tool has succeeded in the conversation. hold: the identical answer is served
//   (carthage_repeat_turn_spared_total) and the next request carries one reminder as its last user text
//   (carthage_repeat_turn_reminded_total; from the second reminder on a second, stable text,
//   carthage_repeat_turn_reminded_later_total), until --repeat-turn-unedited-limit H (default 5, above N) answers in
//   a row are identical: the H-th ends the turn with a text that says no file was changed
//   (carthage_repeat_turn_ended_unedited_total). remind: one spared answer, the turn ends at N + 1. end: at N. After
//   a successful edit every value ends at N. The startup line names it ("repeat_unedited", hold with its cap).
//   --repeat-turn-edited remind|end (N5 G731; default end; mode end only): what end does after a successful edit.
//   remind: the N-th identical answer is served (spared), the next request carries one reminder (the hold's second
//   text; carthage_repeat_turn_reminded_edited_total) and the turn ends at N + 1 with end's text. The startup line
//   names it ("repeat_edited").
//   --repeat-turn-results ignore|same (N5 G771; default ignore; mode end only): what an identical answer is counted
//   by. ignore: the identical assistant messages at the history's tail, whatever their results. same: only those
//   whose tool results are identical too (am::repeat_run, the nudge's key), and an answer whose last two identical
//   predecessors got different results is no repeat at all, so a command repeated while its output changes (a poll,
//   a stepper) is never reminded or ended, before or after an edit; the cap's text then says the results were the
//   same and claims nothing about files. A first repetition (one predecessor: no second result to compare) and a
//   tail that is no complete tool turn are counted as under ignore. The startup line names it ("repeat_results").
//   --edit-evidence tool|followup (N5 G735; default tool): what counts as a successful edit for the rules above and
//   the pre-stop review. tool: a call of an --edit-tools tool whose result is no error. followup: also a failed call
//   of one followed, in a later answer, by a successful call of a tool outside --edit-tools and --readonly-tools.
//   The startup line names it ("edit_evidence").
//   --tool-result-order call|client (N5 G629; default client, N5 G700 a): the tool results of one /v1/messages user
//   message as the client sent them, or in the order of the calls they answer (carthage_tool_results_reordered_total).
//   The startup line names it ("tool_result_order").
//   --dup-calls drop|keep|required (N5 G695 a; default drop): a /v1/messages reply's tool call that is the call right
//   before it again (same tool, same input) is no block, the first one is served (carthage_dup_calls_dropped_total,
//   one stderr line per answer); a copy after a different call is kept. required (N5 G773): as drop, and a call whose
//   schema-required properties have the same values is a copy too, whatever its other properties (a tool that
//   requires nothing keeps the whole input). The startup line names it ("dup_calls").
//   --truncated-call note|raw (default note): a /v1/messages reply the length limit ends inside a tool call
//   (max_tokens, or the N5 G640 stop) never serves that call, as a call or as text. Alone, the reply's text ends with
//   one mark in place of the call (stop_reason max_tokens). After complete calls, those are served (stop_reason
//   tool_use) and the text block before them ends with the mark. Every request that returns a marked reply gets one
//   note at the end of the user message that follows it, after its tool results: the unfinished call did not run
//   (and, after complete calls, that those did), send it again shorter. After --truncated-call-notes N (default 2)
//   marked replies in a row (counted in the request's own history) a reply that is cut again serves no call and no
//   markup: its text and one sentence, stop_reason end_turn. raw, for reference runs: the unfinished call is served as
//   its text, no note (the server without the rule). carthage_truncated_calls_total counts the cut replies under
//   both, one stderr line each. --truncated-call-dir DIR keeps each cut call whole in one file there (absent: not
//   kept), named on that line. The startup line names the rule ("truncated_call").
//   A reply that repeats itself (N5 G640, --reply-repeat off|stop, default stop): once its bytes end with at least
//   --reply-repeat-copies (4) whole consecutive copies of their last p bytes, p up to --reply-repeat-period (2048),
//   covering at least --reply-repeat-bytes (256), generation stops and the reply is served as one that reached
//   max_tokens there (finish "length"; nothing cut, closed or added); carthage_reply_repeat_stopped_total, one stderr
//   line, "reply_repeat" in the startup line. The values are measured (research/n5/results/n37/g640_t0).
//   --end-gate off|on (G791, native/end_gate.h; default off: the server without the gate, byte for byte): on, the
//   server keeps a ledger of the current user turn from the request's history and feeds one marked block, then the
//   format's call opening, when the model ends its answer after an edit (C1: a universal requirement row; none
//   without the requirement list, stage 1b) or when the repeat guard would end the turn (C2: the answer is served
//   whole, spared, and the next request's answer starts with the block: N with no edit, F after one). A failing
//   output's name an edit added and no file call used gets a fact note on its result (N1). --end-gate-budget N
//   (default 1): blocks per trigger per turn; --end-gate-out N (default 1200, at least 200): bytes of a quoted output;
//   --run-tools A,B (default Bash): the tools whose calls are runs. Needs --pre-stop-review off and --repeat-turn end.
//   Counters carthage_end_gate_* (written only under on); the startup line names it ("end_gate").
//   --ledger off|server (end-gate stage 1b; default off: none): server, the current turn's requirement list is written
//   by tools/ledger_units.py (`python3 -I`, no shell; the measured G790 extractor) and this engine's own greedy
//   generation of its prompt, before the request's job, from the files read before the turn's first edit, and appended
//   to the request (message t0) in the rig's form, "The behaviours required, all of them:" and numbered lines (G802);
//   one stderr line per request names its rows and their sha256; its rows feed --end-gate. --ledger-timeout S (default
//   30) bounds one helper run, --ledger-memo N (default 256) the lists kept, --ledger-helper PATH replaces the
//   helper. A failure serves the request without the list (carthage_ledger_list_failed_total{why}); the startup
//   refuses when the helper's --check fails (Pygments). Counters carthage_ledger_* (only under server); the startup
//   line names it ("ledger").
//   --ping-s N (default 10, 1..290): /v1/messages streams write a ping after N s without an event (N5 G409)
//   --messages-greedy: /v1/messages decodes greedily whatever temperature / top_p / top_k it asks (counted; N5 G417)
//   --thinking on|off|request (N5 G621 c; default request: the body's `thinking` field): off / on set the chat
//   template's enable_thinking for every request, as llama.cpp's --chat-template-kwargs {"enable_thinking":false}
//   --reasoning-budget 0 did for the reference rows; the chat route then refuses a chat_template_kwargs that sets it
//   (on any template) and /v1/completions is refused (a raw prompt bypasses the switch);
//   a template without the switch refuses on (and off, if it declares a thinking block) at startup; the startup line
//   names it ("thinking"). --help prints every option (the OPTIONS table the parser checks) and exits 0.
//   (tests/test_serve.py's FakeEngine), for the differential tests; with --reuse it accounts reuse as the dense engine
//   does (the LCP with the cached prompt, aligned down; the answer's ids only after a warm: N5 G339).
//   POST /v1/messages (the Anthropic Messages API, so Claude Code can use this server: research/n5/results/
//   claude_backend/design.md) and /v1/messages/count_tokens: the body is mapped onto the model's own chat template
//   (native/anthropic_map.h), the shared generation core runs it (max_tokens is an upper bound clamped to the context
//   room), Hermes tool calls in the output become tool_use blocks or, when invalid, the raw text (fail closed:
//   carthage_tool_call_rejected_total{reason}). Auth: `x-api-key` or `Authorization: Bearer`; every one presented must
//   match. --model-alias NAME (repeatable): another model name served (Claude Code sends its own).
//
// HTTP/1.1, one request per connection (Connection: close); a request (headers and body, Content-Length or chunked)
// must arrive within 30 s and fit 1 MiB (16 KiB of headers); at most 64 connections are served at once (503 beyond).
// Single-slot serving passed ROADMAP P7's hardening gate (tools/hardening_gate.py, reports/hardening/); rerun after P3 / P6.
#include <arpa/inet.h>
#include <netdb.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fcntl.h>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

#include "anthropic_map.h"  // POST /v1/messages: the request mapping and the tool-call parser
#include "stagnation.h"     // N5 G707: the stagnation note of a repeated call with the same result
#include "end_gate.h"       // the end gate and its ledger (--end-gate, G791)
#include "chat_template.h"  // tmpl::json_str / py_float (Python's float repr) for the JSON writer
#include "json.h"
#include "engine_internal.h"  // GRAPH_MAX_ROWS: a policy's verify pass stays inside the CUDA graphs (N5 G163)
#include "trace.h"
#include "textstream.h"

// ---- the C ABI this server runs on (native/capi_dense.cpp, native/capi_tokenizer.cpp)
extern "C" {
struct CSampling {
    float temperature, top_p, min_p, repetition_penalty, presence_penalty, frequency_penalty;
    int top_k, n_bias;
    const int32_t* bias_ids;
    const float* bias_vals;
    unsigned long long seed;
};
void* cdense_create(const char* path, int max_len, char* err, int errlen);
int cdense_vocab(void* e);
int cdense_stream(void* e, const int32_t* prompt, int n, int max_new, const int32_t* stop_ids, int n_stop,
                  float temperature, float top_p, unsigned long long seed, int (*cb)(int32_t, void*), void* user,
                  double* stats, char* err, int errlen);
int cdense_stream_ex(void* e, const int32_t* prompt, int n, int max_new, const int32_t* stop_ids, int n_stop,
                     const CSampling* so, int top_logprobs,
                     int (*cb)(int32_t, float, const int32_t*, const float*, int, void*), void* user, double* stats,
                     char* err, int errlen);
int cdense_set_prediction(void* e, const int32_t* ids, int n, char* err, int errlen);
int cdense_set_reuse(void* e, int align, int unsafe_tail);
int cdense_reuse_grid(void* e);
int cdense_recurrent(void* e);
int cdense_set_stop(void* e, const void* flag, int groups);
int cdense_reuse_stats(void* e, long long* out, int n);
int cdense_warm(void* e, const int32_t* ids, int n, char* err, int errlen);
int cdense_set_lookup(void* e, int k, int ngram, char* err, int errlen);
int cdense_set_draft(void* e, const char* draft_path, int k, char* err, int errlen);
int cdense_prefill_reused(void* e);
int cdense_lookup_hist(void* e, long long* out);
int cdense_expert_fit(void* e, double cap_mib, long long* blocks, char* err, int errlen);
int cdense_kv_state(void* e, long long* out);
// X5 Track L: the 7B GPU + CPU engine (native/capi_bpts.cpp)
void* cbpts_create(const char* path, int max_len, double lo_cache_mb, char* err, int errlen);
void* cbpts_create_slots(const char* path, int max_len, double lo_cache_mb, int slots, int stream_layers, char* err,
                         int errlen);
int cbpts_batch_stream(void* e, const int32_t* prompt, int n, int max_new, int K, float temperature, float top_p,
                       unsigned long long seed, int (*cb)(int32_t, void*), void* user, double* stats, char* err,
                       int errlen);
int cbpts_set_reuse(void* e, int on);
int cbpts_set_graph_limit(void* e, double mib);
int cbpts_vocab(void* e);
int cbpts_stream(void* e, const int32_t* prompt, int n, int max_new, int K, float temperature, float top_p,
                 unsigned long long seed, int (*cb)(int32_t, void*), void* user, double* stats, char* err, int errlen);
int cbpts_warm(void* e, const int32_t* ids, int n, char* err, int errlen);
int cbpts_prefill_reused(void* e);
void* ctok_open(const char* tokenizer_json, const char* tokenizer_config, char* err, int errlen);
int ctok_vocab(void* t);
int ctok_has_chat_template(void* t);
int ctok_chat_source(void* t, char* out, int cap);
int ctok_is_special(void* t, int32_t id);
int ctok_encode(void* h, const char* text, int len, int add_special, int32_t* out, int cap, char* err, int errlen);
int ctok_contains_added(void* h, const char* text, int len);
int ctok_encode_spans(void* h, const char* text, int len, const int* spans, int n, int32_t* out, int cap, char* err,
                      int errlen);
int ctok_token_bytes(void* h, int32_t id, char* out, int cap);
int ctok_chat(void* h, const char* context_json, char* out, int cap, char* err, int errlen);
}

namespace {

using Clock = std::chrono::steady_clock;
namespace am = carthage::anthropic;
std::atomic<bool> g_stop{false};

// ---------------------------------------------------------------- JSON writing

std::string jstr(const std::string& s) {
    std::string o;
    carthage::tmpl::json_str(o, s, false);
    return o;
}
std::string jnum(double x) {  // Python json.dumps of a float
    if (std::isnan(x)) return "NaN";
    if (std::isinf(x)) return x > 0 ? "Infinity" : "-Infinity";
    return carthage::tmpl::py_float(x);
}

struct Err {
    int status;
    std::string message, type, param, code;  // param / code "" = null
    std::vector<std::pair<std::string, std::string>> headers;
};
std::string err_body(const Err& e) {
    return "{\"error\": {\"message\": " + jstr(e.message) + ", \"type\": " + jstr(e.type) + ", \"param\": " +
           (e.param.empty() ? "null" : jstr(e.param)) + ", \"code\": " + (e.code.empty() ? "null" : jstr(e.code)) + "}}";
}
Err bad(const std::string& msg, const std::string& param = "", const std::string& code = "") {
    return {400, msg, "invalid_request_error", param, code, {}};
}
// the same error on the /v1/messages routes: {"type": "error", "error": {type, message}}, the type from the status
std::string anthropic_err_body(const Err& e) {
    const char* t = e.status == 401 ? "authentication_error" : e.status == 403 ? "permission_error"
                  : e.status == 404 ? "not_found_error" : e.status == 413 ? "request_too_large"
                  : e.status == 429 ? "rate_limit_error" : e.status == 503 ? "overloaded_error"
                  : e.status >= 500 ? "api_error" : "invalid_request_error";
    return "{\"type\": \"error\", \"error\": {\"type\": \"" + std::string(t) + "\", \"message\": " + jstr(e.message) + "}}";
}

// ---------------------------------------------------------------- tokenizer and engine

struct Tok {
    void* h = nullptr;
    int vocab = 0;
    bool chat = false;
    am::Format fmt;  // the chat template's reply format: its tool-call family and thinking tags (anthropic_map.h format_of)
    std::vector<int32_t> encode(const std::string& text, bool special) const {
        char err[512];
        std::vector<int32_t> out(text.size() + 8);
        for (;;) {
            const int n = ctok_encode(h, text.data(), (int)text.size(), special, out.data(), (int)out.size(), err, 512);
            if (n < 0) throw Err{400, std::string("prompt: ") + err, "invalid_request_error", "prompt", "", {}};
            if (n <= (int)out.size()) { out.resize(n); return out; }
            out.resize(n);
        }
    }
    bool contains_added(const std::string& text) const { return ctok_contains_added(h, text.data(), (int)text.size()) == 1; }
    std::vector<int32_t> encode_spans(const std::string& text, const std::vector<int>& spans) const {
        char err[512];
        std::vector<int32_t> out(text.size() + 8);
        for (;;) {
            const int n = ctok_encode_spans(h, text.data(), (int)text.size(), spans.data(), (int)spans.size() / 2,
                                            out.data(), (int)out.size(), err, 512);
            if (n < 0) throw Err{400, std::string("prompt: ") + err, "invalid_request_error", "prompt", "", {}};
            if (n <= (int)out.size()) { out.resize(n); return out; }
            out.resize(n);
        }
    }
    std::string bytes(int32_t id) const {
        std::string b(64, '\0');
        int n = ctok_token_bytes(h, id, b.data(), (int)b.size());
        if (n > (int)b.size()) { b.resize(n); n = ctok_token_bytes(h, id, b.data(), n); }
        b.resize(n < 0 ? 0 : n);
        return b;
    }
    bool special(int32_t id) const { return ctok_is_special(h, id) != 0; }
    std::string chat_text(const std::string& ctx, std::string* errmsg) const {
        char err[1024];
        std::string out(4096, '\0');
        for (;;) {
            const int n = ctok_chat(h, ctx.c_str(), out.data(), (int)out.size(), err, 1024);
            if (n < 0) { *errmsg = err; return {}; }
            if (n < (int)out.size()) { out.resize(n); return out; }
            out.resize(n + 1);
        }
    }
};

// N5 G405: the text of a control token (an end-of-turn, a turn start, a call tag: an added token's string) inside a
// user or tool message's content (a file, a command's output) is encoded as text, so it cannot end its turn or forge
// one. Each such content is replaced by a sentinel unique to the request (private-use code points around a random
// nonce) before the template renders, then put back where its sentinel landed: the span is exact. A content whose
// sentinel is not found exactly once (the template changed it) leaves the whole prompt as before (counted). Assistant
// contents are the model's own and their template may transform them: not covered. A prompt with no such content is
// encoded exactly as before.
struct Guarded {
    std::string msgs;                                      // the messages JSON with sentinels
    std::vector<std::pair<std::string, std::string>> subs;  // (sentinel, original content), in message order
    long missed = 0;  // contents holding a control string not found in the messages JSON (left as before)
};

Guarded guard_contents(const Tok& tok, const std::string& msgs) {
    Guarded g{msgs, {}};
    const cj::Value ms = cj::parse("[" + msgs + "]");
    const std::string nonce = am::random_hex(16);
    size_t at = 0;
    for (const cj::Value& m : ms.arr) {
        if (m.kind != cj::Value::Obj || !m.has("role") || m["role"].kind != cj::Value::Str || !m.has("content") ||
            m["content"].kind != cj::Value::Str)
            continue;
        const std::string& role = m["role"].str;
        const std::string& c = m["content"].str;
        if ((role != "user" && role != "tool") || c.empty() || !tok.contains_added(c)) continue;
        // the message's own role and content, as both routes write a message (json_str, ", " / ": "): a nested
        // tool argument with the same text is no match (reviewer)
        const std::string head = "\"role\": " + jstr(role) + ", \"content\": ";
        const std::string needle = head + jstr(c);
        const size_t p = g.msgs.find(needle, at);
        if (p == std::string::npos) {
            ++g.missed;
            continue;
        }
        const std::string sentinel = "\xEE\x80\x80" + nonce + std::to_string(g.subs.size()) + "\xEE\x80\x81";
        const std::string with = head + jstr(sentinel);
        g.msgs.replace(p, needle.size(), with);
        at = p + with.size();
        g.subs.emplace_back(sentinel, c);
    }
    return g;
}

// text rendered from g.msgs -> ids with each original content encoded as text; false when a sentinel is not found
// exactly once, or when the text with the contents put back is not byte for byte `original` (the render of the
// original messages: a template that trims, escapes or tests the content), and the caller encodes `original` as before
bool encode_guarded(const Tok& tok, const std::string& text, const Guarded& g, const std::string& original,
                    std::vector<int32_t>* ids) {
    std::vector<std::pair<size_t, size_t>> where;  // (position of the sentinel, its index in subs)
    for (size_t i = 0; i < g.subs.size(); ++i) {
        const size_t p = text.find(g.subs[i].first);
        if (p == std::string::npos || text.find(g.subs[i].first, p + 1) != std::string::npos) return false;
        where.emplace_back(p, i);
    }
    std::sort(where.begin(), where.end());
    std::string out;
    std::vector<int> spans;
    size_t from = 0;
    for (const auto& [p, i] : where) {
        out += text.substr(from, p - from);
        spans.push_back((int)out.size());
        out += g.subs[i].second;
        spans.push_back((int)out.size());
        from = p + g.subs[i].first.size();
    }
    out += text.substr(from);
    if (out != original) return false;
    *ids = tok.encode_spans(out, spans);
    return true;
}

struct Sampling {
    float temperature = 1, top_p = 1, min_p = 0, repetition_penalty = 1, presence_penalty = 0, frequency_penalty = 0;
    int top_k = 0;
    std::vector<std::pair<int32_t, float>> bias;
};

// TEST ONLY: name is one of CARTHAGE_TEST_FAULT's comma-separated values (the engine's mechanism, state_fault)
static bool test_fault(const char* name) {
    const char* v = std::getenv("CARTHAGE_TEST_FAULT");
    return v && ("," + std::string(v) + ",").find("," + std::string(name) + ",") != std::string::npos;
}

struct Backend {
    int max_len = 0, vocab = 0;
    virtual ~Backend() = default;
    // on_token(token, logprob, top) -> keep going; returns (emitted, finish: 0 length, 1 stop, 2 callback, 3 context)
    using Cb = std::function<bool(int32_t, float, const std::vector<std::pair<int32_t, float>>&)>;
    // pred: X5 predicted-output ids, exact drafts for a plain greedy run (empty: none)
    virtual std::pair<int, int> run(const std::vector<int32_t>& ids, int max_new, const std::vector<int32_t>& stops,
                                    const Sampling& s, unsigned long long seed, bool plain, int top_lp, const Cb& cb,
                                    const std::vector<int32_t>& pred) = 0;
    virtual void warm(const std::vector<int32_t>&) {}  // X5 H03: make ids the cached prompt (no-op without reuse)
    // N5 G410: a cancel flag the engine reads between prefill groups (null: none); engines without a stoppable prefill
    // ignore it (the token callback still stops them)
    virtual void set_stop(const std::atomic<bool>*) {}
    virtual bool kv_state(long long*) { return false; }  // N5 G398: cdense_kv_state's six values (dense engines)
    bool plain_only = false;  // X5 Track L: the engine serves greedy / temperature / top_p only (others refused, 400)
    long reused = 0;  // prompt rows reused by the last run (EC1 v1)
    int reuse_align = 0;  // the reuse boundary is a multiple of this many rows of the LCP (0: another rule, or off)
    virtual long last_reused() const { return reused; }  // of this thread's last run (a batching backend's runs overlap)
    // the current run's reused rows, from its first callback on (-1: not known); /v1/messages puts them in message_start
    virtual long prefill_reused() const { return -1; }
    // N5 G374: the lookup verify passes since the load, out[(drafted - 1) * 16 + accepted] (false: no lookup)
    virtual bool lookup_hist(long long*) const { return false; }
    // N35 stage 6 P5: cdense_reuse_stats' REUSE_STATS counters (false: an engine without them)
    static constexpr int REUSE_STATS = 19;
    virtual bool reuse_stats(long long*) const { return false; }
    int concurrent = 1;  // X5 P3: > 1 = run() may be called from that many threads at once (the backend batches them)
};

struct Native : Backend {
    void* e = nullptr;
    bool kv_state(long long* out) override { return cdense_kv_state(e, out) == 0; }
    std::pair<int, int> run(const std::vector<int32_t>& ids, int max_new, const std::vector<int32_t>& stops,
                            const Sampling& s, unsigned long long seed, bool plain, int top_lp, const Cb& cb,
                            const std::vector<int32_t>& pred) override {
        double stats[7] = {0};
        char err[512];
        int n;
        static thread_local const Cb* cur = nullptr;
        cur = &cb;
        if (plain) {
            auto f = [](int32_t t, void*) -> int { static const std::vector<std::pair<int32_t, float>> none; return (*cur)(t, 0.f, none) ? 1 : 0; };
            if (!pred.empty() && s.temperature <= 0 && cdense_set_prediction(e, pred.data(), (int)pred.size(), err, 512) != 0)
                throw std::runtime_error(err);
            n = cdense_stream(e, ids.data(), (int)ids.size(), max_new, stops.data(), (int)stops.size(), s.temperature,
                              s.top_p, seed, f, nullptr, stats, err, 512);
        } else {
            std::vector<int32_t> bi;
            std::vector<float> bv;
            for (const auto& [k, v] : s.bias) { bi.push_back(k); bv.push_back(v); }
            CSampling cs{s.temperature, s.top_p, s.min_p, s.repetition_penalty, s.presence_penalty, s.frequency_penalty,
                         s.top_k, (int)bi.size(), bi.data(), bv.data(), seed};
            auto f = [](int32_t t, float lp, const int32_t* ti, const float* tl, int nt, void*) -> int {
                std::vector<std::pair<int32_t, float>> top;
                for (int i = 0; i < nt; ++i) top.emplace_back(ti[i], tl[i]);
                return (*cur)(t, lp, top) ? 1 : 0;
            };
            n = cdense_stream_ex(e, ids.data(), (int)ids.size(), max_new, stops.data(), (int)stops.size(), &cs, top_lp, f,
                                 nullptr, stats, err, 512);
        }
        if (n < 0) throw std::runtime_error(err);
        reused = (long)stats[4];
        return {n, (int)stats[2]};
    }
    long prefill_reused() const override { return cdense_prefill_reused(e); }
    void set_stop(const std::atomic<bool>* flag) override { cdense_set_stop(e, flag, -1); }
    bool lookup_hist(long long* out) const override { return cdense_lookup_hist(e, out) == 0; }
    bool reuse_stats(long long* out) const override { return cdense_reuse_stats(e, out, REUSE_STATS) >= REUSE_STATS; }
    void warm(const std::vector<int32_t>& ids) override {
        char err[512];
        if (cdense_warm(e, ids.data(), (int)ids.size(), err, 512) < 0)  // the cached prompt is then invalid: next is cold
            std::fprintf(stderr, "carthage-server: warm failed: %s\n", err);
    }
};

// X5 Track L: the 7B engine (BPTS: exact self-speculation K drafts per pass). Greedy and temperature / top-p sampling
// only (exact speculative sampling); any other sampling option, logprobs or a prediction is refused, never approximated.
// The engine stops at its own end-of-sequence ids, so a short run without a callback stop is a stop.
struct Bpts : Backend {
    void* e = nullptr;
    int K = 3;
    Bpts() { plain_only = true; }
    std::pair<int, int> run(const std::vector<int32_t>& ids, int max_new, const std::vector<int32_t>&, const Sampling& s,
                            unsigned long long seed, bool plain, int top_lp, const Cb& cb,
                            const std::vector<int32_t>& pred) override {
        // the same rule as the request validation (generation() refuses these with 400 first): top_k / min_p matter only
        // when sampling (a generation_config's top_k 20 rides along with every greedy request)
        if (!plain || top_lp >= 0 || (s.temperature > 0 && (s.top_k != 0 || s.min_p != 0.f)))
            throw std::runtime_error("the 7B engine serves greedy and temperature / top_p sampling only");
        if (!pred.empty()) throw std::runtime_error("the 7B engine does not take a prediction");
        static thread_local const Cb* cur = nullptr;
        static thread_local bool stopped = false;
        cur = &cb;
        stopped = false;
        auto f = [](int32_t t, void*) -> int {
            static const std::vector<std::pair<int32_t, float>> none;
            const bool go = (*cur)(t, 0.f, none);
            if (!go) stopped = true;
            return go ? 1 : 0;
        };
        double stats[10] = {0};  // cbpts_stream writes 10 (X5 Track L 3)
        char err[512];
        // X5 P3: with --bpts-slots > 1 the call joins the shared rounds (cb still runs in this thread); 1 slot = cbpts_stream
        const int n = cbpts_batch_stream(e, ids.data(), (int)ids.size(), max_new, K, s.temperature, s.top_p, seed, f,
                                         nullptr, stats, err, 512);
        if (n < 0) throw std::runtime_error(err);
        tl_reused = (long)stats[7];
        return {n, stopped ? 2 : n >= max_new ? 0 : 1};
    }
    inline static thread_local long tl_reused = 0;
    long last_reused() const override { return tl_reused; }
    long prefill_reused() const override { return cbpts_prefill_reused(e); }  // this thread's request
    void warm(const std::vector<int32_t>& ids) override {
        char err[512];
        if (concurrent > 1) return;  // a batching handle keeps per-slot prompts (CR1) but has no idle warm
        if (cbpts_warm(e, ids.data(), (int)ids.size(), err, 512) < 0)
            std::fprintf(stderr, "carthage-server: warm failed: %s\n", err);
    }
};

struct Fake : Backend {  // tests/test_serve.py FakeEngine: the reply's tokens, then the first stop id
    std::vector<int32_t> reply;
    std::vector<std::vector<int32_t>> replies;  // --fake-reply-ids: one per run in turn, in place of reply
    size_t turn = 0;
    int delay_ms = 0;
    int prefill_ms = 0;  // N5 G410: per 512-row piece of the prompt after the reused rows, each preceded by the stop check
    const std::atomic<bool>* stop = nullptr;
    void set_stop(const std::atomic<bool>* f) override { stop = f; }
    int align = 0;  // --reuse (0: off): reused = the LCP of the prompt with the cached ids, aligned down (the dense rule)
    std::vector<int32_t> cached;  // what the dense engine's reuse record holds: the last prompt (a warm: prompt + answer)
    std::pair<int, int> run(const std::vector<int32_t>& ids, int max_new, const std::vector<int32_t>& stops, const Sampling&,
                            unsigned long long, bool plain, int top_lp, const Cb& cb, const std::vector<int32_t>&) override {
        if (align) {
            size_t l = 0;
            while (l < ids.size() && l < cached.size() && ids[l] == cached[l]) ++l;
            reused = (long)(std::min(l, ids.size() - 1) / align * align);  // at least one prompt row is prefilled
            cached = ids;
        }
        if (prefill_ms)  // pieces cut at absolute multiples of 512 after the reused rows, as the dense engine's
            for (size_t s = (size_t)reused; s < ids.size(); s = (s / 512 + 1) * 512) {
                if (stop && stop->load()) {  // stopped: the pieces done are the record (the engine's G410 rule)
                    if (align) cached.assign(ids.begin(), ids.begin() + (long)s);
                    return {0, 2};
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(prefill_ms));
            }
        std::vector<int32_t> seq = replies.empty() ? reply : replies[turn++ % replies.size()];
        if (!stops.empty()) seq.push_back(stops[0]);
        int n = 0;
        for (int32_t t : seq) {
            if (std::find(stops.begin(), stops.end(), t) != stops.end()) return {n, 1};
            if (n >= max_new) return {n, 0};
            if (delay_ms) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            ++n;
            std::vector<std::pair<int32_t, float>> top;
            for (int i = 0; i < std::max(0, top_lp); ++i) top.emplace_back(t + i, -(float)(t + i) / 1e6f);
            if (!cb(t, plain ? 0.f : -(float)t / 1e6f, top)) return {n, 2};  // the prompt stays reusable (G340)
        }
        return {n, 0};
    }
    long prefill_reused() const override { return reused; }  // known before the first token, as the real engines
    void warm(const std::vector<int32_t>& ids) override { if (align) cached = ids; }
};

// ---------------------------------------------------------------- configuration

struct Config {
    std::string model_id, api_key, host = "127.0.0.1";
    std::vector<std::string> aliases;  // --model-alias: further model names served as model_id
    int port = 8000, max_len = 4096, max_queue = 8, rate_per_minute = 120, max_tokens_cap = 4096, max_n = 8;
    int rate_clients = 10000, retry_after_s = 2;
    bool warm = true;  // X5 H03 idle-time re-prefill (on by default since N5 G271: queue 67 / 67b)
    bool messages_greedy = false;  // N5 G417: /v1/messages decodes greedily whatever sampling a request asks
    int thinking = -1;  // N5 G621 c, --thinking: the template's enable_thinking for every request (0 off, 1 on), -1 the request's
    int ping_s = 10;  // N5 G409: the interval cc_trace t5b measured accepted (Claude Code drops a stream after 300 s)
    // N5 G532, --repeat-turn: what the server does about a repeated turn. The default is end (N5 G645, measured on the
    // 7 stage 7 loop tasks: end solved 5 in 856 s, count 3 in 1,666 s, nudge 4 in 1,454 s; end fired on no task that
    // was not looping)
    enum class Repeat { off, count, end, nudge } repeat = Repeat::end;
    // N5 G640, --reply-repeat: a reply whose bytes end with rr_copies whole copies of their last p bytes (p up to
    // rr_period) covering rr_bytes stops as one that reached max_tokens. Measured on 3,111 recorded replies
    // (research/n5/results/n37/g640_t0): every reply that ran to the cap repeated 8 to 49 times and fires, no reply the
    // model ended does (at most 3 copies of a block, or 4 and more covering 18 bytes); 4 copies separate them for any
    // rr_bytes in 19..1,076, and the longest block recorded is 1,384 bytes
    bool reply_repeat = true;
    int rr_copies = 4, rr_bytes = 256, rr_period = 2048;
    // --repeat-turn-after N (every mode but off; count only parses it): nudge, the reminder once the last N tool turns
    // are identical; end, the turn ends once N answers in a row are identical, the new one included (2: the first
    // repeat ends, what the measured end arm ran). 2 is the lowest value that still lets one retry through (N = 1
    // would act on every single call); the value is measured on the stage 7 loop tasks
    // (research/n5/results/n35/breaker), not derived
    int repeat_after = 2;
    // --repeat-turn-unedited hold|remind|end (N5 G695, G719; mode end only): what a repeat does while the conversation
    // holds no successful edit (am::edited over --edit-tools). Over 20 recorded E2E-2 rows end ended 14 turns: 12
    // before any edit, all 12 tasks failed on an untouched tree; 2 after one, both passed
    // (research/n5/results/n37/g695_t0). remind: the N-th identical answer is served, the next request gets one
    // reminder at its tail, and the turn ends at N + 1. end: G532's rule whatever the history. A file written through
    // another tool is not seen: that conversation gets the reminder and one more answer, never an earlier end.
    //   hold (default, N5 G719; research/n5/plans/2026-11-20_g719_no_end_before_edit.md, Revision 1): over 33 rows
    // and 344 task runs, 18 turns were ended before any edit and 0 of the 18 tasks passed; after the one reminder (13)
    // the next answer differed in 9. So an identical answer is served and reminded while fewer than repeat_limit (H)
    // answers in a row are identical, and the H-th ends the turn. H = 5 is a stated liveness cap, not a measured
    // value (the records hold no case past a first reminder): an interactive client has no turn limit, so an
    // identical loop must stop somewhere; worst case (H - N) x 24.6 s = 74 s of extra generation per held
    // conversation [calc from the measured mean]. H must exceed N (checked at startup).
    enum class Unedited { end, remind, hold } unedited = Unedited::hold;
    int repeat_limit = 5;  // --repeat-turn-unedited-limit H (hold only)
    bool edited_remind = false;  // --repeat-turn-edited remind (N5 G731): one spared answer and one reminder after an edit
    bool results_same = false;  // --repeat-turn-results same (N5 G771): an identical answer counts only with an identical result
    bool edit_followup = false;  // --edit-evidence followup (N5 G735)
    // --dup-calls drop|keep (N5 G695 a): a /v1/messages reply's call that is the call right before it again (same
    // tool, same input) is dropped, the first one wins (am::Dups). Over 14 recorded E2E-2 rows, 58 of 1,666 replies
    // with calls held 62 such copies, every one a Bash `python3 -c` probe that writes nothing, 61 of the 62 right
    // after their first occurrence (research/n5/results/n37/g695a_t0). A copy after a different call is kept (a
    // correctness bound: that call may change what the second run sees). keep: the server without the rule.
    bool dup_drop = true;
    // --dup-calls required (N5 G773): the copy test compares the tool and the values of the schema's required
    // properties (am::Dups::required). 200 recorded pairs differ in Bash's `description` alone, none meant to differ
    // (research/n5/results/n37/t0_dupcall). Off by default: a tool whose optional property changes what it does
    // (Read's offset) would lose its second call.
    bool dup_required = false;
    // --truncated-call note|raw, --truncated-call-notes N (research/n5/plans/2026-11-20_truncated_call_recovery.md):
    // note (default), a tool call the reply's length limit cut is never served and the model is told it did not run
    // (am::Cut). truncated_notes bounds the rule: after that many marked replies in a row (am::cut_run over the
    // request's history) a reply that is cut again ends the turn (am::Cut::end). At least 1 is the correctness bound
    // (0 would never serve a note). The default 2 is neither derived nor measured yet (the plan's open row).
    // truncated_dir (--truncated-call-dir): where each cut call is kept whole for diagnosis, "" = nowhere.
    bool truncated_note = true;
    int truncated_notes = 2;
    std::string truncated_dir;
    // --tool-result-order call|client (N5 G629): call, the tool results of one user message are mapped in the order
    // of the calls they answer (am::result_order: Claude Code returns them in completion order, which differs
    // between runs of one conversation, and with it the prompt and the greedy reply); client (default since N5 G700 a:
    // the task grep fails 7 of 7 runs in call order and passes in client order under the reference prompt), as sent
    bool result_call_order = false;
    std::set<std::string> edit_tools = {"Edit", "MultiEdit", "NotebookEdit", "Write"};  // Claude Code's file-writing tools
    // --stagnation-note off|on (N5 G707, native/stagnation.h): on, a tool result that repeats an earlier call and its
    // result, with no successful edit and no new command between the two, carries a note as its last text in the
    // prompt (generation only; the client's history is untouched). On by default since N5 G739: two full rows with
    // it give 26 and 25 of 32 against 24, 24 and 23 without (results/n37/t2_recovery).
    bool stagnation_note = true;
    // --stagnation-cycle off|on (N5 G765, am::cycles): on, when the last k answers make the same calls as the k before
    // them with no successful edit among them, the last result gets one sentence, once per epoch. Needs
    // --stagnation-note on. Off by default: eligible by the replay (23 failing runs, 0 passing), its T1 not run.
    bool stagnation_cycle = false;
    // --pre-stop-review off|on (N5 G723): on, a /v1/messages answer that the model ends itself with no tool call, in a
    // conversation whose history holds a successful edit and not yet the sentence PRE_STOP_TEXT, does not end there:
    // the server appends that sentence to the answer as the model's own text, once, and decoding goes on (one answer,
    // one stop reason; the client's next request carries the sentence, so it is added once per visible history).
    // Off until its T1 and T2 rows decide (71 of 116 recorded failures stop after one edit with their own tests green).
    // call (N5 G734; `on` was followed by a tool call 0 times of 16 in its T1): a shorter sentence (PRE_STOP_CALL_TEXT)
    // and then the format's own call opening are appended, so decoding resumes inside a tool call the model fills in.
    // contract (N5 G736; under `call` the check ran 16 of 16 times, but 4 of 5 failing clauses were not among its
    // inputs): as call, with the sentence PRE_STOP_CONTRACT_TEXT, which takes the inputs from what is written.
    // Any of the sentences in the history means done, under every mode.
    int pre_stop_review = 0;  // 0 off, 1 on, 2 call, 3 contract
    // --readonly-tools: the tools whose calls try nothing new for that rule; the default is Claude Code's, a
    // declaration per client like --edit-tools (a tool in both lists is an edit tool)
    std::set<std::string> readonly_tools = {"Read", "Glob", "Grep"};
    // --end-gate off|on (G791, native/end_gate.h): off by default until its T0 replay and T1 rows decide. budget
    // (--end-gate-budget) and out_max (--end-gate-out) are stated bounds (register H3): one block per trigger per turn
    // (the gain of refinement sits at its first iteration, arXiv 2604.21950) and 1,200 bytes of a quoted output (about
    // 400 tokens, 1.6% of a 32k window [calc]); run_tools (--run-tools) is a declaration per client, as --edit-tools
    bool end_gate = false;
    int end_gate_budget = 1;
    size_t end_gate_out = 1200;
    std::set<std::string> run_tools = {"Bash"};
    // --ledger off|server (end-gate spec stage 1b, 2.4): server, the turn's requirement list is written by the server
    // (tools/ledger_units.py, the measured G790 extractor, run as `python3 -I`; the extraction prompt on this engine) and
    // appended to the request text of message t0 in the rig's form (G802); its rows feed the end gate. Off by default
    // until its T1 row decides. ledger_timeout_s (--ledger-timeout) bounds one helper run, ledger_memo (--ledger-memo)
    // the lists kept in memory: stated bounds (register H3). ledger_helper (--ledger-helper): the helper's path, default
    // <the binary's directory>/../tools/ledger_units.py
    bool ledger_server = false;
    int ledger_timeout_s = 30;
    size_t ledger_memo = 256;
    std::string ledger_helper;
    int warm_delay_ms = 200;  // idle time before a warm starts (a request arriving first skips it)
    size_t max_body = 1 << 20, stream_buffer = 1 << 20, max_messages = 256;
    // the /v1/messages routes: the client's own request limit (Claude Code reports 'Request too large (max 32MB)'): a
    // session's images stay in its history, each about 620 kB of base64 (cc_trace i-runs), dropped by the mapping (G406)
    size_t max_body_messages = 32u << 20;
    std::vector<std::string> trusted;
    std::vector<int32_t> stop_ids;
    std::map<std::string, double> defaults;  // generation_config: temperature, top_p, top_k, min_p, repetition_penalty
};

// ---------------------------------------------------------------- metrics

struct Metrics {
    std::mutex mu;
    std::map<std::pair<std::string, int>, long> requests;
    long tokens = 0, prompt = 0, reused = -1;  // reused: prompt rows reused (-1: reuse off, not reported)
    std::vector<double> ttft_bounds{0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30};
    std::vector<long> ttft_counts = std::vector<long>(11, 0);
    double ttft_sum = 0;
    long admitted = 0;
    long warm_run = -1, warm_skipped = 0;  // idle warms (-1: no warm, not reported); skipped: N5 G365
    std::map<std::string, long> rejected;  // /v1/messages tool calls sent back as text, by reason (anthropic_map.h)
    long control_text_protected = 0, control_text_unprotected = 0;  // N5 G405: contents holding a control string
    long sampling_pinned = 0;  // N5 G417: /v1/messages requests that asked for sampling under --messages-greedy
    std::map<std::string, long> ignored;  // N5 G411: /v1/messages body keys accepted with no effect, by path (bounded)
    long long lookup[240] = {};  // N5 G374: lookup verify passes, [(drafted - 1) * 16 + accepted], as of the last run
    // N35 stage 6 P5: the snapshot store's counters as of the last request (cdense_reuse_stats; reported when snap_on:
    // a family with recurrent state, reuse on), and G532's repeated answers
    bool snap_on = false;
    long long snap[Backend::REUSE_STATS] = {};
    long repeat_turn = 0, repeat_ended = 0, repeat_nudged = 0, repeat_spared = 0, repeat_reminded = 0, results_reordered = 0;
    long pre_stop[3] = {};  // N5 G723: continuations; of them, those then followed by a tool call; by a second stop
    long stagnation_notes[3] = {};  // N5 G707, by level (am::stagnation_level)
    long stagnation_cycle_notes = 0;  // N5 G765
    long repeat_reminded_edited = 0;  // N5 G731: the subset of repeat_reminded given after a successful edit
    long repeat_reminded_later = 0, repeat_ended_unedited = 0;  // N5 G719: subsets of repeat_reminded and repeat_ended
    long dup_calls = 0;  // N5 G695 a: the calls dropped as copies of the call before them
    long reply_repeat_stopped = 0;  // N5 G640
    long truncated_calls = 0;  // --truncated-call: replies the length limit ended inside a tool call (note and raw)
    // --end-gate on (G791): the families are written only then, so the server without the gate scrapes as before
    bool end_gate_on = false;
    std::map<std::string, long> end_gate;  // "trigger,pick,then" -> blocks fed
    long end_gate_spared = 0, end_gate_fact_notes = 0, end_gate_open_at_end = 0;
    long end_gate_u[3] = {};  // u_criterion met: yes, no, na
    // --ledger server (stage 1b): written only then, as the end gate's
    bool ledger_on = false;
    long ledger_lists = 0, ledger_cut = 0;
    double ledger_seconds = 0;
    std::map<std::string, long> ledger_failed;  // by why: spawn, timeout, exit, json, generate, empty
    void request(const std::string& path, int status) {
        static const std::set<std::string> routes = {"/v1/chat/completions", "/v1/completions", "/v1/messages",
                                                     "/v1/messages/count_tokens", "/v1/models", "/healthz", "/metrics"};
        std::lock_guard<std::mutex> g(mu);
        ++requests[{routes.count(path) ? path : "other", status}];
    }
    std::string render() {
        std::lock_guard<std::mutex> g(mu);
        std::ostringstream o;
        o << "# HELP carthage_requests_total HTTP requests\n# TYPE carthage_requests_total counter\n";
        for (const auto& [k, v] : requests)
            o << "carthage_requests_total{endpoint=\"" << k.first << "\",status=\"" << k.second << "\"} " << v << ".0\n";
        o << "# HELP carthage_generated_tokens_total generated tokens\n# TYPE carthage_generated_tokens_total counter\n"
          << "carthage_generated_tokens_total " << tokens << ".0\n";
        o << "# HELP carthage_prompt_tokens_total prompt tokens\n# TYPE carthage_prompt_tokens_total counter\n"
          << "carthage_prompt_tokens_total " << prompt << ".0\n";
        if (reused >= 0)
            o << "# HELP carthage_prompt_reused_tokens_total prompt tokens reused from the cache\n"
              << "# TYPE carthage_prompt_reused_tokens_total counter\ncarthage_prompt_reused_tokens_total " << reused << ".0\n";
        if (warm_run >= 0)
            o << "# HELP carthage_warm_total idle re-prefills of a finished request's history (skipped: no reuse "
                 "boundary to gain)\n# TYPE carthage_warm_total counter\ncarthage_warm_total{result=\"run\"} " << warm_run
              << ".0\ncarthage_warm_total{result=\"skipped\"} " << warm_skipped << ".0\n";
        o << "# HELP carthage_ttft_seconds time to first token\n# TYPE carthage_ttft_seconds histogram\n";
        long cum = 0;
        for (size_t i = 0; i < ttft_bounds.size(); ++i) {
            cum += ttft_counts[i];
            o << "carthage_ttft_seconds_bucket{le=\"" << jnum(ttft_bounds[i]) << "\"} " << cum << ".0\n";
        }
        cum += ttft_counts.back();
        o << "carthage_ttft_seconds_bucket{le=\"+Inf\"} " << cum << ".0\ncarthage_ttft_seconds_count " << cum
          << ".0\ncarthage_ttft_seconds_sum " << jnum(ttft_sum) << "\n";
        o << "# HELP carthage_admitted requests running or waiting for the engine\n# TYPE carthage_admitted gauge\n"
          << "carthage_admitted " << admitted << ".0\n";
        o << "# HELP carthage_tool_call_rejected_total /v1/messages tool calls rejected and sent back as text\n"
          << "# TYPE carthage_tool_call_rejected_total counter\n";
        for (const auto& [k, v] : rejected) o << "carthage_tool_call_rejected_total{reason=\"" << k << "\"} " << v << ".0\n";
        o << "# HELP carthage_control_text_total message contents holding a control string, encoded as text "
             "(protected) or left as before because the template changed them (unprotected) (N5 G405)\n"
             "# TYPE carthage_control_text_total counter\ncarthage_control_text_total{result=\"protected\"} "
          << control_text_protected << ".0\ncarthage_control_text_total{result=\"unprotected\"} "
          << control_text_unprotected << ".0\n";
        o << "# HELP carthage_sampling_pinned_total /v1/messages requests that asked for sampling, decoded greedily "
             "(--messages-greedy, N5 G417)\n# TYPE carthage_sampling_pinned_total counter\ncarthage_sampling_pinned_total "
          << sampling_pinned << ".0\n";
        o << "# HELP carthage_request_field_ignored_total /v1/messages body keys this server does not know, accepted "
             "with no effect (N5 G411)\n# TYPE carthage_request_field_ignored_total counter\n";
        for (const auto& [k, v] : ignored) o << "carthage_request_field_ignored_total{field=\"" << k << "\"} " << v << ".0\n";
        if (snap_on) {  // name, cdense_reuse_stats index, help
            const std::tuple<const char*, int, const char*> counters[] = {
                {"carthage_snapshot_taken_total", 6, "grid snapshots of the recurrent state published to the store"},
                {"carthage_snapshot_restores_total", 0, "requests that restored a grid snapshot"},
                {"carthage_reuse_miss_total", 1, "requests with reuse on that found no snapshot"},
                {"carthage_snapshot_refused_total", 11, "grid snapshots the store's byte ledger refused"},
                {"carthage_snapshot_evicted_total", 10, "store entries evicted under its cap"}};
            for (const auto& [name, at, help] : counters)
                o << "# HELP " << name << " " << help << " (N35 stage 6)\n# TYPE " << name << " counter\n" << name << " "
                  << snap[at] << ".0\n";
            o << "# HELP carthage_snapshot_store_bytes the snapshot store's byte ledger: entries, spares and staged "
                 "blocks (N35 stage 6)\n# TYPE carthage_snapshot_store_bytes gauge\ncarthage_snapshot_store_bytes "
              << snap[8] << ".0\n";
        }
        // the repeat families are always written, 0 under --repeat-turn off: a stable scrape schema
        o << "# HELP carthage_repeat_turn_total answers that repeat the answer before them exactly (N5 G532)\n"
             "# TYPE carthage_repeat_turn_total counter\ncarthage_repeat_turn_total "
          << repeat_turn << ".0\n";
        o << "# HELP carthage_repeat_turn_ended_total /v1/messages answers replaced by an end of turn (--repeat-turn "
             "end)\n# TYPE carthage_repeat_turn_ended_total counter\ncarthage_repeat_turn_ended_total "
          << repeat_ended << ".0\n";
        o << "# HELP carthage_repeat_nudge_total /v1/messages prompts given the repeat reminder (--repeat-turn nudge)\n"
             "# TYPE carthage_repeat_nudge_total counter\ncarthage_repeat_nudge_total "
          << repeat_nudged << ".0\n";
        o << "# HELP carthage_repeat_turn_spared_total /v1/messages repeats served because no edit had succeeded yet "
             "(--repeat-turn-unedited hold or remind, N5 G695)\n# TYPE carthage_repeat_turn_spared_total counter\n"
             "carthage_repeat_turn_spared_total " << repeat_spared << ".0\n";
        o << "# HELP carthage_repeat_turn_reminded_total /v1/messages prompts given a no-edit reminder, the first and "
             "the later ones (--repeat-turn-unedited hold or remind, N5 G695)\n"
             "# TYPE carthage_repeat_turn_reminded_total counter\n"
             "carthage_repeat_turn_reminded_total " << repeat_reminded << ".0\n";
        o << "# HELP carthage_repeat_turn_reminded_later_total those of carthage_repeat_turn_reminded_total given the "
             "second text: more than N identical answers at the history's tail (--repeat-turn-unedited hold, N5 G719)\n"
             "# TYPE carthage_repeat_turn_reminded_later_total counter\n"
             "carthage_repeat_turn_reminded_later_total " << repeat_reminded_later << ".0\n";
        o << "# HELP carthage_repeat_turn_ended_unedited_total those of carthage_repeat_turn_ended_total ended at the "
             "cap with no successful edit (--repeat-turn-unedited hold, --repeat-turn-unedited-limit, N5 G719)\n"
             "# TYPE carthage_repeat_turn_ended_unedited_total counter\n"
             "carthage_repeat_turn_ended_unedited_total " << repeat_ended_unedited << ".0\n";
        o << "# HELP carthage_repeat_turn_reminded_edited_total those of carthage_repeat_turn_reminded_total given "
             "after a successful edit (--repeat-turn-edited remind, N5 G731)\n"
             "# TYPE carthage_repeat_turn_reminded_edited_total counter\n"
             "carthage_repeat_turn_reminded_edited_total " << repeat_reminded_edited << ".0\n";
        o << "# HELP carthage_dup_calls_dropped_total /v1/messages tool calls dropped as a copy of the call before them "
             "in the same reply (--dup-calls drop or required, N5 G695 a, G773)\n# TYPE carthage_dup_calls_dropped_total counter\n"
             "carthage_dup_calls_dropped_total " << dup_calls << ".0\n";
        o << "# HELP carthage_tool_results_reordered_total user messages of /v1/messages and count_tokens requests "
             "whose tool results were put in call order (--tool-result-order call, N5 G629; a history sent again is "
             "counted again)\n# TYPE carthage_tool_results_reordered_total counter\n"
             "carthage_tool_results_reordered_total " << results_reordered << ".0\n";
        o << "# HELP carthage_truncated_calls_total /v1/messages replies the length limit ended inside a tool call "
             "(--truncated-call: not served under note, sent as text under raw)\n"
             "# TYPE carthage_truncated_calls_total counter\ncarthage_truncated_calls_total " << truncated_calls << ".0\n";
        o << "# HELP carthage_stagnation_notes_total stagnation notes on the last user message of a /v1/messages "
             "request (--stagnation-note on, N5 G707): level 1 the second occurrence, 2 the third, 3 later ones; the "
             "notes of earlier messages, rendered again with the history, are not counted, nor any when the history "
             "ends with an assistant message; a request sent again is counted again\n"
             "# TYPE carthage_stagnation_notes_total counter\n";
        for (int l = 0; l < 3; ++l)  // always written, 0 when off: a stable scrape schema
            o << "carthage_stagnation_notes_total{level=\"" << l + 1 << "\"} " << stagnation_notes[l] << ".0\n";
        o << "# HELP carthage_stagnation_cycle_notes_total cycle notes on the last user message of a /v1/messages "
             "request (--stagnation-cycle on, N5 G765): the last answers repeat the calls of the ones before them with "
             "no successful edit; counted as carthage_stagnation_notes_total is\n"
             "# TYPE carthage_stagnation_cycle_notes_total counter\ncarthage_stagnation_cycle_notes_total "
          << stagnation_cycle_notes << ".0\n";
        o << "# HELP carthage_pre_stop_reviews_total /v1/messages answers the model ended with no tool call after a "
             "successful edit, continued once with the review sentence (--pre-stop-review on, N5 G723): then=\"any\" "
             "all of them, \"call\" those whose continuation holds a tool call, \"stop\" those the model ended again "
             "without one\n# TYPE carthage_pre_stop_reviews_total counter\n";
        for (int l = 0; l < 3; ++l)  // always written, 0 when off: a stable scrape schema
            o << "carthage_pre_stop_reviews_total{then=\"" << (l == 0 ? "any" : l == 1 ? "call" : "stop") << "\"} " << pre_stop[l] << ".0\n";
        if (end_gate_on) {  // every label combination written: a stable scrape schema under on
            o << "# HELP carthage_end_gate_total end-gate blocks fed (--end-gate on, G791): trigger stop (C1, the model "
                 "ended its answer) or repeat (C2, at the request after a spare); pick the template; then \"call\" the "
                 "answer holds a tool call after it, \"end\" the model ended without one, \"cut\" anything else\n"
                 "# TYPE carthage_end_gate_total counter\n";
            for (const char* t : {"stop", "repeat"})
                for (const char* p : {"failed", "universal", "noedit"})
                    for (const char* th : {"call", "end", "cut"}) {
                        const auto it = end_gate.find(std::string(t) + "," + p + "," + th);
                        o << "carthage_end_gate_total{trigger=\"" << t << "\",pick=\"" << p << "\",then=\"" << th << "\"} "
                          << (it == end_gate.end() ? 0 : it->second) << ".0\n";
                    }
            o << "# HELP carthage_end_gate_spared_total /v1/messages answers the repeat guard would end, served whole so "
                 "that the next answer starts with the block (--end-gate on, G791)\n"
                 "# TYPE carthage_end_gate_spared_total counter\ncarthage_end_gate_spared_total " << end_gate_spared << ".0\n";
            o << "# HELP carthage_end_gate_fact_notes_total name-fact notes (N1) on the last user message of a "
                 "/v1/messages request (--end-gate on, G791); counted as carthage_stagnation_notes_total is\n"
                 "# TYPE carthage_end_gate_fact_notes_total counter\ncarthage_end_gate_fact_notes_total "
              << end_gate_fact_notes << ".0\n";
            o << "# HELP carthage_end_gate_open_at_end_total requirement rows open or stale and not named by a block when "
                 "an answer ends the turn (end_turn) under --end-gate on (G791)\n"
                 "# TYPE carthage_end_gate_open_at_end_total counter\ncarthage_end_gate_open_at_end_total "
              << end_gate_open_at_end << ".0\n";
            o << "# HELP carthage_end_gate_u_criterion_total the call bound to a U block holds two of its row's literals, "
                 "or one and its error name (yes), not (no), or the row has no literal (na); counted at the request after "
                 "the block (--end-gate on, G791)\n# TYPE carthage_end_gate_u_criterion_total counter\n";
            for (int k = 0; k < 3; ++k)
                o << "carthage_end_gate_u_criterion_total{met=\"" << (k == 0 ? "yes" : k == 1 ? "no" : "na") << "\"} "
                  << end_gate_u[k] << ".0\n";
        }
        if (ledger_on) {
            o << "# HELP carthage_ledger_list_total requirement lists the server wrote for a tool result (--ledger server, "
                 "stage 1b): memo misses that ran the extraction; a memo hit writes the same note and is not counted\n"
                 "# TYPE carthage_ledger_list_total counter\ncarthage_ledger_list_total " << ledger_lists << ".0\n";
            o << "# HELP carthage_ledger_list_seconds_total wall time of those lists (helper runs and the internal "
                 "generations)\n# TYPE carthage_ledger_list_seconds_total counter\ncarthage_ledger_list_seconds_total "
              << jnum(ledger_seconds) << "\n";
            o << "# HELP carthage_ledger_units_cut_total source units past the writer's cap (MAX_UNITS), not asked\n"
                 "# TYPE carthage_ledger_units_cut_total counter\ncarthage_ledger_units_cut_total " << ledger_cut << ".0\n";
            o << "# HELP carthage_ledger_list_failed_total lists not written: the helper could not start (spawn), ran past "
                 "--ledger-timeout (timeout), failed (exit), answered no JSON (json), the internal generation failed "
                 "(generate) or no line was kept (empty); the request is served without that note\n"
                 "# TYPE carthage_ledger_list_failed_total counter\n";
            for (const char* w : {"spawn", "timeout", "exit", "json", "generate", "empty"}) {
                const auto it = ledger_failed.find(w);
                o << "carthage_ledger_list_failed_total{why=\"" << w << "\"} " << (it == ledger_failed.end() ? 0 : it->second)
                  << ".0\n";
            }
        }
        o << "# HELP carthage_reply_repeat_stopped_total replies stopped because they repeated themselves "
             "(--reply-repeat stop, N5 G640)\n# TYPE carthage_reply_repeat_stopped_total counter\n"
             "carthage_reply_repeat_stopped_total " << reply_repeat_stopped << ".0\n";
        o << "# HELP carthage_lookup_passes_total lookup verify passes by drafted and accepted tokens\n"
          << "# TYPE carthage_lookup_passes_total counter\n";
        for (int i = 0; i < 240; ++i)
            if (lookup[i])
                o << "carthage_lookup_passes_total{drafted=\"" << i / 16 + 1 << "\",accepted=\"" << i % 16 << "\"} "
                  << lookup[i] << ".0\n";
        return o.str();
    }
};

// ---------------------------------------------------------------- requests

struct Message { std::string role, content; };

struct Request {
    bool chat = false;
    std::string model, prompt;
    std::vector<Message> messages;
    std::string template_kwargs;  // the chat_template_kwargs object's JSON members ("" none)
    std::string reserved_kwarg;   // a chat_template_kwargs key the server sets itself ("" none)
    bool kwarg_thinking = false;  // chat_template_kwargs sets enable_thinking (refused under --thinking on / off)
    long long max_tokens = -1, max_completion_tokens = -1, seed = -1;
    double temperature = NAN, top_p = NAN, min_p = NAN, repetition_penalty = NAN, presence_penalty = NAN,
           frequency_penalty = NAN;
    long long top_k = -1, n = 1, top_logprobs = -1;
    int logprobs_kind = 0;  // 0 absent / null / false, 1 true, 2 an integer (logprobs_n)
    long long logprobs_n = 0;
    std::vector<std::string> stops;
    std::vector<std::pair<std::string, double>> logit_bias;
    bool stream = false, include_usage = false, has_stream_options = false;
    std::optional<cj::Value> prediction;  // X5 predicted output (validated when the request is prepared)
    // /v1/messages: the mapped chat context's messages JSON (rendered instead of `messages`), and max_tokens as an upper
    // bound clamped to the context room instead of refused
    std::string messages_json;
    bool clamp_max_tokens = false;
};


// pydantic strict-mode checks, field by field, in the model's field order (the first error is the one reported)
struct Fields {
    const cj::Value& o;
    std::string at;  // loc prefix for nested models ("messages.0.")
    [[noreturn]] void fail(const std::string& name, const std::string& msg) const { throw bad(at + name + ": " + msg, at + name); }
    const cj::Value* get(const std::string& k) const { return o.has(k) ? &o[k] : nullptr; }
    bool null_or_absent(const std::string& k) const { const cj::Value* v = get(k); return !v || v->kind == cj::Value::Null; }
    double number(const std::string& k) const {  // every float field here is range-constrained: NaN / inf fail it
        const cj::Value& v = o[k];
        if (v.kind != cj::Value::Num) fail(k, "Input should be a valid number");
        if (!std::isfinite(v.num)) fail(k, "Input should be a finite number");
        return v.num;
    }
    long long integer(const std::string& k) const {
        const cj::Value& v = o[k];
        if (v.kind != cj::Value::Num || !v.is_int) fail(k, "Input should be a valid integer");
        if (!v.int_exact) fail(k, "Input should be a valid integer (out of range)");
        return v.ival;
    }
    bool boolean(const std::string& k) const {
        const cj::Value& v = o[k];
        if (v.kind != cj::Value::Bool) fail(k, "Input should be a valid boolean");
        return v.b;
    }
    const std::string& str(const std::string& k) const {
        const cj::Value& v = o[k];
        if (v.kind != cj::Value::Str) fail(k, "Input should be a valid string");
        return v.str;
    }
};

std::string compact_json(const cj::Value& v) {  // re-serialise a parsed JSON value (document key order)
    switch (v.kind) {
        case cj::Value::Null: return "null";
        case cj::Value::Bool: return v.b ? "true" : "false";
        case cj::Value::Num: return v.is_int && v.int_exact ? std::to_string(v.ival) : jnum(v.num);
        case cj::Value::Str: return jstr(v.str);
        case cj::Value::Arr: {
            std::string o = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) { if (i) o += ", "; o += compact_json(v.arr[i]); }
            return o + "]";
        }
        case cj::Value::Obj: {
            std::string o = "{";
            for (size_t i = 0; i < v.keys.size(); ++i) {
                if (i) o += ", ";
                o += jstr(v.keys[i]) + ": " + compact_json(v.obj.at(v.keys[i]));
            }
            return o + "}";
        }
    }
    return "null";
}

Request parse_request(const std::string& body, bool chat) {
    cj::Value j;
    try {
        j = cj::parse(body);
    } catch (const std::exception&) {
        throw bad("invalid request");
    }
    if (j.kind != cj::Value::Obj) throw bad("invalid request");
    static const std::vector<std::string> common = {
        "model", "max_tokens", "max_completion_tokens", "temperature", "top_p", "seed", "stop", "stream", "stream_options",
        "n", "user", "top_k", "min_p", "repetition_penalty", "presence_penalty", "frequency_penalty", "logit_bias",
        "logprobs", "top_logprobs", "best_of", "echo", "suffix", "tools", "tool_choice", "functions", "function_call",
        "response_format", "parallel_tool_calls", "prediction"};
    std::vector<std::string> fields = common;
    if (chat) { fields.push_back("messages"); fields.push_back("chat_template_kwargs"); }
    else fields.push_back("prompt");
    Fields f{j, ""};
    Request r;
    r.chat = chat;
    // in the pydantic model's field order
    if (!j.has("model")) f.fail("model", "Field required");
    r.model = f.str("model");
    if (!f.null_or_absent("max_tokens")) { r.max_tokens = f.integer("max_tokens"); if (r.max_tokens < 1) f.fail("max_tokens", "Input should be greater than or equal to 1"); }
    if (!f.null_or_absent("max_completion_tokens")) { r.max_completion_tokens = f.integer("max_completion_tokens"); if (r.max_completion_tokens < 1) f.fail("max_completion_tokens", "Input should be greater than or equal to 1"); }
    if (!f.null_or_absent("temperature")) {
        r.temperature = f.number("temperature");
        if (r.temperature < 0 || r.temperature > 2) f.fail("temperature", "Input should be in [0, 2]");
        if (r.temperature > 0 && r.temperature < 1e-3) f.fail("temperature", "Value error, temperature must be 0 (greedy) or >= 0.001");
    }
    if (!f.null_or_absent("top_p")) { r.top_p = f.number("top_p"); if (!(r.top_p > 0 && r.top_p <= 1)) f.fail("top_p", "Input should be in (0, 1]"); }
    if (!f.null_or_absent("seed")) { r.seed = f.integer("seed"); if (r.seed < 0) f.fail("seed", "Input should be in [0, 2^63)"); }
    if (!f.null_or_absent("stop")) {
        const cj::Value& v = j["stop"];
        if (v.kind == cj::Value::Str) r.stops.push_back(v.str);
        else if (v.kind == cj::Value::Arr) {
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (v.arr[i].kind != cj::Value::Str) f.fail("stop.str", "Input should be a valid string");  // the union's first branch, as pydantic
                r.stops.push_back(v.arr[i].str);
            }
        } else f.fail("stop.str", "Input should be a valid string");  // pydantic names a union's first branch
    }
    if (!f.null_or_absent("stream")) r.stream = f.boolean("stream");
    if (!f.null_or_absent("stream_options")) {
        const cj::Value& v = j["stream_options"];
        if (v.kind != cj::Value::Obj) f.fail("stream_options", "Input should be a valid dictionary");
        r.has_stream_options = !v.keys.empty();
        for (const auto& k : v.keys) {
            if (v[k].kind != cj::Value::Bool) f.fail("stream_options." + k, "Input should be a valid boolean");
            if (k == "include_usage") r.include_usage = v[k].b;
        }
        for (const auto& k : v.keys) if (k != "include_usage") throw bad("stream_options supports include_usage only", "stream_options");
    }
    if (!f.null_or_absent("n")) { r.n = f.integer("n"); if (r.n < 1) f.fail("n", "Input should be greater than or equal to 1"); }
    if (!f.null_or_absent("user")) f.str("user");
    if (!f.null_or_absent("top_k")) { r.top_k = f.integer("top_k"); if (r.top_k < 0) f.fail("top_k", "Input should be greater than or equal to 0"); }
    if (!f.null_or_absent("min_p")) { r.min_p = f.number("min_p"); if (r.min_p < 0 || r.min_p > 1) f.fail("min_p", "Input should be in [0, 1]"); }
    if (!f.null_or_absent("repetition_penalty")) { r.repetition_penalty = f.number("repetition_penalty"); if (!(r.repetition_penalty >= 0.01 && r.repetition_penalty <= 100)) f.fail("repetition_penalty", "Input should be in [0.01, 100]"); }  // a float, finite after scaling any logit
    for (const char* k : {"presence_penalty", "frequency_penalty"}) {
        if (f.null_or_absent(k)) continue;
        const double v = f.number(k);
        if (v < -2 || v > 2) f.fail(k, "Input should be in [-2, 2]");
        (std::string(k) == "presence_penalty" ? r.presence_penalty : r.frequency_penalty) = v;
    }
    if (!f.null_or_absent("logit_bias")) {
        const cj::Value& v = j["logit_bias"];
        if (v.kind != cj::Value::Obj) f.fail("logit_bias", "Input should be a valid dictionary");
        for (const auto& k : v.keys) {
            if (v[k].kind != cj::Value::Num) f.fail("logit_bias." + k, "Input should be a valid number");
            r.logit_bias.emplace_back(k, v[k].num);
        }
    }
    if (!f.null_or_absent("logprobs")) {
        const cj::Value& v = j["logprobs"];
        if (v.kind == cj::Value::Bool) r.logprobs_kind = v.b ? 1 : 0;
        else if (v.kind == cj::Value::Num && v.is_int && v.int_exact) { r.logprobs_kind = 2; r.logprobs_n = v.ival; }
        else f.fail("logprobs.bool", "Input should be a valid boolean");
    }
    if (!f.null_or_absent("top_logprobs")) { r.top_logprobs = f.integer("top_logprobs"); if (r.top_logprobs < 0 || r.top_logprobs > 20) f.fail("top_logprobs", "Input should be in [0, 20]"); }
    if (!f.null_or_absent("best_of")) f.integer("best_of");
    if (!f.null_or_absent("echo")) f.boolean("echo");
    if (!f.null_or_absent("suffix")) f.str("suffix");
    for (const char* k : {"tools", "functions"}) if (!f.null_or_absent(k) && j[k].kind != cj::Value::Arr) f.fail(k, "Input should be a valid list");
    if (!f.null_or_absent("parallel_tool_calls")) f.boolean("parallel_tool_calls");
    if (!f.null_or_absent("prediction")) {
        if (j["prediction"].kind != cj::Value::Obj) f.fail("prediction", "Input should be a valid dictionary");
        r.prediction = j["prediction"];
    }
    if (chat) {
        if (!j.has("messages")) f.fail("messages", "Field required");
        const cj::Value& ms = j["messages"];
        if (ms.kind != cj::Value::Arr) f.fail("messages", "Input should be a valid list");
        for (size_t i = 0; i < ms.arr.size(); ++i) {
            const cj::Value& m = ms.arr[i];
            const std::string at = "messages." + std::to_string(i) + ".";
            if (m.kind != cj::Value::Obj) throw bad(at.substr(0, at.size() - 1) + ": Input should be a valid dictionary", at.substr(0, at.size() - 1));
            Fields mf{m, at};
            if (!m.has("role")) mf.fail("role", "Field required");
            Message msg;
            msg.role = mf.str("role");
            if (msg.role != "system" && msg.role != "user" && msg.role != "assistant")
                mf.fail("role", "Value error, role must be system, user or assistant (developer and tool messages: ROADMAP P5)");
            if (!m.has("content")) mf.fail("content", "Field required");
            const cj::Value& c = m["content"];
            // Union[str, List[Part]]: any failure is reported at the union's first branch, as pydantic does
            const auto content_fail = [&] { mf.fail("content.str", "Input should be a valid string"); };
            if (c.kind == cj::Value::Str) msg.content = c.str;
            else if (c.kind == cj::Value::Arr) {
                bool bad_part = false;
                for (const cj::Value& part : c.arr) {
                    if (part.kind != cj::Value::Obj || !part.has("type") || part["type"].kind != cj::Value::Str) content_fail();
                    for (const auto& k : part.keys) if (k != "type" && k != "text") content_fail();
                    const bool no_text = !part.has("text") || part["text"].kind == cj::Value::Null;
                    if (!no_text && part["text"].kind != cj::Value::Str) content_fail();
                    if (!no_text) msg.content += part["text"].str;
                    if (part["type"].str != "text" || no_text) bad_part = true;
                }
                if (bad_part) msg.content = std::string("\0bad", 4);
            } else content_fail();
            if (!mf.null_or_absent("name")) {
                mf.str("name");
                mf.fail("name", "Value error, message names are not supported yet (ROADMAP P5)");
            }
            for (const auto& k : m.keys) if (k != "role" && k != "content" && k != "name") mf.fail(k, "Extra inputs are not permitted");
            r.messages.push_back(msg);
        }
        if (!f.null_or_absent("chat_template_kwargs")) {
            const cj::Value& v = j["chat_template_kwargs"];
            if (v.kind != cj::Value::Obj) f.fail("chat_template_kwargs", "Input should be a valid dictionary");
            for (const auto& k : v.keys) {
                const auto kd = v[k].kind;
                if (kd != cj::Value::Bool && kd != cj::Value::Num && kd != cj::Value::Str) f.fail("chat_template_kwargs." + k, "Input should be a scalar");
                r.template_kwargs += (r.template_kwargs.empty() ? "" : ", ") + jstr(k) + ": " + compact_json(v[k]);
            }
            r.kwarg_thinking = v.has("enable_thinking");
            for (const char* k : {"messages", "tools", "add_generation_prompt"})
                if (v.has(k) && r.reserved_kwarg.empty()) r.reserved_kwarg = k;
        }
    } else {
        if (!j.has("prompt")) f.fail("prompt", "Field required");
        r.prompt = f.str("prompt");
    }
    for (const auto& k : j.keys)  // unknown fields: refused (pydantic extra="forbid"), after the declared fields' errors
        if (std::find(fields.begin(), fields.end(), k) == fields.end()) throw bad(k + ": Extra inputs are not permitted", k);
    // check_supported (serving/app.py), in its order
    static const std::vector<std::pair<std::string, std::string>> unsupported = {
        {"best_of", "later"}, {"echo", "later"}, {"suffix", "later"}, {"tools", "P5"}, {"tool_choice", "P5"},
        {"functions", "P5"}, {"function_call", "P5"}, {"response_format", "P5"}, {"parallel_tool_calls", "P5"}};
    for (const auto& [k, item] : unsupported) {
        if (f.null_or_absent(k)) continue;
        if (k == "echo" && j[k].kind == cj::Value::Bool && !j[k].b) continue;
        throw bad(k + " is not supported by this server yet (ROADMAP " + item + ")", k);
    }
    if (r.logit_bias.size() > 300) throw bad("logit_bias: at most 300 tokens", "logit_bias");
    for (const auto& [k, v] : r.logit_bias) {
        bool digits = !k.empty();
        for (unsigned char c : k) digits &= c >= '0' && c <= '9';
        if (!digits || !(v >= -100 && v <= 100)) throw bad("logit_bias maps token ids (digits) to values in [-100, 100]", "logit_bias");
    }
    if (r.max_tokens >= 0 && r.max_completion_tokens >= 0 && r.max_tokens != r.max_completion_tokens)
        throw bad("max_tokens and max_completion_tokens disagree", "max_tokens");
    if (r.has_stream_options && !r.stream) throw bad("stream_options requires stream=true", "stream_options");
    return r;
}

// N5 G695 a: the reply parser's rule for a repeated call under this configuration, the same for the writer, the warm
// and the repeat check. TEST ONLY (CARTHAGE_TEST_FAULT): dup_calls_anywhere, a copy is dropped wherever it stands.
inline am::Dups dup_mode(const Config& cfg) {
    static const bool anywhere = test_fault("dup_calls_anywhere");
    return !cfg.dup_drop ? am::Dups::keep : anywhere ? am::Dups::drop_anywhere : cfg.dup_required ? am::Dups::required : am::Dups::drop;
}

// --truncated-call: the reply mode of one /v1/messages request, the same for the writer, the warm and the repeat
// check: note until the request's own history ends with --truncated-call-notes marked replies (am::cut_run), then
// end. A function of the configuration and the body only, so a request sent again gets the same mode. TEST ONLY
// (CARTHAGE_TEST_FAULT): truncated_call_unbounded, the bound is never applied.
inline am::Cut cut_mode(const Config& cfg, const cj::Value& body) {
    static const bool unbounded = test_fault("truncated_call_unbounded");
    if (!cfg.truncated_note) return am::Cut::raw;
    return unbounded || am::cut_run(body) < cfg.truncated_notes ? am::Cut::note : am::Cut::end;
}

// --truncated-call-dir: one cut call, whole, in a new file of the directory (mode 0600: it is generated text of the
// user's session). The name holds the process, the cut's number in it and the mark's ref, so the mark in a client's
// transcript finds its file. Returns the path, "" when no directory is set or the file could not be written (the
// caller's stderr line says which). A file that could not be written whole is removed: a file there is always the
// whole call its name refers to. A name that exists (a file of an earlier process with the same pid) is never
// written over: the next number is taken, at most KEEP_TRIES times (a stated bound: a directory holding that many
// consecutive numbers of this pid and ref is reported as not kept). TEST ONLY (CARTHAGE_TEST_FAULT): truncated_dir_short_write, the write stops after
// the first byte.
inline std::string keep_cut(const Config& cfg, const std::string& text) {
    static std::atomic<long> seq{0};
    static const bool short_write = test_fault("truncated_dir_short_write");
    if (cfg.truncated_dir.empty()) return "";
    static constexpr int KEEP_TRIES = 1000;
    std::string path;
    int fd = -1;
    for (int tries = 0; tries < KEEP_TRIES; ++tries) {
        path = cfg.truncated_dir + "/cut-" + std::to_string((long)getpid()) + "-" + std::to_string(++seq) + "-" +
               am::cut_ref(text) + ".txt";
        fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd >= 0 || errno != EEXIST) break;
    }
    if (fd < 0) return "";
    size_t done = 0;
    while (done < text.size()) {
        const ssize_t w = write(fd, text.data() + done, short_write ? 1 : text.size() - done);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) break;
        done += (size_t)w;
        if (short_write) break;
    }
    const bool whole = done == text.size();
    if (close(fd) == 0 && whole) return path;
    unlink(path.c_str());
    return "";
}

inline const char* repeat_name(Config::Repeat r) {
    return r == Config::Repeat::off ? "off" : r == Config::Repeat::count ? "count" : r == Config::Repeat::end ? "end" : "nudge";
}

// ---------------------------------------------------------------- the server state

struct Choice {
    std::string text;
    int tokens = 0;
    std::string finish = "length";
    bool overflow = false;
    // N5 G532: the first choice repeats the answer before it (detect_repeat): the identical answers before it in the request's own
    // history (0: not a repeat; set before its done event)
    int repeat = 0;
    bool warmable = false;    // the engine ran to a stop id or the length limit (its prompt stays cached)
    std::string stop_string;   // the stop string that ended it ("" none)
    long reused = 0;           // prompt rows the engine reused (EC1 v1)
    std::vector<int32_t> ids;  // the first choice's emitted tokens (H03 warms prompt + these; G532 compares them)
    std::vector<std::tuple<int32_t, float, std::vector<std::pair<int32_t, float>>>> lps;
};

// how the choice ended, as the Anthropic parser takes it: the one mapping for the /v1/messages writer, the repeat
// check and the warm (Codex round 5, #1: the check mapped every answer as an eos one)
inline am::Finish finish_of(const Choice& c) {
    return !c.stop_string.empty() ? am::Finish::stop_sequence : c.finish == "stop" ? am::Finish::eos : am::Finish::length;
}

struct Event {  // engine -> connection
    int index;
    std::string text;
    std::vector<std::tuple<int32_t, float, std::vector<std::pair<int32_t, float>>>> lps;
    bool done = false;  // choice `index` finished
    size_t size = 0;
};

// N5 G723, --pre-stop-review on: the sentence a stop without a call is continued with, once per conversation. Plain
// ASCII with no character JSON escapes, so the history holds it byte for byte.
inline const char* const PRE_STOP_TEXT =
    "Before finishing, I check the change against the request itself, not only against my own tests: I reread the "
    "request, run the changed code on the inputs its wording is about (boundaries, empty input, ties, exact output "
    "format) and compare the raw output with that wording. If they differ I fix the code; if the request contradicts "
    "an existing test or comment I say so.";
// N5 G734, --pre-stop-review call: the sentence the format's own call opening follows (the T1 of `on`: a statement
// alone was followed by a tool call 0 times of 16). It names no tool, command or language; the model fills the call.
inline const char* const PRE_STOP_CALL_TEXT =
    "Before finishing, I run the changed code on the inputs the wording of the request is about (boundaries, empty input, "
    "ties, exact output format) and compare the raw output with that wording:";
// N5 G736, --pre-stop-review contract: as PRE_STOP_CALL_TEXT, the inputs taken from the written contract (T1 of
// `call`: in 4 of 5 failures the failing clause was stated in text the model had read, and its check left it out).
inline const char* const PRE_STOP_CONTRACT_TEXT =
    "Before finishing, I check the change against what is written, sentence by sentence (the request, and the "
    "documented behaviour of the code I changed and of the code that calls it): for each stated rule, each stated "
    "error and each stated limit on both of its sides, I run one safe input and print the expected value next to the "
    "actual one:";
// a conversation is continued once: any of the sentences in it means done, under every mode
inline bool pre_stop_done(const std::string& t) {
    return t.find(PRE_STOP_TEXT) != std::string::npos || t.find(PRE_STOP_CALL_TEXT) != std::string::npos ||
           t.find(PRE_STOP_CONTRACT_TEXT) != std::string::npos;
}

struct Job {
    // the engine wakes the connection thread through this pipe; the connection thread polls it together with the
    // client's socket, so it holds no lock while waiting and sees a hang-up as soon as one arrives
    int wake[2] = {-1, -1};
    Job() {
        if (pipe2(wake, O_NONBLOCK | O_CLOEXEC) != 0) throw std::runtime_error("pipe2 failed");
    }
    ~Job() { close(wake[0]); close(wake[1]); }
    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;
    void notify() const { const char b = 1; (void)!write(wake[1], &b, 1); }  // a full pipe already holds a wake-up
    std::vector<int32_t> ids;
    std::vector<int32_t> pred;  // X5 predicted-output ids (exact drafts; plain greedy runs only)
    std::string chat_msgs, chat_kwargs;  // chat requests: the rendered messages JSON and template kwargs (H03-T warm)
    // /v1/messages: the answer -> its assistant message JSON as the next request maps it (unset: the raw text)
    std::function<std::string(const std::string&, am::Finish)> reply_turn;
    // /v1/messages: the request's own last assistant message, mapped as reply_turn maps an answer ("" when none; G532),
    // and the run of assistant messages identical to it at the history's tail (am::assistant_tail_run)
    std::string history_turn;
    int history_run = 0;
    bool result_changed = false;  // N5 G771 (--repeat-turn-results same): the last two identical answers got different results
    // N5 G723, --pre-stop-review on: the review sentence's ids when this request may be continued once (empty: never),
    // and the text that marks a tool call in the answer (an answer holding it is not a stop without a call)
    // review_then: the text after the continuation that counts as "then a tool call" (on: a call's opening; call: its
    // close, the opening being fed)
    std::vector<int32_t> review_ids;
    std::string review_unless, review_then;
    const char* review_mode = "on";
    bool review_opens = false;  // call mode: the fed text opens the call
    // --end-gate on (G791): gate_c1, the review machinery above feeds the end gate's C1 block; gate_prefix_ids, the C2
    // block and the call opening the answer starts with (the request after a spare); gate_spare, an answer the repeat
    // guard would end is served whole; gate_pick, the fed block's template (the metric's label)
    bool gate_c1 = false, gate_spare = false;
    std::vector<int32_t> gate_prefix_ids;
    const char* gate_pick = "";
    // --ledger server: the server's own generation (the requirement list): no repeat check and no warm, so it touches
    // neither a conversation's repeat count nor the cache a session's next request reuses more than its run does
    bool internal = false;
    am::Think think = am::Think::off;  // /v1/messages: where the reply starts relative to the thinking block (N5 G437)
    bool chat = false;
    int max_new = 0, n = 1, top_lp = -1;
    unsigned long long seed = 0;
    Sampling s;
    std::vector<std::string> stops;
    bool streaming = false;
    std::atomic<bool> cancel{false};
    // results / events
    std::mutex mu;
    std::deque<Event> events;
    size_t buffered = 0;
    bool finished = false;
    std::string failure;  // set when the engine threw
    std::vector<Choice> choices;
    double ttft = -1;
    std::atomic<long> prefill_reused{-1};  // the first choice's reused rows, set before its first event when known
};

struct Server {
    std::atomic<int> connections{0};  // live connection threads (each holds a reference to the server)
    Config cfg;
    Tok tok;
    std::unique_ptr<Backend> eng;
    Metrics metrics;
    std::mutex adm_mu;
    int admitted = 0;
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<std::shared_ptr<Job>> queue;
    std::mutex rate_mu;
    std::list<std::pair<std::string, std::vector<double>>> rate_lru;
    std::unordered_map<std::string, std::list<std::pair<std::string, std::vector<double>>>::iterator> rate_map;
    // --ledger server: the lists written, by the sha256 of what decides them (the request, the files read up to the
    // note's message, the units already listed), least recently used first out past --ledger-memo. A miss recomputes
    // the same bytes (the helper is deterministic and the generation greedy): it costs time, never correctness.
    struct ListMemo {
        size_t units = 0;                // the units of the request and the files so far (the next note numbers on)
        long cut = 0;                    // those past MAX_UNITS
        std::vector<std::string> lines;  // this note's lines (empty: no line kept)
        // a failed list (the helper's timeout, exit or json: they repeat on the same input), kept for the key's life in the memo so a helper that times out
        // costs --ledger-timeout once per list, not once per request of the turn; "" for a list written
        std::string failed;
    };
    std::mutex memo_mu;
    std::list<std::pair<std::string, ListMemo>> memo_lru;
    std::unordered_map<std::string, std::list<std::pair<std::string, ListMemo>>::iterator> memo_map;
    std::optional<ListMemo> memo_get(const std::string& k) {
        std::lock_guard<std::mutex> g(memo_mu);
        const auto it = memo_map.find(k);
        if (it == memo_map.end()) return std::nullopt;
        memo_lru.splice(memo_lru.end(), memo_lru, it->second);
        return it->second->second;
    }
    void memo_put(const std::string& k, ListMemo v) {
        std::lock_guard<std::mutex> g(memo_mu);
        if (memo_map.count(k)) return;
        memo_lru.emplace_back(k, std::move(v));
        memo_map[k] = std::prev(memo_lru.end());
        while (memo_lru.size() > cfg.ledger_memo) {
            memo_map.erase(memo_lru.front().first);
            memo_lru.pop_front();
        }
    }

    void admit() {
        std::lock_guard<std::mutex> g(adm_mu);
        if (admitted >= 1 + cfg.max_queue)
            throw Err{429, "the server is busy; retry later", "rate_limit_error", "", "", {{"Retry-After", std::to_string(cfg.retry_after_s)}}};
        ++admitted;
        std::lock_guard<std::mutex> m(metrics.mu);
        metrics.admitted = admitted;
    }
    void release() {
        std::lock_guard<std::mutex> g(adm_mu);
        --admitted;
        std::lock_guard<std::mutex> m(metrics.mu);
        metrics.admitted = admitted;
    }

    void rate_limit(const std::string& who) {
        if (cfg.rate_per_minute <= 0) return;
        const double now = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
        std::lock_guard<std::mutex> g(rate_mu);
        std::vector<double> q;
        auto it = rate_map.find(who);
        if (it != rate_map.end()) { q = std::move(it->second->second); rate_lru.erase(it->second); rate_map.erase(it); }
        q.erase(std::remove_if(q.begin(), q.end(), [&](double t) { return now - t >= 60.0; }), q.end());
        const bool limited = (int)q.size() >= cfg.rate_per_minute;
        if (!limited) q.push_back(now);
        const double first = q.empty() ? now : q.front();
        rate_lru.emplace_back(who, std::move(q));
        rate_map[who] = std::prev(rate_lru.end());
        while ((int)rate_lru.size() > cfg.rate_clients) { rate_map.erase(rate_lru.front().first); rate_lru.pop_front(); }
        if (limited)
            throw Err{429, "rate limit exceeded", "rate_limit_error", "", "",
                      {{"Retry-After", std::to_string(std::max(1, (int)(60 - (now - first)) + 1))}}};
    }

    // ---- the engine thread: one job at a time; a batching backend (X5 P3) gets each job in its own thread
    std::atomic<int> workers{0};
    void engine_loop() {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> g(q_mu);
                q_cv.wait(g, [&] { return !queue.empty() || g_stop; });
                if (queue.empty()) break;
                job = queue.front();
                queue.pop_front();
            }
            if (eng->concurrent > 1) {
                ++workers;
                try {
                    std::thread([this, job] { run_job(job, false); --workers; }).detach();
                } catch (const std::system_error&) {  // no thread to be had: run it here
                    --workers;
                    run_job(job, false);
                }
            } else {
                run_job(job, true);
            }
        }
        while (workers > 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));  // let in-flight jobs end
    }

    void run_job(const std::shared_ptr<Job>& job, bool may_warm) {
        carthage::trace::Range jr("server.job");
        try {
            for (int i = 0; i < job->n && !job->cancel; ++i) {
                Choice c = generate(*job, i);
                if (i == 0 && !job->internal) c.repeat = detect_repeat(*job, c);  // before the done event: the writer acts on it (G532)
                job->choices.push_back(std::move(c));
                if (job->choices.back().overflow) break;
                push(*job, Event{i, "", {}, true, 0});
            }
        } catch (const std::exception& ex) {
            // the client gets a generic 500 (as serving/app.py); the operator gets the engine's reason (X5: e.g. device
            // memory another process took after startup, research/x5/vram_pressure.py)
            std::fprintf(stderr, "carthage-server: request failed in the engine: %s\n", ex.what());
            std::lock_guard<std::mutex> g(job->mu);
            job->failure = ex.what();
        }
        std::vector<int32_t> next;  // H03: this request's prompt + answer, re-prefilled once the queue is empty
        std::string answer;
        am::Finish how = am::Finish::eos;  // the first choice's (finish_of), set with answer
        {
            std::lock_guard<std::mutex> g(job->mu);
            if (cfg.warm && !job->internal && job->n == 1 && job->failure.empty() && !job->cancel && job->choices.size() == 1 &&
                job->choices[0].warmable && job->ids.size() + job->choices[0].ids.size() <= (size_t)eng->max_len) {
                next = job->ids;
                next.insert(next.end(), job->choices[0].ids.begin(), job->choices[0].ids.end());
                answer = job->choices[0].text;
                how = finish_of(job->choices[0]);
            }
            job->finished = true;
        }
        if (!next.empty() && job->chat) {  // H03-T: the history as the NEXT request's template will render it
            std::string turn = "{\"role\": \"assistant\", \"content\": " + jstr(answer) + "}";
            if (job->reply_turn) {
                try {
                    turn = job->reply_turn(answer, how);
                } catch (const std::exception& ex) {  // never expected (our own blocks); the raw text is still exact
                    std::fprintf(stderr, "carthage-server: the warm's reply mapping failed: %s\n", ex.what());
                }
            }
            std::vector<int32_t> t = rendered_history(*job, turn);
            if (!t.empty() && t.size() <= (size_t)eng->max_len) next = std::move(t);
        }
        // N5 G365: the next request reuses whole blocks of reuse_align rows of its LCP with the cached ids, which are
        // this prompt's without a warm and `next` after one. When both end in the same block the warm moves no boundary
        // and a request arriving meanwhile waits for nothing (a whole expert stream per pass on a MoE): skipped.
        // (counted for every request that could have warmed, without waiting to see whether the engine stays idle)
        if (!next.empty() && may_warm && eng->reuse_align > 0) {
            size_t l = 0;
            while (l < next.size() && l < job->ids.size() && next[l] == job->ids[l]) ++l;
            if (next.size() / eng->reuse_align == l / eng->reuse_align) {
                next.clear();
                std::lock_guard<std::mutex> g(metrics.mu);
                ++metrics.warm_skipped;
            }
        }
        job->notify();
        release();  // the place frees when the engine does
        jr.end();
        // warm only after the engine has been idle cfg.warm_delay_ms: in a tight tool loop the next request arrives
        // within milliseconds and a warm started at once makes it wait (agent ablation: +46% / +55% task time on
        // 1.5B / 3B with an immediate warm); a human's next turn arrives long after the delay
        bool idle = false;
        if (!next.empty() && may_warm) {
            std::unique_lock<std::mutex> g(q_mu);
            idle = !q_cv.wait_for(g, std::chrono::milliseconds(cfg.warm_delay_ms),
                                  [&] { return !queue.empty() || g_stop; });
        }
        if (!next.empty() && idle) {
            carthage::trace::Range wr("server.warm");  // a request arriving now waits for this range
            eng->warm(next);
            std::lock_guard<std::mutex> g(metrics.mu);
            ++metrics.warm_run;
        }
    }

    // N35 stage 6 P5: the snapshot store's counters into the metrics (read_reuse_stats), and after each first answer
    // G532's repeat-turn detection (--repeat-turn count, end, nudge; off detects nothing): a finished first answer
    // that repeats the one before it is counted with one stderr line. The result rides on the choice
    // (Choice::repeat), set before its done event, so the /v1/messages writer can end the turn under --repeat-turn
    // end; every other route serves the answer unchanged.
    //   /v1/messages: the decision is a function of the request and the generated tokens, nothing kept between
    // requests (Codex round 4, #1: with one server-wide previous answer, replies A:X, B:Y, A:X left A's repeat
    // unlinked; before that, Codex P0: Claude Code interleaves side requests on one server). The answer, mapped as the
    // next request maps it (Job::reply_turn, tool_use ids not kept), is compared with the request's own last
    // assistant message (Job::history_turn): equal = a repeat. The client holds and returns the mapped message, never
    // the ids, so two token spellings of one message are one turn there. The count is the run of identical assistant
    // messages at the tail of the request's own history (Job::history_run; Codex on the merge, #2).
    //   The other routes carry no such history: the answer's token ids against the server's previous answer's (ids,
    // never text: two spellings of one text are different answers), counted only, the count 1.
    // TEST ONLY (CARTHAGE_TEST_FAULT): repeat_by_text, the other routes' answers compared by their text;
    // repeat_one_slot, /v1/messages linked through the server's previous answer (its ids and its mapped message);
    // repeat_any_history, the same without the history check; repeat_global_count, one counter for the server.
    // The counters are read in generate, right after the engine's run returns or throws, never after a later engine
    // call. An empty answer (the stop id first) is a completed answer too: compared once a first one exists.
    std::vector<int32_t> last_ids;  // under metrics.mu, with have_last and last_turn
    std::string last_text, last_turn;
    bool have_last = false;
    int mutant_run = 0;  // TEST ONLY (repeat_global_count), under metrics.mu
    void read_reuse_stats() {
        if (!metrics.snap_on) return;
        long long st[Backend::REUSE_STATS];
        if (!eng->reuse_stats(st)) return;
        std::lock_guard<std::mutex> g(metrics.mu);
        std::copy(st, st + Backend::REUSE_STATS, metrics.snap);
    }
    int detect_repeat(const Job& job, const Choice& c) {
        static const bool by_text = test_fault("repeat_by_text");
        // an answer cut by a stream buffer overflow is not a completed one (Codex P5 round 2 #2)
        static const bool any_history = test_fault("repeat_any_history");
        static const bool global_count = test_fault("repeat_global_count");
        static const bool one_slot = test_fault("repeat_one_slot");
        if (cfg.repeat == Config::Repeat::off || job.cancel || c.overflow) return 0;
        std::string turn;  // this answer as the next request's history maps it ("" when it cannot be mapped)
        if (job.reply_turn) {
            try {
                turn = job.reply_turn(c.text, finish_of(c));  // the blocks the client is sent, its finish included
            } catch (const std::exception& ex) {  // never expected (our own blocks): then no later answer repeats it
                std::fprintf(stderr, "carthage-server: the repeat check's reply mapping failed: %s\n", ex.what());
            }
        }
        int repeat;
        {
            std::lock_guard<std::mutex> g(metrics.mu);
            const bool slot = have_last && (by_text ? c.text == last_text : c.ids == last_ids);
            const bool linked = !job.reply_turn || any_history ? slot
                              : one_slot ? slot && !last_turn.empty() && job.history_turn == last_turn
                              : !turn.empty() && turn == job.history_turn;
            mutant_run = linked ? mutant_run + 1 : 0;
            repeat = !linked || job.result_changed ? 0 : global_count ? mutant_run : std::max(1, job.history_run);
            if (repeat) ++metrics.repeat_turn;
            last_ids = c.ids;
            last_text = c.text;
            last_turn = std::move(turn);
            have_last = true;
        }
        if (repeat)
            std::fprintf(stderr, "carthage-server: repeat turn: the answer's %zu token ids %s, %d identical before it "
                         "in its history (N5 G532, --repeat-turn %s)\n", c.ids.size(),
                         job.reply_turn ? "give its conversation's last assistant message again" : "equal the previous answer's",
                         repeat, repeat_name(cfg.repeat));
        return repeat;
    }

    // X5 H03-T: the ids the chat template gives the history including this answer when a further user turn follows
    // (templates such as Qwen3's render an earlier assistant turn differently from the latest one): render messages +
    // the answer's assistant message (turn: JSON) + a sentinel user turn, keep the text before the sentinel. Empty when
    // the sentinel is not found (the caller then warms prompt + emitted ids). Exactness does not depend on it: reuse is
    // still LCP-checked.
    std::vector<int32_t> rendered_history(const Job& job, const std::string& turn) {
        static const std::string sentinel = "carthage-h03-sentinel-7f3a9c";
        const Guarded g = guard_contents(tok, job.chat_msgs);  // N5 G405: as chat_ids encodes the next request
        const auto prefix = [&](const std::string& ms) -> std::string {
            const std::string ctx = "{\"messages\": [" + ms + ", " + turn + ", {\"role\": \"user\", \"content\": " +
                                    jstr(sentinel) + "}], \"add_generation_prompt\": false" +
                                    (job.chat_kwargs.empty() ? "" : ", " + job.chat_kwargs) + "}";
            std::string e;
            const std::string text = tok.chat_text(ctx, &e);
            const size_t at = text.find(sentinel);
            return !e.empty() || at == std::string::npos ? std::string() : text.substr(0, at);
        };
        std::vector<int32_t> ids;
        const std::string t = prefix(job.chat_msgs);
        if (t.empty()) return {};
        if (!g.subs.empty()) {
            const std::string gt = prefix(g.msgs);
            if (!gt.empty() && encode_guarded(tok, gt, g, t, &ids)) return ids;
        }
        return tok.encode(t, false);
    }

    bool push(Job& job, Event ev) {  // false: the client stopped reading (its buffer is full)
        std::lock_guard<std::mutex> g(job.mu);
        if (job.streaming && job.buffered + ev.size > cfg.stream_buffer) return false;
        job.buffered += ev.size;
        job.events.push_back(std::move(ev));
        job.notify();
        return true;
    }

    Choice generate(Job& job, int index) {
        carthage::text::Detokenizer detok;
        carthage::text::StopMatcher stopper(job.stops);
        static const bool rr_ignored = test_fault("reply_repeat_ignored");
        carthage::text::RepeatTail tail((size_t)cfg.rr_copies, (size_t)cfg.rr_bytes,
                                        cfg.reply_repeat ? (size_t)cfg.rr_period : 0);
        Choice c;
        bool stopped = false, repeated = false;
        size_t out_bytes = 0, sent = 0;
        std::vector<size_t> ends;
        std::vector<size_t> id_ends;  // the first choice's ids: each one's byte end in the raw output (G532)
        const auto t0 = Clock::now();
        auto emit = [&](const std::string& text, bool final) {
            out_bytes += text.size();
            size_t k = sent;
            while (k < c.lps.size() && (final || ends[k] <= out_bytes)) ++k;
            Event ev{index, text, {c.lps.begin() + sent, c.lps.begin() + k}, false, text.size()};
            for (const auto& [t, lp, top] : ev.lps) {
                ev.size += 96 + 6 * tok.bytes(t).size();
                for (const auto& alt : top) ev.size += 96 + 6 * tok.bytes(alt.first).size();
            }
            sent = k;
            c.text += text;
            if ((!text.empty() || !ev.lps.empty()) && job.streaming && !push(job, std::move(ev))) c.overflow = true;
        };
        const bool greedy = job.s.temperature <= 0;
        const bool plain = job.top_lp < 0 && job.s.bias.empty() && job.s.repetition_penalty == 1.f &&
                           job.s.presence_penalty == 0.f && job.s.frequency_penalty == 0.f &&
                           (greedy || (job.s.top_k == 0 && job.s.min_p == 0.f));
        Backend::Cb cb = [&](int32_t t, float lp, const std::vector<std::pair<int32_t, float>>& top) {
            if (job.ttft < 0) {
                job.ttft = std::chrono::duration<double>(Clock::now() - t0).count();
                if (index == 0) job.prefill_reused = eng->prefill_reused();
            }
            if (index == 0) {  // what H03 and G532's detection need (Codex H03 r1 #2)
                c.ids.push_back(t);
                id_ends.push_back((id_ends.empty() ? 0 : id_ends.back()) + (tok.special(t) ? 0 : tok.bytes(t).size()));
            }
            if (job.top_lp >= 0) {
                c.lps.emplace_back(t, lp, top);
                ends.push_back((ends.empty() ? 0 : ends.back()) + (tok.special(t) ? 0 : tok.bytes(t).size()));
            }
            const std::string piece = detok.add(tok.special(t) ? "" : tok.bytes(t));
            auto [out, hit] = stopper.feed(piece);
            emit(out, false);
            if (hit) { stopped = true; return false; }
            // N5 G640: the reply repeats itself; the run ends here as at max_tokens (finish 2 -> "length" below)
            if (c.overflow || job.cancel) return false;  // not a repeat stop, even on the token that completes the rule
            if (cfg.reply_repeat && tail.feed(piece) && !rr_ignored) { repeated = true; return false; }
            return true;
        };
        struct Stop {  // N5 G410: the engine reads job.cancel between prefill groups during this run only
            Backend& b;
            ~Stop() { b.set_stop(nullptr); }
        } stop_guard{*eng};
        eng->set_stop(&job.cancel);
        std::pair<int, int> ran;
        long first_reused = -1;  // the request's own reuse: a continuation's run reuses the first run's rows (G723)
        size_t review_at = std::string::npos;  // where the review sentence starts in the answer
        bool review_ran = false;               // the sentence was fed whole and the engine ran again
        // --end-gate on (G791), C2 at the request after a spare: the block and the call opening are the answer's first
        // tokens, fed as the model's own text at the engine's first callback (after the prefill, so the reuse and the
        // first-token time are the run's), and the engine decodes on from prompt + block. A stop string or a full
        // buffer inside them ends the answer there (what was fed counts), as for the pre-stop sentence.
        const int pn = (int)job.gate_prefix_ids.size();
        const bool prefixed = index == 0 && pn && job.n == 1 && job.top_lp < 0 && pn + 1 < job.max_new;
        int pre_fed = 0;
        bool pre_go = true, pre_done = false;
        const auto feed_prefix = [&] {
            pre_done = true;
            while (pre_fed < pn && pre_go) pre_go = cb(job.gate_prefix_ids[(size_t)pre_fed++], 0.f, {});
            return pre_go;
        };
        const Backend::Cb first_fed = [&](int32_t tk, float tlp, const std::vector<std::pair<int32_t, float>>& ttop) {
            if (!pre_done && !feed_prefix()) return false;
            return cb(tk, tlp, ttop);
        };
        try {  // N35 stage 6 P5: the store's counters read right after this run, before any other engine call
            if (prefixed) {
                std::vector<int32_t> ids = job.ids;
                ids.insert(ids.end(), job.gate_prefix_ids.begin(), job.gate_prefix_ids.end());
                ran = eng->run(ids, job.max_new - pn, cfg.stop_ids, job.s, job.seed + index, plain, job.top_lp, first_fed, {});
                if (!pre_done) feed_prefix();  // the engine ended with no token of its own
                ran = pre_go ? std::make_pair(ran.first + pn, ran.second) : std::make_pair(pre_fed, 2);
            } else {
                ran = eng->run(job.ids, job.max_new, cfg.stop_ids, job.s, job.seed + index, plain, job.top_lp, cb, job.pred);
            }
            // N5 G723, --pre-stop-review on: the model ended the answer itself (its end-of-turn token: not a stop
            // string, the token limit, the repeat stop, a cancel or a full buffer) with no tool call in it, and the
            // sentence and at least one token after it fit under max_tokens: the sentence is fed as the model's own
            // text and the answer is decoded on from prompt + answer + sentence. One answer, one stop reason: the
            // second run's.
            const int rn = (int)job.review_ids.size();
            if (index == 0 && rn && job.n == 1 && job.top_lp < 0 && ran.second == 1 && !stopped && !repeated && !c.overflow && !job.cancel &&
                ran.first + rn < job.max_new && c.text.find(job.review_unless) == std::string::npos &&
                !pre_stop_done(c.text)) {
                first_reused = eng->last_reused();
                read_reuse_stats();
                review_at = c.text.size();
                bool go = true;
                int fed = 0;  // a stop string or a full buffer inside the sentence ends the answer there: what was fed counts
                while (fed < rn && go) go = cb(job.review_ids[(size_t)fed++], 0.f, {});
                review_ran = go;
                if (go) {
                    std::vector<int32_t> ids = job.ids;
                    ids.insert(ids.end(), c.ids.begin(), c.ids.end());
                    const auto more = eng->run(ids, job.max_new - ran.first - rn, cfg.stop_ids, job.s, job.seed + index, plain,
                                               job.top_lp, cb, {});
                    ran = {ran.first + rn + more.first, more.second};
                } else {
                    ran = {ran.first + fed, 2};
                }
            }
        } catch (...) {
            read_reuse_stats();
            throw;
        }
        read_reuse_stats();
        const auto [n, finish] = ran;
        if (!stopped) {
            auto [out, hit] = stopper.feed(detok.flush());
            emit(out, false);
            if (hit) stopped = true;
            else emit(stopper.flush(), false);
        }
        if (!stopped) emit("", true);
        c.lps.resize(sent);  // a stop string's tokens are not part of the answer
        if (stopped) {  // nor of its ids (Codex P5 round 2 #1): the ids whose bytes end within the served text
            size_t k = 0;
            while (k < c.ids.size() && id_ends[k] <= c.text.size()) ++k;
            c.ids.resize(k);
        }
        c.tokens = n;
        c.reused = first_reused >= 0 ? first_reused : eng->last_reused();
        if (index == 0 && job.prefill_reused < 0) job.prefill_reused = c.reused;  // no token: no first callback
        if (stopped) c.stop_string = stopper.matched();
        c.warmable = !stopped && !c.overflow && (finish == 0 || finish == 1 || finish == 3);
        c.finish = stopped || finish == 1 ? "stop" : "length";
        if (repeated)
            std::fprintf(stderr, "carthage-server: reply repeat: %zu bytes repeated %zu times at byte %zu of the reply; "
                         "it stops as at max_tokens (N5 G640, --reply-repeat stop)\n", tail.period(), tail.count(),
                         tail.size());
        if (review_at != std::string::npos) {
            bool call = c.text.find(job.review_then, review_at) != std::string::npos;
            // (Codex code review of G734, 2: under `call` the opening is fed, so a call is one the reply's own mapping
            // accepts: a closed tag around text that is no call is served as text and counted as no call)
            if (call && job.review_opens && job.reply_turn) {
                try {
                    call = job.reply_turn(c.text, finish_of(c)).find("\"tool_calls\"") != std::string::npos;  // the message's key
                } catch (const std::exception&) {
                    call = false;
                }
            }
            const bool again = !call && review_ran && c.finish == "stop" && !stopped;
            if (job.gate_c1) {  // --end-gate on (G791): the end gate's C1 block went through the same machinery
                std::fprintf(stderr, "carthage-server: end gate: the answer ended at byte %zu after an edit; the %s block "
                             "was fed (trigger stop), then %s (G791, --end-gate on)\n", review_at, job.gate_pick,
                             call ? "a tool call" : again ? "ended again without one" : "cut");
                std::lock_guard<std::mutex> g(metrics.mu);
                ++metrics.end_gate[std::string("stop,") + job.gate_pick + (call ? ",call" : again ? ",end" : ",cut")];
            } else {
                std::fprintf(stderr, "carthage-server: pre-stop review: the answer ended at byte %zu with no tool call after an "
                             "edit; continued once with the review sentence, then %s (N5 G723 / G734, --pre-stop-review %s)\n",
                             review_at, call ? "a tool call" : again ? "ended again without one" : "cut", job.review_mode);
                std::lock_guard<std::mutex> g(metrics.mu);
                ++metrics.pre_stop[0];
                if (call) ++metrics.pre_stop[1];
                else if (again) ++metrics.pre_stop[2];
            }
        }
        if (prefixed && pre_fed) {  // --end-gate on (G791), C2: the answer started with the block
            bool call = false;
            if (job.reply_turn) {
                try {
                    call = job.reply_turn(c.text, finish_of(c)).find("\"tool_calls\"") != std::string::npos;
                } catch (const std::exception&) {
                    call = false;
                }
            }
            const char* then = call ? "call" : pre_go && c.finish == "stop" && !stopped ? "end" : "cut";
            std::fprintf(stderr, "carthage-server: end gate: the answer starts with the %s block (trigger repeat), then %s "
                         "(G791, --end-gate on)\n", job.gate_pick, then);
            std::lock_guard<std::mutex> g(metrics.mu);
            ++metrics.end_gate[std::string("repeat,") + job.gate_pick + "," + then];
        }
        {
            std::lock_guard<std::mutex> g(metrics.mu);
            if (repeated) ++metrics.reply_repeat_stopped;
            metrics.tokens += n;
            if (index == 0) metrics.prompt += (long)job.ids.size();  // the prompt once per request, not per choice
            if (metrics.reused >= 0) metrics.reused += eng->last_reused();
            eng->lookup_hist(metrics.lookup);  // cumulative in the engine: the latest read is the total
            if (index == 0 && job.ttft >= 0) {
                size_t b = 0;
                while (b < metrics.ttft_bounds.size() && job.ttft > metrics.ttft_bounds[b]) ++b;
                ++metrics.ttft_counts[b];
                metrics.ttft_sum += job.ttft;
            }
        }
        return c;
    }
};

// ---------------------------------------------------------------- HTTP

struct HttpRequest {
    std::string method, path, body, peer;
    std::map<std::string, std::string> headers;  // lower-case names
};

bool write_all(int fd, const std::string& s) {
    size_t off = 0;
    while (off < s.size()) {
        const ssize_t w = send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
        if (w <= 0) { if (w < 0 && errno == EINTR) continue; return false; }
        off += (size_t)w;
    }
    return true;
}

const char* reason(int c) {
    switch (c) {
        case 200: return "OK"; case 400: return "Bad Request"; case 401: return "Unauthorized"; case 404: return "Not Found";
        case 405: return "Method Not Allowed"; case 408: return "Request Timeout"; case 413: return "Content Too Large";
        case 429: return "Too Many Requests"; case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error"; case 503: return "Service Unavailable";
        default: return "Error";
    }
}

void respond(int fd, int status, const std::string& body, const std::string& type = "application/json",
             const std::vector<std::pair<std::string, std::string>>& extra = {}) {
    std::string h = "HTTP/1.1 " + std::to_string(status) + " " + reason(status) + "\r\ncontent-type: " + type +
                    "\r\ncontent-length: " + std::to_string(body.size()) + "\r\nconnection: close\r\n";
    for (const auto& [k, v] : extra) h += k + ": " + v + "\r\n";
    write_all(fd, h + "\r\n" + body);
}

void respond_err(int fd, const Err& e) { respond(fd, e.status, err_body(e), "application/json", e.headers); }

// Reads one request within the deadline; throws Err for a malformed / oversized / slow one. *route: the request line's
// path (query cut) as soon as that line has arrived, so an error thrown later still answers in its route's form.
HttpRequest read_request(int fd, size_t max_body, size_t max_body_messages, std::string* route) {
    const auto deadline = Clock::now() + std::chrono::seconds(30);
    std::string buf;
    auto fill = [&]() {
        const int ms = (int)std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (ms <= 0) throw Err{408, "request timeout", "invalid_request_error", "", "", {}};
        pollfd p{fd, POLLIN, 0};
        const int r = poll(&p, 1, ms);
        if (r == 0) throw Err{408, "request timeout", "invalid_request_error", "", "", {}};
        if (r < 0) throw Err{400, "read failed", "invalid_request_error", "", "", {}};
        char tmp[16384];
        const ssize_t n = recv(fd, tmp, sizeof tmp, 0);
        if (n <= 0) throw Err{0, "", "", "", "", {}};  // the client went away: no response
        buf.append(tmp, (size_t)n);
        const size_t eol = route->empty() ? buf.find("\r\n") : std::string::npos;
        const size_t a = eol == std::string::npos ? eol : buf.find(' '), b = a < eol ? buf.find(' ', a + 1) : eol;
        if (b < eol) *route = buf.substr(a + 1, std::min(b, buf.find('?', a + 1)) - a - 1);
    };
    size_t hend;
    while ((hend = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > 16384) throw Err{431, "request headers too large", "invalid_request_error", "", "", {}};
        fill();
    }
    if (hend > 16384) throw Err{431, "request headers too large", "invalid_request_error", "", "", {}};
    HttpRequest req;
    std::istringstream hs(buf.substr(0, hend));
    std::string line;
    std::getline(hs, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    {
        std::istringstream ls(line);
        std::string target, version, extra;
        ls >> req.method >> target >> version;
        if (ls >> extra || req.method.empty() || target.empty() || target[0] != '/' ||
            (version != "HTTP/1.1" && version != "HTTP/1.0") || std::count(line.begin(), line.end(), ' ') != 2)
            throw Err{400, "malformed request line", "invalid_request_error", "", "", {}};
        req.path = target.substr(0, target.find('?'));
    }
    int count = 0;
    while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (++count > 100) throw Err{431, "too many headers", "invalid_request_error", "", "", {}};
        const size_t c = line.find(':');
        if (c == std::string::npos || c == 0) throw Err{400, "malformed header", "invalid_request_error", "", "", {}};
        std::string k = line.substr(0, c), v = line.substr(c + 1);
        for (char& ch : k) ch = (char)std::tolower((unsigned char)ch);
        v.erase(0, v.find_first_not_of(" \t"));
        v.erase(v.find_last_not_of(" \t") + 1);
        if (k == "content-length" && req.headers.count(k) && req.headers[k] != v)
            throw Err{400, "conflicting content-length", "invalid_request_error", "", "", {}};
        req.headers[k] = v;
    }
    std::string rest = buf.substr(hend + 4);
    const auto te = req.headers.find("transfer-encoding");
    const auto cl = req.headers.find("content-length");
    if (*route == "/v1/messages" || *route == "/v1/messages/count_tokens") max_body = max_body_messages;  // N5 G406
    const Err too_big{413, "request body over " + std::to_string(max_body) + " bytes", "invalid_request_error", "", "", {}};
    if (te != req.headers.end()) {
        std::string t = te->second;
        for (char& ch : t) ch = (char)std::tolower((unsigned char)ch);
        if (t != "chunked" || cl != req.headers.end()) throw Err{400, "unsupported transfer-encoding", "invalid_request_error", "", "", {}};
        // chunked body: size lines, data, terminating zero chunk (trailers ignored)
        std::string body;
        size_t pos = 0;
        buf = rest;
        for (;;) {
            size_t eol;
            while ((eol = buf.find("\r\n", pos)) == std::string::npos) { if (buf.size() - pos > 64) throw Err{400, "malformed chunk", "invalid_request_error", "", "", {}}; fill(); }
            if (eol - pos > 64) throw Err{400, "malformed chunk", "invalid_request_error", "", "", {}};
            const std::string sz = buf.substr(pos, eol - pos);
            char* endp = nullptr;
            const unsigned long long n = std::strtoull(sz.c_str(), &endp, 16);
            if (sz.empty() || (endp && *endp && *endp != ';')) throw Err{400, "malformed chunk", "invalid_request_error", "", "", {}};
            if (n > max_body || body.size() + n > max_body) throw too_big;
            pos = eol + 2;
            if (n == 0) {  // the trailer section (ignored, bounded) and its terminating blank line
                for (size_t lines = 0;; ++lines) {
                    size_t te_end;
                    while ((te_end = buf.find("\r\n", pos)) == std::string::npos) {
                        if (buf.size() - pos > 8192) throw Err{400, "malformed trailer", "invalid_request_error", "", "", {}};
                        fill();
                    }
                    if (te_end - pos > 8192 || lines > 32) throw Err{400, "malformed trailer", "invalid_request_error", "", "", {}};
                    const bool blank = te_end == pos;
                    pos = te_end + 2;
                    if (blank) break;
                }
                break;
            }
            while (buf.size() < pos + n + 2) fill();
            if (buf[pos + n] != '\r' || buf[pos + n + 1] != '\n') throw Err{400, "malformed chunk", "invalid_request_error", "", "", {}};
            body.append(buf, pos, n);
            buf.erase(0, pos + n + 2);  // consumed framing is not kept: memory stays bounded by the body limit
            pos = 0;
        }
        req.body = body;
        return req;
    }
    if (cl != req.headers.end()) {
        const std::string& v = cl->second;
        if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos || v.size() > 12)
            throw Err{400, "malformed content-length", "invalid_request_error", "", "", {}};
        const size_t n = std::stoull(v);
        if (n > max_body) throw too_big;
        buf = rest;
        while (buf.size() < n) fill();
        req.body = buf.substr(0, n);
    }
    return req;
}

// ---------------------------------------------------------------- handlers

std::string tok_text(Server& srv, int32_t t) { return carthage::text::lossy(srv.tok.bytes(t)); }

std::string bytes_list(const std::string& b) {
    std::string o = "[";
    for (size_t i = 0; i < b.size(); ++i) { if (i) o += ", "; o += std::to_string((unsigned char)b[i]); }
    return o + "]";
}

std::string chat_logprobs(Server& srv, const std::vector<std::tuple<int32_t, float, std::vector<std::pair<int32_t, float>>>>& lps) {
    auto one = [&](int32_t t, float lp) {
        return "\"token\": " + jstr(tok_text(srv, t)) + ", \"logprob\": " + jnum(lp) + ", \"bytes\": " + bytes_list(srv.tok.bytes(t));
    };
    std::string o = "{\"content\": [";
    for (size_t i = 0; i < lps.size(); ++i) {
        const auto& [t, lp, top] = lps[i];
        if (i) o += ", ";
        o += "{" + one(t, lp) + ", \"top_logprobs\": [";
        for (size_t k = 0; k < top.size(); ++k) { if (k) o += ", "; o += "{" + one(top[k].first, top[k].second) + "}"; }
        o += "]}";
    }
    return o + "]}";
}

std::string text_logprobs(Server& srv, const std::vector<std::tuple<int32_t, float, std::vector<std::pair<int32_t, float>>>>& lps, size_t offset) {
    std::string toks = "[", lp = "[", top = "[", offs = "[";
    for (size_t i = 0; i < lps.size(); ++i) {
        const auto& [t, l, alts] = lps[i];
        const std::string s = tok_text(srv, t);
        if (i) { toks += ", "; lp += ", "; top += ", "; offs += ", "; }
        toks += jstr(s);
        lp += jnum(l);
        offs += std::to_string(offset);
        offset += carthage::tok::utf8_decode(s).size();
        top += "{";
        for (size_t k = 0; k < alts.size(); ++k) { if (k) top += ", "; top += jstr(tok_text(srv, alts[k].first)) + ": " + jnum(alts[k].second); }
        top += "}";
    }
    return "{\"tokens\": " + toks + "], \"token_logprobs\": " + lp + "], \"top_logprobs\": " + top + "], \"text_offset\": " + offs + "]}";
}

std::string client_of(Server& srv, const HttpRequest& r) {
    if (std::find(srv.cfg.trusted.begin(), srv.cfg.trusted.end(), r.peer) != srv.cfg.trusted.end()) {
        const auto it = r.headers.find("x-forwarded-for");
        if (it != r.headers.end()) {
            std::string last = it->second.substr(it->second.rfind(',') == std::string::npos ? 0 : it->second.rfind(',') + 1);
            last.erase(0, last.find_first_not_of(" \t"));
            last.erase(last.find_last_not_of(" \t") + 1);
            if (!last.empty()) return last;
        }
    }
    return r.peer;
}

// Waits up to ms for a wake-up from the engine or the client's hang-up (true = the client left). No lock is held.
bool wait_wake(const Job& job, int fd, int ms) {
    pollfd p[2] = {{job.wake[0], POLLIN, 0}, {fd, POLLRDHUP, 0}};
    if (poll(p, 2, ms) > 0) {
        if (p[0].revents & POLLIN) {
            char buf[64];
            while (read(job.wake[0], buf, sizeof buf) > 0) {}
        }
        if (p[1].revents & (POLLHUP | POLLERR | POLLRDHUP)) return true;
    }
    return false;
}

// The connection thread's next engine event: false once the job is finished and drained. No lock is held while
// waiting; a hang-up cancels the job (the engine stops at its next token), which the caller sees as job.cancel.
// idle: called after every second without an event (the /v1/messages writer pings from it, N5 G409)
bool next_event(Job& job, int fd, Event* ev, const std::function<void()>& idle = {}) {
    for (;;) {
        {
            std::lock_guard<std::mutex> g(job.mu);
            if (!job.events.empty()) {
                *ev = std::move(job.events.front());
                job.events.pop_front();
                job.buffered -= ev->size;
                return true;
            }
            if (job.finished) return false;
        }
        if (wait_wake(job, fd, 1000)) job.cancel = true;
        else if (idle) idle();
    }
}

void check_model(const Server& srv, const std::string& model) {  // --model-id or a --model-alias
    const auto& a = srv.cfg.aliases;
    if (model != srv.cfg.model_id && std::find(a.begin(), a.end(), model) == a.end())
        throw Err{404, "model '" + model + "' does not exist; this server serves '" + srv.cfg.model_id + "'",
                  "invalid_request_error", "model", "model_not_found", {}};
}

// a chat context (the messages array's members + template kwargs) -> the prompt ids, through the model's own template
// (prompt: the rendered text, for a caller that reads how it ends)
std::vector<int32_t> chat_ids(Server& srv, const std::string& msgs, const std::string& kwargs, std::string* prompt = nullptr) {
    const auto render = [&](const std::string& ms) {
        std::string ctx = "{\"messages\": [" + ms + "], \"add_generation_prompt\": true";
        if (!kwargs.empty()) ctx += ", " + kwargs;
        ctx += "}";
        std::string e;
        std::string text = srv.tok.chat_text(ctx, &e);
        if (!e.empty()) throw bad(e, "messages");
        return text;
    };
    const Guarded g = guard_contents(srv.tok, msgs);  // N5 G405
    const std::string original = render(msgs);
    if (prompt) *prompt = original;
    std::vector<int32_t> ids;
    const bool ok = !g.subs.empty() && encode_guarded(srv.tok, render(g.msgs), g, original, &ids);
    if (!g.subs.empty() || g.missed) {
        std::lock_guard<std::mutex> lk(srv.metrics.mu);
        srv.metrics.control_text_protected += ok ? (long)g.subs.size() : 0;
        srv.metrics.control_text_unprotected += (ok ? 0 : (long)g.subs.size()) + g.missed;
    }
    return ok ? ids : srv.tok.encode(original, false);
}

void messages_reply(Server& srv, int fd, const am::Mapped& m, Job& job, size_t prompt);

// --ledger server (stage 1b): one run of the helper, `python3 -I HELPER OP` (no shell, PATH's python3), `in` written to
// its stdin while its stdout and stderr are read, within timeout_s; then it is killed and reaped. It inherits nothing
// but those three pipes (the server's sockets have no close-on-exec: closefrom 3 in the child, glibc >= 2.34). The
// deadline holds whatever the child does: one that closes its pipes and goes on running, or a poll that fails, ends
// in SIGKILL and a reap, never a blocking wait on a live child. Returns its stdout; *why is "" on success, else spawn
// (it could not start), timeout (the deadline) or exit (a non-zero status, a signal, or a poll error); *err keeps its
// stderr (the --check refusal names the missing module from it).
std::string run_helper(const std::string& helper, const std::string& op, const std::string& in, int timeout_s,
                       std::string* why, std::string* err = nullptr) {
    *why = "spawn";
    int pin[2] = {-1, -1}, pout[2] = {-1, -1}, perr[2] = {-1, -1};
    const auto close_all = [&] {
        for (int* p : {pin, pout, perr})
            for (int k = 0; k < 2; ++k)
                if (p[k] >= 0) { close(p[k]); p[k] = -1; }
    };
    if (pipe2(pin, O_CLOEXEC) || pipe2(pout, O_CLOEXEC) || pipe2(perr, O_CLOEXEC)) {
        close_all();
        return "";
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, pin[0], 0);  // dup2 clears close-on-exec on 0, 1 and 2 only
    posix_spawn_file_actions_adddup2(&fa, pout[1], 1);
    posix_spawn_file_actions_adddup2(&fa, perr[1], 2);
    posix_spawn_file_actions_addclosefrom_np(&fa, 3);  // the listening and client sockets, the engine's files
    std::vector<std::string> args = {"python3", "-I", helper, op};
    std::vector<char*> argv;
    for (std::string& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    pid_t pid = -1;
    const int rc = posix_spawnp(&pid, "python3", &fa, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    close(pin[0]);
    close(pout[1]);
    close(perr[1]);
    pin[0] = pout[1] = perr[1] = -1;
    if (rc != 0) {
        close_all();
        return "";
    }
    fcntl(pin[1], F_SETFL, O_NONBLOCK);
    std::string out, errs;
    size_t sent = 0;
    if (in.empty()) { close(pin[1]); pin[1] = -1; }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    bool late = false, broken = false;
    while (pout[0] >= 0 || perr[0] >= 0) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        if (left.count() <= 0) { late = true; break; }
        pollfd fds[3] = {{pin[1], POLLOUT, 0}, {pout[0], POLLIN, 0}, {perr[0], POLLIN, 0}};
        if (poll(fds, 3, (int)std::min<long long>(left.count(), 1000)) < 0) {
            if (errno == EINTR) continue;
            broken = true;
            break;
        }
        if (pin[1] >= 0 && (fds[0].revents & (POLLOUT | POLLERR | POLLHUP))) {
            const ssize_t w = write(pin[1], in.data() + sent, in.size() - sent);
            if (w > 0) sent += (size_t)w;
            if (sent == in.size() || (w < 0 && errno != EAGAIN && errno != EINTR)) { close(pin[1]); pin[1] = -1; }
        }
        for (int k : {1, 2}) {
            int& fd = k == 1 ? pout[0] : perr[0];
            if (fd < 0 || !(fds[k].revents & (POLLIN | POLLERR | POLLHUP))) continue;
            char buf[65536];
            const ssize_t n = read(fd, buf, sizeof buf);
            if (n > 0) (k == 1 ? out : errs).append(buf, (size_t)n);
            else if (n == 0 || (errno != EAGAIN && errno != EINTR)) { close(fd); fd = -1; }
        }
    }
    close_all();
    // the reap: poll for the exit until the deadline (a child that closed its pipes may still run), then SIGKILL; a
    // blocking wait only on a child already killed
    int st = 0;
    bool reaped = false;
    while (!late && !broken) {
        const pid_t w = waitpid(pid, &st, WNOHANG);
        if (w == pid) { reaped = true; break; }
        if (w < 0 && errno != EINTR) { broken = true; break; }
        if (std::chrono::steady_clock::now() >= deadline) { late = true; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!reaped) {
        kill(pid, SIGKILL);
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    }
    if (err) *err = errs;
    *why = late ? "timeout" : broken || !WIFEXITED(st) || WEXITSTATUS(st) != 0 ? "exit" : "";
    return out;
}

// --repeat-turn end: the count of identical answers in a row that ends the turn (N5 G532, G695, G719, G731), for the
// writer and for the end gate's arming (G791: the spare and the prefix read the same number)
int end_at_of(const Config& cfg, bool edited) {
    const bool hold = cfg.unedited == Config::Unedited::hold && !edited;
    return edited && cfg.edited_remind ? cfg.repeat_after + 1
         : edited || cfg.unedited == Config::Unedited::end ? cfg.repeat_after
         : hold ? cfg.repeat_limit : cfg.repeat_after + 1;
}

// Whether text the server writes as the model's own (`fed`) can be fed on this request (the pre-stop review, N5
// G723 / G734, and the end gate, G791): one choice, a format with a call tag, a reply that starts as answer text (not
// inside a thinking block: Codex code review 2 of G723); when the text opens a call, a call the request allows (Codex
// plan review of G734, 2); no stop sequence inside it (Codex code review 3: it would be cut short of its marker) and,
// when it opens a call, none that starts in it and ends in the model's text (round 2: it would cut the call opened)
bool feedable(long long n, const std::vector<std::string>& stops, const am::Format& f, am::Think think, const am::Mapped& m,
              const std::string& fed, bool opens = true) {
    if (n != 1 || f.call_open.empty() || think != am::Think::off) return false;
    if (opens && (!m.calls || m.callable.empty())) return false;
    for (const auto& s : stops)
        if (!s.empty() && fed.find(s) != std::string::npos) return false;
    for (const auto& s : stops)
        for (size_t k = 1; opens && k < s.size() && k <= fed.size(); ++k)
            if (fed.compare(fed.size() - k, k, s, 0, k) == 0) return false;
    return true;
}

// am: a /v1/messages request (r is its mapping onto this core; the Anthropic writers answer it)
void generation(Server& srv, int fd, const Request& r, const am::Mapped* am = nullptr) {
    // serving/app.py's order: message count, content parts, reserved template keywords, then the model
    // the OpenAI routes' message cap; /v1/messages (map_request refuses an empty list) is bounded by the context check
    // and the body cap only: a Claude Code session adds two messages per tool turn while its prompt still fits (G299)
    if (r.chat && !am && (r.messages.empty() || r.messages.size() > srv.cfg.max_messages))
        throw bad("messages must hold 1.." + std::to_string(srv.cfg.max_messages) + " entries", "messages");
    for (const auto& m : r.messages)
        if (m.content == std::string("\0bad", 4)) throw bad("only text content parts are supported", "messages");
    if (!r.reserved_kwarg.empty()) throw bad("chat_template_kwargs may not set " + r.reserved_kwarg, "chat_template_kwargs");
    // N5 G621 c: --thinking on / off owns the switch on the chat route too (/v1/messages sets it in its mapping): a
    // request's own enable_thinking is refused on any template, and a raw prompt (/v1/completions, no template to set
    // it in) is refused by name, since it could open the thinking block itself
    std::string kwargs = r.template_kwargs;
    if (srv.cfg.thinking >= 0 && !r.chat)
        throw bad("/v1/completions is off under --thinking on / off: a raw prompt bypasses the chat template's "
                  "thinking switch (use /v1/chat/completions or /v1/messages)", "prompt");
    if (srv.cfg.thinking >= 0 && r.chat && !am && r.kwarg_thinking)
        throw bad("chat_template_kwargs may not set enable_thinking: the server's --thinking sets it",
                  "chat_template_kwargs");
    if (r.chat && !am && srv.cfg.thinking >= 0 && srv.tok.fmt.enable_kwarg) {
        kwargs +=std::string(kwargs.empty() ? "" : ", ") + "\"enable_thinking\": " + (srv.cfg.thinking ? "true" : "false");
    }
    check_model(srv, r.model);
    srv.admit();
    bool handed = false;
    try {
        std::vector<int32_t> ids;
        std::string msgs = r.messages_json, rendered;
        if (r.chat) {
            for (size_t i = 0; i < r.messages.size(); ++i)
                msgs += (i ? ", " : "") + std::string("{\"role\": ") + jstr(r.messages[i].role) + ", \"content\": " + jstr(r.messages[i].content) + "}";
            ids = chat_ids(srv, msgs, kwargs, &rendered);
        } else {
            ids = srv.tok.encode(r.prompt, true);
        }
        // prepare (serving/app.py Server.prepare)
        if (ids.empty()) throw bad("the prompt is empty", "prompt");
        const int V = srv.eng->vocab;
        for (int32_t t : ids) if (t < 0 || t >= V) throw bad("the prompt has token ids outside the model's " + std::to_string(V) + "-token vocabulary", "prompt");
        const long long room = srv.eng->max_len - (long long)ids.size();
        const long long want = r.max_completion_tokens > 0 ? r.max_completion_tokens : r.max_tokens;
        if (room < 1 && am) {
            // N5 G407: the wording Claude Code's reactive compaction reads (any other: the same request three times,
            // then the session ends). The client sizes its summary request to the stated maximum, so that is the
            // largest prompt that leaves the reply its whole max_tokens; a window too small to reserve one and keep
            // half for the prompt states the last prompt that is served.
            const long long W = srv.eng->max_len;
            const long long R = std::min<long long>(want > 0 ? want : srv.cfg.max_tokens_cap, srv.cfg.max_tokens_cap);
            throw bad("prompt is too long: " + std::to_string(ids.size()) + " tokens > " + std::to_string(W >= 2 * R ? W - R : W - 1) +
                      " maximum", "messages", "context_length_exceeded");
        }
        if (room < 1)
            throw bad("the prompt is " + std::to_string(ids.size()) + " tokens; the context limit is " + std::to_string(srv.eng->max_len), "messages", "context_length_exceeded");
        if (want > 0 && want > room && !r.clamp_max_tokens)
            throw bad("max_tokens " + std::to_string(want) + " + the " + std::to_string(ids.size()) + "-token prompt exceed the " +
                      std::to_string(srv.eng->max_len) + "-token context", "max_tokens", "context_length_exceeded");
        auto job = std::make_shared<Job>();
        job->ids = ids;
        if (r.chat) { job->chat = true; job->chat_msgs = msgs; job->chat_kwargs = kwargs; }
        if (am) {  // the warm maps the reply as the next request will (the same split, parser and mapping as the writer)
            job->think = srv.tok.fmt.mode(rendered);  // from the prompt's end: open, closed by enable_thinking, or the model's
            job->reply_turn = [tools = am->callable, calls = am->calls, fmt = srv.tok.fmt, mode = job->think,
                               dups = dup_mode(srv.cfg), cut = am->cut](const std::string& text, am::Finish how) {
                am::Reply p(tools, calls, fmt, mode, dups, cut);  // the blocks the writer sends (G695 a, --truncated-call)
                return am::reply_message_json(am::blocks_of(p, text, how), fmt.thinking());
            };
            job->history_turn = am::last_assistant_json(am->messages);
            const int tail = am::assistant_tail_run(am->messages);
            job->history_run = am::result_aware_run(tail, am->result_run);
            // N5 G771: the last two identical answers got different results, so one more of them is no repeat
            job->result_changed = tail >= 2 && am->result_run == 1;
            // N5 G723: once per history the client sends (the sentence in it, wherever, means done); one choice, no
            // logprobs (the sentence has none); a format with no call tag has no "answer without a call"
            // (Codex code review 2: not while the reply starts inside, or may open, a thinking block: the sentence would
            // land in the reasoning. Only a reply that starts as answer text is continued.)
            // N5 G734, call: the sentence, then the format's own call opening; decoding resumes inside the call (the
            // conditions: feedable)
            const auto& f = srv.tok.fmt;
            if (srv.cfg.pre_stop_review && am->edited && !pre_stop_done(msgs)) {
                const bool opens = srv.cfg.pre_stop_review >= 2;
                const char* const said = srv.cfg.pre_stop_review == 3 ? PRE_STOP_CONTRACT_TEXT : PRE_STOP_CALL_TEXT;
                const std::string fed = opens ? std::string("\n\n") + said + "\n\n" + f.call_open + "\n" + f.call_line
                                              : std::string("\n\n") + PRE_STOP_TEXT + "\n";
                if (feedable(r.n, r.stops, f, job->think, *am, fed, opens)) {
                    job->review_ids = srv.tok.encode(fed, false);
                    job->review_unless = f.call_open;
                    job->review_then = opens ? f.call_close : f.call_open;
                    job->review_mode = srv.cfg.pre_stop_review == 3 ? "contract" : opens ? "call" : "on";
                    job->review_opens = opens;
                }
            }
            // --end-gate on (G791): the blocks messages() chose from the history. C2 after a spare: the answer starts
            // with the block. Else C2 spares an answer the guard would end (the next request then starts with the
            // block), and C1 continues an answer the model ends itself, through the pre-stop machinery (call mode).
            if (srv.cfg.end_gate) {
                const std::string opening = "\n\n" + f.call_open + "\n" + f.call_line;
                if (am->gate_prefix) {
                    if (!am->gate_repeat.empty() && feedable(r.n, r.stops, f, job->think, *am, am->gate_repeat + opening)) {
                        job->gate_prefix_ids = srv.tok.encode(am->gate_repeat + opening, false);
                        job->gate_pick = am->gate_repeat_pick;
                    }
                } else {
                    job->gate_spare = !am->gate_repeat.empty() && feedable(r.n, r.stops, f, job->think, *am, am->gate_repeat + opening) &&
                                      job->history_run < end_at_of(srv.cfg, am->edited);
                    const std::string fed = "\n\n" + am->gate_stop + opening;
                    if (!am->gate_stop.empty() && feedable(r.n, r.stops, f, job->think, *am, fed)) {
                        job->review_ids = srv.tok.encode(fed, false);
                        job->review_unless = f.call_open;
                        job->review_then = f.call_close;
                        job->review_mode = "gate";
                        job->review_opens = true;
                        job->gate_c1 = true;
                        job->gate_pick = am->gate_stop_pick;
                    }
                }
            }
        }
        job->max_new = (int)std::min<long long>({want > 0 ? want : srv.cfg.max_tokens_cap, room, (long long)srv.cfg.max_tokens_cap});
        const auto& d = srv.cfg.defaults;
        auto pick = [&](double v, const char* k, double dflt) { return !std::isnan(v) ? v : d.count(k) ? d.at(k) : dflt; };
        job->s.temperature = (float)pick(r.temperature, "temperature", 1.0);
        job->s.top_p = (float)pick(r.top_p, "top_p", 1.0);
        const double tk = pick(r.top_k >= 0 ? (double)r.top_k : NAN, "top_k", 0);
        job->s.top_k = tk >= V ? 0 : (int)tk;  // top_k >= the vocabulary keeps every token: no cut (and no int overflow)
        job->s.min_p = (float)pick(r.min_p, "min_p", 0.0);
        job->s.repetition_penalty = (float)pick(r.repetition_penalty, "repetition_penalty", 1.0);
        job->s.presence_penalty = (float)pick(r.presence_penalty, "presence_penalty", 0.0);
        job->s.frequency_penalty = (float)pick(r.frequency_penalty, "frequency_penalty", 0.0);
        for (const auto& [k, v] : r.logit_bias) {
            if (k.size() > 9 || std::stoll(k) >= V) throw bad("logit_bias token " + k + " is outside the " + std::to_string(V) + "-token vocabulary", "logit_bias");
            job->s.bias.emplace_back((int32_t)std::stoll(k), (float)v);
        }
        if (r.n > srv.cfg.max_n) throw bad("n must be at most " + std::to_string(srv.cfg.max_n), "n");
        if (r.seed >= 0) job->seed = (unsigned long long)r.seed;
        else { std::random_device rd; job->seed = (((unsigned long long)rd() << 32) ^ rd()) & ((1ull << 63) - 1); }
        if (r.prediction) {  // Sampling.prediction_text (serving/app.py), in its order and wording
            const cj::Value& p = *r.prediction;
            // tools / functions with a prediction: refused by the unsupported-option check at parse time (P5)
            if (r.n != 1) throw bad("prediction requires n=1", "prediction");
            const bool shape = p.keys.size() == 2 && p.has("type") && p.has("content") && p["type"].kind == cj::Value::Str &&
                               p["type"].str == "content";
            if (!shape) throw bad("prediction must be {\"type\": \"content\", \"content\": ...}", "prediction");
            const cj::Value& c = p["content"];
            std::string text;
            bool ok = c.kind == cj::Value::Str;
            if (ok) text = c.str;
            else if (c.kind == cj::Value::Arr) {
                ok = true;
                for (const cj::Value& x : c.arr) {
                    ok = ok && x.kind == cj::Value::Obj && x.keys.size() == 2 && x.has("type") && x.has("text") &&
                         x["type"].kind == cj::Value::Str && x["type"].str == "text" && x["text"].kind == cj::Value::Str;
                    if (ok) text += x["text"].str;
                }
            }
            if (!ok) throw bad("prediction content is a string or a list of text parts", "prediction");
            if (!text.empty()) job->pred = srv.tok.encode(text, false);
            if ((long long)job->pred.size() > srv.eng->max_len)
                throw bad("prediction is " + std::to_string(job->pred.size()) + " tokens; the context limit is " +
                          std::to_string(srv.eng->max_len), "prediction");
        }
        job->stops = r.stops;
        // one bound for both routes (serving/app.py MAX_STOPS / MAX_STOP_CHARS), named as each route calls the field
        const std::string stop_field = am ? "stop_sequences" : "stop";
        const Err stop_err = bad(stop_field + ": 1..8 strings of 1..256 characters", stop_field);
        if (job->stops.size() > 8) throw stop_err;
        for (const auto& s : job->stops)
            if (s.empty() || carthage::tok::utf8_decode(s).size() > 256) throw stop_err;
        if (r.chat) {  // logprobs: a boolean; top_logprobs needs it
            if (r.logprobs_kind == 2) throw bad("logprobs is a boolean for chat completions", "logprobs");
            if (r.top_logprobs >= 0 && r.logprobs_kind != 1) throw bad("top_logprobs requires logprobs=true", "top_logprobs");
            job->top_lp = r.logprobs_kind == 1 ? (int)std::max(0LL, r.top_logprobs) : -1;
        } else {
            if (r.top_logprobs >= 0) throw bad("top_logprobs is a chat option; completions use logprobs=N", "top_logprobs");
            if (r.logprobs_kind == 1) throw bad("logprobs must be an integer in [0, 5] for completions", "logprobs");
            if (r.logprobs_kind == 2) {
                if (r.logprobs_n < 0 || r.logprobs_n > 5) throw bad("logprobs must be an integer in [0, 5] for completions", "logprobs");
                job->top_lp = (int)r.logprobs_n;
            }
        }
        job->n = (int)r.n;
        job->streaming = r.stream;
        if (srv.eng->plain_only) {  // never approximated: an option this engine cannot apply exactly is refused here
            const Sampling& sp = job->s;
            if (job->top_lp >= 0) throw bad("logprobs are not served by this engine", "logprobs");
            if (!job->pred.empty()) throw bad("prediction is not served by this engine", "prediction");
            // name the first option it cannot apply (a generation_config default counts: e.g. Qwen2.5's
            // repetition_penalty 1.1 is applied to every request unless the request sets 1)
            const char* f = !sp.bias.empty() ? "logit_bias" : sp.repetition_penalty != 1.f ? "repetition_penalty"
                          : sp.presence_penalty != 0.f ? "presence_penalty" : sp.frequency_penalty != 0.f ? "frequency_penalty"
                          : sp.temperature > 0 && sp.top_k != 0 ? "top_k" : sp.temperature > 0 && sp.min_p != 0.f ? "min_p" : nullptr;
            if (f)
                throw bad(std::string("this engine serves greedy and temperature / top_p sampling only: ") + f +
                          " is not exact here (set it to its neutral value; generation_config defaults apply)", f);
        }
        const std::string rid = (r.chat ? "chatcmpl-" : "cmpl-") + am::random_hex(24);
        const std::string created = std::to_string((long long)std::time(nullptr));
        const std::string model = jstr(srv.cfg.model_id);
        const bool want_lp = job->top_lp >= 0;
        {
            std::lock_guard<std::mutex> g(srv.q_mu);
            nvtxMarkA("server.enqueue");  // queue wait = this mark to the job's server.job range (one timeline)
            srv.queue.push_back(job);
        }
        srv.q_cv.notify_one();
        handed = true;  // the engine releases the admission
        if (am) {
            messages_reply(srv, fd, *am, *job, ids.size());
            return;
        }
        auto usage = [&]() {
            long done = 0;
            for (const auto& c : job->choices) done += c.tokens;
            return "{\"prompt_tokens\": " + std::to_string(ids.size()) + ", \"completion_tokens\": " + std::to_string(done) +
                   ", \"total_tokens\": " + std::to_string(ids.size() + done) + "}";
        };
        if (!r.stream) {
            for (Event ev; next_event(*job, fd, &ev);) {}  // (a hang-up stops the engine at its next token)
            if (!job->failure.empty()) throw Err{500, "internal server error", "server_error", "", "", {}};
            std::string out = "{\"id\": " + jstr(rid) + ", \"object\": " + (r.chat ? "\"chat.completion\"" : "\"text_completion\"") +
                              ", \"created\": " + created + ", \"model\": " + model + ", \"choices\": [";
            for (size_t i = 0; i < job->choices.size(); ++i) {
                const Choice& c = job->choices[i];
                if (i) out += ", ";
                if (r.chat)
                    out += "{\"index\": " + std::to_string(i) + ", \"message\": {\"role\": \"assistant\", \"content\": " + jstr(c.text) +
                           "}, \"logprobs\": " + (want_lp ? chat_logprobs(srv, c.lps) : "null") + ", \"finish_reason\": " + jstr(c.finish) + "}";
                else
                    out += "{\"index\": " + std::to_string(i) + ", \"text\": " + jstr(c.text) + ", \"finish_reason\": " + jstr(c.finish) +
                           ", \"logprobs\": " + (want_lp ? text_logprobs(srv, c.lps, 0) : "null") + "}";
            }
            out += "], \"usage\": " + usage() + "}";
            respond(fd, 200, out);
            srv.metrics.request(r.chat ? "/v1/chat/completions" : "/v1/completions", 200);
            return;
        }
        // streaming
        const std::string obj = r.chat ? "\"chat.completion.chunk\"" : "\"text_completion\"";
        std::string head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream; charset=utf-8\r\ncache-control: no-cache\r\n"
                           "x-accel-buffering: no\r\nconnection: close\r\n\r\n";
        srv.metrics.request(r.chat ? "/v1/chat/completions" : "/v1/completions", 200);
        bool ok = write_all(fd, head);
        auto chunk = [&](int index, const std::string* text, const std::string& finish, bool role,
                         const std::vector<std::tuple<int32_t, float, std::vector<std::pair<int32_t, float>>>>* lps, size_t offset) {
            std::string c;
            if (r.chat) {
                const std::string delta = role ? "{\"role\": \"assistant\", \"content\": \"\"}" : (text && !text->empty() ? "{\"content\": " + jstr(*text) + "}" : "{}");
                c = "{\"index\": " + std::to_string(index) + ", \"delta\": " + delta + ", \"finish_reason\": " + (finish.empty() ? "null" : jstr(finish));
                if (want_lp && !role) c += ", \"logprobs\": " + chat_logprobs(srv, lps ? *lps : decltype(Event::lps){});
                c += "}";
            } else {
                c = "{\"index\": " + std::to_string(index) + ", \"text\": " + jstr(text ? *text : "") + ", \"finish_reason\": " +
                    (finish.empty() ? "null" : jstr(finish)) + ", \"logprobs\": " +
                    (want_lp ? text_logprobs(srv, lps ? *lps : decltype(Event::lps){}, offset) : "null") + "}";
            }
            std::string o = "{\"id\": " + jstr(rid) + ", \"object\": " + obj + ", \"created\": " + created + ", \"model\": " + model + ", \"choices\": [" + c + "]";
            if (r.include_usage) o += ", \"usage\": null";
            return "data: " + o + "}\n\n";
        };
        std::set<int> started;
        std::map<int, size_t> offsets;
        for (Event ev; next_event(*job, fd, &ev);) {  // until finished and drained
            if (job->cancel) ok = false;  // the client hung up
            if (!ok) { job->cancel = true; continue; }
            if (r.chat && !started.count(ev.index)) {
                started.insert(ev.index);
                ok = write_all(fd, chunk(ev.index, nullptr, "", true, nullptr, 0));
            }
            if (ev.done) continue;
            if (ok) ok = write_all(fd, chunk(ev.index, &ev.text, "", false, &ev.lps, offsets[ev.index]));
            offsets[ev.index] += carthage::tok::utf8_decode(ev.text).size();
            if (!ok) job->cancel = true;  // a client that went away stops the engine
        }
        if (!ok) return;
        std::string tail;
        if (!job->failure.empty()) {
            tail = "data: " + err_body({500, "generation failed", "server_error", "", "", {}}) + "\n\ndata: [DONE]\n\n";
        } else {
            bool overflow = false;
            for (const auto& c : job->choices) overflow |= c.overflow;
            if (overflow) {
                tail = "data: " + err_body({500, "the client did not read the stream; generation stopped", "server_error", "", "", {}}) + "\n\ndata: [DONE]\n\n";
            } else {
                for (size_t i = 0; i < job->choices.size(); ++i) {
                    if (r.chat && !started.count((int)i)) tail += chunk((int)i, nullptr, "", true, nullptr, 0);
                    tail += chunk((int)i, nullptr, job->choices[i].finish, false, nullptr, 0);
                }
                if (r.include_usage)
                    tail += "data: {\"id\": " + jstr(rid) + ", \"object\": " + obj + ", \"created\": " + created + ", \"model\": " + model +
                            ", \"choices\": [], \"usage\": " + usage() + "}\n\n";
                tail += "data: [DONE]\n\n";
            }
        }
        write_all(fd, tail);
    } catch (...) {
        if (!handed) srv.release();
        throw;
    }
}

// ---------------------------------------------------------------- POST /v1/messages (design 3.1-3.4)

// N5 G532: the text an ended repeat turn is served as (--repeat-turn end), and the reminder a looping conversation's
// prompt gets (--repeat-turn nudge; k: the identical tool turns counted, am::repeat_run). tests/test_server_messages.py
// asserts both texts.
// The notice claims no token identity: on /v1/messages two spellings of one message are one turn (Codex round 6).
const char* const REPEAT_END_TEXT = "The server ended this turn: the answer repeated the conversation's previous answer.";
// N5 G695: the reminder a conversation with no successful edit gets once its last N answers are identical.
const char* const UNEDITED_REMINDER =
    "<system-reminder>The last answers were identical and no file has been changed. Do not send that answer again: "
    "change a file with an editing tool, or run a different command.</system-reminder>";
// N5 G719 (--repeat-turn-unedited hold): the reminder from the second one on (more than N identical answers at the
// history's tail). One stable text that asks for no edit and shows no count (Codex on the plan, #2 and #15), and
// the text a turn ended at the cap is served as (k: the identical answers in a row, the cap H).
const char* const UNEDITED_REMINDER_LATER =
    "<system-reminder>The same answer was sent again and gave the same result. Do something different now: a different "
    "command, a file change, or your final answer.</system-reminder>";
// same: --repeat-turn-results same (N5 G771), the text states what the server compared and nothing about files.
std::string unedited_end_text(int k, bool same) {
    return "The server ended this turn: the same answer was given " + std::to_string(k) +
           (same ? " times in a row and each gave the same result." : " times in a row and no file was changed.");
}
std::string repeat_reminder(int k) {
    return "<system-reminder>The same command has given the same result " + std::to_string(k) +
           " times. Change the approach or finish the task.</system-reminder>";
}

// --end-gate on (G791): the gate's configuration from the server's
am::GateCfg gate_cfg(const Config& cfg) {
    am::GateCfg g;
    g.edit_tools = cfg.edit_tools;
    g.readonly_tools = cfg.readonly_tools;
    g.run_tools = cfg.run_tools;
    g.followup = cfg.edit_followup;
    g.budget = cfg.end_gate_budget;
    g.out_max = cfg.end_gate_out;
    return g;
}


// the mapped request on the shared core's terms: greedy unless temperature is set, every penalty neutral (no
// generation_config defaults: not Anthropic semantics), max_tokens an upper bound
Request messages_request(const am::Mapped& m) {
    Request r;
    r.chat = true;
    r.model = m.model;
    r.messages_json = m.messages_json();
    r.template_kwargs = m.kwargs_json();  // the tools (and enable_thinking) ride as template kwargs, so H03-T's warm renders them too
    r.max_tokens = m.max_tokens;
    r.clamp_max_tokens = true;
    r.temperature = std::isnan(m.temperature) ? 0 : m.temperature;
    r.top_p = std::isnan(m.top_p) ? 1 : m.top_p;
    // 0: off (N5 G411: the Anthropic field, accepted); any value at or above the vocabulary keeps every token, so the
    // bound (above any vocabulary) changes nothing (Codex: not a silent change)
    r.top_k = (int)std::min<long long>(m.top_k, 1 << 20);
    r.min_p = 0;
    r.repetition_penalty = 1;
    r.presence_penalty = 0;
    r.frequency_penalty = 0;
    r.stops = m.stops;
    r.stream = m.stream;
    return r;
}

// --ledger server (stage 1b): the server's own generation of one user text (the extraction prompt). The body is the one
// the rig's self_list sent (RIG:2120: the model, max_tokens and one user message; no tools), mapped and run as a
// /v1/messages request is (greedy, --thinking applied), queued from the handler's thread before the request's own
// job, which holds no engine lock meanwhile. Its answer's text blocks; none on any failure (fd: the client, whose
// hang-up cancels it).
std::optional<std::string> generate_internal(Server& srv, int fd, const std::string& user_text, int max_tokens) {
    auto job = std::make_shared<Job>();
    try {
        const cj::Value b = cj::parse("{\"model\": " + jstr(srv.cfg.model_id) + ", \"max_tokens\": " +
                                      std::to_string(max_tokens) + ", \"messages\": [{\"role\": \"user\", \"content\": " +
                                      jstr(user_text) + "}]}");
        am::Mapped m = am::map_request(b, srv.tok.fmt, false, srv.cfg.result_call_order, am::Cut::raw);
        if (srv.cfg.thinking >= 0 && srv.tok.fmt.enable_kwarg) m.thinking = srv.cfg.thinking;
        const Request r = messages_request(m);
        std::string rendered;
        job->ids = chat_ids(srv, r.messages_json, r.template_kwargs, &rendered);
        const long long room = srv.eng->max_len - (long long)job->ids.size();
        if (room < 1) return std::nullopt;
        job->max_new = (int)std::min<long long>({(long long)max_tokens, room, (long long)srv.cfg.max_tokens_cap});
        job->s.temperature = 0;  // greedy, as messages_request maps a body without temperature
        job->think = srv.tok.fmt.mode(rendered);
        job->internal = true;
        srv.admit();
    } catch (const Err&) {  // the queue is full, or the prompt cannot be encoded
        return std::nullopt;
    } catch (const std::exception&) {
        return std::nullopt;
    }
    {
        std::lock_guard<std::mutex> g(srv.q_mu);
        srv.queue.push_back(job);
    }
    srv.q_cv.notify_one();  // the engine releases the admission
    for (Event ev; next_event(*job, fd, &ev);) {}
    if (!job->failure.empty() || job->cancel || job->choices.empty()) return std::nullopt;
    const Choice& c = job->choices.at(0);
    try {
        am::Reply p({}, false, srv.tok.fmt, job->think);
        std::string text;
        for (const am::Block& blk : am::blocks_of(p, c.text, finish_of(c)))
            if (!blk.tool && !blk.thinking) text += blk.text;
        return text;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

// --ledger server (G802): the head of the list in the request, the rig's NOTES_HEAD (research/n5/results/
// claude_backend/e2e1/e2e1.py self_list: prompt + "\n\n" + NOTES_HEAD + "\n" + "1. line\n2. line".strip())
const char* const LIST_HEAD = "The behaviours required, all of them:";
constexpr int LIST_MAX_TOKENS = 2500;  // tools/ledger_units.py SELF_LIST_MAX_TOKENS, the measured form's

// One list (2.4): the helper's units of the request and the files read so far; those after the `listed` already listed
// asked as the rig's self_list asks them (all, then once more those left unanswered), the answers filtered and listed.
// none on a failure, *why naming it.
std::optional<Server::ListMemo> write_list(Server& srv, int fd, const std::string& in, const std::string& request,
                                           size_t listed, std::string* why) {
    const auto t_start = std::chrono::steady_clock::now();
    const auto call = [&](const char* op, const std::string& input) -> std::optional<cj::Value> {
        std::string w;
        const std::string o = run_helper(srv.cfg.ledger_helper, op, input, srv.cfg.ledger_timeout_s, &w);
        if (!w.empty()) {
            *why = w;
            return std::nullopt;
        }
        try {
            return cj::parse(o);
        } catch (const std::exception&) {
            *why = "json";
            return std::nullopt;
        }
    };
    const auto json = [](const cj::Value& v) { return am::dump(carthage::tmpl::from_json(v), true); };
    Server::ListMemo r;
    try {
        const std::optional<cj::Value> us = call("units", in);
        if (!us) return std::nullopt;
        const cj::Value& all = (*us)["units"];
        r.units = all.arr.size();
        r.cut = (long)(*us)["cut"].i();
        std::vector<std::string> fresh, ids;  // the units not listed yet: JSON, id
        for (size_t k = listed; k < all.arr.size(); ++k) {
            fresh.push_back(json(all.arr[k]));
            ids.push_back(all.arr[k]["id"].s());
        }
        if (!fresh.empty()) {
            std::string kept, every;
            std::set<std::string> seen;
            for (const std::string& u : fresh) every += (every.empty() ? "" : ", ") + u;
            for (int again = 0; again < 2; ++again) {
                std::string part;
                for (size_t k = 0; k < fresh.size(); ++k)
                    if (!seen.count(ids[k])) part += (part.empty() ? "" : ", ") + fresh[k];
                if (again && part.empty()) break;
                const std::optional<cj::Value> ask = call("ask", "{\"units\": [" + part + "]}");
                if (!ask) return std::nullopt;
                const std::optional<std::string> text = generate_internal(srv, fd, (*ask)["prompt"].s(), LIST_MAX_TOKENS);
                if (!text) {
                    *why = "generate";
                    return std::nullopt;
                }
                const std::optional<cj::Value> f =
                    call("filter", "{\"units\": [" + part + "], \"text\": " + am::quote(*text) + ", \"request\": " + request + "}");
                if (!f) return std::nullopt;
                for (const cj::Value& k : (*f)["kept"].arr) kept += (kept.empty() ? "" : ", ") + json(k);
                for (const cj::Value& s : (*f)["seen"].arr) seen.insert(s.s());
            }
            const std::optional<cj::Value> l = call("listed", "{\"units\": [" + every + "], \"kept\": [" + kept + "]}");
            if (!l) return std::nullopt;
            for (const cj::Value& x : (*l)["lines"].arr) r.lines.push_back(x.s());
        }
    } catch (const std::exception&) {  // a field missing or of another kind in the helper's answer
        *why = "json";
        return std::nullopt;
    }
    std::lock_guard<std::mutex> g(srv.metrics.mu);
    ++srv.metrics.ledger_lists;
    srv.metrics.ledger_cut += r.cut;
    srv.metrics.ledger_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (r.lines.empty() && r.units > listed) ++srv.metrics.ledger_failed["empty"];
    return r;
}

// The turn's list and rows (2.4), a function of the history alone. The messages that bring units are each user
// message holding the result of a successful read (an --readonly-tools call with a path) made from the turn's start t0
// and before its first successful edit, or, with no such read, the message holding that edit's result (the request's
// units alone). Each adds the rows of the units it brought, numbered on; none after the first edit. A failure ends the
// list there (the request is served without the rest). G802: the rows go where the rig put its list, in the request
// itself: appended to message t0's request text block (its last text block that is no <system-reminder>) in the rig's
// bytes, "\n\n" + LIST_HEAD + "\n1. line\n2. line", from the request where the list is first written on; a later list
// of the turn extends the same block (its prompt then differs from the first list's request from message t0 on). The
// G801 T1 note on a tool result rode after the model's first reply and was ignored (G802 diagnosis).
struct TurnList {
    bool placed = false;
    size_t msg = 0, block = 0;  // message t0 and its request text block
    std::string text;           // what is appended to that block
    std::vector<std::pair<int, std::string>> rows;
};
// A list the model is not shown is no list (G802 review M2): its rows are dropped, so the end gate never asks for what
// the request does not say; one line says so
TurnList& unplaced(TurnList& out) {
    if (!out.rows.empty())
        std::fprintf(stderr, "carthage-server: ledger list not placed (no text block): %zu rows dropped (--ledger "
                     "server)\n", out.rows.size());
    out.placed = false;
    out.rows.clear();
    out.text.clear();
    return out;
}

TurnList list_writer(Server& srv, int fd, const cj::Value& j) {
    TurnList out;
    try {
        const am::GateCfg g = gate_cfg(srv.cfg);
        const cj::Value& ms = j["messages"];
        const size_t t0 = am::turn_start(j);
        const std::vector<am::gate::Call> calls = am::gate::calls(j, t0);
        size_t edit = calls.size();
        for (size_t k = 0; k < calls.size() && edit == calls.size(); ++k)
            if (g.edit_tools.count(calls[k].name()) && calls[k].ok() == 1) edit = k;
        std::vector<std::pair<size_t, size_t>> reads;  // (the result's message, the call), in call order
        for (size_t k = 0; k < edit; ++k)
            if (calls[k].ok() == 1 && g.readonly_tools.count(calls[k].name()) && !am::gate::paths_of(calls[k].input()).empty())
                reads.emplace_back(calls[k].res_msg, k);
        std::vector<size_t> at;  // the messages that bring units, ascending
        for (const auto& rd : reads)
            if (at.empty() || at.back() != rd.first) at.push_back(rd.first);
        if (reads.empty() && edit < calls.size()) at.push_back(calls[edit].res_msg);
        const std::string request =
            t0 < ms.arr.size() && ms.arr[t0].has("content") ? am::dump(carthage::tmpl::from_json(ms.arr[t0]["content"]), true)
                                                             : std::string("\"\"");
        size_t listed = 0;
        for (const size_t u : at) {
            std::string files;
            for (const auto& rd : reads) {
                if (rd.first > u) break;
                const am::gate::Call& c = calls[rd.second];
                files += (files.empty() ? "" : ", ") + std::string("{\"path\": ") + am::quote(am::gate::paths_of(c.input())[0]) +
                         ", \"text\": " + am::quote(am::gate::result_text(*c.res)) + "}";
            }
            const std::string in = "{\"request\": " + request + ", \"files\": [" + files + "]}";
            carthage::Sha256 h;
            const std::string keyed = in + "\n" + std::to_string(listed);
            h.update(keyed.data(), keyed.size());
            const std::string key = h.hex();
            std::optional<Server::ListMemo> got = srv.memo_get(key);
            if (got && !got->failed.empty()) {  // a failure remembered: not tried again, not counted again
                std::fprintf(stderr, "carthage-server: ledger list not written (%s, remembered) for message %zu; the "
                             "request is served without it (--ledger server)\n", got->failed.c_str(), u);
                break;
            }
            if (!got) {
                std::string why;
                got = write_list(srv, fd, in, request, listed, &why);
                if (!got) {
                    std::fprintf(stderr, "carthage-server: ledger list not written (%s) for message %zu; the request is "
                                 "served without it (--ledger server)\n", why.c_str(), u);
                    {
                        std::lock_guard<std::mutex> lk(srv.metrics.mu);
                        ++srv.metrics.ledger_failed[why];
                    }
                    // the helper's own failures repeat on the same input; spawn (python3 may be installed while the
                    // server runs) and generate (a full queue, a client that hung up, a busy engine) may not
                    if (why == "timeout" || why == "exit" || why == "json") {
                        Server::ListMemo bad;
                        bad.failed = why;
                        srv.memo_put(key, std::move(bad));
                    }
                    break;
                }
                srv.memo_put(key, *got);
            }
            listed = std::max(listed, got->units);
            for (const std::string& line : got->lines) out.rows.emplace_back((int)out.rows.size() + 1, line);
        }
        if (out.rows.empty()) return out;
        if (t0 >= ms.arr.size() || !ms.arr[t0].has("content")) return unplaced(out);
        // the rig's bytes: f"{prompt}\n\n{NOTES_HEAD}\n{notes.strip()}", notes = "".join(f"{i}. {x}\n")
        std::string notes;
        for (const auto& [k, line] : out.rows) notes += std::to_string(k) + ". " + line + "\n";
        const size_t a = notes.find_first_not_of(" \t\n\r\v\f"), e = notes.find_last_not_of(" \t\n\r\v\f");
        out.text = "\n\n" + std::string(LIST_HEAD) + "\n" + (a == std::string::npos ? "" : notes.substr(a, e + 1 - a));
        const cj::Value& c = ms.arr[t0]["content"];
        if (c.kind == cj::Value::Str) {  // a string content is its block 0 (map_request)
            out.placed = true;
            out.msg = t0;
            return out;
        }
        for (size_t k = c.arr.size(); k-- > 0;) {
            const cj::Value& blk = c.arr[k];
            if (!blk.has("type") || blk["type"].kind != cj::Value::Str || blk["type"].str != "text" ||
                !blk.has("text") || blk["text"].kind != cj::Value::Str || blk["text"].str.rfind("<system-reminder>", 0) == 0)
                continue;
            out.placed = true;
            out.msg = t0;
            out.block = k;
            return out;
        }
        return unplaced(out);
    } catch (const std::exception&) {  // a body the mapping accepted always walks; anything else: no list
        return unplaced(out);
    }
}

std::string sse(const char* name, const std::string& data) { return std::string("event: ") + name + "\ndata: " + data + "\n\n"; }

std::string sse_frames(const am::Event& e) {  // a parser event as the stream's content_block_* events
    const std::string i = "\"index\": " + std::to_string(e.index);
    const auto start = [&](const std::string& block) {
        return sse("content_block_start", "{\"type\": \"content_block_start\", " + i + ", \"content_block\": " + block + "}");
    };
    const auto delta = [&](const std::string& d) {
        return sse("content_block_delta", "{\"type\": \"content_block_delta\", " + i + ", \"delta\": " + d + "}");
    };
    const std::string stop = sse("content_block_stop", "{\"type\": \"content_block_stop\", " + i + "}");
    switch (e.kind) {
        case am::Event::TextStart: return start("{\"type\": \"text\", \"text\": \"\"}");
        case am::Event::TextDelta: return delta("{\"type\": \"text_delta\", \"text\": " + jstr(e.text) + "}");
        case am::Event::Stop: return stop;
        // N5 G437 a: the reasoning as a thinking block; its signature goes in one delta before the stop
        case am::Event::ThinkStart: return start("{\"type\": \"thinking\", \"thinking\": \"\", \"signature\": \"\"}");
        case am::Event::ThinkDelta: return delta("{\"type\": \"thinking_delta\", \"thinking\": " + jstr(e.text) + "}");
        case am::Event::ThinkStop:
            return delta("{\"type\": \"signature_delta\", \"signature\": " + jstr(am::SIGNATURE) + "}") + stop;
        case am::Event::ToolUse:  // whole: an empty input, then the full compact JSON in one delta (design 3.4)
            return start("{\"type\": \"tool_use\", \"id\": " + jstr(e.id) + ", \"name\": " + jstr(e.name) + ", \"input\": {}}") +
                   delta("{\"type\": \"input_json_delta\", \"partial_json\": " + jstr(e.input) + "}") + stop;
    }
    return "";
}

// The Anthropic writers on the job the shared core queued: the reply's thinking split and parser run here, on the
// detokenized text (streamed: each engine event; else the whole answer). usage, as the Messages API counts it (the total prompt is input_tokens +
// cache_creation_input_tokens + cache_read_input_tokens): cache_read = the rows reused, input = the rest of the
// prompt, cache_creation = 0 (no explicit cache writes).
void messages_reply(Server& srv, int fd, const am::Mapped& m, Job& job, size_t prompt) {
    am::Reply parser(m.callable, m.calls, srv.tok.fmt, job.think, dup_mode(srv.cfg), m.cut);
    const std::string id = "msg_" + am::random_hex(24);
    const auto usage = [&](long reused, long out) {
        reused = std::clamp(reused, 0L, (long)prompt);
        return "{\"input_tokens\": " + std::to_string((long)prompt - reused) + ", \"cache_creation_input_tokens\": 0, "
               "\"cache_read_input_tokens\": " + std::to_string(reused) + ", \"output_tokens\": " + std::to_string(out) + "}";
    };
    // N5 G532, --repeat-turn end: an answer that repeats its conversation's last assistant message is served as an end of turn.
    // The text it had before its tool calls is kept and only the calls are dropped (the parser holds every call until
    // finish, so none was streamed); the notice is appended as the last text block, at the next index; stop_reason
    // end_turn. Streamed and not, the same blocks (the coordinator's spec, 2026-11-19, after Codex). It ends once
    // --repeat-turn-after answers in a row are identical: the c.repeat before it in the history and this one
    // N5 G695 (--repeat-turn-unedited remind): while the history holds no successful edit (m.edited) the turn ends one
    // answer later, at N + 1; the N-th identical answer is served whole (spared) and the next request is reminded.
    // N5 G719 (hold): it ends at the cap H (--repeat-turn-unedited-limit) instead, every identical answer from the
    // N-th to the (H - 1)-th spared, and the notice is the one that names the count and "no file was changed".
    const auto due = [&](const Choice& c) {
        return srv.cfg.repeat == Config::Repeat::end && c.repeat && c.repeat + 1 >= srv.cfg.repeat_after;
    };
    const bool hold = srv.cfg.unedited == Config::Unedited::hold && !m.edited;
    // N5 G731 (--repeat-turn-edited remind): after an edit too the N-th is spared and reminded, and N + 1 ends.
    const bool edited_remind = m.edited && srv.cfg.edited_remind;
    const int end_at = end_at_of(srv.cfg, m.edited);
    // Precedence, --truncated-call over --repeat-turn end (called after the parser's finish): a reply the length limit
    // cut inside a call is served by the truncated-call rule alone (its complete calls run, its mark stays the last
    // text, the next request gets the note), and that rule's own bound ends a run of them. Under raw the repeat rule
    // applies as before the rule.
    const auto cut_first = [&] { return parser.cut() && m.cut != am::Cut::raw; };
    // --end-gate on (G791), C2: an answer the guard would end is served whole when the gate spares it (Job::gate_spare)
    const auto would_end = [&](const Choice& c) { return !cut_first() && due(c) && c.repeat + 1 >= end_at; };
    const auto ends = [&](const Choice& c) { return would_end(c) && !job.gate_spare; };
    const auto end_text = [&](const Choice& c) { return hold ? unedited_end_text(c.repeat + 1, srv.cfg.results_same) : std::string(REPEAT_END_TEXT); };
    const auto count_spared = [&](const Choice& c) {
        if (cut_first() || !due(c) || ends(c)) return;
        if (would_end(c)) {  // the gate's spare (G791): the next request's answer starts with the block
            std::fprintf(stderr, "carthage-server: end gate: the answer the repeat guard would end is served whole; the next "
                         "request's answer starts with the %s block (G791, --end-gate on)\n", m.gate_repeat_pick);
            std::lock_guard<std::mutex> g(srv.metrics.mu);
            ++srv.metrics.end_gate_spared;
            return;
        }
        if (edited_remind)
            std::fprintf(stderr, "carthage-server: repeat turn spared: the answer is served and the next request is "
                         "reminded (N5 G731, --repeat-turn-edited remind)\n");
        else
            std::fprintf(stderr, "carthage-server: repeat turn spared: no edit has succeeded in this conversation, the answer "
                         "is served and the next request is reminded (N5 G695, --repeat-turn-unedited %s)\n",
                         hold ? "hold" : "remind");
        std::lock_guard<std::mutex> g(srv.metrics.mu);
        ++srv.metrics.repeat_spared;
    };
    const auto count_end = [&](const Choice& c) {
        if (hold)
            std::fprintf(stderr, "carthage-server: repeat turn ended: the same answer was given %d times in a row and no "
                         "file was changed; the answer's tool calls are dropped and the turn ends (N5 G719, "
                         "--repeat-turn-unedited hold, --repeat-turn-unedited-limit %d)\n", c.repeat + 1,
                         srv.cfg.repeat_limit);
        else
            std::fprintf(stderr, "carthage-server: repeat turn ended: the answer's tool calls are dropped and the turn "
                         "ends (N5 G532, --repeat-turn end)\n");
        std::lock_guard<std::mutex> g(srv.metrics.mu);
        ++srv.metrics.repeat_ended;
        srv.metrics.repeat_ended_unedited += hold;
    };
    // --end-gate on (G791, the G791 counter): the turn's rows still open when an answer ends it
    const auto count_open = [&](const Choice& c) {
        if (!srv.cfg.end_gate || !m.gate_open_rows || (!ends(c) && std::strcmp(parser.stop_reason(), "end_turn") != 0)) return;
        std::lock_guard<std::mutex> g(srv.metrics.mu);
        srv.metrics.end_gate_open_at_end += m.gate_open_rows;
    };
    const auto ending = [&](const Choice& c) {  // the stop_reason / stop_sequence pair
        const std::string why = ends(c) ? "end_turn" : parser.stop_reason();
        return "\"stop_reason\": " + jstr(why) + ", \"stop_sequence\": " + (why == "stop_sequence" ? jstr(c.stop_string) : "null");
    };
    // N5 G695 a, --dup-calls drop: the parser dropped the copies before any block existed (am::Dups); counted once per
    // answer served, after finish, with one stderr line. usage.output_tokens stays the tokens generated.
    const auto count_dups = [&] {
        const int n = parser.dup_dropped();
        if (!n) return;
        std::fprintf(stderr, "carthage-server: duplicate tool calls dropped: %d of the answer's calls repeated the call "
                     "before them, the first one is served (N5 G695 a, --dup-calls %s)\n", n,
                     srv.cfg.dup_required ? "required" : "drop");
        std::lock_guard<std::mutex> g(srv.metrics.mu);
        srv.metrics.dup_calls += n;
    };
    const auto count_rejection = [&] {
        if (parser.rejected().empty()) return;
        // --truncated-call: the generated call is kept whole for diagnosis under --truncated-call-dir (the client is
        // not sent it under note); the line names the file
        if (parser.cut()) {
            const std::string kept = keep_cut(srv.cfg, parser.cut_text());
            std::fprintf(stderr, "carthage-server: tool call rejected (%s): cut by the length limit, %s (--truncated-call "
                         "%s); %zu bytes generated, ref %s, %s%s\n", parser.rejected().c_str(),
                         m.cut == am::Cut::raw ? "sent as text"
                         : m.cut == am::Cut::end ? "not served, no call of the reply is, the turn ends (--truncated-call-notes)"
                         : std::strcmp(parser.stop_reason(), "tool_use") == 0 ? "not served, the calls before it are"
                         : "not served, the reply ends with the mark",
                         m.cut == am::Cut::raw ? "raw" : "note", parser.cut_text().size(),
                         am::cut_ref(parser.cut_text()).c_str(),
                         !kept.empty() ? "kept in " : srv.cfg.truncated_dir.empty() ? "not kept (no --truncated-call-dir)"
                                                                                    : "NOT kept: the file could not be written in ",
                         !kept.empty() ? kept.c_str() : srv.cfg.truncated_dir.c_str());
        } else
            std::fprintf(stderr, "carthage-server: tool call rejected (%s): sent as text\n", parser.rejected().c_str());
        std::lock_guard<std::mutex> g(srv.metrics.mu);
        ++srv.metrics.rejected[parser.rejected()];
        srv.metrics.truncated_calls += parser.cut();
    };
    const std::string head = "{\"id\": " + jstr(id) + ", \"type\": \"message\", \"role\": \"assistant\", \"model\": " + jstr(m.model);
    if (!m.stream) {
        for (Event ev; next_event(job, fd, &ev);) {}
        if (!job.failure.empty()) throw Err{500, "internal server error", "server_error", "", "", {}};
        if (job.choices.empty()) return;  // cancelled while queued: the client is gone and nothing ran (N5 G418 a)
        const Choice& c = job.choices.at(0);
        std::vector<am::Block> blocks = am::blocks_of(parser, c.text, finish_of(c));
        count_rejection();
        count_dups();
        count_spared(c);
        count_open(c);
        if (ends(c)) {
            blocks.erase(std::remove_if(blocks.begin(), blocks.end(), [](const am::Block& b) { return b.tool; }), blocks.end());
            blocks.push_back({false, end_text(c), "", "", "", false});
            count_end(c);
        }
        std::string content;
        for (size_t i = 0; i < blocks.size(); ++i) content += (i ? ", " : "") + blocks[i].json();
        respond(fd, 200, head + ", \"content\": [" + content + "], " + ending(c) + ", \"usage\": " + usage(c.reused, c.tokens) + "}");
        srv.metrics.request("/v1/messages", 200);
        return;
    }
    srv.metrics.request("/v1/messages", 200);
    bool ok = write_all(fd, "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream; charset=utf-8\r\ncache-control: no-cache\r\n"
                            "x-accel-buffering: no\r\nconnection: close\r\n\r\n");
    bool started = false;  // message_start waits for the first event: every engine knows its reuse by then
    int next_index = 0;    // the next content block's index (after every block sent)
    // N5 G409: a ping whenever nothing was written for --ping-s (prefill, queue wait, a tool call the parser holds):
    // Claude Code drops a stream silent for 300 s and accepts pings before message_start (cc_trace t5b)
    auto last_write = std::chrono::steady_clock::now();
    const auto ping = [&] {
        if (!ok || std::chrono::steady_clock::now() - last_write < std::chrono::seconds(srv.cfg.ping_s)) return;
        ok = write_all(fd, sse("ping", "{\"type\": \"ping\"}"));
        last_write = std::chrono::steady_clock::now();
    };
    const auto send = [&](const std::vector<am::Event>& evs) {
        std::string o;
        if (!started) {
            o = sse("message_start", "{\"type\": \"message_start\", \"message\": " + head + ", \"content\": [], "
                    "\"stop_reason\": null, \"stop_sequence\": null, \"usage\": " + usage(job.prefill_reused, 0) + "}}");
            started = true;
        }
        for (const am::Event& e : evs) {
            o += sse_frames(e);
            next_index = std::max(next_index, e.index + 1);
        }
        if (ok && !o.empty()) {
            ok = write_all(fd, o);
            last_write = std::chrono::steady_clock::now();
        }
    };
    for (Event ev; next_event(job, fd, &ev, ping);) {
        if (job.cancel) ok = false;  // the client hung up
        if (!ok) { job.cancel = true; continue; }
        if (!ev.done) send(parser.feed(ev.text));
        ping();
    }
    if (!ok || (job.failure.empty() && job.choices.empty())) return;  // gone, or cancelled while queued (G418 a)
    send({});
    const bool overflow = job.failure.empty() && job.choices.at(0).overflow;
    if (!job.failure.empty() || overflow) {
        write_all(fd, sse("error", anthropic_err_body({500, overflow ? "the client did not read the stream; generation stopped"
                                                                     : "generation failed", "server_error", "", "", {}})));
        return;
    }
    const Choice& c = job.choices.at(0);
    std::vector<am::Event> last = parser.finish(finish_of(c));
    count_dups();
    count_spared(c);
    count_open(c);
    if (ends(c)) {  // the calls come last and whole (finish): dropped, and the notice takes the next index
        last.erase(std::remove_if(last.begin(), last.end(), [](const am::Event& e) { return e.kind == am::Event::ToolUse; }),
                   last.end());
        send(last);
        last.clear();
        for (const am::Event::Kind k : {am::Event::TextStart, am::Event::TextDelta, am::Event::Stop})
            last.push_back({k, next_index, k == am::Event::TextDelta ? end_text(c) : "", "", "", ""});
        count_end(c);
    }
    send(last);
    count_rejection();
    // message_delta's usage: output_tokens only (the shape the measured Claude Code session accepted, design 1); the
    // prompt split is message_start's
    write_all(fd, sse("message_delta", "{\"type\": \"message_delta\", \"delta\": {" + ending(c) + "}, \"usage\": "
                                           "{\"output_tokens\": " + std::to_string(c.tokens) + "}}") +
                      sse("message_stop", "{\"type\": \"message_stop\"}"));
}

// POST /v1/messages and /v1/messages/count_tokens (the same mapping and render; count_tokens runs no engine)
void messages(Server& srv, int fd, const std::string& body, bool count) {
    if (!srv.tok.chat) throw bad("this tokenizer has no chat template", "messages");
    cj::Value j;
    try {
        j = cj::parse(body);
    } catch (const std::exception&) {
        throw bad("invalid request: the body is not valid JSON");
    }
    am::Mapped m;
    // N5 G707, --stagnation-note on: the notes are a function of the history alone, added while it is mapped and kept
    // nowhere; generation only (count_tokens counts the client's conversation, as for the reminders below)
    std::vector<am::Stagnant> stagnant;
    if (srv.cfg.stagnation_note && !count) stagnant = am::stagnant(j, srv.cfg.edit_tools, srv.cfg.readonly_tools);
    std::vector<am::Cycle> cyc;  // N5 G765, --stagnation-cycle on: as the notes above, a function of the history alone
    if (srv.cfg.stagnation_cycle && !count) cyc = am::cycles(j, srv.cfg.edit_tools);
    am::ResultNotes notes = am::stagnation_notes(stagnant, cyc);
    // --end-gate on (G791): N1, the name fact, after the D2 and cycle notes of a result; as they, a function of the
    // history up to that result, generation only
    std::vector<am::FactNote> facts;
    if (srv.cfg.end_gate && !count) facts = am::fact_notes(j, gate_cfg(srv.cfg), notes);
    const auto map_now = [&] {
        try {
            m = am::map_request(j, srv.tok.fmt, count, srv.cfg.result_call_order,
                                srv.cfg.truncated_note ? am::Cut::note : am::Cut::raw, &notes);
            m.cut = cut_mode(srv.cfg, j);
            if (srv.cfg.thinking >= 0 && srv.tok.fmt.enable_kwarg) m.thinking = srv.cfg.thinking;  // N5 G621 c: --thinking
        } catch (const am::MapError& e) {
            throw Err{e.status, e.what(), e.type, "", "", {}};
        } catch (const std::invalid_argument& e) {  // TemplateError: a value the template context cannot hold
            throw bad(e.what());
        }
    };
    map_now();
    // --ledger server (stage 1b, G802): the turn's requirement list, written once the body is known to map (the writer
    // may run the engine), appended to the request text of message t0 in the rig's bytes (list_writer). Generation
    // only. The mapping is redone with it; its rows feed the end gate. One line per request that carries it (G801 b):
    // where, how many rows, and the block's sha256, so a row can audit what the model read.
    TurnList list;
    if (srv.cfg.ledger_server && !count) {
        list = list_writer(srv, fd, j);
        if (list.placed) {
            notes[{list.msg, list.block}] = list.text;
            map_now();
            carthage::Sha256 h;
            h.update(list.text.data(), list.text.size());
            std::fprintf(stderr, "carthage-server: ledger list placed in message %zu block %zu: %zu rows, sha256 %s "
                         "(--ledger server)\n", list.msg, list.block, list.rows.size(), h.hex().c_str());
        }
    }
    if (m.reordered) {  // N5 G629
        std::lock_guard<std::mutex> g(srv.metrics.mu);
        srv.metrics.results_reordered += m.reordered;
    }
    // N5 G707: the notes of the last user message (a system message may follow it) are this request's own; the
    // earlier ones were counted by the requests that ended there. Nothing is kept between requests, as for G695's
    // reminder below: a request sent again (a client's retry) is counted and logged again, and none is counted when
    // the history ends with an assistant message (a prefill continues an answer to a result already counted).
    size_t last_user = j["messages"].arr.size();  // the effective tail: a trailing system message is skipped (R4-1)
    while (last_user > 0 && j["messages"].arr[last_user - 1]["role"].str == "system") --last_user;
    if (last_user && j["messages"].arr[last_user - 1]["role"].str != "user") last_user = 0;
    int fresh = 0, top = 0;
    for (const am::Stagnant& s : stagnant)
        if (s.msg + 1 == last_user) {
            std::lock_guard<std::mutex> g(srv.metrics.mu);
            ++srv.metrics.stagnation_notes[am::stagnation_level(s.n) - 1];
            ++fresh;
            top = std::max(top, s.n);
        }
    if (fresh)
        std::fprintf(stderr, "carthage-server: stagnation note: %d tool result(s) of the last user message repeat an earlier "
                     "call and its result with no edit and no new command between them, occurrence %d at most; %zu "
                     "note(s) in the prompt (N5 G707, --stagnation-note on)\n", fresh, top, stagnant.size());
    for (const am::Cycle& c : cyc)  // N5 G765: counted and logged as the notes above, by the request that ends there
        if (c.msg + 1 == last_user) {
            {
                std::lock_guard<std::mutex> g(srv.metrics.mu);
                ++srv.metrics.stagnation_cycle_notes;
            }
            std::fprintf(stderr, "carthage-server: stagnation cycle note: the last %d answers make the same calls as the %d "
                         "before them with no successful edit among them; %zu cycle note(s) in the prompt (N5 G765, "
                         "--stagnation-cycle on)\n", c.k, c.k, cyc.size());
        }
    int fresh_facts = 0;  // G791: counted and logged as the notes above, by the request that ends there
    for (const am::FactNote& f : facts) fresh_facts += f.msg + 1 == last_user;
    if (fresh_facts) {
        {
            std::lock_guard<std::mutex> g(srv.metrics.mu);
            srv.metrics.end_gate_fact_notes += fresh_facts;
        }
        std::fprintf(stderr, "carthage-server: end gate fact note: %d failing result(s) of the last user message name what "
                     "an edit added and no file call used; %zu fact note(s) in the prompt (G791, --end-gate on)\n",
                     fresh_facts, facts.size());
    }
    if (!m.ignored.empty()) {  // a label is the key's path in [A-Za-z0-9_.], at most 64 characters, 64 distinct, else "other"
        std::lock_guard<std::mutex> g(srv.metrics.mu);
        for (const std::string& k : m.ignored) {
            std::string l;
            for (char ch : k.substr(0, 64))  // ASCII only, whatever the locale (Codex)
                l += (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '.' ? ch : '_';
            auto& map = srv.metrics.ignored;
            ++map[map.count(l) || map.size() < 64 ? l : "other"];
        }
    }
    // N5 G532, --repeat-turn nudge: when the last N (--repeat-turn-after) tool turns are the same calls with the same
    // results (token ids, am::repeat_run), one reminder goes in as user text after the last tool result, before the
    // generation prefix: only the prompt's tail changes, so the reuse of everything before it is kept. Generation only
    // (count_tokens counts the client's conversation). TEST ONLY (CARTHAGE_TEST_FAULT): nudge_at_start, the reminder
    // as the first message instead (the mutant).
    const auto remind = [&](const std::string& text) {
        static const bool at_start = test_fault("nudge_at_start");
        const am::Value note = am::msg("user", text);
        if (at_start) m.messages.insert(m.messages.begin(), note);
        else m.messages.push_back(note);
    };
    // N5 G695, --repeat-turn end with --repeat-turn-unedited remind: a history with no successful edit whose last N
    // assistant messages are identical (the N-th was served, spared) gets one reminder, placed as nudge's. Nothing is
    // kept between requests: the client's history never holds the reminder, so a resent request gets the same prompt.
    // None when the history ends with an assistant message (a prefill is continued as it is). TEST ONLY: edited_always.
    // N5 G719 (hold): every held request is reminded, the one whose tail holds exactly N identical answers with
    // G695's text and each later one with the second text; both are a function of the history alone, so a resent
    // request gets the same prompt, and the reminder stays the request's last user text (only the tail changes).
    static const bool edited_always = test_fault("edited_always");
    // N5 G735: under --edit-evidence followup a failed edit followed by a successful other call is an edit too.
    // N5 G731 (--repeat-turn-edited remind): after an edit the request whose tail holds N or more identical answers
    // gets the hold's second text (it claims nothing about files); a function of the history alone, as the others.
    m.edited = edited_always || am::edited(j, srv.cfg.edit_tools, srv.cfg.readonly_tools, srv.cfg.edit_followup);
    const bool reminds = m.edited ? srv.cfg.edited_remind : srv.cfg.unedited != Config::Unedited::end;
    // N5 G771 (--repeat-turn-results same): both counts, the reminder's here and the breaker's (Job::history_run), are
    // the identical answers whose results are identical too; a function of the history alone, as the others.
    if (!count && srv.cfg.results_same)
        m.result_run = am::repeat_run(j, [&](const std::string& s) { return srv.tok.encode(s, false); });
    // --end-gate on (G791, native/end_gate.h): the ledger of the current user turn, a function of the history alone.
    // gate_stop (C1) is fed when the model ends its answer after an edit; gate_repeat (C2) arms the spare of an answer
    // the guard would end, or, at the request after one (its tail holds end_at identical answers, a state only a spare
    // creates), starts the answer. That request carries no tail reminder: the block says it once (register R6).
    bool gate_suppress = false;
    if (!count && srv.cfg.end_gate) {
        const am::GateCfg g = gate_cfg(srv.cfg);
        const am::Ledger l = am::ledger(j, list.rows, g);
        const int run = am::result_aware_run(am::assistant_tail_run(m.messages), m.result_run);
        const am::Choice stop = am::choose(l, am::Trigger::stop, g), rep = am::choose(l, am::Trigger::repeat, g);
        m.gate_stop = am::gate_text(l, stop, am::Trigger::stop, g, run);
        m.gate_stop_pick = am::pick_name(stop.kind);
        m.gate_repeat = am::gate_text(l, rep, am::Trigger::repeat, g, run);
        m.gate_repeat_pick = am::pick_name(rep.kind);
        m.gate_prefix = srv.cfg.repeat == Config::Repeat::end && run >= end_at_of(srv.cfg, m.edited);
        for (const am::Row& row : l.rows)
            m.gate_open_rows += !row.spent && (row.status == am::RowStatus::open || row.status == am::RowStatus::stale);
        // the reminder gives way only where the block is fed: feedable's conditions, with the reply's thinking mode
        // read from the template and the request's switch (generation() checks the rendered prompt's end again)
        const auto& f = srv.tok.fmt;
        const am::Think think = !f.thinking() || m.thinking == 0 ? am::Think::off : am::Think::maybe;
        gate_suppress = m.gate_prefix && !m.gate_repeat.empty() &&
                        feedable(1, m.stops, f, think, m, m.gate_repeat + "\n\n" + f.call_open + "\n" + f.call_line);
        // u_criterion (2.6, a metric): the request after a U block, on the call bound to it
        const auto& ms = j["messages"].arr;
        size_t asst = ms.size();
        while (asst > 0 && !(ms[asst - 1].has("role") && ms[asst - 1]["role"].kind == cj::Value::Str &&
                             ms[asst - 1]["role"].str == "assistant"))
            --asst;
        if (!l.markers.empty() && asst && l.markers.back().msg + 1 == asst && l.markers.back().t == am::Trigger::stop &&
            l.markers.back().row)
            for (const am::Run& r : l.runs)
                for (const am::Row& row : l.rows)
                    if (r.bound && r.call_msg + 1 == asst && row.id == l.markers.back().row) {
                        const int v = am::u_criterion(row, r.cmd);
                        std::lock_guard<std::mutex> lk(srv.metrics.mu);
                        ++srv.metrics.end_gate_u[v < 0 ? 2 : v ? 0 : 1];
                    }
    }
    const int tail_run = count || srv.cfg.repeat != Config::Repeat::end || !reminds ? 0
                       : am::result_aware_run(am::assistant_tail_run(m.messages), m.result_run);
    if (tail_run >= srv.cfg.repeat_after && j["messages"].arr.back()["role"].str != "assistant" && !gate_suppress) {
        const bool hold = !m.edited && srv.cfg.unedited == Config::Unedited::hold, later = hold && tail_run > srv.cfg.repeat_after;
        remind(m.edited || later ? UNEDITED_REMINDER_LATER : UNEDITED_REMINDER);
        if (m.edited)
            std::fprintf(stderr, "carthage-server: repeat turn reminder: the last %d answers are identical; the reminder "
                         "is appended (N5 G731, --repeat-turn-edited remind)\n", tail_run);
        else if (hold)
            std::fprintf(stderr, "carthage-server: repeat turn reminder: the last %d answers are identical and no edit has "
                         "succeeded; the %s reminder is appended (N5 G719, --repeat-turn-unedited hold)\n", tail_run,
                         later ? "second" : "first");
        else
            std::fprintf(stderr, "carthage-server: repeat turn reminder: the last %d answers are identical and no edit has "
                         "succeeded; the reminder is appended (N5 G695, --repeat-turn-unedited remind)\n", srv.cfg.repeat_after);
        std::lock_guard<std::mutex> g(srv.metrics.mu);
        ++srv.metrics.repeat_reminded;
        srv.metrics.repeat_reminded_later += later;
        srv.metrics.repeat_reminded_edited += m.edited;
    }
    if (!count && srv.cfg.repeat == Config::Repeat::nudge) {
        const int k = am::repeat_run(j, [&](const std::string& s) { return srv.tok.encode(s, false); });
        if (k >= srv.cfg.repeat_after) {
            remind(repeat_reminder(k));
            std::fprintf(stderr, "carthage-server: repeat nudge: the last %d tool turns are identical calls with identical "
                         "results; the reminder is appended (N5 G532, --repeat-turn nudge)\n", k);
            std::lock_guard<std::mutex> g(srv.metrics.mu);
            ++srv.metrics.repeat_nudged;
        }
    }
    if (!count) {
        Request r = messages_request(m);
        if (srv.cfg.messages_greedy && (r.temperature > 0 || r.top_k > 0 || r.top_p < 1)) {  // same tokens on a rerun
            r.temperature = 0; r.top_p = 1; r.top_k = 0;
            std::lock_guard<std::mutex> g(srv.metrics.mu);
            ++srv.metrics.sampling_pinned;
        }
        generation(srv, fd, r, &m);
        return;
    }
    check_model(srv, m.model);
    respond(fd, 200, "{\"input_tokens\": " + std::to_string(chat_ids(srv, m.messages_json(), m.kwargs_json()).size()) + "}");
    srv.metrics.request("/v1/messages/count_tokens", 200);
}

// constant time in the key's length
bool same_key(const std::string& got, const std::string& want) {
    unsigned diff = got.size() != want.size();
    for (size_t i = 0; i < want.size(); ++i) diff |= (unsigned char)want[i] ^ (unsigned char)(i < got.size() ? got[i] : 0);
    return diff == 0;
}

void handle(Server& srv, int fd, const std::string& peer) {
    HttpRequest req;
    std::string label = "other";
    std::string route;  // from the request line, before the rest is read (or refused)
    bool anthropic = false;  // the /v1/messages routes answer errors in the Anthropic form, those of reading it included
    try {
        try {
            req = read_request(fd, srv.cfg.max_body, srv.cfg.max_body_messages, &route);
        } catch (const Err&) {
            anthropic = route == "/v1/messages" || route == "/v1/messages/count_tokens";
            if (anthropic) label = route;  // counted under its route (the OpenAI routes keep "other", as serving/app.py)
            throw;
        }
        req.peer = peer;
        label = req.path;
        anthropic = req.path == "/v1/messages" || req.path == "/v1/messages/count_tokens";
        if (req.path != "/healthz" && !srv.cfg.api_key.empty()) {
            // Bearer; on the /v1/messages routes also x-api-key (Claude Code's ANTHROPIC_API_KEY): at least one, and
            // every one presented must match
            const auto a = req.headers.find("authorization"), x = anthropic ? req.headers.find("x-api-key") : req.headers.end();
            // both compares always run, combined without short-circuit: no timing difference between the headers
            const bool has_a = a != req.headers.end(), has_x = x != req.headers.end();
            const bool ok_a = same_key(has_a ? a->second : "", "Bearer " + srv.cfg.api_key);
            const bool ok_x = same_key(has_x ? x->second : "", srv.cfg.api_key);
            const bool ok = has_x ? ((ok_a | !has_a) & ok_x) : ok_a;
            if (!ok) throw Err{401, "invalid or missing API key", "authentication_error", "", "invalid_api_key", {}};
        }
        srv.rate_limit(client_of(srv, req));
        const bool post = req.method == "POST", get = req.method == "GET";
        if (req.path == "/healthz" || req.path == "/metrics" || req.path == "/v1/models") {
            if (!get) throw Err{405, "Method Not Allowed", "invalid_request_error", "", "", {}};
            if (req.path == "/healthz") respond(fd, 200, "{\"status\": \"ok\"}");
            else if (req.path == "/metrics") respond(fd, 200, srv.metrics.render(), "text/plain; version=0.0.4");
            else respond(fd, 200, "{\"object\": \"list\", \"data\": [{\"id\": " + jstr(srv.cfg.model_id) +
                                  ", \"object\": \"model\", \"created\": 0, \"owned_by\": \"carthage\", \"context_length\": " +
                                  std::to_string(srv.eng->max_len) + "}]}");
            srv.metrics.request(label, 200);
            return;
        }
        if (req.path == "/v1/chat/completions" || req.path == "/v1/completions") {
            if (!post) throw Err{405, "Method Not Allowed", "invalid_request_error", "", "", {}};
            const bool chat = req.path == "/v1/chat/completions";
            if (chat && !srv.tok.chat) throw bad("this tokenizer has no chat template", "messages");
            generation(srv, fd, parse_request(req.body, chat));
            return;
        }
        if (anthropic) {  // the query string (Claude Code's ?beta=true) is already cut from the path
            if (!post) throw Err{405, "Method Not Allowed", "invalid_request_error", "", "", {}};
            messages(srv, fd, req.body, req.path == "/v1/messages/count_tokens");
            return;
        }
        throw Err{404, "Not Found", "invalid_request_error", "", "", {}};
    } catch (const Err& e) {
        if (e.status == 0) return;  // the client went away before its request was complete
        respond(fd, e.status, anthropic ? anthropic_err_body(e) : err_body(e), "application/json", e.headers);
        srv.metrics.request(label, e.status);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "carthage-server: internal error: %s\n", e.what());
        const Err ie{500, "internal server error", "server_error", "", "", {}};
        respond(fd, 500, anthropic ? anthropic_err_body(ie) : err_body(ie));
        srv.metrics.request(label, 500);
    }
}

// ---------------------------------------------------------------- startup

std::string read_key(const std::string& path) {
    // one descriptor for the checks and the read: the path cannot be swapped in between, and no symlink is followed
    const int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error(path + ": cannot open (" + std::strerror(errno) + ")");
    struct stat st;
    std::string content;
    const bool ok = fstat(fd, &st) == 0;
    if (ok && S_ISREG(st.st_mode) && st.st_uid == getuid() && !(st.st_mode & 077)) {
        char buf[4096];
        ssize_t n;
        while ((n = read(fd, buf, sizeof buf)) > 0 && content.size() < 65536) content.append(buf, (size_t)n);
    }
    close(fd);
    if (!ok) throw std::runtime_error(path + ": cannot stat");
    if (!S_ISREG(st.st_mode)) throw std::runtime_error(path + ": not a regular file");
    if (st.st_uid != getuid()) throw std::runtime_error(path + ": not owned by this user");
    if (st.st_mode & 077) throw std::runtime_error(path + ": readable by others; chmod 600 it");
    std::string key = content.substr(0, content.find('\n'));
    key.erase(0, key.find_first_not_of(" \t\r"));
    key.erase(key.find_last_not_of(" \t\r") + 1);
    if (key.size() < 16) throw std::runtime_error(path + ": the key must be at least 16 characters");
    return key;
}

std::string loopback_address(const std::string& host) {  // "" = not (only) loopback
    addrinfo* res = nullptr;
    addrinfo hints{};
    hints.ai_flags = AI_NUMERICHOST;
    std::vector<std::string> addrs;
    auto collect = [&](addrinfo* r) {
        for (addrinfo* p = r; p; p = p->ai_next) {
            char buf[INET6_ADDRSTRLEN] = {0};
            if (p->ai_family == AF_INET) inet_ntop(AF_INET, &((sockaddr_in*)p->ai_addr)->sin_addr, buf, sizeof buf);
            else if (p->ai_family == AF_INET6) inet_ntop(AF_INET6, &((sockaddr_in6*)p->ai_addr)->sin6_addr, buf, sizeof buf);
            if (buf[0]) addrs.push_back(buf);
        }
    };
    if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0) {
        hints.ai_flags = 0;
        if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0) return "";
    }
    collect(res);
    freeaddrinfo(res);
    if (addrs.empty()) return "";
    std::string v4;
    for (const auto& a : addrs) {
        if (a.find(':') == std::string::npos) {
            if (a.compare(0, 4, "127.") != 0) return "";
            if (v4.empty()) v4 = a;
        } else if (a != "::1") return "";
    }
    return v4.empty() ? addrs.front() : v4;
}

// EC1 v1 lock for --reuse 64: the validation record must name this executable's sha256 (tools/ec1v1_validate.py).
// X5 admission default: the VRAM cap (MiB) of this machine's hardware profiles (tools/hardware_profiles/*.v2.json next
// to the executable's tree) whose GPU UUID is this device's; the smallest when several match (src names the file),
// -1 when none does. The Python resolver also matches software / conditions; this conservative rule needs no probe.
std::string device_uuid() {  // nvidia-smi's form ("GPU-xxxxxxxx-..."), "" when the device is unavailable
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return "";
    char uuid[64];
    const unsigned char* u = (const unsigned char*)prop.uuid.bytes;
    std::snprintf(uuid, sizeof uuid, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0], u[1],
                  u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
    return uuid;
}

// X5 serve plans: a model's memory identity, as tools/serve_plan.py header_identity: the file size and the FNV-1a 64
// of its header (magic + length + JSON), "" when unreadable (the VRAM model reads nothing else of the file)
std::string header_fnv(const std::string& path, long long* bytes) {
    std::ifstream in(path, std::ios::binary);
    char head[16];
    if (!in.read(head, 16) || std::memcmp(head, "CBIN0001", 8) != 0) return "";
    unsigned long long n = 0;
    for (int i = 15; i >= 8; --i) n = n << 8 | (unsigned char)head[i];
    if (n > (64ull << 20)) return "";
    std::string all(head, 16);
    all.resize(16 + n);
    if (!in.read(all.data() + 16, (std::streamsize)n)) return "";
    unsigned long long h = 0xCBF29CE484222325ull;
    for (const char c : all) h = (h ^ (unsigned char)c) * 0x100000001B3ull;
    in.seekg(0, std::ios::end);
    *bytes = (long long)in.tellg();
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", h);
    return hex;
}

// X5 startup summary: ONE JSON line on stderr naming the plan, the GPU, the cap and its source, the configuration, the
// device memory before / after load with the engine's measured and predicted allocation, and the decision (with the
// refusal reason and the stage it happened at: plan / cap / pre-load / post-load)
struct Startup {
    std::string plan, preset, gpu, cap_src, stage = "plan", draft, spec, reuse, thinking = "request", repeat = "count", reply_repeat = "off", unedited = "end", repeat_edited = "end", repeat_results = "ignore", edit_evidence = "tool", dup_calls = "keep", edit_tools, result_order = "client", truncated = "raw", stagnation = "off", pre_stop = "off", readonly_tools, end_gate = "off", ledger = "off";
    double cap = -1, before = -1, after = -1, pred_engine = -1, margin = -1, reserve = 16, lo = -1, tau = -1;
    int slots = 1, max_len = 0, stream = -1, piece = -1, lookup_k = 0, lookup_ngram = 0, draft_k = 0, warm_ms = -1;
    long long expert_blocks = -1;  // N5 G360: the MoE expert cache the load fitted under the cap (-1: not asked)
    long long kv_cap = -1;         // N5 G380 b: the elastic KV's stride after the load (-1: the fixed layout, max_len)
    void print(const char* decision, const std::string& why) const {
        auto num = [](double x) { return x < 0 ? std::string("null") : jnum(std::round(x * 10) / 10); };
        auto str = [](const std::string& s) { return s.empty() ? std::string("null") : jstr(s); };
        // --end-gate and --ledger are named only when on: off, the line is the server's before them, byte for byte
        const std::string gated = (end_gate != "off" ? ", \"end_gate\": " + jstr(end_gate) : std::string()) +
                                  (ledger != "off" ? ", \"ledger\": " + jstr(ledger) : std::string());
        std::fprintf(stderr, "carthage-server: startup {\"decision\": \"%s\", \"stage\": \"%s\", \"reason\": %s, \"plan\": %s, "
                     "\"preset\": %s, \"gpu_uuid\": %s, \"cap_mib\": %s, \"cap_source\": %s, \"slots\": %d, \"max_len\": %d, "
                     "\"lo_cache_mb\": %s, \"stream_layers\": %s, \"batch_piece\": %s, \"device_before_load_mib\": %s, "
                     "\"device_after_load_mib\": %s, \"engine_measured_mib\": %s, \"engine_predicted_mib\": %s, "
                     "\"margin_mib\": %s, \"reserve_mib\": %s, \"draft_tau\": %s, \"lookup\": %s, \"draft\": %s, "
                     "\"draft_k\": %d, \"spec_policy\": %s, \"reuse\": %s, \"warm\": %s, \"warm_delay_ms\": %s, "
                     "\"expert_cache_blocks\": %s, \"kv_mode\": \"%s\", \"kv_cap\": %lld, \"thinking\": \"%s\", \"repeat_turn\": \"%s\", "
                     "\"reply_repeat\": \"%s\", \"repeat_unedited\": \"%s\", \"edit_tools\": %s, \"dup_calls\": \"%s\", "
                     "\"tool_result_order\": \"%s\", \"truncated_call\": \"%s\", \"stagnation_note\": \"%s\", "
                     "\"readonly_tools\": %s, \"pre_stop_review\": \"%s\", \"repeat_edited\": \"%s\", "
                     "\"edit_evidence\": \"%s\", \"repeat_results\": \"%s\"%s}\n",
                     decision, stage.c_str(), str(why).c_str(), str(plan).c_str(), str(preset).c_str(), str(gpu).c_str(),
                     cap == 0 ? "0" : num(cap).c_str(), str(cap_src).c_str(), slots, max_len, num(lo).c_str(),
                     stream < 0 ? "null" : std::to_string(stream).c_str(), piece < 0 ? "null" : std::to_string(piece).c_str(),
                     num(before).c_str(), num(after).c_str(), num(before < 0 || after < 0 ? -1 : after - before).c_str(),
                     num(pred_engine).c_str(), num(margin).c_str(), num(reserve).c_str(),
                     tau < 0 ? "null" : jnum(tau).c_str(),
                     lookup_k ? ("[" + std::to_string(lookup_k) + ", " + std::to_string(lookup_ngram) + "]").c_str() : "null",
                     str(draft).c_str(), draft_k, str(spec).c_str(), str(reuse).c_str(), warm_ms < 0 ? "false" : "true",
                     warm_ms < 0 ? "null" : std::to_string(warm_ms).c_str(),
                     expert_blocks < 0 ? "null" : std::to_string(expert_blocks).c_str(), kv_cap < 0 ? "fixed" : "elastic",
                     kv_cap < 0 ? (long long)max_len : kv_cap, thinking.c_str(), repeat.c_str(), reply_repeat.c_str(),
                     unedited.c_str(), jstr(edit_tools).c_str(), dup_calls.c_str(), result_order.c_str(),
                     truncated.c_str(), stagnation.c_str(), jstr(readonly_tools).c_str(), pre_stop.c_str(),
                     repeat_edited.c_str(), edit_evidence.c_str(), repeat_results.c_str(), gated.c_str());
    }
    [[noreturn]] void refuse(const std::string& why) const {
        print("refused", why);
        std::exit(2);
    }
};

double profile_vram_cap(std::string* src) {
    const std::string uuid = device_uuid();
    if (uuid.empty()) return -1;
    char exe[4096];
    const ssize_t len = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (len <= 0) return -1;
    exe[len] = 0;
    std::string dir(exe);
    dir = dir.substr(0, dir.rfind('/')) + "/../tools/hardware_profiles";
    DIR* d = opendir(dir.c_str());
    if (!d) return -1;
    double best = -1;
    for (dirent* e; (e = readdir(d));) {
        const std::string name = e->d_name;
        if (name.size() < 8 || name.compare(name.size() - 8, 8, ".v2.json")) continue;
        std::ifstream in(dir + "/" + name);
        std::stringstream text;
        text << in.rdbuf();
        try {
            const cj::Value v = cj::parse(text.str());
            bool mine = false;
            for (const cj::Value& g : v["fingerprint"]["identity"]["gpus"].arr)
                mine = mine || (g.has("uuid") && g["uuid"].kind == cj::Value::Str && g["uuid"].str == uuid);
            if (!mine || !v["policy"].has("vram_cap_bytes")) continue;
            const double cap = (double)v["policy"]["vram_cap_bytes"].i() / (1 << 20);
            if (!(cap > 0)) {  // only --vram-cap-mib 0 turns admission off; a profile's 0 is a broken profile
                std::fprintf(stderr, "carthage-server: skipping hardware profile %s: vram_cap_bytes not positive\n", name.c_str());
                continue;
            }
            if (best < 0 || cap < best) { best = cap; *src = dir + "/" + name; }
        } catch (const std::exception& ex) {  // an unreadable profile is skipped (and said), never trusted
            std::fprintf(stderr, "carthage-server: skipping hardware profile %s: %s\n", name.c_str(), ex.what());
        }
    }
    closedir(d);
    return best;
}

bool reuse64_validated(const char* argv0) {
    if (const char* t = std::getenv("CARTHAGE_TEST_REUSE64_UNVALIDATED"); t && std::string(t) == "1") {
        std::fprintf(stderr, "%s: --reuse 64 UNVALIDATED (TEST ONLY: the validation run itself)\n", argv0);
        return true;
    }
    char exe[4096];
    const ssize_t len = readlink("/proc/self/exe", exe, sizeof exe - 1);
    std::string why;
    if (len <= 0) {
        why = "executable path unavailable";
    } else {
        exe[len] = 0;
        const std::string path(exe), rec = path.substr(0, path.rfind('/')) + "/../results/step5/ec1v1/validated_identity.json";
        std::string sha;
        if (FILE* f = popen(("sha256sum '" + path + "'").c_str(), "r")) {
            char buf[128] = {0};
            if (std::fgets(buf, sizeof buf, f)) sha = std::string(buf).substr(0, 64);
            pclose(f);
        }
        std::ifstream in(rec);
        std::stringstream text;
        text << in.rdbuf();
        try {
            const cj::Value v = cj::parse(text.str());
            if (sha.size() == 64 && v.has("server_sha256") && v["server_sha256"].kind == cj::Value::Str &&
                v["server_sha256"].str == sha)
                return true;
            why = "not validated for this executable";
        } catch (const std::exception& ex) {
            why = std::string("no valid record ") + rec + " (" + ex.what() + ")";
        }
    }
    std::fprintf(stderr, "%s: --reuse 64: %s -> 512\n", argv0, why.c_str());
    return false;
}

// N5 G163: the speculation measured for one GPU and model (tools/hardware_profiles/spec_policy.json). An entry
// matches this device by {name, cc} (a policy is a property of the GPU model, not of one board) and the served file
// by its header identity {bytes, header_fnv1a64} (tools/serve_plan.py header_identity); its draft is a file next to
// the model, checked by the same identity on one open file whose /proc/self/fd path is what the engine loads (as
// for a planned model: a swap of the path after the check cannot change the draft). No entry: no speculation. A
// malformed file or a stale draft throws.
struct SpecPolicy {
    int lookup_k = 0, lookup_ngram = 0, draft_k = 0;
    std::string draft, draft_file, source;  // draft: the verified open file's /proc/self/fd path; draft_file: its name
};

SpecPolicy spec_policy_for(const std::string& file, const std::string& cbin, const std::string& model_path) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("cannot read the file");
    std::stringstream text;
    text << in.rdbuf();
    const cj::Value v = cj::parse(text.str());
    if (!v.has("format") || v["format"].kind != cj::Value::Str || v["format"].str != "carthage-spec-policy/1")
        throw std::runtime_error("not a carthage-spec-policy/1 file");
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) throw std::runtime_error("no CUDA device");
    const std::string cc = std::to_string(prop.major) + "." + std::to_string(prop.minor);
    long long bytes = -1;
    const std::string fnv = header_fnv(model_path, &bytes);
    if (fnv.empty()) throw std::runtime_error(cbin + ": not a readable .cbin");
    SpecPolicy sp;
    sp.source = "no entry for " + std::string(prop.name) + " (cc " + cc + ") and this model (header " + fnv + ", " +
                std::to_string(bytes) + " B): no speculation";
    if (!v.has("policies") || v["policies"].kind != cj::Value::Arr) throw std::runtime_error("no policies array");
    for (const cj::Value& e : v["policies"].arr) {
        const cj::Value &g = e["gpu"], &m = e["model"];
        if (g["name"].s() != prop.name || g["cc"].s() != cc || m["header_fnv1a64"].s() != fnv || m["bytes"].i() != bytes)
            continue;
        sp.lookup_k = e["lookup"]["k"].i32();
        sp.lookup_ngram = e["lookup"]["ngram"].i32();
        // a verify pass is the current token + K drafts: K + 1 <= GRAPH_MAX_ROWS keeps it in the graphs (a policy is the
        // measured best, which never crossed into the eager path; tests/test_lookup_policy.py checks the recorded table)
        const int kmax = carthage::GRAPH_MAX_ROWS - 1;
        if (sp.lookup_k < -kmax || sp.lookup_k > kmax || sp.lookup_ngram < 0 || sp.lookup_ngram > 8)
            throw std::runtime_error("lookup out of range (|k| <= " + std::to_string(kmax) + ", ngram 0..8)");
        if (e["draft"].kind != cj::Value::Null) {
            const cj::Value& d = e["draft"];
            const std::string& name = d["file"].s();
            sp.draft_k = d["k"].i32();
            if (name.empty() || name.find('/') != std::string::npos || sp.draft_k < 1 || sp.draft_k > kmax)
                throw std::runtime_error("draft: a plain file name next to the model and k 1.." + std::to_string(kmax));
            const size_t slash = cbin.rfind('/');
            const std::string path = (slash == std::string::npos ? std::string() : cbin.substr(0, slash + 1)) + name;
            // non-blocking: a FIFO or a device named there must refuse, not hang the startup; kept open while serving
            const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
            if (fd < 0) throw std::runtime_error(path + ": cannot open (" + std::strerror(errno) + ")");
            struct stat st{};
            if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
                close(fd);
                throw std::runtime_error(path + ": not a regular file");
            }
            sp.draft = "/proc/self/fd/" + std::to_string(fd);
            sp.draft_file = path;
            long long db = -1;
            const std::string dh = header_fnv(sp.draft, &db);
            if (dh != d["header_fnv1a64"].s() || db != d["bytes"].i())
                throw std::runtime_error("stale entry: " + path + " (header " + (dh.empty() ? "unreadable" : dh) + ", " +
                                         std::to_string(db) + " B) is not the recorded draft");
        }
        sp.source = file + ": " + e["evidence"].s();
        return sp;
    }
    return sp;
}

// Every option main() parses (N5 G621 c): the parser refuses a name missing here, so --help cannot drift from it;
// tests/test_server_messages.py checks the table against the parser's names. The details: the header of this file.
struct Option { const char* name; const char* arg; const char* help; };
constexpr Option OPTIONS[] = {
    {"--help", "", "print these options and exit 0"},
    {"--model-dir", "DIR", "the tokenizer, chat template and generation_config (required)"},
    {"--cbin", "FILE", "the model file (required without --fake-engine)"},
    {"--model-id", "ID", "the model name served"},
    {"--model-alias", "NAME", "another model name served (repeatable)"},
    {"--host", "ADDR", "the bind address (default 127.0.0.1)"},
    {"--port", "N", "the port (default 8000)"},
    {"--max-len", "N", "the context length in rows (default 4096)"},
    {"--api-key-file", "FILE", "the API key every request must present"},
    {"--insecure-local", "", "no API key, on a loopback address only"},
    {"--max-queue", "N", "requests waiting at most (default 8)"},
    {"--rate-per-minute", "N", "requests per client per minute (default 120, 0 = off)"},
    {"--max-tokens-cap", "N", "the largest max_tokens served (default 4096)"},
    {"--max-n", "N", "the largest n (default 8)"},
    {"--trusted-proxy", "ADDR", "a proxy whose X-Forwarded-For is trusted (repeatable)"},
    {"--reuse", "0|64|512", "prompt-prefix reuse alignment (default 64; 0 = off)"},
    {"--warm", "", "the idle re-prefill of the last prompt + answer (needs --reuse)"},
    {"--no-warm", "", "no idle warm"},
    {"--warm-delay-ms", "N", "idle time before a warm (default 200)"},
    {"--ping-s", "N", "/v1/messages stream ping interval (default 10, 1..290)"},
    {"--messages-greedy", "", "/v1/messages decodes greedily whatever sampling it asks"},
    {"--repeat-turn", "off|count|end|nudge", "a repeated turn (N5 G532): off (response bodies and token streams "
                                             "are those of a server without the rule, no repeat counter increments, "
                                             "and the repeat metric families stay present at 0), count it, end it (default, "
                                             "N5 G645; /v1/messages: an answer equal to its history's last assistant message "
                                             "becomes an end of turn once N in a row are identical), or nudge (a reminder "
                                             "after N identical tool turns, appended to the prompt's tail)"},
    {"--repeat-turn-after", "N", "the N of --repeat-turn end and nudge (default 2, at least 2; not with off)"},
    {"--repeat-turn-unedited", "hold|remind|end", "--repeat-turn end while no call of an --edit-tools tool has "
                                                  "succeeded in the conversation (N5 G695, G719): hold (default: "
                                                  "an identical answer is served and the next request reminded, a "
                                                  "second text from the second reminder on, until H answers in a "
                                                  "row are identical; the H-th ends the turn), remind (the N-th "
                                                  "identical answer is served, the next request gets one reminder, "
                                                  "the turn ends at N + 1) or end (at N, as after an edit)"},
    {"--repeat-turn-edited", "remind|end", "--repeat-turn end after a successful edit (N5 G731): end (default: at N) "
                                           "or remind (the N-th identical answer is served, the next request "
                                           "gets one reminder, the turn ends at N + 1)"},
    {"--repeat-turn-results", "ignore|same", "what --repeat-turn end counts (N5 G771): ignore (default: identical "
                                             "answers, whatever their results) or same (only those whose tool "
                                             "results are identical too)"},
    {"--edit-evidence", "tool|followup", "what counts as a successful edit (N5 G735): tool (default: a call of an "
                                         "--edit-tools tool whose result is no error) or followup (also a failed "
                                         "call of one followed in a later answer by a successful call of a tool "
                                         "outside --edit-tools and --readonly-tools)"},
    {"--repeat-turn-unedited-limit", "H", "the H of --repeat-turn-unedited hold (default 5; above --repeat-turn-after; "
                                          "only with hold under --repeat-turn end)"},
    {"--tool-result-order", "call|client", "the tool results of one /v1/messages user message (N5 G629): client "
                                           "(default, N5 G700 a: always as sent) or call (in the order of the calls "
                                           "they answer, when every result matches one call of the assistant message "
                                           "before it and no id repeats; else as sent)"},
    {"--edit-tools", "A,B,..", "the tools whose successful call is an edit (default Edit,MultiEdit,NotebookEdit,Write)"},
    {"--stagnation-cycle", "off|on", "when the last k /v1/messages answers (k 2 to 8) make the same calls as the k "
                                     "before them and no edit call succeeded among them (N5 G765): on, the last tool "
                                     "result carries one sentence saying so, once until the next successful edit "
                                     "(needs --stagnation-note on; default off)"},
    {"--stagnation-note", "off|on", "a /v1/messages tool result that repeats an earlier call and its result with no "
                                    "successful edit and no new command between them (N5 G707): on, it carries a "
                                    "note as its last text in the prompt (the client's history is unchanged; "
                                    "default); off, the server without the rule"},
    {"--pre-stop-review", "off|on|call|contract", "a /v1/messages answer the model ends with no tool call after a successful edit "
                                    "(N5 G723): on, it is continued once per conversation with one fixed sentence, "
                                    "written as the model's own text, that sets a check of the change against the "
                                    "request; call (N5 G734), with a shorter sentence and then the format's own "
                                    "tool-call opening, so the model fills in a call; contract (N5 G736), as call, the "
                                    "sentence asking for one input per rule written in the request and the "
                                    "documented behaviour; off (default), the answer ends "
                                    "there"},
    {"--readonly-tools", "A,B,..", "the tools whose calls try nothing new for --stagnation-note (default Glob,Grep,Read)"},
    {"--end-gate", "off|on", "the end gate (G791): on, a /v1/messages answer the model ends after an edit, or one the "
                             "repeat guard would end, is followed by one marked block quoting what the history shows "
                             "(a requirement row, a failing command, the request) and the format's call opening, once "
                             "per trigger per turn; a failing output's name an edit added and no file call used gets a "
                             "fact note; off (default), the server without the gate (needs --pre-stop-review off and "
                             "--repeat-turn end)"},
    {"--end-gate-budget", "N", "blocks per trigger (stop, repeat) per user turn under --end-gate on (default 1, at least 1)"},
    {"--end-gate-out", "N", "bytes of a command output an end-gate block quotes (default 1200, at least 200)"},
    {"--run-tools", "A,B,..", "the tools whose calls are runs for --end-gate (default Bash)"},
    {"--ledger", "off|server", "the turn's requirement list (end-gate stage 1b): server, the server writes it with "
                               "tools/ledger_units.py (run as python3 -I; Pygments needed, checked at startup) and its "
                               "own generation, appended to the request in the rig's form (G802), and its rows feed "
                               "--end-gate; off (default), none"},
    {"--ledger-timeout", "S", "seconds one helper run may take under --ledger server (default 30, 1..3600)"},
    {"--ledger-memo", "N", "lists kept in memory under --ledger server (default 256, at least 1)"},
    {"--ledger-helper", "PATH", "the helper under --ledger server (default the binary's ../tools/ledger_units.py)"},
    {"--dup-calls", "drop|keep|required", "a /v1/messages reply's tool call that is the call right before it again, "
                                          "same tool and same input (N5 G695 a): drop it, the first one is served "
                                          "(default), or keep (the server without the rule); required (N5 G773): as "
                                          "drop, and the same values for the schema's required properties are a copy "
                                          "too, whatever the other properties"},
    {"--truncated-call", "note|raw", "a /v1/messages reply the length limit ends inside a tool call: note (default), "
                                     "the call is not served, complete calls before it are, and the next request "
                                     "tells the model it did not run; raw, the call is served as text (the server "
                                     "without the rule, for reference runs)"},
    {"--truncated-call-notes", "N", "cut replies in a row after which a reply that is cut again serves no call and "
                                    "ends the turn (default 2, at least 1)"},
    {"--truncated-call-dir", "DIR", "keep each cut tool call whole in one file of DIR, created if absent (default: "
                                    "not kept)"},
    {"--reply-repeat", "off|stop", "a reply that repeats itself (N5 G640): stop it as one that reached max_tokens "
                                   "(default), or off (the server without the rule)"},
    {"--reply-repeat-copies", "K", "whole consecutive copies of the reply's last bytes that stop it (default 4, at least 2)"},
    {"--reply-repeat-bytes", "C", "the bytes those copies cover at least (default 256, at least K)"},
    {"--reply-repeat-period", "P", "the longest repeated block looked for, in bytes (default 2048, 1..65536)"},
    {"--thinking", "on|off|request", "the chat template's thinking switch (enable_thinking) for every request: "
                                     "forced on, forced off, or the request's own field (default request); "
                                     "on / off refuse /v1/completions (a raw prompt bypasses the switch)"},
    {"--lookup", "K", "exact prompt-lookup drafts (-K adaptive)"},
    {"--lookup-ngram", "N", "the lookup's n-gram (0 = the longest repeat)"},
    {"--spec-policy", "FILE", "the recorded speculation for this GPU and model"},
    {"--bpts", "", "CBIN is a 7B BPTS artifact"},
    {"--bpts-k", "N", "BPTS drafts per verification (default 3)"},
    {"--bpts-slots", "N", "BPTS sequences (default 1)"},
    {"--bpts-stream-layers", "N", "BPTS layers streamed over PCIe (default 0)"},
    {"--lo-cache-mb", "MB", "the BPTS low-plane cache (default 240)"},
    {"--vram-cap-mib", "N", "the device MiB cap (default VRAM_KILL_MB, else the hardware profile; 0 = not enforced)"},
    {"--vram-reserve-mib", "N", "the runtime reserve under the cap (default 16)"},
    {"--plan", "FILE", "the 7B configuration from tools/serve_plan.py"},
    {"--fake-engine", "TEXT", "no GPU: stream TEXT's tokens then EOS (tests)"},
    {"--fake-delay-ms", "N", "the fake engine's delay per token"},
    {"--fake-prefill-ms", "N", "the fake engine's delay per 512-row prompt piece"},
    {"--fake-vocab", "V", "the fake engine's vocabulary size"},
    {"--fake-reply-ids", "A,B,..;C,..", "the fake engine's replies as token ids, one list per run"},
};

void print_help() {
    std::printf("usage: carthage-server --model-dir DIR (--cbin FILE | --fake-engine TEXT) "
                "(--api-key-file FILE | --insecure-local) [options]\n");
    for (const Option& o : OPTIONS) {
        const std::string use = std::string(o.name) + (*o.arg ? " " : "") + o.arg;
        std::printf("  %-32s  %s\n", use.c_str(), o.help);
    }
}

[[noreturn]] void usage(const char* msg) {
    std::fprintf(stderr, "carthage-server: %s\nsee carthage-server --help (and the header of native/server_main.cpp)\n", msg);
    std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
    carthage::eager_modules();  // N5 G539: before any thread and the first CUDA call
    Config cfg;
    std::string model_dir, cbin, key_file, fake, fake_ids;
    bool insecure = false;
    int fake_delay = 0, fake_prefill = 0, fake_vocab = 151936, reuse = 64, bpts_k = 3, bpts_slots = 1, bpts_stream = 0, lookup_k = 0, lookup_ngram = 0;
    bool bpts = false;
    double lo_cache = 240;  // the 7B engine's certified low-plane cache (MB)
    // X5 admission: the device MiB cap (-1: VRAM_KILL_MB, else this GPU's hardware profile, else refuse to start; 0:
    // explicitly unenforced) and the runtime reserve: 16 = the largest growth
    // after load measured while serving (12 MiB over 8 configurations, results/vram_admission_calib.jsonl) + one 4 MiB
    // allocation granule
    double vram_cap = -1, vram_reserve = 16;
    std::string plan_path, draft_path, spec_policy;
    int draft_k = 0;  // N5 G163: only from --spec-policy
    std::set<std::string> given;  // the options on the command line (a --plan's values may be repeated, not contradicted)
    auto num = [&](int& i, long lo, long hi) -> long {
        if (++i >= argc) usage("missing value");
        char* e = nullptr;
        const long v = std::strtol(argv[i], &e, 10);
        if (!*argv[i] || *e || v < lo || v > hi) usage((std::string(argv[i - 1]) + " out of range").c_str());
        return v;
    };
    auto str = [&](int& i) -> std::string { if (++i >= argc) usage("missing value"); return argv[i]; };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        given.insert(a);
        if (a == "--help") {
            print_help();
            return 0;
        }
        if (std::none_of(std::begin(OPTIONS), std::end(OPTIONS), [&](const Option& o) { return a == o.name; }))
            usage(("unknown option " + a).c_str());
        if (a == "--model-dir") model_dir = str(i);
        else if (a == "--cbin") cbin = str(i);
        else if (a == "--model-id") cfg.model_id = str(i);
        else if (a == "--model-alias") cfg.aliases.push_back(str(i));
        else if (a == "--host") cfg.host = str(i);
        else if (a == "--port") cfg.port = (int)num(i, 1, 65535);
        else if (a == "--max-len") cfg.max_len = (int)num(i, 2, 1 << 20);
        else if (a == "--api-key-file") key_file = str(i);
        else if (a == "--insecure-local") insecure = true;
        else if (a == "--max-queue") cfg.max_queue = (int)num(i, 0, 4096);
        else if (a == "--rate-per-minute") cfg.rate_per_minute = (int)num(i, 0, 1 << 30);
        else if (a == "--max-tokens-cap") cfg.max_tokens_cap = (int)num(i, 1, 1 << 20);
        else if (a == "--max-n") cfg.max_n = (int)num(i, 1, 64);
        else if (a == "--trusted-proxy") cfg.trusted.push_back(str(i));
        else if (a == "--reuse") reuse = (int)num(i, 0, 512);
        else if (a == "--warm") cfg.warm = true;
        else if (a == "--no-warm") cfg.warm = false;
        else if (a == "--warm-delay-ms") cfg.warm_delay_ms = (int)num(i, 0, 60000);
        else if (a == "--ping-s") cfg.ping_s = (int)num(i, 1, 290);
        else if (a == "--messages-greedy") cfg.messages_greedy = true;
        else if (a == "--thinking") {
            const std::string v = str(i);
            if (v != "on" && v != "off" && v != "request") usage(("--thinking " + v + ": must be on, off or request").c_str());
            cfg.thinking = v == "request" ? -1 : v == "on";
        }
        else if (a == "--repeat-turn") {
            const std::string v = str(i);
            if (v == "off") cfg.repeat = Config::Repeat::off;
            else if (v == "count") cfg.repeat = Config::Repeat::count;
            else if (v == "end") cfg.repeat = Config::Repeat::end;
            else if (v == "nudge") cfg.repeat = Config::Repeat::nudge;
            else usage(("--repeat-turn " + v + ": must be off, count, end or nudge").c_str());
        }
        else if (a == "--repeat-turn-after") cfg.repeat_after = (int)num(i, 2, 1 << 20);
        else if (a == "--repeat-turn-unedited") {
            const std::string v = str(i);
            if (v != "hold" && v != "remind" && v != "end")
                usage(("--repeat-turn-unedited " + v + ": must be hold, remind or end").c_str());
            cfg.unedited = v == "hold" ? Config::Unedited::hold : v == "remind" ? Config::Unedited::remind : Config::Unedited::end;
        }
        else if (a == "--repeat-turn-unedited-limit") cfg.repeat_limit = (int)num(i, 3, 1 << 20);
        else if (a == "--repeat-turn-edited") {
            const std::string v = str(i);
            if (v != "remind" && v != "end") usage(("--repeat-turn-edited " + v + ": must be remind or end").c_str());
            cfg.edited_remind = v == "remind";
        }
        else if (a == "--repeat-turn-results") {
            const std::string v = str(i);
            if (v != "ignore" && v != "same") usage(("--repeat-turn-results " + v + ": must be ignore or same").c_str());
            cfg.results_same = v == "same";
        }
        else if (a == "--edit-evidence") {
            const std::string v = str(i);
            if (v != "tool" && v != "followup") usage(("--edit-evidence " + v + ": must be tool or followup").c_str());
            cfg.edit_followup = v == "followup";
        }
        else if (a == "--dup-calls") {
            const std::string v = str(i);
            if (v != "drop" && v != "keep" && v != "required")
                usage(("--dup-calls " + v + ": must be drop, keep or required").c_str());
            cfg.dup_drop = v != "keep";
            cfg.dup_required = v == "required";
        }
        else if (a == "--truncated-call") {
            const std::string v = str(i);
            if (v != "note" && v != "raw") usage(("--truncated-call " + v + ": must be note or raw").c_str());
            cfg.truncated_note = v == "note";
        }
        else if (a == "--truncated-call-notes") cfg.truncated_notes = (int)num(i, 1, 1 << 20);
        else if (a == "--truncated-call-dir") {
            cfg.truncated_dir = str(i);
            struct stat dir_st;
            if (cfg.truncated_dir.empty() || (mkdir(cfg.truncated_dir.c_str(), 0700) != 0 && errno != EEXIST) ||
                stat(cfg.truncated_dir.c_str(), &dir_st) != 0 || !S_ISDIR(dir_st.st_mode) ||
                access(cfg.truncated_dir.c_str(), W_OK | X_OK) != 0)
                usage(("--truncated-call-dir " + cfg.truncated_dir + ": not a directory this server can write in").c_str());
        }
        else if (a == "--tool-result-order") {
            const std::string v = str(i);
            if (v != "call" && v != "client") usage(("--tool-result-order " + v + ": must be call or client").c_str());
            cfg.result_call_order = v == "call";
        }
        else if (a == "--edit-tools" || a == "--readonly-tools" || a == "--run-tools") {
            const std::string v = str(i);
            std::set<std::string>& names = a == "--edit-tools" ? cfg.edit_tools : a == "--run-tools" ? cfg.run_tools : cfg.readonly_tools;
            names.clear();
            for (size_t at = 0; at <= v.size();) {
                const size_t e = std::min(v.find(',', at), v.size());
                if (e == at) usage((a + " " + v + ": at least one name, none empty").c_str());
                names.insert(v.substr(at, e - at));
                at = e + 1;
            }
        }
        else if (a == "--stagnation-cycle") {
            const std::string v = str(i);
            if (v != "off" && v != "on") usage(("--stagnation-cycle " + v + ": must be off or on").c_str());
            cfg.stagnation_cycle = v == "on";
        }
        else if (a == "--stagnation-note") {
            const std::string v = str(i);
            if (v != "off" && v != "on") usage(("--stagnation-note " + v + ": must be off or on").c_str());
            cfg.stagnation_note = v == "on";
        }
        else if (a == "--end-gate") {
            const std::string v = str(i);
            if (v != "off" && v != "on") usage(("--end-gate " + v + ": must be off or on").c_str());
            cfg.end_gate = v == "on";
        }
        else if (a == "--end-gate-budget") cfg.end_gate_budget = (int)num(i, 1, 1 << 20);
        else if (a == "--ledger") {
            const std::string v = str(i);
            if (v != "off" && v != "server") usage(("--ledger " + v + ": must be off or server").c_str());
            cfg.ledger_server = v == "server";
        }
        else if (a == "--ledger-timeout") cfg.ledger_timeout_s = (int)num(i, 1, 3600);
        else if (a == "--ledger-memo") cfg.ledger_memo = (size_t)num(i, 1, 1 << 20);
        else if (a == "--ledger-helper") {
            cfg.ledger_helper = str(i);
            if (cfg.ledger_helper.empty()) usage("--ledger-helper: an empty path");
        }
        else if (a == "--end-gate-out") cfg.end_gate_out = (size_t)num(i, 200, 1 << 20);
        else if (a == "--pre-stop-review") {
            const std::string v = str(i);
            if (v != "off" && v != "on" && v != "call" && v != "contract")
                usage(("--pre-stop-review " + v + ": must be off, on, call or contract").c_str());
            cfg.pre_stop_review = v == "on" ? 1 : v == "call" ? 2 : v == "contract" ? 3 : 0;
        }
        else if (a == "--reply-repeat") {
            const std::string v = str(i);
            if (v != "off" && v != "stop") usage(("--reply-repeat " + v + ": must be off or stop").c_str());
            cfg.reply_repeat = v == "stop";
        }
        else if (a == "--reply-repeat-copies") cfg.rr_copies = (int)num(i, 2, 1 << 20);
        else if (a == "--reply-repeat-bytes") cfg.rr_bytes = (int)num(i, 1, 1 << 30);
        else if (a == "--reply-repeat-period") cfg.rr_period = (int)num(i, 1, 65536);
        else if (a == "--lookup") lookup_k = (int)num(i, -16, 16);
        else if (a == "--lookup-ngram") lookup_ngram = (int)num(i, 0, 8);
        else if (a == "--spec-policy") spec_policy = str(i);
        else if (a == "--bpts") bpts = true;
        else if (a == "--bpts-k") bpts_k = (int)num(i, 0, 15);
        else if (a == "--bpts-slots") bpts_slots = (int)num(i, 1, 16);
        else if (a == "--bpts-stream-layers") bpts_stream = (int)num(i, 0, 28);
        else if (a == "--lo-cache-mb") lo_cache = (double)num(i, 0, 4096);
        else if (a == "--vram-cap-mib") vram_cap = (double)num(i, 0, 1 << 20);
        else if (a == "--vram-reserve-mib") vram_reserve = (double)num(i, 0, 1 << 20);
        else if (a == "--plan") plan_path = str(i);
        else if (a == "--fake-engine") fake = str(i);
        else if (a == "--fake-delay-ms") fake_delay = (int)num(i, 0, 10000);
        else if (a == "--fake-prefill-ms") fake_prefill = (int)num(i, 0, 60000);
        else if (a == "--fake-vocab") fake_vocab = (int)num(i, 1, 1 << 24);
        else if (a == "--fake-reply-ids") fake_ids = str(i);
        else usage(("internal: " + a + " is listed in OPTIONS but not parsed").c_str());
    }
    if (model_dir.empty() || (cbin.empty() && fake.empty())) usage("--model-dir and --cbin (or --fake-engine) are required");
    if (given.count("--plan") && plan_path.empty()) usage("--plan: an empty path");
    if (reuse != 0 && reuse != 64 && reuse != 512) usage("--reuse must be 0, 64 or 512");
    if (given.count("--warm") && cfg.warm && !reuse) usage("--warm needs --reuse 64 or 512");
    if (cfg.stagnation_cycle && !cfg.stagnation_note) usage("--stagnation-cycle on needs --stagnation-note on");
    // G791: the gate's C1 is the pre-stop machinery's, and its C2 is the guard's end: one owner each
    if (cfg.end_gate && cfg.pre_stop_review) usage("--end-gate on needs --pre-stop-review off (C1 uses its continuation)");
    if (cfg.end_gate && cfg.repeat != Config::Repeat::end) usage("--end-gate on needs --repeat-turn end (C2 is its end)");
    for (const char* f : {"--end-gate-budget", "--end-gate-out", "--run-tools"})  // never a silently ignored flag
        if (given.count(f) && !cfg.end_gate) usage((std::string(f) + " is for --end-gate on").c_str());
    for (const char* f : {"--ledger-timeout", "--ledger-memo", "--ledger-helper"})
        if (given.count(f) && !cfg.ledger_server) usage((std::string(f) + " is for --ledger server").c_str());
    if (cfg.ledger_server) {  // stage 1b: the helper must run and split a file, or the server does not start
        if (cfg.ledger_helper.empty()) {
            char exe[4096];
            const ssize_t len = readlink("/proc/self/exe", exe, sizeof exe - 1);
            if (len <= 0) usage("--ledger server: the binary's path is unknown; pass --ledger-helper");
            exe[len] = 0;
            const std::string dir(exe);
            cfg.ledger_helper = dir.substr(0, dir.rfind('/')) + "/../tools/ledger_units.py";
        }
        std::string why, err;
        run_helper(cfg.ledger_helper, "--check", "", cfg.ledger_timeout_s, &why, &err);
        if (!why.empty()) {
            while (!err.empty() && (err.back() == '\n' || err.back() == '\r')) err.pop_back();
            usage(("--ledger server: `python3 -I " + cfg.ledger_helper + " --check` failed (" + why + ")" +
                   (err.empty() ? std::string(": is python3 on the PATH?") : ": " + err) +
                   " (the helper needs Pygments importable by python3 -I: the system package python3-pygments)").c_str());
        }
    }
    if (!reuse) cfg.warm = false;  // the default warm follows the default reuse; --reuse 0 turns both off
    if (given.count("--spec-policy") && (spec_policy.empty() || given.count("--lookup") || given.count("--lookup-ngram")))
        usage("--spec-policy FILE chooses the lookup and the draft itself: drop --lookup / --lookup-ngram");
    if (given.count("--spec-policy") && (bpts || !fake.empty()))
        usage("--spec-policy is for the dense engine (not --bpts or --fake-engine)");
    if ((given.count("--lookup") || given.count("--lookup-ngram")) && bpts)  // N5 E58: was silently ignored
        usage("--lookup is for the dense engine (the 7B speculates with its own planes: --bpts-k)");
    if (given.count("--repeat-turn-after") && cfg.repeat == Config::Repeat::off)  // never a silently ignored flag
        usage("--repeat-turn-after is not for --repeat-turn off");
    // N5 G719: the cap belongs to hold under --repeat-turn end, and must leave room for one reminder (H > N)
    const bool holds = cfg.repeat == Config::Repeat::end && cfg.unedited == Config::Unedited::hold;
    if (given.count("--repeat-turn-unedited-limit") && !holds)
        usage("--repeat-turn-unedited-limit is for --repeat-turn-unedited hold under --repeat-turn end");
    if (holds && cfg.repeat_limit <= cfg.repeat_after)
        usage(("--repeat-turn-unedited-limit " + std::to_string(cfg.repeat_limit) + " must exceed --repeat-turn-after " +
               std::to_string(cfg.repeat_after) + " (hold serves the identical answers N to H - 1)").c_str());
    // Codex code review 1: the H-th identical answer needs a history of 2 * H - 1 messages, so a cap the message bound
    // refuses first would never be reached; and an explicit hold outside --repeat-turn end would be silently ignored
    if (holds && 2 * (size_t)cfg.repeat_limit - 1 > cfg.max_messages)
        usage(("--repeat-turn-unedited-limit " + std::to_string(cfg.repeat_limit) + " cannot be reached: its history of " +
               std::to_string(2 * (size_t)cfg.repeat_limit - 1) + " messages exceeds the bound of " +
               std::to_string(cfg.max_messages)).c_str());
    if (cfg.edited_remind && cfg.repeat != Config::Repeat::end)
        usage("--repeat-turn-edited remind is for --repeat-turn end");
    if (cfg.results_same && cfg.repeat != Config::Repeat::end)
        usage("--repeat-turn-results same is for --repeat-turn end");
    if (given.count("--repeat-turn-unedited") && cfg.unedited == Config::Unedited::hold && cfg.repeat != Config::Repeat::end)
        usage("--repeat-turn-unedited hold is for --repeat-turn end");
    for (const char* f : {"--reply-repeat-copies", "--reply-repeat-bytes", "--reply-repeat-period"})
        if (given.count(f) && !cfg.reply_repeat) usage((std::string(f) + " is not for --reply-repeat off").c_str());
    if (cfg.rr_bytes < cfg.rr_copies) usage("--reply-repeat-bytes: at least --reply-repeat-copies (one byte per copy)");
    if (!key_file.empty() && insecure) usage("--api-key-file and --insecure-local exclude each other");
    if (key_file.empty() && !insecure) usage("an API key is required: --api-key-file FILE (or --insecure-local on a loopback address)");
    std::string bind_host = cfg.host;
    try {
        if (insecure) {
            bind_host = loopback_address(cfg.host);
            if (bind_host.empty()) usage(("--insecure-local refuses to bind " + cfg.host + ": not a loopback address").c_str());
        } else {
            cfg.api_key = read_key(key_file);
        }
    } catch (const std::exception& e) {
        usage(e.what());
    }
    if (cfg.model_id.empty()) {
        std::string d = model_dir;
        while (d.size() > 1 && d.back() == '/') d.pop_back();
        cfg.model_id = d.substr(d.rfind('/') == std::string::npos ? 0 : d.rfind('/') + 1);
    }
    // generation_config.json: stop ids and sampling defaults (tools/serve.py model_settings)
    try {
        std::ifstream gf(model_dir + "/generation_config.json");
        if (gf) {
            std::stringstream ss;
            ss << gf.rdbuf();
            const cj::Value g = cj::parse(ss.str());
            if (g.has("eos_token_id")) {
                const cj::Value& e = g["eos_token_id"];
                if (e.kind == cj::Value::Num) cfg.stop_ids.push_back(e.i32());
                for (const auto& x : e.arr) cfg.stop_ids.push_back(x.i32());
            }
            if (g.has("do_sample") && g["do_sample"].kind == cj::Value::Bool && !g["do_sample"].b) cfg.defaults["temperature"] = 0.0;
            else
                for (const char* k : {"temperature", "top_p", "top_k", "min_p", "repetition_penalty"})
                    if (g.has(k) && g[k].kind == cj::Value::Num) cfg.defaults[k] = g[k].num;
        }
    } catch (const std::exception& e) {
        usage((std::string("generation_config.json: ") + e.what()).c_str());
    }
    if (cfg.stop_ids.empty()) usage("no eos_token_id in generation_config.json");

    // X5 serve plan (tools/serve_plan.py --preset / --max-len): the 7B configuration comes from the plan file; a flag
    // may repeat a planned value, never contradict it. A plan made for another model header, GPU or cap is stale and
    // refused, as is one the live device no longer fits (before load) or whose predicted engine allocation the
    // measured one exceeds by more than its margin (after load: the VRAM model no longer mirrors this build).
    Startup su;
    su.thinking = cfg.thinking < 0 ? "request" : cfg.thinking ? "on" : "off";  // N5 G621 c
    if (cfg.reply_repeat)
        su.reply_repeat = "stop:" + std::to_string(cfg.rr_copies) + ":" + std::to_string(cfg.rr_bytes) + ":" +
                          std::to_string(cfg.rr_period);
    su.unedited = cfg.unedited == Config::Unedited::hold ? "hold:" + std::to_string(cfg.repeat_limit)
                : cfg.unedited == Config::Unedited::remind ? "remind" : "end";
    su.repeat_edited = cfg.edited_remind ? "remind" : "end";
    su.repeat_results = cfg.results_same ? "same" : "ignore";
    su.edit_evidence = cfg.edit_followup ? "followup" : "tool";
    su.dup_calls = !cfg.dup_drop ? "keep" : cfg.dup_required ? "required" : "drop";
    if (cfg.truncated_note) su.truncated = "note:" + std::to_string(cfg.truncated_notes);
    su.result_order = cfg.result_call_order ? "call" : "client";
    for (const std::string& t : cfg.edit_tools) su.edit_tools += (su.edit_tools.empty() ? "" : ",") + t;
    su.stagnation = cfg.stagnation_note ? (cfg.stagnation_cycle ? "on+cycle" : "on") : "off";
    su.pre_stop = cfg.pre_stop_review == 3 ? "contract" : cfg.pre_stop_review == 2 ? "call" : cfg.pre_stop_review ? "on" : "off";
    for (const std::string& t : cfg.readonly_tools) su.readonly_tools += (su.readonly_tools.empty() ? "" : ",") + t;
    if (cfg.ledger_server)  // stage 1b: server:timeout:memo
        su.ledger = "server:" + std::to_string(cfg.ledger_timeout_s) + ":" + std::to_string(cfg.ledger_memo);
    if (cfg.end_gate) {  // G791: on:budget:out_max:run tools
        su.end_gate = "on:" + std::to_string(cfg.end_gate_budget) + ":" + std::to_string(cfg.end_gate_out) + ":";
        for (const std::string& t : cfg.run_tools) su.end_gate += (su.end_gate.back() == ':' ? "" : ",") + t;
    }
    su.repeat = cfg.repeat == Config::Repeat::nudge || given.count("--repeat-turn-after")
                    ? repeat_name(cfg.repeat) + (":" + std::to_string(cfg.repeat_after)) : repeat_name(cfg.repeat);
    // N5 G117: the 7B's draft tau is the measured 0.4 (TAU30 x1.048, exact: it only shortens drafts; docs/HWTUNE.md),
    // the value every 7B test runs; the engine's own default is 0 (off). An explicit CARTHAGE_DRAFT_TAU is kept. Set
    // before any refusal can print the summary (Codex c3 #6).
    if (bpts) {
        setenv("CARTHAGE_DRAFT_TAU", "0.4", 0);
        su.tau = std::atof(std::getenv("CARTHAGE_DRAFT_TAU"));
    }
    su.reserve = vram_reserve;
    std::string plan_gpu, want_hash, model_fd_path;
    double plan_cap = -1, plan_reserve = -1;
    bool plan_prebuild = false;  // the plan counted the draft graphs CARTHAGE_PREBUILD_GRAPHS=1 builds at load
    long long want_bytes = -1;
    auto fmt = [](double x) { char b[32]; std::snprintf(b, sizeof b, "%g", x); return std::string(b); };
    if (!plan_path.empty()) {
        su.plan = plan_path;
        if (!bpts || !fake.empty()) su.refuse("--plan is for the 7B BPTS engine (--bpts)");
        try {
            std::ifstream in(plan_path);
            if (!in) throw std::runtime_error("cannot read the file");
            std::stringstream text;
            text << in.rdbuf();
            const cj::Value v = cj::parse(text.str());
            if (!v.has("format") || v["format"].kind != cj::Value::Str || v["format"].str != "carthage-serve-plan/1")
                throw std::runtime_error("not a carthage-serve-plan/1 file");
            const cj::Value &c = v["config"], &m = v["memory"], &md = v["model"];
            if (v.has("preset") && v["preset"].kind == cj::Value::Str) su.preset = v["preset"].str;
            plan_gpu = v["gpu_uuid"].s();
            plan_cap = v["cap_mib"].d();
            su.slots = c["slots"].i32();
            su.max_len = c["max_len"].i32();
            su.lo = c["lo_cache_mb"].d();
            su.stream = c["stream_layers"].i32();
            su.piece = c["batch_piece"].i32();
            // optional (plans written before it existed: false); a non-bool is malformed
            if (c.has("prebuild_graphs")) plan_prebuild = c["prebuild_graphs"].tf();
            su.pred_engine = m["pred_engine_mib"].d();
            su.margin = m["margin_mib"].d();
            plan_reserve = m["reserve_mib"].d();
            want_bytes = md["bytes"].i();
            want_hash = md["header_fnv1a64"].s();
            if (su.slots < 1 || su.slots > 16 || su.max_len < 2 || su.max_len > (1 << 20) || !(su.lo >= 0 && su.lo <= 4096) ||
                su.stream < 0 || su.stream > 28 || (su.piece != 0 && (su.piece < 17 || su.piece > 4096)) ||
                !(std::isfinite(plan_cap) && plan_cap > 0) || !(std::isfinite(su.pred_engine) && su.pred_engine > 0) ||
                !(std::isfinite(su.margin) && su.margin >= 0) || !(std::isfinite(plan_reserve) && plan_reserve >= 0))
                throw std::runtime_error("a value out of range");
        } catch (const std::exception& e) {
            su.refuse("plan " + plan_path + ": " + e.what());
        }
        auto agree = [&](const char* flag, double have, double want) {
            if (given.count(flag) && have != want)
                su.refuse(std::string(flag) + " " + fmt(have) + " contradicts the plan's " + fmt(want) + " (drop the flag or re-plan)");
        };
        agree("--bpts-slots", bpts_slots, su.slots);
        agree("--max-len", cfg.max_len, su.max_len);
        agree("--lo-cache-mb", lo_cache, su.lo);
        agree("--bpts-stream-layers", bpts_stream, su.stream);
        agree("--vram-reserve-mib", vram_reserve, plan_reserve);  // the plan's rule counted this reserve
        bpts_slots = su.slots;
        cfg.max_len = su.max_len;
        lo_cache = su.lo;
        bpts_stream = su.stream;
        su.reserve = vram_reserve = plan_reserve;
        if (const char* ev = std::getenv("CARTHAGE_BATCH_PIECE")) {
            char* e = nullptr;
            const long x = std::strtol(ev, &e, 10);
            if (!*ev || *e || x != su.piece)
                su.refuse(std::string("CARTHAGE_BATCH_PIECE=") + ev + " contradicts the plan's batch_piece " + std::to_string(su.piece));
        } else if (su.piece) {
            setenv("CARTHAGE_BATCH_PIECE", std::to_string(su.piece).c_str(), 1);
        }
        // the plan's prediction counts the graphs built at load only if it says so: a contradicting environment is
        // refused here, not after a load whose allocation the post-load check would call stale (the engine's own
        // reading of the variable: on when it starts with '1', native/capi_bpts.cpp)
        if (const char* ev = std::getenv("CARTHAGE_PREBUILD_GRAPHS")) {
            if ((ev[0] == '1') != plan_prebuild)
                su.refuse(std::string("CARTHAGE_PREBUILD_GRAPHS=") + ev + " contradicts the plan's prebuild_graphs " +
                          (plan_prebuild ? "true" : "false") + " (re-plan with or without --prebuild-graphs)");
        } else if (plan_prebuild) {
            setenv("CARTHAGE_PREBUILD_GRAPHS", "1", 1);
        }
        // the engine loads the file hashed here, not whatever the path names later: one open file, passed on as
        // /proc/self/fd/N (a rename / swap of the path during startup - and back - cannot change what is loaded).
        // Not covered: an in-place write to the model file (whoever may write it may also serve another model).
        const int mfd = open(cbin.c_str(), O_RDONLY | O_CLOEXEC);
        if (mfd < 0) su.refuse(cbin + ": cannot open (" + std::strerror(errno) + ")");
        model_fd_path = "/proc/self/fd/" + std::to_string(mfd);
        long long bytes = -1;
        const std::string have_hash = header_fnv(model_fd_path, &bytes);
        if (have_hash.empty()) su.refuse(cbin + ": not a readable .cbin");
        if (have_hash != want_hash || bytes != want_bytes)
            su.refuse("stale plan: " + cbin + " (header " + have_hash + ", " + std::to_string(bytes) + " B) is not the planned "
                      "model (header " + want_hash + ", " + std::to_string(want_bytes) + " B): re-plan");
    }

    if (!spec_policy.empty()) {  // N5 G163 (dense only: refused with --bpts / --fake-engine above)
        if (model_fd_path.empty()) {  // the policy matches the file the engine loads: one open file, as for a plan
            const int mfd = open(cbin.c_str(), O_RDONLY | O_CLOEXEC);
            if (mfd < 0) su.refuse(cbin + ": cannot open (" + std::strerror(errno) + ")");
            model_fd_path = "/proc/self/fd/" + std::to_string(mfd);
        }
        try {
            const SpecPolicy sp = spec_policy_for(spec_policy, cbin, model_fd_path);
            lookup_k = sp.lookup_k;
            lookup_ngram = sp.lookup_ngram;
            draft_path = sp.draft;
            draft_k = sp.draft_k;
            su.spec = sp.source;
            su.draft = sp.draft_file;
        } catch (const std::exception& e) {
            su.refuse("spec policy " + spec_policy + ": " + e.what());
        }
    } else if (lookup_k) {
        su.spec = "the command line";
    }
    su.lookup_k = lookup_k;
    su.lookup_ngram = lookup_ngram;
    su.draft_k = draft_k;

    auto srv = std::make_shared<Server>();  // connection threads share it: none outlives the state it uses
    if (cfg.warm) srv->metrics.warm_run = 0;
    srv->metrics.end_gate_on = cfg.end_gate;  // G791: its families are written only under on
    srv->metrics.ledger_on = cfg.ledger_server;  // stage 1b: likewise
    srv->cfg = cfg;
    char err[1024];
    const std::string tj = model_dir + "/tokenizer.json", tc = model_dir + "/tokenizer_config.json";
    struct stat st;
    su.stage = "tokenizer";
    srv->tok.h = ctok_open(tj.c_str(), stat(tc.c_str(), &st) == 0 ? tc.c_str() : nullptr, err, 1024);
    // startup failures after this point are reported in the summary (a GPU engine) or as a usage error (the fake one)
    auto fail = [&](const std::string& why) {
        if (fake.empty()) su.refuse(why);
        usage(why.c_str());
    };
    if (!srv->tok.h) fail(std::string("tokenizer: ") + err);
    srv->tok.vocab = ctok_vocab(srv->tok.h);
    srv->tok.chat = ctok_has_chat_template(srv->tok.h) != 0;
    {
        std::string src(ctok_chat_source(srv->tok.h, nullptr, 0) + 1, '\0');
        src.resize(ctok_chat_source(srv->tok.h, src.data(), (int)src.size()));
        srv->tok.fmt = am::format_of(src);
        // N5 G621 c: a forced switch needs the template's own (enable_thinking); off also holds on a template with no
        // thinking block at all. Anything else would be a silent no-op: refused by name.
        if (cfg.thinking >= 0 && !srv->tok.fmt.enable_kwarg && (cfg.thinking == 1 || srv->tok.fmt.thinking()))
            fail(std::string("--thinking ") + (cfg.thinking ? "on" : "off") +
                 ": this chat template has no enable_thinking switch to set");
        if (src.find("strftime_now") != std::string::npos)  // N5 G419: the prompt then holds the date
            std::fprintf(stderr, "carthage-server: the chat template writes the date (strftime_now): %s\n",
                         std::getenv("CARTHAGE_TEMPLATE_DATE") ? "pinned by CARTHAGE_TEMPLATE_DATE"
                                                              : "the local date: a prompt changes at midnight");
    }
    // X5 VRAM admission, before load: the cap (--vram-cap-mib > VRAM_KILL_MB > this GPU's hardware profile > refuse
    // to start; 0 = explicitly unenforced), the plan's GPU and cap, and the device memory in use now (the CUDA context
    // included) + the plan's predicted engine allocation + reserve + margin against the cap
    if (fake.empty()) {
        su.stage = "cap";
        su.gpu = device_uuid();
        su.max_len = cfg.max_len;
        su.slots = bpts ? bpts_slots : 1;
        if (bpts) {
            su.lo = lo_cache;
            su.stream = bpts_stream;
            const char* ev = std::getenv("CARTHAGE_BATCH_PIECE");
            su.piece = ev ? (int)std::strtol(ev, nullptr, 10) : 0;
        }
        std::string cap_src = "--vram-cap-mib";
        if (vram_cap < 0) {
            if (const char* kv = std::getenv("VRAM_KILL_MB")) {
                char* e = nullptr;
                vram_cap = std::strtod(kv, &e);
                cap_src = "VRAM_KILL_MB";
                if (!*kv || *e || !(std::isfinite(vram_cap) && vram_cap > 0))
                    su.refuse("VRAM_KILL_MB must be a positive number of MiB");
            } else {
                vram_cap = profile_vram_cap(&cap_src);
            }
        }
        if (vram_cap < 0)
            su.refuse("VRAM admission: no cap for this GPU (no --vram-cap-mib, VRAM_KILL_MB or tools/hardware_profiles "
                      "entry with its UUID): pass --vram-cap-mib N, or --vram-cap-mib 0 to serve without one");
        su.cap = vram_cap;
        su.cap_src = vram_cap > 0 ? cap_src : "--vram-cap-mib 0: admission not enforced";
        if (!plan_path.empty()) {
            if (vram_cap == 0) su.refuse("--plan needs an enforced cap (--vram-cap-mib 0 contradicts it)");
            if (su.gpu != plan_gpu) su.refuse("stale plan: made for GPU " + plan_gpu + ", this device is " + su.gpu + ": re-plan");
            if (vram_cap != plan_cap)  // both MiB = bytes / 2^20 or the same decimal: exact
                su.refuse("stale plan: made for a " + fmt(plan_cap) + " MiB cap, this server's cap is " + fmt(vram_cap) +
                          " MiB (" + cap_src + "): re-plan");
        }
        su.stage = "pre-load";
        size_t vfree = 0, vtotal = 0;
        if (cudaMemGetInfo(&vfree, &vtotal) != cudaSuccess) su.refuse("VRAM admission: cudaMemGetInfo failed");
        su.before = (double)(vtotal - vfree) / (1 << 20);
        if (!plan_path.empty() && su.before + su.pred_engine + vram_reserve + su.margin > vram_cap)
            su.refuse("the plan no longer fits the live device: " + fmt(std::round(su.before)) + " MiB in use before load + " +
                      fmt(su.pred_engine) + " predicted + " + fmt(vram_reserve) + " reserve + " + fmt(su.margin) +
                      " margin > the " + fmt(vram_cap) + " MiB cap (free device memory, or re-plan)");
    }
    if (const char* d = std::getenv("CARTHAGE_TEST_LOAD_DELAY_MS")) {  // TEST ONLY: a window before the load (the
        std::fprintf(stderr, "carthage-server: TEST load delay %s ms\n", d);  // model-file swap test)
        std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(d)));
    }
    su.stage = "load";  // an engine that fails to load is refused with the summary too
    // Load on a short-lived thread: an OpenMP team belongs to the thread that first runs a parallel region, and under
    // OMP_WAIT_POLICY=ACTIVE an idle team spins. Loaded here on the main thread, the 7B's team spun on 9 cores while the
    // engine thread's own team ran the CPU residual (~3x slower served decode, X5 2026-11-01); this thread's team is
    // released when it exits, before the engine thread starts.
    bool recurrent = false;  // N35 stage 6 P3: the model has recurrent state (reuse on the snapshot grid, no warm)
    std::thread([&] {
        if (!fake.empty()) {
            auto f = std::make_unique<Fake>();
            f->reply = srv->tok.encode(fake, false);
            for (size_t at = 0; !fake_ids.empty() && at <= fake_ids.size();) {  // "A,B;C": one reply per ';' list
                const size_t end = std::min(fake_ids.find(';', at), fake_ids.size());
                std::vector<int32_t> r;
                std::istringstream in(fake_ids.substr(at, end - at));
                for (std::string t; std::getline(in, t, ',');) {
                    char* e = nullptr;
                    const long v = std::strtol(t.c_str(), &e, 10);
                    if (t.empty() || *e || v < 0 || v >= fake_vocab) usage("--fake-reply-ids: token ids A,B,..;C,..");
                    r.push_back((int32_t)v);
                }
                f->replies.push_back(std::move(r));
                at = end + 1;
            }
            f->delay_ms = fake_delay;
            f->prefill_ms = fake_prefill;
            f->vocab = fake_vocab;
            f->max_len = cfg.max_len;
            f->align = f->reuse_align = reuse;
            if (reuse) srv->metrics.reused = 0;
            srv->eng = std::move(f);
        } else if (bpts) {  // X5 Track L: --reuse turns on the 7B rule (whole 256-row prefill chunks), whatever its value
            auto b = std::make_unique<Bpts>();
            const std::string& load = model_fd_path.empty() ? cbin : model_fd_path;
            b->e = cbpts_create_slots(load.c_str(), cfg.max_len, lo_cache, bpts_slots, bpts_stream, err, 1024);
            if (!b->e) su.refuse(std::string("engine: ") + err);
            b->K = bpts_k;
            b->vocab = cbpts_vocab(b->e);
            // --reuse 64: class-preserving reuse (X5 CR1, tests/test_bpts_reuse_cr1.py: bit-exact to fresh at every
            // tested reuse point); any other non-zero value: whole 256-row chunks
            if (cbpts_set_reuse(b->e, reuse == 64 ? 2 : reuse ? 1 : 0) != 0) fail("engine: set_reuse failed");
            // X5: the draft graphs built while serving (~4 MiB each, up to 2 per slot) only use what the cap leaves
            if (vram_cap > 0 && cbpts_set_graph_limit(b->e, vram_cap) != 0) fail("engine: set_graph_limit failed");
            if (reuse) srv->metrics.reused = 0;
            b->max_len = cfg.max_len;
            b->concurrent = bpts_slots;
            srv->eng = std::move(b);
        } else {
            auto n = std::make_unique<Native>();
            const std::string& load = model_fd_path.empty() ? cbin : model_fd_path;  // G163: the file the policy matched
            n->e = cdense_create(load.c_str(), cfg.max_len, err, 1024);
            if (!n->e) su.refuse(std::string("engine: ") + err);
            n->vocab = cdense_vocab(n->e);
            // N35 stage 6 P3 (N5 G585, G602): a family with recurrent state reuses its prefix on the snapshot grid
            // (native/capi_dense.cpp prepare_recurrent), whatever the nonzero --reuse, default or explicit: asked
            // before the 64-row validation, which is the other families' row-class rule. The idle warm rolls back
            // decoded rows and is not built for it: an explicit --warm is refused by name, the default warm is off
            // with one stderr line.
            recurrent = cdense_recurrent(n->e) == 1;
            if (recurrent && given.count("--warm") && cfg.warm)
                fail("engine: --warm: the idle warm is off for a family with recurrent state (Gated DeltaNet): prefix "
                     "reuse restores grid snapshots instead; drop --warm");
            if (recurrent && cfg.warm) {
                std::fprintf(stderr, "carthage-server: --warm defaults to off for this model: a family with recurrent "
                             "state (Gated DeltaNet) reuses its prefix through grid snapshots, no idle warm\n");
                cfg.warm = srv->cfg.warm = false;
                srv->metrics.warm_run = -1;
            }
            if (!recurrent && reuse == 64 && !reuse64_validated(argv[0])) reuse = 512;
            if (cdense_set_reuse(n->e, reuse, 0) != 0) fail("engine: set_reuse failed");
            n->reuse_align = cdense_reuse_grid(n->e);  // R on a recurrent family: the warm's skip rule uses the grid
            if (reuse) srv->metrics.reused = 0;
            if (lookup_k && cdense_set_lookup(n->e, lookup_k, lookup_ngram, err, 1024) != 0)
                fail(std::string("engine: --lookup: ") + err);
            if (draft_k && cdense_set_draft(n->e, draft_path.c_str(), draft_k, err, 1024) != 0)  // inside the load
                fail(std::string("engine: the policy's draft: ") + err);  // thread: the post-load admission counts the draft
            // N5 G360: a MoE model's expert cache takes what the cap leaves after every other allocation of the load (the
            // draft included) and
            // the reserve (0 blocks on a dense model); without an enforced cap, or under a plan (its prediction has no
            // cache), it stays empty: every expert on the CPU
            if (vram_cap > 0 && plan_path.empty() &&
                cdense_expert_fit(n->e, vram_cap - vram_reserve, &su.expert_blocks, err, 1024) != 0)
                su.refuse(std::string("engine: the expert cache: ") + err);
            if (long long kv[6]; su.expert_blocks > 0 && cdense_kv_state(n->e, kv) == 0 && kv[0]) su.kv_cap = kv[1];
            n->max_len = cfg.max_len;
            srv->eng = std::move(n);
        }
    }).join();
    // N5 G271 / G337 / G341: the effective reuse rule (the 7B: CR1 or whole 256-row chunks; the dense and fake engines:
    // the alignment, 64 only with its validation record) and whether the idle warm runs (a batching handle has none)
    su.reuse = !reuse ? "off" : bpts ? (reuse == 64 ? "cr1" : "chunk256")
               : recurrent ? "snapshot" + std::to_string(srv->eng->reuse_align) : "align" + std::to_string(reuse);
    su.warm_ms = cfg.warm && srv->eng->concurrent <= 1 ? cfg.warm_delay_ms : -1;
    // N35 stage 6 P5: a recurrent family's rule also names its grid R, the snapshot store's capacity in bytes (D2's
    // cap, derived from the host's memory at load) and the disk prefix (P6: off)
    std::string grid;
    long long rs[Backend::REUSE_STATS];
    if (recurrent && reuse && srv->eng->reuse_stats(rs)) {
        srv->metrics.snap_on = true;
        std::copy(rs, rs + Backend::REUSE_STATS, srv->metrics.snap);
        grid = ", \"grid\": " + std::to_string(rs[14]) + ", \"store_cap_bytes\": " + std::to_string(rs[9]) +
               ", \"disk_prefix\": false";
    }
    std::fprintf(stderr, "carthage-server: reuse {\"reuse\": \"%s\", \"warm\": %s, \"warm_delay_ms\": %s%s}\n",
                 su.reuse.c_str(), su.warm_ms < 0 ? "false" : "true",
                 su.warm_ms < 0 ? "null" : std::to_string(su.warm_ms).c_str(), grid.c_str());

    // X5 VRAM admission, after load: every engine allocates its buffers at load (KV for slots x max_len, low-plane
    // cache, PCIe ring, workspaces), so the device memory in use now plus a reserve for what appears only while serving
    // (lazily instantiated CUDA graphs per batch size, measured) must fit the cap - else the server refuses to start.
    // The cap is the whole device's budget (the display included), as every benchmark measures it.
    if (fake.empty()) {
        su.stage = "post-load";
        size_t vfree = 0, vtotal = 0;
        if (cudaMemGetInfo(&vfree, &vtotal) != cudaSuccess) su.refuse("VRAM admission: cudaMemGetInfo failed");
        su.after = (double)(vtotal - vfree) / (1 << 20);
        if (vram_cap > 0 && su.after + vram_reserve > vram_cap)
            su.refuse("VRAM admission refused: " + fmt(std::round(su.after)) + " MiB in use after load + " + fmt(vram_reserve) +
                      " MiB reserve > the " + fmt(vram_cap) + " MiB cap (KV = slots x max_len x the model's bytes per "
                      "position; lower --bpts-slots, --max-len or --lo-cache-mb / --bpts-stream-layers, or raise the cap)");
        long long bytes = -1;
        if (!plan_path.empty() && (header_fnv(model_fd_path, &bytes) != want_hash || bytes != want_bytes))
            su.refuse("stale plan: " + cbin + " was rewritten in place while the engine loaded (re-plan)");
        if (!plan_path.empty() && su.after - su.before > su.pred_engine + su.margin)
            su.refuse("stale plan: the engine allocated " + fmt(std::round(su.after - su.before)) + " MiB at load, the plan "
                      "predicted " + fmt(su.pred_engine) + " + " + fmt(su.margin) + " margin (the VRAM model no longer mirrors "
                      "this build: re-plan, or update tools/vram_model_bpts.py)");
        su.print("serving", "");
    }

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, [](int) { g_stop = true; });
    signal(SIGTERM, [](int) { g_stop = true; });
    const bool v6 = bind_host.find(':') != std::string::npos;
    const int ls = socket(v6 ? AF_INET6 : AF_INET, SOCK_STREAM, 0);
    if (ls < 0) usage((std::string("socket: ") + std::strerror(errno)).c_str());
    const int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_storage addr{};
    socklen_t alen;
    if (v6) {
        auto* a6 = (sockaddr_in6*)&addr;
        a6->sin6_family = AF_INET6;
        a6->sin6_port = htons((uint16_t)cfg.port);
        if (inet_pton(AF_INET6, bind_host.c_str(), &a6->sin6_addr) != 1) usage("bad bind address");
        alen = sizeof *a6;
    } else {
        auto* a4 = (sockaddr_in*)&addr;
        a4->sin_family = AF_INET;
        a4->sin_port = htons((uint16_t)cfg.port);
        if (inet_pton(AF_INET, bind_host.c_str(), &a4->sin_addr) != 1) usage("bad bind address (a numeric address, or --insecure-local with a loopback name)");
        alen = sizeof *a4;
    }
    if (bind(ls, (sockaddr*)&addr, alen) != 0 || listen(ls, 128) != 0) usage((std::string("bind: ") + std::strerror(errno)).c_str());
    std::fprintf(stderr, "carthage-server: serving %s on %s:%d (%s)\n", cfg.model_id.c_str(), bind_host.c_str(), cfg.port,
                 fake.empty() ? "native engine" : "fake engine");
    std::thread engine([srv] { srv->engine_loop(); });
    while (!g_stop) {
        pollfd p{ls, POLLIN, 0};
        if (poll(&p, 1, 200) <= 0) continue;
        sockaddr_storage peer{};
        socklen_t plen = sizeof peer;
        const int fd = accept(ls, (sockaddr*)&peer, &plen);
        if (fd < 0) continue;
        char pbuf[INET6_ADDRSTRLEN] = {0};
        if (peer.ss_family == AF_INET) inet_ntop(AF_INET, &((sockaddr_in*)&peer)->sin_addr, pbuf, sizeof pbuf);
        else inet_ntop(AF_INET6, &((sockaddr_in6*)&peer)->sin6_addr, pbuf, sizeof pbuf);
        timeval tv{30, 0};
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        if (srv->connections >= 64) {
            respond_err(fd, Err{503, "too many connections", "server_error", "", "", {{"Retry-After", "1"}}});
            close(fd);
            continue;
        }
        ++srv->connections;
        try {
            std::thread([srv, fd, peer_s = std::string(pbuf)] {
                handle(*srv, fd, peer_s);
                shutdown(fd, SHUT_WR);
                close(fd);
                --srv->connections;
            }).detach();
        } catch (const std::system_error&) {  // no thread to be had: this client is turned away, the server goes on
            --srv->connections;
            respond_err(fd, Err{503, "server overloaded", "server_error", "", "", {{"Retry-After", "1"}}});
            close(fd);
        }
    }
    // shutdown: stop accepting, let the engine finish its queue, give live connections the request deadline to end,
    // then leave without running destructors a still-running thread could race (the threads share the server anyway)
    close(ls);
    srv->q_cv.notify_all();
    engine.join();
    // N5 G398: the engine is never released here, so its own closing lines are not printed: the elastic KV's work
    if (long long kv[6]; srv->eng && srv->eng->kv_state(kv))
        std::fprintf(stderr, "carthage-server: shutdown {\"kv_mode\": \"%s\", \"kv_cap\": %lld, \"expert_cache_blocks\": %lld, "
                     "\"kv_growths\": %lld, \"kv_shrinks\": %lld, \"kv_evicted_blocks\": %lld}\n",
                     kv[0] ? "elastic" : "fixed", kv[1], kv[2], kv[3], kv[4], kv[5]);
    for (int i = 0; i < 350 && srv->connections > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::fflush(nullptr);
    std::_Exit(0);
}
