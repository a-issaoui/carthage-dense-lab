// carthage-native: test the native runtime against the Python oracle, and benchmark it.
//   carthage-native test  model.cbin oracle_prefix      (oracle from tools/make_oracle.py)
//   carthage-native bench model.cbin [pp=512] [tg=128]
#include "engine.h"
#include "digest.h"
using carthage::fnv1a64;
using carthage::gate_digest_on;
#include "json.h"
#include "sha256.h"
#include "sampling.h"
#include "hwtune.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cuda_profiler_api.h>

using carthage::Engine;

#define CLI_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) \
    throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)

// N5 G593 l: the whole text is a plain decimal number, or the run fails naming `what` (the argument or the variable);
// atoi and atof took a prefix ("16junk" was 16) and read a word as 0. Plain: an optional '-', then a digit first (no
// space, '+', nan or inf), and no hex (strtod reads "0x10").
static bool plain_decimal(const char* s) {
    const char* d = *s == '-' ? s + 1 : s;
    return *d >= '0' && *d <= '9' && !strpbrk(s, "xX");
}

static double parse_num(const char* s, const char* what) {
    char* end = nullptr;
    errno = 0;
    const double v = plain_decimal(s) ? strtod(s, &end) : 0.0;
    if (!end || end == s || *end || errno == ERANGE || !std::isfinite(v))
        throw std::runtime_error(std::string(what) + ": not a number: \"" + s + "\"");
    return v;
}

static int parse_int(const char* s, const char* what) {
    char* end = nullptr;
    errno = 0;
    const long v = plain_decimal(s) ? strtol(s, &end, 10) : 0;
    if (!end || end == s || *end || errno == ERANGE || v < INT_MIN || v > INT_MAX)
        throw std::runtime_error(std::string(what) + ": not an integer: \"" + s + "\"");
    return (int)v;
}

// "id,id,...": at least one id, no empty field (strtok collapsed "1,,2" and "1,2," and read "," as no id)
static std::vector<int32_t> parse_id_list(const char* s, const char* what) {
    std::vector<int32_t> ids;
    for (const char* f = s;; ++f) {
        const char* comma = strchr(f, ',');
        const std::string field = comma ? std::string(f, comma) : std::string(f);
        if (field.empty()) throw std::runtime_error(std::string(what) + ": not an id list (an empty id): \"" + s + "\"");
        ids.push_back(parse_int(field.c_str(), what));
        if (!comma) return ids;
        f = comma;
    }
}

static double expert_gpu_mb() {  // MoE: VRAM for experts (CARTHAGE_EXPERT_GPU_MB, default 0 = all on the CPU)
    const char* e = getenv("CARTHAGE_EXPERT_GPU_MB");
    if (e && !strcmp(e, "auto")) return -1.0;  // G360: the cache waits for expert_fit (test_expert_fit below)
    return e ? std::max(0.0, parse_num(e, "CARTHAGE_EXPERT_GPU_MB")) : 0.0;  // round-2 C11 (the C API clamps too)
}

static int test_max_len() {  // CARTHAGE_MAX_LEN: models converted with a short RoPE table (Phi-3.5: 512)
    const char* e = getenv("CARTHAGE_MAX_LEN");
    return e ? parse_int(e, "CARTHAGE_MAX_LEN") : 1024;
}

static const char* test_fit_mib() {  // CARTHAGE_TEST_EXPERT_FIT_MIB, checked before the load (test_expert_fit)
    const char* fit = getenv("CARTHAGE_TEST_EXPERT_FIT_MIB");
    if (fit) (void)parse_num(fit, "CARTHAGE_TEST_EXPERT_FIT_MIB");
    return fit;
}

// CARTHAGE_TEST_EXPERT_FIT_MIB=x with CARTHAGE_EXPERT_GPU_MB=auto: the served fit (cdense_expert_fit) with x MiB of
// room above the device memory in use, before the first pass; the engine reports the blocks it placed and the layers
// holding them on stderr ("NE1: B expert blocks (M MiB) resident over N layers"). True when the variable is set.
static bool test_expert_fit(Engine& eng) {
    const char* fit = test_fit_mib();
    if (fit) eng.expert_fit((double)eng.vram_bytes() / 1048576.0 + parse_num(fit, "CARTHAGE_TEST_EXPERT_FIT_MIB"));
    return fit != nullptr;
}

// N5 G572: the time split of `tokens` one-row decode passes that took tot_ms, from the host timestamps the engine
// already takes around its existing waits (Engine::moe_prof_: [0] the routing waits, [1] the CPU experts, [3] the MoE
// sub-blocks; kept with or without CARTHAGE_MOE_PROF). Nothing is launched or waited for here.
static void print_moe_split(double tot_ms, double wait_ms, double cpu_ms, double calls, int tokens, int digits) {
    fprintf(stderr, "MoE decode: %.*f ms/token = GPU work before each MoE layer's sync %.*f + CPU experts %.*f + "
            "the rest %.*f (%.0f MoE sub-blocks/token)\n", digits, tot_ms / tokens, digits, wait_ms / tokens, digits,
            cpu_ms / tokens, digits, (tot_ms - wait_ms - cpu_ms) / tokens, calls / tokens);
}

static std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

static FILE* checked_fopen(const char* path, const char* mode) {
    FILE* f = fopen(path, mode);
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    return f;
}

static FILE* checked_fopen(const std::string& path, const char* mode) { return checked_fopen(path.c_str(), mode); }

static void checked_fwrite(const void* data, size_t size, size_t count, FILE* f, const char* what) {
    if (fwrite(data, size, count, f) != count)
        throw std::runtime_error(std::string("failed to write ") + what);
}

static void checked_fclose(FILE* f, const char* what) {
    if (fclose(f) != 0) throw std::runtime_error(std::string("failed to close ") + what);
}

// One line of whitespace-separated token ids; anything else on it (an id out of int32 range, a stray word) is an error,
// not the end of the list (`1 999999999999999999 2` used to become the prompt {1}).
static std::vector<int32_t> parse_ids(std::istream& a, const char* what) {
    std::vector<int32_t> ids;
    for (int32_t t; !(a >> std::ws).eof(); ids.push_back(t))
        if (!(a >> t)) throw std::runtime_error(std::string(what) + ": not a list of int32 token ids");
    return ids;
}

// Logits row `off` of an oracle's .f32 blob of V-float rows; the blob must hold all of it (a negative or past-the-end
// offset, or a truncated .f32, read outside the buffer).
static const float* oracle_row(const std::string& blob, int V, const cj::Value& off) {
    const long long r = off.i();
    if (V < 1 || r < 0 || (size_t)r >= blob.size() / 4 / V) throw std::runtime_error("oracle: logits row outside the .f32");
    return (const float*)blob.data() + (size_t)r * V;
}

static int argmax(const std::vector<float>& v, size_t off, int V) {
    int b = 0;
    for (int i = 1; i < V; ++i) if (v[off + i] > v[off + b]) b = i;
    return b;
}

static int test(const std::string& model, const std::string& oracle) {
    const cj::Value o = cj::parse(slurp(oracle + ".json"));
    const std::string blob = slurp(oracle + ".f32");
    const int V = o["vocab"].i32();
    int failures = 0;
    for (int graphs = 0; graphs < 2; ++graphs) {
        Engine eng(model, 1, test_max_len(), 512, 0, expert_gpu_mb());
        eng.use_graphs = graphs;
        for (size_t ci = 0; ci < o["cases"].arr.size(); ++ci) {
            const cj::Value& c = o["cases"][ci];
            std::vector<int32_t> prompt;
            for (auto& t : c["prompt"].arr) prompt.push_back(t.i32());
            eng.reset(0);
            std::vector<float> lg = eng.prefill(0, prompt, 16);
            if (lg.size() != (size_t)V) throw std::runtime_error("oracle vocab != model vocab");
            const float* r = oracle_row(blob, V, c["prefill_logits"]);
            size_t diff = 0;
            float maxd = 0;
            for (int i = 0; i < V; ++i) if (lg[i] != r[i]) { ++diff; maxd = std::fmax(maxd, std::fabs(lg[i] - r[i])); }
            int tok = argmax(lg, 0, V), mismatch_at = -1;
            size_t step_diff = 0;
            const auto& toks = c["tokens"].arr;
            for (size_t s = 0; s < toks.size(); ++s) {
                if (tok != toks[s].i32()) { mismatch_at = (int)s; break; }
                if (s < c["step_logits"].arr.size()) {
                    std::vector<float> sl = eng.step({{0, {tok}}});
                    const float* rs = oracle_row(blob, V, c["step_logits"][s]);
                    for (int i = 0; i < V; ++i) step_diff += sl[i] != rs[i];
                    tok = argmax(sl, 0, V);
                } else {
                    tok = eng.decode_greedy(0, tok);
                }
            }
            const bool ok = diff == 0 && step_diff == 0 && mismatch_at < 0;
            failures += !ok;
            printf("[graphs=%d] case %zu (%zu prompt tokens): prefill logits differ in %zu/%d (max %.3g), "
                   "decode logits differ in %zu, greedy %s %s\n", graphs, ci, prompt.size(), diff, V, maxd, step_diff,
                   mismatch_at < 0 ? "identical" : ("diverges at " + std::to_string(mismatch_at)).c_str(),
                   ok ? "OK" : "FAIL");
        }
    }
    printf(failures ? "FAILED: %d case(s)\n" : "all cases bit-exact\n", failures);
    return failures ? 1 : 0;
}

// Phase 3 harness (docs/phase3/PROTOCOL.md section 4); timing only, the engine is unchanged.
// w1 model prompts.txt tg reps: batch-1 prefill of each prompt (one line of token ids), then tg chained greedy tokens.
// w2 model prompts.txt tg reps: closed batch, all prompts in their own slot, then tg greedy steps of all slots per pass.
// A token id on the host means its pass is complete; times are steady_clock seconds from the submit time.
// Prints one JSON line per (rep, prompt) for w1, per rep for w2: {"rep", "prompt", "t": [...], "tok": [...]}.
static std::vector<std::vector<int32_t>> read_prompts(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("cannot open " + path);
    std::vector<std::vector<int32_t>> ps;
    for (std::string line; std::getline(fin, line);) {
        std::istringstream a(line);
        std::vector<int32_t> ids = parse_ids(a, path.c_str());
        if (!ids.empty()) ps.push_back(ids);
    }
    if (ps.empty()) throw std::runtime_error("no prompts in " + path);
    return ps;
}

static void print_run(int rep, int prompt, const std::vector<double>& t, const std::vector<int32_t>& tok) {
    printf("{\"rep\": %d, \"prompt\": %d, \"t\": [", rep, prompt);
    for (size_t i = 0; i < t.size(); ++i) printf("%s%.6f", i ? ", " : "", t[i]);
    printf("], \"tok\": [");
    for (size_t i = 0; i < tok.size(); ++i) printf("%s%d", i ? ", " : "", tok[i]);
    printf("]}\n");
    fflush(stdout);
}

static int argmax_host(const std::vector<float>& v) {  // the device argmax rule (NaN never selected)
    return carthage::argmax_greedy(v.data(), (int)v.size());
}

static std::string prompt_label(const cj::Value& prompt, size_t index) {
    if (prompt.has("name")) return prompt["name"].s();
    if (prompt.has("text")) {
        std::string label = prompt["text"].s();
        if (label.size() > 48) label.resize(48);
        return label;
    }
    return "prompt-" + std::to_string(index);
}

static int harness(const std::string& mode, const std::string& model, const std::string& prompts, int tg, int reps) {
    const auto ps = read_prompts(prompts);
    if (tg < 1 || reps < 1) throw std::runtime_error("harness: tg >= 1, reps >= 1");
    size_t longest = 0;
    for (auto& p : ps) longest = std::max(longest, p.size());
    const bool batch = mode == "w2";
    if (batch && ps.size() > 16) throw std::runtime_error("w2: at most 16 prompts (one pass takes <= 16 rows)");
    Engine eng(model, batch ? (int)ps.size() : 1, (int)longest + tg + 8, 512, 0, expert_gpu_mb());
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    for (int rep = 0; rep < reps; ++rep) {
        if (!batch) {
            for (size_t k = 0; k < ps.size(); ++k) {
                eng.reset(0);
                std::vector<double> t;
                std::vector<int32_t> tok;
                const auto t0 = now();
                tok.push_back(argmax_host(eng.prefill(0, ps[k])));
                t.push_back(sec(t0, now()));
                for (int i = 1; i < tg; ++i) {
                    tok.push_back(eng.decode_greedy(0, tok.back()));
                    t.push_back(sec(t0, now()));
                }
                print_run(rep, (int)k, t, tok);
            }
        } else {
            const int N = (int)ps.size();
            for (int s = 0; s < N; ++s) eng.reset(s);
            std::vector<double> t;  // completion time of each step (all slots)
            std::vector<int32_t> tok;  // step-major: N ids per step
            const auto t0 = now();
            std::vector<int32_t> last(N);
            for (int s = 0; s < N; ++s) last[s] = argmax_host(eng.prefill(s, ps[s]));
            t.push_back(sec(t0, now()));
            tok.insert(tok.end(), last.begin(), last.end());
            for (int i = 1; i < tg; ++i) {
                std::vector<std::pair<int, int32_t>> b;
                for (int s = 0; s < N; ++s) b.push_back({s, last[s]});
                last = eng.step_greedy(b);
                t.push_back(sec(t0, now()));
                tok.insert(tok.end(), last.begin(), last.end());
            }
            print_run(rep, -1, t, tok);
        }
    }
    return 0;
}

// session model n_slots max_len: persistent harness process (one model load for warm-ups and timed runs).
// stdin commands, one per line:  "G n id id ..."  batch-1 prompt in slot 0, n chained greedy tokens;
//                                "B n k" + k lines of ids   k prompts in slots 0..k-1, n greedy steps of all slots.
// Output per command: one JSON line {"t": [...], "tok": [...]} (B: t per step, tok step-major), "READY" after load.
// tfscore (diagnostic, from ../gpu-mla; MOE6R quality bar): teacher-forced one-row DECODE-path scoring of stdin windows
static int tfscore(const std::string& model, int pre, int max_len) {
    Engine eng(model, 1, max_len, 512, 0, expert_gpu_mb());
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream a(line);
        std::vector<int32_t> ids;
        for (int32_t t; a >> t;) ids.push_back(t);
        if ((int)ids.size() <= pre + 1) throw std::runtime_error("tfscore: window too short");
        if ((int)ids.size() > max_len) throw std::runtime_error("tfscore: window longer than max_len");
        eng.reset(0);
        std::vector<float> lg = eng.prefill(0, std::vector<int32_t>(ids.begin(), ids.begin() + pre));
        const int V = eng.config().vocab;
        printf("{\"nll\": [");
        std::vector<int> am;
        for (int i = pre; i < (int)ids.size(); ++i) {
            if (i > pre) lg = eng.step({{0, {ids[i - 1]}}});
            float mx = lg[0];
            int b = 0;
            for (int v = 1; v < V; ++v) if (lg[v] > mx) { mx = lg[v]; b = v; }
            double z = 0;
            for (int v = 0; v < V; ++v) z += std::exp((double)lg[v] - mx);
            printf("%s%.9g", i > pre ? ", " : "", -((double)lg[ids[i]] - mx - std::log(z)));
            am.push_back(b);
        }
        printf("], \"argmax\": [");
        for (size_t i = 0; i < am.size(); ++i) printf("%s%d", i ? ", " : "", am[i]);
        printf("]}\n");
        fflush(stdout);
    }
    return 0;
}

// tfdump model out.f32 max_len [chunk] (diagnostic, N5 G544): teacher-forced logits of the paths a served request takes.
// stdin, one command a line:  "R" resets slot 0;  "P id id ..." appends the ids as a prefill (session's G on a reset
// slot, C after: pieces cut at the absolute multiples of chunk) and writes the last row's logits;  "S id id ..." appends
// each id as a one-row decode pass and writes every row's logits. Rows are fp32 [vocab], in command order; one JSON
// line per P / S: the rows written and the context length after it.
static int tfdump(const std::string& model, const std::string& out, int max_len, int chunk) {
    if (chunk < 1) throw std::runtime_error("tfdump: chunk >= 1");
    Engine eng(model, 1, max_len, 512, 0, expert_gpu_mb());
    FILE* f = checked_fopen(out.c_str(), "wb");
    printf("READY\n");
    fflush(stdout);
    std::vector<float> lg;
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream a(line);
        std::string cmd;
        a >> cmd;
        if (cmd == "R") { eng.reset(0); continue; }
        if (cmd != "P" && cmd != "S") throw std::runtime_error("tfdump: R, P ids or S ids");
        const std::vector<int32_t> ids = parse_ids(a, "tfdump");
        if (ids.empty() || eng.seq_len(0) + (int)ids.size() > max_len) throw std::runtime_error("tfdump: bad row count");
        if (cmd == "P") {
            lg = eng.prefill(0, ids, chunk, eng.seq_len(0) > 0);
            checked_fwrite(lg.data(), 4, lg.size(), f, "tfdump logits");
        } else {
            for (const int32_t t : ids) {
                eng.decode_logits(0, t, lg);
                checked_fwrite(lg.data(), 4, lg.size(), f, "tfdump logits");
            }
        }
        printf("{\"cmd\": \"%s\", \"rows\": %zu, \"len\": %d}\n", cmd.c_str(), cmd == "P" ? (size_t)1 : ids.size(), eng.seq_len(0));
        fflush(stdout);
    }
    checked_fclose(f, "tfdump output");
    return 0;
}

// G n ids: reset slot 0, prefill, n greedy tokens. C n ids: the same without the reset, the prompt appended to the
// context in pieces cut at its absolute multiples of chunk (the served reuse path). B n k: k slots stepped together.
// V n ids: G's n tokens decoded plainly, then again after a reset through verify passes of 2, 3, 8, 16, ... rows
// drafted with those tokens (N5 G356 c); it prints the second run, which must equal G's line: tokens and digests.
// R k: roll slot 0 back to its first k rows (the served prefix reuse), no output.
// CARTHAGE_TEST_EXPERT_FIT_MIB (test_expert_fit): the session then ends with a kv_state line (N5 G380 b).
// G and C on a MoE model also print their decoded tokens' time split on stderr, one line per command that decodes a
// token after the prompt pass (print_moe_split, N5 G572).
static int session(const std::string& model, int n_slots, int max_len, int chunk) {
    if (chunk < 1) throw std::runtime_error("session: chunk >= 1");
    test_fit_mib();
    Engine eng(model, n_slots, max_len, 512, 0, expert_gpu_mb());
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    auto ids_of = [](std::istringstream& a) { return parse_ids(a, "session"); };
    if (const char* rd = getenv("CARTHAGE_ROUTE_DUMP")) eng.route_dump = checked_fopen(rd, "wb");  // G359: the replay's input
    const bool fit = test_expert_fit(eng);
    printf("READY\n");
    fflush(stdout);
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream a(line);
        std::string cmd;
        int n = 0;
        a >> cmd >> n;
        if (n < 1) throw std::runtime_error("session: n >= 1");
        if (cmd == "R") { eng.rollback(0, n); continue; }
        std::vector<double> t;
        std::vector<int32_t> tok;
        uint64_t dig = 0xcbf29ce484222325ull;
        if (cmd == "G" || cmd == "C") {
            const auto ids = ids_of(a);
            if (cmd == "G") eng.reset(0);
            if (ids.empty() || eng.seq_len(0) + (int)ids.size() + n > max_len)
                throw std::runtime_error("session: bad prompt length");
            const auto t0 = now();
            {
                const std::vector<float> lg = eng.prefill(0, ids, chunk, cmd == "C");
                if (gate_digest_on()) dig = fnv1a64(lg.data(), lg.size() * 4, dig);  // Codex NE1 #1: the prefill row too
                tok.push_back(argmax_host(lg));
            }
            t.push_back(sec(t0, now()));
            const double w0 = eng.moe_prof_[0], c0 = eng.moe_prof_[1], n0 = eng.moe_prof_[3];  // after the prompt pass
            for (int i = 1; i < n; ++i) {
                tok.push_back(eng.decode_greedy(0, tok.back()));
                if (gate_digest_on()) dig = eng.logits_digest(1, dig);  // G1 / NE1 test: every decoded row's logits
                t.push_back(sec(t0, now()));
            }
            if (n > 1 && eng.moe_prof_[3] > n0)  // G572: after the last timed token, from t's own stamps
                print_moe_split((t.back() - t.front()) * 1e3, eng.moe_prof_[0] - w0, eng.moe_prof_[1] - c0,
                                eng.moe_prof_[3] - n0, n - 1, 3);
        } else if (cmd == "V") {
            const auto ids = ids_of(a);
            if (ids.empty() || (int)ids.size() + n > max_len) throw std::runtime_error("session: bad prompt length");
            eng.reset(0);
            std::vector<int32_t> plain{argmax_host(eng.prefill(0, ids, chunk, false))};
            for (int i = 1; i < n; ++i) plain.push_back(eng.decode_greedy(0, plain.back()));
            eng.reset(0);
            const auto t0 = now();
            {
                const std::vector<float> lg = eng.prefill(0, ids, chunk, false);
                if (gate_digest_on()) dig = fnv1a64(lg.data(), lg.size() * 4, dig);
                tok.push_back(argmax_host(lg));
            }
            t.push_back(sec(t0, now()));
            const int sizes[] = {2, 3, 8, 16};
            for (int i = 1, p = 0; i < n; ++p) {  // rows = the tokens i - 1 .. i + R - 2; row j's argmax is token i + j
                const int R = std::min(sizes[p % 4], n - i);
                const std::vector<int32_t> out =
                    eng.verify_greedy(0, std::vector<int32_t>(plain.begin() + i - 1, plain.begin() + i - 1 + R));
                if (gate_digest_on()) dig = eng.logits_digest(R, dig);  // R rows = R chained one-row digests
                tok.insert(tok.end(), out.begin(), out.end());
                t.insert(t.end(), R, sec(t0, now()));
                i += R;
            }
        } else if (cmd == "B") {
            int k = 0;
            a >> k;
            if (k < 1 || k > n_slots) throw std::runtime_error("session: 1 <= k <= n_slots");
            std::vector<std::vector<int32_t>> ps(k);
            for (int s = 0; s < k; ++s) {
                std::string l;
                std::getline(std::cin, l);
                std::istringstream b(l);
                ps[s] = ids_of(b);
                if (ps[s].empty() || (int)ps[s].size() + n > max_len) throw std::runtime_error("session: bad prompt");
                eng.reset(s);
            }
            const auto t0 = now();
            std::vector<int32_t> last(k);
            for (int s = 0; s < k; ++s) {
                const std::vector<float> lg = eng.prefill(s, ps[s]);
                if (gate_digest_on()) dig = fnv1a64(lg.data(), lg.size() * 4, dig);  // as G: every prefill row, in slot order
                last[s] = argmax_host(lg);
            }
            t.push_back(sec(t0, now()));
            tok.insert(tok.end(), last.begin(), last.end());
            for (int i = 1; i < n; ++i) {
                std::vector<std::pair<int, int32_t>> b;
                for (int s = 0; s < k; ++s) b.push_back({s, last[s]});
                last = eng.step_greedy(b);
                if (gate_digest_on()) dig = eng.logits_digest(k, dig);  // and every decode pass's k rows
                t.push_back(sec(t0, now()));
                tok.insert(tok.end(), last.begin(), last.end());
            }
        } else {
            throw std::runtime_error("session: unknown command " + cmd);
        }
        print_run(-1, -1, t, tok);
        if (gate_digest_on())
            printf("{\"logits_fnv64\": \"%016llx\", \"kv_fnv64\": \"%016llx\"}\n", (unsigned long long)dig,
                   (unsigned long long)eng.kv_digest(0xcbf29ce484222325ull));
        fflush(stdout);
    }
    if (fit) {
        long long k[6];
        eng.kv_state(k);
        printf("{\"kv_state\": [%lld, %lld, %lld, %lld, %lld, %lld]}\n", k[0], k[1], k[2], k[3], k[4], k[5]);
    }
    if (eng.route_dump) checked_fclose(eng.route_dump, "route dump");
    return 0;
}

static int bench(const std::string& model, int pp, int tg) {
    if (pp < 10 || tg < 1) throw std::runtime_error("bench: pp >= 10 (the warm-up uses 9 prompt tokens), tg >= 1");
    // FOUND_ISSUES #29: bench sized its cache from pp / tg and IGNORED CARTHAGE_MAX_LEN, so a VRAM probe on bench
    // measured another context than it named (#8, #35). Set -> honoured (refused if too small); unset -> unchanged.
    int ml = std::max(pp, tg) + 8;
    if (getenv("CARTHAGE_MAX_LEN")) {
        if (test_max_len() < ml) throw std::runtime_error("bench: CARTHAGE_MAX_LEN " + std::to_string(test_max_len()) +
                                                          " < the " + std::to_string(ml) + " positions this run needs");
        ml = test_max_len();
    }
    test_fit_mib();
    Engine eng(model, 1, ml, 512, 0, expert_gpu_mb());
    test_expert_fit(eng);  // G572: the fitted cache as in session; the engine prints the layers holding blocks
    const int V = eng.config().vocab;
    std::vector<int32_t> prompt(pp);
    unsigned s = 1;
    for (auto& t : prompt) { s = s * 1103515245u + 12345u; t = (int32_t)((s >> 8) % (unsigned)std::min(V, 150000)); }
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    // warm-up (graph capture, clocks)
    eng.prefill(0, prompt);
    eng.reset(0); eng.prefill(0, {prompt[0]});
    for (int i = 0; i < 8; ++i) eng.decode_greedy(0, prompt[1 + i]);
    double best_pp = 1e9, best_tg = 1e9;
    std::vector<double> pp_s, tg_s;  // every repetition (the historical keys report the best; *_median the median)
    for (int rep = 0; rep < 3; ++rep) {
        eng.reset(0);
        auto t0 = now();
        eng.prefill(0, prompt);
        pp_s.push_back(sec(t0, now()));
        best_pp = std::fmin(best_pp, pp_s.back());
        eng.reset(0);
        eng.prefill(0, {prompt[0]});
        t0 = now();
        for (int i = 0; i < tg; ++i) eng.decode_greedy(0, prompt[1 + i % (pp - 1)]);
        tg_s.push_back(sec(t0, now()));
        best_tg = std::fmin(best_tg, tg_s.back());
    }
    std::sort(pp_s.begin(), pp_s.end());
    std::sort(tg_s.begin(), tg_s.end());
    if (getenv("CARTHAGE_MOE_PROF") && eng.config().num_experts) {  // one prefill, broken down
        for (double& v : eng.moe_prof_) v = 0;
        eng.reset(0);
        auto tp = now();
        eng.prefill(0, prompt);
        const double ptot = sec(tp, now()) * 1e3;
        eng.report_stream(stderr);
        fprintf(stderr, "MoE prefill %d tokens: %.0f ms = GPU work before MoE syncs %.0f + CPU experts %.0f + the rest %.0f "
                "(%.0f MoE sub-blocks)\n", pp, ptot, eng.moe_prof_[0], eng.moe_prof_[1],
                ptot - eng.moe_prof_[0] - eng.moe_prof_[1], eng.moe_prof_[3]);
        fprintf(stderr, "  of the GPU work: routed experts on GPU layers %.0f ms, streamed experts of CPU layers (PCIe + "
                "compute) %.0f ms, shared experts %.0f ms, attention + the rest %.0f ms\n", eng.moe_prof_[4],
                eng.moe_prof_[5], eng.moe_prof_[6], eng.moe_prof_[0] - eng.moe_prof_[4] - eng.moe_prof_[5] - eng.moe_prof_[6]);
    }
    if (getenv("CARTHAGE_MOE_PROF") && eng.config().num_experts) {  // one more decode run, broken down per token
        for (double& v : eng.moe_prof_) v = 0;
        eng.reset(0);
        eng.prefill(0, {prompt[0]});
        auto t0 = now();
        for (int i = 0; i < tg; ++i) eng.decode_greedy(0, prompt[1 + i % (pp - 1)]);
        print_moe_split(sec(t0, now()) * 1e3, eng.moe_prof_[0], eng.moe_prof_[1], eng.moe_prof_[3], tg, 1);
    }
    printf("{\"pp%d_tok_s\": %.1f, \"tg%d_tok_s\": %.1f, \"pp%d_tok_s_median\": %.1f, \"tg%d_tok_s_median\": %.1f, "
           "\"statistic\": \"best of 3 (median fields: median of 3); decode starts at context 1\", "
           "\"weights_mb\": %.1f, \"vram_used_mb\": %.1f}\n", pp, pp / best_pp, tg, tg / best_tg, pp, pp / pp_s[1],
           tg, tg / tg_s[1], eng.weight_bytes() / 1048576.0, eng.vram_bytes() / 1048576.0);
    return 0;
}

// decodebench model context tokens [reps=5]: teacher-forced, one-row decode at
// an actual starting context. Unlike bench(), context is not merely a prefill
// measurement label: every timed token attends to context..context+tokens-1.
// Identical deterministic input ids are used for every model and format.
static int decodebench(const std::string& model, int context, int tg, int reps) {
    if (context < 1 || tg < 1 || reps < 1) throw std::runtime_error("decodebench: context, tokens, reps >= 1");
    const int max_len = context + tg + 8;
    Engine eng(model, 1, max_len, 512, 0, expert_gpu_mb());
    eng.warm_decode_graph();  // N5 G174: both one-row classes captured before timing (the warm-ups below run short only)
    const int V = eng.config().vocab;
    std::vector<int32_t> ids((size_t)context + tg);
    unsigned seed = 20261019;
    for (auto& t : ids) { seed = seed * 1103515245u + 12345u; t = (int32_t)((seed >> 8) % (unsigned)std::min(V, 150000)); }
    eng.prefill(0, {ids[0]});
    for (int i = 0; i < std::min(8, tg); ++i) eng.decode_greedy(0, ids[context + i]);
    using clk = std::chrono::steady_clock;
    std::vector<double> token_ms, run_tok_s;
    token_ms.reserve((size_t)reps * tg);
    for (int rep = 0; rep < reps; ++rep) {
        eng.reset(0);
        eng.prefill(0, std::vector<int32_t>(ids.begin(), ids.begin() + context));
        const auto r0 = clk::now();
        for (int i = 0; i < tg; ++i) {
            const auto t0 = clk::now();
            eng.decode_greedy(0, ids[context + i]);
            token_ms.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
        }
        const double sec = std::chrono::duration<double>(clk::now() - r0).count();
        run_tok_s.push_back(tg / sec);
    }
    std::sort(token_ms.begin(), token_ms.end());
    std::sort(run_tok_s.begin(), run_tok_s.end());
    const auto quantile = [](const std::vector<double>& v, double q) {
        const size_t i = (size_t)std::ceil(q * v.size()) - 1;
        return v[std::min(i, v.size() - 1)];
    };
    printf("{\"context\": %d, \"tokens\": %d, \"reps\": %d, \"tg%d_tok_s\": %.3f, "
           "\"token_ms_median\": %.6f, \"token_ms_p95\": %.6f, \"weights_mb\": %.1f, \"vram_used_mb\": %.1f, "
           "\"kv_cache\": \"%s\"}\n",
           context, tg, reps, tg, quantile(run_tok_s, 0.5), quantile(token_ms, 0.5), quantile(token_ms, 0.95),
           eng.weight_bytes() / 1048576.0, eng.vram_bytes() / 1048576.0, eng.kv_cache_format());
    return 0;
}

#ifdef CARTHAGE_DT1_PROBE  // N5 D18d probe build (kernels/carthage_decode_tiled.cu)
bool dt1_probe_reset();
int dt1_probe_dump(const char* path);
#endif

// decodeprof model context tokens: the same deterministic teacher-forced path
// as decodebench(), with only the actual-context decode tokens bracketed by the
// CUDA profiler API. This keeps prefill and graph warm-up out of Nsight traces.
static int decodeprof(const std::string& model, int context, int tg) {
    if (context < 1 || tg < 1) throw std::runtime_error("decodeprof: context and tokens >= 1");
    const int max_len = context + tg + 8;
    Engine eng(model, 1, max_len, 512, 0, expert_gpu_mb());
    eng.warm_decode_graph();  // N5 G174: both one-row classes captured before timing (the warm-ups below run short only)
    const int V = eng.config().vocab;
    std::vector<int32_t> ids((size_t)context + tg);
    unsigned seed = 20261019;
    for (auto& t : ids) { seed = seed * 1103515245u + 12345u; t = (int32_t)((seed >> 8) % (unsigned)std::min(V, 150000)); }
    eng.prefill(0, {ids[0]});
    for (int i = 0; i < std::min(8, tg); ++i) eng.decode_greedy(0, ids[context + i]);
    eng.reset(0);
    eng.prefill(0, std::vector<int32_t>(ids.begin(), ids.begin() + context));
    CLI_CK(cudaDeviceSynchronize());
#ifdef CARTHAGE_DT1_PROBE
    if (!dt1_probe_reset()) throw std::runtime_error("dt1 probe: reset failed");  // warm-up and prefill not measured
#endif
    CLI_CK(cudaProfilerStart());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < tg; ++i) eng.decode_greedy(0, ids[context + i]);
    CLI_CK(cudaDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CLI_CK(cudaProfilerStop());
#ifdef CARTHAGE_DT1_PROBE
    const char* probe_out = getenv("CARTHAGE_DT1_PROBE_OUT");
    const int nrec = dt1_probe_dump(probe_out ? probe_out : "dt1_probe.csv");
    if (nrec < 0)
        throw std::runtime_error(nrec == -2 ? "dt1 probe: buffer overflow" : nrec == -3 ? "dt1 probe: copy failed" : "dt1 probe: cannot write");
    printf("{\"context\": %d, \"tokens\": %d, \"ms_per_token\": %.6f, \"dt1_probe_records\": %d}\n", context, tg,
           ms / tg, nrec);
#else
    printf("{\"context\": %d, \"tokens\": %d, \"ms_per_token\": %.6f}\n", context, tg, ms / tg);
#endif
    return 0;
}

// prefill each oracle prompt in one chunk (MoE: the batched GPU expert path) and compare its last-row logits with the
// oracle's 16-row-chunk logits: top-1 agreement, KL, max |diff| (different kernels: close, not bit-exact)
static int chunkcheck(const std::string& model, const std::string& oracle) {
    const cj::Value o = cj::parse(slurp(oracle + ".json"));
    const std::string blob = slurp(oracle + ".f32");
    const int V = o["vocab"].i32();
    Engine eng(model, 1, test_max_len(), 512, 0, expert_gpu_mb());
    int agree = 0, n = 0;
    double kl_sum = 0, maxd = 0;
    for (size_t ci = 0; ci < o["cases"].arr.size(); ++ci) {
        const cj::Value& c = o["cases"][ci];
        std::vector<int32_t> prompt;
        for (auto& t : c["prompt"].arr) prompt.push_back(t.i32());
        eng.reset(0);
        const std::vector<float> lg = eng.prefill(0, prompt, 512);
        if (lg.size() != (size_t)V) throw std::runtime_error("oracle vocab != model vocab");
        const float* r = oracle_row(blob, V, c["prefill_logits"]);
        int a = 0, b = 0;
        double mr = -1e30, mo = -1e30, zr = 0, zo = 0, kl = 0;
        for (int i = 0; i < V; ++i) {
            if (lg[i] > lg[a]) a = i;
            if (r[i] > r[b]) b = i;
            mr = std::max(mr, (double)r[i]); mo = std::max(mo, (double)lg[i]);
            maxd = std::max(maxd, (double)std::fabs(lg[i] - r[i]));
        }
        for (int i = 0; i < V; ++i) { zr += std::exp(r[i] - mr); zo += std::exp(lg[i] - mo); }
        for (int i = 0; i < V; ++i) {
            const double pr = std::exp(r[i] - mr) / zr;
            kl += pr * ((r[i] - mr - std::log(zr)) - (lg[i] - mo - std::log(zo)));
        }
        agree += a == b; kl_sum += kl; ++n;
        printf("case %zu (%zu prompt tokens): top-1 %s, KL %.5f\n", ci, prompt.size(), a == b ? "same" : "DIFFERENT", kl);
    }
    printf("chunked prefill vs oracle: top-1 %d/%d, mean KL %.5f, max |logit diff| %.3f\n", agree, n, kl_sum / n, maxd);
    return 0;
}

// Exact speculative decoding by prompt lookup (greedy): draft = the K tokens that followed the most recent earlier
// occurrence of the last n tokens in the context; one pass verifies [last, drafts]; the longest agreeing prefix plus
// the verifier's next token are emitted. Reports plain vs speculative decode speed and whether the tokens match.
//   carthage-native lookup model.cbin prompts.json [K=8] [ngram=3] [max_new=256]
static int lookup(const std::string& model, const std::string& pfile, int K, int ngram, int max_new) {
    const cj::Value P = cj::parse(slurp(pfile));
    std::vector<int32_t> eos;
    for (auto& e : P["eos"].arr) eos.push_back(e.i32());
    Engine eng(model, 1, test_max_len(), 512, 0, expert_gpu_mb());
    auto is_eos = [&](int32_t t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };
    using clk = std::chrono::steady_clock;
    double tot_plain = 0, tot_spec = 0;
    long n_plain = 0, n_spec = 0, passes = 0, proposals = 0, accepted = 0;  // SP1: proposal rate beside every speedup
    int identical = 0;
    size_t prompt_index = 0;
    for (auto& pr : P["prompts"].arr) {
        std::vector<int32_t> ids;
        for (auto& t : pr["ids"].arr) ids.push_back(t.i32());
        // plain greedy
        eng.reset(0);
        std::vector<float> lg = eng.prefill(0, ids);
        int32_t first = 0;
        for (size_t i = 1; i < lg.size(); ++i) if (lg[i] > lg[first]) first = (int32_t)i;
        std::vector<int32_t> plain{first};
        auto t0 = clk::now();
        while ((int)plain.size() < max_new && !is_eos(plain.back())) plain.push_back(eng.decode_greedy(0, plain.back()));
        const double tp = std::chrono::duration<double>(clk::now() - t0).count();
        // speculative (same prefill)
        eng.reset(0);
        eng.prefill(0, ids);
        std::vector<int32_t> ctx = ids, spec{first};
        ctx.push_back(first);
        int np = 0, nprop = 0;
        // adaptive draft length (K < 0: up to -K): doubles after a fully accepted draft, shrinks to the accepted
        // length + 1 after a rejection - long drafts only while the continuation keeps copying
        const bool adaptive = K < 0;
        const int kmax = adaptive ? -K : K;
        int kcur = adaptive ? 4 : kmax;
        t0 = clk::now();
        while ((int)spec.size() < max_new && !is_eos(spec.back())) {
            std::vector<int32_t> draft;
            const int L = (int)ctx.size();
            for (int s = L - ngram - 1; s >= 0 && draft.empty(); --s) {  // most recent earlier match of the last n-gram
                bool m = true;
                for (int j = 0; j < ngram && m; ++j) m = ctx[s + j] == ctx[L - ngram + j];
                if (m) for (int j = s + ngram; j < L && (int)draft.size() < kcur; ++j) draft.push_back(ctx[j]);
            }
            const int room = max_new - (int)spec.size();
            if ((int)draft.size() > room - 1) draft.resize(std::max(0, room - 1));
            std::vector<int32_t> rows{spec.back()};
            rows.insert(rows.end(), draft.begin(), draft.end());
            const int base = eng.seq_len(0);
            std::vector<int32_t> a = eng.verify_greedy(0, rows);
            ++np;
            nprop += !draft.empty();
            int acc = 0;
            while (acc < (int)draft.size() && draft[acc] == a[acc] && !is_eos(draft[acc])) ++acc;
            accepted += acc;
            if (adaptive && !draft.empty())
                kcur = acc == (int)draft.size() ? std::min(kmax, 2 * kcur) : std::max(1, acc + 1);
            for (int j = 0; j < acc; ++j) { spec.push_back(draft[j]); ctx.push_back(draft[j]); }
            spec.push_back(a[acc]);
            ctx.push_back(a[acc]);
            eng.rollback(0, base + 1 + acc);
        }
        const double ts = std::chrono::duration<double>(clk::now() - t0).count();
        const size_t n = std::min(plain.size(), spec.size());
        const bool same = std::equal(plain.begin(), plain.begin() + n, spec.begin()) && plain.size() == spec.size();
        identical += same;
        printf("%-12s plain %4zu tok %6.1f tok/s | lookup %4zu tok %6.1f tok/s (%.2f tok/pass, proposed %.0f%% of passes) x%.2f %s\n",
               prompt_label(pr, prompt_index).c_str(), plain.size(), (plain.size() - 1) / tp, spec.size(), (spec.size() - 1) / ts,
               (spec.size() - 1.0) / np, 100.0 * nprop / np, ((spec.size() - 1) / ts) / ((plain.size() - 1) / tp),
               same ? "identical" : "DIFFERS");
        tot_plain += tp; tot_spec += ts; n_plain += plain.size() - 1; n_spec += spec.size() - 1; passes += np;
        proposals += nprop;
        ++prompt_index;
    }
    printf("{\"plain_tok_s\": %.1f, \"lookup_tok_s\": %.1f, \"speedup\": %.2f, \"tok_per_pass\": %.2f, "
           "\"proposal_rate\": %.3f, \"accepted_per_proposal\": %.2f, \"identical\": %d, \"prompts\": %zu}\n", n_plain / tot_plain, n_spec / tot_spec,
           (n_spec / tot_spec) / (n_plain / tot_plain), (double)n_spec / passes, (double)proposals / passes,
           proposals ? (double)accepted / proposals : 0.0, identical, P["prompts"].arr.size());
    return 0;
}

// Exact speculative decoding with a small draft model (same tokenizer), optionally combined with prompt lookup:
// each round drafts from the context (lookup) when the last n-gram recurs, otherwise with the draft model (adaptive K);
// the target verifies [last, drafts] in one pass; greedy output is token-identical to plain target decoding.
//   carthage-native draftspec target.cbin draft.cbin prompts.json [kmax=8] [lookup=1] [max_new=256]
static int draftspec(const std::string& model, const std::string& dmodel, const std::string& pfile, int kmax,
                     bool use_lookup, int max_new) {
    const cj::Value P = cj::parse(slurp(pfile));
    std::vector<int32_t> eos;
    for (auto& e : P["eos"].arr) eos.push_back(e.i32());
    Engine tgt(model, 1, test_max_len(), 512, 0, 0), dr(dmodel, 1, test_max_len(), 512, 0, 0);
    auto is_eos = [&](int32_t t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };
    using clk = std::chrono::steady_clock;
    double tot_p = 0, tot_s = 0;
    long n_p = 0, n_s = 0, rounds = 0, r_lookup = 0;
    int identical = 0;
    size_t prompt_index = 0;
    for (auto& pr : P["prompts"].arr) {
        std::vector<int32_t> ids;
        for (auto& t : pr["ids"].arr) ids.push_back(t.i32());
        tgt.reset(0);
        std::vector<float> lg = tgt.prefill(0, ids);
        int32_t first = 0;
        for (size_t i = 1; i < lg.size(); ++i) if (lg[i] > lg[first]) first = (int32_t)i;
        std::vector<int32_t> plain{first};
        auto t0 = clk::now();
        while ((int)plain.size() < max_new && !is_eos(plain.back())) plain.push_back(tgt.decode_greedy(0, plain.back()));
        const double tp = std::chrono::duration<double>(clk::now() - t0).count();
        // speculative
        tgt.reset(0); tgt.prefill(0, ids);
        dr.reset(0); dr.prefill(0, ids);
        std::vector<int32_t> ctx = ids, out{first};
        ctx.push_back(first);
        int kd = 4, kl = 4, nr = 0, nl = 0;
        // cost-aware model drafting: running mean of accepted model-drafted tokens per round (starts optimistic);
        // draft only if (1 + acc) tokens per (kd draft steps + one kd+1-row verification) beat one plain step.
        // Costs (ms, measured by rowcost / bench on this GPU): target step ct, draft step cd, extra verify row cv.
        const double ct = 13.2, cd = 3.5, cv = 1.1;
        double acc_m = 2.0;
        t0 = clk::now();
        while ((int)out.size() < max_new && !is_eos(out.back())) {
            const int L = (int)ctx.size() - 1;  // tokens in the target's cache; ctx.back() is the next input
            const int room = max_new - (int)out.size() - 1;
            std::vector<int32_t> d;
            bool from_lookup = false;
            if (use_lookup) {
                const int ng = 3, n = (int)ctx.size();
                for (int s = n - ng - 1; s >= 0 && d.empty(); --s) {
                    bool m = true;
                    for (int j = 0; j < ng && m; ++j) m = ctx[s + j] == ctx[n - ng + j];
                    if (m) for (int j = s + ng; j < n && (int)d.size() < kl; ++j) d.push_back(ctx[j]);
                }
                from_lookup = !d.empty();
            }
            const bool model_pays = (1.0 + acc_m) / (cd * kd + ct + cv * kd) > 1.0 / ct;
            if (!from_lookup && model_pays) {  // draft model: catch up on accepted tokens, then kd greedy steps
                while (dr.seq_len(0) < L) {
                    const int c = std::min(16, L - dr.seq_len(0));
                    dr.verify_greedy(0, std::vector<int32_t>(ctx.begin() + dr.seq_len(0), ctx.begin() + dr.seq_len(0) + c));
                }
                int32_t cur = ctx.back();
                for (int j = 0; j < std::min(kd, room); ++j) { cur = dr.decode_greedy(0, cur); d.push_back(cur); }
            }
            if ((int)d.size() > room) d.resize(std::max(0, room));
            std::vector<int32_t> rows{ctx.back()};
            rows.insert(rows.end(), d.begin(), d.end());
            const std::vector<int32_t> a = tgt.verify_greedy(0, rows);
            ++nr; nl += from_lookup;
            int acc = 0;
            while (acc < (int)d.size() && d[acc] == a[acc] && !is_eos(d[acc])) ++acc;
            tgt.rollback(0, L + 1 + acc);
            const bool from_model = !from_lookup && !d.empty();
            if (from_model) {
                dr.rollback(0, std::min(dr.seq_len(0), L + 1 + acc));
                acc_m = 0.8 * acc_m + 0.2 * acc;
            } else if (!from_lookup) {
                acc_m = std::min(3.0, acc_m + 0.05);  // plain rounds: slowly re-probe the draft model
            }
            int& k = from_lookup ? kl : kd;
            const int kcap = from_lookup ? 15 : kmax;
            if (!d.empty()) k = acc == (int)d.size() ? std::min(kcap, k + (from_lookup ? k : 1)) : std::max(1, acc + 1);
            if (!d.empty() && !from_lookup) k = std::max(2, k);
            for (int j = 0; j < acc; ++j) { out.push_back(d[j]); ctx.push_back(d[j]); }
            out.push_back(a[acc]); ctx.push_back(a[acc]);
        }
        const double ts = std::chrono::duration<double>(clk::now() - t0).count();
        const bool same = out == plain;
        identical += same;
        printf("%-12s plain %4zu tok %6.1f tok/s | spec %6.1f tok/s (%.2f tok/round, %d%% lookup rounds) x%.2f %s\n",
               prompt_label(pr, prompt_index).c_str(), plain.size(), (plain.size() - 1) / tp, (out.size() - 1) / ts,
               (out.size() - 1.0) / nr, nr ? 100 * nl / nr : 0, ((out.size() - 1) / ts) / ((plain.size() - 1) / tp),
               same ? "identical" : "DIFFERS");
        fflush(stdout);
        tot_p += tp; tot_s += ts; n_p += plain.size() - 1; n_s += out.size() - 1; rounds += nr; r_lookup += nl;
        ++prompt_index;
    }
    printf("{\"plain_tok_s\": %.1f, \"spec_tok_s\": %.1f, \"speedup\": %.2f, \"identical\": %d, \"prompts\": %zu}\n",
           n_p / tot_p, n_s / tot_s, (n_s / tot_s) / (n_p / tot_p), identical, P["prompts"].arr.size());
    return 0;
}

// verification pass cost vs rows: time verify_greedy(R rows) (rolled back each time) against decode_greedy
static int rowcost(const std::string& model, int context) {
    if (context < 1 || context + 16 > test_max_len())
        throw std::runtime_error("rowcost: context is outside the configured sequence length");
    Engine eng(model, 1, test_max_len(), 512, 0, expert_gpu_mb());
    std::vector<int32_t> ids(context);
    for (int i = 0; i < context; ++i) ids[i] = 1000 + i;
    eng.prefill(0, ids);
    using clk = std::chrono::steady_clock;
    const int base = eng.seq_len(0);
    auto t0 = clk::now();
    for (int i = 0; i < 50; ++i) { eng.decode_greedy(0, 1234); eng.rollback(0, base); }
    const double t1 = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / 50;
    printf("rows  1 (decode_greedy): %.3f ms\n", t1);
    for (int R : {1, 2, 3, 4, 5, 6, 8, 9, 12, 16}) {
        std::vector<int32_t> rows(R, 1234);
        for (int w = 0; w < 3; ++w) { eng.verify_greedy(0, rows); eng.rollback(0, base); }
        t0 = clk::now();
        for (int i = 0; i < 50; ++i) { eng.verify_greedy(0, rows); eng.rollback(0, base); }
        const double t = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / 50;
        printf("rows %2d (verify): %.3f ms = %.2fx one token\n", R, t, t / t1);
    }
    return 0;
}

// vprof model K iters [distinct|same] [context]: verification of K rows, timed and bracketed by cudaProfilerStart/Stop, so that
// `nsys profile --capture-range=cudaProfilerApi` traces only the measured passes (per-kernel cost of T(K)).
static int vprof(const std::string& model, int K, int iters, bool distinct, int context) {
    if (context < 1 || context + K > test_max_len())
        throw std::runtime_error("vprof: context/rows exceed the configured sequence length");
    Engine eng(model, 1, test_max_len(), 512, 0, expert_gpu_mb());
    std::vector<int32_t> ids(context);
    for (int i = 0; i < context; ++i) ids[i] = 1000 + i;
    int32_t warm = argmax_host(eng.prefill(0, ids));
    const int base = eng.seq_len(0);
    // CARTHAGE_VPROF_WARM=n: n one-row greedy steps first (rolled back), so an adaptive expert cache holds this
    // context's hot experts as it would in a served session (N5 G356 c)
    if (const char* w = getenv("CARTHAGE_VPROF_WARM")) {
        const int n = std::min(atoi(w), test_max_len() - base);
        for (int i = 0; i < n; ++i) warm = eng.decode_greedy(0, warm);
        eng.rollback(0, base);
    }
    std::vector<int32_t> rows(K, 1234);  // distinct: different tokens per row, so MoE rows route to different experts
    if (distinct)
        for (int i = 0; i < K; ++i) rows[i] = 1234 + 997 * i;
    for (int w = 0; w < 5; ++w) { eng.verify_greedy(0, rows); eng.rollback(0, base); }
    CLI_CK(cudaDeviceSynchronize());
    if (const char* rd = getenv("CARTHAGE_ROUTE_DUMP")) eng.route_dump = checked_fopen(rd, "wb");  // routing of the timed passes
    if (const char* po = getenv("CARTHAGE_VPROF_PASSES_OUT")) {  // deployment latency: every pass timed individually
        FILE* f = checked_fopen(po, "w");
        for (int i = 0; i < iters; ++i) {
            const auto p0 = std::chrono::steady_clock::now();
            eng.verify_greedy(0, rows);  // returns host tokens: the call's wall time is the pass latency
            fprintf(f, "%.4f\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count());
            eng.rollback(0, base);
        }
        fclose(f);
        if (eng.route_dump) checked_fclose(eng.route_dump, "route dump");
        return 0;
    }
    if (const char* nb = getenv("CARTHAGE_VPROF_BLOCKS")) {  // jitter study: per-block times within one process
        const int B = atoi(nb);
        for (int b = 0; b < B; ++b) {
            const double bw = eng.moe_prof_[0], bc = eng.moe_prof_[1];
            const auto b0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) { eng.verify_greedy(0, rows); eng.rollback(0, base); }
            CLI_CK(cudaDeviceSynchronize());
            const double bt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count() / iters;
            printf("{\"block\": %d, \"K\": %d, \"ms\": %.4f, \"moe_sync_wait_ms\": %.4f, \"moe_cpu_ms\": %.4f}\n", b, K, bt,
                   (eng.moe_prof_[0] - bw) / iters, (eng.moe_prof_[1] - bc) / iters);
        }
        return 0;
    }
    CLI_CK(cudaProfilerStart());
    const double w0 = eng.moe_prof_[0], c0 = eng.moe_prof_[1], n0 = eng.moe_prof_[3];
    const auto t0 = std::chrono::steady_clock::now();
    std::string toks;  // the last pass's argmax per row: an A/B of a byte_identical path compares them (N5 G385)
    for (int i = 0; i < iters; ++i) {
        const auto out = eng.verify_greedy(0, rows);
        eng.rollback(0, base);
        if (i + 1 == iters)
            for (size_t j = 0; j < out.size(); ++j) toks += (j ? ", " : "") + std::to_string(out[j]);
    }
    CLI_CK(cudaDeviceSynchronize());
    const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    CLI_CK(cudaProfilerStop());
    if (eng.route_dump) checked_fclose(eng.route_dump, "route dump");
    fprintf(stderr, "{\"argmax\": [%s]}\n", toks.c_str());  // stderr: stdout stays the one result line
    if (eng.moe_prof_[3] > n0)  // MoE: host-timed routing-sync wait and CPU expert time per pass (engine moe_prof_)
        printf("{\"K\": %d, \"ms\": %.4f, \"moe_sync_wait_ms\": %.4f, \"moe_cpu_ms\": %.4f, \"moe_layers\": %.1f}\n", K,
               t, (eng.moe_prof_[0] - w0) / iters, (eng.moe_prof_[1] - c0) / iters, (eng.moe_prof_[3] - n0) / iters);
    else
        printf("{\"K\": %d, \"ms\": %.4f}\n", K, t);
    return 0;
}

// specfixed target draft prompts.json K max_new: draft-model speculation at a FIXED K (no lookup, no adaptive policy),
// for the planner's K experiment. Per pass: accepted drafts (0..K), draft ms (incl. catch-up), verify ms (K+1 rows).
// Prints one JSON line per prompt and a summary with the acceptance histogram; checks output == plain greedy.
static int specfixed(const std::string& model, const std::string& dmodel, const std::string& pfile, int K, int max_new) {
    const cj::Value P = cj::parse(slurp(pfile));
    std::vector<int32_t> eos;
    for (auto& e : P["eos"].arr) eos.push_back(e.i32());
    Engine tgt(model, 1, test_max_len(), 512, 0, 0), dr(dmodel, 1, test_max_len(), 512, 0, 0);
    auto is_eos = [&](int32_t t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    std::vector<long> hist(K + 1, 0);
    double t_plain = 0, t_spec = 0, t_draft = 0, t_verify = 0;
    long n_tok = 0, n_dec = 0, passes = 0, identical = 0, n_prompts = 0;  // n_dec: tokens after the first (the timed ones)
    for (auto& pr : P["prompts"].arr) {
        std::vector<int32_t> ids;
        for (auto& t : pr["ids"].arr) ids.push_back(t.i32());
        tgt.reset(0);
        std::vector<float> lg = tgt.prefill(0, ids);
        int32_t first = 0;
        for (size_t i = 1; i < lg.size(); ++i) if (lg[i] > lg[first]) first = (int32_t)i;
        std::vector<int32_t> plain{first};
        auto t0 = clk::now();
        while ((int)plain.size() < max_new && !is_eos(plain.back())) plain.push_back(tgt.decode_greedy(0, plain.back()));
        const double tp = ms(t0);
        tgt.reset(0); tgt.prefill(0, ids);
        dr.reset(0); dr.prefill(0, ids);
        std::vector<int32_t> ctx = ids, out{first};
        ctx.push_back(first);
        long p_passes = 0, p_acc = 0;
        double p_draft = 0, p_verify = 0;
        t0 = clk::now();
        while ((int)out.size() < max_new && !is_eos(out.back())) {
            const int L = (int)ctx.size() - 1;  // tokens in the target's cache; ctx.back() is the next input
            const int room = max_new - (int)out.size() - 1;
            auto td = clk::now();
            while (dr.seq_len(0) < L) {  // draft catch-up on accepted tokens it has not processed
                const int c = std::min(16, L - dr.seq_len(0));
                dr.verify_greedy(0, std::vector<int32_t>(ctx.begin() + dr.seq_len(0), ctx.begin() + dr.seq_len(0) + c));
            }
            std::vector<int32_t> d;
            int32_t cur = ctx.back();
            for (int j = 0; j < std::min(K, room); ++j) { cur = dr.decode_greedy(0, cur); d.push_back(cur); }
            p_draft += ms(td);
            std::vector<int32_t> rows{ctx.back()};
            rows.insert(rows.end(), d.begin(), d.end());
            auto tv = clk::now();
            const std::vector<int32_t> a = tgt.verify_greedy(0, rows);
            p_verify += ms(tv);
            int acc = 0;
            while (acc < (int)d.size() && d[acc] == a[acc] && !is_eos(d[acc])) ++acc;
            tgt.rollback(0, L + 1 + acc);
            dr.rollback(0, std::min(dr.seq_len(0), L + 1 + acc));
            if ((int)d.size() == K) ++hist[acc];  // full-length passes only (the last pass may be clipped by max_new)
            ++p_passes; p_acc += acc;
            for (int j = 0; j <= acc && (int)out.size() < max_new; ++j) {
                out.push_back(a[j]);
                ctx.push_back(a[j]);
                if (is_eos(a[j])) break;
            }
        }
        const double ts = ms(t0);
        const bool same = out == plain;
        identical += same; ++n_prompts;
        t_plain += tp; t_spec += ts; t_draft += p_draft; t_verify += p_verify; n_tok += (long)out.size(); passes += p_passes;
        n_dec += (long)out.size() - 1;  // both timers start after the first token (as lookup / draftspec count)
        printf("{\"prompt\": %ld, \"tokens\": %zu, \"plain_ms\": %.2f, \"spec_ms\": %.2f, \"passes\": %ld, \"accepted\": %ld, "
               "\"draft_ms\": %.2f, \"verify_ms\": %.2f, \"identical\": %s}\n", n_prompts - 1, out.size(), tp, ts, p_passes,
               p_acc, p_draft, p_verify, same ? "true" : "false");
    }
    printf("{\"summary\": true, \"K\": %d, \"prompts\": %ld, \"identical\": %ld, \"tokens\": %ld, \"plain_tok_s\": %.2f, "
           "\"spec_tok_s\": %.2f, \"speedup\": %.3f, \"passes\": %ld, \"draft_ms_per_pass\": %.3f, \"verify_ms_per_pass\": %.3f, "
           "\"hist\": [", K, n_prompts, identical, n_tok, n_dec / t_plain * 1e3, n_dec / t_spec * 1e3, t_plain / t_spec,
           passes, t_draft / passes, t_verify / passes);
    for (int i = 0; i <= K; ++i) printf("%s%ld", i ? ", " : "", hist[i]);
    printf("]}\n");
    return identical == n_prompts ? 0 : 1;
}

// detcheck model out.bin [K=8]: numerical determinism axes (results kept as numbers, not a boolean).
// Four synthetic prompts (240 tokens each, distinct); the last K tokens of each are evaluated by step() so every row's
// fp32 logits are compared. Prints one JSON line per comparison and writes the reference logits to out.bin (for the
// cross-process / cross-placement axes, compared by tools/detcheck_compare.py).
static int detcheck(const std::string& model, const std::string& out, int K) {
    const int NS = 4, LEN = 240;
    if (K < 1 || NS * K > 16) throw std::runtime_error("detcheck: 1 <= K <= 4 (4 prompts x K rows, step takes <= 16)");
    Engine eng(model, NS, test_max_len(), 512, 0, expert_gpu_mb());
    const int V = eng.config().vocab;
    std::vector<std::vector<int32_t>> P(NS);
    unsigned seed = 7;
    for (auto& p : P)
        for (int i = 0; i < LEN; ++i) { seed = seed * 1103515245u + 12345u; p.push_back((int32_t)(1000 + (seed >> 8) % 20000)); }
    auto head = [&](int s) { return std::vector<int32_t>(P[s].begin(), P[s].end() - K); };
    auto tail = [&](int s) { return std::vector<int32_t>(P[s].end() - K, P[s].end()); };
    auto cmp = [&](const char* axis, const std::vector<float>& a, const std::vector<float>& b, int rows) {
        double mx = 0;
        long nd = 0;
        int am = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = std::fabs((double)a[i] - b[i]);
            if (a[i] != b[i]) ++nd;
            mx = std::max(mx, d);
        }
        for (int r = 0; r < rows; ++r) {
            auto ia = std::max_element(a.begin() + (size_t)r * V, a.begin() + (size_t)(r + 1) * V) - a.begin();
            auto ib = std::max_element(b.begin() + (size_t)r * V, b.begin() + (size_t)(r + 1) * V) - b.begin();
            am += ia == ib;
        }
        // identical = the same bytes (-0 vs +0 and NaN payloads count); variant_fnv64 = digest of the variant's logits,
        // so a class-B axis can be shown to reproduce bit-exactly across processes (tools/determinism_matrix.py)
        const bool same = a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(float));
        printf("{\"axis\": \"%s\", \"identical\": %s, \"max_abs_diff\": %.6g, \"differing\": %ld, \"of\": %zu, \"argmax_agree\": \"%d/%d\", \"variant_fnv64\": \"%016llx\"}\n",
               axis, same ? "true" : "false", mx, nd, a.size(), am, rows,
               (unsigned long long)fnv1a64(b.data(), b.size() * sizeof(float)));
    };
    // reference: each prompt alone, prefill (default chunk) then one K-row step
    auto alone = [&](int s, int chunk) {
        eng.reset(s);
        eng.prefill(s, head(s), chunk);
        auto l = eng.step({{s, tail(s)}});
        return l;
    };
    std::vector<float> ref;
    for (int s = 0; s < NS; ++s) { auto l = alone(s, 512); ref.insert(ref.end(), l.begin(), l.end()); }
    FILE* f = checked_fopen(out, "wb");
    checked_fwrite(ref.data(), 4, ref.size(), f, "detcheck reference");
    checked_fclose(f, "detcheck reference");
    // 1. same process, repeated
    std::vector<float> rep;
    for (int s = 0; s < NS; ++s) { auto l = alone(s, 512); rep.insert(rep.end(), l.begin(), l.end()); }
    cmp("1_same_process_repeat", ref, rep, NS * K);
    // 3. batch size: the K rows one at a time (K one-row steps) vs one K-row step
    std::vector<float> one;
    for (int s = 0; s < NS; ++s) {
        eng.reset(s);
        eng.prefill(s, head(s));
        for (int32_t t : tail(s)) { auto l = eng.step({{s, {t}}}); one.insert(one.end(), l.begin(), l.end()); }
    }
    cmp("3_batch_size_K_rows_vs_1_row", ref, one, NS * K);
    // 4. request order / batch composition: all four prompts in one step, forward and reversed order
    for (int rev = 0; rev < 2; ++rev) {
        std::vector<std::pair<int, std::vector<int32_t>>> b;
        for (int s = 0; s < NS; ++s) { eng.reset(s); eng.prefill(s, head(s)); }
        for (int i = 0; i < NS; ++i) { const int s = rev ? NS - 1 - i : i; b.push_back({s, tail(s)}); }
        auto l = eng.step(b);
        std::vector<float> ordered(ref.size());
        for (int i = 0; i < NS; ++i) {
            const int s = rev ? NS - 1 - i : i;
            std::copy(l.begin() + (size_t)i * K * V, l.begin() + (size_t)(i + 1) * K * V, ordered.begin() + (size_t)s * K * V);
        }
        cmp(rev ? "4_batched_4_prompts_reversed_order" : "4_batched_4_prompts", ref, ordered, NS * K);
    }
    // 5a. dispatch: prefill in 16-row chunks (row-wise kernels) instead of 512-row (GEMM) - not expected bit-identical
    std::vector<float> c16;
    for (int s = 0; s < NS; ++s) { auto l = alone(s, 16); c16.insert(c16.end(), l.begin(), l.end()); }
    cmp("5a_prefill_chunk16_vs_chunk512", ref, c16, NS * K);
    // 6. serving state: the same prompt evaluated from slot NS-1-s (mirrored), every other slot holding another prompt
    std::vector<float> mir(ref.size());
    for (int s = 0; s < NS; ++s) {
        const int z = NS - 1 - s;
        for (int o = 0; o < NS; ++o) { eng.reset(o); if (o != z) eng.prefill(o, head((o + 1) % NS)); }
        eng.prefill(z, head(s));
        auto l = eng.step({{z, tail(s)}});
        std::copy(l.begin(), l.end(), mir.begin() + (size_t)s * K * V);
    }
    cmp("6_slot_mirrored_other_slots_busy", ref, mir, NS * K);
    // 7. context of OTHER rows: prompt s batched with rows whose contexts are 1.5x longer (other prompts extended)
    {
        std::vector<float> oth(ref.size());
        for (int s = 0; s < NS; ++s) {
            std::vector<std::pair<int, std::vector<int32_t>>> b;
            for (int o = 0; o < NS; ++o) {
                eng.reset(o);
                if (o == s) { eng.prefill(o, head(o)); continue; }
                auto lng = head(o);
                for (int i = 0; i < LEN / 2; ++i) lng.push_back(P[(o + 1) % NS][i]);
                eng.prefill(o, lng);
            }
            for (int o = 0; o < NS; ++o) b.push_back({o, tail(o)});
            auto l = eng.step(b);
            std::copy(l.begin() + (size_t)s * K * V, l.begin() + (size_t)(s + 1) * K * V, oth.begin() + (size_t)s * K * V);
        }
        cmp("7_other_rows_longer_contexts", ref, oth, NS * K);
    }
    // 5b. dispatch: eager instead of CUDA-graph replay
    eng.use_graphs = false;
    std::vector<float> eag;
    for (int s = 0; s < NS; ++s) { auto l = alone(s, 512); eag.insert(eag.end(), l.begin(), l.end()); }
    cmp("5b_eager_vs_graph", ref, eag, NS * K);
    return 0;
}

// detgen model out.txt [N=256]: greedy generation of N tokens for 4 users at once (serving path step_greedy), prompts =
// the first 4 x 240-token windows of CARTHAGE_BATCH_IDS (or synthetic); writes one line of tokens per user. Compared
// across processes / placements / thread counts by tools/determinism_matrix.py (first divergence position).
static int detgen(const std::string& model, const std::string& out, int N) {
    const int NS = 4, LEN = 240;
    Engine eng(model, NS, test_max_len(), 512, 0, expert_gpu_mb());
    std::vector<int32_t> ids;
    if (const char* fp = getenv("CARTHAGE_BATCH_IDS")) { std::ifstream fin(fp); for (int32_t t; fin >> t;) ids.push_back(t); }
    unsigned seed = 7;
    std::vector<std::vector<int32_t>> toks(NS);
    std::vector<std::pair<int, int32_t>> b;
    for (int s = 0; s < NS; ++s) {
        std::vector<int32_t> p;
        for (int i = 0; i < LEN; ++i) {
            seed = seed * 1103515245u + 12345u;
            p.push_back(ids.size() >= (size_t)NS * (LEN + 1) ? ids[(size_t)s * (LEN + 1) + i] : (int32_t)(1000 + (seed >> 8) % 20000));
        }
        eng.prefill(s, std::vector<int32_t>(p.begin(), p.end() - 1));
        b.push_back({s, p.back()});
    }
    uint64_t dig = 0xcbf29ce484222325ull;
    for (int i = 0; i < N; ++i) {
        auto nx = eng.step_greedy(b);
        if (gate_digest_on()) dig = eng.logits_digest(NS, dig);  // G1: every step's raw logits
        for (int s = 0; s < NS; ++s) { toks[s].push_back(nx[s]); b[s].second = nx[s]; }
    }
    FILE* f = checked_fopen(out, "w");
    for (auto& t : toks) { for (size_t i = 0; i < t.size(); ++i) fprintf(f, "%s%d", i ? " " : "", t[i]); fprintf(f, "\n"); }
    if (gate_digest_on()) fprintf(f, "logits_fnv64 %016llx\n", (unsigned long long)dig);
    fclose(f);
    return 0;
}

// detjoin model out.txt [N=128]: ROADMAP V2 staggered joins. Four users with the detgen prompts; reference = each user
// alone in its slot; staggered = user s joins the running batch at step 8 s (its prompt prefilled between two decode
// steps, as a server admits it) and user 1 leaves 40 steps after joining. Every user's greedy tokens (serving path,
// step_greedy) and fp32 logits per row (step) must equal its alone run. Prints one {"axis"...} line per check;
// "differing" counts mismatched tokens plus users whose logits bytes differ.
static int detjoin(const std::string& model, const std::string& out, int N) {
    const int NS = 4, LEN = 240, LEAVE = 40;
    if (N < LEAVE + 1) throw std::runtime_error("detjoin: N must exceed 40");
    Engine eng(model, NS, test_max_len(), 512, 0, expert_gpu_mb());
    const int V = eng.config().vocab;
    std::vector<int32_t> ids;
    if (const char* fp = getenv("CARTHAGE_BATCH_IDS")) { std::ifstream fin(fp); for (int32_t t; fin >> t;) ids.push_back(t); }
    std::vector<std::vector<int32_t>> P(NS);
    unsigned seed = 7;
    for (int s = 0; s < NS; ++s)
        for (int i = 0; i < LEN; ++i) {
            seed = seed * 1103515245u + 12345u;
            P[s].push_back(ids.size() >= (size_t)NS * (LEN + 1) ? ids[(size_t)s * (LEN + 1) + i] : (int32_t)(1000 + (seed >> 8) % 20000));
        }
    const int join[NS] = {0, 8, 16, 24};
    auto quota = [&](int s) { return s == 1 ? LEAVE : N; };  // tokens user s generates
    // greedy: tokens per user; logits: fp32 rows per user (one per generated token)
    auto run = [&](bool logits, bool staggered, std::vector<std::vector<int32_t>>& toks, std::vector<std::vector<float>>& lg) {
        toks.assign(NS, {});
        lg.assign(NS, {});
        std::vector<int32_t> last(NS);
        auto admit = [&](int s) {
            eng.reset(s);
            eng.prefill_kv(s, std::vector<int32_t>(P[s].begin(), P[s].end() - 1));
            last[s] = P[s].back();
        };
        // staggered: one shared clock; alone: each user on its own, the others' slots empty
        for (int solo = staggered ? -1 : 0; solo < (staggered ? 0 : NS); ++solo) {
            std::vector<bool> live(NS, false);
            for (int t = 0;; ++t) {
                for (int s = 0; s < NS; ++s)
                    if ((staggered ? join[s] == t : (s == solo && t == 0))) { admit(s); live[s] = true; }
                std::vector<int> rows;
                for (int s = 0; s < NS; ++s) if (live[s]) rows.push_back(s);
                if (rows.empty()) {
                    if (!staggered || t > join[NS - 1]) break;
                    continue;
                }
                if (logits) {
                    std::vector<std::pair<int, std::vector<int32_t>>> b;
                    for (int s : rows) b.push_back({s, {last[s]}});
                    auto l = eng.step(b);
                    for (size_t r = 0; r < rows.size(); ++r) {
                        const int s = rows[r];
                        const float* row = l.data() + r * V;
                        lg[s].insert(lg[s].end(), row, row + V);
                        last[s] = (int32_t)(std::max_element(row, row + V) - row);
                        toks[s].push_back(last[s]);
                    }
                } else {
                    std::vector<std::pair<int, int32_t>> b;
                    for (int s : rows) b.push_back({s, last[s]});
                    auto nx = eng.step_greedy(b);
                    for (size_t r = 0; r < rows.size(); ++r) { last[rows[r]] = nx[r]; toks[rows[r]].push_back(nx[r]); }
                }
                for (int s : rows) if ((int)toks[s].size() >= quota(s)) live[s] = false;
            }
        }
    };
    FILE* f = checked_fopen(out, "w");
    for (bool logits : {false, true}) {
        std::vector<std::vector<int32_t>> ta, ts;
        std::vector<std::vector<float>> la, ls;
        run(logits, false, ta, la);
        run(logits, true, ts, ls);
        long nd = 0;
        int first = -1;
        for (int s = 0; s < NS; ++s) {
            for (size_t i = 0; i < ta[s].size(); ++i)
                if (i >= ts[s].size() || ta[s][i] != ts[s][i]) { if (first < 0) first = (int)i; ++nd; }
            if (la[s].size() != ls[s].size() || memcmp(la[s].data(), ls[s].data(), la[s].size() * sizeof(float)) != 0)
                ++nd;  // logits: bytes, not values (-0 vs +0 counts)
            for (size_t i = 0; i < ts[s].size(); ++i) fprintf(f, "%s%d", i ? " " : "", ts[s][i]);
            fprintf(f, "\n");
        }
        // variant_fnv64: the staggered run's logits (or tokens), so processes can be compared with each other too
        uint64_t dig = 0xcbf29ce484222325ull;
        for (int s = 0; s < NS; ++s)
            dig = logits ? fnv1a64(ls[s].data(), ls[s].size() * sizeof(float), dig)
                         : fnv1a64(ts[s].data(), ts[s].size() * sizeof(int32_t), dig);
        printf("{\"axis\": \"%s\", \"identical\": %s, \"differing\": %ld, \"first_token_divergence\": %d, \"variant_fnv64\": \"%016llx\"}\n",
               logits ? "8_staggered_joins_logits" : "8_staggered_joins_greedy_tokens", nd ? "false" : "true", nd, first,
               (unsigned long long)dig);
    }
    fclose(f);
    return 0;
}

// greedydump model out.bin tokens.txt prompt_ids N:
// prefill prompt normally, then capture N single-row production decode passes.
// out.bin contains, for every decoded input row, the fp16 residual before layer
// 0 and after every layer: [N, layers+1, hidden].  tokens.txt contains N+1
// greedy IDs: tokens[i] is the input represented by dump row i and tokens[i+1]
// is that row's exact target-head argmax.  Unlike `dump`, this exercises the
// S=1 decode kernels rather than replaying the continuation as S=16 prefill.
static int greedydump(const std::string& model, const std::string& out, const std::string& token_out,
                      const std::string& prompt_csv, int N) {
    if (N < 1) throw std::runtime_error("greedydump: N must be positive");
    std::vector<int32_t> prompt;
    std::istringstream input(prompt_csv);
    for (std::string value; std::getline(input, value, ',');) {
        if (value.empty()) throw std::runtime_error("greedydump: empty prompt token");
        size_t used = 0;
        const long parsed = std::stol(value, &used);
        if (used != value.size() || parsed < 0 || parsed > INT32_MAX)
            throw std::runtime_error("greedydump: invalid prompt token");
        prompt.push_back((int32_t)parsed);
    }
    if (prompt.empty()) throw std::runtime_error("greedydump: empty prompt");
    Engine eng(model, 1, (int)prompt.size() + N + 8, 512, 0, expert_gpu_mb());
    // Hidden-state copies synchronize at every depth and therefore cannot be
    // executed while CUDA is capturing a graph.  Eager launch uses the same
    // production kernels; the Python harness independently requires every
    // emitted token to match the graph-backed w1 path.
    eng.use_graphs = false;
    int32_t current = argmax_host(eng.prefill(0, prompt));
    std::vector<int32_t> tokens;
    tokens.reserve((size_t)N + 1);
    eng.dump = checked_fopen(out, "wb");
    for (int i = 0; i < N; ++i) {
        tokens.push_back(current);
        current = eng.decode_greedy(0, current);
    }
    tokens.push_back(current);
    checked_fclose(eng.dump, "greedydump residual output");
    eng.dump = nullptr;
    FILE* tf = checked_fopen(token_out, "w");
    for (size_t i = 0; i < tokens.size(); ++i) fprintf(tf, "%s%d", i ? " " : "", tokens[i]);
    fprintf(tf, "\n");
    checked_fclose(tf, "greedydump token output");
    return 0;
}

// batchprof model B passes [out.txt]: serving decode with B concurrent users (distinct prompts, ctx CARTHAGE_CTX each, default 300),
// one token per user per pass via step_greedy; every pass timed (pass latency == per-user token latency); MoE timers.
static int batchprof(const std::string& model, int B, int passes, const char* out) {
    if (passes < 1) throw std::runtime_error("batchprof: passes >= 1");
    const char* LEN_env = getenv("CARTHAGE_CTX");
    const int LEN = LEN_env ? atoi(LEN_env) : 300;  // per-user context (default 300)
    if (!getenv("CARTHAGE_CTX")) fprintf(stderr, "batchprof: CARTHAGE_CTX unset, using the default context 300\n");
    Engine eng(model, B, test_max_len(), 512, 0, expert_gpu_mb());
    std::vector<std::pair<int, int32_t>> batch;
    // CARTHAGE_BATCH_IDS=file: realistic per-user contexts - user s gets tokens [s*(LEN+1), s*(LEN+1)+LEN) of the file
    // and its next token as the decode input; otherwise synthetic random-token prompts
    std::vector<int32_t> file_ids;
    if (const char* fp = getenv("CARTHAGE_BATCH_IDS")) {
        std::ifstream fin(fp);
        for (int32_t t; fin >> t;) file_ids.push_back(t);
        if ((int)file_ids.size() < B * (LEN + 1)) throw std::runtime_error("CARTHAGE_BATCH_IDS: not enough tokens");
    }
    unsigned seed = 11;
    for (int s = 0; s < B; ++s) {
        std::vector<int32_t> p;
        if (!file_ids.empty()) {
            p.assign(file_ids.begin() + (size_t)s * (LEN + 1), file_ids.begin() + (size_t)s * (LEN + 1) + LEN);
            batch.push_back({s, file_ids[(size_t)s * (LEN + 1) + LEN]});
        } else {
            for (int i = 0; i < LEN; ++i) { seed = seed * 1103515245u + 12345u; p.push_back((int32_t)(1000 + (seed >> 8) % 20000)); }
            batch.push_back({s, (int32_t)(1000 + 97 * s)});
        }
        eng.prefill(s, p);
    }
    for (int w = 0; w < 5; ++w) { eng.step_greedy(batch); for (int s = 0; s < B; ++s) eng.rollback(s, LEN); }
    FILE* f = out ? checked_fopen(out, "w") : nullptr;
    if (const char* rd = getenv("CARTHAGE_ROUTE_DUMP")) eng.route_dump = checked_fopen(rd, "wb");  // routing of the timed passes
    const double w0 = eng.moe_prof_[0], c0 = eng.moe_prof_[1];
    double tot = 0;
    const double t_start = std::chrono::duration<double, std::milli>(std::chrono::system_clock::now().time_since_epoch()).count();
    const bool detail = getenv("CARTHAGE_PASS_DETAIL") != nullptr;  // per pass: ms, CPU-expert ms, wall-clock start (epoch ms)
    for (int i = 0; i < passes; ++i) {
        const double c_before = eng.moe_prof_[1];
        const double ep = std::chrono::duration<double, std::milli>(std::chrono::system_clock::now().time_since_epoch()).count();
        const auto t0 = std::chrono::steady_clock::now();
        eng.step_greedy(batch);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        tot += ms;
        if (f && detail) fprintf(f, "%.4f %.4f %.3f\n", ms, eng.moe_prof_[1] - c_before, ep);
        else if (f) fprintf(f, "%.4f\n", ms);
        for (int s = 0; s < B; ++s) eng.rollback(s, LEN);
    }
    const double t_end = std::chrono::duration<double, std::milli>(std::chrono::system_clock::now().time_since_epoch()).count();
    if (f) fclose(f);
    if (eng.route_dump) checked_fclose(eng.route_dump, "route dump");
    fprintf(stderr, "{\"window_epoch_ms\": [%.1f, %.1f]}\n", t_start, t_end);
    printf("{\"B\": %d, \"max_len\": %d, \"pass_ms_mean\": %.4f, \"tok_s\": %.2f, \"moe_cpu_ms\": %.4f, \"moe_sync_wait_ms\": %.4f, "
           "\"vram_used_mib\": %.1f}\n", B, test_max_len(), tot / passes, B * 1000.0 * passes / tot, (eng.moe_prof_[1] - c0) / passes,
           (eng.moe_prof_[0] - w0) / passes, eng.vram_bytes() / 1048576.0);
    return 0;
}

// cpuexp model mode passes [route.bin]: the engine's CPU-expert decode work in isolation (v4 brief, Phase 4 A/B).
// Same Engine (same converted experts in the engine's 2 MB-aligned, huge-page, cudaHostRegister'ed layout), same
// cm_expert_accumulate, same OpenMP threads; NO GPU work between layer calls. mode:
//   replay  routing of a batchprof run (route.bin): per CPU MoE layer, union of experts ascending, rows per expert
//           exactly as Engine::moe_block (B = rows per record)
//   fixed   bwtest's call pattern on the engine's memory: the first CPUEXP_NE CPU experts (layer-major), CPUEXP_ROWS rows
//   split   bwtest's call pattern AND bwtest's memory: the same experts copied into separate 2 MB-aligned huge-page
//           buffers per tensor (as build/bwtest allocates them), same bytes
// env CPUEXP_NE (80), CPUEXP_ROWS (1), CPUEXP_GAP_US (0: sleep after each layer call in replay - idle CPU between
// layers as in the engine). Every pass timed (sum of expert calls only); logical bytes counted from W4Cpu shapes.
static int cpuexp(const std::string& model, const std::string& mode, int passes, const char* route) {
    if (passes < 1) throw std::runtime_error("cpuexp: passes >= 1");  // the median and means below need one pass
    Engine eng(model, 1, test_max_len(), 512, 0, expert_gpu_mb());
    const auto& cfg = eng.config();
    const int H = cfg.hidden, k = cfg.experts_per_tok;
    const auto& Ls = eng.layers();
    std::vector<int> moe;
    for (size_t i = 0; i < Ls.size(); ++i) if (Ls[i].router) moe.push_back((int)i);
    auto lin_bytes = [](const W4Cpu& L) { return (double)L.N * L.K / 2 + (double)L.N * (L.K / L.group) * 2 * (L.o ? 2 : 1); };  // NOLINT(bugprone-integer-division): whole groups
    auto ex_bytes = [&](const std::array<W4Cpu, 3>& P) { return lin_bytes(P[0]) + lin_bytes(P[1]) + lin_bytes(P[2]); };
    const char* NE_env = getenv("CPUEXP_NE");
    const int NE = NE_env ? atoi(NE_env) : 80;
    const char* R_env = getenv("CPUEXP_ROWS");
    const int R = R_env ? atoi(R_env) : 1;
    if (R < 1 || R > 16) throw std::runtime_error("cpuexp: CPUEXP_ROWS is 1..16 (h and out hold 16 rows)");
    const char* gap_us_env = getenv("CPUEXP_GAP_US");
    const int gap_us = gap_us_env ? atoi(gap_us_env) : 0;
    std::vector<float> h((size_t)16 * H), out((size_t)16 * H);
    unsigned seed = 7;
    for (auto& v : h) { seed = seed * 1103515245u + 12345u; v = ((seed >> 9) % 2001 - 1000) * 1e-4f; }
    std::vector<std::array<W4Cpu, 3>> fixed_ex;
    for (int li : moe)
        for (const auto& P : Ls[li].cpu_experts)
            if ((int)fixed_ex.size() < NE) fixed_ex.push_back(P);
    if (mode == "split") {
        auto big = [](size_t n) {
            void* p = nullptr;
            if (posix_memalign(&p, 2 << 20, n)) throw std::runtime_error("oom");
            madvise(p, n, MADV_HUGEPAGE);
            memset(p, 1, n);
            return p;
        };
        for (auto& P : fixed_ex)
            for (auto& L : P) {
                const size_t wb = (size_t)L.N * L.K / 2, sb = (size_t)L.N * (L.K / L.group) * 2;
                uint8_t* w = (uint8_t*)big(wb); memcpy(w, L.w, wb); L.w = w;
                uint16_t* s = (uint16_t*)big(sb); memcpy(s, L.s, sb); L.s = s;
                if (L.o) { uint16_t* o = (uint16_t*)big(sb); memcpy(o, L.o, sb); L.o = o; }
            }
    }
    // replay records: [M, k, M*k ids] per MoE layer call, layers in order (Engine::moe_block route_dump)
    std::vector<std::pair<int, std::vector<int32_t>>> rec;
    if (mode == "replay") {
        // the whole file, then its records: [M, k] then M*k ids, each count checked against what is left
        FILE* f = checked_fopen(route, "rb");
        std::vector<int32_t> all;
        int32_t chunk[4096];
        size_t got;
        do {  // a short read is the end (or an error): no read after it
            got = fread(chunk, 4, 4096, f);
            all.insert(all.end(), chunk, chunk + got);
        } while (got == 4096);
        fclose(f);
        int32_t last_k = -1;  // the experts per token of the last record (must be the model's k)
        for (size_t i = 0; i + 2 <= all.size();) {
            const int32_t M = all[i], rk = all[i + 1];
            if (M < 0 || rk < 0 || (size_t)M * (size_t)rk > all.size() - i - 2) break;  // a truncated or corrupt tail
            if (M > 16) throw std::runtime_error("cpuexp: a route record of more than 16 rows (h and out hold 16)");
            rec.push_back({M, std::vector<int32_t>(all.begin() + i + 2, all.begin() + i + 2 + (size_t)M * rk)});
            last_k = rk;
            i += 2 + (size_t)M * rk;
        }
        if (rec.size() < moe.size() || last_k != k) throw std::runtime_error("route dump does not match the model");
    }
    const char* rows_env = getenv("CARTHAGE_ROWS");  // as Engine::cpu_experts: 0 keeps the per-expert loop
    const bool rows_par = !(rows_env && !strcmp(rows_env, "0"));
    const size_t n_pass_rec = rec.size() / std::max<size_t>(1, moe.size());
    std::vector<double> ms, bytes;
    auto one_pass = [&](int p) {
        double t = 0, b = 0;
        if (mode == "replay") {
            const size_t base = (size_t)(p % n_pass_rec) * moe.size();
            for (size_t j = 0; j < moe.size(); ++j) {
                const auto& L = Ls[moe[j]];
                if (L.gpu_slot0 >= 0) continue;
                const int M = rec[base + j].first;
                const auto& ids = rec[base + j].second;
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<int> uni(ids.begin(), ids.end());
                std::sort(uni.begin(), uni.end());
                uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
                std::fill(out.begin(), out.begin() + (size_t)M * H, 0.f);
                std::vector<const W4Cpu*> ex;  // the rows function's arguments (Engine::cpu_experts, N5 G385)
                std::vector<int64_t> all_rows, off{0};
                std::vector<float> all_wts;
                for (int e : uni) {
                    std::vector<int64_t> rows;
                    std::vector<float> wts;
                    for (int r = 0; r < M; ++r)
                        for (int jj = 0; jj < k; ++jj)
                            if (ids[r * k + jj] == e) { rows.push_back(r); wts.push_back(0.25f); break; }
                    const auto& P = L.cpu_experts[e];
                    if (rows_par && M > 1) {
                        ex.insert(ex.end(), {&P[0], &P[1], &P[2]});
                        all_rows.insert(all_rows.end(), rows.begin(), rows.end());
                        all_wts.insert(all_wts.end(), wts.begin(), wts.end());
                        off.push_back((int64_t)all_rows.size());
                    } else {
                        cm_expert_accumulate(h.data(), H, rows.data(), (int64_t)rows.size(), wts.data(), P[0], P[1], P[2], out.data());
                    }
                    b += ex_bytes(P);
                }
                if (!ex.empty() && !cm_experts_accumulate_rows(h.data(), H, (int)uni.size(), ex.data(), all_rows.data(),
                                                               all_wts.data(), off.data(), out.data()))
                    throw std::runtime_error("cpuexp: the rows function refused the model's shapes");
                t += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (gap_us) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
            }
        } else {
            std::vector<int64_t> rows(R);
            std::vector<float> wts(R, 0.25f);
            for (int r = 0; r < R; ++r) rows[r] = r;
            const auto t0 = std::chrono::steady_clock::now();
            if (rows_par && R > 1) {  // layer-sized calls of 32 experts through the rows function
                std::vector<const W4Cpu*> ex;
                std::vector<int64_t> all_rows, off{0};
                std::vector<float> all_wts;
                for (size_t i = 0; i < fixed_ex.size(); ++i) {
                    const auto& P = fixed_ex[i];
                    ex.insert(ex.end(), {&P[0], &P[1], &P[2]});
                    all_rows.insert(all_rows.end(), rows.begin(), rows.end());
                    all_wts.insert(all_wts.end(), wts.begin(), wts.end());
                    off.push_back((int64_t)all_rows.size());
                    b += ex_bytes(P);
                    if (ex.size() == 96 || i + 1 == fixed_ex.size()) {
                        if (!cm_experts_accumulate_rows(h.data(), H, (int)(ex.size() / 3), ex.data(), all_rows.data(),
                                                        all_wts.data(), off.data(), out.data()))
                            throw std::runtime_error("cpuexp: the rows function refused the model's shapes");
                        ex.clear(); all_rows.clear(); all_wts.clear(); off.assign(1, 0);
                    }
                }
            } else
            for (const auto& P : fixed_ex) {
                cm_expert_accumulate(h.data(), H, rows.data(), R, wts.data(), P[0], P[1], P[2], out.data());
                b += ex_bytes(P);
            }
            t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        ms.push_back(t); bytes.push_back(b);
    };
    for (int w = 0; w < 5; ++w) one_pass(w);
    ms.clear(); bytes.clear();
    const double t_start = std::chrono::duration<double, std::milli>(std::chrono::system_clock::now().time_since_epoch()).count();
    for (int p = 0; p < passes; ++p) one_pass(p);
    const double t_end = std::chrono::duration<double, std::milli>(std::chrono::system_clock::now().time_since_epoch()).count();
    fprintf(stderr, "{\"window_epoch_ms\": [%.1f, %.1f]}\n", t_start, t_end);
    double tm = 0, tb = 0;
    for (size_t i = 0; i < ms.size(); ++i) { tm += ms[i]; tb += bytes[i]; }
    std::vector<double> sm = ms;  // one entry per pass, passes >= 1
    std::sort(sm.begin(), sm.end());
    // cppcheck-suppress containerOutOfBounds
    const double med = sm[sm.size() / 2];
    printf("{\"mode\": \"%s\", \"passes\": %d, \"expert_ms_mean\": %.4f, \"expert_ms_median\": %.4f, \"bytes_per_pass\": %.0f, "
           "\"gb_s\": %.3f, \"rows\": %d, \"ne\": %d, \"gap_us\": %d, \"group\": %d, \"sym\": %d}\n", mode.c_str(), passes, tm / passes,
           med, tb / passes, tb / tm / 1e6, mode == "replay" ? -1 : R, mode == "replay" ? -1 : (int)fixed_ex.size(),
           gap_us, cfg.moe_group, fixed_ex.empty() ? -1 : (fixed_ex[0][0].o ? 0 : 1));
    return 0;
}

// llscore model items.txt out.txt: quality measurement on the REAL execution path (placement via CARTHAGE_EXPERT_GPU_MB).
// items.txt: one item per line "ctx ids | continuation ids" (token ids, space separated). For each item: prefill all but the
// last context token, then step the last context token + continuation[:-1] in <= 16-row chunks; the log-softmax of each
// row scores the next continuation token. Output per line: sum log-prob, number of tokens, 1 if every continuation token
// is the greedy argmax (exact-match) else 0.
static int llscore(const std::string& model, const std::string& items, const std::string& out) {
    std::ifstream fin(items);
    if (!fin) throw std::runtime_error("cannot open " + items);  // before the output is truncated
    Engine eng(model, 1, test_max_len(), 512, 0, expert_gpu_mb());
    const int V = eng.config().vocab;
    const std::string tmp = out + ".tmp";  // round-2: a malformed line part-way never truncates an earlier output
    FILE* f = checked_fopen(tmp, "w");
    std::string line;
    while (std::getline(fin, line)) {
        const size_t bar = line.find('|');
        if (bar == std::string::npos) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;  // blank line
            throw std::runtime_error("llscore: item line without \"|\"");
        }
        std::vector<int32_t> ctx, cont;
        { std::istringstream a(line.substr(0, bar)); ctx = parse_ids(a, "llscore context"); }
        { std::istringstream b(line.substr(bar + 1)); cont = parse_ids(b, "llscore continuation"); }
        for (int32_t t : cont)  // the last one only indexes the scored row: the engine's token check never sees it
            if (t < 0 || t >= V) throw std::runtime_error("llscore: continuation token id out of range");
        if (ctx.empty() || cont.empty()) { fprintf(f, "nan 0 0\n"); continue; }
        eng.reset(0);
        if (ctx.size() > 1) eng.prefill(0, std::vector<int32_t>(ctx.begin(), ctx.end() - 1));
        std::vector<int32_t> feed{ctx.back()};
        feed.insert(feed.end(), cont.begin(), cont.end() - 1);
        double lp = 0;
        int all_greedy = 1;
        uint64_t dig = 0xcbf29ce484222325ull;
        for (size_t c0 = 0; c0 < feed.size(); c0 += 16) {
            std::vector<int32_t> chunk(feed.begin() + c0, feed.begin() + std::min(feed.size(), c0 + 16));
            auto lg = eng.step({{0, chunk}});
            if (gate_digest_on()) dig = fnv1a64(lg.data(), lg.size() * 4, dig);  // G1: the fp32 rows scored
            for (size_t r = 0; r < chunk.size(); ++r) {
                const float* row = lg.data() + r * (size_t)V;
                float mx = row[0];
                int am = 0;
                for (int v = 1; v < V; ++v) if (row[v] > mx) { mx = row[v]; am = v; }
                double se = 0;
                for (int v = 0; v < V; ++v) se += std::exp((double)row[v] - mx);
                const int32_t tgt = cont[c0 + r];
                // cppcheck-suppress invalidFunctionArg ; se >= 1: the argmax term is exp(0)
                lp += (double)row[tgt] - mx - std::log(se);
                if (am != tgt) all_greedy = 0;
            }
        }
        if (gate_digest_on()) fprintf(f, "%.6f %zu %d %016llx\n", lp, cont.size(), all_greedy, (unsigned long long)dig);
        else fprintf(f, "%.6f %zu %d\n", lp, cont.size(), all_greedy);
    }
    checked_fclose(f, "llscore output");
    if (std::rename(tmp.c_str(), out.c_str()) != 0) throw std::runtime_error("llscore: cannot rename " + tmp + " to " + out);
    return 0;
}

// prefillprof model S1,S2,... reps [chunk=512]: prompt (prefill) time on the real path for each prompt length (placement via
// CARTHAGE_EXPERT_GPU_MB). Tokens from CARTHAGE_BATCH_IDS (or synthetic); the slot is reset between repetitions; the median of
// reps timed runs after one warm-up is printed per length (and the minimum). The engine is built for passes of max(512, chunk) rows.
static int prefillprof(const std::string& model, const std::string& lens, int reps, int chunk) {
    std::vector<int> L;
    std::stringstream ss(lens);
    for (std::string t; std::getline(ss, t, ',');) {
        std::istringstream a(t);
        int v = 0;
        if (!(a >> v) || !(a >> std::ws).eof()) v = 0;  // "16junk" / outside int: invalid (atoi took a prefix, or UB)
        L.push_back(v);
    }
    if (L.empty() || reps < 1 || chunk < 1 || *std::min_element(L.begin(), L.end()) < 1 ||
        *std::max_element(L.begin(), L.end()) > INT_MAX - 8)
        throw std::runtime_error("prefillprof: non-empty lengths >= 1, reps >= 1, chunk >= 1");
    const int Lmax = *std::max_element(L.begin(), L.end());
    // the pass size under test is the engine's largest pass too (N5 G363: the MoE expert stream is paid per pass)
    Engine eng(model, 1, std::max(test_max_len(), Lmax + 8), std::max(512, chunk), 0, expert_gpu_mb());
    std::vector<int32_t> ids;
    if (const char* fp = getenv("CARTHAGE_BATCH_IDS")) { std::ifstream fin(fp); for (int32_t t; fin >> t;) ids.push_back(t); }
    unsigned seed = 3;
    while ((int)ids.size() < Lmax) { seed = seed * 1103515245u + 12345u; ids.push_back((int32_t)(1000 + (seed >> 8) % 20000)); }
    for (int S : L) {
        std::vector<int32_t> p(ids.begin(), ids.begin() + S);
        std::vector<double> t, ttft;
        int first_token = -1;  // every repetition must produce the same greedy token (else -2 is reported)
        uint64_t digest = 0;   // the last repetition's logits, bit for bit (pass sizes are compared by it, N5 G363)
        for (int r = 0; r <= reps; ++r) {
            eng.reset(0);
            CLI_CK(cudaDeviceSynchronize());
            const auto t0 = std::chrono::steady_clock::now();
            const auto logits = eng.prefill(0, p, chunk);
            CLI_CK(cudaDeviceSynchronize());
            const auto t1 = std::chrono::steady_clock::now();
            const int tok = argmax_host(logits);
            first_token = first_token == -1 ? tok : (first_token == tok ? tok : -2);
            digest = fnv1a64(logits.data(), logits.size() * sizeof(logits[0]));
            const auto t2 = std::chrono::steady_clock::now();
            if (r) {
                t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                ttft.push_back(std::chrono::duration<double, std::milli>(t2 - t0).count());
            }
        }
        std::sort(t.begin(), t.end());
        std::sort(ttft.begin(), ttft.end());
        printf("{\"S\": %d, \"chunk\": %d, \"prefill_ms_median\": %.4f, \"prefill_ms_min\": %.4f, "
               "\"ttft_ms_median\": %.4f, \"ttft_ms_min\": %.4f, \"reps\": %d, \"first_token\": %d, "
               "\"logits_fnv\": \"%016llx\"}\n",
               S, chunk, t[(t.size() - 1) / 2], t[0], ttft[(ttft.size() - 1) / 2], ttft[0], reps, first_token,
               (unsigned long long)digest);
    }
    return 0;
}

// servesim model trace.txt slots out.txt: trace-driven interactive serving on the real engine. trace lines:
// "arrival_ms prompt_len out_len". Scheduler (FCFS, deterministic): each iteration, if a request has arrived and a slot is
// free, admit it: prefill prompt[:-1] (blocking), then it joins the decode batch with its last prompt token; otherwise run
// one step_greedy pass over all active requests (each produces one token). The clock is the real elapsed time; if nothing
// is active the loop waits until the next arrival. Output per request: arrival, admit start, first token time, finish,
// tokens; plus every pass "P start_ms dur_ms batch" for inter-token latency. Prompts = consecutive windows of
// CARTHAGE_BATCH_IDS (or synthetic).
static int servesim(const std::string& model, const std::string& trace, int slots, const std::string& out) {
    struct Req { double arr; int plen, olen, slot = -1, done = 0; double admit = -1, first = -1, fin = -1; int32_t next = 0; };
    std::vector<Req> R;
    {
        std::ifstream f(trace);
        if (!f) throw std::runtime_error("cannot open " + trace);
        size_t n = 0;
        for (std::string line; std::getline(f, line);) {  // a malformed line used to end the trace silently
            std::istringstream l(line);
            Req r;
            ++n;
            if ((l >> std::ws).eof()) continue;
            if (!(l >> r.arr >> r.plen >> r.olen) || !(l >> std::ws).eof())
                throw std::runtime_error("servesim: trace line " + std::to_string(n) + " is not \"arrival_ms prompt_len out_len\"");
            R.push_back(r);
        }
        if (R.empty()) throw std::runtime_error("servesim: empty trace " + trace);
    }
    // admission is in file order, so arrivals must be sorted; prompt[:-1] is prefilled and out_len tokens are decoded
    for (size_t i = 0; i < R.size(); ++i)
        if (R[i].plen < 2 || R[i].olen < 1 || R[i].plen > (1 << 20) || R[i].olen > (1 << 20) ||  // round-2: no int overflow
            !(R[i].arr >= (i ? R[i - 1].arr : 0.0)))
            throw std::runtime_error("servesim: trace line " + std::to_string(i + 1) +
                                     ": need 2 <= prompt_len <= 2^20, 1 <= out_len <= 2^20, arrival_ms >= 0 and non-decreasing");
    int maxp = 0;
    for (auto& r : R) maxp = std::max(maxp, r.plen + r.olen);
    Engine eng(model, slots, std::max(test_max_len(), maxp + 8), 512, 0, expert_gpu_mb());
    std::vector<int32_t> ids;
    if (const char* fp = getenv("CARTHAGE_BATCH_IDS")) { std::ifstream fin(fp); for (int32_t t; fin >> t;) ids.push_back(t); }
    unsigned seed = 5;
    size_t need = 0;
    for (auto& r : R) need += r.plen;
    while (ids.size() < need) { seed = seed * 1103515245u + 12345u; ids.push_back((int32_t)(1000 + (seed >> 8) % 20000)); }
    std::vector<int> free_slots;
    for (int s = slots - 1; s >= 0; --s) free_slots.push_back(s);
    FILE* f = checked_fopen(out, "w");
    const auto T0 = std::chrono::steady_clock::now();
    auto now = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - T0).count(); };
    size_t nxt = 0, off = 0, finished = 0;
    std::vector<int> active;
    while (finished < R.size()) {
        if (nxt < R.size() && R[nxt].arr <= now() && !free_slots.empty()) {  // admit (prefill) the next arrived request
            Req& r = R[nxt];
            r.slot = free_slots.back(); free_slots.pop_back();
            std::vector<int32_t> p(ids.begin() + off, ids.begin() + off + r.plen); off += r.plen;
            r.admit = now();
            eng.reset(r.slot);
            eng.prefill(r.slot, std::vector<int32_t>(p.begin(), p.end() - 1));
            CLI_CK(cudaDeviceSynchronize());
            r.next = p.back();
            active.push_back((int)nxt);
            fprintf(f, "F %.3f %.3f %d\n", r.admit, now() - r.admit, r.plen);
            ++nxt;
            continue;
        }
        if (active.empty()) {  // idle until the next arrival
            while (nxt < R.size() && R[nxt].arr > now()) std::this_thread::sleep_for(std::chrono::microseconds(200));
            continue;
        }
        std::vector<std::pair<int, int32_t>> b;
        for (int i : active) b.push_back({R[i].slot, R[i].next});
        const double ps = now();
        auto toks = eng.step_greedy(b);
        const double pe = now();
        fprintf(f, "P %.3f %.3f %zu\n", ps, pe - ps, b.size());
        std::vector<int> still;
        for (size_t j = 0; j < active.size(); ++j) {
            Req& r = R[active[j]];
            r.next = toks[j];
            if (r.first < 0) r.first = pe;
            if (++r.done >= r.olen) { r.fin = pe; free_slots.push_back(r.slot); ++finished; }
            else still.push_back(active[j]);
        }
        active.swap(still);
    }
    for (size_t i = 0; i < R.size(); ++i)
        fprintf(f, "R %zu %.3f %.3f %.3f %.3f %d %d\n", i, R[i].arr, R[i].admit, R[i].first, R[i].fin, R[i].plen, R[i].olen);
    fclose(f);
    return 0;
}

// verify model.cbin: recompute the SHA-256 of the blob region (docs/FORMAT.md) and compare it with the header's
// blob_sha256. rc 0 match, 1 mismatch, 2 the file carries no checksum. Reads the file only (no GPU).
static int verify(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat sb;
    if (fstat(fd, &sb) != 0) { close(fd); throw std::runtime_error("cannot stat " + path); }
    const size_t fsize = sb.st_size;
    void* map = fsize ? mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    close(fd);
    if (map == MAP_FAILED) throw std::runtime_error("mmap failed");
    struct MapGuard { void* p; size_t n; ~MapGuard() { munmap(p, n); } } guard{map, fsize};
    const char* base = (const char*)map;
    if (fsize < 16 || memcmp(base, "CBIN0001", 8) != 0) throw std::runtime_error("not a .cbin v1 file");
    uint64_t hlen;
    memcpy(&hlen, base + 8, 8);
    if (hlen > fsize - 16) throw std::runtime_error("truncated .cbin header");
    const cj::Value h = cj::parse(std::string(base + 16, hlen));
    size_t blob_off = 16 + hlen;
    blob_off += (256 - blob_off % 256) % 256;
    if (blob_off > fsize) throw std::runtime_error("truncated .cbin file");
    if (!h.has("blob_sha256")) { printf("%s: no blob_sha256 (unverified)\n", path.c_str()); return 2; }
    const std::string want = h["blob_sha256"].s();
    carthage::Sha256 sha;
    sha.update(base + blob_off, fsize - blob_off);
    const std::string got = sha.hex();
    printf("%s: blob_sha256 %s %s\n", path.c_str(), got.c_str(), got == want ? "ok" : ("MISMATCH, header " + want).c_str());
    return got == want ? 0 : 1;
}

// moeblock model in.bin out.bin max_len max_rows expert_gpu_mb (N35 P9, tests/test_q35_moe.py; a qwen3_5_moe file
// under CARTHAGE_Q35_LAYOUT=1 only, any other family is refused): one engine over a script of MoE layer calls
// (Engine::debug_moe_layer). in: per call int32 layer, int32 rows, the rows' fp16 input [rows, H].
// out: per call int32 n, n int32 routed ids, n fp32 weights (n = rows * k, or 0 where the engine holds only a
// sub-chunk's), the block's fp16 output [rows, H]. One JSON object on stdout: the cache's counters, the bytes the
// engine asked its allocators for and each layer's host block digest.
static int moeblock(const char* model, const char* in_path, const char* out_path, int max_len, int max_rows,
                    double mb) {
    Engine eng(model, 1, max_len, max_rows, 0, mb);
    if (const char* rd = getenv("CARTHAGE_ROUTE_DUMP")) eng.route_dump = checked_fopen(rd, "wb");
    const std::string in = slurp(in_path);
    const size_t H = (size_t)eng.config().hidden;
    FILE* out = checked_fopen(out_path, "wb");
    std::vector<int> layers;
    for (size_t at = 0; at < in.size();) {
        int32_t hd[2];
        if (in.size() - at < 8) throw std::runtime_error("moeblock: truncated call header");
        memcpy(hd, in.data() + at, 8);
        at += 8;
        if (hd[1] < 1 || (in.size() - at) / (2 * H) < (size_t)hd[1])
            throw std::runtime_error("moeblock: truncated rows");
        std::vector<uint16_t> rows((size_t)hd[1] * H);
        memcpy(rows.data(), in.data() + at, rows.size() * 2);
        at += rows.size() * 2;
        const Engine::MoeDebug r = eng.debug_moe_layer(hd[0], rows, hd[1]);
        const int32_t n = (int32_t)r.ids.size();
        if (fwrite(&n, 4, 1, out) != 1 || fwrite(r.ids.data(), 4, r.ids.size(), out) != r.ids.size() ||
            fwrite(r.w.data(), 4, r.w.size(), out) != r.w.size() ||
            fwrite(r.y.data(), 2, r.y.size(), out) != r.y.size())
            throw std::runtime_error("moeblock: short write");
        if (std::find(layers.begin(), layers.end(), hd[0]) == layers.end()) layers.push_back(hd[0]);
    }
    checked_fclose(out, "moeblock output");
    if (eng.route_dump) checked_fclose(eng.route_dump, "route dump");
    std::sort(layers.begin(), layers.end());
    long long c[3];
    eng.ne1_counters(c);
    printf("{\"ne1\": [%lld, %lld, %lld], \"expert_alloc\": [", c[0], c[1], c[2]);
    const std::vector<size_t>& al = eng.expert_alloc_bytes();
    for (size_t i = 0; i < al.size(); ++i) printf("%s%zu", i ? ", " : "", al[i]);
    printf("], \"host_expert_bytes\": %zu, \"expert_fnv64\": [", eng.host_expert_bytes());
    for (size_t i = 0; i < layers.size(); ++i)
        printf("%s\"%016llx\"", i ? ", " : "", (unsigned long long)eng.expert_block_fnv(layers[i]));
    printf("]}\n");
    return 0;
}

// dnmix model slots max_len rows script out (N35 P8, tests/test_q35_deltanet_in.py, tests/test_q35_deltanet.py): Gated
// DeltaNet mixers driven one call at a time, on inputs the test chooses (forward runs the same mixer). rows = the engine's largest
// pass (up to 16: one launch for the qkv | z pair; above, the two projections apart). The script is int32 records:
//   1 layer n slot[n], then n * hidden fp16: the mixer of `layer` on n normed rows (a slot's rows are its next tokens)
//   2 slot: reset the slot
// Each mixer call appends to `out`, raw: the mixer's output [n, hidden], the qkv and z projections and the gated
// norm's output (fp16); beta, decay, q | k | v after the conv, S^T q (fp32); then the layer's S and conv window of
// every slot (fp32).
static int dnmix(const char* model, int slots, int max_len, int rows, const char* script, const char* out) {
    Engine eng(model, slots, max_len, rows, 0, 0.0);
    std::ifstream in(script, std::ios::binary);
    std::ofstream of(out, std::ios::binary);
    if (!in || !of) throw std::runtime_error("dnmix: cannot open the script or the output");
    const auto put = [&](const auto& v) { of.write((const char*)v.data(), (std::streamsize)(v.size() * sizeof(v[0]))); };
    const auto take = [&](auto& v) {
        in.read((char*)v.data(), (std::streamsize)(v.size() * sizeof(v[0])));
        if (!in) throw std::runtime_error("dnmix: truncated script");
    };
    const size_t H = eng.config().hidden;
    int32_t op = 0;
    while (in.read((char*)&op, 4)) {
        std::vector<int32_t> a(op == 1 ? 2 : 1);
        take(a);
        if (op == 2) { eng.reset(a[0]); continue; }
        if (op != 1 || a[1] < 1 || a[1] > rows) throw std::runtime_error("dnmix: bad record");
        std::vector<int32_t> sl(a[1]);
        take(sl);
        std::vector<__half> h(sl.size() * H);
        take(h);
        const Engine::DnDebug d = eng.dn_debug(a[0], std::vector<int>(sl.begin(), sl.end()), h);
        put(d.y); put(d.pre); put(d.z); put(d.o); put(d.beta); put(d.decay); put(d.c); put(d.out);
        for (const bool window : {false, true})
            for (int s = 0; s < slots; ++s) put(eng.dn_get(a[0], s, window));
    }
    if (in.gcount() != 0) throw std::runtime_error(std::string("dnmix: truncated record header at the end of ") + script);
    of.flush();
    if (!of) throw std::runtime_error("dnmix: failed to write the output");
    return 0;
}

// Profiling subcommands historically default to context 300, unlike decodebench's explicit context: keep the default
// (scripts depend on it) but never silently - a profile at an unintended context is not the measured configuration.
// layout model slots max_len (N35 P6, tests/test_q35_layout.py): the engine's own accounting of its per-layer buffers
// (K, V, DeltaNet state and conv window: bytes, 0 where a layer has none), then a fixed script on rollback, reset and
// kv_digest, one JSON object on stdout. A refusal is reported as its message, "ok" otherwise.
static int layout(const char* model, int slots, int max_len) {
    Engine eng(model, slots, max_len, 16, 0, 0.0);
    const std::vector<Engine::LayerBytes> lb = eng.layer_bytes();
    const auto list = [&](const char* key, size_t Engine::LayerBytes::* f) {
        printf("\"%s\": [", key);
        for (size_t i = 0; i < lb.size(); ++i) printf("%s%zu", i ? ", " : "", lb[i].*f);
        printf("], ");
    };
    printf("{");
    list("k_bytes", &Engine::LayerBytes::k);
    list("v_bytes", &Engine::LayerBytes::v);
    list("state_bytes", &Engine::LayerBytes::state);
    list("window_bytes", &Engine::LayerBytes::window);
    printf("\"kv_pos_bytes\": %zu, \"arena_bytes\": %zu, ", eng.kv_position_bytes(), eng.arena_bytes());
    printf("\"dn_scratch_bytes\": [");  // P8: the DeltaNet mixer's scratch, in allocation order
    for (size_t i = 0; i < eng.dn_scratch_bytes().size(); ++i) printf("%s%zu", i ? ", " : "", eng.dn_scratch_bytes()[i]);
    printf("], ");
    std::vector<int> dn;  // the layers with recurrent state
    for (size_t i = 0; i < lb.size(); ++i)
        if (lb[i].state) dn.push_back((int)i);
    const uint64_t seed = 0xcbf29ce484222325ull;
    const auto digest = [&](const char* key) { printf("\"%s\": \"%016llx\", ", key, (unsigned long long)eng.kv_digest(seed)); };
    const auto attempt = [&](const char* key, const std::function<void()>& f) {
        std::string msg = "ok";
        try { f(); } catch (const std::exception& e) { msg = e.what(); }
        for (char& ch : msg)
            if (ch == '"' || ch == '\\' || (unsigned char)ch < 0x20) ch = ' ';
        printf("\"%s\": \"%s\", ", key, msg.c_str());
    };
    const auto count = [&](const char* key, float want, bool equal) {  // per slot, over its state and windows
        printf("\"%s\": [", key);
        for (int sl = 0; sl < slots; ++sl) {
            long long n = 0;
            for (int li : dn)
                for (const bool window : {false, true})
                    for (float v : eng.dn_get(li, sl, window)) n += (v == want) == equal;
            printf("%s%lld", sl ? ", " : "", n);
        }
        printf("], ");
    };
    const auto nonzero = [&](const char* key) { count(key, 0.f, false); };
    // every family: the digest of the zeroed buffers at length 0 and at length 5 (an MoE engine with one slot
    // digests its committed rows, the others every byte); after a pass: at the end
    digest("digest0");
    eng.debug_set_len(0, 5);
    digest("digest_len5");
    eng.debug_set_len(0, 0);
    if (!dn.empty()) {  // one float of the last slot's state, then of its window, in the last DeltaNet layer
        for (const bool window : {false, true}) {
            std::vector<float> v = eng.dn_get(dn.back(), slots - 1, window);
            v.back() = 1.f;
            eng.dn_set(dn.back(), slots - 1, window, v);
            digest(window ? "digest_window" : "digest_state");
            v.back() = 0.f;
            eng.dn_set(dn.back(), slots - 1, window, v);
        }
        digest("digest_restored");
    }
    for (int sl = 0; sl < slots; ++sl) {  // every slot: 5 positions and a state of ones
        eng.rollback(sl, 0);
        eng.debug_set_len(sl, 5);
        for (int li : dn)
            for (const bool window : {false, true})
                eng.dn_set(li, sl, window, std::vector<float>(eng.dn_get(li, sl, window).size(), 1.f));
    }
    attempt("rollback_mid", [&] { eng.rollback(0, 3); });
    printf("\"len_after_mid\": %d, ", eng.seq_len(0));
    nonzero("nonzero_after_mid");
    attempt("rollback_len", [&] { eng.rollback(0, eng.seq_len(0)); });
    nonzero("nonzero_after_len");
    attempt("rollback_zero", [&] { eng.rollback(0, 0); });
    printf("\"len_after_zero\": %d, ", eng.seq_len(0));
    nonzero("nonzero_after_zero");
    count("ones_after_zero", 1.f, true);  // the other slots: every float still the 1 written above
    for (int sl = 0; sl < slots; ++sl) eng.reset(sl);
    nonzero("nonzero_after_reset");
    for (int li : dn)  // a dirty state at length 0: rollback(slot, 0) zeroes it all the same
        for (const bool window : {false, true})
            eng.dn_set(li, 0, window, std::vector<float>(eng.dn_get(li, 0, window).size(), 1.f));
    nonzero("nonzero_dirty_at_zero");
    attempt("rollback_dirty", [&] { eng.rollback(0, 0); });
    nonzero("nonzero_after_dirty_rollback");
    if (!dn.empty()) digest("digest_end");
    // last, on the zeroed slot: a pass leaves K / V rows that no rollback clears (the length governs them), so the
    // digests above are of buffers no pass has written
    attempt("forward", [&] { (void)eng.prefill(0, {1, 2, 3}, 16); });
    printf("\"len_after_forward\": %d, ", eng.seq_len(0));
    digest("digest_after_forward");
    // P11: the next rows (refused by name on a slot a failed pass tore, or past max_len), one row more, then the
    // first pass again on the reset slot (tests/test_native_q35_tiny.py: CARTHAGE_TEST_FAULT, MAX_LEN 5)
    nonzero("nonzero_after_forward");
    attempt("forward_again", [&] { (void)eng.prefill(0, {4, 5}, 16); });
    printf("\"len_after_again\": %d, ", eng.seq_len(0));
    digest("digest_after_again");
    attempt("forward_over", [&] { (void)eng.prefill(0, {6}, 16); });
    printf("\"len_after_over\": %d, ", eng.seq_len(0));
    digest("digest_after_over");
    eng.reset(0);
    attempt("forward_reset", [&] { (void)eng.prefill(0, {1, 2, 3}, 16); });
    printf("\"len_after_reset\": %d, ", eng.seq_len(0));
    digest("digest_after_reset");
    printf("\"slots\": %d}\n", slots);
    return 0;
}

// snapshots model max_len [chunk [slots]] (N35 stage 6 P1, tests/test_q35_snapshots.py): a recurrent model's slots
// driven one command a line, on the current slot (0 until T); every command, refused or not, prints one JSON line
// {"cmd", "msg" ("ok" or the refusal), "len" (the current slot's)}:
//   T s       the current slot = s
//   P ids     the rows appended (cut at their absolute multiples of chunk); "tok": the last row's argmax
//   D n       n greedy tokens, the first fed the slot's last argmax; "tok": the n tokens
//   S k [f]   Engine::state_save into snapshot k, page-locked (with the length and the last argmax); f: written raw
//   L k       Engine::rollback(slot, k's length, k's block): the restore; "idle": the compute stream had nothing
//             queued right after the call returned or threw (cudaStreamQuery)
//   N save|load  state_save / state_load on a pageable buffer (refused by name)
//   H ms      a host function sleeping ms queued on the compute stream (work ahead of the next command's copies);
//             each owns its duration;  J: the compute stream synchronised, "waited_ms" its wall time
//   U save|load  state_save / state_load on a block registered (cudaHostRegister) on its first page only (refused)
//   W f       the dn_get buffers of every DeltaNet layer (S, then the window), raw, in the block's order
//   R n       Engine::rollback(slot, n) without a state;  Z: Engine::reset(slot);  B: "bytes", Engine::state_bytes()
//   K         "kv": Engine::kv_digest
// N35 stage 6 P2 (tests/test_q35_grid_snapshots.py): Q 1|0  Engine::set_grid_snapshots;  A n|off  set_stop_after;
//   F ids  the same rows through Engine::prefill_kv (no logits read-back);  E  take only;  Y  wait_grid_snapshots,
//   then take. P, F, E and Y report "idle" (the compute stream had nothing queued right after the call, before the
//   records are taken), "pending" (grid_snapshots_pending after the take); P also "stopped" (with "stop_layer",
//   or "tok" and "logits", the fnv1a64 of the last row's fp32 logits),
//   Engine::prefill_stop_layer: N35 stage 6 P4); C ms ids, the P of ids with Engine::set_stop on a flag another
//   thread sets after ms milliseconds (N35 stage 6 P4: the real cancel), "stopped", "stop_layer" and "ms" (the
//   prefill's wall time); and "snaps", the
//   snapshots the take returned (take_grid_snapshots: this call's or an earlier one's, kept by this driver in order,
//   refused calls included): [{"i": index, "pos", "fnv": fnv1a64 of the block}];  B also "staging"
//   (snapshot_staging_bytes), "waits" (grid_snapshot_waits) and "free" (free staging blocks);  X i f  record i's
//   block written raw to f ("-": not written), with its identity: "i", "pos", "slot", "grid", "gen", "epoch", "hash", "ids_fnv", "n_ids"
static void CUDART_CB snapshots_sleep(void* ms) {  // owns ms: one immutable duration per queued callback
    const std::unique_ptr<const int> own(static_cast<const int*>(ms));
    std::this_thread::sleep_for(std::chrono::milliseconds(*own));
}

static int snapshots(const char* model, int max_len, int chunk, int slots) {
    if (chunk < 1 || slots < 1) throw std::runtime_error("snapshots: chunk >= 1, slots >= 1");
    std::unique_ptr<Engine> own;
    try {  // a failed load reports the staging blocks it left allocated (tests/test_q35_grid_snapshots.py, round 4)
        own = std::make_unique<Engine>(model, slots, max_len, 512, 0, expert_gpu_mb());
    } catch (const std::exception& e) {
        std::string m = e.what();
        for (char& ch : m)
            if (ch == '"' || ch == '\\' || (unsigned char)ch < 0x20) ch = ' ';
        printf("{\"load_error\": \"%s\", \"live_staging\": %ld}\n", m.c_str(), Engine::live_snapshot_blocks());
        fflush(stdout);
        return 1;
    }
    Engine& eng = *own;
    struct PinnedFree { void operator()(char* p) const { (void)cudaFreeHost(p); } };
    struct Snap { int len = 0; int32_t last = 0; std::unique_ptr<char, PinnedFree> block; };
    std::map<int, Snap> snaps;
    std::vector<Engine::GridSnap> grid;  // every P's grid snapshots, in order (X i)
    std::vector<int32_t> last(slots, 0);
    int slot = 0;
    const auto word = [](std::istringstream& a, const char* what) {
        std::string w;
        if (!(a >> w)) throw std::runtime_error(std::string(what) + ": missing");
        return w;
    };
    const auto write = [](const std::string& path, const void* p, size_t n) {
        FILE* f = checked_fopen(path.c_str(), "wb");
        checked_fwrite(p, 1, n, f, "snapshots block");
        checked_fclose(f, "snapshots block");
    };
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream a(line);
        std::string cmd, extra, msg = "ok";
        a >> cmd;
        try {
            if (cmd == "T") {
                const int s = parse_int(word(a, "snapshots T s").c_str(), "snapshots T s");
                eng.check_slot(s);
                slot = s;
            } else if (cmd == "P") {
                const std::vector<int32_t> ids = parse_ids(a, "snapshots");
                const std::vector<float> lg = eng.prefill(slot, ids, chunk, eng.seq_len(slot) > 0);
                if (eng.prefill_stopped()) {
                    extra = ", \"stopped\": true, \"stop_layer\": " + std::to_string(eng.prefill_stop_layer());
                } else {
                    last[slot] = argmax_host(lg);
                    char h[24];
                    snprintf(h, sizeof h, "%016llx", (unsigned long long)fnv1a64(lg.data(), lg.size() * sizeof(float)));
                    extra = ", \"stopped\": false, \"tok\": " + std::to_string(last[slot]) + ", \"logits\": \"" + h + "\"";
                }
            } else if (cmd == "C") {
                const int ms = parse_int(word(a, "snapshots C ms").c_str(), "snapshots C ms");
                const std::vector<int32_t> ids = parse_ids(a, "snapshots");
                std::atomic<bool> flag{false};
                std::mutex mu;
                std::condition_variable cv;
                bool done = false;
                std::thread setter([&] {
                    std::unique_lock<std::mutex> l(mu);
                    if (!cv.wait_for(l, std::chrono::milliseconds(ms), [&] { return done; })) flag = true;
                });
                struct Join {  // the setter ended and the flag detached on every exit
                    Engine& e;
                    std::mutex& mu;
                    std::condition_variable& cv;
                    bool& done;
                    std::thread& t;
                    ~Join() {
                        {
                            const std::lock_guard<std::mutex> l(mu);
                            done = true;
                        }
                        cv.notify_all();
                        t.join();
                        e.set_stop(nullptr);
                    }
                } join{eng, mu, cv, done, setter};
                eng.set_stop(&flag);
                const auto t0 = std::chrono::steady_clock::now();
                (void)eng.prefill(slot, ids, chunk, eng.seq_len(slot) > 0);
                const double w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                extra = std::string(", \"stopped\": ") + (eng.prefill_stopped() ? "true" : "false") +
                        ", \"stop_layer\": " + std::to_string(eng.prefill_stop_layer()) + ", \"ms\": " +
                        std::to_string(w);
            } else if (cmd == "F") {
                eng.prefill_kv(slot, parse_ids(a, "snapshots"), chunk, eng.seq_len(slot) > 0);
            } else if (cmd == "E" || cmd == "Y") {
                // the take (and Y's wait) below, after the report's idle check
            } else if (cmd == "Q") {
                eng.set_grid_snapshots(parse_int(word(a, "snapshots Q 0|1").c_str(), "snapshots Q 0|1") != 0);
            } else if (cmd == "A") {
                const std::string w = word(a, "snapshots A n|off");
                eng.set_stop_after(w == "off" ? -1 : parse_int(w.c_str(), "snapshots A n"));
            } else if (cmd == "X") {
                const size_t i = (size_t)parse_int(word(a, "snapshots X i").c_str(), "snapshots X i");
                const Engine::GridSnap& r = grid.at(i);
                const std::string path = word(a, "snapshots X file");
                if (path != "-") write(path, r.state.data(), r.state.size());
                char h[2][24];
                snprintf(h[0], sizeof h[0], "%016llx", (unsigned long long)r.hash);
                snprintf(h[1], sizeof h[1], "%016llx", (unsigned long long)fnv1a64(r.ids.data(), r.ids.size() * 4));
                extra = ", \"i\": " + std::to_string(i) + ", \"pos\": " + std::to_string(r.pos) + ", \"slot\": " +
                        std::to_string(r.slot) + ", \"grid\": " + std::to_string(r.grid) + ", \"gen\": " +
                        std::to_string(r.gen) + ", \"epoch\": " + std::to_string(r.kv_epoch) + ", \"hash\": \"" +
                        h[0] + "\", \"ids_fnv\": \"" + h[1] + "\", \"n_ids\": " + std::to_string(r.ids.size());
            } else if (cmd == "D") {
                const int n = parse_int(word(a, "snapshots D n").c_str(), "snapshots D n");
                extra = ", \"tok\": [";
                for (int i = 0; i < n; ++i) {
                    last[slot] = eng.decode_greedy(slot, last[slot]);
                    extra += (i ? ", " : "") + std::to_string(last[slot]);
                }
                extra += "]";
            } else if (cmd == "S") {
                const int k = parse_int(word(a, "snapshots k").c_str(), "snapshots k");
                Snap& s = snaps[k];
                if (!s.block) {
                    void* p = nullptr;
                    if (cudaMallocHost(&p, eng.state_bytes()) != cudaSuccess)
                        throw std::runtime_error("snapshots: cudaMallocHost failed");
                    s.block.reset(static_cast<char*>(p));
                }
                eng.state_save(slot, s.block.get());
                s.len = eng.seq_len(slot);
                s.last = last[slot];
                std::string path;
                if (a >> path) write(path, s.block.get(), eng.state_bytes());
            } else if (cmd == "L") {
                const int k = parse_int(word(a, "snapshots k").c_str(), "snapshots k");
                const Snap& s = snaps.at(k);
                try {
                    eng.rollback(slot, s.len, s.block.get());
                } catch (const std::exception&) {
                    extra = cudaStreamQuery(eng.debug_stream()) == cudaSuccess ? "true" : "false";
                    throw;
                }
                last[slot] = s.last;
                extra = cudaStreamQuery(eng.debug_stream()) == cudaSuccess ? "true" : "false";
            } else if (cmd == "N") {
                std::vector<char> pageable(eng.state_bytes());
                if (word(a, "snapshots N save|load") == "save") eng.state_save(slot, pageable.data());
                else eng.state_load(slot, pageable.data());
            } else if (cmd == "H") {
                auto ms = std::make_unique<int>(parse_int(word(a, "snapshots H ms").c_str(), "snapshots H ms"));
                CLI_CK(cudaLaunchHostFunc(eng.debug_stream(), snapshots_sleep, ms.get()));
                [[maybe_unused]] const int* const queued = ms.release();  // the callback frees it
            } else if (cmd == "J") {
                const auto t0 = std::chrono::steady_clock::now();
                CLI_CK(cudaStreamSynchronize(eng.debug_stream()));
                const double w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                extra = ", \"waited_ms\": " + std::to_string((long long)w);
            } else if (cmd == "U") {
                const size_t page = (size_t)sysconf(_SC_PAGESIZE), n = (eng.state_bytes() + page - 1) / page * page;
                if (n < 2 * page) throw std::runtime_error("snapshots U: the block fits one page");
                void* raw = nullptr;
                if (posix_memalign(&raw, page, n) != 0) throw std::runtime_error("snapshots U: posix_memalign failed");
                const std::unique_ptr<void, void (*)(void*)> buf(raw, std::free);
                CLI_CK(cudaHostRegister(raw, page, cudaHostRegisterDefault));
                std::string err;
                try {
                    if (word(a, "snapshots U save|load") == "save") eng.state_save(slot, raw);
                    else eng.state_load(slot, raw);
                } catch (const std::exception& e) {
                    err = e.what();
                }
                CLI_CK(cudaHostUnregister(raw));
                if (!err.empty()) throw std::runtime_error(err);
            } else if (cmd == "W") {
                std::vector<char> all;
                for (size_t li = 0; li < eng.layer_bytes().size(); ++li)
                    if (eng.layer_bytes()[li].state)
                        for (const bool window : {false, true}) {
                            const std::vector<float> v = eng.dn_get((int)li, slot, window);
                            all.insert(all.end(), (const char*)v.data(), (const char*)(v.data() + v.size()));
                        }
                write(word(a, "snapshots W file"), all.data(), all.size());
            } else if (cmd == "R") {
                eng.rollback(slot, parse_int(word(a, "snapshots R n").c_str(), "snapshots R n"));
            } else if (cmd == "Z") {
                eng.reset(slot);
            } else if (cmd == "B") {
                extra = ", \"bytes\": " + std::to_string(eng.state_bytes()) + ", \"staging\": " +
                        std::to_string(eng.snapshot_staging_bytes()) + ", \"waits\": " +
                        std::to_string(eng.grid_snapshot_waits()) + ", \"free\": " +
                        std::to_string(eng.grid_snapshot_free_blocks());
            } else if (cmd == "K") {
                char h[24];
                snprintf(h, sizeof h, "%016llx", (unsigned long long)eng.kv_digest(0xcbf29ce484222325ull));
                extra = std::string(", \"kv\": \"") + h + "\"";
            } else {
                throw std::runtime_error("snapshots: unknown command " + cmd);
            }
        } catch (const std::exception& e) {
            msg = e.what();
            if (cmd != "L") extra.clear();
        }
        if (cmd == "L") extra = extra.empty() ? std::string() : ", \"idle\": " + extra;
        if (cmd == "P" || cmd == "F" || cmd == "E" || cmd == "Y") {  // what the call left, refused or not
            const bool idle = cudaStreamQuery(eng.debug_stream()) == cudaSuccess;
            extra += std::string(", \"idle\": ") + (idle ? "true" : "false");
            std::string list;
            std::vector<Engine::GridSnap> taken;
            try {  // a take that throws (a failed copy out of staging) is reported like a refused command
                if (cmd == "Y") eng.wait_grid_snapshots();
                taken = eng.take_grid_snapshots();
            } catch (const std::exception& e) {
                msg = e.what();
            }
            extra += ", \"pending\": " + std::to_string(eng.grid_snapshots_pending());
            for (Engine::GridSnap& r : taken) {
                char h[24];
                snprintf(h, sizeof h, "%016llx", (unsigned long long)fnv1a64(r.state.data(), r.state.size()));
                list += std::string(list.empty() ? "" : ", ") + "{\"i\": " + std::to_string(grid.size()) +
                        ", \"pos\": " + std::to_string(r.pos) + ", \"fnv\": \"" + h + "\"}";
                grid.push_back(std::move(r));
            }
            extra += ", \"snaps\": [" + list + "]";
        }
        for (std::string* t : {&cmd, &msg})
            for (char& ch : *t)
                if (ch == '"' || ch == '\\' || (unsigned char)ch < 0x20) ch = ' ';
        printf("{\"cmd\": \"%s\", \"msg\": \"%s\", \"len\": %d%s}\n", cmd.c_str(), msg.c_str(), eng.seq_len(slot),
               extra.c_str());
        fflush(stdout);
    }
    CLI_CK(cudaStreamSynchronize(eng.debug_stream()));  // an H left queued ends before the engine
    return 0;
}

static int context_arg(int argc, char** argv, int i, const char* cmd) {
    if (argc > i) return atoi(argv[i]);
    fprintf(stderr, "%s: no context given, using the default 300 (pass it explicitly to profile another context)\n", cmd);
    return 300;
}

// attnlayer model slots max_len case out (N35 P7, tests/test_q35_attention.py): qwen3_5_moe attention layers on given
// stream rows, through Engine::debug_attention. The case file is a list of calls, each four int32 (layer, slot, first
// position, count of fp16 values) then the rows [count / hidden, hidden]; out receives per call the gated attention,
// o's output and the stream after the residual add, raw fp16. Calls run in order on one engine (the cache persists).
static int attnlayer(const char* model, int slots, int max_len, const char* case_path, const char* out_path) {
    Engine eng(model, slots, max_len, 64, 0, 0.0);
    std::ifstream in(case_path, std::ios::binary);
    std::ofstream out(out_path, std::ios::binary);
    if (!in || !out) throw std::runtime_error("attnlayer: cannot open the case or the output file");
    int32_t head[4];
    int calls = 0;
    while (in.read(reinterpret_cast<char*>(head), sizeof head)) {
        if (head[3] <= 0) throw std::runtime_error("attnlayer: a call without rows");
        std::vector<uint16_t> x((size_t)head[3]);
        if (!in.read(reinterpret_cast<char*>(x.data()), (std::streamsize)(x.size() * 2)))
            throw std::runtime_error("attnlayer: truncated case file");
        const Engine::AttentionRows r = eng.debug_attention(head[0], head[1], head[2], x);
        for (const std::vector<uint16_t>* v : {&r.att, &r.y, &r.x})
            out.write(reinterpret_cast<const char*>(v->data()), (std::streamsize)(v->size() * 2));
        ++calls;
    }
    if (in.gcount() != 0)  // G593 l: a tail shorter than a call header read as the end of the file
        throw std::runtime_error(std::string("attnlayer: truncated call header at the end of ") + case_path);
    out.close();
    if (!out) throw std::runtime_error("attnlayer: write failed");
    printf("{\"calls\": %d}\n", calls);
    return 0;
}

int main(int argc, char** argv) {
    carthage::eager_modules();  // N5 G539: before the first CUDA call (and kept across hwtune's re-exec)
    carthage::hwtune_apply(argv);  // HWT1b: L0 OpenMP settings for a direct run (one-shot re-exec)
    try {
        if (argc >= 3 && !strcmp(argv[1], "verify")) return verify(argv[2]);
        if (argc >= 4 && !strcmp(argv[1], "test")) return test(argv[2], argv[3]);
        if (argc >= 4 && !strcmp(argv[1], "chunkcheck")) return chunkcheck(argv[2], argv[3]);
        if (argc >= 5 && !strcmp(argv[1], "layout")) return layout(argv[2], parse_int(argv[3], "layout slots"), parse_int(argv[4], "layout max_len"));
        if (argc >= 7 && !strcmp(argv[1], "attnlayer"))
            return attnlayer(argv[2], parse_int(argv[3], "attnlayer slots"), parse_int(argv[4], "attnlayer max_len"),
                             argv[5], argv[6]);
        if (argc >= 8 && !strcmp(argv[1], "moeblock"))
            return moeblock(argv[2], argv[3], argv[4], parse_int(argv[5], "moeblock max_len"),
                            parse_int(argv[6], "moeblock max_rows"),
                            std::max(0.0, parse_num(argv[7], "moeblock expert_gpu_mb")));
        if (argc >= 8 && !strcmp(argv[1], "dnmix"))
            return dnmix(argv[2], parse_int(argv[3], "dnmix slots"), parse_int(argv[4], "dnmix max_len"),
                         parse_int(argv[5], "dnmix rows"), argv[6], argv[7]);
        if (argc >= 3 && !strcmp(argv[1], "rowcost")) return rowcost(argv[2], context_arg(argc, argv, 3, "rowcost"));
        if (argc >= 5 && !strcmp(argv[1], "routedump")) {  // routedump model ids.txt out.bin: 16-row decode-path passes
            Engine eng(argv[2], 1, test_max_len(), 512, 0, expert_gpu_mb());
            std::ifstream f(argv[3]);
            std::vector<int32_t> ids;
            for (int32_t t; f >> t;) ids.push_back(t);
            eng.route_dump = checked_fopen(argv[4], "wb");
            const int win = test_max_len() - 8;  // independent windows of the context length
            if (win < 1) throw std::runtime_error("routedump: CARTHAGE_MAX_LEN must exceed 8");
            for (size_t s0 = 0; s0 + win <= ids.size(); s0 += win) {
                eng.prefill(0, std::vector<int32_t>(ids.begin() + s0, ids.begin() + s0 + win), 16);
                eng.rollback(0, 0);
            }
            checked_fclose(eng.route_dump, "route dump");
            return 0;
        }
        if (argc >= 4 && !strcmp(argv[1], "plan")) {  // plan model rows [long]: N5 H28's launch plan (JSON on stdout)
            Engine eng(argv[2], 1, test_max_len(), 512, 0, expert_gpu_mb());
            fputs(eng.launch_plan(atoi(argv[3]), argc > 4 && !strcmp(argv[4], "long")).c_str(), stdout);
            return 0;
        }
        if (argc >= 4 && !strcmp(argv[1], "vprof")) return vprof(argv[2], atoi(argv[3]), argc > 4 ? atoi(argv[4]) : 50,
                                                                argc > 5 && !strcmp(argv[5], "distinct"),
                                                                context_arg(argc, argv, 6, "vprof"));
        if (argc >= 5 && !strcmp(argv[1], "draftspec"))
            return draftspec(argv[2], argv[3], argv[4], argc > 5 ? atoi(argv[5]) : 8, argc > 6 ? atoi(argv[6]) != 0 : true,
                             argc > 7 ? atoi(argv[7]) : 256);
        if (argc >= 6 && !strcmp(argv[1], "specfixed"))
            return specfixed(argv[2], argv[3], argv[4], atoi(argv[5]), argc > 6 ? atoi(argv[6]) : 128);
        if (argc >= 5 && !strcmp(argv[1], "cpuexp")) return cpuexp(argv[2], argv[3], atoi(argv[4]), argc > 5 ? argv[5] : nullptr);
        if (argc >= 5 && !strcmp(argv[1], "batchprof")) return batchprof(argv[2], atoi(argv[3]), atoi(argv[4]), argc > 5 ? argv[5] : nullptr);
        if (argc >= 5 && !strcmp(argv[1], "prefillprof"))
            return prefillprof(argv[2], argv[3], atoi(argv[4]), argc > 5 ? atoi(argv[5]) : 512);
        if (argc >= 6 && !strcmp(argv[1], "servesim")) return servesim(argv[2], argv[3], atoi(argv[4]), argv[5]);
        if (argc >= 5 && !strcmp(argv[1], "llscore")) return llscore(argv[2], argv[3], argv[4]);
        if (argc >= 4 && !strcmp(argv[1], "detgen")) return detgen(argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 256);
        if (argc >= 7 && !strcmp(argv[1], "greedydump"))
            return greedydump(argv[2], argv[3], argv[4], argv[5], atoi(argv[6]));
        if (argc >= 4 && !strcmp(argv[1], "detjoin")) return detjoin(argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 128);
        if (argc >= 4 && !strcmp(argv[1], "detcheck")) return detcheck(argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 4);
        if (argc >= 4 && !strcmp(argv[1], "lookup"))
            return lookup(argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 8, argc > 5 ? atoi(argv[5]) : 3,
                          argc > 6 ? atoi(argv[6]) : 256);
        if (argc >= 5 && !strcmp(argv[1], "dump")) {  // dump model.cbin out.bin id,id,... [chunk] (16 rows a pass unless given; no graphs)
            const std::vector<int32_t> ids = parse_id_list(argv[4], "dump ids");  // before the load (G593 l)
            const int chunk = argc > 5 ? parse_int(argv[5], "dump chunk") : 16;
            Engine eng(argv[2], 1, test_max_len(), 512, 0, expert_gpu_mb());
            eng.use_graphs = false;
            eng.dump = checked_fopen(argv[3], "wb");
            std::vector<float> lg = eng.prefill(0, ids, chunk);
            checked_fwrite(lg.data(), 4, lg.size(), eng.dump, "dump logits");  // after the fp16 hidden-state records
            checked_fclose(eng.dump, "dump output");
            eng.dump = nullptr;
            return 0;
        }
        if (argc >= 5 && !strcmp(argv[1], "qdump")) {  // qdump model.cbin out.a8dq id,id,...
            if (setenv("CARTHAGE_QUANT_DUMP", argv[3], 1)) throw std::runtime_error("qdump: setenv failed");
            const std::vector<int32_t> ids = parse_id_list(argv[4], "qdump ids");
            Engine eng(argv[2], 1, test_max_len(), 512, 0, expert_gpu_mb());
            eng.use_graphs = false;
            (void)eng.prefill(0, ids, 16);
            return 0;
        }
        if (argc >= 4 && !strcmp(argv[1], "tfscore")) return tfscore(argv[2], atoi(argv[3]), argc > 4 ? atoi(argv[4]) : 2048);
        if (argc >= 5 && !strcmp(argv[1], "tfdump"))
            return tfdump(argv[2], argv[3], parse_int(argv[4], "tfdump max_len"),
                          argc >= 6 ? parse_int(argv[5], "tfdump chunk") : 512);
        if (argc >= 4 && !strcmp(argv[1], "snapshots"))
            return snapshots(argv[2], parse_int(argv[3], "snapshots max_len"),
                             argc >= 5 ? parse_int(argv[4], "snapshots chunk") : 512,
                             argc >= 6 ? parse_int(argv[5], "snapshots slots") : 1);
        if (argc >= 5 && !strcmp(argv[1], "session"))
            return session(argv[2], parse_int(argv[3], "session n_slots"), parse_int(argv[4], "session max_len"),
                           argc >= 6 ? parse_int(argv[5], "session chunk") : 512);
        if (argc >= 6 && (!strcmp(argv[1], "w1") || !strcmp(argv[1], "w2")))
            return harness(argv[1], argv[2], argv[3], atoi(argv[4]), atoi(argv[5]));
        if (argc >= 3 && !strcmp(argv[1], "bench"))
            return bench(argv[2], argc > 3 ? parse_int(argv[3], "bench pp") : 512,
                         argc > 4 ? parse_int(argv[4], "bench tg") : 128);
        if (argc >= 5 && !strcmp(argv[1], "decodebench"))
            return decodebench(argv[2], atoi(argv[3]), atoi(argv[4]), argc > 5 ? atoi(argv[5]) : 5);
        if (argc >= 5 && !strcmp(argv[1], "decodeprof"))
            return decodeprof(argv[2], atoi(argv[3]), atoi(argv[4]));
        fprintf(stderr, "usage: %s verify model.cbin | test model.cbin oracle_prefix | bench model.cbin [pp] [tg]\n", argv[0]);
        return 2;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
