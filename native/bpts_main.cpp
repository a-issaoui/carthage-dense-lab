#include <iostream>
// carthage-bpts: Bit-Plane Tiered Speculation on a 7B model (docs/BPTS_NATIVE.md).
//   carthage-bpts test  model.cbin oracle_prefix   verify model vs the Python W4 engine's greedy tokens
//   carthage-bpts bench model.cbin oracle_prefix [tokens]   plain vs K = 1..4 on the oracle's prompts
//   carthage-bpts multi model.cbin prompts.json users K tokens [check]   multi-user BPTS, JSON on stdout
//   carthage-bpts ppllong model.cbin windows.txt W [score]   long-context NLL of each window's last score tokens
//   carthage-bpts kvtest model.cbin MAX_LEN   N5 G208 test driver: JSON commands on stdin, one JSON reply per line
//   carthage-bpts kvprobe model.cbin   N5 G208 H.2 Q2: the KV8V family facts of this GPU and model (JSON)
#include "engine_bpts.h"
#include "bpts_score.h"
#include "digest.h"
#include "json.h"
#include "hwtune.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <sys/resource.h>

#include <type_traits>

using namespace carthage;

static double lo_cache_mb() {  // VRAM for cached low planes (CARTHAGE_LO_CACHE_MB, default 240; N5 G119)
    const char* e = getenv("CARTHAGE_LO_CACHE_MB");
    return e ? atof(e) : 240.0;  // round-2 C3: the certified LO cache (= the served default); 0 changed the numerics
}

static void stream_layers_env(BptsEngine& e) {  // PCIe tier (CARTHAGE_STREAM_LAYERS, default 0)
    const char* v = getenv("CARTHAGE_STREAM_LAYERS");
    if (v) fprintf(stderr, "PCIe-streamed layers: %d (VRAM-cached %d)\n", e.set_stream_layers(atoi(v)), e.cached_layers);
}

static std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

static std::vector<std::vector<int32_t>> prompts_of(const cj::Value& o) {
    std::vector<std::vector<int32_t>> out;
    for (auto& c : o["cases"].arr) {
        std::vector<int32_t> p;
        for (auto& t : c["prompt"].arr) p.push_back((int32_t)t.i());
        out.push_back(p);
    }
    return out;
}

static int test(const std::string& model, const std::string& oracle) {
    const cj::Value o = cj::parse(slurp(oracle + ".json"));
    const std::string blob = slurp(oracle + ".f32");
    const float* ref = (const float*)blob.data();
    BptsEngine eng(model, 2048, 0, lo_cache_mb());
    stream_layers_env(eng);
    const int V = eng.vocab();
    auto prompts = prompts_of(o);
    int ok_all = 1;
    for (size_t ci = 0; ci < prompts.size(); ++ci) {
        const cj::Value& c = o["cases"][ci];
        eng.reset();
        std::vector<float> lg = eng.prefill(prompts[ci]);
        const float* r = ref + (size_t)c["prefill_logits"].i() * V;
        float maxd = 0;
        int am = 0, ar = 0;
        for (int i = 0; i < V; ++i) {
            maxd = std::fmax(maxd, std::fabs(lg[i] - r[i]));
            if (lg[i] > lg[am]) am = i;
            if (r[i] > r[ar]) ar = i;
        }
        std::vector<int32_t> expect;
        for (auto& t : c["tokens"].arr) expect.push_back((int32_t)t.i());
        const int n = (int)expect.size();
        std::vector<int32_t> plain = eng.generate_plain(prompts[ci], n);
        std::vector<int32_t> spec = eng.generate(prompts[ci], n, 3);
        auto first_diff = [&](const std::vector<int32_t>& a) {
            for (size_t i = 0; i < std::min(a.size(), expect.size()); ++i) if (a[i] != expect[i]) return (int)i;
            return a.size() == expect.size() ? -1 : (int)std::min(a.size(), expect.size());
        };
        const int dp = first_diff(plain), ds = first_diff(spec);
        const bool spec_eq_plain = spec == plain;
        printf("case %zu (%zu prompt tokens): prefill argmax %s, max |logit diff| %.3f vs the Python W4 engine; "
               "plain greedy %s; speculative (K=3) %s, == plain: %s\n", ci, prompts[ci].size(),
               am == ar ? "equal" : "DIFFERENT", maxd,
               dp < 0 ? "identical to oracle" : ("differs from oracle at " + std::to_string(dp)).c_str(),
               ds < 0 ? "identical to oracle" : ("differs from oracle at " + std::to_string(ds)).c_str(),
               spec_eq_plain ? "yes" : "NO");
        ok_all &= am == ar && spec_eq_plain;
    }
    printf(ok_all ? "PASS: speculative output == plain verify-model output on every case\n" : "FAIL\n");
    return ok_all ? 0 : 1;
}

// Phase 3 harness (docs/phase3/PROTOCOL.md section 4); timing only, the engine is unchanged.
// session model K max_len: persistent process; stdin lines "G n id id ..." -> one JSON line {"t": [...], "tok": [...]}
// with the steady_clock time of each token's host arrival (from the stream() callback), measured from the call.
// EOS is ignored (the eos list is cleared) so exactly n tokens are produced. K = 0: verification model, 1 token/pass.
struct SessionRec {
    std::chrono::steady_clock::time_point t0;
    std::vector<double> t;
    std::vector<int32_t> tok;
    int n;
};
static bool session_cb(int32_t token, void* user) {
    auto* r = static_cast<SessionRec*>(user);
    r->t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - r->t0).count());
    r->tok.push_back(token);
    return (int)r->tok.size() < r->n;
}
// CARTHAGE_PREFIX_REUSE (AG1-PC, results/step5/PREREG_AG1PC.md; opt-in): keep the KV of the longest common token
// prefix of the previous request (same engine, same absolute positions) and prefill only the rest. "prompt": reuse
// only positions the previous request PREFILLED; "full": also its generated tokens (verify-path KV). Unset: reset.
static int prefix_mode() {
    const char* e = getenv("CARTHAGE_PREFIX_REUSE");
    if (!e || !*e || !strcmp(e, "off")) return 0;
    if (!strcmp(e, "prompt")) return 1;
    if (!strcmp(e, "full")) return 2;
    throw std::runtime_error("CARTHAGE_PREFIX_REUSE: off | prompt | full");
}

// "prompt" mode reuses whole prefill chunks only: keep rounded down to a multiple of PREFILL_CHUNK. Every reused row
// was then computed in a full chunk, and the new prefill starts on the same chunk boundary as a fresh prefill, so
// each row meets the same kernel (qlinear switches GEMV <= 16 rows / GEMM above; an unaligned keep re-prefilled a
// 1-row tail with GEMV that a fresh run computed inside a 256-row GEMM chunk: max |dlogit| ~0.3, tokens diverged).
static int aligned(int keep) { return keep / BptsEngine::PREFILL_CHUNK * BptsEngine::PREFILL_CHUNK; }

// "T k ids...": prefill ids[0..k) with the session's prefix reuse rule (keep = lcp vs hist), then verify the forced
// continuation ids[k..] in 4-row passes (the K = 3 decoding pass shape). Prints, per forced position, the forced
// token's log-probability, the top-1 id and the top-1 - top-2 margin: a numerical trace of the cached state along
// the whole continuation, comparable across reuse modes even when greedy tokens never diverge. Row 0 = prefill.
static void teacher(BptsEngine& eng, std::istringstream& a, int k, int reuse, std::vector<int32_t>& hist, int max_len) {
    std::vector<int32_t> ids;
    for (int32_t t; a >> t;) ids.push_back(t);
    if (k < 1 || k >= (int)ids.size() || (int)ids.size() + 16 > max_len) throw std::runtime_error("session: bad T");
    int keep = 0;
    if (reuse) {
        const int lim = std::min((int)hist.size(), std::min(eng.seq_len(), k - 1));
        while (keep < lim && hist[keep] == ids[keep]) ++keep;
        if (reuse == 1) keep = aligned(keep);
    }
    hist.clear();
    if (keep == 0) eng.reset(); else eng.rollback(keep);
    const int V = eng.vocab();
    std::vector<float> lg = eng.prefill(std::vector<int32_t>(ids.begin() + keep, ids.begin() + k));
    std::vector<std::vector<float>> rows{lg};
    for (int s = k; s < (int)ids.size() - 1; s += 4) {  // row for position j predicts ids[j + 1]
        const int e = std::min((int)ids.size() - 1, s + 4);
        std::vector<float> v = eng.verify(std::vector<int32_t>(ids.begin() + s, ids.begin() + e));
        for (int i = 0; i < e - s; ++i) rows.emplace_back(v.begin() + (size_t)i * V, v.begin() + (size_t)(i + 1) * V);
    }
    printf("{\"lcp\": %d, \"lp\": [", keep);
    std::string top, mar;
    for (size_t r = 0; r < rows.size(); ++r) {
        const std::vector<float>& x = rows[r];
        int b = 0, b2 = -1;
        for (int i = 1; i < V; ++i) if (x[i] > x[b]) b = i;
        for (int i = 0; i < V; ++i) if (i != b && (b2 < 0 || x[i] > x[b2])) b2 = i;
        double mx = x[b], z = 0;
        for (int i = 0; i < V; ++i) z += std::exp((double)x[i] - mx);
        const int tgt = ids[k + r];
        printf("%s%.6f", r ? ", " : "", (double)x[tgt] - mx - std::log(z));
        top += (r ? ", " : "") + std::to_string(b);
        char buf[32];
        snprintf(buf, sizeof buf, "%s%.5f", r ? ", " : "", (double)(x[b] - x[b2]));
        mar += buf;
    }
    printf("], \"top\": [%s], \"margin\": [%s]}\n", top.c_str(), mar.c_str());
    fflush(stdout);
    if (reuse) {
        hist = ids;
        if (reuse == 1) hist.resize(k);
        if ((int)hist.size() > eng.seq_len()) hist.resize(eng.seq_len());
    }
}

static int session(const std::string& model, int K, int max_len) {
    BptsEngine eng(model, max_len, 0, lo_cache_mb());
    stream_layers_env(eng);
    eng.eos.clear();
    const int reuse = prefix_mode();
    std::vector<int32_t> hist;  // the token at every KV position 0 .. seq_len-1 that may be reused
    // CARTHAGE_SESSION_DEBUG=<dir> (AG1-PC): per request, the prefill (first-token) logits -> <dir>/req_<i>.f32 and
    // the speculation counters on the output line
    const char* dbg = getenv("CARTHAGE_SESSION_DEBUG");
    std::vector<float> plog;
    if (dbg && *dbg) eng.prefill_logits_out = &plog;
    else dbg = nullptr;
    int req = 0;
    printf("READY\n");
    fflush(stdout);
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream a(line);
        std::string cmd;
        SessionRec r;
        a >> cmd >> r.n;
        if (cmd == "T") {  // AG1-PC teacher-forced probe: T k ids... (prompt = first k ids, the rest forced)
            teacher(eng, a, r.n, reuse, hist, max_len);
            continue;
        }
        if (cmd != "G" || r.n < 1) throw std::runtime_error("session: expected 'G n ids...'");
        std::vector<int32_t> ids;
        for (int32_t t; a >> t;) ids.push_back(t);
        if (ids.empty() || (int)ids.size() + r.n + 16 > max_len) throw std::runtime_error("session: bad prompt length");
        r.t0 = std::chrono::steady_clock::now();
        if (!reuse && !dbg) {
            eng.stream(ids, r.n, K, 0.f, 1.f, 0, session_cb, &r, nullptr);
        } else {
            int keep = 0;
            if (reuse) {
                const int lim = std::min((int)hist.size(), std::min(eng.seq_len(), (int)ids.size() - 1));
                while (keep < lim && hist[keep] == ids[keep]) ++keep;
                if (reuse == 1) keep = aligned(keep);
            }
            hist.clear();  // an exception below leaves no reusable state
            BptsStats st;
            eng.stream(ids, r.n, K, 0.f, 1.f, 0, session_cb, &r, &st, keep);
            if (reuse) {
                hist = ids;
                if (reuse == 2) hist.insert(hist.end(), r.tok.begin(), r.tok.end());
                if ((int)hist.size() > eng.seq_len()) hist.resize(eng.seq_len());  // tokens without KV (the last emitted)
                if (reuse == 1 && (int)hist.size() > (int)ids.size()) hist.resize(ids.size());
            }
            if (dbg) {
                const std::string f = std::string(dbg) + "/req_" + std::to_string(req) + ".f32";
                FILE* fp = fopen(f.c_str(), "wb");
                if (!fp || fwrite(plog.data(), 4, plog.size(), fp) != plog.size()) throw std::runtime_error("debug: " + f);
                fclose(fp);
            }
            printf("{\"lcp\": %d, \"prefill_ms\": %.3f, \"drafted\": %ld, \"accepted\": %ld, \"passes\": %ld, ", keep,
                   st.prefill_ms, st.drafted, st.accepted, st.passes);
        }
        ++req;
        printf(reuse || dbg ? "\"t\": [" : "{\"t\": [");
        for (size_t i = 0; i < r.t.size(); ++i) printf("%s%.6f", i ? ", " : "", r.t[i]);
        printf("], \"tok\": [");
        for (size_t i = 0; i < r.tok.size(); ++i) printf("%s%d", i ? ", " : "", r.tok[i]);
        if (gate_digest_on()) printf("], \"logits_fnv64\": \"%016llx\"}\n", (unsigned long long)eng.logits_digest());
        else printf("]}\n");
        fflush(stdout);
    }
    return 0;
}

// ---- N5 G208 stage 1: the KV8V test driver (FIXES G242; the protocol is tests/test_bpts_kv8v_engine.py's docstring) ----
static std::string jstr(const std::string& x) {  // a JSON string literal
    std::string o = "\"";
    for (unsigned char c : x) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    return o + "\"";
}
static std::string hex(const void* p, size_t n) {
    static const char* d = "0123456789abcdef";
    std::string o;
    for (size_t i = 0; i < n; ++i) { const unsigned b = ((const uint8_t*)p)[i]; o += d[b >> 4]; o += d[b & 15]; }
    return o;
}
static std::string hex64(uint64_t v) { char b[24]; snprintf(b, sizeof b, "%016llx", (unsigned long long)v); return b; }
static int i32(const cj::Value& t, const char* what) {  // kvtest: a JSON integer that must fit int, refused before use
    const long long x = t.i();
    if (x < INT32_MIN || x > INT32_MAX) throw std::runtime_error(std::string("kvtest: ") + what + " " + std::to_string(x) + " out of range");
    return (int)x;
}
static std::vector<int32_t> ids_of(const cj::Value& c) {
    std::vector<int32_t> v;
    for (const cj::Value& t : c["ids"].arr) {
        const int x = i32(t, "token id");
        if (x < 0) throw std::runtime_error("kvtest: token id " + std::to_string(x) + " out of range");
        v.push_back(x);
    }
    return v;
}
template <class T> static std::string jlist(const std::vector<T>& v, bool quote = false) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        o += i ? ", " : "";
        if constexpr (std::is_same<T, std::string>::value) o += quote ? jstr(v[i]) : v[i];
        else o += std::to_string(v[i]);
    }
    return o + "]";
}

static int kvtest(const std::string& model, int max_len) {
    BptsEngine eng(model, max_len, 0, lo_cache_mb());
    stream_layers_env(eng);
    eng.eos.clear();
    eng.capture_pre_rope(true);  // kvdump's pre-RoPE rows (T-PF, design round 5 #4)
    const int V = eng.vocab();
    printf("READY\n");
    fflush(stdout);
    auto argmaxes = [&](const std::vector<float>& lg) {
        std::vector<int> am;
        for (size_t r = 0; r * V < lg.size(); ++r)
            am.push_back((int)(std::max_element(lg.begin() + r * V, lg.begin() + (r + 1) * V) - (lg.begin() + r * V)));
        return am;
    };
    for (std::string line; std::getline(std::cin, line);) {
        if (line.empty()) continue;
        std::string out;
        try {
            const cj::Value c = cj::parse(line);
            const std::string op = c["op"].s();
            const std::string len = ", \"len\": ";
            if (op == "prefill" || op == "prefill_verify" || op == "verify") {
                const std::vector<int32_t> ids = ids_of(c);
                std::vector<float> lg;
                try {
                    lg = op == "prefill" ? eng.prefill(ids) : op == "verify" ? eng.verify(ids) : eng.prefill_verify(ids);
                } catch (const std::exception& e) {
                    out = "{\"ok\": false, \"err\": " + jstr(e.what()) + len + std::to_string(eng.seq_len()) + "}";
                }
                if (out.empty() && c.has("dump")) {  // N5 G274: the logits rows as raw float32 (tests compare values)
                    FILE* f = fopen(c["dump"].s().c_str(), "wb");
                    bool ok = f && fwrite(lg.data(), 4, lg.size(), f) == lg.size();
                    if (f) ok = fclose(f) == 0 && ok;  // a delayed write error surfaces at the close
                    if (!ok) throw std::runtime_error("kvtest: cannot write " + c["dump"].s());
                }
                if (out.empty())
                    out = "{\"ok\": true" + len + std::to_string(eng.seq_len()) + ", \"argmax\": " + jlist(argmaxes(lg)) +
                          ", \"fnv\": \"" + hex64(fnv1a64(lg.data(), lg.size() * 4)) + "\"}";
            } else if (op == "generate") {
                const std::vector<int32_t> ids = ids_of(c);
                eng.row_digests.clear();
                eng.record_rows = true;
                const std::vector<int32_t> tok = eng.generate(ids, i32(c["n"], "n"), i32(c["K"], "K"));
                eng.record_rows = false;
                std::vector<std::string> dig;  // emitted token j: the logits row at position |prompt| - 1 + j
                for (size_t j = 0; j < tok.size(); ++j) {
                    const auto it = eng.row_digests.find((int)ids.size() - 1 + (int)j);
                    if (it == eng.row_digests.end())  // a missing digest would compare equal across runs: refuse it
                        throw std::runtime_error("kvtest: no row digest for emitted token " + std::to_string(j));
                    dig.push_back(hex64(it->second));
                }
                out = "{\"ok\": true, \"tok\": " + jlist(tok) + ", \"dig\": " + jlist(dig, true) + len +
                      std::to_string(eng.seq_len()) + "}";
            } else if (op == "reset" || op == "poison_stale") {
                if (op == "reset") eng.reset();
                else eng.poison_stale();
                out = "{\"ok\": true" + len + std::to_string(eng.seq_len()) + "}";
            } else if (op == "state") {
                out = "{\"ok\": true" + len + std::to_string(eng.seq_len()) + ", \"state_fnv\": \"" + hex64(eng.state_digest()) + "\"}";
            } else if (op == "chain" || op == "chains") {
                const uint64_t before = eng.state_digest();
                std::string err;
                try {
                    if (op == "chain") {
                        eng.run_chain(c.has("tok") ? i32(c["tok"], "tok") : 1, i32(c["pos"], "pos"), i32(c["split"], "split"),
                                      i32(c["n"], "n"));
                    } else {
                        std::vector<BptsEngine::TestChainReq> reqs;
                        for (const cj::Value& r : c["reqs"].arr)
                            reqs.push_back({i32(r["slot"], "slot"), i32(r["tok"], "tok"), i32(r["pos"], "pos"), i32(r["split"], "split")});
                        eng.run_chains(reqs, i32(c["n"], "n"));
                    }
                } catch (const std::exception& e) {
                    err = e.what();
                }
                const uint64_t after = eng.state_digest();
                out = "{\"ok\": " + std::string(err.empty() ? "true" : "false") + (err.empty() ? "" : ", \"err\": " + jstr(err)) +
                      ", \"state_fnv_before\": \"" + hex64(before) + "\", \"state_fnv_after\": \"" + hex64(after) + "\"}";
            } else if (op == "kvdump") {
                std::vector<int> pos;
                for (const cj::Value& p : c["pos"].arr) pos.push_back(i32(p, "pos"));
                const auto rows = eng.kvdump(i32(c["layer"], "layer"), i32(c["slot"], "slot"), pos);
                std::string f[5];
                const char* names[5] = {"k", "v8", "vs", "k_pre", "v_pre"};
                for (int k = 0; k < 5; ++k) {
                    std::vector<std::string> per_pos;
                    for (const auto& heads : rows) {
                        std::vector<std::string> hs;
                        for (const BptsEngine::KvRow& r : heads) {
                            const std::vector<uint8_t>& b = k == 0 ? r.k : k == 1 ? r.v8 : k == 2 ? r.vs : k == 3 ? r.k_pre : r.v_pre;
                            hs.push_back(hex(b.data(), b.size()));
                        }
                        per_pos.push_back(jlist(hs, true));
                    }
                    f[k] = std::string(", \"") + names[k] + "\": " + jlist(per_pos);
                }
                out = "{\"ok\": true" + f[0] + f[1] + f[2] + f[3] + f[4] + "}";
            } else if (op == "family") {
                const char fam = eng.kv_family();
                out = "{\"ok\": true, \"family\": \"" + std::string(fam ? std::string(1, fam) : "none") + "\", \"knobs\": " +
                      eng.knobs_json() + "}";
            } else {
                throw std::runtime_error("kvtest: unknown op " + op);
            }
        } catch (const std::exception& e) {
            eng.record_rows = false;  // a refused generate must not leave row recording on
            out = "{\"ok\": false, \"err\": " + jstr(e.what()) + "}";
        }
        printf("%s\n", out.c_str());
        fflush(stdout);
    }
    return 0;
}

// N5 G208 H.2 Q2: SMs, DT1 blocks per SM of the KV8V kernel, the shared part rule, and the families this GPU and model
// can run (B: the per-position KV8 readers; A: DT1) - the same probe init runs (kv8v_probe)
static int kvprobe(const std::string& model) {
    std::ifstream f(model, std::ios::binary);
    char magic[8];
    uint64_t hlen = 0;
    if (!f.read(magic, 8) || memcmp(magic, "CBIN0001", 8) != 0 || !f.read((char*)&hlen, 8) || hlen > (1u << 30))
        throw std::runtime_error("kvprobe: not a .cbin");
    std::string h(hlen, '\0');
    if (!f.read(&h[0], (std::streamsize)hlen)) throw std::runtime_error("kvprobe: truncated header");
    const cj::Value c = cj::parse(h)["config"];
    const int NH = (int)c["heads"].i(), KVH = (int)c["kv_heads"].i(), D = (int)c["head_dim"].i();
    if (cudaSetDevice(0) != cudaSuccess) throw std::runtime_error("kvprobe: no CUDA device");
    const Kv8vProbe p = kv8v_probe(NH, KVH, D, long_min_pos_env());
    const std::string fam = std::string(p.kv8_capable ? "\"B\"" : "") + (p.kv8_capable && p.dt1_capable ? ", " : "") +
                            (p.dt1_capable ? "\"A\"" : "");
    printf("{\"sms\": %d, \"bps\": %d, \"PS\": %d, \"PL\": %d, \"MINPOS\": %d, \"families\": [%s]}\n", p.sms, p.bps,
           p.parts.PS, p.parts.PL, p.parts.MINPOS, fam.c_str());
    return 0;
}

static int bench(const std::string& model, const std::string& oracle, int ntok) {
    const cj::Value o = cj::parse(slurp(oracle + ".json"));
    auto prompts = prompts_of(o);
    BptsEngine eng(model, 2048, 0, lo_cache_mb());
    stream_layers_env(eng);
    eng.generate(prompts[0], 8, 2);  // warm-up: graph capture, clocks
    const char* ke = getenv("CARTHAGE_KMAX");
    const int kmax = ke ? atoi(ke) : 6;
    for (int K = 0; K <= kmax; ++K) {
        BptsStats st;
        double decode_ms = 0;
        long toks = 0;
        for (auto& p : prompts) {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<int32_t> out;
            double pre = st.prefill_ms;
            if (K == 0) {
                eng.reset();
                auto tp = std::chrono::steady_clock::now();
                eng.prefill(p);
                st.prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
                out = eng.generate_plain(p, ntok);  // (re-prefills internally; timed below minus one prefill)
            } else {
                out = eng.generate(p, ntok, K, &st);
            }
            double total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            decode_ms += total - (st.prefill_ms - pre) * (K == 0 ? 2 : 1);
            toks += out.size();
        }
        if (K == 0)
            printf("plain (verify model, 1 token/pass): %.2f tok/s over %ld tokens\n", toks / (decode_ms / 1e3), toks);
        else {
            const long pp = std::max(1L, st.passes - st.copy_passes), cp = std::max(1L, st.copy_passes);
            printf("K=%d: %.2f tok/s | acceptance %.3f, %.2f tokens/pass | per plane pass: draft %.1f ms, verify %.1f ms "
                   "(CPU residual %.1f ms), drafted ahead %.0f%% | copy passes %ld / %ld, %.1f ms (CPU %.1f), accepted %.2f "
                   "| timers cover %.1f%% of decode\n", K, toks / (decode_ms / 1e3),
                   st.drafted ? (double)st.accepted / st.drafted : 0, (double)st.emitted / st.passes,
                   st.draft_ms / pp, st.verify_ms / pp, st.verify_cpu_ms / pp, 100.0 * st.chain_hits / pp,
                   st.copy_passes, st.passes, st.copy_ms / cp, st.copy_cpu_ms / cp, (double)st.copy_accepted / cp,
                   100.0 * (st.draft_ms + st.verify_ms + st.copy_ms) / decode_ms);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    carthage::hwtune_apply(argv);  // HWT1b: L0 OpenMP settings for a direct run (one-shot re-exec)
    try {
        if (argc >= 5 && !strcmp(argv[1], "session")) return session(argv[2], atoi(argv[3]), atoi(argv[4]));
        if (argc >= 4 && !strcmp(argv[1], "test")) return test(argv[2], argv[3]);
        if (argc >= 4 && !strcmp(argv[1], "kvtest")) return kvtest(argv[2], atoi(argv[3]));
        if (argc >= 3 && !strcmp(argv[1], "kvprobe")) return kvprobe(argv[2]);
        if (argc >= 4 && !strcmp(argv[1], "prof")) {  // one verify pass of M rows, CPU residual breakdown
            BptsEngine eng(argv[2], 2048, 0, lo_cache_mb());
    stream_layers_env(eng);
            const int M = argc > 3 ? atoi(argv[3]) : 5;
            std::vector<int32_t> ids(M, 100);
            eng.verify(ids); eng.reset();
            for (auto& r : eng.prof_) r[0] = r[1] = 0;
            for (int rep = 0; rep < 5; ++rep) { eng.reset(); eng.verify(ids); }
            const char* nm[4] = {"qkv", "o", "gate/up", "down"};
            for (int i = 0; i < 4; ++i)
                printf("%-8s tables %6.2f ms, residual %6.2f ms per pass\n", nm[i], eng.prof_[i][0] / 5, eng.prof_[i][1] / 5);
            return 0;
        }
        if (argc >= 4 && !strcmp(argv[1], "sustain")) {  // sustain model oracle [seconds] [K]: continuous generation
            const cj::Value o = cj::parse(slurp(std::string(argv[3]) + ".json"));
            auto prompts = prompts_of(o);
            const double secs = argc > 4 ? atof(argv[4]) : 300;
            const int K = argc > 5 ? atoi(argv[5]) : 3;
            BptsEngine eng(argv[2], 2048, 0, lo_cache_mb());
    stream_layers_env(eng);
            const auto t0 = std::chrono::steady_clock::now();
            long total = 0;
            for (int it = 0;; ++it) {
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (el > secs) break;
                BptsStats st;
                auto a = std::chrono::steady_clock::now();
                auto out = eng.generate(prompts[it % prompts.size()], 128, K, &st);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() - st.prefill_ms;
                total += out.size();
                printf("t=%5.0fs gen %3d: %6.2f tok/s (%zu tokens, acceptance %.2f, CPU residual %.0f ms / plane pass)\n", el, it,
                       out.size() / (ms / 1e3), out.size(), st.drafted ? (double)st.accepted / st.drafted : 0,
                       st.verify_cpu_ms / std::max(1L, st.passes - st.copy_passes));  // plane passes (G212)
                fflush(stdout);
            }
            return 0;
        }
        if (argc >= 4 && !strcmp(argv[1], "prefillcheck")) {  // fast prefill vs the verify-pipeline prefill
            const cj::Value o = cj::parse(slurp(std::string(argv[3]) + ".json"));
            BptsEngine eng(argv[2], 2048, 0, lo_cache_mb());
    stream_layers_env(eng);
            for (auto& p : prompts_of(o)) {
                eng.reset(); auto a = eng.prefill(p);
                eng.reset(); auto b = eng.prefill_verify(p);
                float md = 0; int am = 0, bm = 0;
                for (int i = 0; i < eng.vocab(); ++i) { md = std::fmax(md, std::fabs(a[i] - b[i])); if (a[i] > a[am]) am = i; if (b[i] > b[bm]) bm = i; }
                printf("%zu tokens: argmax %s, max |logit diff| %.3f\n", p.size(), am == bm ? "equal" : "DIFFERENT", md);
            }
            return 0;
        }
        if (argc >= 4 && !strcmp(argv[1], "ppl")) {  // ppl model ids.i32 [chunks]: llama-perplexity protocol
            // 512-token chunks of the token file (int32, e.g. WikiText-2 test tokenized by the model's tokenizer);
            // tokens 257..511 of each chunk are scored from the logits of the verification model (16-row passes)
            std::ifstream f(argv[3], std::ios::binary | std::ios::ate);
            std::vector<int32_t> ids((size_t)f.tellg() / 4);
            f.seekg(0);
            f.read((char*)ids.data(), ids.size() * 4);
            const int ctx = 512, first = ctx / 2;
            const int chunks = std::min<int>(argc > 4 ? atoi(argv[4]) : 40, (int)(ids.size() / ctx));
            BptsEngine eng(argv[2], 1024, 0, lo_cache_mb());
            stream_layers_env(eng);
            const int V = eng.vocab();
            double nll = 0;
            long cnt = 0;
            for (int c = 0; c < chunks; ++c) {
                eng.reset();
                for (int s0 = 0; s0 < ctx; s0 += 16) {
                    std::vector<int32_t> part(ids.begin() + c * ctx + s0, ids.begin() + c * ctx + s0 + 16);
                    const std::vector<float> lg = eng.verify(part);
                    for (int j = 0; j < 16; ++j) {
                        const int p = s0 + j;
                        if (p < first || p >= ctx - 1) continue;
                        // G236: the shared row scorer (bpts_score.h; the same arithmetic as before, and a non-finite
                        // logit fails the run)
                        nll += score_row(lg.data() + (size_t)j * V, V, ids[c * ctx + p + 1]).nll;
                        ++cnt;
                    }
                }
                fprintf(stderr, "[chunk %d/%d] ppl so far %.4f\n", c + 1, chunks, std::exp(nll / cnt));
            }
            printf("{\"chunks\": %d, \"scored_tokens\": %ld, \"ppl\": %.4f}\n", chunks, cnt, std::exp(nll / cnt));
            return 0;
        }
        if (argc >= 5 && !strcmp(argv[1], "ppllong")) {  // ppllong model windows.txt W [score]: long-context NLL
            // N5 G208 R9 (measurement only): each line of windows.txt is one window of W token ids, prefilled to
            // W - score, its last score tokens teacher-forced in 16-row verify passes (max_len = W; beyond 4,096
            // positions CARTHAGE_ROPE_TABLE). One line per window in tools/longctx_gate.py's record format, so its
            // delta pairs two runs; a non-finite logit in a scored row fails the run
            auto arg = [](const char* a) {  // a positive decimal int, checked (atoi's overflow is undefined)
                char* e = nullptr;
                const long v = strtol(a, &e, 10);
                if (*a == '\0' || *e != '\0' || v < 1 || v > (1L << 30)) throw std::runtime_error(std::string("ppllong: bad number ") + a);
                return (int)v;
            };
            const int W = arg(argv[4]), score = argc > 5 ? arg(argv[5]) : 512, pre = W - score;
            if (score < 16 || score % 16 || pre < 1) throw std::runtime_error("ppllong: need 16 | score, 0 < score < W");
            std::ifstream f(argv[3]);
            if (!f) throw std::runtime_error(std::string("cannot read ") + argv[3]);
            BptsEngine eng(argv[2], W, 0, lo_cache_mb());
            stream_layers_env(eng);
            const int V = eng.vocab();
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            fprintf(stderr, "ppllong: W %d, scored %d, device used after load %.1f MiB\n", W, score, (tot - fr) / 1048576.0);
            int nw = 0;
            for (std::string line; std::getline(f, line);) {
                std::istringstream a(line);
                std::vector<int32_t> ids;
                for (int32_t t; a >> t;) ids.push_back(t);
                if (!a.eof() || (int)ids.size() != W) throw std::runtime_error("ppllong: window " + std::to_string(nw) + " is not W ids");
                for (int32_t t : ids)
                    if (t < 0 || t >= V) throw std::runtime_error("ppllong: window " + std::to_string(nw) + " has an id outside the vocab");
                std::vector<double> nll;
                std::vector<int> am;
                auto row = [&](const float* l, int32_t tgt) {  // tfscore's NLL on one logits row (G236: score_row)
                    RowScore r{};
                    try {
                        r = score_row(l, V, tgt);
                    } catch (const std::exception& e) {
                        throw std::runtime_error("ppllong: " + std::string(e.what()) + ", window " + std::to_string(nw) +
                                                 " row " + std::to_string(am.size()));
                    }
                    nll.push_back(r.nll);
                    am.push_back(r.argmax);
                };
                const auto t0 = std::chrono::steady_clock::now();
                eng.reset();
                const std::vector<float> lg = eng.prefill(std::vector<int32_t>(ids.begin(), ids.begin() + pre));
                const auto t1 = std::chrono::steady_clock::now();
                row(lg.data(), ids[pre]);  // scored token pre: the prefill's last row
                for (int s = pre; s < W; s += 16) {  // the verify row of position p scores ids[p + 1]; p = W - 1 is unused
                    const std::vector<float> v = eng.verify(std::vector<int32_t>(ids.begin() + s, ids.begin() + s + 16));
                    for (int j = 0; j < 16 && s + j + 1 < W; ++j) row(v.data() + (size_t)j * V, ids[s + j + 1]);
                }
                const auto t2 = std::chrono::steady_clock::now();
                printf("{\"nll\": [");
                for (size_t i = 0; i < nll.size(); ++i) printf("%s%.9g", i ? ", " : "", nll[i]);
                printf("], \"argmax\": [");
                for (size_t i = 0; i < am.size(); ++i) printf("%s%d", i ? ", " : "", am[i]);
                printf("]}\n");
                fflush(stdout);
                double m = 0;
                for (double x : nll) m += x;
                cudaMemGetInfo(&fr, &tot);
                fprintf(stderr, "[window %d] mean NLL %.5f, prefill %.1f s, scoring %.1f s, device used %.1f MiB\n", nw,
                        m / nll.size(), std::chrono::duration<double>(t1 - t0).count(),
                        std::chrono::duration<double>(t2 - t1).count(), (tot - fr) / 1048576.0);
                ++nw;
            }
            if (f.bad()) throw std::runtime_error(std::string("ppllong: read error in ") + argv[3]);
            if (!nw) throw std::runtime_error("ppllong: no windows");
            return 0;
        }
        if (argc >= 3 && !strcmp(argv[1], "prefill")) {  // prefill tok/s on a synthetic prompt
            BptsEngine eng(argv[2], 2048, 0, lo_cache_mb());
    stream_layers_env(eng);
            const int n = argc > 3 ? atoi(argv[3]) : 512;
            std::vector<int32_t> ids(n);
            for (int i = 0; i < n; ++i) ids[i] = 1000 + (i * 7919) % 50000;
            eng.prefill(std::vector<int32_t>(ids.begin(), ids.begin() + 32));
            eng.reset();
            auto t0 = std::chrono::steady_clock::now();
            eng.prefill(ids);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("prefill %d tokens: %.2f s = %.1f tok/s\n", n, s, n / s);
            return 0;
        }
        if (argc >= 4 && !strcmp(argv[1], "lookupcmp")) {
            // lookupcmp model prompts.json [max_new=256] [K=3] [kmax=15]: per prompt (json {"prompts": [{"name", "ids"}],
            // "eos": [...]}), three exact greedy modes: plain (one token per pass), BPTS speculation (GPU high-plane
            // drafts, K per pass), prompt lookup (adaptive draft from the context, verified by the full BPTS pass)
            const cj::Value P = cj::parse(slurp(argv[3]));
            const int n = argc > 4 ? atoi(argv[4]) : 256, K = argc > 5 ? atoi(argv[5]) : 3, kmax = argc > 6 ? atoi(argv[6]) : 15;
            BptsEngine eng(argv[2], 2048, 0, lo_cache_mb());
            for (auto& e : P["eos"].arr) eng.eos.push_back((int)e.i());
            auto is_eos = [&](int32_t t) { return std::find(eng.eos.begin(), eng.eos.end(), t) != eng.eos.end(); };
            using clk = std::chrono::steady_clock;
            auto am = [&](const std::vector<float>& lg, int r) {
                int b = 0; const float* p = lg.data() + (size_t)r * eng.vocab();
                for (int i = 1; i < eng.vocab(); ++i) if (p[i] > p[b]) b = i;
                return (int32_t)b;
            };
            for (auto& pr : P["prompts"].arr) {
                std::vector<int32_t> ids;
                for (auto& t : pr["ids"].arr) ids.push_back((int32_t)t.i());
                auto t0 = clk::now();
                const auto plain = eng.generate_plain(ids, n);
                const double tp = std::chrono::duration<double>(clk::now() - t0).count();
                BptsStats S;
                t0 = clk::now();
                const auto spec = eng.generate(ids, n, K, &S);
                const double tb = std::chrono::duration<double>(clk::now() - t0).count();
                // prompt lookup on the verification model
                t0 = clk::now();
                eng.reset();
                std::vector<float> lg = eng.prefill(ids);
                const double tpre = std::chrono::duration<double>(clk::now() - t0).count();
                std::vector<int32_t> ctx = ids, out{am(lg, 0)};
                ctx.push_back(out[0]);
                int kcur = 4, np = 0;
                while ((int)out.size() < n && !is_eos(out.back())) {
                    std::vector<int32_t> draft;
                    const int L = (int)ctx.size(), ng = 3;
                    for (int s = L - ng - 1; s >= 0 && draft.empty(); --s) {
                        bool m = true;
                        for (int j = 0; j < ng && m; ++j) m = ctx[s + j] == ctx[L - ng + j];
                        if (m) for (int j = s + ng; j < L && (int)draft.size() < kcur; ++j) draft.push_back(ctx[j]);
                    }
                    if ((int)draft.size() > n - (int)out.size() - 1) draft.resize(std::max(0, n - (int)out.size() - 1));
                    std::vector<int32_t> rows{out.back()};
                    rows.insert(rows.end(), draft.begin(), draft.end());
                    const int base = eng.seq_len();
                    const std::vector<float> v = eng.verify(rows);
                    ++np;
                    int acc = 0;
                    while (acc < (int)draft.size() && draft[acc] == am(v, acc) && !is_eos(draft[acc])) ++acc;
                    if (!draft.empty()) kcur = acc == (int)draft.size() ? std::min(kmax, 2 * kcur) : std::max(1, acc + 1);
                    for (int j = 0; j < acc; ++j) { out.push_back(draft[j]); ctx.push_back(draft[j]); }
                    out.push_back(am(v, acc));
                    ctx.push_back(out.back());
                    eng.rollback(base + 1 + acc);
                }
                const double tl = std::chrono::duration<double>(clk::now() - t0).count() - tpre;
                if (!out.empty() && is_eos(out.back())) out.pop_back();  // generate_plain stops before an eos
                const double tpd = std::max(1e-9, tp - tpre), tbd = std::max(1e-9, tb - tpre);  // decode only
                // generate_plain / generate include their prefill: report decode rates on the same basis (prefill of
                // the lookup run subtracted there; the other two include one prefill each - noted in the output)
                printf("%-12s tokens %3zu | decode: plain %5.1f tok/s | BPTS K=%d %5.1f tok/s | lookup %5.1f tok/s (%.2f "
                       "tok/pass) | prefill %.2f s | BPTS==plain %s, lookup==plain %s\n", pr["name"].s().c_str(),
                       plain.size(), (plain.size() - 1) / tpd, K, (spec.size() - 1) / tbd, (out.size() - 1) / tl,
                       (out.size() - 1.0) / np, tpre, spec == plain ? "yes" : "NO", out == plain ? "yes" : "NO");
                fflush(stdout);
            }
            return 0;
        }
        if (argc >= 4 && !strcmp(argv[1], "specplain")) {  // specplain model prompts.json [tokens] [K]: exactness only
            const auto ps = prompts_of(cj::parse(slurp(argv[3])));
            const int n = argc > 4 ? atoi(argv[4]) : 64, K = argc > 5 ? atoi(argv[5]) : 3;
            if (n < 1 || n > (1 << 20) || K < 0 || K > 16) throw std::runtime_error("specplain: tokens 1 .. 2^20, K 0 .. 16");
            // G245: max_len from the prompts (longest + tokens + one verify pass), never below the old 2,048
            size_t longest = 0;
            for (const auto& p : ps) longest = std::max(longest, p.size());
            if (longest > (size_t)(1 << 30)) throw std::runtime_error("specplain: a prompt longer than 2^30 tokens");
            BptsEngine eng(argv[2], std::max(2048, (int)longest + n + 16), 0, lo_cache_mb());
            eng.check_finite_logits = true;  // G236 / G243: a non-finite logit in any row fails the run
            int ok = 1;
            for (size_t i = 0; i < ps.size(); ++i) {
                const auto plain = eng.generate_plain(ps[i], n);
                const auto spec = eng.generate(ps[i], n, K);
                printf("case %zu (%zu prompt tokens): %zu tokens, speculative (K=%d) == plain: %s\n", i, ps[i].size(),
                       plain.size(), K, spec == plain ? "yes" : "NO");
                ok &= spec == plain;
            }
            printf(ok ? "PASS: speculative output == plain verify-model output on every case\n" : "FAIL\n");
            return ok ? 0 : 1;
        }
        if (argc >= 7 && !strcmp(argv[1], "multi")) {  // users share each verification pass (docs/BPTS_NATIVE.md)
            const auto all = prompts_of(cj::parse(slurp(argv[3])));
            const int U = atoi(argv[4]), K = atoi(argv[5]), n = atoi(argv[6]);
            const bool check = argc > 7 && atoi(argv[7]);
            if (U < 1 || U > (int)all.size()) throw std::runtime_error("not enough prompts");
            const std::vector<std::vector<int32_t>> ps(all.begin(), all.begin() + U);
            BptsEngine eng(argv[2], 256, 0, lo_cache_mb(), U);  // 256 positions per user: prompt + 128 tokens
            stream_layers_env(eng);                             // X5 BT-PCIe screen: the PCIe tier in batched passes
            eng.generate_multi(ps, 8, K);                       // warm-up (graphs, caches)
            rusage r0, r1;
            getrusage(RUSAGE_SELF, &r0);
            MultiStats S;
            const auto outs = eng.generate_multi(ps, n, K, &S);
            getrusage(RUSAGE_SELF, &r1);
            auto sec = [](const timeval& a, const timeval& b) { return (b.tv_sec - a.tv_sec) + (b.tv_usec - a.tv_usec) / 1e6; };
            const double cpu_s = sec(r0.ru_utime, r1.ru_utime) + sec(r0.ru_stime, r1.ru_stime);
            int exact = -1;
            if (check) {  // every user's tokens vs the same prompt decoded alone (slot 0, single-user speculation)
                exact = 1;
                for (int u = 0; u < U; ++u) {
                    eng.select_slot(0);
                    if (eng.generate(ps[u], n, K) != outs[u]) { exact = 0; fprintf(stderr, "user %d differs\n", u); }
                }
            }
            printf("{\"users\": %d, \"K\": %d, \"emitted\": %ld, \"decode_s\": %.3f, \"aggregate_tok_s\": %.2f, "
                   "\"rounds\": %ld, \"rows_per_pass\": %.2f, \"acceptance\": %.3f, \"draft_ms_per_round\": %.1f, "
                   "\"verify_ms_per_round\": %.1f, \"cpu_util_cores\": %.2f, \"lo_gb_s\": %.2f, \"per_user\": [",
                   U, K, S.emitted, S.decode_ms / 1e3, S.emitted / (S.decode_ms / 1e3), S.rounds,
                   (double)S.rows / S.rounds, S.drafted ? (double)S.accepted / S.drafted : 0.0,
                   S.draft_ms / S.rounds, S.verify_ms / S.rounds, cpu_s / (S.decode_ms / 1e3),
                   eng.lo_host_bytes() * (double)S.rounds / (S.decode_ms / 1e3) / 1e9);
            for (int u = 0; u < U; ++u) {
                const auto& tm = S.token_ms[u];
                const double last = tm.empty() ? 0 : tm.back();
                double gap = 0;
                for (size_t i = 1; i < tm.size(); ++i) gap = std::max(gap, tm[i] - tm[i - 1]);
                printf("%s{\"tokens\": %zu, \"tok_s\": %.2f, \"mean_gap_ms\": %.1f, \"max_gap_ms\": %.1f}", u ? ", " : "",
                       outs[u].size(), last > 0 ? (outs[u].size() - 1) / (last / 1e3) : 0.0,
                       tm.size() > 1 ? (last - tm[0]) / (tm.size() - 1) : 0.0, gap);
            }
            printf("], \"exact\": %d, \"prefill_ms\": %.1f}\n", exact, S.prefill_ms);
            return 0;
        }
        if (argc >= 4 && !strcmp(argv[1], "bench")) return bench(argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 64);
        fprintf(stderr, "usage: %s test|bench model.cbin oracle_prefix [tokens]\n", argv[0]);
        return 2;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
