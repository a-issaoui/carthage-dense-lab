"""F3 smallest falsifying experiment: CPU replay of the project's own eval workload as a continuous-batching queue.

Exact by construction (greedy / seeded outputs are replayed from recorded token ids; every stream is its own row with
private KV), so only TIME is modelled. Time per batched step = measured 3B verify curve c(R) (results/verify_cost.txt,
fp16 KV) interpolated linearly in the longest active context between ctx 512 and 2048 (floor at 512, linear
extrapolation above 2048), plus the private-KV correction (sum_i ctx_i - ctx_max) x 36,864 B / 188.1 GB/s (the
single-sequence curve already holds one sequence's KV; the task text wrote sum_i(ctx_i - ctx_max), which is <= 0, the
intended extra-KV term is used here and the deviation is reported).

Prefill (not in the pre-registered step cost; reported separately as end-to-end):
  per-job      every job prefills its own prompt (F3 as stated, no sharing); the batch stalls during a prefill
  per-item     the 9 jobs of one GSM8K item share an identical prompt: prefill once, copy the KV bytes into the
               other slots (bitwise the same KV if prefill is deterministic; copy = 2 x L x 36,864 B / 188.1 GB/s)
  prefill(L) = a + b L seconds, least-squares fit to measured 3B prefills (s0a report_q3b plain, s0c cold TTFT)

Baselines: serial plain (one job at a time, c(1) at the job's context) and serial P1 (b1_replay suffix proposer,
KMAX 15, rows <= 16, c(rows) at the job's context). Batched variants: plain rows, and +P1 drafts when the active
streams < N (each stream gets 16 // n_active rows, total rows <= 16).

  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 nice -n 19 python3 f3_queue_replay.py OUT.json [MAX_ITEMS]
"""
import json
import sys
from pathlib import Path

X5 = Path("/home/anarchy/Dev/nvidia/research/x5")
ROOT = X5.parent.parent
sys.path.insert(0, str(X5))
import b1_replay  # noqa: E402

KVB = 36864          # 3B fp16 KV bytes per token (36 layers x 2 KV heads x 128 x 2 (K,V) x 2 B)
BW = 188.1e9         # measured read bandwidth
W_MIB = 2.07e9 / 2**20
CAP_MIB = 3400.0
KMAX = 15
RMAX = 16


def curves():
    c = {}
    for line in open(X5 / "results/verify_cost.txt"):
        m, j = line.split(" ", 1)
        d = json.loads(j)
        if m == "qwen2.5-3b-m0":
            c[d["ctx"]] = {v["R"]: v["ms"] / 1e3 for v in d["verify"]}
    return c[512], c[2048]


C512, C2048 = curves()


def t_step(r, ctx):
    f = (max(ctx, 512) - 512) / 1536
    return C512[r] + (C2048[r] - C512[r]) * f


def fit_prefill():
    """Measured: s0a report_q3b (carthage plain, prefill_s over `requests` requests of the B-trace prompts per class)
    and s0c ttft_q3b cold runs. Returns (a, b, points)."""
    B = json.load(open(X5 / "results/b1_traces_q3b_B.json"))["rows"]
    pts = []
    for line in open(X5 / "results/s0a/report_q3b.jsonl"):
        d = json.loads(line)
        if d["engine"] == "carthage" and d["config"] == "plain":
            ls = [len(r["prompt"]) for r in B if r["cls"] == d["cls"]]
            assert d["requests"] == len(ls) * d["reps"], d
            pts.append((sum(ls) / len(ls), d["prefill_s"] / d["requests"]))
    for line in open(X5 / "results/s0c/ttft_q3b.jsonl"):
        d = json.loads(line)
        if d["engine"] == "carthage" and d["mode"] == "cold" and d["reused"] == 0:
            pts.append((d["prompt"], d["ttft_ms"] / 1e3))
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    return my - b * mx, b, pts


PA, PB, PPTS = fit_prefill()


def prefill(L):
    return PA + PB * L


class Stream:
    """One job: replays b1_replay.replay's P1 logic one pass at a time, with a per-pass row budget."""

    def __init__(self, job, use_p1):
        self.job = job
        self.prompt, self.out = job["prompt"], job["out"]
        self.p1 = use_p1
        self.i, self.kcur = 0, min(4, KMAX)
        if use_p1:
            self.ctx = b1_replay.Index()
            for t in self.prompt:
                self.ctx.push(t)

    def kvlen(self):
        return len(self.prompt) + self.i

    def done(self):
        return self.i >= len(self.out)

    def step(self, budget):
        """One pass with at most `budget` rows; returns rows used. Identical to b1_replay.replay when budget=RMAX."""
        out, i = self.out, self.i
        if not self.p1 or budget <= 1:
            if self.p1:
                self.ctx.push(out[i])
            self.i += 1
            return 1
        ctx = self.ctx
        ctx.push(out[i])
        room = len(out) - i - 1
        want = min(self.kcur, room)
        drafts = ctx.continuations(ctx.toks[-16:], 1, want, exclude_end=len(ctx.toks)) if want > 0 else []
        if drafts:
            rb = min(budget, RMAX)
            if 1 + b1_replay.trie_rows(drafts) > rb:
                drafts = [drafts[0][:rb - 1]]
            truth = out[i + 1:i + 1 + want]
            d = drafts[0]
            acc = 0
            while acc < len(d) and acc < len(truth) and d[acc] == truth[acc]:
                acc += 1
            rows = 1 + len(d)
            full = acc == len(d)
            self.kcur = min(KMAX, 2 * self.kcur) if full else max(1, acc + 1)
        else:
            acc, rows = 0, 1
        for j in range(acc):
            ctx.push(out[i + 1 + j])
        self.i += 1 + acc
        return rows


def serial(jobs, use_p1, prefill_policy):
    dec, pre, toks = 0.0, 0.0, 0
    last_key = None
    for job in jobs:
        if prefill_policy == "per-item" and job["key"] == last_key:
            pre += 2 * len(job["prompt"]) * KVB / BW
        else:
            pre += prefill(len(job["prompt"]))
        last_key = job["key"]
        s = Stream(job, use_p1)
        while not s.done():
            ctx = s.kvlen()
            r = s.step(RMAX if use_p1 else 1)
            dec += t_step(r, ctx)
        toks += len(job["out"])
    return {"tokens": toks, "decode_s": dec, "prefill_s": pre}


def batched(jobs, n, use_p1, prefill_policy):
    queue = list(jobs)
    finished = set()
    active = []
    dec = pre = kvc = 0.0
    toks = steps = rows_sum = 0
    peak_ctx_tok = 0
    cached_key = None  # per-item: the latest item's prompt KV kept in one spare slot
    while queue or active:
        k = 0
        while len(active) < n and k < len(queue):
            j = queue[k]
            if j.get("dep") is not None and j["dep"] not in finished:
                k += 1
                continue
            queue.pop(k)
            if prefill_policy == "per-item" and j["key"] == cached_key:
                pre += 2 * len(j["prompt"]) * KVB / BW
            else:
                pre += prefill(len(j["prompt"]))
            cached_key = j["key"]
            active.append(Stream(j, use_p1))
        if not active:
            raise RuntimeError("deadlock in dependencies")
        na = len(active)
        budget = (RMAX // na) if (use_p1 and na < n) else 1
        lens = [s.kvlen() for s in active]
        cmax = max(lens)
        r = 0
        for s in active:
            r += s.step(budget)
        assert r <= RMAX
        corr = (sum(lens) - cmax) * KVB / BW
        dec += t_step(r, cmax) + corr
        kvc += corr
        steps += 1
        rows_sum += r
        peak_ctx_tok = max(peak_ctx_tok, sum(len(s.prompt) + len(s.out) for s in active))
        still = []
        for s in active:
            if s.done():
                finished.add(s.job["id"])
                toks += len(s.out)
            else:
                still.append(s)
        active = still
    max_ctx = max(len(j["prompt"]) + len(j["out"]) for j in jobs)
    spare = max(len(j["prompt"]) for j in jobs) if prefill_policy == "per-item" else 0
    vram_slots = W_MIB + (n * max_ctx + spare) * KVB / 2**20  # the task's rule: N x max_ctx (static slots)
    vram_peak = W_MIB + (peak_ctx_tok + spare) * KVB / 2**20  # paged lower bound: the KV actually live at the peak
    return {"tokens": toks, "decode_s": dec, "prefill_s": pre, "kv_corr_s": kvc, "kv_corr_frac": kvc / dec,
            "steps": steps, "mean_rows": rows_sum / steps, "max_ctx": max_ctx,
            "vram_static_mib": vram_slots, "vram_static_ok": vram_slots <= CAP_MIB,
            "vram_live_peak_mib": vram_peak, "vram_live_ok": vram_peak <= CAP_MIB}


def queue_gsm8k(max_items):
    prompts = json.load(open(ROOT / "reports/baselines/gsm8k_D_ids.json"))
    jobs = []
    with open(X5 / "results/bon/q3b_D.jsonl") as f:
        lines = [ln for ln in f if ln.endswith("\n")]
    items = [json.loads(ln) for ln in lines][:max_items]
    for it in items:
        k = it["item"]
        for s, ids in enumerate(it["ids"]):
            jobs.append({"id": (k, s), "key": k, "prompt": prompts[k], "out": ids, "dep": None})
    return jobs, items


def queue_btrace():
    B = json.load(open(X5 / "results/b1_traces_q3b_B.json"))["rows"]
    jobs = []
    for n, r in enumerate(B):
        dep = None
        if r["turn"] > 0:
            dep = next(j["id"] for j in jobs if j["cls"] == r["cls"] and j["name"] == r["name"]
                       and j["turn"] == r["turn"] - 1)
        jobs.append({"id": n, "key": ("b", n), "cls": r["cls"], "name": r["name"], "turn": r["turn"],
                     "prompt": r["prompt"], "out": r["out"], "dep": dep})
    return jobs


def check_equivalence(jobs):
    """Stream(P1, budget 16) must reproduce b1_replay.replay(kind suffix, KMAX 15, w 1, rbudget 16) pass for pass."""
    for j in jobs:
        n, tc, ps = b1_replay.replay(j["prompt"], j["out"], "suffix", KMAX, 1, RMAX)
        s = Stream(j, True)
        passes = 0
        while not s.done():
            s.step(RMAX)
            passes += 1
        assert passes == ps, (j["id"], passes, ps)
    return len(jobs)


def summarise(name, jobs):
    res = {"queue": name, "jobs": len(jobs), "tokens": sum(len(j["out"]) for j in jobs),
           "mean_prompt": sum(len(j["prompt"]) for j in jobs) / len(jobs),
           "mean_out": sum(len(j["out"]) for j in jobs) / len(jobs)}
    policies = ["per-job", "per-item"] if name == "gsm8k_D" else ["per-job"]
    for pol in policies:
        sp = serial(jobs, False, pol)
        s1 = serial(jobs, True, pol)
        res[f"serial_plain/{pol}"] = sp
        res[f"serial_P1/{pol}"] = s1
        for n in (4, 8, 16):
            for p1 in (False, True):
                b = batched(jobs, n, p1, pol)
                lab = f"N{n}{'+P1' if p1 else ''}/{pol}"
                b["x_plain_decode"] = sp["decode_s"] / b["decode_s"]
                b["x_P1_decode"] = s1["decode_s"] / b["decode_s"]
                tot = b["decode_s"] + b["prefill_s"]
                b["x_plain_e2e"] = (sp["decode_s"] + sp["prefill_s"]) / tot
                b["x_P1_e2e"] = (s1["decode_s"] + s1["prefill_s"]) / tot
                b["agg_decode_tok_s"] = b["tokens"] / b["decode_s"]
                b["agg_e2e_tok_s"] = b["tokens"] / tot
                res[lab] = b
    for k in [k for k in res if k.startswith("serial")]:
        v = res[k]
        v["decode_tok_s"] = v["tokens"] / v["decode_s"]
        v["e2e_tok_s"] = v["tokens"] / (v["decode_s"] + v["prefill_s"])
    return res


def calib_w2():
    """Cost-model check against measured batched decode (w2/w2n16: 128-token prompts, 128 tokens, fp16 KV):
    measured decode_agg 268.4 / 383.1 / 473.3 tok/s at N = 4 / 8 / 16."""
    out = {}
    for n in (4, 8, 16):
        t = 0.0
        for i in range(127):
            ctx = 128 + i
            t += t_step(n, ctx) + (n - 1) * ctx * KVB / BW
        out[n] = n * 127 / t
    return out


def main(outp, max_items):
    gjobs, items = queue_gsm8k(max_items)
    bjobs = queue_btrace()
    res = {"prefill_fit": {"a_s": PA, "b_s_per_tok": PB, "points": PPTS},
           "calib_w2_model_tok_s": calib_w2(), "calib_w2_measured_tok_s": {4: 268.4, 8: 383.1, 16: 473.3},
           "gsm8k_items": len(items)}
    res["equivalence_checked_jobs"] = check_equivalence(bjobs) + check_equivalence(gjobs[:90])
    res["gsm8k_D"] = summarise("gsm8k_D", gjobs)
    res["b_trace"] = summarise("b_trace", bjobs)
    bi = [dict(j, dep=None) for j in bjobs]
    r = summarise("b_trace_indep", bi)
    res["b_trace_indep"] = r
    Path(outp).write_text(json.dumps(res, indent=1, default=str))
    for q in ("gsm8k_D", "b_trace", "b_trace_indep"):
        d = res[q]
        print(f"== {q}: jobs {d['jobs']} tokens {d['tokens']} mean prompt {d['mean_prompt']:.0f} out {d['mean_out']:.0f}")
        for k, v in d.items():
            if k.startswith("serial"):
                print(f"  {k:24s} dec {v['decode_s']:8.1f}s pre {v['prefill_s']:7.1f}s  {v['decode_tok_s']:6.1f} tok/s"
                      f" dec, {v['e2e_tok_s']:6.1f} e2e")
            elif isinstance(v, dict) and "x_plain_decode" in v:
                print(f"  {k:24s} dec {v['decode_s']:8.1f}s pre {v['prefill_s']:7.1f}s  x_plain dec {v['x_plain_decode']:5.2f}"
                      f" e2e {v['x_plain_e2e']:5.2f} | x_P1 dec {v['x_P1_decode']:5.2f} e2e {v['x_P1_e2e']:5.2f} |"
                      f" kv {v['kv_corr_frac'] * 100:4.1f}% rows {v['mean_rows']:5.2f} vram static {v['vram_static_mib']:6.0f}"
                      f" live {v['vram_live_peak_mib']:6.0f} MiB")
    print("calib w2 model", {k: round(v, 1) for k, v in res["calib_w2_model_tok_s"].items()}, "measured 268.4/383.1/473.3")
    print(f"prefill fit a={PA * 1e3:.1f} ms b={PB * 1e3:.4f} ms/tok; equivalence jobs {res['equivalence_checked_jobs']}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10**9)
