"""CPU-only arithmetic for the non-decode axes (all CALCULATED from repo-measured inputs; sources inline)."""
import json
import re
import sys

sys.path.insert(0, "/home/anarchy/Dev/nvidia/research/x5")
import b1_replay as B  # noqa: E402

BW = 188.1e9  # reports/performance/ROOFLINE.md (build/membw)
MAC_S = 12.7e12 / 2 * 0.70  # hwbench DP4A 12,698 GOP/s = 8 ops / DP4A -> MAC/s; 70% achieved (ROADMAP S4 GEMM share)
FMA = 2.486e12  # hwbench fp32 FMA FLOP/s
MODELS = {  # weights MB/token (ROOFLINE.md), MAC/row, KV bytes/token fp16, attention FLOP per position per row
    "qwen2.5-1.5b": dict(w=874e6, mac=1.54e9, kv=2 * 28 * 2 * 128 * 2, af=2 * 2 * 28 * 12 * 128, single=166.9,
                         llama=98.6, vram_w=1300),
    "qwen2.5-3b": dict(w=1745e6, mac=3.09e9, kv=2 * 36 * 2 * 128 * 2, af=2 * 2 * 36 * 16 * 128, single=86.8,
                       llama=58.0, vram_w=2200),
    "qwen3-0.6b": dict(w=333e6, mac=0.60e9, kv=2 * 28 * 8 * 128 * 2, af=2 * 2 * 28 * 16 * 128, single=333.1,
                       llama=152.1, vram_w=700),
}


def step_ms(m, n, ctx_private, ctx_shared=0, kv_bytes_scale=1.0, eff_w=0.79, eff_kv=0.75):
    """One decode step for n sessions (1 row each): weights once, DP4A per row (overlapped with the weight stream),
    KV bytes (shared prefix read once if shared-prefix attention), attention FMA per row; + 0.1 ms fixed."""
    M = MODELS[m]
    t_w = M["w"] / (eff_w * BW) * 1e3
    t_c = n * M["mac"] / MAC_S * 1e3
    kv_bytes = (n * ctx_private + ctx_shared) * M["kv"] * kv_bytes_scale
    t_kv = kv_bytes / (eff_kv * BW) * 1e3
    t_fma = n * (ctx_private + ctx_shared) * M["af"] / FMA * 1e3
    return max(t_w, t_c) + max(t_kv, t_fma) + 0.1


def fanout():
    out = {}
    for m in MODELS:
        M = MODELS[m]
        for ctx_p, ctx_s in ((2048, 0), (512, 3072)):
            for kvs, kvn in ((1.0, "fp16"), (0.5, "int8")):
                for shared in (False, True):
                    if shared and ctx_s == 0:
                        continue
                    for n in (1, 4, 8, 16):
                        if shared:
                            t = step_ms(m, n, ctx_p, ctx_s, kvs)
                            kv_tokens = n * ctx_p + ctx_s
                        else:
                            t = step_ms(m, n, ctx_p + ctx_s, 0, kvs)
                            kv_tokens = n * (ctx_p + ctx_s)
                        kv_mib = kv_tokens * M["kv"] * kvs / 2**20
                        fits = M["vram_w"] + kv_mib + 150 <= 3400  # 3,400 MiB harness cap (MACHINE_CONFIG.md)
                        key = f"{m} ctx_private={ctx_p} shared={ctx_s if shared else 0} kv={kvn} n={n}"
                        out[key] = dict(step_ms=round(t, 2), agg_tok_s=round(n / t * 1e3), kv_mib=round(kv_mib),
                                        fits_3400=fits)
    return out


def agent_sessions():
    """Prefix overlap between consecutive agent turns in the recorded traces (exact token counts)."""
    rows = json.load(open("/home/anarchy/Dev/nvidia/research/x5/results/b1_traces_q15.json"))["rows"]
    ag = [r for r in rows if r["cls"] == "agent"]
    res = []
    for i, r in enumerate(ag):
        if r["turn"] == 0:
            res.append(dict(name=r["name"], turn=0, prompt=len(r["prompt"]), out=len(r["out"]), new_prompt_only=len(r["prompt"]),
                            new_with_gen_kv=len(r["prompt"])))
            continue
        prev = ag[i - 1]
        p = r["prompt"]
        lcp_prompt = 0
        while lcp_prompt < min(len(p), len(prev["prompt"])) and p[lcp_prompt] == prev["prompt"][lcp_prompt]:
            lcp_prompt += 1
        full = prev["prompt"] + prev["out"]
        lcp_full = 0
        while lcp_full < min(len(p), len(full)) and p[lcp_full] == full[lcp_full]:
            lcp_full += 1
        res.append(dict(name=r["name"], turn=r["turn"], prompt=len(p), out=len(r["out"]),
                        new_prompt_only=len(p) - lcp_prompt, new_with_gen_kv=len(p) - lcp_full))
    return res


def json_grammar_oracle():
    """Upper bound of grammar drafting on the json class: tokens that are pure JSON structure / schema keys are drafted
    for free (as if every one were forced), on top of P1 suffix k15; measured 512 verify curve."""
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file("/home/anarchy/Dev/nvidia/models/hf/Qwen2.5-1.5B-Instruct/tokenizer.json")
    rows = json.load(open("/home/anarchy/Dev/nvidia/research/x5/results/b1_traces_q15.json"))["rows"]
    keys = {"people", "places", "dates", "numbers"}
    curve = B.load_cost("qwen2.5-1.5b-m0:512")
    tot = dict(n=0, struct=0, p1_passes=0, or_passes=0, p1_cost=0.0, or_cost=0.0)
    for r in (x for x in rows if x["cls"] == "json"):
        out = r["out"]
        st = [bool(re.fullmatch(r'[\s{}\[\]",:]*', tk.decode([t]))) or tk.decode([t]).strip().strip('"') in keys
              for t in out]
        tot["n"] += len(out)
        tot["struct"] += sum(st)
        for mode in ("p1", "or"):
            ctx = B.Index()
            for t in r["prompt"]:
                ctx.push(t)
            i, kcur = 0, 4
            while i < len(out):
                ctx.push(out[i])
                room = len(out) - i - 1
                want = min(kcur, room)
                d = ctx.continuations(ctx.toks[-16:], 1, want, exclude_end=len(ctx.toks)) if want > 0 else []
                acc = 0
                if d:
                    while acc < len(d[0]) and d[0][acc] == out[i + 1 + acc]:
                        acc += 1
                    kcur = min(15, 2 * kcur) if acc == len(d[0]) else max(1, acc + 1)
                rows_ = 1 + (len(d[0]) if d else 0)
                if mode == "or":
                    run = 0
                    while i + 1 + run < len(out) and st[i + 1 + run] and run < 15:
                        run += 1
                    if run > acc:
                        acc, rows_ = run, 1 + run
                for j in range(acc):
                    ctx.push(out[i + 1 + j])
                i += 1 + acc
                tot[f"{mode}_passes"] += 1
                tot[f"{mode}_cost"] += curve[min(16, rows_)]
    return dict(tokens=tot["n"], structural_fraction=round(tot["struct"] / tot["n"], 3),
                p1_tok_per_pass=round(tot["n"] / tot["p1_passes"], 2), p1_speedup=round(tot["n"] / tot["p1_cost"], 2),
                oracle_tok_per_pass=round(tot["n"] / tot["or_passes"], 2),
                oracle_speedup=round(tot["n"] / tot["or_cost"], 2))


if __name__ == "__main__":
    r = dict(fanout=fanout(), agent=agent_sessions(), json_oracle=json_grammar_oracle())
    for k, v in r["fanout"].items():
        print(k, v)
    for a in r["agent"]:
        print(a)
    print(r["json_oracle"])
    json.dump(r, open("axes.json", "w"), indent=1)
