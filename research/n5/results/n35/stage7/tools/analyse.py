"""Stage 7 read-out: per-task and per-row tables for native rows vs the llama.cpp KAT rows."""
import json, statistics as st, sys
from pathlib import Path
REPO = Path("<repo-root>"); S = Path(sys.argv[0]).parent
REF = {n: REPO / f"research/n5/results/n34/{p}" for n, p in [("kat_off", "qa/e2e2_kat_off.json"), ("kat_on", "qa/e2e2_kat_on.json"),
       ("kat_keep", "qb/e2e2_kat_keep.json"), ("kat_verify", "qb/e2e2_kat_verify.json"), ("kat_card", "qc/e2e2_kat_card.json"),
       ("kat_lean", "qc/e2e2_kat_lean.json"), ("kat_k6", "qd/e2e2_kat_k6.json"), ("kat_nohdr", "qd/e2e2_kat_nohdr.json")]}
CTR = ["carthage_snapshot_taken_total", "carthage_snapshot_restores_total", "carthage_reuse_miss_total",
       "carthage_snapshot_refused_total", "carthage_snapshot_evicted_total", "carthage_repeat_turn_total",
       "carthage_prompt_reused_tokens_total"]
MSG = 'carthage_requests_total{endpoint="/v1/messages",status="200"}'
def med(xs):
    xs = [x for x in xs if x is not None]; return round(st.median(xs), 2) if xs else None
def category(t):
    if t["success"]: return "pass"
    if any(u.get("http_status") != 200 for u in t["turns"]): return "infrastructure"
    if t["timeout"]: return "timeout"
    if any(u.get("rejected") for u in t["turns"]): return "wrong answer (tool-call rejections seen)"
    return "wrong answer"
def repeats(t):
    h = [u.get("text_sha256") + json.dumps(u.get("tool_uses"), sort_keys=True) for u in t["turns"]]
    best = cur = 1
    for a, b in zip(h, h[1:]):
        cur = cur + 1 if a == b else 1; best = max(best, cur)
    return best
def row(name, path, metrics=None):
    d = json.load(open(path)); samples = []
    if metrics and Path(metrics).exists():
        samples = [json.loads(l) for l in open(metrics)]; samples = [s for s in samples if "m" in s]
    def at(idx):  # last sample whose completed /v1/messages count is <= idx
        c = [s for s in samples if s["m"].get(MSG, 0) <= idx]; return c[-1]["m"] if c else {}
    out, idx = [], 0
    for t in d["tasks"]:
        if "turns" not in t: out.append({"task": t["name"], "outcome": "skipped"}); continue
        n = len(t["turns"]); a, b = at(idx), at(idx + n); idx += n
        ttft = [u.get("ttft_client_s") for u in t["turns"]]
        out.append({"task": t["name"], "outcome": category(t), "why": t["why"], "wall_s": t["wall_s"], "turns": n,
            "prompt_tokens": sum(u.get("prompt_tokens") or 0 for u in t["turns"]),
            "reused_tokens": sum(u.get("reused_metric_delta") or 0 for u in t["turns"]),
            "output_tokens": sum(u.get("output_tokens") or 0 for u in t["turns"]),
            "max_prompt": max([u.get("prompt_tokens") or 0 for u in t["turns"]] or [0]),
            "median_decode_tok_s": med([u.get("decode_tok_s") for u in t["turns"]]),
            "median_ttft_s": med(ttft), "ttft_per_turn_s": ttft,
            "rejected": sum(sum(u.get("rejected", {}).values()) for u in t["turns"]),
            "longest_identical_run": repeats(t),
            "metrics_delta_sampled": {k.replace("carthage_", ""): b.get(k, 0) - a.get(k, 0) for k in CTR} if samples else None})
    s = d["score"]; last = samples[-1]["m"] if samples else {}
    return {"name": name, "engine": d["engine"], "passed": s["passed"], "wall_s": s["wall_s"],
            "tasks_per_hour": s["successful_tasks_per_hour"], "timeouts": s["timeouts"], "turns": s["turns"],
            "output_tokens": s["output_tokens"], "peak_vram_mib": d["peak_vram_mib"], "thinking": d.get("thinking"),
            "server_startup_blocks": (d.get("server_startup") or {}).get("expert_cache_blocks"),
            "server_shutdown": d.get("server_shutdown"), "rejection_lines": len(d.get("server_rejection_lines") or []),
            "metrics_final": {k.replace("carthage_", ""): v for k, v in last.items() if any(x in k for x in ("snapshot", "reuse", "repeat", "prompt", "generated", "ttft"))},
            "median_ttft_s": med([x for t in out for x in t.get("ttft_per_turn_s", [])]),
            "median_decode_tok_s": med([u.get("decode_tok_s") for t in d["tasks"] for u in t.get("turns", [])]),
            "tasks": out}
natives = [a.split("=") for a in sys.argv[1:]]
rows = {n: row(n, p, m if m else None) for n, p, m in [(x[0], x[1], x[2] if len(x) > 2 else "") for x in natives]}
refs = {n: row(n, p) for n, p in REF.items()}
names = [t["task"] for t in refs["kat_off"]["tasks"]]
freq = {n: sum(r["tasks"][i]["outcome"] == "pass" for r in refs.values()) for i, n in enumerate(names)}
ref_p = [r["passed"] for r in refs.values()]
diff = []
for i, n in enumerate(names):
    o = {k: r["tasks"][i]["outcome"] for k, r in rows.items()}
    l = refs["kat_off"]["tasks"][i]["outcome"]
    if any((v == "pass") != (l == "pass") for v in o.values()):
        diff.append({"task": n, "kat_off": l, **o, "llama_pass_of_8": freq[n]})
res = {"native": rows, "reference_summary": {k: {x: v[x] for x in ("passed", "wall_s", "tasks_per_hour", "timeouts", "median_ttft_s", "median_decode_tok_s")} for k, v in refs.items()},
       "reference_8row": {"mean": round(st.mean(ref_p), 2), "sd": round(st.stdev(ref_p), 2), "rows": ref_p},
       "llama_pass_of_8": freq, "differences_vs_kat_off": diff}
json.dump(res, open(S / "analysis.json", "w"), indent=1)
for k, r in rows.items():
    print(k, {x: r[x] for x in ("passed", "wall_s", "tasks_per_hour", "timeouts", "turns", "output_tokens", "peak_vram_mib", "median_ttft_s", "median_decode_tok_s")})
    for t in r["tasks"]:
        print(f"  {t['task']:11s} {t['outcome'][:14]:14s} {t.get('wall_s')!s:>6} t{t.get('turns')} p{t.get('prompt_tokens')} r{t.get('reused_tokens')} o{t.get('output_tokens')} ttft{t.get('median_ttft_s')} tok/s{t.get('median_decode_tok_s')} rep{t.get('longest_identical_run')} rej{t.get('rejected')} {t.get('metrics_delta_sampled')}")
    print("  final", r["metrics_final"], r["server_shutdown"])
print("ref", res["reference_8row"]); print("diffs:")
for x in diff: print(" ", x)
