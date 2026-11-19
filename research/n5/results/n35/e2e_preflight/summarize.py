"""Stage 7 preflight: the per-task table of a scored dry row (evolve.py's record), from the turn records e2e1's proxy
kept for every /v1/messages request: outcome, wall time, prompt and output tokens, decode tok/s, TTFT per turn (the
server's own carthage_ttft_seconds delta and the client's first event), and the reuse counters (the
carthage_prompt_reused_tokens_total delta per turn). CPU only.

    python3 research/n5/results/n35/e2e_preflight/summarize.py ROW.json [ROW.json ...] --out SUMMARY.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def task_summary(t: dict) -> dict:
    turns = t.get("turns") or []
    out_tok = [x.get("output_tokens") or 0 for x in turns]
    prompt = [x.get("prompt_tokens") or 0 for x in turns]
    reused = [x.get("reused_metric_delta") or 0 for x in turns]
    rates = [x["decode_tok_s"] for x in turns if x.get("decode_tok_s")]
    ttft_s = [x.get("ttft_server_s") for x in turns]
    gen_s = [(x.get("output_tokens") or 0) / x["decode_tok_s"] for x in turns if x.get("decode_tok_s")]
    return {
        "task": t["name"], "outcome": t.get("outcome"), "stop_reason": t.get("stop_reason"),
        "wall_s": t.get("wall_s"), "request_s": t.get("request_s"), "eval_cpu_s": t.get("eval_cpu_s"),
        "sessions": t.get("sessions"), "turns": len(turns),
        "tokens": {"prompt": sum(prompt), "output": sum(out_tok), "reused": sum(reused),
                   "reused_share": round(sum(reused) / sum(prompt), 3) if sum(prompt) else None},
        "decode_tok_s": {"median": round(statistics.median(rates), 2) if rates else None,
                         "min": min(rates, default=None), "max": max(rates, default=None),
                         "weighted": round(sum(out_tok) / sum(gen_s), 2) if gen_s and sum(gen_s) else None},
        "ttft_server_s": ttft_s, "ttft_client_s": [x.get("ttft_client_s") for x in turns],
        "ttft_server_total_s": round(sum(x or 0 for x in ttft_s), 1),
        "prompt_tokens_per_turn": prompt, "reused_per_turn": reused, "output_tokens_per_turn": out_tok,
        "getter_ok": sorted({str(x.get("getter_ok")) for x in turns}),
        "tool_rejections": sum(sum((x.get("rejected") or {}).values()) for x in turns),
        "peak_vram_mib": t.get("peak_vram_mib"),
        "plan_turn": None if not t.get("plan_turn") else {
            k: t["plan_turn"].get(k) for k in ("plans", "parsed", "edited_the_tree", "filled_from_config", "wall_s")
            if k in t["plan_turn"]},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("rows", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = []
    for path in a.rows:
        r = json.loads(path.read_text())
        tasks = [task_summary(t) for t in r["tasks"]]
        out.append({"row": path.name, "arm": r.get("arm"), "set": r.get("set"), "scored": r.get("scored"),
                    "invalid": r.get("invalid"), "attempt": r.get("attempt"), "peak_vram_mib": r.get("peak_vram_mib"),
                    "server_oom": r.get("server_oom"), "tasks": tasks})
        for s in tasks:
            print(f"{r.get('arm'):8} {s['task']:10} {str(s['outcome']):12} wall {s['wall_s']:>6} s  sessions "
                  f"{s['sessions']}  turns {s['turns']:>2}  prompt {s['tokens']['prompt']:>6} (reused "
                  f"{s['tokens']['reused']:>6})  out {s['tokens']['output']:>5}  decode {s['decode_tok_s']['weighted']} "
                  f"tok/s  ttft total {s['ttft_server_total_s']} s")
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
