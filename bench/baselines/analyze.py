"""Summarise the baseline runs (reports/baselines/runs, ppl/, gsm8k/) into reports/baselines/results.json and print the
tables. Estimators as in Phase 3: decode = median over every timed run x passage of (TG - 1) / (t_last - t_first); TTFT =
median of the first token's host arrival; peak VRAM = the run's nvidia-smi maximum (total, 100 ms samples). Quality
band of a perplexity (Phase 3 PROTOCOL.md section 5): Q1 <= +3%, Q2 <= +8%, Q3 above, vs the fp32 reference.

  python3 bench/baselines/analyze.py
"""
import json
import statistics as st

from common import REF, ROOT, RUNS

OUT = ROOT / "reports/baselines"


def band(pct):
    return "Q1" if pct <= 3 else "Q2" if pct <= 8 else "Q3"


def rows(path, kind):
    return [r for r in map(json.loads, open(path)) if r.get("kind") == kind]


def main():
    ref = json.loads((REF / "qwen3-0.6b/manifest.json").read_text())["ppl"]
    res = {"reference_ppl": ref, "speed": {}, "ppl": {}, "gsm8k": {}}
    for run in sorted(RUNS.glob("*/qwen3-0.6b/*/*/run.json")):
        meta = json.loads(run.read_text())
        if meta.get("rc") != 0:
            continue
        eng, wl, tag = meta["engine"], meta["workload"], meta["tag"]
        d = run.parent / "driver.jsonl"
        key = f"{eng}|{wl}|{tag}"
        if wl in ("w1", "w128", "w1s") or wl.startswith("wlong:"):
            k = "wlong" if wl.startswith("wlong:") else wl
            rs = rows(d, k)
            res["speed"][key] = {"engine": eng, "workload": wl, "tag": tag, "decode": st.median(r["decode"] for r in rs),
                                 "decode_range": [min(r["decode"] for r in rs), max(r["decode"] for r in rs)],
                                 "ttft_ms": 1000 * st.median(r["ttft"] for r in rs), "n": len(rs),
                                 "peak_vram_mib": meta.get("peak_vram_total_mib"), "kv_cache": meta.get("kv_cache"),
                                 "converged": all(w["converged"] for w in rows(d, "warmup"))}
        elif wl == "w2":
            for n in (4, 8):
                rs = [r for r in rows(d, "w2") if r["n"] == n]
                if rs:
                    res["speed"][f"{key}|n{n}"] = {"engine": eng, "workload": f"w2 n={n}", "tag": tag,
                                                   "agg": st.median(r["agg"] for r in rs), "n": len(rs),
                                                   "peak_vram_mib": meta.get("peak_vram_total_mib"),
                                                   "converged": all(w["converged"] for w in rows(d, "warmup")
                                                                    if w.get("n") == n)}
    for p in sorted((OUT / "ppl").glob("*.json")):
        r = json.loads(p.read_text())
        v = r.get("band_ppl", r["harness_ppl"])
        pct = 100 * (v / ref - 1)
        ok = r.get("validated") is True  # round-2 H4: an unvalidated measurement is shown, never banded
        res["ppl"][p.stem] = {"ppl": v, "pct_vs_fp32": pct, "band": band(pct) if ok else None, "validated": ok}
    for p in sorted((OUT / "gsm8k").glob("*.json")):
        res["gsm8k"][p.stem] = json.loads(p.read_text())
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"fp32 reference perplexity {ref:.4f}")
    for _, v in sorted(res["speed"].items()):
        if "decode" in v:
            print(f"{v['engine']:24s} {v['workload']:12s} decode {v['decode']:7.1f} tok/s "
                  f"[{v['decode_range'][0]:.1f}-{v['decode_range'][1]:.1f}] TTFT {v['ttft_ms']:7.1f} ms "
                  f"peak {v['peak_vram_mib']} MiB {v.get('kv_cache') or ''}{'' if v['converged'] else ' UNSTABLE'}")
        else:
            print(f"{v['engine']:24s} {v['workload']:12s} aggregate {v['agg']:7.1f} tok/s peak {v['peak_vram_mib']} MiB"
                  f"{'' if v['converged'] else ' UNSTABLE'}")
    for k, v in res["ppl"].items():
        print(f"ppl {k:24s} {v['ppl']:.4f} ({v['pct_vs_fp32']:+.2f}%, {v['band']}){'' if v['validated'] else ' NOT VALIDATED'}")


if __name__ == "__main__":
    main()
