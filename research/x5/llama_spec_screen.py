"""X5 fair 7B comparison: summarise llama.cpp W1 runs (bench/baselines/run.py rows under
reports/baselines/runs/ENGINE/qwen2.5-7b/w1/TAG): decode median / min / max over runs x passages, TTFT median, peak
VRAM and the over-cap verdict (judged at VRAM_KILL_MB 3400), and whether the greedy tokens equal a reference tag's.
  python3 research/x5/llama_spec_screen.py ENGINE REF_TAG TAG [TAG ...]
"""
import json
import statistics as st
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "reports/baselines/runs"


def load(engine, tag):
    d = RUNS / engine / "qwen2.5-7b/w1" / tag
    rows = [json.loads(ln) for ln in open(d / "driver.jsonl")]
    w = [r for r in rows if r["kind"] == "w1"]
    meta = json.loads((d / "run.json").read_text())
    return w, meta


def main():
    engine, ref_tag, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
    ref = {(r["run"], r["passage"]): r["tok"] for r in load(engine, ref_tag)[0]}
    ref_by_passage = {p: t for (_, p), t in ref.items()}
    for tag in tags:
        try:
            w, meta = load(engine, tag)
        except (OSError, ValueError) as e:
            print(json.dumps({"tag": tag, "missing": str(e)[:120]}))
            continue
        dec = [r["decode"] for r in w]
        same = all(r["tok"] == ref_by_passage.get(r["passage"]) for r in w)
        print(json.dumps({"tag": tag, "n": len(dec), "decode_median": round(st.median(dec), 2) if dec else None,
                          "decode_min": round(min(dec), 2) if dec else None,
                          "decode_max": round(max(dec), 2) if dec else None,
                          "ttft_median_s": round(st.median(r["ttft"] for r in w), 3) if w else None,
                          "peak_mib": meta.get("peak_vram_total_mib"), "over_cap": meta.get("over_cap"),
                          "rc": meta.get("rc"), "tokens_equal_ref": same,
                          "extra": meta["cfg"].get("extra"), "ngl": meta["cfg"].get("ngl")}))


if __name__ == "__main__":
    main()
