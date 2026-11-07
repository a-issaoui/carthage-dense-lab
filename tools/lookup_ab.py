#!/usr/bin/env python3
"""N5 E71: an A/B of engine configurations (environment knobs, read once per process) on tools/lookup_bench.py, the
arms interleaved round by round so a slow drift (clocks, temperature) falls on all of them alike, and compared paired by
prompt (N5 E68: prompts are the sampling unit). Queue 42a ran its two lookup_bench arms back to back, and their 0.5-0.7%
run-to-run spread swamped a 0.2% effect.

  python3 tools/lookup_ab.py MODEL PROMPTS.json OUTDIR --arm NAME:K=V,K=V --arm ... [--rounds 3]
        --config K:NGRAM[:DK] [--config ...] [--draft DRAFT.cbin] [--max-new 256]   (--rounds even, default 4)

Each round runs every arm's lookup_bench once (--reps 2: one warm-up and one timed run per prompt and config), the
order reversed every other round (A B, B A, ...: an even number of rounds, so a linear drift falls on every arm alike;
Codex r1 #1); a first round runs and is discarded (E61: a process can start
before the boost clock). Every variable any arm sets is removed from the inherited environment first. Per config and
arm: the speed-up over the base arm = sum of the base's timed seconds / the arm's (the tokens are equal: exactness),
its 95% interval from a paired bootstrap over prompts (seeded: deterministic), and the pass ratio sum P(base) / sum
P(arm), P = draft passes + lookup passes + plain steps (1 when the arms are byte-identical, which "counters_equal"
checks prompt by prompt and round by round, the verify counters included). Arms whose outputs differ (a prompt's token
count or token digest) are refused: the speed-up assumes equal work. Writes OUTDIR/summary.json. Run under
tools/measuring_lock.py."""
import argparse
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESAMPLES = 2000  # bootstrap resamples: the interval's Monte Carlo error ~1 / sqrt(2000) of its width, below the
#                   0.1% the queues read [calc]
SEED = 0


def arm(text: str) -> tuple[str, dict]:
    name, sep, kv = text.partition(":")
    pairs = [p.split("=", 1) for p in kv.split(",") if p]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not sep or name == "summary" or name.startswith(".") or \
            any(len(p) != 2 or not p[0] for p in pairs):  # the name is a file name in OUTDIR (Codex r1 #6)
        raise argparse.ArgumentTypeError(f"--arm NAME:K=V,K=V, got {text!r}")
    return name, dict(pairs)


def passes(det: dict) -> int:
    return det["draft"][0] + det["lookup"][0] + det["spec"]["plain_steps"]


def compare(base: list[dict], other: list[dict], config: str) -> dict:
    """base / other: one lookup_bench result per round. Paired by prompt: seconds summed over rounds."""
    def per_prompt(runs: list[dict]) -> dict:
        out: dict = {}
        for r in runs:
            names = [row["name"] for row in r["prompts"]]
            if len(set(names)) != len(names):
                raise SystemExit(f"{config}: duplicate prompt names")  # Codex r1 #5
            for row in r["prompts"]:
                d = row["detail"][config]
                o = out.setdefault(row["name"], {"secs": 0.0, "passes": 0, "counts": [], "out": (d["tokens"],
                                                                                              row.get("tokens_sha"))})
                if o["out"] != (d["tokens"], row.get("tokens_sha")):
                    raise SystemExit(f"{config} {row['name']}: the output changed between rounds")
                o["secs"] += d["secs"]
                o["passes"] += passes(d)  # every round (Codex r1 #3)
                o["counts"].append({k: d[k] for k in ("draft", "lookup", "spec", "verify")})
        return out
    b, o = per_prompt(base), per_prompt(other)
    if b.keys() != o.keys():
        raise SystemExit(f"{config}: the arms ran different prompts")
    names = sorted(b)
    if any(b[n]["out"] != o[n]["out"] for n in names):  # Codex r1 #2: equal work, or the speed-up means nothing
        raise SystemExit(f"{config}: the arms' outputs differ: {[n for n in names if b[n]['out'] != o[n]['out']]}")
    def speedup(sample: list[str]) -> float:
        return sum(b[n]["secs"] for n in sample) / sum(o[n]["secs"] for n in sample)
    rng = random.Random(SEED)
    boot = sorted(speedup([rng.choice(names) for _ in names]) for _ in range(RESAMPLES))
    return {"speedup": round(speedup(names), 5),
            "ci95": [round(boot[int(0.025 * RESAMPLES)], 5), round(boot[int(0.975 * RESAMPLES) - 1], 5)],
            "pass_ratio": round(sum(b[n]["passes"] for n in names) / sum(o[n]["passes"] for n in names), 5),
            "counters_equal": all(b[n]["counts"] == o[n]["counts"] for n in names),
            "prompts": len(names)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="interleaved lookup_bench A/B, paired by prompt (N5 E71)")
    ap.add_argument("model", type=Path)
    ap.add_argument("prompts", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--arm", type=arm, action="append", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--config", action="append", required=True)
    ap.add_argument("--draft", type=Path)
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args(argv)
    arms = dict(a.arm)
    if len(arms) != len(a.arm) or len(arms) < 2:
        ap.error("at least two arms, with distinct names")
    if a.rounds < 2 or a.rounds % 2:
        ap.error("--rounds must be even and >= 2 (each arm first and last equally often)")
    owned = {k for e in arms.values() for k in e}
    a.outdir.mkdir(parents=True, exist_ok=True)
    extra = [f"--config={c}" for c in a.config] + ["--reps", "2", "--max-new", str(a.max_new)]
    if a.draft:
        extra += ["--draft", str(a.draft)]
    results: dict = {n: [] for n in arms}
    order = list(arms)
    for rnd in range(a.rounds + 1):  # round 0 is discarded (E61)
        for name in (order if rnd % 2 == 0 else order[::-1]):
            out = a.outdir / f"{name}_r{rnd}.json"
            env = {k: v for k, v in os.environ.items() if k not in owned} | arms[name]
            r = subprocess.run([sys.executable, str(ROOT / "tools/lookup_bench.py"), str(a.model), str(a.prompts),
                                str(out)] + extra, env=env, capture_output=True, text=True)
            (a.outdir / f"{name}_r{rnd}.log").write_text(r.stdout + r.stderr)
            if r.returncode:
                raise SystemExit(f"lookup_bench {name} round {rnd} failed (rc {r.returncode}): {r.stderr[-500:]}")
            if rnd:
                results[name].append(json.loads(out.read_text()))
    base = order[0]
    configs = results[base][0]["configs"]
    summary = {"model": str(a.model), "base": base, "rounds": a.rounds, "arms": arms,
               "compare": {n: {c: compare(results[base], results[n], c) for c in ["plain"] + configs}
                           for n in order[1:]}}
    (a.outdir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for n, cs in summary["compare"].items():
        for c, v in cs.items():
            print(f"{n} / {base} {c}: x{v['speedup']} [{v['ci95'][0]}, {v['ci95'][1]}] passes x{v['pass_ratio']} "
                  f"counters_equal {v['counters_equal']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
