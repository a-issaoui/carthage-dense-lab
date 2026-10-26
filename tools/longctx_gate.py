#!/usr/bin/env python3
"""Long-context quality gate on the one-row DECODE path.

``quality.py`` scores 256-token contexts and ``llscore`` feeds continuations in
16-row chunks, so neither exercises the one-row decode attention at long
positions, where DT1 / KV8 / AS1 run. Here each window of ``--window`` tokens
(default 4,096) is prefilled up to ``--window - --score`` tokens and the rest is
teacher-forced one token per step through ``carthage-native tfscore`` (the
``run_rows(1)`` path of real decode); every decoded token's NLL and greedy token
is recorded.

    longctx_gate.py items                         windows from WikiText-2 test + the repository source corpus
    longctx_gate.py run TAG CBIN [--env K=V ...]  score every window (launch config of the artifact + overrides)
    longctx_gate.py delta REF CAND                paired per-window mean-NLL delta, bootstrap CI, greedy agreement

Gate (same threshold as quality.py's LM NLL): the upper 95% bootstrap bound of
the per-window mean NLL delta must be <= +0.05 nats on each corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "quality" / "longctx"
TOKENIZER = ROOT / "models" / "hf" / "Qwen3-0.6B"
CORPORA = {"wt2": ROOT / "data" / "wikitext2-test.raw", "src": ROOT / "data" / "carthage-source-eval.raw"}
D_NLL_MAX = 0.05


def items(window: int, score: int, max_windows: int) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=False, local_files_only=True)
    manifest = {"window": window, "score": score, "tokenizer": str(TOKENIZER.relative_to(ROOT)), "corpora": {}}
    staged = {}  # every corpus is validated before any file is written: a failure leaves the old item set whole
    for name, path in CORPORA.items():
        ids = tok(path.read_text(encoding="utf-8"), add_special_tokens=False)["input_ids"]
        rows = [ids[i:i + window] for i in range(0, len(ids) - window + 1, window)][:max_windows]
        if not rows:
            raise SystemExit(f"{name}: {len(ids)} tokens hold no full window of {window}")
        staged[name] = text = "".join(" ".join(map(str, r)) + "\n" for r in rows)
        manifest["corpora"][name] = {"source": str(path.relative_to(ROOT)), "tokens": len(ids), "windows": len(rows),
                                     "sha256": hashlib.sha256(text.encode()).hexdigest()}
        print(f"{name}: {len(ids)} tokens -> {len(rows)} windows of {window}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in staged.items():
        (OUT / f"items_{name}.txt").write_text(text)
    (OUT / "items.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run(tag: str, cbin: Path, overrides: list[str]) -> None:
    from tools.bench_stats import carthage_env, ensure_locked, launch_env
    from tools.quality import model_family

    if model_family(cbin) != "qwen3":  # the items are Qwen3 token ids (TOKENIZER)
        raise SystemExit(f"{cbin}: the long-context items are tokenized for Qwen3 only")
    ensure_locked("longctx_gate.py")
    manifest = json.loads((OUT / "items.json").read_text())
    window, score = manifest["window"], manifest["score"]
    variant = dict(kv.split("=", 1) for kv in overrides)
    environment = launch_env(cbin, os.environ, variant)
    record = {"tag": tag, "cbin": str(cbin.resolve()), "environment": carthage_env(environment), "corpora": {}}
    for name in manifest["corpora"]:
        lines = (OUT / f"items_{name}.txt").read_text()
        command = [str(ROOT / "build" / "carthage-native"), "tfscore", str(cbin), str(window - score), str(window + 8)]
        proc = subprocess.run(command, cwd=ROOT, env=environment, input=lines, capture_output=True, text=True, check=False)
        if proc.returncode:
            raise RuntimeError(f"tfscore failed ({proc.returncode}): {proc.stderr[-800:]}")
        rows = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
        want = manifest["corpora"][name]["windows"]
        if len(rows) != want or any(len(r["nll"]) != score or len(r["argmax"]) != score for r in rows):
            raise RuntimeError(f"tfscore {name}: {len(rows)} windows (expected {want} x {score} scored tokens)")
        record["corpora"][name] = {"nll": [r["nll"] for r in rows], "argmax": [r["argmax"] for r in rows],
                                   "items_sha256": hashlib.sha256(lines.encode()).hexdigest()}
        print(f"{tag} {name}: {len(rows)} windows, mean NLL {np.mean([np.mean(r['nll']) for r in rows]):.5f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(record) + "\n")


def delta(ref: str, cand: str, samples: int = 4000, seed: int = 0) -> dict:
    a = json.loads((OUT / f"{ref}.json").read_text())["corpora"]
    b = json.loads((OUT / f"{cand}.json").read_text())["corpora"]
    rng = np.random.default_rng(seed)
    result = {"reference": ref, "candidate": cand, "threshold_d_nll_max": D_NLL_MAX, "corpora": {}}
    passes = True
    for name in a:
        ha, hb = a[name].get("items_sha256"), b[name].get("items_sha256")  # older records carry no hash
        if (ha and hb and ha != hb) or len(a[name]["nll"]) != len(b[name]["nll"]):
            raise ValueError(f"{name}: reference and candidate scored different windows")
        ra = np.array([np.mean(x) for x in a[name]["nll"]])
        rb = np.array([np.mean(x) for x in b[name]["nll"]])
        d = rb - ra
        boot = [float(d[rng.integers(0, len(d), len(d))].mean()) for _ in range(samples)]
        ga = np.concatenate([np.array(x) for x in a[name]["argmax"]])
        gb = np.concatenate([np.array(x) for x in b[name]["argmax"]])
        ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        ok = ci[1] <= D_NLL_MAX + 1e-12
        passes &= ok
        result["corpora"][name] = {"windows": len(d), "nll_ref": float(ra.mean()), "nll_cand": float(rb.mean()),
                                   "d_nll": float(d.mean()), "d_nll_ci95": ci,
                                   "greedy_agreement": float((ga == gb).mean()), "passes": ok}
        print(f"{name}: dNLL {d.mean():+.5f} [{ci[0]:+.5f}, {ci[1]:+.5f}]  greedy agreement {(ga == gb).mean():.4f}"
              f"  -> {'PASS' if ok else 'FAIL'}")
    result["passes"] = passes
    (OUT / f"delta_{cand}_vs_{ref}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("items")
    p.add_argument("--window", type=int, default=4096)
    p.add_argument("--score", type=int, default=512)
    p.add_argument("--max-windows", type=int, default=64)
    p = sub.add_parser("run")
    p.add_argument("tag")
    p.add_argument("cbin", type=Path)
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    p = sub.add_parser("delta")
    p.add_argument("ref")
    p.add_argument("cand")
    args = ap.parse_args()
    if args.cmd == "items":
        if not 0 < args.score < args.window or args.max_windows <= 0:
            ap.error("need 0 < --score < --window and --max-windows > 0")
        items(args.window, args.score, args.max_windows)
    elif args.cmd == "run":
        run(args.tag, args.cbin, args.env)
    else:
        delta(args.ref, args.cand)


if __name__ == "__main__":
    main()
