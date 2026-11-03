"""N1: long-context NLL on the one-row decode path (carthage-native tfscore, as tools/longctx_gate.py, which is tied to
its Qwen3 item set): windows of WINDOW tokens from WikiText-2 test and the repository source corpus, tokenized with the
model's own tokenizer; each window is prefilled to WINDOW - SCORE and its last SCORE tokens are teacher-forced one per
step. With --prefix P only the last P tokens before the scored ones are kept (same scored tokens, shorter context):
comparing P = WINDOW - SCORE with a short P checks that the long context helps, i.e. that positions beyond the stored
RoPE table work. Needs the GPU (run under tools/measuring_lock.py run --); max_len = WINDOW + 8, so a window beyond the
stored table needs CARTHAGE_ROPE_TABLE in the environment.
  python3 research/n1/long_nll.py OUT.json CBIN TOKENIZER_DIR WINDOW SCORE WINDOWS [--prefix P] [--env K=V ...]
  python3 research/n1/long_nll.py --delta REF.json CAND.json
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CORPORA = {"wt2": ROOT / "data/wikitext2-test.raw", "src": ROOT / "data/carthage-source-eval.raw"}


def run(out, cbin, tok_dir, window, score, windows, prefix, overrides):
    from runtime.native_tokenizer import NativeTokenizer
    from tools.bench_stats import carthage_env, launch_env
    tok = NativeTokenizer(tok_dir)
    env = launch_env(cbin, os.environ, dict(kv.split("=", 1) for kv in overrides))
    keep = prefix if prefix else window - score
    rec = {"cbin": str(Path(cbin).resolve()), "window": window, "score": score, "prefix": keep,
           "environment": carthage_env(env), "corpora": {}}
    for name, path in CORPORA.items():
        ids = tok.encode(path.read_text(encoding="utf-8"), add_special_tokens=False)
        rows = [ids[i:i + window] for i in range(0, len(ids) - window + 1, window)][:windows]
        rows = [r[window - score - keep:] for r in rows]  # the same scored tokens, the last `keep` of context
        cmd = [str(ROOT / "build/carthage-native"), "tfscore", str(cbin), str(keep), str(window)]  # <= the sidecar rows
        p = subprocess.run(cmd, cwd=ROOT, env=env, input="".join(" ".join(map(str, r)) + "\n" for r in rows),
                           capture_output=True, text=True, check=False)
        if p.returncode:
            raise SystemExit(f"tfscore failed ({p.returncode}): {p.stderr[-800:]}")
        res = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
        if len(res) != len(rows) or any(len(r["nll"]) != score for r in res):
            raise SystemExit(f"{name}: {len(res)} windows, expected {len(rows)} x {score}")
        rec["corpora"][name] = {"nll": [r["nll"] for r in res], "argmax": [r["argmax"] for r in res]}
        print(f"{name}: {len(res)} windows, context {keep}, mean NLL {np.mean([np.mean(r['nll']) for r in res]):.5f}")
    Path(out).write_text(json.dumps(rec) + "\n")


def delta(ref, cand, samples=4000):
    a, b = json.loads(Path(ref).read_text()), json.loads(Path(cand).read_text())
    rng = np.random.default_rng(0)
    for name in a["corpora"]:
        x = np.array([np.mean(r) for r in a["corpora"][name]["nll"]])
        y = np.array([np.mean(r) for r in b["corpora"][name]["nll"]])
        d = y - x
        boot = [np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(samples)]
        ga, gb = a["corpora"][name]["argmax"], b["corpora"][name]["argmax"]
        agree = np.mean([u == v for ra, rb in zip(ga, gb, strict=True) for u, v in zip(ra, rb, strict=True)])
        print(f"{name}: {len(d)} windows, ref {x.mean():.5f} cand {y.mean():.5f}, delta {d.mean():+.5f} "
              f"[{np.percentile(boot, 2.5):+.5f}, {np.percentile(boot, 97.5):+.5f}], greedy agreement {agree:.4f}")


if __name__ == "__main__":
    av = sys.argv[1:]
    if av and av[0] == "--delta":
        delta(av[1], av[2])
        sys.exit(0)
    envs, prefix, pos = [], 0, []
    i = 0
    while i < len(av):
        if av[i] == "--env":
            envs.append(av[i + 1]); i += 2
        elif av[i] == "--prefix":
            prefix = int(av[i + 1]); i += 2
        else:
            pos.append(av[i]); i += 1
    if len(pos) != 6:
        raise SystemExit(__doc__)
    run(pos[0], pos[1], pos[2], int(pos[3]), int(pos[4]), int(pos[5]), prefix, envs)
