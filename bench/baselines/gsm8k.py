"""GSM8K through every engine with the same token-id prompts and the same scorer (tools/gsm8k_eval.py's pinned set C:
500 problems, 4-shot chain of thought, exact numeric match).

  python3 bench/baselines/gsm8k.py prep                  tokenize the pinned prompts -> reports/baselines/gsm8k_C_ids.json
  python3 bench/baselines/gsm8k.py score OUT.json RUN_DIR [...]   accuracy of driver gsm8k rows; paired delta vs the
                                                                  first run (bootstrap 95% CI) -> OUT.json

Every engine generates exactly 256 tokens greedily with EOS ignored (driver.py gsm8k:FILE); the text is decoded with
special tokens kept and cut at the first stop marker by gsm8k_eval.extract, so a generation that ends at EOS is scored
the same as one that stops there. Prompts are tokenized once, here, and passed as token ids.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from tools import gsm8k_eval  # noqa: E402

from common import MODELS  # noqa: E402

IDS = ROOT / "reports/baselines/gsm8k_C_ids.json"


def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODELS["qwen3-0.6b"][0], local_files_only=True)


def items():
    raw = gsm8k_eval.EXT.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != gsm8k_eval.EXT.with_suffix(".sha256").read_text().strip():
        raise SystemExit("gsm8k items changed since pinning")
    return json.loads(raw)["C"], sha


def prep():
    its, sha = items()
    t = tok()
    ids = []
    for it in its:
        x = t.encode(it["prompt"], add_special_tokens=True)
        if t.decode(x, skip_special_tokens=True) != it["prompt"]:
            raise SystemExit(f"token round-trip failed for item {it['i']}")
        ids.append(x)
    IDS.write_text(json.dumps(ids))
    print(f"{len(ids)} prompts ({min(map(len, ids))} - {max(map(len, ids))} tokens), items sha {sha[:12]} -> {IDS}")


def results(run_dir):
    its, sha = items()
    rows = {r["item"]: r["tok"] for r in map(json.loads, open(Path(run_dir) / "driver.jsonl")) if r.get("kind") == "gsm8k"}
    if sorted(rows) != list(range(len(its))):
        raise SystemExit(f"{run_dir}: {len(rows)} / {len(its)} items")
    t = tok()
    out = []
    for k, it in enumerate(its):
        pred = gsm8k_eval.extract(t.decode(rows[k], skip_special_tokens=False))
        out.append(pred is not None and abs(pred - it["gold"]) < 1e-6)
    return np.array(out, dtype=float), sha


def score(dirs, n_boot=10000, seed=0):
    base, _ = results(dirs[0])
    summary = []
    for d in dirs:
        c, sha = results(d)
        row = {"run": str(d), "acc": float(c.mean()), "correct": int(c.sum()), "n": len(c), "items_sha256": sha}
        if d != dirs[0]:
            diff = c - base
            rng = np.random.default_rng(seed)
            boots = np.sort([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
            row.update(delta_pts=float(diff.mean() * 100), ci95=[float(boots[int(0.025 * n_boot)] * 100),
                                                                 float(boots[int(0.975 * n_boot)] * 100)])
        summary.append(row)
        extra = f"  vs first {row['delta_pts']:+.1f} [{row['ci95'][0]:+.1f}, {row['ci95'][1]:+.1f}]" if "delta_pts" in row else ""
        print(f"{d}: {row['acc'] * 100:.1f}% ({row['correct']} / {row['n']}){extra}")
    return summary


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep()
    elif sys.argv[1] == "score":
        Path(sys.argv[2]).write_text(json.dumps(score(sys.argv[3:]), indent=1) + "\n")
    else:
        raise SystemExit(__doc__)
