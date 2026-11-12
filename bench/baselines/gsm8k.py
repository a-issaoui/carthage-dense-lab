"""GSM8K through every engine with the same token-id prompts and the same scorer (tools/gsm8k_eval.py's pinned set C:
500 problems, 4-shot chain of thought, exact numeric match).

  python3 bench/baselines/gsm8k.py prep [SET]            tokenize the pinned prompts -> reports/baselines/gsm8k_SET_ids.json
  python3 bench/baselines/gsm8k.py score [--set SET] OUT.json RUN_DIR [...]   accuracy of driver gsm8k rows; paired
                                                                  delta vs the first run (bootstrap 95% CI) -> OUT.json
  python3 bench/baselines/gsm8k.py pooled OUT.json --look interim|final --lower L SET:BASE:CAND [...]   FIXES G266:
      the sequential non-inferiority gate over the sets' pooled paired diffs (Pocock, 2 looks); exit 0 PASS,
      3 CONTINUE, 1 FAIL
SET: C (default, 500 items) or D (the 619 remaining test items, docs/GATES.md amendment 2026-10-27).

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

SETS = {"C": gsm8k_eval.EXT, "D": gsm8k_eval.EXT_D}


def ids_path(s: str) -> Path:
    return ROOT / f"reports/baselines/gsm8k_{s}_ids.json"


def meta_path(s: str) -> Path:
    """prep's record: which items an ids file tokenizes and the ids file's own hash (scored runs must match both)."""
    return ROOT / f"reports/baselines/gsm8k_{s}_ids.meta.json"


def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODELS["qwen3-0.6b"][0], local_files_only=True)


def items(s: str = "C"):
    if s not in SETS:
        raise SystemExit(f"unknown set {s!r} (C or D)")
    raw = SETS[s].read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != SETS[s].with_suffix(".sha256").read_text().strip():
        raise SystemExit("gsm8k items changed since pinning")
    return json.loads(raw)[s], sha


def prep(s: str = "C", out: Path | None = None):
    its, sha = items(s)
    t = tok()
    ids = []
    for it in its:
        x = t.encode(it["prompt"], add_special_tokens=True)
        if t.decode(x, skip_special_tokens=True) != it["prompt"]:
            raise SystemExit(f"token round-trip failed for item {it['i']}")
        ids.append(x)
    data = json.dumps(ids)
    if out is not None:  # a check run: compare without writing the pinned files
        out.write_text(data)
        return
    ids_path(s).write_text(data)
    meta_path(s).write_text(json.dumps({"set": s, "items_sha256": sha,
                                        "ids_sha256": hashlib.sha256(data.encode()).hexdigest()}, indent=1) + "\n")
    print(f"{len(ids)} prompts ({min(map(len, ids))} - {max(map(len, ids))} tokens), items sha {sha[:12]} -> {ids_path(s)}")


def results(run_dir, s: str = "C"):
    its, sha = items(s)
    # the run must have generated from this set's prompts: its input file is this set's ids file, unchanged since prep
    wl = json.loads((Path(run_dir) / "run.json").read_text())["workload"]
    if not wl.startswith("gsm8k:") or (HERE / wl.split(":", 1)[1]).resolve() != ids_path(s).resolve():
        raise SystemExit(f"{run_dir}: generated from {wl!r}, not set {s}'s ids file")
    meta = json.loads(meta_path(s).read_text())
    if meta["items_sha256"] != sha or hashlib.sha256(ids_path(s).read_bytes()).hexdigest() != meta["ids_sha256"]:
        raise SystemExit(f"set {s}: ids file or items changed since prep")
    rows = {r["item"]: r["tok"] for r in map(json.loads, open(Path(run_dir) / "driver.jsonl")) if r.get("kind") == "gsm8k"}
    if sorted(rows) != list(range(len(its))):
        raise SystemExit(f"{run_dir}: {len(rows)} / {len(its)} items")
    t = tok()
    out = []
    for k, it in enumerate(its):
        pred = gsm8k_eval.extract(t.decode(rows[k], skip_special_tokens=False))
        out.append(pred is not None and abs(pred - it["gold"]) < 1e-6)
    return np.array(out, dtype=float), sha


def score(dirs, n_boot=10000, seed=0, s: str = "C", tail: float = 0.025):
    """tail: each side's bootstrap tail (0.025: the 95% interval; 0.0125: 97.5%, GATES amendment 2026-10-28d)."""
    base, _ = results(dirs[0], s)
    summary = []
    for d in dirs:
        c, sha = results(d, s)
        row = {"run": str(d), "set": s, "acc": float(c.mean()), "correct": int(c.sum()), "n": len(c), "items_sha256": sha}
        if d != dirs[0]:
            diff = c - base
            rng = np.random.default_rng(seed)
            boots = np.sort([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
            ci = [float(boots[int(tail * n_boot)] * 100), float(boots[int((1 - tail) * n_boot)] * 100)]
            row.update(delta_pts=float(diff.mean() * 100), ci=ci, ci_level=1 - 2 * tail)
            if tail == 0.025:
                row["ci95"] = ci
        summary.append(row)
        extra = f"  vs first {row['delta_pts']:+.1f} [{row['ci'][0]:+.1f}, {row['ci'][1]:+.1f}]" if "delta_pts" in row else ""
        print(f"{d}: {row['acc'] * 100:.1f}% ({row['correct']} / {row['n']}){extra}")
    return summary


# Pocock's constant per-look level for 2 equally spaced looks at an overall two-sided 0.05 (Pocock 1977, Biometrika
# 64(2): 191-199, table 1: nominal 0.0294 per look), as a one-side bootstrap tail
POCOCK_2_TAIL = 0.0147


def pooled_decision(diffs, tail: float, lower: float, final: bool, n_boot: int = 10000, seed: int = 0) -> dict:
    """FIXES G266: the sequential non-inferiority gate over several sets' paired diffs (candidate - base, one array
    per set, values in {-1, 0, 1}); the bootstrap resamples within each set (stratified), so every resample keeps the
    sets' sizes. PASS iff the CI's lower bound >= lower; FAIL iff its upper bound < lower, or at the final look when
    it is still undecided; else CONTINUE."""
    if not diffs or any(len(d) == 0 for d in diffs):
        raise SystemExit("pooled: no paired items")
    ds = [np.asarray(d, dtype=float) for d in diffs]
    if any(not np.isin(d, (-1.0, 0.0, 1.0)).all() for d in ds):
        raise SystemExit("pooled: paired diffs must be -1, 0 or 1 per item")
    n = sum(len(d) for d in ds)
    rng = np.random.default_rng(seed)
    boots = np.zeros(n_boot)
    for d in ds:
        boots += d[rng.integers(0, len(d), (n_boot, len(d)))].sum(axis=1)
    boots = np.sort(boots / n)
    ci = [float(boots[int(tail * n_boot)] * 100), float(boots[int((1 - tail) * n_boot)] * 100)]
    decision = "PASS" if ci[0] >= lower else "FAIL" if ci[1] < lower or final else "CONTINUE"
    return {"n": n, "sets": [len(d) for d in ds], "delta_pts": float(sum(d.sum() for d in ds) / n * 100), "ci": ci,
            "ci_level": 1 - 2 * tail, "lower": lower, "final": final, "decision": decision}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["prep"] and len(a) <= 2:
        prep(a[1] if len(a) == 2 else "C")
    elif a[:1] == ["score"] and len(a) >= 3:
        st = "C"
        if a[1] == "--set":
            st, a = a[2], a[:1] + a[3:]
        Path(a[1]).write_text(json.dumps(score(a[2:], s=st), indent=1) + "\n")
    elif a[:1] == ["pooled"] and len(a) >= 6 and a[2] == "--look" and a[3] in ("interim", "final") and a[4] == "--lower":
        pairs = [x.split(":", 2) for x in a[6:]]
        if not pairs or any(len(p) != 3 for p in pairs):
            raise SystemExit("pooled: pairs are SET:BASE_RUN:CANDIDATE_RUN")
        ds = []
        for st, b, c in pairs:
            (rb, shb), (rc, shc) = results(b, st), results(c, st)
            if shb != shc:
                raise SystemExit(f"pooled: {b} and {c} scored different items")
            ds.append(rc - rb)
        r = pooled_decision(ds, tail=POCOCK_2_TAIL, lower=float(a[5]), final=a[3] == "final")
        r["pairs"] = [":".join(p) for p in pairs]
        Path(a[1]).write_text(json.dumps(r, indent=1) + "\n")
        print(f"pooled n {r['n']}: {r['delta_pts']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] "
              f"({r['ci_level'] * 100:.2f}%) -> {r['decision']}")
        sys.exit(0 if r["decision"] == "PASS" else 3 if r["decision"] == "CONTINUE" else 1)
    else:
        raise SystemExit(__doc__)
