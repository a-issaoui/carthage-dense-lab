#!/usr/bin/env python3
"""O16: a GENERATIVE downstream quality task beside tools/quality.py (whose ARC-Easy / HellaSwag / LAMBADA / WikiText NLL
are all scored by log-likelihood). GSM8K multi-step arithmetic reasoning, 4-shot chain of thought, greedy generation
through the real engine path (`carthage-native session`), exact numeric match - a recipe that keeps perplexity but
breaks multi-step generation fails here.

Items: 200 GSM8K test items, fixed seed 0, split A (100, calibration) / B (100, held out); 4 shots = the first 4 train
items, calculator annotations <<...>> stripped. Pinned to data/quality/gsm8k.json (+ data/quality/gsm8k.sha256).

Provenance: copied 2026-10-25 from the historical tree's tools/gsm8k_eval.py with its pinned item file
(sha256 0ce620c8...d81c, byte-identical); adapted to this repository: local tokenizers (tools/quality.py TOKENIZERS),
the accepted launch flags of a known artifact (tools/bench_stats.launch_env), results under reports/quality/suite/.
Token validation: every prompt must round-trip through the model's tokenizer exactly (decode(encode(p)) == p).
DECLARED BEFORE ANY GSM8K MEASUREMENT (2026-10-09): a recipe is admissible on GSM8K if its accuracy delta vs the model's
reference recipe (quality.py's lowest-lm_nll recipe) on the same set is >= -3.0 points (point estimate), with the paired
bootstrap 95% CI always reported. Looser than task_acc's -2.0: 100 generative items are noisier.
Deferred, not skipped: code tasks (HumanEval / MBPP) need sandboxed execution of model output - a separate item.

  gsm8k_eval.py build                 fetch + pin the items (network once)
  gsm8k_eval.py run TAG CBIN SET      greedy generation, scored -> results/closure/quality/gsm8k_TAG_SET.json
  gsm8k_eval.py delta TAG_A TAG_B SET paired accuracy delta (B - A) with a bootstrap CI
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import quality  # noqa: E402  (TOKENIZERS, model_family: the same local tokenizers as the quality suite)
from tools.bench_stats import launch_env  # noqa: E402

DATA = ROOT / "data/quality/gsm8k.json"
OUT = ROOT / "reports/quality/suite"
N_ITEMS, N_SHOTS, MAX_NEW, THRESH_PTS = 200, 4, 256, -3.0


def clean(ans):
    return re.sub(r"<<.*?>>", "", ans)


def gold(ans):
    return float(ans.split("####")[-1].strip().replace(",", ""))


def build():
    import datasets
    if DATA.exists():  # the pinned items are the measurement's identity: never regenerate them in place
        sys.exit(f"{DATA} is already pinned; move it away to re-pin")
    ds = datasets.load_dataset("openai/gsm8k", "main", revision=EXT_REV)
    shots = "".join(f"Question: {ds['train'][i]['question']}\nAnswer: {clean(ds['train'][i]['answer'])}\n\n"
                    for i in range(N_SHOTS))
    idx = np.random.default_rng(0).choice(len(ds["test"]), N_ITEMS, replace=False)
    items = [{"i": int(i), "prompt": shots + f"Question: {ds['test'][int(i)]['question']}\nAnswer:",
              "gold": gold(ds["test"][int(i)]["answer"])} for i in idx]
    d = {"A": items[:N_ITEMS // 2], "B": items[N_ITEMS // 2:], "source": "openai/gsm8k main",
         "fingerprint": getattr(ds["test"], "_fingerprint", None)}
    data = (json.dumps(d, indent=1, sort_keys=True) + "\n").encode()
    DATA.write_bytes(data)
    DATA.with_suffix(".sha256").write_text(hashlib.sha256(data).hexdigest() + "\n")  # the exact file bytes (Codex 45 #4)
    print(f"pinned {N_ITEMS} items -> {DATA}")


STOP = re.compile(r"Question:|Human:|User:|Assistant:|<\|")  # a continuation marker anywhere ends the answer


def extract(text):
    """The answer of the generated text: cut at the first continuation marker (the model often keeps going on the same
    line: '...the answer is 52.Human: Question: ... 3 hours' - fixed 2026-10-09 from the output form, before any recipe
    comparison), then '#### N', else 'the answer is N', else the last number."""
    text = STOP.split(text, maxsplit=1)[0]
    m = re.search(r"####\s*(-?[\d,]*\.?\d+)", text) or re.search(r"answer is\s*\$?(-?[\d,]*\.?\d+)", text)
    nums = [m.group(1)] if m else re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


EXT = ROOT / "data/quality/gsm8k_ext.json"
EXT_REV = "740312add88f781978c0658806c59bc2815b9866"  # openai/gsm8k dataset commit
EXT_URL = "https://huggingface.co/datasets/openai/gsm8k/resolve/{rev}/main/{split}-00000-of-00001.parquet"


EXT_D = ROOT / "data/quality/gsm8k_d.json"
C_SHA256 = "cfbb50885ef379bede0cd3b8fd0dbf15642122a1b5838b4714e21713e5b4f7ff"  # docs/GATES.md section 1


def _pinned_test_tables():
    """train / test rows of the pinned dataset commit, the shot prefix, and the A / B check (shared by C and D)."""
    import io
    import urllib.request
    import pyarrow.parquet as pq
    tables = {}
    for split in ("train", "test"):
        with urllib.request.urlopen(EXT_URL.format(rev=EXT_REV, split=split), timeout=120) as r:
            tables[split] = pq.read_table(io.BytesIO(r.read())).to_pylist()
    shots = "".join(f"Question: {tables['train'][i]['question']}\nAnswer: {clean(tables['train'][i]['answer'])}\n\n"
                    for i in range(N_SHOTS))
    pinned = json.loads(DATA.read_bytes())
    for it in pinned["A"] + pinned["B"]:
        t = tables["test"][it["i"]]
        if shots + f"Question: {t['question']}\nAnswer:" != it["prompt"] or gold(t["answer"]) != it["gold"]:
            sys.exit(f"dataset commit does not reproduce pinned item {it['i']}")
    return tables, shots, {it["i"] for it in pinned["A"] + pinned["B"]}


def build_d():
    """Set D (docs/GATES.md amendment 2026-10-27): every GSM8K test item of the pinned commit not in A, B or C (619),
    same prompt format. Confirmatory only: decided on D alone, never pooled with C (C's results were already seen)."""
    raw = EXT.read_bytes()  # C exactly as frozen (docs/GATES.md): another valid subset would change D
    if hashlib.sha256(raw).hexdigest() != C_SHA256:
        raise SystemExit("set C differs from its frozen SHA-256: D is defined against the frozen C only")
    tables, shots, used = _pinned_test_tables()
    c = json.loads(raw)["C"]
    for it in c:  # C must be reproduced by this commit too
        t = tables["test"][it["i"]]
        if shots + f"Question: {t['question']}\nAnswer:" != it["prompt"] or gold(t["answer"]) != it["gold"]:
            sys.exit(f"dataset commit does not reproduce set C item {it['i']}")
    used |= {it["i"] for it in c}
    items = [{"i": i, "prompt": shots + f"Question: {tables['test'][i]['question']}\nAnswer:",
              "gold": gold(tables["test"][i]["answer"])} for i in range(len(tables["test"])) if i not in used]
    data = (json.dumps({"D": items, "source": f"openai/gsm8k@{EXT_REV} main", "rule": "test items not in A, B or C"},
                       indent=1, sort_keys=True) + "\n").encode()
    EXT_D.write_bytes(data)
    EXT_D.with_suffix(".sha256").write_text(hashlib.sha256(data).hexdigest() + "\n")
    print(f"pinned {len(items)} items (set D) -> {EXT_D}")


def build_ext(n=500, seed=20261025):
    """Set C: n further test items from a pinned dataset commit, disjoint from the pinned A / B items, same prompt
    format (the same 4 train shots). Added 2026-10-25: 100 paired items give +-9 point CIs, too wide to rank recipes.
    Verifies that the pinned A / B prompts are reproduced exactly from this commit before writing anything."""
    import io
    import urllib.request
    import pyarrow.parquet as pq
    tables = {}
    for split in ("train", "test"):
        with urllib.request.urlopen(EXT_URL.format(rev=EXT_REV, split=split), timeout=120) as r:
            tables[split] = pq.read_table(io.BytesIO(r.read())).to_pylist()
    shots = "".join(f"Question: {tables['train'][i]['question']}\nAnswer: {clean(tables['train'][i]['answer'])}\n\n"
                    for i in range(N_SHOTS))
    pinned = json.loads(DATA.read_bytes())
    for it in pinned["A"] + pinned["B"]:
        t = tables["test"][it["i"]]
        if shots + f"Question: {t['question']}\nAnswer:" != it["prompt"] or gold(t["answer"]) != it["gold"]:
            sys.exit(f"dataset commit does not reproduce pinned item {it['i']}")
    used = {it["i"] for it in pinned["A"] + pinned["B"]}
    rest = [i for i in range(len(tables["test"])) if i not in used]
    idx = sorted(np.random.default_rng(seed).choice(len(rest), n, replace=False).tolist())
    items = [{"i": rest[j], "prompt": shots + f"Question: {tables['test'][rest[j]]['question']}\nAnswer:",
              "gold": gold(tables["test"][rest[j]]["answer"])} for j in idx]
    data = (json.dumps({"C": items, "source": f"openai/gsm8k@{EXT_REV} main", "seed": seed}, indent=1, sort_keys=True)
            + "\n").encode()
    EXT.write_bytes(data)
    EXT.with_suffix(".sha256").write_text(hashlib.sha256(data).hexdigest() + "\n")
    print(f"pinned {n} extension items (set C) -> {EXT}")


def run(tag, cbin, S):
    from transformers import AutoTokenizer
    src = EXT if S == "C" else DATA
    raw = src.read_bytes()  # read ONCE: the verified bytes are the ones used (Codex 45 #3)
    sha = hashlib.sha256(raw).hexdigest()
    if sha != src.with_suffix(".sha256").read_text().strip():
        sys.exit("gsm8k items changed since pinning")
    items = json.loads(raw)[S]
    tok = AutoTokenizer.from_pretrained(quality.TOKENIZERS[quality.model_family(cbin)], local_files_only=True)
    lines = []
    for it in items:
        ids = tok.encode(it["prompt"], add_special_tokens=True)
        if tok.decode(ids, skip_special_tokens=True) != it["prompt"]:
            sys.exit(f"token round-trip failed for item {it['i']}")
        lines.append("G " + str(MAX_NEW) + " " + " ".join(map(str, ids)))
    env = launch_env(cbin, os.environ, {})  # the measured launch configuration of a known artifact
    env.update(OMP_PLACES="cores", OMP_PROC_BIND="close")
    r = subprocess.run([str(ROOT / "build/carthage-native"), "session", cbin, "1", "2048"], input="\n".join(lines) + "\n",
                       capture_output=True, text=True, env=env)
    outs = [json.loads(l) for l in r.stdout.split("\n") if l.startswith("{")]
    if r.returncode or len(outs) != len(items):
        sys.exit(f"session failed: rc={r.returncode}, {len(outs)} / {len(items)} results, {r.stderr[-300:]}")
    res = []
    for it, o in zip(items, outs, strict=True):
        text = tok.decode(o["tok"], skip_special_tokens=False)  # keep '<|...|>' so extraction stops there (Codex 45 #1)
        pred = extract(text)
        res.append({"i": it["i"], "gold": it["gold"], "pred": pred,
                    "correct": pred is not None and abs(pred - it["gold"]) < 1e-6, "text": text[:400]})
    acc = sum(x["correct"] for x in res) / len(res)
    OUT.mkdir(parents=True, exist_ok=True)
    OUT.joinpath(f"gsm8k_{tag}_{S}.json").write_text(json.dumps({"tag": tag, "cbin": cbin, "set": S, "acc": acc,
                                                                 "items_sha256": sha, "results": res}, indent=1))
    print(f"{tag} {S}: GSM8K acc {acc * 100:.1f}% ({sum(x['correct'] for x in res)} / {len(res)})")


def delta(ta, tb, S, n_boot=10000, seed=0):
    da = json.loads(OUT.joinpath(f"gsm8k_{ta}_{S}.json").read_text())
    db = json.loads(OUT.joinpath(f"gsm8k_{tb}_{S}.json").read_text())
    if da.get("items_sha256") != db.get("items_sha256"):  # same prompts and golds, not just the same ids (Codex 45 #2)
        sys.exit("runs were made on different item files")
    a = {x["i"]: x["correct"] for x in da["results"]}
    b = {x["i"]: x["correct"] for x in db["results"]}
    keys = sorted(a)
    if keys != sorted(b):
        sys.exit("item sets differ")
    d = np.array([float(b[k]) - float(a[k]) for k in keys])
    rng = np.random.default_rng(seed)
    boots = np.sort([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    pts = d.mean() * 100
    lo, hi = boots[int(0.025 * n_boot)] * 100, boots[int(0.975 * n_boot)] * 100
    verdict = "ADMISSIBLE" if pts >= THRESH_PTS else "NOT ADMISSIBLE"
    print(f"GSM8K {S}: {tb} - {ta} = {pts:+.1f} pts, paired 95% CI [{lo:+.1f}, {hi:+.1f}] -> {verdict} "
          f"(threshold {THRESH_PTS:+.1f} pts, declared 2026-10-09)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build()
    elif cmd == "build-ext":
        build_ext()
    elif cmd == "build-d":
        build_d()
    elif cmd == "run" and len(sys.argv) == 5:
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "delta" and len(sys.argv) == 5:
        delta(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)
