#!/usr/bin/env python3
"""Fetch the task-suite data for tools/quality.py from pinned upstream dataset revisions.

The quality gate's task suite (ARC-Easy, HellaSwag, LAMBADA) was never runnable in the
standalone tree: its JSON files existed only in the read-only historical checkout.  This
tool downloads fixed commits of the public datasets, applies the lm-evaluation-harness
text preprocessing, selects two disjoint item sets (A and B) with a seeded permutation,
and writes ``data/tasks/{arc_easy,hellaswag,lambada}.json`` plus a manifest with every
source URL and SHA-256.  Nothing here is used for calibration.

    python3 tools/fetch_task_data.py            # -> data/tasks/
    python3 tools/quality.py items qwen3 --task-data data/tasks
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/datasets/{repo}/resolve/{sha}/{path}"
SOURCES = {
    "arc_easy": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "ARC-Easy/test-00000-of-00001.parquet"),
    "hellaswag": ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76",
                  "data/validation-00000-of-00001.parquet"),  # the test split is unlabeled
    "lambada": ("EleutherAI/lambada_openai", "900124bf3b8235c6daf21033af9948b3f07346c4", "en/test/en.parquet"),
}


def fetch(repo: str, sha: str, path: str) -> tuple[bytes, str]:
    url = HF.format(repo=repo, sha=sha, path=path)
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read(), url


def hellaswag_preprocess(text: str) -> str:
    """lm-evaluation-harness hellaswag.preprocess."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def convert(name: str, table) -> list[dict]:
    rows = table.to_pylist()
    out = []
    if name == "arc_easy":
        for r in rows:
            labels = list(r["choices"]["label"])
            out.append({"q": r["question"], "choices": list(r["choices"]["text"]), "label": labels.index(r["answerKey"])})
    elif name == "hellaswag":
        for r in rows:
            ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
            out.append({"ctx": hellaswag_preprocess(r["activity_label"] + ": " + ctx),
                        "choices": [hellaswag_preprocess(e) for e in r["endings"]], "label": int(r["label"])})
    else:
        out = [{"text": r["text"]} for r in rows]
    return out


def main() -> None:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "tasks")
    ap.add_argument("--per-split", type=int, default=500, help="items per task in each of set A and set B")
    ap.add_argument("--seed", type=int, default=20261024)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "per_split": args.per_split, "selection": "seeded permutation; A = first n, "
                "B = next n (disjoint)", "files": {}}
    for name, (repo, sha, path) in SOURCES.items():
        raw, url = fetch(repo, sha, path)
        items = convert(name, pq.read_table(io.BytesIO(raw)))
        if len(items) < 2 * args.per_split:
            raise ValueError(f"{name}: {len(items)} items < 2 x {args.per_split}")
        order = list(range(len(items)))
        random.Random(args.seed).shuffle(order)
        data = {"A": [items[i] for i in order[:args.per_split]],
                "B": [items[i] for i in order[args.per_split:2 * args.per_split]],
                "source_indices": {"A": order[:args.per_split], "B": order[args.per_split:2 * args.per_split]}}
        target = args.out / f"{name}.json"
        target.write_text(json.dumps(data, ensure_ascii=False) + "\n")
        manifest["files"][name] = {"url": url, "source_sha256": hashlib.sha256(raw).hexdigest(),
                                   "source_items": len(items), "output": str(target.relative_to(ROOT)),
                                   "output_sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
        print(f"{name}: {len(items)} source items -> {target}")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
