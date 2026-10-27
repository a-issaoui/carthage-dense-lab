#!/usr/bin/env python3
"""Mixed-domain corpus for calibration and held-out evaluation, split BY DOCUMENT (never by token offset).

Domains (each document gets a stable id; split = sha1(domain:id) bucket, so the split never depends on ordering):
  prose  - WikiText-2 *train* articles (the WikiText-2 *test* split is kept separately as a perplexity domain)
  code   - CodeSearchNet Python functions (CoIR corpus, local HF cache)
  math   - GSM8K train problems with worked answers
  multi  - Wikipedia fr / de / es / zh / ar articles (streamed once, then cached here)

Output: artifacts/corpus/<domain>.jsonl with {"id", "split", "text"}; 10% of documents per domain are "eval".

    python3 w3c/data.py
"""
import hashlib
import json
import os
import re
import sys
from typing import Iterable, cast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

EVAL_PERCENT = 10
MULTI_LANGS = ("fr", "de", "es", "zh", "ar")
MULTI_PER_LANG = 120
CODE_DOCS = 6000
MAX_CHARS = 6000  # long documents are truncated so one article cannot dominate a domain


def split_of(domain: str, doc_id: str) -> str:
    h = int(hashlib.sha1(f"{domain}:{doc_id}".encode()).hexdigest()[:8], 16)
    return "eval" if h % 100 < EVAL_PERCENT else "calib"


def wikitext_articles(path: str):
    """WikiText raw files: an article starts at a ' = Title = ' line (exactly one '=' on each side)."""
    title, buf = None, []
    head = re.compile(r"^ = [^=].* = $")
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\n")
            if head.match(s):
                if title is not None and buf:
                    yield title, "".join(buf)
                title, buf = s.strip(" ="), [line]
            elif title is not None:
                buf.append(line)
    if title is not None and buf:
        yield title, "".join(buf)


def build_prose():
    for i, (title, text) in enumerate(wikitext_articles(paths.WT2_TRAIN)):
        yield f"wt2train:{i}:{title}", text


def build_code():
    from datasets import load_dataset
    ds = load_dataset("CoIR-Retrieval/code_search_net-ccr-python-queries-corpus")
    split = ds[list(ds.keys())[0]]
    n = 0
    for row in cast(Iterable[dict], split):  # rows of a datasets split are dicts
        if row.get("language", "python") != "python" or len(row["text"]) < 200:
            continue
        yield f"csn:{row['_id']}", row["text"]
        n += 1
        if n >= CODE_DOCS:
            break


def build_math():
    from datasets import load_dataset
    for i, row in enumerate(cast(Iterable[dict], load_dataset("openai/gsm8k", "main", split="train"))):
        yield f"gsm8k:{i}", f"Question: {row['question']}\nAnswer: {row['answer']}\n"


def build_multi():
    from datasets import load_dataset
    for lang in MULTI_LANGS:
        stream = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
        n = 0
        for row in stream:
            if len(row["text"]) < 1500:
                continue
            yield f"wiki-{lang}:{row['id']}", row["text"]
            n += 1
            if n >= MULTI_PER_LANG:
                break


BUILDERS = {"prose": build_prose, "code": build_code, "math": build_math, "multi": build_multi}


def main():
    out = paths.out_dir(paths.CORPUS)
    for domain, fn in BUILDERS.items():
        path = os.path.join(out, f"{domain}.jsonl")
        if os.path.exists(path):
            print(f"{domain}: cached ({path})")
            continue
        counts = {"calib": 0, "eval": 0}
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for doc_id, text in fn():
                s = split_of(domain, doc_id)
                counts[s] += 1
                f.write(json.dumps({"id": doc_id, "split": s, "text": text[:MAX_CHARS]}, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
        print(f"{domain}: {counts}")
    os._exit(0)  # the streaming client's threads can abort at interpreter teardown; the files are complete here


if __name__ == "__main__":
    main()
