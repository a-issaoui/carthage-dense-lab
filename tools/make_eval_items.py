#!/usr/bin/env python3
"""Create deterministic, document-contained token windows for native llscore."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]


def documents(text: str) -> list[str]:
    # WikiText article headings are standalone lines such as " = Name = ".
    chunks = re.split(r"(?m)^(?:\s*=\s+[^\n]+?\s+=\s*|=====\s+[^\n]+?\s+=====)$", text)
    return [re.sub(r"\n{3,}", "\n\n", x).strip() for x in chunks if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", type=Path, default=ROOT / "data/wikitext2-test.raw")
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "models/hf/Qwen3-0.6B")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--continuation", type=int, default=128)
    ap.add_argument("--items", type=int, default=32)
    ap.add_argument("--stride", type=int, default=None,
                    help="window step in tokens; default context + continuation (non-overlapping windows). The "
                         "retained data/*.llscore sets used stride = continuation, so neighbouring items shared text")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    stride = args.stride if args.stride is not None else args.context + args.continuation
    if min(args.context, args.continuation, args.items, stride) < 1:
        ap.error("context, continuation, items and stride must be positive")
    if args.out.resolve() == args.text.resolve() or (args.out.exists() and args.text.exists() and os.path.samefile(
            args.out, args.text)):  # writing the items would truncate the source corpus (a hard link to it included)
        ap.error("--out must not be the --text corpus")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    candidates: list[tuple[list[int], list[int], int]] = []
    for doc_id, doc in enumerate(documents(args.text.read_text())):
        ids = tokenizer.encode(doc, add_special_tokens=False)
        width = args.context + args.continuation
        for start in range(0, len(ids) - width + 1, stride):
            ctx = ids[start:start + args.context]
            cont = ids[start + args.context:start + width]
            candidates.append((ctx, cont, doc_id))
    if len(candidates) < args.items:
        raise RuntimeError(f"only found {len(candidates)} full windows, requested {args.items}")
    # Even coverage is deterministic and avoids evaluating only the first few
    # long documents/files when a small screening set is requested.
    rows = [candidates[i * len(candidates) // args.items] for i in range(args.items)]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for ctx, cont, _ in rows:
            f.write(" ".join(map(str, ctx)) + " | " + " ".join(map(str, cont)) + "\n")
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    manifest = {
        "text": str(args.text.resolve()),
        "text_sha256": hashlib.sha256(args.text.read_bytes()).hexdigest(),
        "tokenizer": str(args.tokenizer.resolve()),
        "context_tokens": args.context,
        "continuation_tokens": args.continuation,
        "stride_tokens": stride,
        "items": len(rows),
        "candidate_windows": len(candidates),
        "selection": "evenly_spaced_in_document_order",
        "target_tokens": len(rows) * args.continuation,
        "document_ids": [x[2] for x in rows],
        "items_sha256": digest,
    }
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
