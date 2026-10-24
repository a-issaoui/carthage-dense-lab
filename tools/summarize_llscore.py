#!/usr/bin/env python3
"""Summarize native llscore output without discarding individual item values."""

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    summaries = []
    for path in args.files:
        rows = []
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            fields = line.split()
            if len(fields) < 3:
                raise ValueError(f"{path}:{lineno}: expected logprob token_count greedy")
            rows.append({"logprob": float(fields[0]), "tokens": int(fields[1]), "greedy": int(fields[2])})
        tokens = sum(x["tokens"] for x in rows)
        nll = -sum(x["logprob"] for x in rows)
        summaries.append({"path": str(path), "items": len(rows), "tokens": tokens,
                          "mean_nll": nll / tokens, "perplexity": math.exp(nll / tokens),
                          "greedy_items": sum(x["greedy"] for x in rows), "rows": rows})
    for row in summaries:
        print(f"{row['perplexity']:.8f} ppl  {row['mean_nll']:.8f} nll  {row['tokens']} tokens  {row['path']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
