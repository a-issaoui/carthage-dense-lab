#!/usr/bin/env python3
"""R3 of the reassociation-tier gate (research/n5/plans/2026-11-13_g333_reassociation_gate.md, FIXES G333): the
direction of the argmax flips between two `carthage-bpts ppllong` records of the same windows.

  argmax_direction.py WINDOWS.txt SCORE REF.jsonl CAND.jsonl [--out FILE.json]
                      [--max-share 0.60] [--min-informative 400] [--discordance-upper 0.0473]

Per scored position: g = the window's own token, a = REF's argmax, b = CAND's. The position is informative when exactly
one of a, b equals g; L counts REF right / CAND wrong, W the reverse. Loss share s = L / (L + W), 95% CI by a bootstrap
over windows (flips inside a window share one prefill). A neutral change has s = 0.5. The implied bound is the directed
accuracy change (2 s_upper - 1) x the item discordance's upper bound, in points. Exit 0 = pass, 1 = fail or too few
informative positions, 2 = bad input.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(windows: Path, score: int, ref: Path, cand: Path):
    """Per window (gold, ref argmax, cand argmax) rows of `score` ids; any misalignment is an error."""
    gold = [ln.split() for ln in windows.read_text().splitlines() if ln.strip()]
    recs = [[json.loads(ln)["argmax"] for ln in p.read_text().splitlines() if ln.strip()] for p in (ref, cand)]
    if not gold or len(recs[0]) != len(gold) or len(recs[1]) != len(gold):
        raise ValueError(f"{len(gold)} windows, {len(recs[0])} reference rows, {len(recs[1])} candidate rows")
    if any(len(g) <= score for g in gold) or any(len(r) != score for rr in recs for r in rr):
        raise ValueError(f"a window or a record does not hold {score} scored tokens")
    g = np.array([w[-score:] for w in gold], dtype=np.int64)
    return g, np.array(recs[0], dtype=np.int64), np.array(recs[1], dtype=np.int64)


def direction(g, a, b, n_boot: int = 10000, seed: int = 0) -> dict:
    loss = ((a == g) & (b != g)).sum(axis=1)
    win = ((b == g) & (a != g)).sum(axis=1)
    L, W = int(loss.sum()), int(win.sum())
    out = {"windows": int(g.shape[0]), "scored_tokens": int(g.size), "discordant": int((a != b).sum()),
           "agreement": float((a == b).mean()), "top1_ref": float((a == g).mean()), "top1_cand": float((b == g).mean()),
           "losses": L, "wins": W, "informative": L + W, "share": None, "share_ci95": None}
    if L + W:
        idx = np.random.default_rng(seed).integers(0, len(loss), size=(n_boot, len(loss)))
        bl, bw = loss[idx].sum(axis=1), win[idx].sum(axis=1)
        s = bl[bl + bw > 0] / (bl + bw)[bl + bw > 0]
        out["share"] = L / (L + W)
        out["share_ci95"] = [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
    return out


def verdict(d: dict, max_share: float, min_informative: int, disc_upper: float) -> dict:
    d = dict(d, max_share=max_share, min_informative=min_informative, discordance_upper=disc_upper)
    if d["informative"] < min_informative:
        return dict(d, passes=False, reason="too few informative positions", implied_bound_pts=None)
    hi = d["share_ci95"][1]
    return dict(d, passes=bool(hi <= max_share), reason="", implied_bound_pts=max(0.0, 2 * hi - 1) * disc_upper * 100)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("windows", type=Path)
    ap.add_argument("score", type=int)
    ap.add_argument("ref", type=Path)
    ap.add_argument("cand", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-share", type=float, default=0.60)
    ap.add_argument("--min-informative", type=int, default=400)
    ap.add_argument("--discordance-upper", type=float, default=0.0473)
    a = ap.parse_args()
    try:
        v = verdict(direction(*load(a.windows, a.score, a.ref, a.cand)), a.max_share, a.min_informative,
                    a.discordance_upper)
    except (OSError, ValueError, KeyError) as e:
        print(f"argmax_direction: {e}", file=sys.stderr)
        return 2
    text = json.dumps(v, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)
    return 0 if v["passes"] else 1


if __name__ == "__main__":
    sys.exit(main())
