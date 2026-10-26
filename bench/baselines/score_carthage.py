"""Carthage SCORE path (PROTOCOL.md section 5): carthage-native llscore with ctx = x[0:257], cont = x[257:512] per
reference chunk, so exactly the 255 predictions of positions 257..511 are scored (the reference token ids are used
directly, nothing is re-tokenized).

Usage: python3 score_carthage.py CBIN CELL OUT.json [env KEY=VALUE ...]

Copied 2026-10-26 from the historical tree's bench/phase3/score_carthage.py (/home/anarchy/Dev/gpu @ deea3db); paths adapted.
"""
import json
import math
import os
import subprocess
import sys

from common import FIRST, ROOT, manifest


def main():
    cbin, cell, out = sys.argv[1:4]
    env = dict(os.environ, **dict(kv.split("=", 1) for kv in sys.argv[4:]))
    man = manifest(cell)
    items = out + ".items.txt"
    with open(items, "w") as f:
        for x in man["chunks"]:
            f.write(" ".join(map(str, x[:FIRST + 1])) + "|" + " ".join(map(str, x[FIRST + 1:])) + "\n")
    res_path = out + ".llscore.txt"
    r = subprocess.run([str(ROOT / "build/carthage-native"), "llscore", cbin, items, res_path], env=env,
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"llscore failed: {r.stderr[-800:]}")
    lp, n = 0.0, 0
    per, counts = [], []
    for line in open(res_path):
        v, k, _ = line.split()
        lp += float(v)
        n += int(k)
        per.append(float(v))
        counts.append(int(k))
    ppl = math.exp(-lp / n)
    res = {"cell": cell, "cbin": cbin, "harness_ppl": ppl, "scored": n, "ref_ppl": man["ppl"], "chunk_logprob": per,
           "validated": counts == [255] * 40}
    json.dump(res, open(out, "w"))
    os.remove(items)
    print(f"{cell}: carthage {ppl:.4f} over {n}; reference {man['ppl']:.4f} -> {100 * (ppl / man['ppl'] - 1):+.2f}%")


if __name__ == "__main__":
    main()
