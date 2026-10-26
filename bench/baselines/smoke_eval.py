"""Classify smoke outputs (PROTOCOL.md section 2 + A3 + A4). CPU only (GEN-only engines are re-scored by the fp32
reference model).

  python3 smoke_eval.py CELL SMOKE.jsonl [SMOKE.jsonl ...]

Copied 2026-10-26 from the historical tree's bench/phase3/smoke_eval.py (/home/anarchy/Dev/gpu @ deea3db); paths adapted.
"""
import json
import os
import subprocess
import sys

from common import manifest

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    cell, files = sys.argv[1], sys.argv[2:]
    man = manifest(cell)
    rows = []
    for f in files:
        r = [json.loads(l) for l in open(f) if '"kind": "smoke"' in l]
        rows.append((f, r[-1] if r else None))
    gen_only = [r["greedy"] for _, r in rows if r and r.get("nll") is None]
    nlls = []
    if gen_only:
        out = subprocess.run(["python3", os.path.join(HERE, "make_reference.py"), "--gen-check", cell, json.dumps(gen_only)],
                             capture_output=True, text=True, cwd=HERE)
        nlls = json.loads(out.stdout.strip().splitlines()[-1])
    limit = man["smoke_greedy32_ref_nll"] + 1.0
    for f, r in rows:
        if r is None:
            print(f"{os.path.basename(f)}: NO SMOKE RESULT")
            continue
        ok_len = len(r["greedy"]) == 32 and r.get("consumed") == 256
        if r.get("nll") is not None:
            ratio = r["nll"] / man["smoke_mean_nll"]
            ok = ok_len and ratio <= 1.15 and (r.get("top1_agree") or 0) >= 0.70
            how = f"SCORE nll x{ratio:.3f} top1 {r.get('top1_agree'):.3f}"
        else:
            v = nlls.pop(0)
            ok = ok_len and v <= limit
            how = f"GEN ref-nll {v:.3f} (limit {limit:.3f})"
        print(f"{os.path.basename(f)}: {'PASS' if ok else 'FAIL'}  {how}  consumed={r.get('consumed')}")


if __name__ == "__main__":
    main()
