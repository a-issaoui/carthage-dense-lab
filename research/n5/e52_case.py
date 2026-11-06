#!/usr/bin/env python3
"""N5 E52 (queue 39's recurrence): replay one X-DET forensics record's prompt as a fresh request (reuse off, as the
test's fresh()) on its model, N times in one engine, against the record's reference logit hash. Under compute-sanitizer
(initcheck / racecheck) N = 1 checks the exact prefill + decode path that diverged. GPU: under tools/measuring_lock.py.

  python3 research/n5/e52_case.py FORENSICS.json MODEL.cbin N OUT.json

Writes {"record", "n", "mismatches", "events": [{run, hash, first differing step vs the reference run 0}]}; exits 1
on any mismatch (the engine's tokens and 65 logit vectors must equal the reference bit for bit)."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

STEPS, MAX_LEN = 64, 2048  # tests/test_ec1v1_reuse.py's


def step_hashes(lg: bytes) -> list[str]:
    n = len(lg) // (STEPS + 1)
    return [hashlib.sha256(lg[i * n:(i + 1) * n]).hexdigest()[:16] for i in range(STEPS + 1)]


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        sys.exit(__doc__)
    rec = json.loads(Path(argv[0]).read_text())
    ids, ref = rec["ids"], rec["ref"]
    from runtime import native_dense
    eng = native_dense.NativeDense(argv[1], max_len=MAX_LEN)
    n, events, t0, first_steps = int(argv[2]), [], time.time(), None
    try:
        eng.set_reuse(0)
        for i in range(n):
            k, toks, lg = eng.debug_generate(ids, STEPS)
            h, steps = hashlib.sha256(lg).hexdigest(), step_hashes(lg)
            first_steps = first_steps or steps
            if k != 0 or h != ref["hash"] or toks != ref["tokens"]:
                d = next((j for j, (a, b) in enumerate(zip(steps, first_steps, strict=True)) if a != b), None)
                events.append({"run": i, "k": k, "hash": h, "first_step_vs_run0": d})
    finally:
        eng.close()
    out = {"record": argv[0], "model": argv[1], "prompt_tokens": len(ids), "n": n, "mismatches": len(events),
           "secs": round(time.time() - t0), "events": events}
    Path(argv[3]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "events"}))
    return 1 if events else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
