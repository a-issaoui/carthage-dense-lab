#!/usr/bin/env python3
"""N5 E52 (queue 39's recurrence): replay one X-DET forensics record's prompt as a fresh request (reuse off, as the
test's fresh()) on its model, N times in one engine, against the record's reference logit hash. Under compute-sanitizer
(initcheck / racecheck) N = 1 checks the exact prefill + decode path that diverged. GPU: under tools/measuring_lock.py.

  python3 research/n5/e52_case.py FORENSICS.json MODEL.cbin N OUT.json [STEPS [PREFIX]]

STEPS (default 64, the test's) decode steps per run; fewer compare the first STEPS + 1 logit vectors against the record's
cold re-run (its per-step hashes) and the first STEPS tokens. 0 checks the prefill's logits alone: every E52 event
diverged at step 0, and racecheck on the 3B does not finish the 64 steps in 2 h (E62).
PREFIX (calibration, E62): the record's first PREFIX prompt tokens; no reference exists for them, so runs are compared
with run 0 only. A sanitizer's time at two prefixes, fitted linearly in rows, bounds its run on the whole prompt.
Writes {"record", "n", "steps", "mismatches", "events": [{run, hash, first differing step vs run 0}]}; exits 1 on any
mismatch (the engine's tokens and logit vectors must equal the reference bit for bit)."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

STEPS, MAX_LEN = 64, 2048  # tests/test_ec1v1_reuse.py's


def step_hashes(lg: bytes, steps: int) -> list[str]:
    n = len(lg) // (steps + 1)
    return [hashlib.sha256(lg[i * n:(i + 1) * n]).hexdigest()[:16] for i in range(steps + 1)]


def main(argv: list[str]) -> int:
    if len(argv) not in (4, 5, 6):
        sys.exit(__doc__)
    rec = json.loads(Path(argv[0]).read_text())
    steps = int(argv[4]) if len(argv) >= 5 else STEPS
    if not 0 <= steps <= STEPS:
        sys.exit(f"STEPS {steps}: the record holds {STEPS} steps")
    ids, ref = rec["ids"], rec["ref"]
    prefix = int(argv[5]) if len(argv) == 6 else len(ids)
    if not 0 < prefix <= len(ids):
        sys.exit(f"PREFIX {prefix}: the prompt has {len(ids)} tokens")
    want_steps, want_toks = rec["reruns"][0]["steps"][:steps + 1], ref["tokens"][:steps]
    if prefix < len(ids):  # calibration: no reference for a truncated prompt; run 0 is the reference
        ids, want_steps, want_toks = ids[:prefix], None, None
    elif steps == STEPS and rec["reruns"][0]["hash"] != ref["hash"]:
        sys.exit("the record's cold re-run does not equal its reference")
    from runtime import native_dense
    eng = native_dense.NativeDense(argv[1], max_len=MAX_LEN)
    n, events, t0, first_steps = int(argv[2]), [], time.time(), None
    try:
        eng.set_reuse(0)
        for i in range(n):
            k, toks, lg = eng.debug_generate(ids, steps)
            h, hs = hashlib.sha256(lg).hexdigest(), step_hashes(lg, steps)
            first_steps = first_steps or hs
            if want_steps is None:
                want_steps, want_toks = hs, toks
            if k != 0 or hs != want_steps or toks != want_toks:
                d = next((j for j, (a, b) in enumerate(zip(hs, first_steps, strict=True)) if a != b), None)
                events.append({"run": i, "k": k, "hash": h, "first_step_vs_run0": d})
    finally:
        eng.close()
    out = {"record": argv[0], "model": argv[1], "prompt_tokens": len(ids), "n": n, "steps": steps, "mismatches": len(events),
           "secs": round(time.time() - t0), "events": events}
    Path(argv[3]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "events"}))
    return 1 if events else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
