#!/usr/bin/env python3
"""N5 E52: reproduce X-DET's warm-side mismatch (tests/test_ec1v1_reuse.py, test_warm_boundary_cases_exact[3b-64],
'LCP 513', align 64). GPU: run under tools/measuring_lock.py.

  python3 research/n5/e52_repro.py MODE N OUT.json [--stress P]
        once      one warmed run of the case against its fresh reference
        single    the case N times
        sequence  N rounds of every case in the test's order (fresh, then warmed)
        --stress P  P CPU busy-loop processes during the runs (queue 35's EC1 failed at load ~9: is it host timing?)

Writes {"mode", "n", "stress", "mismatches", "secs", "events": [...]} (each mismatch's round, case, reuse k and per-step
logit hashes); exits 1 on any mismatch."""
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def spin(stop) -> None:
    while not stop.is_set():
        pass


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="E52: X-DET's warm-side mismatch")
    ap.add_argument("mode", choices=["once", "single", "sequence"])
    ap.add_argument("n", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--stress", type=int, default=0)
    a = ap.parse_args(argv)
    import test_ec1v1_reuse as T
    from transformers import AutoTokenizer

    from runtime import native_dense
    from runtime.engine import resolve_model_path
    tok = AutoTokenizer.from_pretrained(resolve_model_path(T.MODELS["3b"][1]))
    eng = native_dense.NativeDense(str(ROOT / T.MODELS["3b"][0]), max_len=T.MAX_LEN)
    ta, tb = (tok((ROOT / p).read_text())["input_ids"] for p in (T.TEXT_A, T.TEXT_B))
    C = T.cases(ta[:1900] + tb[:1900])

    def warm_case(prev, new, align=64):  # the test's warmed side
        eng.set_reuse(align)
        eng.stream(prev[:-40] if len(prev) > 80 else prev, 40)
        eng.warm(prev)
        k, toks, lg = eng.debug_generate(new, T.STEPS)
        eng.set_reuse(0)
        return k, toks, hashlib.sha256(lg).hexdigest(), T.step_hashes(lg)

    stop = mp.Event()
    procs = [mp.Process(target=spin, args=(stop,), daemon=True) for _ in range(a.stress)]
    for p in procs:
        p.start()
    events, t0 = [], time.time()
    try:
        case = next(c for c in C if c[0] == "LCP 513")
        jobs = {"once": [case], "single": [case] * a.n, "sequence": C * a.n}[a.mode]
        refs: dict = {}
        for i, (name, prev, new) in enumerate(jobs):
            if a.mode == "sequence" or name not in refs:
                refs[name] = T.fresh(eng, new)
            k, toks, h, steps = warm_case(prev, new)
            if (toks, h) != refs[name]:
                events.append({"i": i, "case": name, "k": k, "steps": steps})
                print("MISMATCH", i, name, flush=True)
    finally:
        stop.set()
        for p in procs:
            p.join()
        eng.close()
    res = {"mode": a.mode, "n": a.n, "stress": a.stress, "mismatches": len(events), "secs": round(time.time() - t0),
           "events": events}
    a.out.write_text(json.dumps(res) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "events"}))
    return 1 if events else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
