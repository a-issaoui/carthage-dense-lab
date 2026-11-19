"""Test-only helper (not a test): one NativeDense engine in its own process, driven by a JSON list of operations
(tests/test_q35_serving_state.py). The engine reads its test knobs once per process, so each mutant is a process.

    python3 tests/q35_serving_child.py MODEL.cbin MAX_LEN '[["gen", [ids], steps], ...]'

Operations, one result each, printed as one JSON line:
    ["gen", ids, steps]                 debug_generate -> {"k", "tok", "sha", "fnv", "finite", "digest", "stats"}
                                        (sha256 of every step's fp32 logits; fnv: the session's logits digest of the
                                        same steps, session_fnv; finite: every logit finite; digest: the full state
                                        digest after the call; stats: reuse_stats)
    ["stream", ids, max_new, keep, kw]  stream, the callback stops after `keep` tokens (-1: never) -> {"tok", "finish", ...}
    ["stream_ex", ids, max_new, keep, kw]  the same through stream_ex (cdense_stream_ex)
    ["conv", first, turns, rows, steps] a conversation (N35 stage 6 P3): `turns` gens, each prompt the previous one +
                                        its answer + `rows` new ids (fresh per turn) -> {"turns": [gen results]}
    ["snaps"]                           snapshot_list -> {"snaps": [[position, fnv of the state, non-finite floats,
                                        fnv of the prefix ids], ...]}
    ["call", method, args]              any other method -> {"error": None or the exception's text, "value"}"""
import hashlib
import json
import os
import sys
import threading
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runtime import native_dense  # noqa: E402


def session_fnv(logits: bytes, vocab: int, steps: int) -> str:
    """`carthage-native session`'s digest of a G line of `steps` tokens: FNV-1a 64 chained over the prompt row's
    logits as fp32, then each decoded row's as fp16 (Engine::logits_digest), the step after the last token apart."""
    rows = np.frombuffer(logits, dtype=np.float32).reshape(-1, vocab)
    h = 0xcbf29ce484222325
    for i in range(steps):
        for v in rows[i].tobytes() if i == 0 else rows[i].astype(np.float16).tobytes():
            h = ((h ^ v) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def gen(eng: "native_dense.NativeDense", ids: List[int], steps: int) -> Dict[str, Any]:
    k, tok, logits = eng.debug_generate(ids, steps)
    return {"error": None, "k": k, "tok": tok, "sha": hashlib.sha256(logits).hexdigest(),
            "fnv": session_fnv(logits, eng.vocab, steps),
            "finite": bool(np.isfinite(np.frombuffer(logits, dtype=np.float32)).all()),
            "digest": eng.state_digest(), "stats": eng.reuse_stats()}


def conversation(eng: "native_dense.NativeDense", first: List[int], turns: int, rows: int,
                 steps: int) -> List[Dict[str, Any]]:
    out, p = [], list(first)
    for t in range(turns):
        r = gen(eng, p, steps)
        out.append(r)
        p = p + r["tok"] + [(3 + 41 * t + 7 * i + (i * i) % 13) % eng.vocab for i in range(rows)]
    return out


class HandoffLock:
    """The engine wrapper's session lock (an RLock) that, once armed, hands the GPU to a waiting thread the first time
    it is released completely: the release waits up to 2 s for that thread's call to finish."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.depth = inner, 0
        self.waiter: Optional[threading.Thread] = None

    def __enter__(self) -> "HandoffLock":
        self.inner.acquire()
        self.depth += 1
        return self

    def __exit__(self, *_: Any) -> None:
        self.depth -= 1
        waiter = self.waiter if self.depth == 0 else None
        if waiter is not None:
            self.waiter = None
        self.inner.release()
        if waiter is not None:
            waiter.join(2.0)


def race_snaps(eng: "native_dense.NativeDense", other: List[int]) -> Dict[str, Any]:
    """["race_snaps", ids] (Codex r8): snapshot_list with a generation of `ids` from another thread armed by its first
    native call (the count) and handed the engine the first time the wrapper's session lock is fully released: a
    snapshot_list that releases it between its two native calls lets that generation change the store in between."""
    lib, lock = eng._lib, HandoffLock(eng._lock)
    fn = "cdense_snapshot_list"
    orig = getattr(lib, fn)
    threads: List[threading.Thread] = []

    def shim(*a: Any) -> int:
        r = orig(*a)
        if not threads:
            t = threading.Thread(target=lambda: eng.debug_generate(other, 0))
            threads.append(t)
            lock.waiter = t
            t.start()  # it waits on the session lock
        return r
    lk = "_lock"
    setattr(eng, lk, lock)
    setattr(lib, fn, shim)
    try:
        snaps = [list(s) for s in eng.snapshot_list()]
        err = None
    except RuntimeError as e:
        snaps, err = [], str(e)
    finally:
        setattr(lib, fn, orig)
    for t in threads:
        t.join()
    setattr(eng, lk, lock.inner)
    return {"error": err, "snaps": snaps, "after": [list(s) for s in eng.snapshot_list()]}


def run(eng: "native_dense.NativeDense", op: List[Any]) -> Dict[str, Any]:
    try:
        if op[0] == "gen":
            return gen(eng, op[1], op[2])
        if op[0] == "conv":
            return {"error": None, "turns": conversation(eng, op[1], op[2], op[3], op[4])}
        if op[0] == "snaps":
            return {"error": None, "snaps": [list(s) for s in eng.snapshot_list()]}
        if op[0] == "race_snaps":
            return race_snaps(eng, op[1])
        if op[0] in ("stream", "stream_ex"):
            got: List[int] = []

            def on_token(t: int, *_: Any) -> bool:
                got.append(t)
                return len(got) != op[3]
            fn = eng.stream if op[0] == "stream" else eng.stream_ex
            _, stats = fn(op[1], op[2], on_token=on_token, **(op[4] if len(op) > 4 else {}))
            return {"error": None, "tok": got, "finish": stats["finish"], "emitted": stats["emitted"],
                    "reused": stats["reused"], "stats": eng.reuse_stats()}
        return {"error": None, "value": getattr(eng, op[1])(*op[2])}
    except (RuntimeError, ValueError) as e:
        return {"error": str(e)}


def main() -> None:
    eng = native_dense.NativeDense(sys.argv[1], max_len=int(sys.argv[2]))
    out = [run(eng, op) for op in json.loads(sys.argv[3])]
    eng.close()
    sys.stdout.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
