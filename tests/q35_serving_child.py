"""Test-only helper (not a test): one NativeDense engine in its own process, driven by a JSON list of operations
(tests/test_q35_serving_state.py). The engine reads its test knobs once per process, so each mutant is a process.

    python3 tests/q35_serving_child.py MODEL.cbin MAX_LEN '[["gen", [ids], steps], ...]'

Operations, one result each, printed as one JSON line:
    ["gen", ids, steps]                 debug_generate -> {"k", "tok", "sha", "fnv"} (sha256 of every step's fp32
                                        logits; fnv: the session's logits digest of the same steps, session_fnv)
    ["stream", ids, max_new, keep, kw]  stream, the callback stops after `keep` tokens (-1: never) -> {"tok", "finish", ...}
    ["call", method, args]              any other method -> {"error": None or the exception's text}"""
import hashlib
import json
import os
import sys
from typing import Any, Dict, List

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


def run(eng: "native_dense.NativeDense", op: List[Any]) -> Dict[str, Any]:
    try:
        if op[0] == "gen":
            k, tok, logits = eng.debug_generate(op[1], op[2])
            return {"error": None, "k": k, "tok": tok, "sha": hashlib.sha256(logits).hexdigest(),
                    "fnv": session_fnv(logits, eng.vocab, op[2])}
        if op[0] == "stream":
            got: List[int] = []

            def on_token(t: int) -> bool:
                got.append(t)
                return len(got) != op[3]
            _, stats = eng.stream(op[1], op[2], on_token=on_token, **(op[4] if len(op) > 4 else {}))
            return {"error": None, "tok": got, "finish": stats["finish"], "emitted": stats["emitted"],
                    "reused": stats["reused"]}
        getattr(eng, op[1])(*op[2])
        return {"error": None}
    except (RuntimeError, ValueError) as e:
        return {"error": str(e)}


def main() -> None:
    eng = native_dense.NativeDense(sys.argv[1], max_len=int(sys.argv[2]))
    out = [run(eng, op) for op in json.loads(sys.argv[3])]
    eng.close()
    sys.stdout.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
