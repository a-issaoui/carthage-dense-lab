"""Carthage through its C library (`build/libcarthage_dense.so` via runtime.native_dense.NativeDense), in-process.

The session adapter (adapter_carthage.py) drives `carthage-native session`, which generates greedily only; this adapter
is the path for sampled decode (ROADMAP section 0: temperature 0.7, top-p 0.9 at 512 tokens), the C ABI the server
uses. Timing is the host arrival of each token id: time.perf_counter() in the token callback, from just before the
call (the same contract as the other adapters). No stop ids are passed, so EOS is generated like any token.

config keys: max_len (1024), env (dict: launch flags, applied before the engine is created; it snapshots them then).
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.native_dense import LIB, NativeDense  # noqa: E402


class Adapter:
    def __init__(self, model, cfg):
        self.cfg = cfg
        os.environ.update({k: str(v) for k, v in cfg.get("env", {}).items()})
        self.eng = NativeDense(model, max_len=int(cfg.get("max_len", 1024)))

    def info(self):
        return {"engine": "carthage-lib", "lib": LIB, "env": self.cfg.get("env", {}), "launch_env": self.eng.launch_env}

    def gen(self, ids, n, sample=None):
        """sample: None (greedy) or (temperature, top_p, seed)."""
        temperature, top_p, seed = sample if sample is not None else (0.0, 1.0, 0)
        times, toks = [], []
        t0 = time.perf_counter()

        def on_token(t):
            times.append(time.perf_counter() - t0)
            toks.append(t)
            return True
        self.eng.stream(list(ids), n, temperature=temperature, top_p=top_p, seed=seed, on_token=on_token)
        return times, toks

    def batch(self, prompts, n):
        raise SystemExit("carthage-lib: one request at a time (closed batches run through the session adapter)")

    def score(self, ids):
        return None

    def consumed(self, ids):
        return len(ids)

    def close(self):
        self.eng.close()
