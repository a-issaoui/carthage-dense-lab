"""Carthage BPTS adapter (models larger than VRAM): a persistent `carthage-bpts session` process.

config keys: K (3 = certified self-speculation; 0 = verification model one token per pass, the non-speculative row),
max_len (1024), env (dict; certified: CARTHAGE_LO_CACHE_MB=240).
Timing is the host arrival of each token in the engine's stream() callback; speculative tokens arrive in bursts.

Copied 2026-11-01 from the historical tree's bench/phase3/adapter_bpts.py (/home/anarchy/Dev/gpu, read-only) for X5 L1.
"""
import json
import os
import subprocess
from pathlib import Path

BIN = str(Path(__file__).resolve().parents[2] / "build/carthage-bpts")


class Adapter:
    def __init__(self, model, cfg):
        self.cfg = cfg
        env = dict(os.environ, **{k: str(v) for k, v in cfg.get("env", {"CARTHAGE_LO_CACHE_MB": 240}).items()})
        self.args = [BIN, "session", model, str(cfg.get("K", 3)), str(cfg.get("max_len", 1024))]
        self.p = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True)
        if self.p.stdin is None or self.p.stdout is None:  # PIPE always creates both
            raise SystemExit("carthage-bpts session has no pipes")
        self.stdin, self.stdout = self.p.stdin, self.p.stdout
        if self.stdout.readline().strip() != "READY":
            raise SystemExit("carthage-bpts session failed to start")

    def info(self):
        return {"engine": "carthage-bpts", "args": self.args, "env": self.cfg.get("env", {"CARTHAGE_LO_CACHE_MB": 240})}

    def gen(self, ids, n):
        self.stdin.write(f"G {n} " + " ".join(map(str, ids)) + "\n")
        self.stdin.flush()
        line = self.stdout.readline()
        if not line:
            raise SystemExit(f"carthage-bpts session died rc={self.p.poll()}")
        r = json.loads(line)
        return r["t"], r["tok"]

    def batch(self, prompts, n):
        raise SystemExit("BPTS W2 uses the multi-user path; not part of the v0 offload cells")

    def score(self, ids):
        return None

    def consumed(self, ids):
        return len(ids)

    def close(self):
        self.stdin.close()
        self.p.wait(60)
