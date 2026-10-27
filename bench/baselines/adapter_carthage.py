"""Carthage adapter: a persistent `carthage-native session` process (dense / MoE / MLA native engine).

config keys: n_slots (1 for W1, 8 for W2), max_len (1024), env (dict, e.g. CARTHAGE_EXPERT_GPU_MB for MoE placement).
Timing is measured inside the process (steady_clock after each host-returned token id); the harness only parses it.
Perplexity (SCORE) is measured with score_carthage.py (llscore), so score() returns None here.

Copied 2026-10-26 verbatim from the historical tree's bench/phase3/adapter_carthage.py (/home/anarchy/Dev/gpu @ deea3db).
"""
import json
import os
import subprocess
from pathlib import Path

BIN = str(Path(__file__).resolve().parents[2] / "build/carthage-native")


class Adapter:
    def __init__(self, model, cfg):
        self.cfg = cfg
        env = dict(os.environ, **{k: str(v) for k, v in cfg.get("env", {}).items()})
        if env.get("CARTHAGE_NE1") == "1" and env.get("CARTHAGE_NE1_PLACEMENT"):  # HWT2b-MOE: never a silently short file
            # the check (gpu:tools/ne1_placement.py) was not carried over (MoE is frozen): refuse rather than run unchecked
            raise SystemExit("CARTHAGE_NE1_PLACEMENT needs gpu:tools/ne1_placement.py, which this tree does not carry")
        self.args = [BIN, "session", model, str(cfg.get("n_slots", 1)), str(cfg.get("max_len", 1024))]
        self.p = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True)
        if self.p.stdin is None or self.p.stdout is None:  # PIPE always creates both
            raise SystemExit("carthage session has no pipes")
        self.stdin, self.stdout = self.p.stdin, self.p.stdout
        if self.stdout.readline().strip() != "READY":
            raise SystemExit("carthage session failed to start")

    def info(self):
        return {"engine": "carthage", "args": self.args, "env": self.cfg.get("env", {})}

    def _cmd(self, text):
        self.stdin.write(text)
        self.stdin.flush()
        line = self.stdout.readline()
        if not line:
            raise SystemExit(f"carthage session died rc={self.p.poll()}")
        return json.loads(line)

    def gen(self, ids, n):
        r = self._cmd(f"G {n} " + " ".join(map(str, ids)) + "\n")
        return r["t"], r["tok"]

    def batch(self, prompts, n):
        k = len(prompts)
        r = self._cmd(f"B {n} {k}\n" + "".join(" ".join(map(str, p)) + "\n" for p in prompts))
        steps = r["t"]
        toks = [[r["tok"][i * k + s] for i in range(n)] for s in range(k)]
        return [steps[:] for _ in range(k)], toks  # static batch: every request completes at the last step

    def score(self, ids):
        return None

    def consumed(self, ids):
        return len(ids)  # token ids are passed verbatim to Engine::prefill

    def close(self):
        self.stdin.close()
        try:
            self.p.wait(60)
        except subprocess.TimeoutExpired:  # a session that ignores EOF must not keep the GPU
            self.p.kill()
            self.p.wait()
