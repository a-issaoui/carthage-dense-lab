"""llama.cpp adapter: a llama-server process, token-id prompts, SSE stream of token ids (return_tokens).

config keys: bin (directory with llama-server), gguf (model file; MODEL_PATH is ignored if set), ngl (99), fa ("on"/"off"),
ub (512), threads (6), np (parallel slots, 1), ctx_per_slot (1024), n_cpu_moe, extra (list of extra args), env (dict).
Prefix reuse is off (cache_prompt false); EOS ignored; greedy (top-k 1, temperature 0), or sampled for w1s.
Perplexity (SCORE) is measured separately with llama-perplexity (score_llamacpp.py), so score() returns None here.

Copied 2026-10-26 verbatim from the historical tree's bench/phase3/adapter_llamacpp.py (/home/anarchy/Dev/gpu @ deea3db);
tokens() added for the untimed GSM8K workload; the server is stopped when start-up fails.
"""
import http.client
import json
import os
import socket
import subprocess
import threading
import time


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Adapter:
    def __init__(self, model, cfg):
        self.cfg = cfg
        self.port = free_port()
        np_ = cfg.get("np", 1)
        args = [os.path.join(cfg["bin"], "llama-server"), "-m", cfg.get("gguf", model), "--host", "127.0.0.1",
                "--port", str(self.port), "-ngl", str(cfg.get("ngl", 99)), "-fa", cfg.get("fa", "off"),
                "-ub", str(cfg.get("ub", 512)), "-b", str(max(512, cfg.get("ub", 512))), "-t", str(cfg.get("threads", 6)),
                "-np", str(np_), "-c", str(cfg.get("ctx_per_slot", 1024) * np_), "--no-webui", "-s", "0"]
        if cfg.get("n_cpu_moe") is not None:
            args += ["--n-cpu-moe", str(cfg["n_cpu_moe"])]
        args += cfg.get("extra", [])
        self.args = args
        self.log = open(cfg.get("server_log", "/dev/null"), "w")
        # H3 (2026-10-18): the opponent's OpenMP setup is a declared config axis (cfg "env", e.g. OMP_WAIT_POLICY /
        # OMP_PROC_BIND / OMP_PLACES), recorded by run.py like the Carthage adapters' - never the ambient environment
        self.cfg_env = {k: str(v) for k, v in cfg.get("env", {}).items()}
        env = dict(os.environ, **self.cfg_env)
        self.proc = subprocess.Popen(args, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        try:
            self._ready(np_)
        except BaseException:
            self.close()  # never leave a started server holding the GPU
            raise

    def _ready(self, np_):
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit(f"llama-server exited rc={self.proc.returncode}")
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
                c.request("GET", "/health")
                if c.getresponse().status == 200:
                    break
            except OSError:
                pass
            time.sleep(0.5)
        else:
            raise SystemExit("llama-server did not become healthy")
        self.last_timings = []
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("GET", "/props")
        slots = json.loads(c.getresponse().read()).get("total_slots")
        if slots != np_:
            raise SystemExit(f"llama-server has {slots} slots, expected {np_}")

    def info(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("GET", "/props")
        props = json.loads(c.getresponse().read())
        return {"engine": "llama.cpp", "build": props.get("build_info"), "args": self.args, "env": self.cfg_env,
                "n_ctx": props.get("default_generation_settings", {}).get("n_ctx")}

    def _stream(self, ids, n, t0, out, idx, sample=None):
        if sample is None:
            smp = {"temperature": 0.0, "top_k": 1, "samplers": ["top_k"], "seed": 0}
        else:  # temperature, then the nucleus, then the draw: Carthage's order; no top-k / min-p cut
            smp = {"temperature": sample[0], "top_p": sample[1], "top_k": 0, "min_p": 0.0,
                   "samplers": ["temperature", "top_p"], "seed": sample[2]}
        body = json.dumps({"prompt": list(ids), "n_predict": n, "stream": True, "cache_prompt": False,
                           "ignore_eos": True, "return_tokens": True, **smp})
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        c.request("POST", "/completion", body, {"Content-Type": "application/json"})
        r = c.getresponse()
        times, toks, final = [], [], None
        for raw in r:
            now = time.perf_counter() - t0  # host arrival, before parsing
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            ev = json.loads(line[5:])
            new = ev.get("tokens") or []
            times += [now] * len(new)
            toks += new
            if ev.get("stop"):
                final = ev
                break
        out[idx] = (times, toks, final)

    def _run(self, prompts, n, sample=None):
        out: list = [None] * len(prompts)  # (tokens, times, final event) per request, filled by its thread
        t0 = time.perf_counter()
        th = [threading.Thread(target=self._stream, args=(p, n, t0, out, i, sample)) for i, p in enumerate(prompts)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        failed = [i for i, o in enumerate(out) if o is None]  # a stream thread raised: its traceback is above
        if failed:
            raise SystemExit(f"llama-server stream failed for request(s) {failed}")
        self.last_timings = [o[2].get("timings") if o[2] else None for o in out]
        return [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]

    def gen(self, ids, n, sample=None):
        """sample: None (greedy) or (temperature, top_p, seed)."""
        t, toks, _ = self._run([ids], n, sample)
        return t[0], toks[0]

    def tokens(self, ids, n):
        # untimed generation (GSM8K): one non-streamed request. The stream can withhold its last tokens when the
        # n_predict limit lands inside a held-back piece of text (GSM8K item 359: 253 of 256 streamed, 256 here)
        body = json.dumps({"prompt": list(ids), "n_predict": n, "stream": False, "cache_prompt": False,
                           "ignore_eos": True, "temperature": 0.0, "top_k": 1, "samplers": ["top_k"],
                           "return_tokens": True, "seed": 0})
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        c.request("POST", "/completion", body, {"Content-Type": "application/json"})
        return json.loads(c.getresponse().read())["tokens"]

    def batch(self, prompts, n):
        t, toks, _ = self._run(prompts, n)
        return t, toks

    def score(self, ids):
        return None

    def consumed(self, ids):
        _, _, fin = self._run([ids], 1)
        return (fin[0] or {}).get("timings", {}).get("prompt_n")

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
