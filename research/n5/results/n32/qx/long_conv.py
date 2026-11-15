"""long_conv.py OUT.json [KEY=VALUE ...]: one served 30B conversation whose prompt grows past 4,096 and 6,144
positions, then a short request (N5 G380 b: the elastic KV's growth and shrink on the real model).

Starts carthage-server as the E2E harness does (--max-len 8192, --reuse 512, --warm), with KEY=VALUE added to its
environment, sends four /v1/completions requests (prefixes of native/engine.h: ~2.6k, ~4.7k, ~6.9k, ~0.9k tokens,
48 new tokens each, greedy) and writes the answers, the usage, the timings and the server's KV / NE1 lines.
Run under tools/measuring_lock.py. Two runs (CARTHAGE_KV_ELASTIC=0 and the default) must give equal answers.
Keys read here and not passed to the server (N5 G378 e, queue n32y): MAX_LEN (--max-len, default 8192), CUTS (the
prefix lengths in characters), CROSS (the positions the prompts must cross, default 4096,6144; empty: none), FILES (the sources concatenated
into the text, default native/engine.h)."""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5] if "research" in Path(__file__).parts else Path.cwd()
TOKDIR = Path("/models/carthage-archive/models/Qwen3-Coder-30B-A3B-Instruct")
CBIN = Path("/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin")
KEY = "e2e1-dummy-loopback-key"  # not a secret: the loopback server's own dummy key
PORT = 18453
CUTS = (9000, 15500, 22500, 3000)  # characters of the source: 3.3 a token [measured with the 30B's tokenizer]


def main() -> int:
    out, extra = Path(sys.argv[1]), dict(a.split("=", 1) for a in sys.argv[2:])
    max_len = str(int(extra.pop("MAX_LEN", "8192")))
    cuts = tuple(int(c) for c in extra.pop("CUTS", ",".join(map(str, CUTS))).split(","))
    cross = [int(c) for c in extra.pop("CROSS", "4096,6144").split(",") if c]
    used = []
    text = "".join((ROOT / f).read_text() for f in extra.pop("FILES", "native/engine.h").split(","))
    with tempfile.TemporaryDirectory() as d:
        keyfile, err = Path(d) / "key", Path(d) / "server.err"
        keyfile.write_text(KEY + "\n")
        os.chmod(keyfile, 0o600)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CARTHAGE_", "ANTHROPIC_"))}
        env.update(VRAM_KILL_MB="3600", **extra)
        cmd = ["setpriv", "--pdeathsig", "TERM", str(ROOT / "build/carthage-server"), "--model-dir", str(TOKDIR),
               "--api-key-file", str(keyfile), "--port", str(PORT), "--model-id", "qwen3-coder-30b-a3b",
               "--rate-per-minute", "0", "--cbin", str(CBIN), "--max-len", max_len, "--reuse", "512", "--warm"]
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err.open("w"), env=env)
        turns = []
        try:
            for _ in range(1200):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=1) as r:
                        if r.status == 200:
                            break
                except OSError:
                    if p.poll() is not None:
                        raise RuntimeError("the server exited: " + err.read_text()[-2000:]) from None
                    time.sleep(0.5)
            else:
                raise RuntimeError("the server did not come up")
            for cut in cuts:
                body = json.dumps({"model": "qwen3-coder-30b-a3b", "prompt": text[:cut], "max_tokens": 48,
                                   "temperature": 0, "repetition_penalty": 1}).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", body,
                                             {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
                t0 = time.monotonic()
                with urllib.request.urlopen(req, timeout=1200) as r:
                    j = json.load(r)
                turns.append({"chars": cut, "wall_s": round(time.monotonic() - t0, 3), "usage": j["usage"],
                              "text": j["choices"][0]["text"]})
                used.append(int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                               capture_output=True, text=True, check=True).stdout.split()[0]))
                print(f"long_conv: {cut} chars, {j['usage']['prompt_tokens']} prompt tokens, {turns[-1]['wall_s']} s",
                      flush=True)
        finally:
            p.terminate()
            p.communicate(timeout=120)
        log = err.read_text().splitlines()
        lines = [ln for ln in log if ln.startswith(("KV:", "NE1"))]
        startup = next((json.loads(ln.split("startup ", 1)[1]) for ln in log
                        if ln.startswith("carthage-server: startup {")), {})
    rec = {"env": extra, "max_len": int(max_len), "vram_used_mib_after_each_turn": used, "turns": turns, "server_lines": lines, "rc": p.returncode,
           "startup": {k: startup.get(k) for k in ("kv_mode", "kv_cap", "expert_cache_blocks", "max_len")}}
    out.write_text(json.dumps(rec, indent=1) + "\n")
    toks = [t["usage"]["prompt_tokens"] for t in turns]
    ok = len(turns) == len(cuts) and all(any(t > c for t in toks) for c in cross)
    print("long_conv:", "ok" if ok else f"the prompts did not cross {cross}", toks, used, *lines, sep="\n  ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
