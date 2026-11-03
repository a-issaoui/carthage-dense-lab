"""X5 VRAM admission calibration: per server configuration, the device memory in use right after load (the server's
own stderr line) and the peak while serving a staggered burst that makes every batch size 1..slots occur (short and
long prompts, 64 tokens each), sampled with nvidia-smi every 0.2 s. growth = peak - after load is what the runtime
reserve must cover (lazily instantiated graphs and the like). Device-wide numbers, as the cap is.
  python3 tools/measuring_lock.py run -- python3 research/x5/vram_admission_calib.py OUT.jsonl
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/x5"))
import agent_run  # noqa: E402

DOC = (ROOT / "docs/ROADMAP.md").read_text()


def used_mib():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                       text=True).stdout.split()
    return float(q[0]) if q else -1.0


def ask(url, text, n):
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0,
                       "repetition_penalty": 1}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        r.read()


def calib(name, args, env, slots, long_chars):
    port = agent_run.port()
    p = subprocess.Popen(args + ["--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                         env=dict(os.environ, **env))
    after = None
    for line in p.stderr:
        if line.startswith("carthage-server: startup {"):  # the X5 startup summary (was "VRAM after load N MiB")
            after = json.loads(line.split("startup ", 1)[1])["device_after_load_mib"]
            break
    threading.Thread(target=lambda: [None for _ in p.stderr], daemon=True).start()  # keep draining
    url = f"http://127.0.0.1:{port}"
    peak, stop = [used_mib()], []
    try:
        agent_run.wait(url, p)

        def sample():
            while not stop:
                peak.append(used_mib())
                time.sleep(0.2)
        threading.Thread(target=sample, daemon=True).start()
        texts = [f"Question {i}: name a river." for i in range(slots)] + \
                [DOC[2000 * i:2000 * i + long_chars] + "\nSummarise." for i in range(slots)]
        th = []
        for t in texts:  # staggered: every active count 1..slots occurs as requests start and finish
            th.append(threading.Thread(target=ask, args=(url, t, 64)))
            th[-1].start()
            time.sleep(0.4)
        for t in th:
            t.join()
        stop.append(1)
        time.sleep(0.5)
    finally:
        p.terminate()
        p.wait(60)
    r = {"config": name, "after_load_mib": after, "peak_mib": max(peak), "growth_mib": max(peak) - (after or 0)}
    print(json.dumps(r), flush=True)
    return r


def bpts(slots, lo, max_len, stream=0):
    model = ROOT / "models/hf/Qwen2.5-1.5B-Instruct"
    a = [str(ROOT / "build/carthage-server"), "--model-dir", str(model), "--cbin",
         str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"), "--bpts", "--reuse", "64", "--max-len", str(max_len),
         "--lo-cache-mb", str(lo), "--insecure-local", "--model-id", "m", "--rate-per-minute", "0", "--max-queue", "64"]
    if slots > 1:
        a += ["--bpts-slots", str(slots)]
    if stream:
        a += ["--bpts-stream-layers", str(stream)]
    return a


def dense(m):
    return [str(ROOT / "build/carthage-server"), "--model-dir", str(ROOT / f"models/hf/Qwen2.5-{m.upper()}-Instruct"),
            "--cbin", str(ROOT / f"models/cbin/qwen2.5-{m}-m0.cbin"), "--max-len", "8192", "--insecure-local",
            "--model-id", "m", "--rate-per-minute", "0", "--reuse", "64", "--warm"]


if __name__ == "__main__":
    cfgs = [("7b 1x2048 LO240", bpts(1, 240, 2048), 1, 1800), ("7b 2x1024 LO240", bpts(2, 240, 1024), 2, 1800),
            ("7b 4x1024 LO120", bpts(4, 120, 1024), 4, 1800), ("7b 4x1024 LO240", bpts(4, 240, 1024), 4, 1800),
            ("7b 8x512 LO120", bpts(8, 120, 512), 8, 900), ("7b 8x512 LO60 +14", bpts(8, 60, 512, 14), 8, 900),
            ("7b 4x4096 LO0", bpts(4, 0, 4096), 4, 1800),
            ("1.5b dense 8192", dense("1.5b"), 1, 6000), ("3b dense 8192", dense("3b"), 1, 6000)]
    with open(sys.argv[1], "w") as f:
        for name, args, slots, lc in cfgs:
            env = agent_run.ENV7 if "--bpts" in args else {}
            try:
                f.write(json.dumps(calib(name, args, env, slots, lc)) + "\n")
            except BaseException as e:  # noqa: BLE001 - a config that cannot load (SystemExit too) is recorded, the run goes on
                f.write(json.dumps({"config": name, "failed": repr(e)[:300]}) + "\n")
            f.flush()
