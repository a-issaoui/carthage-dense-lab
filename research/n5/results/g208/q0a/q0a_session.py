"""N5 G208 Q0a: the fp16 baseline digests / tokens / after-load VRAM of one `carthage-bpts session` process.

Design I.6 (fp16 rollback): CARTHAGE_GATE_DIGEST at 600 / 5,000 / 9,900 prompt tokens plus the after-load VRAM. The
prompts are the first N tokens of models/wikitext2-test.qwen25.i32 (a frozen file, its sha256 recorded); 128 greedy
tokens each (EOS ignored by the session). After READY (the engine constructed) the device's memory.used and this
process's used_memory are read from nvidia-smi; a 0.1 s sampler keeps the peak while serving. Run under the lock:
    python3 tools/measuring_lock.py run -- python3 research/n5/results/g208/q0a/q0a_session.py BIN K MAX_LEN OUT.json
The environment (CARTHAGE_* / OMP_*) is the caller's and is recorded.
"""
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
MODEL = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"
TOKENS = ROOT / "models/wikitext2-test.qwen25.i32"
LENGTHS = (600, 5000, 9900)
N_NEW = 128


def smi(query):
    r = subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"], capture_output=True,
                       text=True, check=True)
    return [line.split(", ") for line in r.stdout.strip().splitlines() if line.strip()]


def proc_mib(pid):
    rows = [r for r in smi("compute-apps=pid,used_memory") if r[0] == str(pid)]
    return float(rows[0][1]) if rows else -1.0


def main():
    binary, k, max_len, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    ids = np.fromfile(TOKENS, dtype=np.int32)
    lengths = [n for n in LENGTHS if n + N_NEW + 16 <= max_len]
    rec = {"binary": str(binary), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "K": k,
           "max_len": max_len, "model": str(MODEL), "tokens_file": str(TOKENS),
           "tokens_sha256": hashlib.sha256(TOKENS.read_bytes()).hexdigest(), "n_new": N_NEW,
           "env": {e: v for e, v in sorted(os.environ.items()) if e.startswith(("CARTHAGE_", "OMP_"))},
           "loadavg_start": open("/proc/loadavg").read().split()[:3],
           "device_used_before_mib": float(smi("gpu=memory.used")[0][0]), "cases": []}
    t0 = time.time()
    p = subprocess.Popen([str(binary), "session", str(MODEL), str(k), str(max_len)], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT)
    if p.stdout.readline().strip() != "READY":
        raise SystemExit(f"session failed to start: {p.stderr.read()[-2000:]}")
    rec["load_s"] = round(time.time() - t0, 2)
    rec["device_used_after_load_mib"] = float(smi("gpu=memory.used")[0][0])
    rec["process_after_load_mib"] = proc_mib(p.pid)
    peak, stop = [rec["device_used_after_load_mib"]], []

    def sample():
        while not stop:
            peak.append(float(smi("gpu=memory.used")[0][0]))
            time.sleep(0.1)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    try:
        for n in lengths:
            prompt = ids[:n].tolist()
            t1 = time.time()
            p.stdin.write(f"G {N_NEW} " + " ".join(map(str, prompt)) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            if not line:
                raise SystemExit(f"session died: {p.stderr.read()[-2000:]}")
            r = json.loads(line)
            rec["cases"].append({"prompt_tokens": n, "tokens": r["tok"], "n_tokens": len(r["tok"]),
                                 "tokens_sha256": hashlib.sha256(json.dumps(r["tok"]).encode()).hexdigest(),
                                 "logits_fnv64": r.get("logits_fnv64"), "first_token_s": round(r["t"][0], 3),
                                 "wall_s": round(time.time() - t1, 2)})
            print(json.dumps({k2: v for k2, v in rec["cases"][-1].items() if k2 != "tokens"}), flush=True)
    finally:
        stop.append(1)
        th.join()
        rec["process_end_mib"] = proc_mib(p.pid)
        p.stdin.close()
        rec["rc"] = p.wait(120)
        rec["stderr"] = p.stderr.read()[-4000:]
    rec["device_peak_mib"] = max(peak)
    rec["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k2: rec[k2] for k2 in ("binary_sha256", "K", "max_len", "load_s", "device_used_before_mib",
                                             "device_used_after_load_mib", "process_after_load_mib",
                                             "device_peak_mib", "rc")}))


if __name__ == "__main__":
    main()
