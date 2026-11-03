"""X5: device memory a serving carthage-server allocates AFTER load (lazily: CUDA graphs per batch size and slot, module
code, local memory, ...) - the allocations that can still fail when another process takes the memory after start.
With the draft graphs on (default) and off (CARTHAGE_DRAFT_GRAPH=0): if the growth without graphs is ~0, the draft
graphs are the only post-load allocations (and their instantiation falls back to direct launches when memory is
gone); the second pass of the same workload must add nothing.

  python3 tools/measuring_lock.py run -- python3 research/x5/post_load_growth.py OUT.jsonl [SLOTS MAX_LEN VARIANTS]
VARIANTS (comma-separated, default lazy,nograph): lazy (graphs built on first use, the default), nograph
(CARTHAGE_DRAFT_GRAPH=0), prebuild (CARTHAGE_PREBUILD_GRAPHS=1: every draft graph built at load), capped:CAP
(--vram-cap-mib CAP: the engine keeps a graph only while the device stays within CAP - peak <= CAP, answers = lazy's),
capped:CAP:RESERVE (and --vram-reserve-mib RESERVE: less room than the graphs want, so the limit must bite).
Server: a plan of SLOTS x MAX_LEN (default 4 x 1024) at LO 120 for the live device, --reuse 64. Workload (twice): one
greedy request; SLOTS concurrent of different lengths (batch sizes SLOTS -> 1); a long prompt (256-row prefill chunks); a reuse follow-up; a
sampled request (it runs alone: the slot's own draft graph). nvidia-smi memory.used every 0.1 s (device-wide; nothing
else runs on the GPU under the lock; a transient shorter than the sampling interval can be missed).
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
import vram_pressure as vp  # noqa: E402

DOC = (ROOT / "docs/ROADMAP.md").read_text()


def server(plan, log_path, cap="0", reserve="16"):
    """The plan's configuration WITHOUT --plan and with --vram-cap-mib 0 (MEASUREMENT ONLY: the plan is made without
    --prebuild-graphs, so a prebuilt run's graphs are not in its prediction and its post-load check would refuse it)."""
    c = json.loads(plan.read_text())["config"]
    env = {k: v for k, v in os.environ.items() if k not in ("VRAM_KILL_MB", "CARTHAGE_BATCH_PIECE")}
    env.update(CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10")
    port = 18700 + os.getpid() % 100
    log = open(log_path, "a")
    p = subprocess.Popen(["setpriv", "--pdeathsig", "TERM", str(ROOT / "build/carthage-server"), "--model-dir",
                          str(vp.MODEL), "--cbin", str(vp.CBIN), "--bpts", "--reuse", "64", "--bpts-slots",
                          str(c["slots"]), "--max-len", str(c["max_len"]), "--lo-cache-mb", str(int(c["lo_cache_mb"])),
                          "--vram-cap-mib", cap, "--vram-reserve-mib", reserve, "--insecure-local", "--port", str(port), "--model-id", "m",
                          "--rate-per-minute", "0", "--max-queue", "64"], stdout=log, stderr=subprocess.STDOUT, env=env)
    url = f"http://127.0.0.1:{port}"
    for _ in range(600):
        try:
            with urllib.request.urlopen(url + "/healthz", timeout=1):
                return p, url
        except Exception:  # noqa: BLE001
            if p.poll() is not None:
                raise SystemExit(f"server exited {p.returncode}: see {log_path}") from None
            time.sleep(0.5)
    raise SystemExit("server not ready")


def used():
    return float(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True).stdout.split()[0])


def chat(url, text, n, temperature=0.0):
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": n,
                       "temperature": temperature, "top_p": 0.9, "top_k": 0, "seed": 7, "repetition_penalty": 1}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def workload(url, slots, max_len):
    out = [chat(url, "Name three rivers in Africa.", 32)]
    res = [""] * slots

    def go(k):
        res[k - 1] = chat(url, f"Count from one to {k * 10} in words.", 16 * k)
    th = [threading.Thread(target=go, args=(k,)) for k in range(1, slots + 1)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    out += res
    out.append(chat(url, DOC[3000:3000 + min(2400, 2 * max_len)] + "\nSummarise the text above in one sentence.", 24))
    out.append(chat(url, "Name three rivers in Africa. And three in Asia?", 24))
    out.append(chat(url, "Write a haiku about the sea.", 24, temperature=0.7))
    return out


def main():
    out = Path(sys.argv[1])
    slots, max_len = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (4, 1024)
    variants = sys.argv[4].split(",") if len(sys.argv) > 4 else ["lazy", "nograph"]
    plan = out.with_suffix(f".{slots}x{max_len}.plan.json")
    subprocess.run([sys.executable, str(ROOT / "tools/serve_plan.py"), "--cbin", str(vp.CBIN), "--max-len", str(max_len),
                    "--slots", str(slots), "--cap-mib", "3904", "-o", str(plan)], check=True,  # measurement: the device
                   env={k: v for k, v in os.environ.items() if k != "VRAM_KILL_MB"})
    rec = open(out, "a")
    for variant in variants:
        os.environ["CARTHAGE_DRAFT_GRAPH"] = "0" if variant == "nograph" else "1"
        os.environ["CARTHAGE_PREBUILD_GRAPHS"] = "1" if variant == "prebuild" else "0"
        log_path = plan.with_suffix(".server.log")
        mark = log_path.stat().st_size if log_path.exists() else 0
        v = variant.split(":")
        p, url = server(plan, log_path, v[1] if v[0] == "capped" else "0", v[2] if len(v) > 2 else "16")
        log = log_path.read_text()[mark:]
        su = json.loads([ln for ln in log.splitlines() if ln.startswith("carthage-server: startup {")][-1].split(" ", 2)[2])
        base = used()
        row = {"variant": variant, "slots": slots, "max_len": max_len, "after_load_mib": su["device_after_load_mib"],
               "engine_measured_mib": su["engine_measured_mib"],
               "engine_predicted_mib": json.loads(plan.read_text())["memory"]["pred_engine_mib"],
               "decision": su["decision"], "idle_after_ready_mib": base}
        try:
            passes(url, row, slots, max_len)
        finally:
            p.terminate()
            p.communicate(timeout=60)
        tail = log_path.read_text()[mark:]
        row["graph_denied_line"] = "past the" in tail and "cap: drafting without it" in tail
        row["growth_pass1_mib"] = row["pass1_peak_mib"] - row["after_load_mib"]
        row["growth_pass2_over_pass1_mib"] = row["pass2_peak_mib"] - row["pass1_peak_mib"]
        rec.write(json.dumps(row) + "\n")
        rec.flush()
        print(json.dumps(row), flush=True)


def passes(url, row, slots, max_len):
    for pas in (1, 2):
        peak, stop = [used()], []

        def sample(peak=peak, stop=stop):
            while not stop:
                peak.append(used())
                time.sleep(0.1)
        t = threading.Thread(target=sample, daemon=True)
        t.start()
        try:
            row[f"pass{pas}_answers"] = workload(url, slots, max_len)
        finally:
            stop.append(1)
            t.join()
        row[f"pass{pas}_peak_mib"], row[f"pass{pas}_end_mib"] = max(peak), used()


if __name__ == "__main__":
    main()
