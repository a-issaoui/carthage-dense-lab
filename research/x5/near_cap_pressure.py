"""X5 cap policy, step 4: ONE pressure test at the top candidate cap. carthage-server serves the largest LO 0 context
the planner admits at CAP (1 slot; 10,240 positions at 3,600 [calc]) with --plan; another process (build/vram_hog 0)
then takes all free device memory, crossing the watchdog line (~/.local/bin/vram-watchdog.sh: above 3,600 MiB device
total it kills the largest GPU process that is not protected - carthage is). Expected: the watchdog kills the HOG, not
the server; every request sent while the hog lives returns the unpressured server's answer or the generic 500 (the
first one cold: its draft graph cannot be built under the cap, the engine drafts without it); after the kill every
answer is exact again. Valid only if the hog held its memory, the device total was seen above 3,600 MiB while it
lived, and the watchdog's log names the hog's pid.
  CARTHAGE_ROPE_TABLE=... python3 tools/measuring_lock.py run -- python3 research/x5/near_cap_pressure.py OUT.jsonl CAP MAX_LEN
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CBIN = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"
WATCH_LOG = Path.home() / ".local/state/vram-watch.log"
DOC = (ROOT / "docs/ROADMAP.md").read_text()[4000:12000]
REQS = [("rivers", "Name three rivers in Africa.", 24), ("seven", "Give one fact about the number 7.", 24),
        ("long", DOC + "\nSummarise the text above in one sentence.", 24), ("city", "Name a city starting with K.", 16)]


def used():
    return float(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True).stdout.split()[0])


def ask(url, text, n):
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0,
                       "repetition_penalty": 1}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:300]
    except Exception as e:  # noqa: BLE001 - a reset / hang is a result here
        return -1, repr(e)[:300]


def server(plan, cap, log_path):
    env = {k: v for k, v in os.environ.items() if k not in ("VRAM_KILL_MB", "CARTHAGE_BATCH_PIECE",
                                                            "CARTHAGE_PREBUILD_GRAPHS")}
    env.update(CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10")
    port = 18900 + os.getpid() % 100
    log = open(log_path, "a")
    p = subprocess.Popen(["setpriv", "--pdeathsig", "TERM", str(ROOT / "build/carthage-server"), "--model-dir",
                          str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct"), "--cbin", str(CBIN), "--bpts", "--reuse", "64",
                          "--plan", str(plan), "--vram-cap-mib", str(cap), "--insecure-local", "--port", str(port),
                          "--model-id", "m", "--rate-per-minute", "0", "--max-queue", "64"],
                         stdout=log, stderr=subprocess.STDOUT, env=env)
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


def tail(path, mark):
    """The file from byte offset mark (a size taken earlier) to its end, decoded."""
    with open(path, "rb") as f:
        f.seek(mark)
        return f.read().decode(errors="replace")


def stop(p):
    p.terminate()
    p.communicate(timeout=60)


def main():
    out, cap, max_len = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    plan, log_path = out.with_suffix(f".{cap}.plan.json"), out.with_suffix(f".{cap}.server.log")
    subprocess.run([sys.executable, str(ROOT / "tools/serve_plan.py"), "--cbin", str(CBIN), "--max-len", max_len,
                    "--slots", "1", "--lo-cache-mb", "0", "--cap-mib", cap, "-o", str(plan)], check=True,
                   env={k: v for k, v in os.environ.items() if k != "VRAM_KILL_MB"})
    rec = {"cap": float(cap), "max_len": int(max_len), "plan": json.loads(plan.read_text())["memory"]}
    p, url = server(plan, cap, log_path)  # the reference: a fresh server, no pressure
    try:
        ref = [ask(url, t, n) for _, t, n in REQS]
        rec["reference_peak_mib"] = used()
    finally:
        stop(p)
    assert all(s == 200 for s, _ in ref), ref
    mark = log_path.stat().st_size  # byte offsets: the logs are sliced as bytes (the watchdog writes UTF-8 dashes)
    p, url = server(plan, cap, log_path)
    rec["startup"] = json.loads([ln for ln in tail(log_path, mark).splitlines()
                                 if ln.startswith("carthage-server: startup {")][-1].split(" ", 2)[2])
    rec["server_pid"], rec["idle_after_ready_mib"] = p.pid, used()
    wmark = WATCH_LOG.stat().st_size
    rows, after = [], []
    try:
        h = subprocess.Popen(["setpriv", "--pdeathsig", "TERM", str(ROOT / "build/vram_hog"), "0"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert h.stdout is not None and h.stdin is not None
        rec["hog_pid"], rec["hog_held"], t0 = h.pid, h.stdout.readline().strip(), time.perf_counter()
        rec["total_with_hog_mib"] = used()
        for (label, t, n), (_, want) in zip(REQS, ref, strict=True):  # cold: no request before the pressure
            alive0 = h.poll() is None
            s, got = ask(url, t, n)
            rows.append({"req": label, "status": s, "hog_alive_at_start": alive0, "hog_alive_at_end": h.poll() is None,
                         "kind": "exact" if s == 200 and got == want else ("MISMATCH" if s == 200 else "error"),
                         "text": got[:160]})
        try:
            h.wait(timeout=60)  # the watchdog's poll is 5 s, then TERM, 3 s, KILL
            rec["hog_exit"], rec["hog_lived_s"] = h.returncode, round(time.perf_counter() - t0, 1)
        except subprocess.TimeoutExpired:
            rec["hog_exit"] = "still alive after 60 s: released by the script"
            h.stdin.close()
            h.wait(timeout=60)
        rec["server_alive_after_pressure"] = p.poll() is None
        if rec["server_alive_after_pressure"]:
            after = [ask(url, t, n) for _, t, n in REQS]
    finally:
        stop(p)
    wlog = tail(WATCH_LOG, wmark)
    rec["watchdog_killed_hog"] = f"SAFETY-KILL pid={rec['hog_pid']} " in wlog
    rec["watchdog_killed_server"] = f"SAFETY-KILL pid={rec['server_pid']} " in wlog
    rec["watchdog_lines"] = [ln for ln in wlog.splitlines() if "!!!" in ln or "---" in ln]
    rec["pressure"] = rows
    rec["after_exact"] = [s == 200 and got == want for (s, got), (_, want) in zip(after, ref, strict=True)]
    slog = tail(log_path, mark)
    rec["graph_denied_line"] = "cap: drafting without it" in slog
    rec["engine_failure_lines"] = sum(ln.startswith("carthage-server: request failed in the engine: ")
                                      for ln in slog.splitlines())
    rec["valid"] = rec["hog_held"].startswith("HELD") and rec["total_with_hog_mib"] > 3600 and rec["watchdog_killed_hog"]
    rec["ok"] = (rec["valid"] and not rec["watchdog_killed_server"] and rec["server_alive_after_pressure"] and
                 all(r["kind"] != "MISMATCH" and (r["kind"] == "exact" or (r["status"] == 500 and "internal server error"
                                                                           in r["text"])) for r in rows) and
                 all(rec["after_exact"]) and len(rec["after_exact"]) == 4
                 and rec["engine_failure_lines"] == sum(r["kind"] == "error" for r in rows))
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1), flush=True)
    if not rec["ok"]:
        raise SystemExit("NOT OK (see the record)")


if __name__ == "__main__":
    main()
