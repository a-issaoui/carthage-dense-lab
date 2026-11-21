"""G758: the device peak of one request that fills the 32,768 window on the served path.
usage (under tools/measuring_lock.py): peak.py SERVER WORK OUT.json"""
import json, os, subprocess, sys, threading, time, urllib.request
from pathlib import Path

PORT, KEY, WINDOW, TOKENS = 18758, "e2e1-dummy-loopback-key", 32768, 128
HDR = {"x-api-key": KEY, "content-type": "application/json", "anthropic-version": "2023-06-01"}


def post(path: str, body: dict, timeout: int = 1800) -> dict:
    rq = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), HDR)
    return json.load(urllib.request.urlopen(rq, timeout=timeout))


def body_of(text: str) -> dict:
    return {"model": "carthage", "max_tokens": TOKENS,
            "messages": [{"role": "user", "content": text + "\n\nSummarise the text above in three sentences."}]}


def main() -> None:
    server, work, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    work.mkdir(parents=True, exist_ok=True)
    key = work / "key"; key.write_text(KEY + "\n"); key.chmod(0o600)
    text = "\n".join(p.read_text() for p in sorted(Path("research/n5").glob("*.md")) if p.name != "FIXES.md")
    text += Path("research/n5/FIXES.md").read_text()
    samples: list[tuple[float, int]] = []
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(1.0):
            q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.strip()
            if q.isdigit(): samples.append((round(time.time(), 1), int(q)))

    threading.Thread(target=sample, daemon=True).start()
    cmd = [server, "--model-dir", "/models/carthage-archive/models/KAT-Coder-V2.5-Dev", "--api-key-file", str(key),
           "--port", str(PORT), "--model-id", "kat-coder-v2.5-dev", "--model-alias", "carthage", "--rate-per-minute", "0",
           "--max-tokens-cap", "4096", "--cbin", "/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin", "--max-len",
           str(WINDOW), "--reuse", "512", "--no-warm", "--messages-greedy", "--thinking", "off"]
    p = subprocess.Popen(["setpriv", "--pdeathsig", "TERM", *cmd], stderr=open(work / "server.log", "w"),
                         env=dict(os.environ, CARTHAGE_Q35_LAYOUT="1", VRAM_KILL_MB="3600"))
    res: dict = {}
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=2); break
            except OSError:
                if p.poll() is not None: raise SystemExit(f"server exited rc {p.returncode}") from None
                time.sleep(1)
        res["loaded_mib"] = samples[-1][1]; t_load = time.time()
        lo, hi = 1000, len(text)  # the longest prefix whose prompt leaves room for the answer and under 1,024 spare
        while hi - lo > 2000:
            mid = (lo + hi) // 2
            n = post("/v1/messages/count_tokens", body_of(text[:mid]))["input_tokens"]
            lo, hi = (mid, hi) if n <= WINDOW - TOKENS - 64 else (lo, mid)
        res["prompt_tokens_counted"] = post("/v1/messages/count_tokens", body_of(text[:lo]))["input_tokens"]
        print("prompt tokens", res["prompt_tokens_counted"], flush=True)
        t0 = time.time(); r = post("/v1/messages", body_of(text[:lo]))
        res.update(wall_s=round(time.time() - t0, 1), stop=r["stop_reason"], usage=r["usage"],
                   peak_request_mib=max(m for t, m in samples if t >= t_load))
    finally:
        p.terminate(); p.wait(120); stop.set()
        res.update(peak_mib=max(m for _, m in samples), samples=len(samples),
                   shutdown=next((ln for ln in (work / "server.log").read_text().splitlines() if "shutdown " in ln), None),
                   kv_line=next((ln for ln in (work / "server.log").read_text().splitlines() if ln.startswith("KV:")), None))
        out.write_text(json.dumps(res, indent=1) + "\n")
        print({k: v for k, v in res.items()}, flush=True)


main()
