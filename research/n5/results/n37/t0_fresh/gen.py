"""T0 of G768, GPU half: one greedy generation per E2E-2 task in a fresh context (the request and the files as
shipped, no transcript), asking for a contract check as assertions. usage: gen.py SERVER OUT.json [TASK,...]"""
import importlib.util, json, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path.cwd()
E = ROOT / "research/n5/results/claude_backend/e2e1"
spec = importlib.util.spec_from_file_location("e2", E / "e2e2_tasks.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
PORT, KEY = 18768, "e2e1-dummy-loopback-key"
ASK = """Below is a request and the files of a repository as they are now. Do not fix anything.

Write one file, check_contract.py, that checks the behaviour the request and the docstrings or comments STATE, not what the code currently does (the code may be wrong or incomplete). Go through the text sentence by sentence: for every stated rule, every boundary case and every error case the text names, write one assertion whose input and wanted value come from the text. Run each assertion in its own try block so that all of them run; print one line for each one that fails (what was called, what was wanted, what came back); exit with status 1 if any failed, else print OK and exit with status 0. Import the modules from the current directory. Reply with the file in one ```python block and nothing else.

Request: %s

%s"""


def prompt(t: dict) -> str:
    return ASK % (t["prompt"], "\n\n".join(f"--- {n} ---\n{c}" for n, c in t["files"].items()))


def main() -> None:
    server, out = sys.argv[1], Path(sys.argv[2])
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else [t["name"] for t in m.TASKS]
    work = out.parent; key = work / "key"; key.write_text(KEY + "\n"); key.chmod(0o600)
    cmd = [server, "--model-dir", "/models/carthage-archive/models/KAT-Coder-V2.5-Dev", "--api-key-file", str(key),
           "--port", str(PORT), "--model-id", "kat-coder-v2.5-dev", "--model-alias", "carthage", "--rate-per-minute", "0",
           "--max-tokens-cap", "4096", "--cbin", "/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin", "--max-len",
           "32768", "--reuse", "512", "--no-warm", "--messages-greedy", "--thinking", "off"]
    import os
    p = subprocess.Popen(["setpriv", "--pdeathsig", "TERM", *cmd], stderr=open(work / "server.log", "w"),
                         env=dict(os.environ, CARTHAGE_Q35_LAYOUT="1", VRAM_KILL_MB="3600"))
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=2); break
            except OSError:
                if p.poll() is not None: raise SystemExit(f"server exited rc {p.returncode}") from None
                time.sleep(1)
        got = {}
        for n in names:
            t = next(t for t in m.TASKS if t["name"] == n)
            body = {"model": "carthage", "max_tokens": 3000, "messages": [{"role": "user", "content": prompt(t)}]}
            rq = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/messages", json.dumps(body).encode(),
                                        {"x-api-key": KEY, "content-type": "application/json", "anthropic-version": "2023-06-01"})
            t0 = time.time(); r = json.load(urllib.request.urlopen(rq, timeout=900))
            got[n] = {"text": "".join(b.get("text", "") for b in r["content"]), "stop": r["stop_reason"],
                      "usage": r["usage"], "wall_s": round(time.time() - t0, 1)}
            print(n, got[n]["stop"], got[n]["usage"], got[n]["wall_s"], flush=True)
            out.write_text(json.dumps(got, indent=1))
    finally:
        p.terminate(); p.wait(60)


main()
