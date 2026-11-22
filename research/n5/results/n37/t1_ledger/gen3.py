"""G790: the requirement list written by the model itself, one greedy generation per E2E-2 task in a fresh context
(the request and the files as shipped), saved as NOTES/NAME.txt for --task-notes. usage: gen3.py SERVER OUT.json NOTES [TASK,...]"""
import importlib.util, json, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path.cwd()
E = ROOT / "research/n5/results/claude_backend/e2e1"
spec = importlib.util.spec_from_file_location("e2", E / "e2e2_tasks.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
PORT, KEY = 18768, "e2e1-dummy-loopback-key"
ASK = """Below is a request and the files of a repository as they are now. Do not fix anything and do not write code.

Write the complete list of behaviours the finished code must have, as a numbered list, one observable behaviour per line, at most 14 lines of at most 25 words.
Cover every function in the files, not only the one the request names, and for each one every case its docstring, its comments or the request state: the empty input, zero, a negative number, an unknown name, the exact exception type, order, ties, the end of the output.
Include the behaviours that already work. Where the words give a value, add one call with its result. Do not say what is wrong and do not say how to fix it.

Request: %s

%s"""


def prompt(t: dict) -> str:
    return ASK % (t["prompt"], "\n\n".join(f"--- {n} ---\n{c}" for n, c in t["files"].items()))


def main() -> None:
    server, out = sys.argv[1], Path(sys.argv[2])
    notes = Path(sys.argv[3]); notes.mkdir(parents=True, exist_ok=True)
    names = sys.argv[4].split(",") if len(sys.argv) > 4 else [t["name"] for t in m.TASKS]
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
            msgs = [{"role": "user", "content": prompt(t)}]; t0 = time.time()
            body = {"model": "carthage", "max_tokens": 1500, "messages": msgs}
            rq = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/messages", json.dumps(body).encode(),
                                        {"x-api-key": KEY, "content-type": "application/json", "anthropic-version": "2023-06-01"})
            r = json.load(urllib.request.urlopen(rq, timeout=900))
            text = "".join(b.get("text", "") for b in r["content"]).strip()
            lines = [x for x in text.splitlines() if x[:1].isdigit()]
            if r["stop_reason"] != "end_turn" or not lines:
                raise SystemExit(f"{n}: no list (stop {r['stop_reason']}, {len(lines)} lines)")
            (notes / f"{n}.txt").write_text("\n".join(lines) + "\n")
            got[n] = {"text": text, "lines": len(lines), "stop": r["stop_reason"], "usage": r["usage"],
                      "wall_s": round(time.time() - t0, 1)}
            print(n, got[n]["lines"], got[n]["usage"], got[n]["wall_s"], flush=True)
            out.write_text(json.dumps(got, indent=1))
    finally:
        p.terminate(); p.wait(60)


main()
