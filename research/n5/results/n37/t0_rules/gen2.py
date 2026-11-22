"""Rule-grounded variant (2026-11-22; arXiv 2607.06636): the rules quoted first, then one assertion per rule.
T0 of G768, GPU half: one greedy generation per E2E-2 task in a fresh context (the request and the files as
shipped, no transcript), asking for a contract check as assertions. usage: gen.py SERVER OUT.json [TASK,...]"""
import importlib.util, json, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path.cwd()
E = ROOT / "research/n5/results/claude_backend/e2e1"
spec = importlib.util.spec_from_file_location("e2", E / "e2e2_tasks.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
PORT, KEY = 18768, "e2e1-dummy-loopback-key"
ASK = """Below is a request and the files of a repository as they are now. Do not fix anything and do not write code yet.

List every rule that the request, the docstrings or the comments STATE about behaviour, one per line, in this form:
RULE: "<the sentence or phrase, copied exactly>" | CALL: <one concrete call or input> | WANT: <the result or the exception>
Keep a rule only when its WANT can be read from the quoted words themselves (a value, a named exception, a stated boundary). Leave out any rule whose result would have to be worked out or guessed, and anything the text does not say. Reply with the list and nothing else.

Request: %s

%s"""
ASK2 = """Now write one file, check_contract.py, with exactly one assertion per RULE line above and no others. Run each in its own try block so that all of them run; for each one that fails print one line: FAIL, the quoted rule, what was called, what was wanted, what came back. Exit with status 1 if any failed, else print OK and exit with status 0. Import the modules from the current directory. Reply with the file in one ```python block and nothing else."""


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
            msgs = [{"role": "user", "content": prompt(t)}]; t0 = time.time(); texts = []; use = []
            for ask in (None, ASK2):
                if ask: msgs += [{"role": "assistant", "content": texts[-1]}, {"role": "user", "content": ask}]
                body = {"model": "carthage", "max_tokens": 3000, "messages": msgs}
                rq = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/messages", json.dumps(body).encode(),
                                            {"x-api-key": KEY, "content-type": "application/json", "anthropic-version": "2023-06-01"})
                r = json.load(urllib.request.urlopen(rq, timeout=900))
                texts.append("".join(b.get("text", "") for b in r["content"])); use.append(r["usage"])
            got[n] = {"rules": texts[0], "text": texts[1], "stop": r["stop_reason"], "usage": use[1], "usage_rules": use[0],
                      "wall_s": round(time.time() - t0, 1)}
            print(n, got[n]["stop"], got[n]["usage"], got[n]["wall_s"], flush=True)
            out.write_text(json.dumps(got, indent=1))
    finally:
        p.terminate(); p.wait(60)


main()
