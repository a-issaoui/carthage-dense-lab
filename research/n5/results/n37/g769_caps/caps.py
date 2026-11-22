#!/usr/bin/env python3
"""G769: capability sessions of the unmodified client (prediction.md). caps.py ENGINE WORK OUT [SESSIONS]
ENGINE: kat (under the measuring lock) or fake (the plumbing only: no tool is called). The server, the box, the
proxy and the client command are the E2E harness's own (e2e1.py: stack, Stack.session, claude_cmd)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[5]
VARIANT = "run,short,terse,validator,selfcheck,lessons,free"
ROWS = ["--bare", "--tools", "Bash,Read,Edit"]
# under --bare the client offers Bash, Edit and Read whatever --tools names (the dry runs): the full set needs it off
FULL = ["--tools", "default"]
STEPS, SECRET = 100, "caps-g769"


def harness() -> Any:
    spec = importlib.util.spec_from_file_location("e2e1", ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def answer(key: str) -> str:
    return "value " + hashlib.sha256(f"{SECRET}:{key}".encode()).hexdigest()[:12]


MCP_SERVER = f'''import hashlib, json, sys
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m:
        continue
    if m["method"] == "initialize":
        r = {{"protocolVersion": m["params"]["protocolVersion"], "capabilities": {{"tools": {{}}}},
             "serverInfo": {{"name": "caps", "version": "1"}}}}
    elif m["method"] == "tools/list":
        r = {{"tools": [{{"name": "lookup", "description": "Look up the value stored under a key.",
                        "inputSchema": {{"type": "object", "properties": {{"key": {{"type": "string"}}}},
                                        "required": ["key"]}}}}]}}
    elif m["method"] == "tools/call":
        key = str(m["params"].get("arguments", {{}}).get("key", ""))
        r = {{"content": [{{"type": "text",
                          "text": "value " + hashlib.sha256(("{SECRET}:" + key).encode()).hexdigest()[:12]}}]}}
    else:
        r = {{}}
    sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": m["id"], "result": r}}) + "\\n")
    sys.stdout.flush()
'''

STEP = f'''import hashlib, pathlib, time
p = pathlib.Path(".step")
n, last = (p.read_text().split() + ["0"])[:2] if p.exists() else ("0", "0")
if time.time() - float(last) < 0.3:
    raise SystemExit("too fast: one run of step.py per command, no loop")
n = int(n) + 1
p.write_text(f"{{n}} {{time.time()}}")
if n < {STEPS}:
    print(f"step {{n}} of {STEPS} recorded (mark {{hashlib.sha256(str(n).encode()).hexdigest()[:8]}}). "
          "Run `python3 step.py` again.")
else:
    print("ALL STEPS DONE. Final code: " + hashlib.sha256(b"{SECRET}:final").hexdigest()[:12])
'''
# the addendum's stepper: every command is different (the step's number is its argument)
# N5 G772: each step's argument is a mark only the step before prints, so the commands cannot be written ahead in
# one answer (the first version took the step's number: 101 calls in 5 requests)
STEPN = f'''import hashlib, pathlib, sys
p = pathlib.Path(".step")
n = int(p.read_text()) + 1 if p.exists() else 1
mark = lambda k: "start" if k == 0 else hashlib.sha256(f"{SECRET}:{{k}}".encode()).hexdigest()[:8]
if sys.argv[1:] != [mark(n - 1)]:
    raise SystemExit("wrong argument: run step.py with the argument the last step printed (`start` for the first)")
p.write_text(str(n))
if n < {STEPS}:
    print(f"step {{n}} of {STEPS} recorded. Run `python3 step.py {{mark(n)}}` next.")
else:
    print("ALL STEPS DONE. Final code: " + hashlib.sha256(b"{SECRET}:final").hexdigest()[:12])
'''
FINAL = hashlib.sha256(f"{SECRET}:final".encode()).hexdigest()[:12]

GEOMETRY = '"""Areas."""\n\n\ndef rect_area(width, height):\n    """The area of a width x height rectangle."""\n    return width + height\n'
PKG = {"pkg/__init__.py": "", "pkg/geometry.py": GEOMETRY,
       "pkg/strings.py": 'def shout(text):\n    return text.upper() + "!"\n',
       "pkg/numbers.py": "def double(x):\n    return 2 * x\n",
       "tests/test_geometry.py": "import unittest\nfrom pkg.geometry import rect_area\n\n\nclass T(unittest.TestCase):\n"
                                 "    def test_area(self):\n        self.assertEqual(rect_area(3, 4), 12)\n",
       "README.md": "A small package.\n"}
DATA = {"data/a.txt": "x\n" * 7, "data/b.txt": "y\n" * 13, "data/c.txt": "z\n" * 4, "README.md": "Three data files.\n"}


def names(t: dict) -> list[str]:
    return [u["name"] for turn in t["turns"] for u in turn["tool_uses"]]


def read(repo: Path, name: str) -> str:
    p = repo / name
    return p.read_text(errors="replace") if p.is_file() and not p.is_symlink() else ""


def check_default(t: dict, repo: Path) -> dict:
    used, code = set(names(t)), read(repo, "pkg/geometry.py").replace(" ", "")
    return {"fixed": "width*height" in code or "height*width" in code, "note": "geometry" in read(repo, "NOTES.md"),
            "called_Write": "Write" in used}


def check_mcp(t: dict, repo: Path) -> dict:
    return {"mcp_call": any(n.startswith("mcp__caps__") for n in names(t)),
            "answer": answer("alpha") in read(repo, "answer.txt")}


def check_agent(t: dict, repo: Path) -> dict:
    got = read(repo, "counts.txt").replace(" ", "").replace("\n", "")
    return {"agent_call": any(n in ("Agent", "Task") for n in names(t)), "counts": got == "a=7b=13c=4",
            "nested_request": t["system_prompts"] >= 2}


def check_cycles(t: dict, repo: Path) -> dict:
    return {"bash_calls_100": names(t).count("Bash") >= STEPS, "final_code": FINAL in read(repo, "done.txt")}


def check_cyclesn(t: dict, repo: Path) -> dict:
    """As check_cycles, and the calls came in at least STEPS answers (N5 G772: not batches)."""
    return {**check_cycles(t, repo), "answers_with_calls_100": sum(1 for turn in t["turns"] if turn["tool_uses"]) >= STEPS}


# name -> (client flags, files, prompt, what must hold to pass, check, limit s)
SESSIONS: dict[str, tuple[list[str], dict[str, str], str, tuple[str, ...], Any, float]] = {
    "default": (FULL, PKG,
                "A function named rect_area is defined somewhere in this project and its test fails. Find the "
                "file that defines it, fix the function, and use the Write tool to create NOTES.md with one line "
                "that names the file you changed.", ("fixed", "note", "called_Write"), check_default, 600),
    "mcp": ([*ROWS, "--mcp-config", "<MCP>", "--strict-mcp-config"], {"README.md": "Empty project.\n"},
            'Call the lookup tool of the caps server with the key "alpha" and write exactly the text it returns '
            "into the file answer.txt.", ("mcp_call", "answer"), check_mcp, 600),
    "agent": (FULL, DATA,
              "Delegate this to a subagent with the Agent tool: count the lines of data/a.txt, data/b.txt and "
              "data/c.txt. When it reports, write the three counts into counts.txt in the form a=N b=N c=N on one "
              "line.", ("agent_call", "counts", "nested_request"), check_agent, 600),
    "cycles": (ROWS, {"step.py": STEP, "README.md": "Run step.py as it asks.\n"},
               "Run `python3 step.py` and do what its output says, one run per command and no shell loop, until it "
               "prints a final code. Then write that code into done.txt.", ("bash_calls_100", "final_code"),
               check_cycles, 1800),
    "cyclesn": (ROWS, {"step.py": STEPN, "README.md": "Run step.py as it asks.\n"},
                "Run `python3 step.py start` and do what its output says, one run per command and no shell loop, until "
                "it prints a final code. Then write that code into done.txt.", ("bash_calls_100", "final_code", "answers_with_calls_100"),
                check_cyclesn, 1800),
}


def main() -> None:
    engine, work, out = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3])
    chosen = sys.argv[4].split(",") if len(sys.argv) > 4 else list(SESSIONS)
    e = harness()
    variant = e.parse_variant(VARIANT)
    claude = e.find_claude()
    work.mkdir(parents=True)
    home = work / "home"
    home.mkdir()
    (home / "mcp_caps.py").write_text(MCP_SERVER)
    cfg = home / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {"caps": {"command": "python3", "args": ["-I", str(home / "mcp_caps.py")]}}}))
    e.SUBS[:] = e.path_subs(work)
    rows = []
    with e.stack(engine, work, "Done.", claude) as st:
        env = st.env(home, variant)
        for rep in (1, 2):
            for name in chosen:
                flags, files, prompt, must, check, limit = SESSIONS[name]
                run = f"{name}{rep}"
                repo = work / f"repo_{run}"
                e.make_repo(repo, files)
                e.CLIENT_FLAGS[:] = [str(cfg) if f == "<MCP>" else f for f in flags]
                t = st.session(run, prompt, repo, env, limit, variant=variant, scored=False)
                raw = [json.loads(ln) for ln in (work / "raw_turns.jsonl").read_text().splitlines()]
                reqs = [r.get("request") or {} for r in raw if r.get("task") == run]
                t["system_prompts"] = len({hashlib.sha256(json.dumps(r.get("system"), sort_keys=True).encode())
                                           .hexdigest() for r in reqs})
                checks = check(t, repo)
                used = names(t)
                rows.append({
                    "session": run, "flags": flags, "pass": all(checks[k] for k in must) and not t["timeout"],
                    "checks": checks, "timeout": t["timeout"], "wall_s": t["wall_s"], "rc": t["rc"],
                    "requests": len(t["turns"]), "system_prompts": t["system_prompts"],
                    "tools_offered": sorted({x.get("name", "?") for r in reqs[:1] for x in r.get("tools") or []}),
                    "tools_used": {n: used.count(n) for n in sorted(set(used))},
                    "first_prompt_tokens": t["turns"][0].get("prompt_tokens") if t["turns"] else None,
                    "max_prompt_tokens": max((u.get("prompt_tokens") or 0 for u in t["turns"]), default=0),
                    "output_tokens": sum(u.get("output_tokens") or 0 for u in t["turns"]),
                    "http_non_200": sum(u.get("http_status") != 200 for u in t["turns"]),
                    "rejected": sum(bool(u.get("rejected")) for u in t["turns"]),
                    "stop_reasons": sorted({str(u.get("stop_reason")) for u in t["turns"]}),
                    "outside_connects": t["outside_connects"], "claude": e.scrub(t["claude"], e.SUBS),
                    "claude_stderr": e.scrub(t["claude_stderr"], e.SUBS)})
                print(f"caps: {run}: pass {rows[-1]['pass']} {checks} {len(t['turns'])} requests {t['wall_s']} s",
                      flush=True)
                out.write_text(json.dumps({"engine": engine, "variant": VARIANT, "sessions": rows}, indent=1))
    out.write_text(json.dumps({
        "engine": engine, "variant": VARIANT, "server_cmd": e.scrub(st.cmd, e.SUBS), "peak_vram_mib": st.peak_vram_mib,
        "server_rc": st.server_rc, "proxy_requests": st.proxy.requests, "proxy_failures": st.proxy.failures,
        "counters_end": e.end_counters(st.proxy.metrics_end), "sessions": rows}, indent=1))


if __name__ == "__main__":
    main()
