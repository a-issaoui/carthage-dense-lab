"""X5 end-to-end agent benchmark (research/x5/PLAN.md queue item 4): a real tool loop against any OpenAI-compatible chat
endpoint (carthage-server, llama-server), timing whole completed tasks, not tokens.

Tasks are questions about this repository with a checkable answer; the model works through a text protocol (one
action per reply) so every server is driven identically:
    ACTION: <tool> <json arguments>
        tools: list_dir {"path"}, read_file {"path", "start", "end"}, grep {"pattern", "path"}
    FINAL: <answer>
The harness executes each tool locally (read-only, inside a pinned snapshot of the repository: `git archive` of
REPO_PIN, extracted once under ~/.cache, so edits to the working tree never change prompts) and returns its output
as the next user
message. Per task: wall time = model time (every request) + tool time + harness time; turns; prompt / completion tokens
(usage); success (the check). Live mode lets each engine take its own path (quality differences included); replay mode
sends one engine's recorded request sequence to another with the same output lengths, so engine cost is compared on
identical work.

  python3 research/x5/agent_bench.py live URL MODEL OUT.jsonl [--max-turns 8]
  python3 research/x5/agent_bench.py replay URL MODEL RECORDED.jsonl OUT.jsonl
Greedy (temperature 0), repetition_penalty 1 (the neutral value: Qwen2.5's generation_config sets 1.1).
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO_PIN = "aff9ccc"  # the tasks read this commit's files (the state of the 2026-11-01 runs); env AGENT_REPO_PIN overrides


def repo():
    """The pinned snapshot the tools read (created on first use): fixed prompts across commits of the working tree."""
    pin = os.environ.get("AGENT_REPO_PIN", REPO_PIN)
    d = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "carthage-agent-repo" / pin
    if not (d / ".complete").exists():
        d.mkdir(parents=True, exist_ok=True)
        arch = subprocess.run(["git", "-C", str(ROOT), "archive", pin], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(d)], input=arch, check=True)
        (d / ".complete").write_text(pin + "\n")
    return d.resolve()


SYSTEM = (
    "You answer questions about a software repository by using tools. Reply with exactly one line per turn, either\n"
    "ACTION: <tool> <json arguments>\nor\nFINAL: <answer>\n"
    "Tools: list_dir {\"path\": \"dir\"}; read_file {\"path\": \"file\", \"start\": 1, \"end\": 40} (line numbers); "
    "grep {\"pattern\": \"regex\", \"path\": \"file or dir\"} (matching lines with file:line).\n"
    "Use paths relative to the repository root. Keep the final answer short (a name or a number).")
# (question, check) - checks are written against the repository as it is; they are part of the benchmark's record
TASKS = [
    ("What is the value of FRESH_CHUNK in native/capi_dense.cpp?", lambda a: re.search(r"\b512\b", a)),
    ("Which environment variable sets the 7B engine's pipelined draft depth? Look in native/engine_bpts.cu.",
     lambda a: "CARTHAGE_PIPELINE" in a),
    ("What is PREFILL_CHUNK in native/engine_bpts.h?", lambda a: re.search(r"\b256\b", a)),
    ("Which function in native/capi_dense.cpp makes the idle-time re-prefill (its C name)?",
     lambda a: "cdense_warm" in a),
    ("How many query vectors per block does PA2 use (PA2_VEC in kernels/carthage_prefill_flash.cu)?",
     lambda a: re.search(r"\b64\b", a)),
    ("What default VRAM cap in MiB do the benchmark scripts export as VRAM_KILL_MB? Look in research/x5/l1_repro.sh.",
     lambda a: re.search(r"\b3400\b", a)),
]


def tool(name, args):
    try:
        base = repo()
        p = (base / str(args.get("path", "."))).resolve()
        if base not in p.parents and p != base:
            return "error: path outside the repository"
        if name == "list_dir":
            return "\n".join(sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir())[:200])
        if name == "read_file":
            lines = p.read_text(errors="replace").splitlines()
            a, b = int(args.get("start", 1)), int(args.get("end", 40))
            return "\n".join(f"{i}: {lines[i - 1]}" for i in range(max(1, a), min(len(lines), b) + 1))[:2000]
        if name == "grep":
            rx, out = re.compile(str(args["pattern"])), []
            for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
                if f.is_file() and f.suffix in {".py", ".cu", ".cpp", ".h", ".cuh", ".sh", ".md"}:
                    for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                        if rx.search(line):
                            out.append(f"{f.relative_to(base)}:{i}: {line.strip()}")
                if len(out) >= 40:
                    break
            return "\n".join(out[:40]) or "no match"
        return f"error: unknown tool {name}"
    except Exception as e:  # noqa: BLE001 - the model sees the error, as a real agent would
        return f"error: {type(e).__name__}: {e}"


def chat(url, model, messages, max_tokens=None):
    body = {"model": model, "messages": messages, "temperature": 0, "repetition_penalty": 1,
            "max_tokens": max_tokens or 128}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        res = json.loads(r.read())
    return res, time.perf_counter() - t0


def parse(text):
    m = re.search(r"FINAL:\s*(.+)", text)
    if m:
        return "final", m.group(1).strip(), None
    # "ACTION: tool {json}", or a bare "tool {json}" line naming a known tool (the 3B often drops the prefix)
    m = re.search(r"ACTION:\s*(\w+)\s*(\{.*?\})", text, re.S) or \
        re.search(r"^\s*(list_dir|read_file|grep)\s*(\{.*?\})", text, re.S | re.M)
    if m:
        try:
            return "action", m.group(1), json.loads(m.group(2))
        except json.JSONDecodeError:
            return "bad", text, None
    # neither an ACTION nor a FINAL line: the reply is the answer (as practical agent harnesses read a plain reply;
    # the same rule for every engine)
    return "final", text.strip(), None


def live(url, model, out, max_turns=8):
    with open(out, "w") as f:
        for qi, (q, check) in enumerate(TASKS):
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
            t0, model_s, tool_s, turns, ptok, ctok, answer, requests = time.perf_counter(), 0.0, 0.0, 0, 0, 0, None, []
            error = None
            for _ in range(max_turns):
                try:
                    res, dt = chat(url, model, msgs)
                except urllib.error.HTTPError as e:  # e.g. the context is full: the task fails, the run goes on
                    error = f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
                    break
                model_s += dt
                turns += 1
                text = res["choices"][0]["message"]["content"] or ""
                u = res.get("usage", {})
                ptok += u.get("prompt_tokens", 0)
                ctok += u.get("completion_tokens", 0)
                requests.append({"messages": list(msgs), "completion_tokens": u.get("completion_tokens", 0)})
                msgs.append({"role": "assistant", "content": text})
                kind, a, args = parse(text)
                if kind == "final":
                    answer = a
                    break
                t1 = time.perf_counter()
                obs = tool(a, args) if kind == "action" else "error: reply with one ACTION line or a FINAL line"
                tool_s += time.perf_counter() - t1
                msgs.append({"role": "user", "content": "OBSERVATION:\n" + obs})
            wall = time.perf_counter() - t0
            rec = {"task": qi, "question": q, "answer": answer, "error": error,
                   "success": bool(answer and check(answer)), "wall_s": wall,
                   "model_s": model_s, "tool_s": tool_s, "harness_s": wall - model_s - tool_s, "turns": turns,
                   "prompt_tokens": ptok, "completion_tokens": ctok, "repo": os.environ.get("AGENT_REPO_PIN", REPO_PIN),
                   "requests": requests}
            f.write(json.dumps(rec) + "\n")
            print(json.dumps({k: v for k, v in rec.items() if k != "requests"}), flush=True)


def replay(url, model, recorded, out):
    with open(out, "w") as f:
        for line in open(recorded):
            rec = json.loads(line)
            model_s, n = 0.0, 0
            for r in rec["requests"]:
                try:
                    _, dt = chat(url, model, r["messages"], max_tokens=max(1, r["completion_tokens"]))
                except urllib.error.HTTPError as e:
                    print(f"task {rec['task']}: HTTP {e.code} on request {n} (stopped this task)", flush=True)
                    break
                model_s += dt
                n += 1
            f.write(json.dumps({"task": rec["task"], "requests": n, "model_s": model_s}) + "\n")
            print(json.dumps({"task": rec["task"], "requests": n, "model_s": round(model_s, 3)}), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["live"]:
        live(a[1], a[2], a[3], int(a[5]) if len(a) > 5 and a[4] == "--max-turns" else 8)
    elif a[:1] == ["replay"]:
        replay(a[1], a[2], a[3], a[4])
    else:
        raise SystemExit(__doc__)
