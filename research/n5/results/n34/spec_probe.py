#!/usr/bin/env python3
"""N5 G460: what speculative decoding buys KAT through llama.cpp, before any Carthage code.

  python3 tools/measuring_lock.py run -- python3 research/n5/results/n34/spec_probe.py OUT.json NAME=ARGS [NAME=ARGS...]

Each NAME=ARGS is one server configuration (ARGS split on spaces, appended to the common arguments). For each: the
server is started, one chat request asks for a 150-line file to be written back with one small change (the shape of an
agent's edit: mostly copied text) and one asks for a new function (little to copy), both greedy; recorded: the
server's decode rate, the drafted and accepted token counts, the device memory and a hash of each answer (exact
speculation leaves the hash equal to the first configuration's).
A configuration named base also gets the batch curve: a cached prompt is extended by about 8 to 1,024 tokens and the
server's own prompt timing gives the cost per verified token at each batch size against one decoded token (the
saving a K-token draft can reach at full acceptance; uniform routing predicts 1.15 at 10 tokens and 4.1 at 128).
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

SRV = os.environ.get("SPEC_SERVER", "/models/carthage-archive/build/llama.cpp-5a4afd8/bin/llama-server")
GGUF = os.environ.get("SPEC_GGUF", "/models/carthage-archive/gguf/kat-coder-v2.5-dev/Kwaipilot_KAT-Coder-V2.5-Dev-Q4_K_M.gguf")
COMMON = os.environ.get("SPEC_COMMON", '-c 24576 -np 1 --temp 0 --seed 0 -ngl 99 --jinja --reasoning-budget 0 '
                        '--chat-template-kwargs {"enable_thinking":false}').split()
PORT = int(os.environ.get("SPEC_PORT", "18593"))
N_PREDICT = int(os.environ.get("SPEC_N_PREDICT", "700"))
FILE = "".join(f"def step_{i}(x, y={i}):\n    \"\"\"Combine x and y for stage {i}.\"\"\"\n    total = x * {i + 2} + y\n"
               f"    if total % {i % 7 + 2} == 0:\n        return total // {i % 7 + 2}\n    return total - {i}\n\n\n" for i in range(18))
PROMPTS = {
    "edit": "Here is utils.py:\n```python\n" + FILE + "```\nRename the parameter `y` to `offset` in step_3 only and "
            "write the whole file back in one python code block, nothing else.",
    "new": "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals, with a "
           "docstring and five assert-based examples below it. One python code block, nothing else.",
}


def smi() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return max(int(x) for x in out.split())


def ask(prompt: str) -> dict:
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": N_PREDICT, "temperature": 0, "seed": 0}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    text = d["choices"][0]["message"].get("content") or ""
    t = d.get("timings", {})
    return {"wall_s": round(time.monotonic() - t0, 2), "tokens": d["usage"]["completion_tokens"],
            "tok_s": round(t.get("predicted_per_second", 0.0), 2), "prompt_tok_s": round(t.get("prompt_per_second", 0.0), 1),
            "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
            "sha": hashlib.sha256(text.encode()).hexdigest()[:16]}


def raw(prompt: str) -> dict:
    body = {"prompt": prompt, "n_predict": 1, "temperature": 0, "seed": 0, "cache_prompt": True}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["timings"]


def batch_curve() -> list[dict]:
    """Extend a cached prompt by growing pieces; prompt_n is the server's count of the rows it evaluated."""
    lines = (FILE * 12).splitlines(keepends=True)
    at, rows = 60, []
    raw("".join(lines[:at]))
    for step in (1, 4, 16, 64, 128):  # lines added: about 8 to 1,024 tokens
        t = raw("".join(lines[:at + step]))
        at += step
        rows.append({"lines": step, "prompt_n": t.get("prompt_n"), "prompt_ms": round(t.get("prompt_ms", 0.0), 1),
                     "ms_per_row": round(t.get("prompt_ms", 0.0) / max(1, t.get("prompt_n") or 1), 2),
                     "decode_ms": round(t.get("predicted_per_token_ms", 0.0), 2)})
    return rows


def run(name: str, args: list[str], log_dir: str) -> dict:
    with open(os.path.join(log_dir, f"spec_{name}.log"), "w") as log:
        p = subprocess.Popen([SRV, "-m", GGUF, "--host", "127.0.0.1", "--port", str(PORT), *COMMON, *args],
                             stdout=log, stderr=subprocess.STDOUT)
    rec: dict = {"name": name, "args": args, "load": open("/proc/loadavg").read().split()[:3]}
    try:
        for _ in range(900):
            if p.poll() is not None:
                rec["error"] = f"server exited {p.returncode}"
                return rec
            try:
                if b'"ok"' in urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read():
                    break
            except OSError:
                pass
            time.sleep(1)
        else:
            rec["error"] = "no health in 900 s"
            return rec
        for k, prompt in PROMPTS.items():
            rec[k] = ask(prompt)
            rec["device_mib"] = max(rec.get("device_mib", 0), smi())
        if name == "base":
            rec["batch_curve"] = batch_curve()
    except (OSError, KeyError, ValueError) as e:
        rec["error"] = repr(e)
    finally:
        p.terminate()
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            p.kill()
    return rec


def main() -> None:
    if len(sys.argv) < 3 or any("=" not in a for a in sys.argv[2:]):
        raise SystemExit(__doc__)
    out = sys.argv[1]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    rows = []
    for spec in sys.argv[2:]:
        name, _, args = spec.partition("=")
        rows.append(run(name, args.split(), os.path.dirname(os.path.abspath(out))))
        print(json.dumps(rows[-1]), flush=True)
        with open(out, "w") as f:
            json.dump(rows, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
