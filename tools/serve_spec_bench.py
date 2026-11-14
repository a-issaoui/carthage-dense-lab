#!/usr/bin/env python3
"""N5 G163: carthage-server's decode throughput, plain greedy against a speculation configuration, through
/v1/completions (the served path: tokenizer, HTTP, SSE), on tools/lookup_bench.py's token-id prompt sets.

  python3 tools/serve_spec_bench.py MODEL_DIR MODEL.cbin PROMPTS.json OUT.json [--config NAME=FLAGS ...] [--reps 3]
        [--max-new 256]

Each prompt's ids are decoded to text and must re-encode to the same ids (checked against the server's
usage.prompt_tokens and locally), so the served requests are the C ABI benchmark's. One server per configuration
(plain first: no flags); per prompt one warm-up then REPS - 1 timed streamed greedy requests (temperature 0,
repetition_penalty 1). Decode tok/s = (completion tokens - 1) / (last content chunk - first content chunk), the
client's clock, as lookup_bench pools it: tokens and time summed over prompts. Any answer that differs from plain's
exits 1 (the exactness contract). Run under tools/measuring_lock.py."""
import argparse
import json
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.bench_stats import file_sha256  # noqa: E402

PDEATH = ["setpriv", "--pdeathsig", "TERM"]  # the server dies with the bench (tests/test_serve_gpu.py)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def parse_config(spec: str) -> tuple[str, list[str]]:
    name, sep, flags = spec.partition("=")
    if not sep or not name or name == "plain":
        raise argparse.ArgumentTypeError(f"--config {spec!r}: expected NAME=FLAGS (NAME not 'plain')")
    return name, shlex.split(flags)


def stop(p) -> None:
    """A server that ignores SIGTERM must not keep the GPU."""
    p.terminate()
    try:
        p.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()


def serve(a, flags: list[str], max_len: int):
    port = free_port()
    p = subprocess.Popen([*PDEATH, str(ROOT / "build/carthage-server"), "--model-dir", str(a.model_dir), "--cbin",
                          str(a.cbin), "--max-len", str(max_len), "--insecure-local", "--port", str(port),
                          "--model-id", "q", "--rate-per-minute", "0", "--reuse", "0", *flags],  # cold prefill, as its G163 records
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url = f"http://127.0.0.1:{port}"
    import httpx
    for _ in range(600):
        if p.poll() is not None:
            raise SystemExit(f"carthage-server {flags} exited {p.returncode}: {p.communicate()[0][-2000:]}")
        try:
            if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                return p, url
        except httpx.HTTPError:
            time.sleep(0.5)
    stop(p)
    raise SystemExit(f"carthage-server {flags}: not healthy after 300 s")


def ask(url: str, prompt: str, max_new: int):
    """(text, completion tokens, prompt tokens, seconds from the first to the last content chunk)."""
    import httpx
    body = {"model": "q", "prompt": prompt, "max_tokens": max_new, "temperature": 0, "repetition_penalty": 1,
            "stream": True, "stream_options": {"include_usage": True}}
    text, stamps, usage = [], [], None
    with httpx.stream("POST", url + "/v1/completions", json=body, timeout=600) as r:
        if r.status_code != 200:
            raise SystemExit(f"/v1/completions: {r.status_code} {r.read()[:500]!r}")
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            e = json.loads(line[6:])
            if e.get("usage"):
                usage = e["usage"]
            for c in e.get("choices", []):
                if c.get("text"):
                    stamps.append(time.perf_counter())
                    text.append(c["text"])
    if usage is None or len(stamps) < 2 or stamps[-1] <= stamps[0]:
        raise SystemExit("/v1/completions: a stream without usage or two timed content chunks (decode tok/s needs both)")
    return "".join(text), usage["completion_tokens"], usage["prompt_tokens"], stamps[-1] - stamps[0]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="carthage-server decode tok/s: plain vs speculation (N5 G163)")
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("cbin", type=Path)
    ap.add_argument("prompts", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--config", type=parse_config, action="append", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args(argv)
    if a.reps < 2:
        ap.error("--reps must be >= 2 (one warm-up and at least one timed run)")
    if a.max_new < 2:
        ap.error("--max-new must be >= 2 (decode tok/s needs two tokens)")
    from runtime.native_tokenizer import NativeTokenizer
    P = json.loads(a.prompts.read_text())
    tok = NativeTokenizer(str(a.model_dir))
    texts = []
    for p in P["prompts"]:
        t = tok.decode(p["ids"], skip_special_tokens=False)
        if tok.encode(t) != p["ids"]:
            raise SystemExit(f"{p['name']}: its ids do not survive decode + encode; the served prompt would differ")
        texts.append(t)
    max_len = max(len(p["ids"]) for p in P["prompts"]) + a.max_new + 8
    res = {"model": str(a.cbin), "model_sha256": file_sha256(a.cbin), "prompts": str(a.prompts), "reps": a.reps,
           "max_new": a.max_new, "configs": {"plain": [], **dict(a.config)}, "per_prompt": {}}
    tot, want = {}, {}
    for name, flags in [("plain", []), *a.config]:
        p, url = serve(a, flags, max_len)
        try:
            n_sum = t_sum = 0.0
            for pr, text in zip(P["prompts"], texts, strict=True):
                runs = []
                for rep in range(a.reps):
                    out, n, n_prompt, secs = ask(url, text, a.max_new)
                    if n_prompt != len(pr["ids"]):
                        raise SystemExit(f"{pr['name']}: the server encoded {n_prompt} prompt tokens, not {len(pr['ids'])}")
                    if want.setdefault(pr["name"], (out, n)) != (out, n):
                        print(f"{name} {pr['name']}: the answer differs from plain greedy's", file=sys.stderr)
                        return 1
                    if rep:
                        runs.append((n - 1, secs))
                        n_sum += n - 1
                        t_sum += secs
                res["per_prompt"].setdefault(pr["name"], {})[name] = {
                    "tokens": n, "tok_s": [round(k / s, 1) for k, s in runs]}
            tot[name] = (n_sum, t_sum)
        finally:
            stop(p)
    plain = tot["plain"][0] / tot["plain"][1]
    res["aggregate"] = {c: {"tok_s": round(n / t, 1), "speedup": round(n / t / plain, 4)} for c, (n, t) in tot.items()}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for c, v in res["aggregate"].items():
        print(f"aggregate {c}: {v['tok_s']} tok/s x{v['speedup']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
