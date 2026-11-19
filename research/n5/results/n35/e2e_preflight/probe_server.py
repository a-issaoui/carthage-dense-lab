"""Stage 7 preflight, step 1: bring KAT up through the E2E harness's own bring-up (e2e1.start_server, engine `30b`,
with E2E1_SERVER = kat_server.sh) on loopback, then check its startup and reuse lines, /metrics before and after a
request, and a two-turn request sequence whose second turn restores the first's prefix (carthage_prompt_reused_tokens
delta and message usage cache_read_input_tokens). Run under the measuring lock:

    E2E1_SERVER=$PWD/research/n5/results/n35/e2e_preflight/kat_server.sh \
    python3 tools/measuring_lock.py run -- python3 research/n5/results/n35/e2e_preflight/probe_server.py \
        --work /var/tmp/carthage-e2e/probe --out research/n5/results/n35/e2e_preflight/probe_server.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
E2E1 = ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py"


def load_e2e1():
    spec = importlib.util.spec_from_file_location("e2e1", E2E1)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {E2E1}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def metrics(port: int, key: str) -> dict[str, float]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/metrics", headers={"authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        m = re.match(r"^(carthage_[a-z_]+(?:\{[^}]*\})?)\s+(\S+)$", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def message(port: int, key: str, body: dict) -> tuple[dict, float]:
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/messages", data=data, method="POST",
                                 headers={"authorization": f"Bearer {key}", "content-type": "application/json",
                                          "anthropic-version": "2023-06-01"})
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as r:
        reply = json.loads(r.read().decode())
    return reply, time.monotonic() - t


def delta(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {k: round(b[k] - a.get(k, 0.0), 4) for k in b if b[k] != a.get(k, 0.0)}


# a neutral system text of a few thousand tokens, so the first turn crosses several 512-row snapshot grid points
SYSTEM = " ".join(f"Rule {i}: keep each answer short, state only what was asked, and never invent a file name." for i in range(160))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.work.exists():
        raise SystemExit(f"{a.work} exists")
    a.work.mkdir(parents=True)
    e2e1 = load_e2e1()
    port = e2e1.free_port()
    t0 = time.monotonic()
    proc, cmd, log = e2e1.start_server("30b", a.work, port, "")
    rec: dict = {"load_s": round(time.monotonic() - t0, 1), "server_cmd_tail": cmd[-12:]}
    try:
        err = log.read_text(errors="replace")
        rec["startup_lines"] = [ln for ln in err.splitlines() if ln.startswith("carthage-server:")]
        key = e2e1.KEY
        m0 = metrics(port, key)
        rec["metrics_before"] = m0
        turn1 = {"model": e2e1.ALIAS, "max_tokens": 24, "system": SYSTEM, "thinking": {"type": "disabled"},
                 "messages": [{"role": "user", "content": "Name one prime number between 10 and 20. One word."}]}
        r1, w1 = message(port, key, turn1)
        m1 = metrics(port, key)
        text1 = "".join(b.get("text", "") for b in r1.get("content", []) if b.get("type") == "text")
        turn2 = {**turn1, "messages": [*turn1["messages"], {"role": "assistant", "content": text1 or "13"},
                                       {"role": "user", "content": "And one between 20 and 30? One word."}]}
        r2, w2 = message(port, key, turn2)
        m2 = metrics(port, key)
        r3, w3 = message(port, key, turn1)  # the first turn again: a shorter prompt after a longer one (prefix shrinks)
        m3 = metrics(port, key)
        rec["turns"] = [{"wall_s": round(w, 3), "usage": r.get("usage"), "stop_reason": r.get("stop_reason"),
                         "text": "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text"),
                         "metrics_delta": delta(ma, mb)}
                        for (r, w, ma, mb) in ((r1, w1, m0, m1), (r2, w2, m1, m2), (r3, w3, m2, m3))]
        rec["metrics_after"] = m3
        rec["first_and_third_equal"] = rec["turns"][0]["text"] == rec["turns"][2]["text"]
    finally:
        e2e1.stop_server(proc)
        rec["server_rc"] = proc.returncode
        rec["stderr_tail"] = log.read_text(errors="replace").splitlines()[-15:]
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("load_s", "startup_lines")}, indent=1))
    for t in rec["turns"]:
        print(t["wall_s"], t["usage"], t["metrics_delta"].get("carthage_prompt_reused_tokens_total"), repr(t["text"]))


if __name__ == "__main__":
    os.environ.setdefault("E2E1_SERVER", str(HERE / "kat_server.sh"))
    main()
