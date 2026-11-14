#!/usr/bin/env python3
"""N5 G359 / G361 e: one greedy generation per expert placement through `carthage-native session` (one row, the served decode path):
the tokens (must be identical across placements: NE1 only moves work to the GPU), the per-token times and the VRAM
used once loaded. Writes OUT_DIR/<name>.json per placement and prints one summary line each; exits non-zero on the
first placement whose tokens differ from the first run's, or whose session does not load within LOAD_S.
    python3 tools/moe_session_ab.py MODEL.cbin PROMPT_IDS.txt N MAX_LEN OUT_DIR name[:ENV=V,...] ...
"""
import json
import os
import statistics
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = [str(ROOT / "build" / "carthage-native")]
LOAD_S = 600.0  # a bound, not a tuning: the 30B loads in ~60 s from a cold page cache


def vram_used_mib() -> int:
    """The engine's GPU: the one CUDA_VISIBLE_DEVICES names (one index), else device 0."""
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    return int(subprocess.run(["nvidia-smi", "-i", dev, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True).stdout.split()[0])


def run(model: str, ids: str, n: int, max_len: int, env: dict[str, str]) -> dict:
    p = subprocess.Popen([*BINARY, "session", model, "1", str(max_len)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         env=dict(os.environ, **env))
    assert p.stdin and p.stdout and p.stderr
    guard = threading.Timer(LOAD_S, p.kill)  # a load that never prints READY ends here, not in a blocked readline
    guard.start()
    try:
        line = p.stdout.readline()
        guard.cancel()
        if line.strip() != "READY":
            raise SystemExit(f"no READY: {line!r} {p.stderr.read()[-2000:]}")
        vram = vram_used_mib()
        p.stdin.write(f"G {n} {ids}\n")
        p.stdin.flush()
        out = json.loads(p.stdout.readline())
        p.stdin.close()
        err = p.stderr.read()
        p.wait(timeout=300)
    finally:
        guard.cancel()
        if p.poll() is None:
            p.kill()
    t = out["t"]  # cumulative seconds: t[0] is the prefill, each later step one decoded token
    return {"env": env, "vram_mib": vram, "tok": out["tok"], "t": t, "stderr_tail": err[-600:],
            "decode_ms_median": 1e3 * statistics.median(b - a for a, b in zip(t, t[1:], strict=False))}


def main() -> None:
    model, ids_path, n, max_len, out_dir = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
    if n < 2:
        raise SystemExit("N >= 2: a decode time needs two generated tokens")
    ids = Path(ids_path).read_text().strip()
    out_dir.mkdir(parents=True, exist_ok=True)
    first = None
    for spec in sys.argv[6:]:
        name, _, envs = spec.partition(":")
        env = dict(kv.split("=", 1) for kv in envs.split(",") if kv)
        r = run(model, ids, n, max_len, env)
        first = first if first is not None else r["tok"]
        r["tokens_equal_first"] = r["tok"] == first
        (out_dir / f"{name}.json").write_text(json.dumps(r) + "\n")
        ms = r["decode_ms_median"]
        print(f"{name}: {ms:.1f} ms/token median ({1e3 / ms:.1f} tok/s), VRAM {r['vram_mib']} MiB, "
              f"tokens equal the first run: {r['tokens_equal_first']}", flush=True)
        if not r["tokens_equal_first"]:
            raise SystemExit(f"{name}: tokens differ from the first run's (placement invariance)")


if __name__ == "__main__":
    main()
