#!/usr/bin/env python3
"""G271's arms (plans/2026-11-13_g271_prefix_reuse_default.md, "Script and arms" + review #6 / #7 / #9 / #10 / #14):
one server start per arm and pass, script S1 through tools/messages_loop.py, interleaved A B C D / D C B A / A B C D.

    python3 tools/measuring_lock.py run -- python3 research/n5/results/g271/q67_arms.py ENGINE OUTDIR [--passes 3]

ENGINE: 7b | 1.5b | 3b (fake: the CPU dry run). Per start it records the startup reuse line, the loop's per-turn record, nvidia-smi's
utilisation and memory at 1 s (GPU-busy time and peak MiB, review #10 / #14) and the load average before and after.
`compare` (tools/messages_loop.py) then checks every arm against OFF of the same pass.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools"))
import messages_loop as ml  # noqa: E402

SERVER = ROOT / "build/carthage-server"
TOK = ROOT / "models/hf/Qwen2.5-1.5B-Instruct"  # the Qwen2.5 tokenizer and template (the 3B / 7B share both)
KEY = "g271-dummy-loopback-key"  # not a secret: the loopback server's own dummy key
KEYFILE = Path("/nonexistent")  # set by main(): a temporary directory outside the results tree (FIXES G336)
MAX_LEN = 10240
ENGINES = {
    "7b": (["--cbin", str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"), "--bpts", "--lo-cache-mb", "0"],
           {"CARTHAGE_DRAFT_TAU": "0.4", "OMP_WAIT_POLICY": "ACTIVE", "OMP_NUM_THREADS": "10", "VRAM_KILL_MB": "3600",
            "CARTHAGE_ROPE_TABLE": str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.rope10240.bin")}),
    "fake": (["--fake-engine", 'Running.\n<tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call>',
              "--fake-delay-ms", "5"], {}),  # the preflight dry run (no GPU)
    # FIXES G345: the dense m0 files store RoPE for 4,096 positions; --max-len 10,240 needs the 32,768 sidecar
    "1.5b": (["--cbin", str(ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin")],
             {"VRAM_KILL_MB": "3600", "CARTHAGE_ROPE_TABLE": str(ROOT / "models/cbin/qwen2.5-1.5b-m0.rope32768.bin")}),
    "3b": (["--cbin", str(ROOT / "models/cbin/qwen2.5-3b-m0.cbin")],
           {"VRAM_KILL_MB": "3600", "CARTHAGE_ROPE_TABLE": str(ROOT / "models/cbin/qwen2.5-3b-m0.rope32768.bin")}),
}
# R passes --no-warm explicitly: warm is on by default since G271
ARMS = {"OFF": ["--reuse", "0"], "R": ["--reuse", "64", "--no-warm"],
        "W200": ["--reuse", "64", "--warm", "--warm-delay-ms", "200"],
        "W0": ["--reuse", "64", "--warm", "--warm-delay-ms", "0"]}
ORDER = [["OFF", "R", "W200", "W0"], ["W0", "W200", "R", "OFF"]]


def load() -> str:
    return " ".join(Path("/proc/loadavg").read_text().split()[:3])


def free_port() -> int:
    """A port nothing listens on now (review r1 #1: a fixed port could answer /healthz for another service)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stop(p: subprocess.Popen, server: bool = False) -> None:
    """SIGTERM, then SIGKILL after 60 s, and reap (review r1 #7 / #8: no orphan server). A server already dead with a
    failure status fails the arm (review r2 #3)."""
    if server and p.poll() not in (None, 0, -15):
        raise SystemExit(f"carthage-server exited rc {p.returncode}")
    p.terminate()
    try:
        rc = p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = p.wait(60)
        if server:
            raise SystemExit("carthage-server ignored SIGTERM for 60 s (killed)") from None
    if server and rc not in (0, -15):  # review r3 #2: a failure status at the stop fails the arm
        raise SystemExit(f"carthage-server exited rc {rc}")


def owns(pid: int, port: int) -> bool:
    """Review r3 #1: the process listening on the port is our child (ss names the listener's pid)."""
    out = subprocess.run(["ss", "-Hltnp", f"sport = :{port}"], capture_output=True, text=True, check=False).stdout
    return f"pid={pid}," in out


def start(engine: str, arm: str, port: int, work: Path) -> tuple[subprocess.Popen, Path]:
    args, extra_env = ENGINES[engine]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CARTHAGE_", "ANTHROPIC_"))} | extra_env
    env["CUDA_VISIBLE_DEVICES"] = "0"  # review r2 #1: the device nvidia-smi -i 0 samples
    cmd = ["setpriv", "--pdeathsig", "TERM", str(SERVER), "--model-dir", str(TOK), "--api-key-file", str(KEYFILE),
           "--port", str(port), "--model-id", "qwen2.5", "--model-alias", "claude-opus-5-5", "--rate-per-minute", "0",
           "--max-tokens-cap", "4096", "--max-len", str(MAX_LEN), *args, *ARMS[arm]]
    log = work / f"{arm}.server.err"
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log.open("w"), env=env)
    for _ in range(1200):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1) as r:
                # review r2 #2 / r3 #1: our child must be alive and be the port's listener
                if r.status == 200 and p.poll() is None and owns(p.pid, port):
                    return p, log
        except OSError:
            if p.poll() is not None:  # it exited: a port taken after free_port() shows here too
                raise SystemExit(f"{arm}: carthage-server exited rc {p.returncode}: {log.read_text()[-1500:]}") from None
            time.sleep(0.5)
    stop(p)
    raise SystemExit(f"{arm}: no /healthz within 600 s")


def smi(out: Path) -> subprocess.Popen:
    return subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits",
                             "-l", "1"], stdout=out.open("w"), stderr=subprocess.DEVNULL)


def smi_summary(path: Path) -> dict:
    rows = [tuple(int(x) for x in ln.split(",")) for ln in path.read_text().splitlines() if ln.strip()]
    if not rows:
        raise SystemExit(f"{path.name}: no nvidia-smi sample")
    return {"samples": len(rows), "gpu_busy_s": sum(u for u, _ in rows) / 100, "peak_mib": max((m for _, m in rows), default=0)}


def main() -> int:
    engine, outdir = sys.argv[1], Path(sys.argv[2])
    passes = int(sys.argv[sys.argv.index("--passes") + 1]) if "--passes" in sys.argv else 3
    script = json.loads((Path(__file__).with_name("s1.json")).read_text())
    if engine != "7b":
        script["cost_model"] = None  # the cost model is the 7B's; the dense engines report measured values only
    outdir.mkdir(parents=True, exist_ok=True)
    global KEYFILE
    with tempfile.TemporaryDirectory(prefix="g271-") as tmp:  # removed on every exit (review #5)
        KEYFILE = Path(tmp) / "key"
        KEYFILE.write_text(KEY + "\n")
        os.chmod(KEYFILE, 0o600)
        return arms(engine, outdir, passes, script)


def arms(engine: str, outdir: Path, passes: int, script: dict) -> int:
    for i in range(passes):
        work = outdir / f"p{i + 1}"
        work.mkdir(exist_ok=True)
        for arm in ORDER[i % 2]:
            stamp = {"engine": engine, "pass": i + 1, "arm": arm, "load_before": load()}
            port = free_port()
            p, log = start(engine, arm, port, work)
            mon = None
            try:
                mon = smi(work / f"{arm}.smi.csv")  # review r2 #4: inside the try, so the server is stopped
                res = ml.run(ml.Client(f"http://127.0.0.1:{port}", KEY), script)
                time.sleep(2)  # the last turn's warm (if any) shows in the GPU samples
                if p.poll() is not None:  # review r1 #6: a server that died during the arm fails it
                    raise SystemExit(f"{arm}: carthage-server exited rc {p.returncode} during the arm")
                if mon.poll() is not None:  # review r1 #5: the monitor must have run the whole arm
                    raise SystemExit(f"{arm}: nvidia-smi exited rc {mon.returncode}")
            finally:
                try:  # review r2 #5
                    if mon is not None:
                        stop(mon)
                finally:
                    stop(p, server=True)
            line = next((ln for ln in log.read_text().splitlines() if ln.startswith("carthage-server: reuse {")), None)
            if line is None:  # review r1 #4
                raise SystemExit(f"{arm}: no startup reuse line in {log.name}")
            res |= stamp | {"load_after": load(), "reuse_line": None if line is None else json.loads(line.split(" ", 2)[2]),
                            "gpu": smi_summary(work / f"{arm}.smi.csv")}
            (work / f"{arm}.json").write_text(json.dumps(res, indent=1) + "\n")
            print(f"{engine} p{i + 1} {arm}: {len(res['turns'])} turns, TTFT {res['total_ttft_server_s']} s, "
                  f"wall {res['total_wall_s']} s, load {stamp['load_before']} -> {res['load_after']}", flush=True)
        cmp = ml.compare(json.loads((work / "OFF.json").read_text()),
                         {a: json.loads((work / f"{a}.json").read_text()) for a in ARMS if a != "OFF"})
        (work / "compare.json").write_text(json.dumps(cmp, indent=1) + "\n")
        print(f"{engine} p{i + 1} exact {cmp['exact']}: " + json.dumps({a: v["ttft_ratio"] for a, v in cmp["arms"].items()}),
              flush=True)
        if not cmp["exact"]:
            print(f"{engine}: an arm differs from OFF - stop (a P0 finding)", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
