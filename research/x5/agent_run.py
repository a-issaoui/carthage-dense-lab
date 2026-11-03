"""X5 agent benchmark runner (research/x5/agent_bench.py): one model, both engines tuned, under one measuring lock.
Carthage: build/carthage-server with --reuse 64 --warm (H03 / H03-T) and --lookup -16 --lookup-ngram 0 (P1); llama.cpp:
llama-server with its best agent-class step-0a speculation (--spec-type ngram-simple), flash attention off and on, its
prompt cache on (default). Live runs for each, then each engine replays the other's recorded request sequence.

  python3 tools/measuring_lock.py run -- python3 research/x5/agent_run.py 1.5b OUTDIR
7b (X5 Track L 3): Carthage --bpts (the 7B BPTS engine: copy drafts on by default; --reuse 64 = class-preserving
reuse, CR1; --warm) at max_len 2048, with a whole-chunk reuse control (--reuse 512); llama.cpp at its 7B tuned
config (fa on, -ngl 20, 6 threads) + ngram-simple, context 2048 for both:
  python3 tools/measuring_lock.py run -- python3 research/x5/agent_run.py 7b OUTDIR
fixed (the cross-commit instrument): every engine replays the canonical captured inputs research/x5/agent_inputs/MODEL.jsonl
(recorded request sequences: prompts, tool outputs and output lengths fixed), Carthage twice, llama.cpp (fa on) once:
  python3 tools/measuring_lock.py run -- python3 research/x5/agent_run.py fixed MODEL OUTDIR
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench/baselines"))
sys.path.insert(0, str(ROOT / "research/x5"))
import agent_bench  # noqa: E402


def port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait(url, proc, secs=300):
    for _ in range(secs * 2):
        if proc.poll() is not None:
            raise SystemExit(f"server exited rc={proc.returncode}")
        try:
            urllib.request.urlopen(url + "/health" if "llama" in url else url + "/healthz", timeout=1)
            return
        except Exception:  # noqa: BLE001 - not up yet
            time.sleep(0.5)
    raise SystemExit("server did not come up")


FLAGS = ["--reuse", "64", "--warm", "--lookup", "-16", "--lookup-ngram", "0"]  # the full config; ablations override
FLAGS7 = ["--bpts", "--reuse", "64", "--warm"]  # 64: class-preserving reuse (CR1)
ENV7 = {"CARTHAGE_LO_CACHE_MB": "240", "CARTHAGE_DRAFT_TAU": "0.4", "OMP_WAIT_POLICY": "ACTIVE", "OMP_NUM_THREADS": "10"}
G7 = "/models/carthage-archive/gguf/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"


def carthage(m, out, replay=None, flags=None, env=None):
    p = port()
    cbin = ROOT / f"models/cbin/qwen2.5-{m}-m0.cbin"
    model = ROOT / f"models/hf/Qwen2.5-{m.upper()}-Instruct"
    max_len = "8192"
    if m == "7b":  # the BPTS artifact; the 1.5B directory carries the shared Qwen2.5 tokenizer and chat template
        cbin, model, max_len = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin", ROOT / "models/hf/Qwen2.5-1.5B-Instruct", "2048"
        flags = FLAGS7 if flags is None else flags
        env = {**ENV7, **(env or {})}
    proc = subprocess.Popen([str(ROOT / "build/carthage-server"), "--model-dir", str(model), "--cbin", str(cbin),
                             "--max-len", max_len, "--insecure-local", "--port", str(p), "--model-id", "m",
                             "--rate-per-minute", "0", *(FLAGS if flags is None else flags)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env=dict(os.environ, VRAM_KILL_MB=os.environ.get("VRAM_KILL_MB", "3400"), **(env or {})))  # admission
    url = f"http://127.0.0.1:{p}"
    try:
        wait(url, proc)
        if replay:
            agent_bench.replay(url, "m", replay, out)
        else:
            agent_bench.live(url, "m", out)
    finally:
        proc.terminate()
        proc.communicate(timeout=60)


def llamacpp(m, out, fa, replay=None):
    from adapter_llamacpp import Adapter
    from engines import LLAMA_NEW
    gguf = f"/models/carthage-archive/gguf/qwen2.5-{m}-instruct-q4_k_m.gguf"
    cfg = {"bin": LLAMA_NEW, "gguf": gguf, "ctx_per_slot": 8192, "fa": fa, "extra": ["--spec-type", "ngram-simple", "--jinja"]}
    if m == "7b":  # its tuned 7B partial-offload config (bench/baselines/engines.py llamacpp-q4km-q25-7b)
        gguf = G7
        cfg.update(gguf=G7, ctx_per_slot=2048, ngl=20, threads=6)
    a = Adapter(gguf, cfg)
    try:
        url = f"http://127.0.0.1:{a.port}"
        if replay:
            agent_bench.replay(url, "m", replay, out)
        else:
            agent_bench.live(url, "m", out)
    finally:
        a.close()


def summary(path):
    rows = [json.loads(line) for line in open(path)]
    if "wall_s" in rows[0]:
        return {"tasks": len(rows), "success": sum(r["success"] for r in rows),
                "wall_s": round(sum(r["wall_s"] for r in rows), 2),
                "model_s": round(sum(r["model_s"] for r in rows), 2), "turns": sum(r["turns"] for r in rows),
                "completion_tokens": sum(r["completion_tokens"] for r in rows)}
    return {"tasks": len(rows), "requests": sum(r["requests"] for r in rows),
            "model_s": round(sum(r["model_s"] for r in rows), 2)}


def ablation(m, outdir):
    """Carthage only: which server flags help or hurt in a tight tool loop (the warm runs right before the next turn)."""
    o = Path(outdir)
    o.mkdir(parents=True, exist_ok=True)
    cfgs = {"full": FLAGS, "no_warm": ["--reuse", "64", "--lookup", "-16", "--lookup-ngram", "0"],
            "warm_now": FLAGS + ["--warm-delay-ms", "0"], "plain": []}  # warm_now: the old immediate warm
    for name, fl in cfgs.items():
        for rep in range(2):
            carthage(m, o / f"carthage_{name}_r{rep}.jsonl", flags=fl)
    res = {p.stem: summary(p) for p in sorted(o.glob("*.jsonl"))}
    (o / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main(m, outdir):
    o = Path(outdir)
    o.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_WAIT_POLICY", "ACTIVE")
    carthage(m, o / "carthage_live.jsonl")
    for fa in ("off", "on"):
        llamacpp(m, o / f"llama_fa{fa}_live.jsonl", fa)
    llamacpp(m, o / "llama_faon_replay_of_carthage.jsonl", "on", replay=o / "carthage_live.jsonl")
    carthage(m, o / "carthage_replay_of_llama.jsonl", replay=o / "llama_faon_live.jsonl")
    res = {p.stem: summary(p) for p in sorted(o.glob("*.jsonl"))}
    (o / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main7(outdir):
    o = Path(outdir)
    o.mkdir(parents=True, exist_ok=True)
    for rep in range(2):
        carthage("7b", o / f"carthage_live_r{rep}.jsonl")
        carthage("7b", o / f"carthage_reuse512_r{rep}.jsonl", flags=["--bpts", "--reuse", "512", "--warm"])
    llamacpp("7b", o / "llama_faon_live.jsonl", "on")
    llamacpp("7b", o / "llama_faon_replay_of_carthage.jsonl", "on", replay=o / "carthage_live_r0.jsonl")
    carthage("7b", o / "carthage_replay_of_llama.jsonl", replay=o / "llama_faon_live.jsonl")
    res = {p.stem: summary(p) for p in sorted(o.glob("*.jsonl"))}
    (o / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def fixed(m, outdir):
    o = Path(outdir)
    o.mkdir(parents=True, exist_ok=True)
    inputs = ROOT / f"research/x5/agent_inputs/{m}.jsonl"
    for rep in range(2):
        carthage(m, o / f"carthage_r{rep}.jsonl", replay=inputs)
    llamacpp(m, o / "llama_faon.jsonl", "on", replay=inputs)
    res = {p.stem: summary(p) for p in sorted(o.glob("*.jsonl"))}
    (o / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "fixed":
        fixed(sys.argv[2], sys.argv[3])
        raise SystemExit(0)
    if sys.argv[1] == "7b":
        main7(sys.argv[2])
        raise SystemExit(0)
    (ablation if len(sys.argv) > 3 and sys.argv[3] == "ablation" else main)(sys.argv[1], sys.argv[2])
