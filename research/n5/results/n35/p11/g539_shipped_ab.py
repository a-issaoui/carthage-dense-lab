"""N5 G539: eager module loading (the launchers' default) against CUDA_MODULE_LOADING=LAZY on shipped families, the
same binary, interleaved. Per start: process start to READY, device memory in use after the first command
(nvidia-smi), the first command's time (8 greedy tokens after a 16-token prompt) and its output line.

Run: python3 tools/measuring_lock.py run -- python3 research/n5/results/n35/p11/g539_shipped_ab.py OUT.json MODEL..."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[5]
EXE = ROOT / "build" / "carthage-native"
REPEATS = 3
PROMPT = "G 8 " + " ".join(str(1000 + (i * 7919) % 20000) for i in range(16))


def smi() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def start(model: str, lazy: bool) -> Dict[str, object]:
    env = {k: v for k, v in os.environ.items() if k != "CUDA_MODULE_LOADING"}
    if lazy:
        env["CUDA_MODULE_LOADING"] = "LAZY"
    t0 = time.perf_counter()
    p = subprocess.Popen([str(EXE), "session", model, "1", "2048"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    assert p.stdin and p.stdout
    assert p.stdout.readline().strip() == "READY"
    t1 = time.perf_counter()
    p.stdin.write(PROMPT + "\n")
    p.stdin.flush()
    tok = json.loads(p.stdout.readline())["tok"]
    t2 = time.perf_counter()
    used = smi()
    p.stdin.close()
    assert p.wait(timeout=120) == 0
    return {"ready_s": round(t1 - t0, 3), "first_command_s": round(t2 - t1, 3), "smi_mib": used, "tok": tok}


def main(out: str, models: List[str]) -> None:
    res: Dict[str, object] = {"loadavg_start": os.getloadavg()[0], "idle_mib": smi(), "models": {}}
    for m in models:
        rows: Dict[str, List[Dict[str, object]]] = {"lazy": [], "eager_default": []}
        for _ in range(REPEATS):
            rows["lazy"].append(start(m, True))
            rows["eager_default"].append(start(m, False))
        toks = {json.dumps(r["tok"]) for v in rows.values() for r in v}
        res["models"][Path(m).name] = {**rows, "tokens_equal": len(toks) == 1}  # type: ignore[index]
    res["loadavg_end"] = os.getloadavg()[0]
    Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
