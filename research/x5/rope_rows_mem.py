"""X5 cap policy: device memory after load of carthage-server --bpts at 1 slot, LO 0, beyond the stored 4,096-row RoPE
table (the startup summary's device_after_load_mib, --vram-cap-mib 0: measurement only), per (max_len, sidecar): after
the engine uploads only max_len rows of CARTHAGE_ROPE_TABLE, the memory follows max_len whichever sidecar is given, and
tools/vram_model_bpts.py predicts it (tests/test_vram_plan.py MEASURED).
  python3 tools/measuring_lock.py run -- python3 research/x5/rope_rows_mem.py OUT.jsonl 6144:SIDECAR ...
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import vram_model_bpts as vm  # noqa: E402

CBIN = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"


def main():
    out = open(sys.argv[1], "a")
    for spec in sys.argv[2:]:
        max_len, rope = spec.split(":", 1)
        env = {k: v for k, v in os.environ.items() if k not in ("VRAM_KILL_MB", "CARTHAGE_PREBUILD_GRAPHS")}
        env.update(CARTHAGE_ROPE_TABLE=rope, OMP_NUM_THREADS="10")
        port = str(18600 + os.getpid() % 100)
        p = subprocess.Popen(["setpriv", "--pdeathsig", "TERM", str(ROOT / "build/carthage-server"), "--model-dir",
                              str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct"), "--cbin", str(CBIN), "--bpts",
                              "--bpts-slots", "1", "--max-len", max_len, "--lo-cache-mb", "0", "--vram-cap-mib", "0",
                              "--insecure-local", "--port", port, "--model-id", "m"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        assert p.stdout is not None
        su = None
        for ln in p.stdout:
            if ln.startswith("carthage-server: startup {"):
                su = json.loads(ln.split(" ", 2)[2])
                break
        p.terminate()
        p.communicate(timeout=60)
        pred = vm.predict(str(CBIN), int(max_len), 1, 0.0, 0)["process_mib_exact"]
        r = {"max_len": int(max_len), "sidecar": Path(rope).name, "startup": su, "pred_process_mib": round(pred, 1)}
        out.write(json.dumps(r) + "\n")
        out.flush()
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
