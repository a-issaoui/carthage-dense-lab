"""X5 cap policy, step 3: the one capacity a cap above 3,400 MiB buys at a fixed numerics mode - the 7B's context at
LO 0, 1 slot. The planner (tools/serve_plan.py, reserve 16 + margin 8 + idle 4) admits 6,144 positions at 3,400, 8,192
at 3,500 and 10,240 at 3,600 MiB [calc]; this measures them. Per configuration MAX_LEN:LO (the engine in this process,
CARTHAGE_ROPE_TABLE = a sidecar of >= MAX_LEN rows, copy drafts off as in research/x5/long_ctx.py so the numbers compare
with its 6,144 run): device memory after load, the peak while serving (nvidia-smi every 0.1 s), and for each prompt
length (natural text, docs/ROADMAP.md, the same offset in every configuration) the prefill time, the K3 decode rate of
128 greedy tokens, and the tokens of K3 and K0 (the verification model alone) - exact means K3 == K0, and the same
prompt gives the same tokens in every configuration (max_len changes no numerics).
  CARTHAGE_ROPE_TABLE=... python3 tools/measuring_lock.py run -- python3 research/x5/long_ctx_cap.py OUT.jsonl \\
      8192:0:7900 10240:0:7900,9900
"""
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["CARTHAGE_COPY_DRAFT"] = "0"
from transformers import AutoTokenizer  # noqa: E402

TOK = AutoTokenizer.from_pretrained(str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct"))
TEXT = TOK((ROOT / "docs/ROADMAP.md").read_text(), add_special_tokens=False)["input_ids"]
N_NEW = 128


def used_mib():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                       text=True).stdout.split()
    return float(q[0]) if q else -1.0


def prompt(n):
    off = 997 % (len(TEXT) - n)  # one offset for every configuration
    return TEXT[off:off + n]


def gen(e, ids, K):
    toks = []
    t0 = time.perf_counter()
    _, st = e.stream(ids, N_NEW, K=K, on_token=lambda t: toks.append(t) or True)
    return toks, st["prefill_ms"] / 1e3, time.perf_counter() - t0 - st["prefill_ms"] / 1e3


def main():
    from runtime import native_bpts
    out = open(sys.argv[1], "a")
    for spec in sys.argv[2:]:
        max_len, lo, lengths = spec.split(":")
        max_len, lo = int(max_len), float(lo)
        before = used_mib()
        e = native_bpts.NativeBpts(str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"), max_len=max_len,
                                   lo_cache_mb=lo)
        after = used_mib()
        peak, stop = [after], []

        def sample(peak=peak, stop=stop):
            while not stop:
                peak.append(used_mib())
                time.sleep(0.1)
        t = threading.Thread(target=sample, daemon=True)
        t.start()
        try:
            for n in (int(x) for x in lengths.split(",")):
                ids = prompt(n)
                spec_t, pre_s, dec_s = gen(e, ids, 3)
                plain_t, _, _ = gen(e, ids, 0)
                r = {"max_len": max_len, "lo": lo, "prompt": n, "before_load_mib": before, "after_load_mib": after,
                     "peak_mib": max(peak), "prefill_s": round(pre_s, 3), "prefill_tok_s": round(n / pre_s, 1),
                     "decode_tok_s": round((len(spec_t) - 1) / dec_s, 2), "tokens": len(spec_t),
                     "k3_equals_k0": spec_t == plain_t,
                     "tokens_sha": hashlib.sha256(json.dumps(spec_t).encode()).hexdigest()[:16]}
                out.write(json.dumps(r) + "\n")
                out.flush()
                print(json.dumps(r), flush=True)
        finally:
            stop.append(1)
            t.join()
            e.close()


if __name__ == "__main__":
    main()
