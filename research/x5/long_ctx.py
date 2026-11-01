"""X5 long-context step 0 on the 7B: for each (max_len, low-plane cache) configuration that fits the 3,400 MiB cap,
the device memory after load, and for prompts of growing length (natural text: docs/ROADMAP.md tokenized with the
Qwen2.5 tokenizer, a different offset per length) the prefill time and the greedy decode rate of 128 tokens (copy
drafts off, CARTHAGE_COPY_DRAFT=0, so the curve shows the context's cost, not the text's repetitiveness).
llama.cpp (tuned 7B: fa on, -ngl 20, 6 threads; -ngl lowered if the context does not fit) on the same prompts:
prompt and decode rates from its own timings.
  python3 tools/measuring_lock.py run -- python3 research/x5/long_ctx.py OUT.jsonl
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench/baselines"))
from transformers import AutoTokenizer  # noqa: E402

TOK = AutoTokenizer.from_pretrained(str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct"))
TEXT = TOK((ROOT / "docs/ROADMAP.md").read_text(), add_special_tokens=False)["input_ids"]
N_NEW = 128


def prompt(n, i):
    off = (i * 997) % max(1, len(TEXT) - n)
    return TEXT[off:off + n]


def used_mib():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                       text=True).stdout.split()
    return float(q[0]) if q else -1.0


def carthage(max_len, lo, lengths, out):
    os.environ["CARTHAGE_COPY_DRAFT"] = "0"
    from runtime import native_bpts
    e = native_bpts.NativeBpts(str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"), max_len=max_len, lo_cache_mb=lo)
    try:
        e.stream(prompt(64, 0), 8, K=3)
        mem = used_mib()
        for i, n in enumerate(lengths):
            if n + N_NEW > max_len:
                continue
            toks = []
            t0 = time.perf_counter()
            _, st = e.stream(prompt(n, i + 1), N_NEW, K=3, on_token=lambda t, o=toks: o.append(t) or True)
            dt = time.perf_counter() - t0 - st["prefill_ms"] / 1e3
            r = {"engine": f"carthage_len{max_len}_lo{lo}", "prompt": n, "mem_mib": mem,
                 "prefill_s": round(st["prefill_ms"] / 1e3, 3), "prefill_tok_s": round(n / (st["prefill_ms"] / 1e3), 1),
                 "decode_tok_s": round((len(toks) - 1) / dt, 2), "tokens": len(toks)}
            out.write(json.dumps(r) + "\n")
            out.flush()
            print(json.dumps(r), flush=True)
    finally:
        e.close()


def llama(ctx, ngl, lengths, out):
    from adapter_llamacpp import Adapter
    from engines import LLAMA_NEW
    g7 = "/models/carthage-archive/gguf/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
    a = Adapter(g7, {"bin": LLAMA_NEW, "gguf": g7, "fa": "on", "ngl": ngl, "threads": 6, "ctx_per_slot": ctx})
    try:
        a.gen(prompt(64, 0), 8)
        mem = used_mib()
        for i, n in enumerate(lengths):
            if n + N_NEW > ctx:
                continue
            a.gen(prompt(n, i + 1), N_NEW)
            tm = a.last_timings[0] or {}
            r = {"engine": f"llama_ctx{ctx}_ngl{ngl}", "prompt": n, "mem_mib": mem,
                 "prefill_s": round(tm.get("prompt_ms", 0) / 1e3, 3), "prefill_tok_s": round(tm.get("prompt_per_second", 0), 1),
                 "decode_tok_s": round(tm.get("predicted_per_second", 0), 2), "tokens": tm.get("predicted_n")}
            out.write(json.dumps(r) + "\n")
            out.flush()
            print(json.dumps(r), flush=True)
    finally:
        a.close()


if __name__ == "__main__":
    lengths = [int(x) for x in os.environ.get("LONG_LENGTHS", "512,1024,1900,3000,3900,5900").split(",")]
    with open(sys.argv[1], "w") as f:
        for spec in sys.argv[2:]:
            kind, a1, a2 = spec.split(":")
            if kind == "carthage":
                carthage(int(a1), int(a2), lengths, f)
            else:
                try:
                    llama(int(a1), int(a2), lengths, f)
                except SystemExit as e:  # e.g. the context does not fit at this -ngl: recorded, the run goes on
                    f.write(json.dumps({"engine": f"llama_ctx{a1}_ngl{a2}", "failed": str(e)}) + "\n")
                    print("llama failed", spec, e, flush=True)
