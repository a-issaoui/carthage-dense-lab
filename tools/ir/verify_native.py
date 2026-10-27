"""Minimal carthage-verify (STEP4_PLAN 4c / C5): native greedy tokens vs HF transformers fp32, and multi-slot vs
single-slot identity. Usage: verify_native.py HF_DIR MODEL.cbin OUT.json"""
import json
import subprocess
import sys
from pathlib import Path

import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ["The capital of France is", "def fibonacci(n):\n    ", "Water boils at a temperature of",
           "In 1969, the first humans to walk on the Moon were"]
N = 32


def hf_greedy(src, ids):
    m = transformers.AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32).eval()
    out = []
    with torch.no_grad():
        for p in ids:
            g = m.generate(torch.tensor([p]), max_new_tokens=N, do_sample=False, num_beams=1)
            out.append(g[0, len(p):].tolist())
    return out


def native(cbin, ids):
    p = subprocess.Popen([str(ROOT / "build/carthage-native"), "session", cbin, "4", "512"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    stdin, stdout = p.stdin, p.stdout
    if stdin is None or stdout is None:  # PIPE always creates both
        raise SystemExit("carthage session has no pipes")
    if stdout.readline().strip() != "READY":  # not an assert: python -O would skip the read
        raise SystemExit("carthage session failed to start")
    single = []
    for x in ids:
        stdin.write(f"G {N} {' '.join(map(str, x))}\n")
        stdin.flush()
        single.append(json.loads(stdout.readline())["tok"])
    stdin.write(f"B {N} {len(ids)}\n" + "".join(" ".join(map(str, x)) + "\n" for x in ids))
    stdin.flush()
    tok = json.loads(stdout.readline())["tok"]  # step-major
    batch = [[tok[s * len(ids) + i] for s in range(N)] for i in range(len(ids))]
    stdin.close()
    p.wait()
    return single, batch


def main():
    src, cbin, out = sys.argv[1:4]
    tk = transformers.AutoTokenizer.from_pretrained(src)
    ids = [tk(p)["input_ids"] for p in PROMPTS]
    single, batch = native(cbin, ids)
    ref = hf_greedy(src, ids)

    def agree(a, b):
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n
    rows = [{"prompt": p, "agree_with_hf": agree(s, r), "slot_identical": s == b, "native": tk.decode(s),
             "hf": tk.decode(r)} for p, s, b, r in zip(PROMPTS, single, batch, ref, strict=True)]
    th_file = sys.argv[4] if len(sys.argv) > 4 else ROOT / "results/step4/ernie_verify_thresholds.json"
    th = json.loads(Path(th_file).read_text())["greedy_prefix_vs_hf_fp32"]
    res = {"rows": rows, "multi_slot_exact": all(r["slot_identical"] for r in rows),
           "greedy_prefix_pass": sum(r["agree_with_hf"] >= th["tokens"] for r in rows) >= th["min_prompts_identical"]}
    Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for r in rows:
        print(f"agree {r['agree_with_hf']:2d}/{N} slots_ok={r['slot_identical']} | {r['native'][:70]!r}")
    print("multi_slot_exact", res["multi_slot_exact"], "greedy_prefix_pass", res["greedy_prefix_pass"])
    sys.exit(0 if res["multi_slot_exact"] and res["greedy_prefix_pass"] else 1)  # a failed gate never exits 0


if __name__ == "__main__":
    main()
