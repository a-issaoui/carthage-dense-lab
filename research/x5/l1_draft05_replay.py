"""X5 L1-D05 step 0 (research/x5/PLAN.md): would Qwen2.5-0.5B-Instruct be a good exact draft for the 7B? CPU only.
Teacher-forced along the 7B's own greedy tokens (W1 passages, the quiet depth-0 runs pipe2_d0_*: 128 tokens each), the
0.5B's argmax at every generated position is compared with the 7B's token. Under greedy speculation an accepted
draft equals the target's token, so the chain from any position runs exactly as the teacher-forced agreement says:
tokens per pass for K drafts = 1 + the number of consecutive agreements from the pass's first position (<= K).
  CUDA_VISIBLE_DEVICES= python3 research/x5/l1_draft05_replay.py
"""
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/w1"
man = json.loads((ROOT / "reports/baselines/reference/qwen2.5-7b/manifest.json").read_text())
outs = {}
for line in open(RUNS / "pipe2_d0_b2" / "driver.jsonl"):
    r = json.loads(line)
    if "decode" in r and r["run"] == 0:
        outs[r["passage"]] = r["tok"]
torch.set_num_threads(10)
m = AutoModelForCausalLM.from_pretrained("/models/carthage-archive/models/Qwen2.5-0.5B-Instruct", dtype=torch.float32).eval()
agree, conf = [], []  # conf: the draft's own top-1 probability at each position (for the tau gate)
for p, prompt in enumerate(man["w1"]):
    out = outs[p]
    ids = torch.tensor([prompt + out])
    with torch.no_grad():
        lg = m(ids).logits[0]
    sl = lg[len(prompt) - 1: len(prompt) - 1 + len(out)]
    pred = sl.argmax(-1).tolist()  # predicts out[0], out[1], ...
    conf.append(torch.softmax(sl.double(), -1).max(-1).values.tolist())
    agree.append([int(a == b) for a, b in zip(pred, out, strict=True)])
    print(f"passage {p}: {len(out)} tokens, per-position agreement {sum(agree[-1]) / len(out):.3f}", flush=True)
res = {"agreement": sum(map(sum, agree)) / sum(map(len, agree))}
# conditional acceptance by draft position j (1-based) in K3 passes: P(draft j accepted | drafts 1..j-1 accepted)
reach, acc = [0] * 4, [0] * 4
for a in agree:
    i = 0
    while i < len(a):
        k = 0
        while k < 3 and i + k < len(a):
            reach[k + 1] += 1
            if not a[i + k]:
                break
            acc[k + 1] += 1
            k += 1
        i += k + 1
res["K3_conditional_acceptance"] = {f"pos{j}": round(acc[j] / reach[j], 3) for j in (1, 2, 3) if reach[j]}
# pass-boundary check (K3, no gate): first-draft outcome binned by how the previous pass ended (counts and rates)
bins = {"after_rejection": [0, 0], "after_full_accept": [0, 0], "first_pass": [0, 0]}
for a in agree:
    i, prev = 0, "first_pass"
    while i < len(a):
        bins[prev][1] += 1
        bins[prev][0] += a[i]
        k = 0
        while k < 3 and i + k < len(a) and a[i + k]:
            k += 1
        prev = "after_full_accept" if k == 3 else "after_rejection"
        i += k + 1
res["K3_pos1_by_boundary"] = {b: {"accepted": x, "passes": n, "rate": round(x / n, 3) if n else None} for b, (x, n) in bins.items()}
res["note"] = ("greedy target + greedy draft: teacher-forced replay is exact for accepted lengths, the tau gate included "
               "(drafts up to the first mismatch see the true prefix); the W4 draft is not modelled")
# the engine's gate (native/engine_bpts.cu draft_gated): append the draft, stop if its probability < tau; K3
for tau in (0.0, 0.2, 0.4, 0.6):
    passes = tokens = rows = 0
    for a, c in zip(agree, conf, strict=True):
        i = 0
        while i < len(a):
            k = drafted = 0
            while drafted < 3 and i + drafted < len(a):
                drafted += 1
                if c[i + drafted - 1] < tau:
                    break
            while k < drafted and a[i + k]:
                k += 1
            passes += 1
            tokens += k + 1
            rows += drafted + 1
            i += k + 1
    res[f"K3_tau{tau}"] = {"tokens_per_pass": round(tokens / passes, 3), "verify_rows_per_pass": round(rows / passes, 2)}
for K in range(1, 8):
    passes = tokens = 0
    for a in agree:
        i = 0
        while i < len(a):
            k = 0
            while k < K and i + k < len(a) and a[i + k]:
                k += 1
            passes += 1
            tokens += k + 1
            i += k + 1
    res[f"K{K}"] = round(tokens / passes, 3)
print(json.dumps(res))
(ROOT / "research/x5/results/l1_draft05_replay.json").write_text(json.dumps(res, indent=1) + "\n")
