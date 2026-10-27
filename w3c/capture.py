#!/usr/bin/env python3
"""Captures the input of one projection of the BF16 reference model (BF16 weights, fp32 compute) on the corpus.

Calibration documents (split "calib") -> only sufficient statistics are kept:
    ex2[K]   = E[x_j^2]                       (spec channel score)
    H[K, K]  = E[x x^T]  (fp64 accumulation)  (exact expected-output-error objective, covariance included)
Evaluation documents (split "eval") and WikiText-2 test -> the raw fp32 input rows are stored, per domain.

Sequences are 512 tokens of concatenated documents (EOS between documents) from ONE split only, so no evaluation
document ever shares a sequence with a calibration document. The forward pass stops right after the hooked layer.

    python3 w3c/capture.py --layer 14 --proj down
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
from data import wikitext_articles  # noqa: E402

DOMAINS = ("prose", "code", "math", "multi")
PROJ = {"down": "mlp.down_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj", "q": "self_attn.q_proj",
        "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj"}


class _Stop(Exception):
    pass


def sequences(tok, docs, n_seq, seq_len, seed):
    """Shuffles documents (fixed seed), concatenates with EOS, cuts into n_seq full sequences of seq_len tokens."""
    docs = list(docs)
    random.Random(seed).shuffle(docs)
    eos = tok.eos_token_id
    out, buf = [], []
    for text in docs:
        buf.extend(tok(text, add_special_tokens=False)["input_ids"] + [eos])
        while len(buf) >= seq_len and len(out) < n_seq:
            out.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(out) >= n_seq:
            break
    if len(out) < n_seq:
        print(f"  WARNING: only {len(out)} of {n_seq} sequences available")
    return torch.tensor(out, dtype=torch.long)


def load_docs(domain, split):
    with open(os.path.join(paths.CORPUS, f"{domain}.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == split:
                yield r["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--proj", default="down", choices=list(PROJ))
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--calib-seqs", type=int, default=512, help="total, split evenly over the 4 domains")
    ap.add_argument("--eval-seqs", type=int, default=16, help="per domain, plus the same number of WikiText-2 test")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(paths.BF16_MODEL)
    model = AutoModelForCausalLM.from_pretrained(paths.BF16_MODEL, torch_dtype=torch.bfloat16)
    model.model.layers = model.model.layers[: a.layer + 1]  # nothing after the hooked layer is needed
    # BF16 weights, fp32 compute = the quality reference
    model = model.float().cuda().eval()  # pyright: ignore[reportCallIssue] - transformers types its decorated cuda()/to() as unbound
    mod = model.model.layers[a.layer].get_submodule(PROJ[a.proj])
    K = mod.in_features

    state = {"mode": None}
    acc = {"ex2": torch.zeros(K, dtype=torch.float64, device="cuda"),
           "H": torch.zeros(K, K, dtype=torch.float64, device="cuda"), "n": 0}
    rows = []

    def hook(_m, inp):
        x = inp[0].reshape(-1, K).float()
        if state["mode"] == "calib":
            acc["ex2"] += x.double().square().sum(0)
            acc["H"] += (x.t() @ x).double()
            acc["n"] += x.shape[0]
        else:
            rows.append(x.cpu())
        raise _Stop

    h = mod.register_forward_pre_hook(hook)

    def run(ids, mode):
        state["mode"] = mode
        with torch.no_grad():
            for s in ids:
                try:
                    model(s[None].cuda(), use_cache=False)
                except _Stop:
                    pass

    tag = f"L{a.layer}_{a.proj}"
    out = paths.out_dir(os.path.join(paths.ACTS, tag))
    t0 = time.time()
    per = a.calib_seqs // len(DOMAINS)
    calib_manifest = {}
    for d in DOMAINS:
        ids = sequences(tok, load_docs(d, "calib"), per, a.seq_len, a.seed)
        run(ids, "calib")
        calib_manifest[d] = int(ids.shape[0])
        print(f"[{time.time() - t0:5.0f}s] calib {d}: {ids.shape[0]} x {a.seq_len}")

    evals = {d: load_docs(d, "eval") for d in DOMAINS}
    evals["wt2test"] = (t for _, t in wikitext_articles(paths.WT2_TEST))
    eval_manifest = {}
    for d, docs in evals.items():
        rows.clear()
        ids = sequences(tok, docs, a.eval_seqs, a.seq_len, a.seed + 1)
        run(ids, "eval")
        X = torch.cat(rows)
        torch.save(X, os.path.join(out, f"eval_{d}.pt"))
        eval_manifest[d] = int(ids.shape[0])
        print(f"[{time.time() - t0:5.0f}s] eval {d}: X {tuple(X.shape)}")
    h.remove()

    n = acc["n"]
    torch.save({"ex2": (acc["ex2"] / n).cpu(), "H": (acc["H"] / n).cpu(), "n_tokens": n},
               os.path.join(out, "calib_stats.pt"))
    torch.save(mod.weight.detach().cpu().bfloat16(), os.path.join(out, "W_bf16.pt"))
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump({"layer": a.layer, "proj": PROJ[a.proj], "K": K, "N": mod.out_features, "seq_len": a.seq_len,
                   "calib_seqs": calib_manifest, "calib_tokens": n, "eval_seqs": eval_manifest, "seed": a.seed,
                   "model": paths.BF16_MODEL, "reference": "BF16 weights, fp32 compute"}, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s, calib tokens {n}, outputs in {out}")


if __name__ == "__main__":
    main()
