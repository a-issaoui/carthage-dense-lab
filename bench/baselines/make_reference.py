"""fp32 reference (protocol section 2): canonical token ids, per-position NLL / argmax, reference perplexity.

Copied 2026-10-26 from the historical tree's bench/phase3/make_reference.py (/home/anarchy/Dev/gpu @ deea3db), with the
dense-model path only. The Phase 3 manifest of qwen3-0.6b is copied verbatim into reports/baselines/reference/; this
tool can rebuild it, check that the local checkpoint reproduces it, and add the LONG passages.

CPU only (CUDA_VISIBLE_DEVICES is cleared); never run during a timing run.
  python3 bench/baselines/make_reference.py build CELL     rebuild the manifest from scratch
  python3 bench/baselines/make_reference.py verify CELL    recompute and compare with the stored manifest
  python3 bench/baselines/make_reference.py long CELL      add the LONG passages (common.LONG) to the manifest
  python3 bench/baselines/make_reference.py --gen-check CELL JSON   reference NLL of engine continuations (smoke gate)
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json
import math
import sys
import time

import numpy as np
import torch
import transformers

from common import (CHUNK, FIRST, LONG, MODELS, N_CHUNKS, REF, SMOKE, W1, W2, bos_of, chunks, file_sha, ids_sha, text_of,
                    stream, tokenizer, window)


def load(cell):
    path, dt = MODELS[cell]
    m = transformers.AutoModelForCausalLM.from_pretrained(path, torch_dtype=getattr(torch, dt), attn_implementation="eager")
    return m.eval()


@torch.inference_mode()
def score(model, x):
    """-log p(x[p] | x[:p]) and argmax of logits[p-1], for p = 1..len(x)-1."""
    lg = model(torch.tensor([x]), use_cache=False).logits[0].float()
    lsm = torch.log_softmax(lg, -1)
    t = torch.tensor(x[1:])
    nll = -lsm[:-1].gather(1, t[:, None])[:, 0]
    return nll.numpy().astype(np.float64), lg[:-1].argmax(-1).numpy()


@torch.inference_mode()
def greedy(model, x, n):
    out = model.generate(torch.tensor([x]), attention_mask=torch.ones(1, len(x), dtype=torch.long),
                         max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0)
    return out[0, len(x):].tolist()


@torch.inference_mode()
def cont_nll(model, x, cont):
    """Mean reference NLL of a continuation of x (amendment A3: GEN-only correctness)."""
    nll, _ = score(model, list(x) + list(cont))
    return float(nll[len(x) - 1:].mean())


def gen_check(cell, conts):
    man = json.loads((REF / cell / "manifest.json").read_text())
    model = load(cell)
    print(json.dumps([cont_nll(model, man["smoke"], c) for c in conts]))


def setup():
    torch.set_num_threads(12)
    torch.use_deterministic_algorithms(True)


def build(cell):
    setup()
    out = REF / cell
    out.mkdir(parents=True, exist_ok=True)
    tok = tokenizer(cell)
    ids = stream(tok, cell)
    bos = bos_of(tok)
    ch = chunks(ids, bos)
    smoke = window(ids, *SMOKE, bos)
    w1 = [window(ids, s, n, bos) for s, n in W1]
    w2 = [window(ids, s, n, bos) for s, n in W2]
    t0 = time.time()
    model = load(cell)
    nll_ch = np.zeros((N_CHUNKS, CHUNK - 1 - FIRST))
    for c, x in enumerate(ch):
        nll, _ = score(model, x)
        nll_ch[c] = nll[FIRST:]          # predictions of positions FIRST+1 .. CHUNK-1 (255 per chunk)
        print(f"{cell} chunk {c} running ppl {math.exp(nll_ch[:c + 1].mean()):.4f}", flush=True)
    s_nll, s_am = score(model, smoke)
    s_greedy = greedy(model, smoke, 32)
    g_nll = cont_nll(model, smoke, s_greedy)
    ppl = math.exp(nll_ch.mean())
    scored = [x[p] for x in ch for p in range(FIRST + 1, CHUNK)]
    np.savez_compressed(out / "reference.npz", nll_chunks=nll_ch, smoke_nll=s_nll, smoke_argmax=s_am)
    src = MODELS[cell][0]
    files = {f: file_sha(os.path.join(src, f)) for f in sorted(os.listdir(src))
             if f.endswith((".json", ".safetensors", ".txt", ".model", ".jinja"))}
    man = {
        "cell": cell, "source": src, "source_files_sha256": files, "dtype": MODELS[cell][1],
        "env": {"transformers": transformers.__version__, "torch": torch.__version__, "threads": 12,
                "deterministic": True, "device": "cpu"},
        "wikitext_sha256": text_of(cell)[1], "stream_len": len(ids), "stream_sha256": ids_sha(ids), "bos": bos,
        "ppl": ppl, "scored_tokens": len(scored), "scored_ids_sha256": ids_sha(scored),
        "chunks": ch, "smoke": smoke, "smoke_greedy8": s_greedy[:8], "smoke_greedy32": s_greedy,
        "smoke_greedy32_ref_nll": g_nll, "smoke_argmax": s_am.tolist(),
        "smoke_mean_nll": float(s_nll.mean()), "w1": w1, "w2": w2,
        "npz_sha256": file_sha(out / "reference.npz"), "seconds": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(man))
    print(f"{cell}: reference ppl {ppl:.4f} over {len(scored)} tokens; {man['seconds']} s", flush=True)


def verify(cell):
    """The stored manifest must be reproduced by this checkout: same files, same token ids, same NLLs (to fp32 noise)."""
    setup()
    man = json.loads((REF / cell / "manifest.json").read_text())
    src = MODELS[cell][0]
    bad = [f for f, s in man["source_files_sha256"].items() if file_sha(os.path.join(src, f)) != s]
    if bad:
        raise SystemExit(f"checkpoint files differ from the reference's: {bad}")
    tok = tokenizer(cell)
    ids = stream(tok, cell)
    if ids_sha(ids) != man["stream_sha256"]:
        raise SystemExit("token stream differs from the reference's (tokenizer version?)")
    bos = bos_of(tok)
    if (chunks(ids, bos) != man["chunks"] or [window(ids, s, n, bos) for s, n in W1] != man["w1"]
            or window(ids, *SMOKE, bos) != man["smoke"] or [window(ids, s, n, bos) for s, n in W2] != man["w2"]
            or any(x != window(ids, *LONG[int(n)], bos) for n, x in man.get("long", {}).items())):  # every stored one
        raise SystemExit("chunks / passages differ")
    stored = np.load(REF / cell / "reference.npz")
    model = load(cell)
    nll_ch = np.stack([score(model, x)[0][FIRST:] for x in man["chunks"]])
    d = float(np.abs(nll_ch - stored["nll_chunks"]).max())
    s_nll, s_am = score(model, man["smoke"])
    d_smoke = float(np.abs(s_nll - stored["smoke_nll"]).max())
    ppl = math.exp(nll_ch.mean())
    print(f"{cell}: stored ppl {man['ppl']:.6f}, recomputed {ppl:.6f}, max |dNLL| {d:.2e} (smoke {d_smoke:.2e}); "
          f"files, stream, chunks and passages identical")
    # the same fp32 CPU computation reproduces within float reduction-order noise (measured 6.7e-5); 1e-3 is a failure
    if d > VERIFY_TOL or d_smoke > VERIFY_TOL or abs(ppl / man["ppl"] - 1) > VERIFY_TOL or list(s_am) != man["smoke_argmax"]:
        raise SystemExit(f"reference NOT reproduced (tolerance {VERIFY_TOL:g} on NLL and relative ppl, exact smoke argmax)")


VERIFY_TOL = 1e-3


def add_long(cell):
    man = json.loads((REF / cell / "manifest.json").read_text())
    tok = tokenizer(cell)
    ids = stream(tok, cell)
    if ids_sha(ids) != man["stream_sha256"]:
        raise SystemExit("token stream differs from the reference's")
    bos = bos_of(tok)
    man["long"] = {str(n): window(ids, s, n, bos) for n, (s, _) in LONG.items()}
    (REF / cell / "manifest.json").write_text(json.dumps(man))
    print(f"{cell}: LONG passages {sorted(LONG)} added")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "--gen-check":
        gen_check(sys.argv[2], json.loads(sys.argv[3]))
    elif cmd in ("build", "verify", "long"):
        {"build": build, "verify": verify, "long": add_long}[cmd](sys.argv[2])
    else:
        raise SystemExit(__doc__)
