"""Per-linear input second moments E[x_k^2] of KAT-Coder-V2.5-Dev on general text (wikitext-2 train + Carthage's own
source), through the fp32 FloatOracle over the bf16 checkpoint, layer-outer. CPU only. Never the E2E-2 tasks.

    CUDA_VISIBLE_DEVICES= nice -n 19 python3 -I calib.py OUT.pt [--seqs 8 --len 2048 --threads 8]

OUT.pt: {"stats": {key: {"sum": float64 [K], "n": int}}, "meta": {...}}; keys are the checkpoint's weight names
(model.layers.L.<...>.weight) of the linear whose input it is; gate_proj carries the input shared with up_proj.
Each sequence is split into halves A (even 256-token blocks) and B (odd blocks) by position so the error estimate can
be scored on data the quantiser was not weighted by: sums are kept per half ("sum_a", "sum_b", "n_a", "n_b").

--gram DIR also writes the full input second moment X^T X (float32 [K, K], all rows) of every dense linear, for GPTQ
(N5 G742): DIR/layer_<L>.pt and DIR/head.pt, {"gram": {key: [K, K]}, "n": {key: rows}}. Linears that share an input
are stored once, under kat_gptq.GRAM_ALIAS's name; routed experts are not stored.
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[6]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from kat_gptq import gram_key  # noqa: E402
from runtime.engine import FloatOracle, rms_norm_ref  # noqa: E402

MODEL = "/models/carthage-archive/models/KAT-Coder-V2.5-Dev"
TEXTS = (ROOT / "data/wikitext2-train.raw", ROOT / "data/carthage-source-eval.raw")
BLOCK = 256


def sequences(n_seqs: int, length: int) -> list:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(MODEL + "/tokenizer.json")
    out = []
    per = n_seqs // len(TEXTS)
    for path in TEXTS:
        text = path.read_text(encoding="utf-8")
        for j in range(per):  # evenly spaced windows of the text
            a = len(text) * j // per
            ids = tok.encode(text[a:a + length * 8], add_special_tokens=False).ids[:length]
            assert len(ids) == length, (path, j, len(ids))
            out.append({"src": path.name, "char": a, "ids": ids})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seqs", type=int, default=8)
    ap.add_argument("--len", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--layers", type=int, default=0, help="first N layers only (dry run)")
    ap.add_argument("--gram", default="", help="directory for the dense linears' X^T X (GPTQ)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    seqs = sequences(a.seqs, a.len)
    eng = FloatOracle(MODEL, dtype=torch.float32, device="cpu", ram_budget_mb=1, max_len=a.len)
    L = a.layers or eng.cfg.layers
    half = torch.zeros(a.len, dtype=torch.bool)
    for b in range(0, a.len, BLOCK):
        half[b:b + BLOCK] = (b // BLOCK) % 2 == 1  # True: half B
    stats: dict = {}
    grams: dict = {}             # this layer's {key: float64 [K, K]} and rows, written and dropped per layer
    gram_n: dict = {}
    if a.gram:
        Path(a.gram).mkdir(parents=True, exist_ok=True)

    def add_gram(name: str, x: torch.Tensor) -> None:
        if not a.gram or ".mlp.experts." in name or gram_key(name) != name:
            return
        xd = x.double()
        grams[name] = grams.get(name, 0) + xd.t() @ xd
        gram_n[name] = gram_n.get(name, 0) + x.shape[0]

    def save_grams(fname: str) -> None:
        if a.gram:
            torch.save({"gram": {k: v.float() for k, v in grams.items()}, "n": dict(gram_n)}, Path(a.gram) / fname)
            grams.clear()
            gram_n.clear()
    pending: dict = {}           # data_ptr of a weight handed out by _t -> its name
    cur_half: list = [None]      # the current segment's half mask (rows of x)
    t_orig = eng._t

    def _t(li: int, name: str, gain: bool = False) -> torch.Tensor:
        w = t_orig(li, name, gain)
        if name.endswith(("proj.weight", "in_proj_qkv.weight", "in_proj_z.weight")) or name == "lm_head.weight":
            full = name if li < 0 else f"model.layers.{li}.{name}"
            pending[w.data_ptr()] = full
        else:
            pending.pop(w.data_ptr(), None)
        return w
    eng._t = _t  # type: ignore[method-assign]

    mm = torch.Tensor.__matmul__

    def matmul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        name = pending.pop(w.data_ptr(), None) if w.dim() == 2 else None
        if name is not None and x.dim() == 2 and x.shape[1] == w.shape[0]:
            key = name.replace("up_proj", "gate_proj")
            add_gram(name, x)
            if not name.endswith("up_proj.weight"):  # gate and up share the input: counted once
                s = stats.setdefault(key, {"sum_a": torch.zeros(x.shape[1], dtype=torch.float64),
                                           "sum_b": torch.zeros(x.shape[1], dtype=torch.float64), "n_a": 0, "n_b": 0})
                hb = cur_half[0]
                if hb is not None and hb.shape[0] == x.shape[0]:
                    xa, xb = x[~hb], x[hb]
                else:  # expert rows: the routed subset; the caller sets the mask of those rows
                    xa, xb = x, x[:0]
                s["sum_a"] += xa.double().pow(2).sum(0)
                s["sum_b"] += xb.double().pow(2).sum(0)
                s["n_a"] += xa.shape[0]
                s["n_b"] += xb.shape[0]
        return mm(x, w)
    torch.Tensor.__matmul__ = matmul  # type: ignore[method-assign]

    # experts get h[rows]: wrap _mlp so the half mask follows the routed rows
    mlp_orig = eng._mlp
    rows_half: list = [None]

    def _mlp(li: int, p: str, h: torch.Tensor) -> torch.Tensor:
        saved = cur_half[0]
        if p.startswith("mlp.experts.") and rows_half[0] is not None:
            cur_half[0] = rows_half[0]
        try:
            return mlp_orig(li, p, h)
        finally:
            cur_half[0] = saved
    eng._mlp = _mlp  # type: ignore[method-assign]

    # index_add_ path: capture the routed rows per expert through torch.nonzero is awkward; instead recompute the
    # expert rows' half from the routing the layer records (_capture_layer) - simpler: patch Tensor.nonzero use.
    nz_orig = torch.Tensor.nonzero

    def nonzero(t: torch.Tensor, *args, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
        r = nz_orig(t, *args, **kw)
        if kw.get("as_tuple") and cur_half[0] is not None and t.dim() == 2 and t.shape[0] == cur_half[0].shape[0]:
            rows_half[0] = cur_half[0][r[0]]
        return r
    torch.Tensor.nonzero = nonzero  # type: ignore[method-assign]

    t0 = time.time()
    log = []
    with torch.no_grad():
        xs = [eng.ckpt.get("model.embed_tokens.weight", rows=s["ids"]).float() for s in seqs]
        for li in range(L):
            t1 = time.time()
            for i, x in enumerate(xs):
                cur_half[0] = half[:x.shape[0]]
                xs[i] = eng.layer(li, x, 0)
                rows_half[0] = None
            cur_half[0] = None
            save_grams(f"layer_{li}.pt")
            eng._kept.pop(li, None)
            eng.kept_bytes = 0
            rec = {"layer": li, "s": round(time.time() - t1, 1),
                   "rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}
            log.append(rec)
            print(json.dumps(rec), flush=True)
        if L == eng.cfg.layers:  # the head's input: the final norm of the stream
            g = t_orig(-1, "model.norm.weight", True)
            for x in xs:
                h = rms_norm_ref(x, g, eng.cfg.eps)
                s = stats.setdefault("lm_head.weight", {"sum_a": torch.zeros(h.shape[1], dtype=torch.float64),
                                                       "sum_b": torch.zeros(h.shape[1], dtype=torch.float64), "n_a": 0, "n_b": 0})
                add_gram("lm_head.weight", h)
                hb = half[:h.shape[0]]
                s["sum_a"] += h[~hb].double().pow(2).sum(0)
                s["sum_b"] += h[hb].double().pow(2).sum(0)
                s["n_a"] += int((~hb).sum())
                s["n_b"] += int(hb.sum())
    if L == eng.cfg.layers:
        save_grams("head.pt")
    meta = {"model": MODEL, "texts": [str(p.relative_to(ROOT)) for p in TEXTS], "seqs": [{k: v for k, v in s.items() if k != "ids"} for s in seqs],
            "len": a.len, "layers": L, "seconds": round(time.time() - t0, 1), "log": log, "block": BLOCK,
            "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}
    torch.save({"stats": stats, "meta": meta}, a.out)
    print(json.dumps({k: v for k, v in meta.items() if k != "log"}))


if __name__ == "__main__":
    main()
