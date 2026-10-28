#!/usr/bin/env python3
"""Q1 error budget: perplexity of a .cbin's OWN weights in a PyTorch emulation of the engine, with any tensor type
put back to the fp16 source weights, so the artifact's loss can be attributed (ROADMAP Q1). Self-contained:
tools/recipe_sim.py imports gpu:bench/phase3/common.py, which this tree does not have.

Emulated as the engine computes (native/engine_forward.cu): every decoder linear = 64-block Hadamard rotation of its
input when the file says `hadamard`, per-token per-64 int8 activation quantisation (amax / 127, round to nearest),
then the weight DEQUANTISED from the .cbin (runtime.qlinear.dequantize_weight: the engine's own W4 / W5 / W6 / W8 layouts);
the embedding lookup reads the .cbin's W8 embedding; the LM head reads the .cbin's head on the final norm's int8-
quantised (unrotated) output. Attention, norms, RoPE and the residual stream run in fp32 (the engine stores fp16;
`validate` measures what that leaves). `--fp TYPES` restores TYPES to the HF weights (still with activation
quantisation in the rotated basis): q k v o gate up down head embed, or `aq` = no activation quantisation.

  python3 tools/cbin_sim.py items MODEL.cbin OUT.items          # 256 windows: 256-token context | 256 scored
  python3 tools/cbin_sim.py ppl MODEL.cbin ITEMS [--fp q,k] [--layers 0,3]   # JSON line on stdout
  python3 tools/measuring_lock.py run -- python3 tools/cbin_sim.py validate MODEL.cbin ITEMS   # sim vs native llscore
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.qlinear import dequantize_weight, hadamard_rotate  # noqa: E402

HF = ROOT / "models/hf/Qwen3-0.6B"
WINDOWS = ROOT / "reports/quality/longctx/items_wt2.txt"
PROJ = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
        "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
TYPES = (*PROJ, "head", "embed", "aq")
DT = {"i32": np.int32, "f16": np.float16, "f32": np.float32, "u8": np.uint8, "i8": np.int8}


class Cbin:
    def __init__(self, path):
        with open(path, "rb") as f:
            if f.read(8) != b"CBIN0001":
                raise SystemExit(f"{path}: not a .cbin")
            n = struct.unpack("<Q", f.read(8))[0]
            self.h = json.loads(f.read(n))
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.base = (16 + n + 255) // 256 * 256

    def tensor(self, name):
        t = self.h["tensors"][name]
        a = self.mm[self.base + t["offset"]:self.base + t["offset"] + t["nbytes"]].view(DT[t["dtype"]])
        return torch.from_numpy(np.array(a.reshape(t["shape"])))

    def weight(self, name):
        """[N, K] fp32 effective weight of linear `name` (the engine's layout, rotated basis if the file is)."""
        L = self.h["linears"][name]
        off = self.tensor(f"{name}.offsets") if L["has_offsets"] else None
        hi = self.tensor(f"{name}.qhigh") if L["bits"] in (5, 6) else None
        w = dequantize_weight(self.tensor(f"{name}.qweight"), self.tensor(f"{name}.scales"), off, L["bits"], L["group"], hi)
        if w.shape != (L["k"], L["n"]):
            raise SystemExit(f"{name}: dequantised {tuple(w.shape)}, header says K {L['k']} N {L['n']}")
        return w.t().contiguous()


def act_q(x):
    """Per-token per-64 int8 symmetric round-to-nearest on fp16 input (the engine's quantiser)."""
    x = x.half().float()
    shp = x.shape
    xg = x.reshape(*shp[:-1], shp[-1] // 64, 64)
    amax = xg.abs().amax(-1, keepdim=True)
    s = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    return (torch.clamp(torch.round(xg / s), -127, 127) * s).reshape(shp)


class SimLinear(nn.Module):
    w: torch.Tensor  # registered buffer

    def __init__(self, w, rotate, aq):
        super().__init__()
        self.register_buffer("w", w.half())  # fp16 storage: the 0.6B model fits beside fp32 activations
        self.rotate, self.aq = rotate, aq

    def forward(self, x):
        dt, x = x.dtype, x.float()
        if self.rotate:
            x = hadamard_rotate(x)
        if self.aq:
            x = act_q(x)
        return (x @ self.w.float().t()).to(dt)


def build(cb, fp=(), layers=None, device="cuda"):
    """HF model with the .cbin's linears; types in `fp` keep the HF weight (in `layers` only, if given)."""
    from transformers import AutoModelForCausalLM
    cfg = cb.h["config"]
    if cfg["model_type"] != "qwen3" or not cfg["tie_embeddings"]:
        raise SystemExit("cbin_sim emulates the tied Qwen3 dense models only")
    rot, aq = bool(cfg.get("hadamard")), "aq" not in fp
    model = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.float32).eval()
    hc = model.config
    want = {"hidden": hc.hidden_size, "heads": hc.num_attention_heads, "kv_heads": hc.num_key_value_heads,
            "head_dim": hc.head_dim, "intermediate": hc.intermediate_size, "layers": hc.num_hidden_layers,
            "vocab": hc.vocab_size, "eps": hc.rms_norm_eps, "rope_theta": hc.rope_theta}
    diff = {k: (cfg.get(k), v) for k, v in want.items() if cfg.get(k) != v}
    if diff:  # the norms, RoPE and attention come from the HF checkpoint: it must be the .cbin's source model
        raise SystemExit(f"{HF.name} does not match the .cbin (cbin, hf): {diff}")
    if layers is not None and not layers <= set(range(len(model.model.layers))):
        raise SystemExit(f"--layers outside 0..{len(model.model.layers) - 1}: {sorted(layers)}")
    hit = lambda t, i=None: t in fp and (layers is None or i is None or i in layers)  # noqa: E731
    for i, layer in enumerate(model.model.layers):
        for proj, path in PROJ.items():
            parent = layer
            for p in path.split(".")[:-1]:
                parent = getattr(parent, p)
            lin = getattr(parent, path.split(".")[-1])
            if lin.bias is not None:
                raise SystemExit("biases are not emulated")
            W = lin.weight.data.float()
            w = (hadamard_rotate(W) if rot else W) if hit(proj, i) else cb.weight(f"layers.{i}.{proj}")
            setattr(parent, path.split(".")[-1], SimLinear(w, rot, aq))
    emb = model.model.embed_tokens.weight
    head = emb.data.clone() if hit("head") else cb.weight("lm_head")
    # a W8 head of a tied model is also the lookup table (tools/convert.py writes embed.* only beside a non-W8 head)
    table = "embed" if "embed" in cb.h["linears"] else "lm_head"
    emb.data.copy_(emb.data.half().float() if hit("embed") else cb.weight(table))  # fp16 source, like the others
    model.lm_head = None  # the head is applied in score() with its own quantised input
    model.to(device)  # pyright: ignore[reportArgumentType] - transformers types its decorated to() as unbound
    return model, head.half().to(device), aq


def read_items(text: str):
    """[(context ids, continuation ids)] from `ctx ids | continuation ids` lines; both parts must be non-empty."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        c, t = line.split("|")
        ctx, cont = [int(x) for x in c.split()], [int(x) for x in t.split()]
        if not ctx or not cont:
            raise SystemExit(f"item {i}: empty context or continuation")
        out.append((ctx, cont))
    if not out:
        raise SystemExit("no items")
    return out


@torch.no_grad()
def ppl(model, head, aq, items):
    dev = head.device
    lp, n = 0.0, 0
    for ctx, cont in items:
        ids = torch.tensor([ctx + cont[:-1]], device=dev)
        h = model.model(ids).last_hidden_state[0, len(ctx) - 1:].float()  # rows predicting cont
        if aq:
            h = act_q(h)
        logits = h @ head.float().t()
        tgt = torch.tensor(cont, device=dev)
        lp += torch.log_softmax(logits, -1).gather(1, tgt[:, None]).sum().item()
        n += len(cont)
    if n == 0:
        raise SystemExit("no scored tokens in the items")
    return math.exp(-lp / n), n


def make_items(out):
    lines = WINDOWS.read_text().splitlines()
    rows = []
    for l in lines:
        t = l.split()
        for o in (0, 1024, 2048, 3072):
            w = t[o:o + 512]
            if len(w) == 512:
                rows.append(" ".join(w[:256]) + " | " + " ".join(w[256:]))
    Path(out).write_text("\n".join(rows) + "\n")
    print(f"{out}: {len(rows)} items")


def native_ppl(model, text, items):
    """The engine's own perplexity on the same items (carthage-native llscore, defaults; FP16 cache), scored from the
    same snapshot of the items file the simulator read; each row's token count must be its item's continuation."""
    exe = ROOT / "build/carthage-native"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    env["CARTHAGE_MAX_LEN"] = "1024"
    with tempfile.TemporaryDirectory() as t:
        snap, o = Path(t) / "items.llscore", Path(t) / "ll.txt"
        snap.write_text(text)
        r = subprocess.run([str(exe), "llscore", str(model), str(snap), str(o)], env=env, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"llscore failed: {r.stderr[-800:]}")
        rows = [l.split() for l in o.read_text().splitlines()]
    if len(rows) != len(items):
        raise SystemExit(f"llscore gave {len(rows)} rows for {len(items)} items")
    lps = []
    for i, (row, (_, cont)) in enumerate(zip(rows, items, strict=True)):
        lp, n_tok = float(row[0]), int(row[1])  # llscore row: logprob, scored tokens, greedy hits [, digest]
        if n_tok != len(cont) or not math.isfinite(lp):
            raise SystemExit(f"llscore row {i}: {n_tok} tokens (want {len(cont)}), logprob {lp}")
        lps.append(lp)
    n = sum(len(c) for _, c in items)
    return math.exp(-sum(lps) / n), n


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("items")
    p.add_argument("model")
    p.add_argument("out")
    for name in ("ppl", "validate"):
        p = sub.add_parser(name)
        p.add_argument("model")
        p.add_argument("items")
        p.add_argument("--fp", default="", help=f"comma list of {', '.join(TYPES)}")
        p.add_argument("--layers", default=None, help="comma list: restore --fp types in these layers only")
    a = ap.parse_args()
    if a.cmd == "items":
        return make_items(a.out)
    fp = tuple(x for x in a.fp.split(",") if x)
    if any(x not in TYPES for x in fp):
        raise SystemExit(f"--fp: unknown type in {fp}")
    layers = {int(x) for x in a.layers.split(",")} if a.layers else None
    if layers is not None and ("aq" in fp or "head" in fp or "embed" in fp):
        raise SystemExit("--layers applies to the per-layer types only (aq, head and embed are global)")
    cb = Cbin(a.model)
    text = Path(a.items).read_text()  # one snapshot: the simulator and llscore score the same bytes
    items = read_items(text)
    model, head, aq = build(cb, fp, layers)
    p, n = ppl(model, head, aq, items)
    row = {"model": Path(a.model).name, "items": str(a.items), "tokens": n, "fp": list(fp),
           "layers": sorted(layers) if layers else None, "sim_ppl": p}
    if a.cmd == "validate":
        if fp:
            raise SystemExit("validate compares the artifact as built: no --fp")
        del model, head
        torch.cuda.empty_cache()
        if not os.environ.get("CARTHAGE_GPU_LOCK_HELD"):
            raise SystemExit("run under the measuring lock: python3 tools/measuring_lock.py run -- ...")
        q, _ = native_ppl(a.model, text, items)
        row.update(native_ppl=q, rel_diff=p / q - 1, within_0_5pct=abs(p / q - 1) <= 0.005)
    print(json.dumps(row), flush=True)
    if a.cmd == "validate" and not row["within_0_5pct"]:
        raise SystemExit(f"validate: simulator {p:.4f} vs native {row['native_ppl']:.4f} is outside 0.5%")


if __name__ == "__main__":
    main()
