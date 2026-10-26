#!/usr/bin/env python3
"""Step 5.2d recipe simulator: perplexity of a quantisation recipe WITHOUT building a .cbin (quality only, no timing).

Emulates what the native engine computes for a dense Qwen3 / Llama-style model:
  - every decoder linear: optional 64-block Hadamard rotation of its input (the recipe's rotation sites), per-token
    per-64 int8 activation quantisation (round-to-nearest, symmetric, amax / 127 - the engine's quantiser), then the
    DEQUANTISED weight (W4 GPTQ from a safetensors file, W{5,6,8} round-to-nearest, or fp) in the rotated basis;
  - the tied embedding lookup and the LM head: one W8 matrix (group 64, symmetric RTN, unrotated) unless fp;
  - attention / norms / RoPE in fp32 (the engine uses fp16 storage there; that difference is measured by --check).
A recipe is a JSON map {"<layer>.<proj>": spec | "<proj>": spec | "*": spec, "head": spec} with
spec = "fp" | "fpq" | "w8" | "w6" | "w5" | "w4rtn" | "gptq" (W4 GPTQ from --gptq) | "gptq@NAME" (--files). Most specific key wins.

Sets: 'test' = the Phase 3 40 x 512 chunks (score positions 257..511, PROTOCOL section 5) - the confirmatory set,
never used for search; 'dev' = 64 disjoint 512-token windows of the same WikiText-2 test stream starting at token
32768 (past the Phase 3 chunks, W1 and W2) - the search set.

    python3 tools/recipe_sim.py --recipe '{"*":"gptq","v":"w8"}' --set dev
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench/phase3"))
import common  # noqa: E402
from runtime.qlinear import dequantize_weight, hadamard_rotate  # noqa: E402

PROJ = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
        "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
DEV_START, DEV_N = 32768, 64
RTN_BITS = (3, 4, 5, 6, 8)  # the w8 / w6 / w5 / w4 / w3 specs


def rtn(W: torch.Tensor, bits: int, group: int = 64, sym: bool = None) -> torch.Tensor:
    """W [N, K] -> dequantised RTN weight. bits 8: symmetric (engine W8). bits < 8: asymmetric min / max per group
    (the engine's W4 format w = s * q + off, generalised to 2^bits levels), fp16 scale / offset round-trip."""
    N, K = W.shape
    Wg = W.float().t().reshape(K // group, group, N)
    if (bits == 8) if sym is None else sym:
        s = (Wg.abs().amax(1, keepdim=True) / 127.0).clamp(min=1e-8).half().float().clamp(min=6e-8)
        return (torch.clamp(torch.round(Wg / s), -127, 127) * s).reshape(K, N).t()
    L = 2 ** bits - 1
    lo, hi = Wg.amin(1, keepdim=True), Wg.amax(1, keepdim=True)
    s = ((hi - lo) / L).clamp(min=1e-8).half().float().clamp(min=6e-8)
    off = lo.half().float()
    return (torch.clamp(torch.round((Wg - off) / s), 0, L) * s + off).reshape(K, N).t()


def act_q(x: torch.Tensor) -> torch.Tensor:
    """Per-token per-64 int8 symmetric round-to-nearest, as the engine's quantiser (fp16 input)."""
    x = x.half().float()
    shp = x.shape
    xg = x.reshape(*shp[:-1], shp[-1] // 64, 64)
    amax = xg.abs().amax(-1, keepdim=True)
    s = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    return (torch.clamp(torch.round(xg / s), -127, 127) * s).reshape(shp)


class SimLinear(nn.Module):
    def __init__(self, w_eff: torch.Tensor, bias, rotate: bool, aq: bool):
        super().__init__()
        # fp16 storage keeps the whole model under the 3.4 GB VRAM watchdog; the dequantised grid's own error is
        # orders larger than fp16 rounding (measured by the 'fp16 storage' check in RESULT.md)
        self.register_buffer("w", w_eff.half())
        self.bias, self.rotate, self.aq = bias, rotate, aq

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        if self.rotate:
            x = hadamard_rotate(x)
        if self.aq:
            x = act_q(x)
        y = x @ self.w.float().t()
        if self.bias is not None:
            y = y + self.bias.float()
        return y.to(dt)


def head_bits(hs: str) -> int:
    """RTN bit width of a head spec: "w6" == "w6rtn" (the head is always RTN), a width the linears support."""
    hbits = hs[1:-3] if hs.endswith("rtn") else hs[1:]
    if not (hs.startswith("w") and hbits in tuple(map(str, RTN_BITS))):
        raise SystemExit(f"unknown head spec {hs} (fp, w8, w6, w5, w4rtn, w3)")
    return int(hbits)


def spec_for(recipe: dict, layer: int, proj: str) -> str:
    for key in (f"{layer}.{proj}", f"{layer}.*", proj, "*"):
        if key in recipe:
            return recipe[key]
    return "fp"


def build(model, recipe: dict, gptq, rotate: bool, aq: bool, gptq_bits: int = 4, files: dict = None):
    files = files or {}
    dev = "cpu"
    for i, layer in enumerate(model.model.layers):
        for proj, path in PROJ.items():
            parent, name = layer, path
            for p in path.split(".")[:-1]:
                parent = getattr(parent, p)
            lin = getattr(parent, path.split(".")[-1])
            spec = spec_for(recipe, i, proj)
            W = lin.weight.data.float()
            Wr = hadamard_rotate(W) if rotate else W  # weights of rotated models are quantised as W R
            if spec in ("fp", "fpq"):  # fpq: fp weights, activations still int8-quantised
                w_eff = Wr
            elif spec.startswith("gptq"):  # "gptq" = --gptq file, "gptq@NAME" = the --files entry NAME
                f = gptq if spec == "gptq" else files.get(spec[5:])
                key = f"model.layers.{i}.{path}"
                if f is None:
                    raise SystemExit(f"no GPTQ file for spec {spec}")
                if f"{key}.qcodes" in f.keys():  # 5.2d variant files: uint8 codes [K, N], w = s * q + off
                    q = f.get_tensor(f"{key}.qcodes").float()
                    g = int((f.metadata() or {}).get("group", "64"))  # tools/calibrate_gptq_w4_mlp.py defaults to 128
                    w_eff = (q * f.get_tensor(f"{key}.scales").float().repeat_interleave(g, 0)
                             + f.get_tensor(f"{key}.offsets").float().repeat_interleave(g, 0)).t()
                elif f"{key}.qweight" in f.keys():
                    w_eff = dequantize_weight(f.get_tensor(f"{key}.qweight"), f.get_tensor(f"{key}.scales"),
                                              f.get_tensor(f"{key}.offsets"), gptq_bits,
                                              int((f.metadata() or {}).get("group", "64"))).t().to(dev)
                else:
                    raise SystemExit(f"no GPTQ weights for {key} in spec {spec}")
            elif spec.startswith("w") and spec.endswith("rtn") and spec[1:-3] in tuple(map(str, RTN_BITS)):
                w_eff = rtn(Wr, int(spec[1:-3]))
            elif spec in ("w8", "w6", "w5", "w4", "w3"):
                w_eff = rtn(Wr, int(spec[1:]))
            else:
                raise SystemExit(f"unknown spec {spec}")
            setattr(parent, path.split(".")[-1], SimLinear(w_eff.contiguous(), lin.bias, rotate,
                                                           aq and spec != "fp"))
    # tied embedding + head: ONE W8 copy in the engine (lookup and head read the same matrix), so one spec, "head"
    hs = recipe.get("head", "w8")
    if hs != "fp":
        hbits = head_bits(hs)
        emb = model.model.embed_tokens.weight
        q = torch.cat([rtn(emb.data[i:i + 16384].float(), hbits) for i in range(0, emb.shape[0], 16384)])
        emb.data.copy_(q)
        assert model.lm_head.weight.data_ptr() == emb.data_ptr(), "head must stay tied to the embedding"
    return model


def windows(tok, which: str):
    bos = common.bos_of(tok)
    ids = common.stream(tok)
    if which == "test":
        return common.chunks(ids, bos)
    return [common.window(ids, DEV_START + common.CHUNK * c, common.CHUNK, bos) for c in range(DEV_N)]


@torch.no_grad()
def score(model, chunks, head_aq: bool) -> float:
    dev = next(model.parameters()).device
    lp, n = 0.0, 0
    for x in chunks:
        ids = torch.tensor([x], device=dev)
        h = model.model(ids).last_hidden_state[0, common.FIRST:-1].float()  # predicts positions 257..511
        if head_aq:
            h = act_q(h)
        logits = h @ model.lm_head.weight.float().t()
        tgt = ids[0, common.FIRST + 1:]
        lp += torch.log_softmax(logits, -1).gather(1, tgt[:, None]).sum().item()
        n += tgt.numel()
    return math.exp(-lp / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="qwen3-0.6b")
    ap.add_argument("--recipe", default='{}', help="JSON recipe (see module doc); '{}' = fp everywhere")
    ap.add_argument("--recipes", default=None, help="file: one 'name<TAB>json' per line, run in one model load")
    ap.add_argument("--gptq", default="models/gptq/Qwen3-0.6B-w4g64-had-w8none.safetensors")
    ap.add_argument("--files", default="", help="NAME=path,... extra GPTQ files for 'gptq@NAME' specs")
    ap.add_argument("--no-rotate", action="store_true")
    ap.add_argument("--no-aq", action="store_true", help="skip activation quantisation")
    ap.add_argument("--set", choices=["dev", "test"], default="dev")
    ap.add_argument("--out", default=None, help="append JSON lines here")
    ap.add_argument("--device", default="cuda", help="cpu for models whose fp32 copy does not fit the GPU (Q1-W56)")
    a = ap.parse_args()
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM
    tok = common.tokenizer(a.cell)
    chunks = windows(tok, a.set)
    gptq = safe_open(os.path.join(ROOT, a.gptq), "pt") if a.gptq else None
    if gptq is not None and gptq.metadata().get("hadamard") == "64" and a.no_rotate:
        raise SystemExit("GPTQ file is rotated; drop --no-rotate")
    files = {kv.split("=", 1)[0]: safe_open(os.path.join(ROOT, kv.split("=", 1)[1]), "pt")
             for kv in a.files.split(",") if kv}
    todo = ([tuple(l.rstrip("\n").split("\t", 1)) for l in open(a.recipes) if l.strip() and not l.startswith("#")]
            if a.recipes else [("recipe", a.recipe)])
    src = common.MODELS[a.cell][0]
    for name, rj in todo:
        t0 = time.time()
        recipe = json.loads(rj)
        model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32).eval()
        build(model, recipe, gptq, not a.no_rotate, not a.no_aq, files=files)  # on the CPU, then moved
        model.to(a.device)
        ppl = score(model, chunks, recipe.get("head", "w8") != "fp" and not a.no_aq)
        del model
        torch.cuda.empty_cache()
        row = {"name": name, "recipe": recipe, "set": a.set, "ppl": ppl, "rotate": not a.no_rotate,
               "aq": not a.no_aq, "gptq": a.gptq, "files": a.files, "secs": round(time.time() - t0, 1)}
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
