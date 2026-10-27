#!/usr/bin/env python3
"""Prepare real layer-14 weights and captured activations for the Phase-B CUDA benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asym_format as A  # noqa: E402
import paths  # noqa: E402
import quant as Q  # noqa: E402

SHAPES = {
    "down": ("model.layers.14.mlp.down_proj.weight", "layers.14.down"),
    "gate": ("model.layers.14.mlp.gate_proj.weight", "layers.14.gate"),
    "up": ("model.layers.14.mlp.up_proj.weight", "layers.14.up"),
    "q": ("model.layers.14.self_attn.q_proj.weight", "layers.14.q"),
    "k": ("model.layers.14.self_attn.k_proj.weight", "layers.14.k"),
    "o": ("model.layers.14.self_attn.o_proj.weight", "layers.14.o"),
}

RAW_HEADER = struct.Struct("<8s7I3Q4x")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cbin_header(path):
    with open(path, "rb") as f:
        if f.read(8) != b"CBIN0001":  # not an assert: python -O would skip the read
            raise SystemExit("not a CBIN0001 file")
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return h, (16 + n + 255) // 256 * 256


def export_w4(cbin, name, path):
    h, base = cbin_header(cbin)
    m, t = h["linears"][name], h["tensors"]
    assert m["bits"] == 4 and m["group"] == 64
    blobs = []
    with open(cbin, "rb") as f:
        for suffix in ("qweight", "scales", "offsets"):
            x = t[f"{name}.{suffix}"]
            f.seek(base + x["offset"])
            blobs.append(f.read(x["nbytes"]))
    n, k = m["n"], m["k"]
    head = RAW_HEADER.pack(b"W4REAL1\0", 1, n, k, 64, 4, 0, 0,
                           len(blobs[0]), len(blobs[1]), len(blobs[2]))
    with open(path, "wb") as f:
        f.write(head)
        for b in blobs:
            f.write(b)
    return {"path": os.path.abspath(path), "n": n, "k": k, "serialized_bytes": os.path.getsize(path),
            "payload_bytes": sum(map(len, blobs)), "payload_bpw": 8 * sum(map(len, blobs)) / (n * k),
            "sha256": sha256(path)}


def captured_inputs(m=8, seq_len=64):
    """One BF16 forward pass captures real inputs to all representative layer-14 projections."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(paths.BF16_MODEL)
    text = None
    with open(os.path.join(paths.CORPUS, "prose.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "eval":
                text = r["text"]
                break
    assert text
    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :seq_len]
    model = AutoModelForCausalLM.from_pretrained(paths.BF16_MODEL, torch_dtype=torch.bfloat16)
    model.model.layers = model.model.layers[:15]
    model = model.cuda().eval()  # pyright: ignore[reportCallIssue] - transformers types its decorated cuda()/to() as unbound
    got = {}
    mods = {"down": "mlp.down_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj",
            "q": "self_attn.q_proj", "k": "self_attn.k_proj", "o": "self_attn.o_proj"}
    hooks = []
    for key, sub in mods.items():
        def hook(_mod, inp, key=key):
            if key not in got:
                got[key] = inp[0].detach().reshape(-1, inp[0].shape[-1])[:m].float().cpu()
        hooks.append(model.model.layers[14].get_submodule(sub).register_forward_pre_hook(hook))
    with torch.inference_mode():
        model(ids.cuda(), use_cache=False)
    for h in hooks:
        h.remove()
    del model
    torch.cuda.empty_cache()
    assert set(got) == set(mods), set(got)
    return got, {"source": "first eval prose document", "sequence_tokens": int(ids.shape[1]), "rows": m,
                 "model_compute": "BF16"}


def quantize_acts(X):
    """Exact production-CUDA quantization, copied back for serialization."""
    q, xs, asum = Q.act_int8_components_engine(X.cuda(), rotate=False)
    return q.cpu().contiguous(), xs.cpu().contiguous(), asum.cpu().contiguous()


def export_acts(X, n, path):
    q, xs, asum = quantize_acts(X)
    m, k = q.shape
    blobs = [q.numpy().astype("i1", copy=False).tobytes(), xs.numpy().astype("<f4", copy=False).tobytes(),
             asum.numpy().astype("<i4", copy=False).tobytes()]
    head = RAW_HEADER.pack(b"ACTI8V1\0", 1, n, k, 64, m, 0, 0,
                           len(blobs[0]), len(blobs[1]), len(blobs[2]))
    with open(path, "wb") as f:
        f.write(head)
        for b in blobs:
            f.write(b)
    return {"path": os.path.abspath(path), "m": m, "n": n, "k": k, "sha256": sha256(path)}


def export_fp16_inputs(X, n, path):
    """Serialize the exact fp16 tensor consumed by Carthage's activation quantizer.

    Keeping this input is important: an ACT artifact alone can prove GEMV math,
    but cannot prove that the Python and production CUDA activation quantizers
    generated identical q/xs/asum values.
    """
    x = X.half().contiguous()
    m, k = x.shape
    blob = x.numpy().astype("<f2", copy=False).tobytes()
    head = RAW_HEADER.pack(b"XFP16V1\0", 1, n, k, 64, m, 0, 0,
                           len(blob), 0, 0)
    with open(path, "wb") as f:
        f.write(head)
        f.write(blob)
    return {"path": os.path.abspath(path), "m": m, "n": n, "k": k,
            "serialized_bytes": os.path.getsize(path), "sha256": sha256(path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(paths.ROOT, "artifacts", "phaseB", "real_l14"))
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    acts, act_meta = captured_inputs(a.rows, a.seq_len)
    records = []
    sf = os.path.join(paths.BF16_MODEL, "model.safetensors")
    with safe_open(sf, framework="pt", device="cpu") as f:
        for tag, (hf_name, cbin_name) in SHAPES.items():
            W = f.get_tensor(hf_name).bfloat16()
            art = A.quantize_rtn(W)
            wp = os.path.join(a.out, f"{tag}.w3a")
            w3 = A.write(wp, art)
            rp = os.path.join(a.out, f"{tag}.w4r")
            w4 = export_w4(paths.SHIPPED_CBIN, cbin_name, rp)
            xp = os.path.join(a.out, f"{tag}.act")
            act = export_acts(acts[tag], W.shape[0], xp)
            fp = os.path.join(a.out, f"{tag}.xf16")
            fp16_input = export_fp16_inputs(acts[tag], W.shape[0], fp)
            q, xscale, _asum = quantize_acts(acts[tag])
            xhat = (q.float().reshape(a.rows, -1, 64) * xscale.unsqueeze(-1)).reshape(a.rows, -1)
            ypy = xhat @ art.dequantize().t()
            yp = os.path.join(a.out, f"{tag}.w3py")
            ypy.numpy().astype("<f4", copy=False).tofile(yp)
            act["python_w3_output"] = {"path": os.path.abspath(yp), "bytes": os.path.getsize(yp),
                                       "sha256": sha256(yp)}
            records.append({"tag": tag, "hf_weight": hf_name, "cbin_linear": cbin_name,
                            "w3": w3, "w4": w4, "activation": act,
                            "fp16_input": fp16_input})
            print(tag, W.shape, f"W3 serialized {w3['serialized_bpw']:.6f} bpw")
    manifest = {"format": "Carthage Phase-B real-weight cases v1", "seed": a.seed, "activations": act_meta,
                "activation_quantizer": "shipped carthage_qlinear CUDA extension, rotate=False",
                "bf16_model": os.path.realpath(paths.BF16_MODEL), "shipped_cbin": os.path.realpath(paths.SHIPPED_CBIN),
                "records": records}
    mp = os.path.join(a.out, "manifest.json")
    with open(mp, "w") as f:
        json.dump(manifest, f, indent=2)
    print(mp)


if __name__ == "__main__":
    main()
