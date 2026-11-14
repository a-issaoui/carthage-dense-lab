#!/usr/bin/env python3
"""Replace the W8 (or W4) linears of a .cbin with GPTQ-calibrated codes of the same format.

W8: scripts/gptq_dense.py --bits 8 (symmetric int8 codes, one fp16 scale per group, no offsets); the base is a
tools/convert.py artifact with the same group and rotation (e.g. --bits 8 --group 128 --head-bits 8 --hadamard).
W4: scripts/gptq_dense.py --bits 4 [--head] (codes 0..15 packed by runtime/qlinear.py pack_w4, fp16 scales and offsets,
w = s * q + o: the engine's asymmetric W4 format), e.g. the W4 g128 head of a tools/convert_bpts.py file (--only lm_head;
the GPTQ run uses --group 128).
Every byte other than the replaced qweight / scales (/ offsets) tensors is kept, each replacement must have the base
tensor's exact size, and the header records the GPTQ file's SHA-256, metadata and the replaced linears ("gptq_w8" or
"gptq_w4"). --only takes a comma list of linears (e.g. layers.2.down, lm_head) and replaces just those; without it every
layer linear is replaced and must have the GPTQ file's format (the head only by name: in a tied W8 model it is also the
embedding table).

    python3 tools/patch_w8_cbin.py BASE.cbin GPTQ.safetensors OUT.cbin [--only layers.2.down,...]
"""
import hashlib
import json
import os
import shutil
import struct
import sys

import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cbin_checksum import ALIGN, seal  # noqa: E402
from runtime.qlinear import pack_w8  # noqa: E402

MOD = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
       "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def header_of(path):
    with open(path, "rb") as f:
        if f.read(8) != b"CBIN0001":
            raise SystemExit(f"{path}: not a .cbin")
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), 16 + n + (-(16 + n) % ALIGN)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def w8_parts(src, gptq, keys, L):
    if src + ".qcodes" not in keys or src + ".scales" not in keys or src + ".offsets" in keys:
        raise SystemExit(f"{src}: not a symmetric W8 entry in the GPTQ file")
    codes = gptq.get_tensor(src + ".qcodes")
    if codes.dtype != torch.int8 or tuple(codes.shape) != (L["k"], L["n"]) or int(codes.min()) < -127:
        raise SystemExit(f"{src}: codes {codes.dtype} {tuple(codes.shape)} min {int(codes.min())}, want int8 "
                         f"({L['k']}, {L['n']}) in -127..127")
    return {".qweight": pack_w8(codes), ".scales": gptq.get_tensor(src + ".scales")}


def w4_parts(src, gptq, keys, L):
    """gptq_dense packs qweight with runtime/qlinear.py pack_w4, the engine's own nibble order: copied as is (its
    .qcodes, if any, are ignored)."""
    if any(src + t not in keys for t in (".qweight", ".scales", ".offsets")):
        raise SystemExit(f"{src}: not an asymmetric W4 entry in the GPTQ file")
    qw = gptq.get_tensor(src + ".qweight")
    if qw.dtype != torch.int32 or tuple(qw.shape) != (L["k"] // 8, L["n"]):
        raise SystemExit(f"{src}: qweight {qw.dtype} {tuple(qw.shape)}, want int32 ({L['k'] // 8}, {L['n']})")
    return {".qweight": qw, ".scales": gptq.get_tensor(src + ".scales"), ".offsets": gptq.get_tensor(src + ".offsets")}


def replacements(h, gptq, only=None):
    """({tensor name: bytes}, bits) for the layer linears of header h (all, or those in `only`), from the GPTQ file."""
    meta = gptq.metadata() or {}
    if meta.get("bits") not in ("8", "4"):
        raise SystemExit("the GPTQ file is not W8 or W4 (scripts/gptq_dense.py --bits 8 / 4)")
    bits = int(meta["bits"])
    try:
        group = int(meta.get("group", ""))
    except ValueError:
        raise SystemExit("the GPTQ file has no integer group in its metadata") from None
    if meta.get("hadamard", "0") not in ("0", "64"):
        raise SystemExit(f"the GPTQ file's hadamard={meta['hadamard']!r} is neither 0 nor 64")
    if (meta.get("hadamard") == "64") != bool(h["config"].get("hadamard")):
        raise SystemExit("the GPTQ file and the base differ in Hadamard rotation")
    keys, out = set(gptq.keys()), {}
    kind = "symmetric W8" if bits == 8 else "asymmetric W4"
    for name, L in h["linears"].items():
        if only is not None and name not in only or name == "embed" or (name == "lm_head" and only is None):
            continue  # the head is replaced only by name; a separate embedding table never
        if name == "lm_head" and bits == 4:  # a W4 head has its own table (lookups need W8); tied: GPTQ'd as the table
            src = "lm_head" if "lm_head.qweight" in keys else "model.embed_tokens"
            if src != "lm_head" and not h["config"].get("tie_embeddings"):  # an untied model's table is not its head
                raise SystemExit("lm_head: the GPTQ file has no lm_head and the base's head is not tied to the table")
        elif name == "lm_head":  # tied models only (a non-W8 head would have its own embed table): GPTQ'd as the table
            if not h["config"].get("tie_embeddings") or "embed" in h["linears"]:
                raise SystemExit("lm_head: only a tied W8 head (one table) is supported")
            src = "model.embed_tokens"
        else:
            _, i, proj = name.split(".")
            src = f"model.layers.{i}.{MOD[proj]}"
        if (L.get("bits") != bits or L.get("has_offsets") != (bits == 4) or L["group"] != group
                or L.get("layout", "w4" if bits == 4 else None) not in ("w4", None)):  # a BPTS layer: never
            got = f"W{L['bits']}" if "bits" in L else L.get("layout")  # a BPTS layer has a layout, no bits
            raise SystemExit(f"{name}: base is {got} g{L['group']} offsets={L.get('has_offsets')}, not the GPTQ "
                             f"file's {kind} g{meta['group']}")
        parts = (w8_parts if bits == 8 else w4_parts)(src, gptq, keys, L)
        for t in (".scales", ".offsets"):
            if t in parts and (parts[t].dtype != torch.float16
                               or tuple(parts[t].shape) != (L["k"] // L["group"], L["n"])):
                raise SystemExit(f"{src}: {t[1:]} {parts[t].dtype} {tuple(parts[t].shape)}, want fp16 "
                                 f"({L['k'] // L['group']}, {L['n']})")
        for t, data in parts.items():
            b = data.contiguous().view(torch.uint8).numpy().tobytes()
            if len(b) != h["tensors"][name + t]["nbytes"]:
                raise SystemExit(f"{name}{t}: {len(b)} bytes, base has {h['tensors'][name + t]['nbytes']}")
            out[name + t] = b
    if only is not None and {n + ".qweight" for n in only} != {n for n in out if n.endswith(".qweight")}:
        raise SystemExit(f"--only names a linear the base does not have: {sorted(only)}")
    if not out:
        raise SystemExit("the base has no layer linears")
    return out, bits


def main():
    a = sys.argv[1:]
    only = None
    if len(a) == 5 and a[3] == "--only":
        only, a = set(a[4].split(",")), a[:3]
    if len(a) != 3:
        raise SystemExit(__doc__)
    base, src, dst = a
    h, start = header_of(base)
    with safe_open(src, "pt") as g:
        (rep, bits), meta = replacements(h, g, only), dict(g.metadata() or {})
    linears = sorted(n[:-len(".qweight")] for n in rep if n.endswith(".qweight"))
    tmp = dst + ".tmp"  # a failed run never destroys an existing model file
    shutil.copyfile(base, tmp)
    with open(tmp, "r+b") as f:
        for name, b in rep.items():
            f.seek(start + h["tensors"][name]["offset"])
            f.write(b)
    rec = {**meta, "file": os.path.basename(src), "sha256": file_sha(src), "linears": linears}
    seal(tmp, edit=lambda hd: hd.update({f"gptq_w{bits}": rec}))  # W8 outputs keep their "gptq_w8" record
    os.replace(tmp, dst)
    print(f"wrote {dst}: {len(linears)} W{bits} linears from {os.path.basename(src)}")


if __name__ == "__main__":
    main()
