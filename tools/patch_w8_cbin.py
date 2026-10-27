#!/usr/bin/env python3
"""Replace the W8 layer linears of a .cbin with GPTQ-calibrated W8 codes of the same format (scripts/gptq_dense.py
--bits 8: symmetric int8 codes, one fp16 scale per group, no offsets). The base is a tools/convert.py artifact with the
same group and rotation (e.g. --bits 8 --group 128 --head-bits 8 --hadamard); every byte other than the replaced
qweight / scales tensors is kept, each replacement must have the base tensor's exact size, and the header records the
GPTQ file's SHA-256, metadata and the replaced linears ("gptq_w8"). --only takes a comma list of linears (e.g.
layers.2.down, lm_head) and replaces just those; without it every W8 layer linear is replaced (the head only by
name: in a tied model it is also the embedding table).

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


def replacements(h, gptq, only=None):
    """{tensor name: bytes} for the W8 layer linears of header h (all, or those in `only`), from the GPTQ file."""
    meta = gptq.metadata() or {}
    if meta.get("bits") != "8":
        raise SystemExit("the GPTQ file is not W8 (scripts/gptq_dense.py --bits 8)")
    if (meta.get("hadamard") == "64") != bool(h["config"].get("hadamard")):
        raise SystemExit("the GPTQ file and the base differ in Hadamard rotation")
    keys, out = set(gptq.keys()), {}
    for name, L in h["linears"].items():
        if only is not None and name not in only or name == "embed" or (name == "lm_head" and only is None):
            continue  # the head is replaced only by name; a separate embedding table never
        if name == "lm_head":  # tied models only (a non-W8 head would have its own embed table): GPTQ'd as the table
            if not h["config"].get("tie_embeddings") or "embed" in h["linears"]:
                raise SystemExit("lm_head: only a tied W8 head (one table) is supported")
            src = "model.embed_tokens"
        else:
            _, i, proj = name.split(".")
            src = f"model.layers.{i}.{MOD[proj]}"
        if L["bits"] != 8 or L["has_offsets"] or L["group"] != int(meta["group"]):
            raise SystemExit(f"{name}: base is W{L['bits']} g{L['group']} offsets={L['has_offsets']}, not the GPTQ "
                             f"file's symmetric W8 g{meta['group']}")
        if src + ".qcodes" not in keys or src + ".scales" not in keys or src + ".offsets" in keys:
            raise SystemExit(f"{src}: not a symmetric W8 entry in the GPTQ file")
        codes, scales = gptq.get_tensor(src + ".qcodes"), gptq.get_tensor(src + ".scales")
        if codes.dtype != torch.int8 or tuple(codes.shape) != (L["k"], L["n"]) or int(codes.min()) < -127:
            raise SystemExit(f"{src}: codes {codes.dtype} {tuple(codes.shape)} min {int(codes.min())}, want int8 "
                             f"({L['k']}, {L['n']}) in -127..127")
        if scales.dtype != torch.float16 or tuple(scales.shape) != (L["k"] // L["group"], L["n"]):
            raise SystemExit(f"{src}: scales {scales.dtype} {tuple(scales.shape)}, want fp16 "
                             f"({L['k'] // L['group']}, {L['n']})")
        for t, data in ((".qweight", pack_w8(codes)), (".scales", scales.contiguous())):
            b = data.view(torch.uint8).numpy().tobytes()
            if len(b) != h["tensors"][name + t]["nbytes"]:
                raise SystemExit(f"{name}{t}: {len(b)} bytes, base has {h['tensors'][name + t]['nbytes']}")
            out[name + t] = b
    if only is not None and {n + ".qweight" for n in only} != {n for n in out if n.endswith(".qweight")}:
        raise SystemExit(f"--only names a linear the base does not have: {sorted(only)}")
    if not out:
        raise SystemExit("the base has no layer linears")
    return out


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
        rep, meta = replacements(h, g, only), dict(g.metadata() or {})
    linears = sorted(n[:-len(".qweight")] for n in rep if n.endswith(".qweight"))
    tmp = dst + ".tmp"  # a failed run never destroys an existing model file
    shutil.copyfile(base, tmp)
    with open(tmp, "r+b") as f:
        for name, b in rep.items():
            f.seek(start + h["tensors"][name]["offset"])
            f.write(b)
    seal(tmp, edit=lambda hd: hd.update(gptq_w8={**meta, "file": os.path.basename(src), "sha256": file_sha(src), "linears": linears}))
    os.replace(tmp, dst)
    print(f"wrote {dst}: {len(rep) // 2} W8 linears from {os.path.basename(src)}")


if __name__ == "__main__":
    main()
