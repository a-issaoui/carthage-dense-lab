#!/usr/bin/env python3
"""Step 5.2d: build a .cbin with W5 / W6 linears (EC2 high-bit-plane format, kernels/carthage_qlinear_hb.cu) from a base
.cbin (norms, RoPE tables, config, any linear kept as-is) and GPTQ files (scripts/gptq_dense.py output).

Recipe JSON: {"<proj>" | "<layer>.<proj>" | "*": "keep" | "NAME" (a --files entry; bits from its codes), "head": "keep" |
"w6" | "w5"}. Most specific key wins. "keep" copies the base linear byte for byte (e.g. the engine's W8 V).
A W5 / W6 linear is stored as a W4 qweight of the low 4 bits + "qhigh" [K/64 * HW, N] int32 (the high bits; layout in
kernels/carthage_qlinear_hb.cu) + scales / offsets. The head "w6" / "w5" is round-to-nearest, asymmetric, group 64, of
the source model's fp embedding (tied models: the same table serves the lookup), as gpu:tools/recipe_sim.py simulated it.

    python3 tools/make_hb_cbin.py BASE.cbin OUT.cbin --files a5=models/gptq/...safetensors --recipe '{"*":"a5","head":"w6"}'
"""
import argparse
import json
import mmap
import os
import struct
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime.qlinear import pack_w4  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cbin_checksum import seal  # noqa: E402


ALIGN = 256
PROJ = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
        "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def pack_high(q: torch.Tensor, bits: int) -> torch.Tensor:
    """q [K, N] codes 0..2^bits-1 -> qhigh [K/64 * HW, N] int32: word w of chunk c holds hi(k) of chunk-k = (64/HW) w + 4t + b
    at bit 8b + HB t."""
    HB = bits - 4
    HW, PER = (4 if HB == 2 else 2), 32 // HB // 4
    K, N = q.shape
    hi = (q.to(torch.int64) >> 4).view(K // 64, HW, PER, 4, N)  # [chunk, word, t, b, N]
    shift = (8 * torch.arange(4).view(1, 1, 1, 4, 1) + HB * torch.arange(PER).view(1, 1, PER, 1, 1))
    w = (hi << shift).sum((2, 3))  # disjoint bits: sum == or
    w = w - (w >= 2 ** 31).to(torch.int64) * 2 ** 32
    return w.view(K // 64 * HW, N).to(torch.int32)


def rtn_codes(W: torch.Tensor, bits: int, group: int = 64):
    """W [N, K] fp -> (codes [K, N] uint8, scales [K/g, N] fp16, offsets [K/g, N] fp16), as gpu:tools/recipe_sim.py's rtn."""
    N, K = W.shape
    L = 2 ** bits - 1
    Wg = W.float().t().reshape(K // group, group, N)
    lo, hi = Wg.amin(1, keepdim=True), Wg.amax(1, keepdim=True)
    s = ((hi - lo) / L).clamp(min=1e-8).half().float().clamp(min=6e-8)
    off = lo.half().float()
    q = torch.clamp(torch.round((Wg - off) / s), 0, L).reshape(K, N).to(torch.uint8)
    return q, s.reshape(K // group, N).half(), off.reshape(K // group, N).half()


def spec_for(recipe: dict, layer: int, proj: str) -> str:
    for key in (f"{layer}.{proj}", proj, "*"):
        if key in recipe:
            return recipe[key]
    return "keep"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--files", default="")
    ap.add_argument("--source", default=os.path.join(ROOT, "models", "hf", "Qwen3-0.6B"),
                    help="fp checkpoint (head RTN)")
    a = ap.parse_args()
    from safetensors import safe_open
    recipe = json.loads(a.recipe)
    files = {kv.split("=", 1)[0]: safe_open(os.path.join(ROOT, kv.split("=", 1)[1]), "pt")
             for kv in a.files.split(",") if kv}
    fb = open(a.base, "rb")
    mm = mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ)
    hl = struct.unpack("<Q", mm[8:16])[0]
    h = json.loads(mm[16:16 + hl])
    blob0 = 16 + hl + (-(16 + hl) % ALIGN)
    if files and not h["config"].get("hadamard"):
        raise SystemExit("base must be a rotated (hadamard) recipe: the GPTQ files are in the rotated basis")
    tensors = {}  # name -> bytes-like (insertion order = file order)
    shapes = {}

    def base_t(n):
        t = h["tensors"][n]
        return mm[blob0 + t["offset"]: blob0 + t["offset"] + t["nbytes"]], t["dtype"], t["shape"]

    def put(name, t: torch.Tensor):
        dt = {torch.int32: "i32", torch.float16: "f16"}[t.dtype]
        tensors[name] = t.contiguous().view(torch.uint8).numpy().tobytes()
        shapes[name] = (dt, list(t.shape))

    linears = dict(h["linears"])
    replaced = {}
    for i in range(h["config"]["layers"]):
        for p, path in PROJ.items():
            spec = spec_for(recipe, i, p)
            if spec == "keep":
                continue
            f = files[spec]
            key = f"model.layers.{i}.{path}"
            md = f.metadata() or {}  # a safetensors file may carry no metadata at all
            meta_bits = int(md.get("bits", "4"))
            bm = json.loads(md.get("bits_map", "{}"))
            bits = bm.get(p, meta_bits)
            group = int(md.get("group", "64"))
            if bits not in (4, 5, 6):
                raise SystemExit(f"{key}: unsupported bits {bits} (4, 5, 6)")
            s, o = f.get_tensor(f"{key}.scales"), f.get_tensor(f"{key}.offsets")
            if f"{key}.qcodes" in f.keys():
                q = f.get_tensor(f"{key}.qcodes")  # [K, N] uint8
            else:
                from runtime.qlinear import unpack_w4
                q = unpack_w4(f.get_tensor(f"{key}.qweight")).to(torch.uint8)
            if group < 64 or group > q.shape[0] or group % 64 or q.shape[0] % group:
                raise SystemExit(f"{key}: invalid group {group} for K = {q.shape[0]}")
            if tuple(s.shape) != (q.shape[0] // group, q.shape[1]) or s.shape != o.shape:
                raise SystemExit(f"{key}: metadata shapes {tuple(s.shape)}, {tuple(o.shape)} do not match "
                                 f"codes {tuple(q.shape)} at group {group}")
            if int(q.max()) >= 2 ** bits:
                raise SystemExit(f"{key}: code {int(q.max())} exceeds {bits} bits")
            base_lin = linears.get(f"layers.{i}.{p}")  # a same-named tensor of another model must not resize it
            if base_lin is None or tuple(q.shape) != (base_lin["k"], base_lin["n"]):
                raise SystemExit(f"{key}: codes {tuple(q.shape)} do not match the base linear [k, n]")
            replaced[f"layers.{i}.{p}"] = (bits, q, s, o, group)
    # PREREG_SH6: "sh_rtn": BITS re-quantises the MoE shared expert (sh_gate / sh_up / sh_down of every layer) by RTN,
    # group 64, asymmetric, from the fp checkpoint --source (rtn_codes, the head rule). Unrotated bases only: the fp
    # weights are in the model's own basis.
    if "sh_rtn" in recipe:
        if h["config"].get("hadamard"):
            raise SystemExit("sh_rtn: base is rotated (hadamard) - RTN from the fp checkpoint would be in the wrong basis")
        sb = int(recipe["sh_rtn"])
        if sb not in (4, 5, 6):
            raise SystemExit(f"sh_rtn: unsupported bits {sb} (4, 5, 6)")
        wm = json.load(open(os.path.join(a.source, "model.safetensors.index.json")))["weight_map"]
        opened = {}
        for i in range(h["config"]["layers"]):
            for p, path in (("sh_gate", "gate_proj"), ("sh_up", "up_proj"), ("sh_down", "down_proj")):
                lname, key = f"layers.{i}.{p}", f"model.layers.{i}.mlp.shared_expert.{path}.weight"
                if lname not in linears:
                    raise SystemExit(f"{lname}: not a linear of the base")
                shard = wm[key]
                if shard not in opened:
                    opened[shard] = safe_open(os.path.join(a.source, shard), "pt")
                W = opened[shard].get_tensor(key)
                if tuple(W.shape) != (linears[lname]["n"], linears[lname]["k"]):
                    raise SystemExit(f"{key}: shape {tuple(W.shape)} != base [n, k]")
                replaced[lname] = (sb,) + rtn_codes(W, sb) + (64,)
    head_spec = recipe.get("head", "keep")
    if head_spec != "keep":
        if head_spec in files:  # calibrated external head (e.g. tools/calibrate_gptq_w4_head.py)
            f = files[head_spec]
            required = {"lm_head.qweight", "lm_head.scales", "lm_head.offsets"}
            if not required.issubset(f.keys()):
                raise SystemExit(f"head file {head_spec!r} lacks {sorted(required - set(f.keys()))}")
            md = f.metadata() or {}
            bits, group = int(md.get("bits", "4")), int(md.get("group", "64"))
            if bits != 4 or group < 64 or group > 1024 or group % 64 or 1024 % group:
                raise SystemExit(f"head file needs W4 group dividing 1024 in [64,1024], got W{bits} group {group}")
            from runtime.qlinear import unpack_w4
            q = unpack_w4(f.get_tensor("lm_head.qweight")).to(torch.uint8)
            s, o = f.get_tensor("lm_head.scales"), f.get_tensor("lm_head.offsets")
            if tuple(q.shape) != (linears["lm_head"]["k"], linears["lm_head"]["n"]):
                raise SystemExit(f"external head codes {tuple(q.shape)} do not match the base")
            if tuple(s.shape) != (q.shape[0] // group, q.shape[1]) or s.shape != o.shape:
                raise SystemExit(f"external head metadata shapes {tuple(s.shape)}, {tuple(o.shape)} are invalid")
            replaced["lm_head"] = (bits, q, s, o, group)
        else:
            hb = int(head_spec[1:])
            if hb not in (4, 5, 6):
                raise SystemExit(f"head {head_spec!r}: unsupported bits {hb} (4, 5, 6)")
            src = a.source
            idx = os.path.join(src, "model.safetensors")
            if not os.path.exists(idx):  # sharded checkpoint (e.g. Qwen2.5-3B): shard holding the embedding
                wm = json.load(open(idx + ".index.json"))["weight_map"]
                idx = os.path.join(src, wm["model.embed_tokens.weight"])
            W = safe_open(idx, "pt").get_tensor("model.embed_tokens.weight").float()
            # the fp head is the embedding table when the SOURCE model is tied (tie_embeddings), even if the base .cbin
            # stores a separately quantised lm_head (tied_embeddings false: its own W4 head linear, replaced here)
            if not (h["config"].get("tied_embeddings") or h["config"].get("tie_embeddings")):
                raise SystemExit("head RTN re-quantisation implemented for tied models only; use an external head file")
            if not json.load(open(os.path.join(src, "config.json"))).get("tie_word_embeddings"):
                raise SystemExit(f"{src}: source is not tied - its embedding table is not the head")
            if tuple(W.shape) != (linears["lm_head"]["n"], linears["lm_head"]["k"]):
                raise SystemExit(f"source embedding {tuple(W.shape)} does not match the base head [n, k]")
            q, s, o = rtn_codes(W, hb)
            replaced["lm_head"] = (hb, q, s, o, 64)
    for name in h["tensors"]:
        lname = name.rsplit(".", 1)[0]
        if lname in replaced:
            if name.endswith(".qweight"):  # write the replacement linear once, at the position of its qweight
                bits, q, s, o, group = replaced[lname]
                K, N = q.shape
                put(f"{lname}.qweight", pack_w4((q & 15).to(torch.int32)))
                if bits > 4:
                    put(f"{lname}.qhigh", pack_high(q, bits))
                put(f"{lname}.scales", s.half())
                put(f"{lname}.offsets", o.half())
                linears[lname] = {"bits": bits, "group": group, "n": N, "k": K, "has_offsets": True,
                                  "has_bias": linears[lname]["has_bias"]}
                if linears[lname]["has_bias"]:
                    tensors[f"{lname}.bias"], shapes[f"{lname}.bias"] = base_t(f"{lname}.bias")[0], base_t(f"{lname}.bias")[1:]
            continue
        b, dt, shp = base_t(name)
        tensors[name] = b
        shapes[name] = (dt, shp)
    table, off = {}, 0
    for name, b in tensors.items():
        table[name] = {"offset": off, "nbytes": len(b), "dtype": shapes[name][0], "shape": shapes[name][1]}
        off += -(-len(b) // ALIGN) * ALIGN
    hdr = dict(h)
    hdr["linears"], hdr["tensors"] = linears, table
    hdr["recipe_5_2d"] = {"base": os.path.basename(a.base), "recipe": recipe, "files": a.files}
    header = json.dumps(hdr).encode()
    with open(a.out + ".tmp", "wb") as fo:
        fo.write(b"CBIN0001")
        fo.write(struct.pack("<Q", len(header)))
        fo.write(header)
        fo.write(b"\0" * (-(fo.tell()) % ALIGN))
        base = fo.tell()
        for name, b in tensors.items():
            fo.seek(base + table[name]["offset"])
            fo.write(b)
        fo.truncate(base + off)
    seal(a.out + ".tmp")  # the base header's checksum describes the base blob
    os.replace(a.out + ".tmp", a.out)
    wbytes = sum(t["nbytes"] for n, t in table.items() if n.split(".")[-1] in ("qweight", "qhigh", "scales", "offsets"))
    print(f"wrote {a.out}: {len(table)} tensors, {off / 2**20:.1f} MB blobs, linear weight bytes {wbytes / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
