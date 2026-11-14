#!/usr/bin/env python3
"""Round-trip checker: does a BPTS .cbin (tools/convert_bpts.py --prequant) faithfully encode a GPTQ W4 safetensors?

    check:  bpts_roundtrip.py check PREQUANT.safetensors MODEL.cbin [--model HF_DIR] [--layers 0,27] [-v]
    diff:   bpts_roundtrip.py diff A.cbin B.cbin

check, per linear model.layers.{i}.{proj}: the 4-bit codes of .qweight (pack_w4 nibble order) == (hi3 << 1) | lo
decoded from the cbin's L.hi / L.lo planes; L.scales / L.offsets == the fp16 scales / offsets bit-for-bit;
L.cs == fp32(scales) repeated per 64-row chunk; header linears {k, n, group, layout} and config.hadamard ==
(metadata hadamard == "64"). With --model, the tensors the converter copies from the HF model (norms, q/k/v bias,
embed, final_norm) are compared bit-for-bit with their fp16 cast (lm_head is re-quantized from fp16 by the
converter, not taken from the prequant file, so it is not checked). CPU only, one tensor at a time.
Exit 0 only if everything matches.
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

ALIGN = 256
NP = {"i32": np.int32, "f16": np.float16, "f32": np.float32, "u8": np.uint8}
W4_SLOT = [0, 2, 4, 6, 1, 3, 5, 7]          # runtime/qlinear.py _W4_SLOT: row k%8 sits in nibble W4_SLOT[k%8]
PROJ = (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"), ("o", "self_attn.o_proj"),
        ("gate", "mlp.gate_proj"), ("up", "mlp.up_proj"), ("down", "mlp.down_proj"))


class Cbin:
    def __init__(self, path):
        self.path, self.size = path, os.path.getsize(path)
        with open(path, "rb") as f:
            if f.read(8) != b"CBIN0001":
                raise SystemExit(f"{path}: bad magic")
            n = struct.unpack("<Q", f.read(8))[0]
            self.h = json.loads(f.read(n))
        self.base = -(-(16 + n) // ALIGN) * ALIGN
        self.t = self.h["tensors"]

    def get(self, name):
        e = self.t[name]
        a = np.fromfile(self.path, np.uint8, e["nbytes"], offset=self.base + e["offset"])  # one tensor in RAM
        if a.size != e["nbytes"]:
            raise SystemExit(f"{self.path}: {name} truncated")
        return a.view(NP[e["dtype"]]).reshape(e["shape"])

    def layout_errors(self):
        """offsets 256-aligned, in file, non-overlapping; nbytes == prod(shape) * itemsize"""
        errs, end = [], 0
        for name, e in sorted(self.t.items(), key=lambda kv: kv[1]["offset"]):
            if e["offset"] % ALIGN:
                errs.append(f"{name}: offset {e['offset']} not {ALIGN}-aligned")
            if e["offset"] < end:
                errs.append(f"{name}: overlaps previous tensor")
            if int(np.prod(e["shape"])) * np.dtype(NP[e["dtype"]]).itemsize != e["nbytes"]:
                errs.append(f"{name}: nbytes {e['nbytes']} != shape {e['shape']} x {e['dtype']}")
            end = e["offset"] + e["nbytes"]
            if self.base + end > self.size:
                errs.append(f"{name}: past end of file")
        return errs


def unpack_w4(qw):
    """[K/8, N] int32 -> [K, N] uint8 codes (inverse of runtime/qlinear.py pack_w4)"""
    p = qw.view(np.uint32)
    Kp, N = p.shape
    out = np.empty((Kp, 8, N), np.uint8)
    for k in range(8):
        out[:, k] = (p >> np.uint32(4 * W4_SLOT[k])) & np.uint32(0xF)
    return out.reshape(Kp * 8, N)


def decode_hi(hi, K, N):
    """L.hi int32 [K/32*3, N] -> qh = q >> 1 in 0..7 (bit layout of convert_bpts.hi_plane / native/bpts.cu):
    for row kk of a 32-row block, j = kk//4, b = kk%4: u = 2 bits at 8b+2j of word 0 (j<4) or 8b+2(j-4) of word 1,
    v = bit 8b+j of word 2, qh = 2u + v."""
    w = hi.view(np.uint32).reshape(K // 32, 3, N)
    out = np.empty((K // 32, 32, N), np.uint8)
    for kk in range(32):
        j, b = kk // 4, kk % 4
        u = (w[:, 0] >> np.uint32(8 * b + 2 * j)) if j < 4 else (w[:, 1] >> np.uint32(8 * b + 2 * (j - 4)))
        v = w[:, 2] >> np.uint32(8 * b + j)
        out[:, kk] = ((u & np.uint32(3)) << np.uint32(1)) | (v & np.uint32(1))
    return out.reshape(K, N)


def decode_lo(lo, K, N):
    """L.lo uint8 [K/64, N/32, 16, 16] -> q & 1 [K, N]: byte (c, nb, g, j) low nibble = column nb*32+j, high nibble =
    column nb*32+j+16; nibble bit i = row c*64 + 4g + i (native/bpts_layout.h)."""
    C, NB = K // 64, N // 32
    lo = lo.reshape(C, NB, 16, 16)
    nib = np.concatenate([lo & 0xF, lo >> 4], axis=3)                 # [c, nb, g, 32 cols]
    bits = np.stack([(nib >> i) & 1 for i in range(4)], axis=3)       # [c, nb, g, i, 32]
    return bits.transpose(0, 2, 3, 1, 4).reshape(K, N).astype(np.uint8)  # [c, g, i, nb, j] -> [k, n]


def ne(a, b):
    """mismatch count, bit-exact (compares raw bytes for floats so -0.0 / NaN payloads count)"""
    if a.shape != b.shape:
        return -1
    if a.dtype.kind == "f":
        ui = {2: np.uint16, 4: np.uint32}[a.dtype.itemsize]
        a, b = a.view(ui), b.view(ui)
    return int(np.count_nonzero(a != b))


def check(a):
    from safetensors import safe_open
    t0 = time.time()
    cb = Cbin(a.cbin)
    bad, rows = 0, 0

    def report(name, n, total, extra=""):
        nonlocal bad, rows
        rows += 1
        ok = n == 0
        bad += not ok
        if a.verbose or not ok:
            print(f"{'match   ' if ok else 'MISMATCH'} {name:32s} {('shape' if n < 0 else n)} / {total} {extra}")

    for e in cb.layout_errors():
        print("LAYOUT", e)
        bad += 1
    pq = safe_open(a.prequant, "np")
    meta = pq.metadata() or {}
    want_had = meta.get("hadamard", "0") == "64"
    got_had = cb.h["config"].get("hadamard")
    print(f"prequant metadata {meta}; cbin config.hadamard={got_had}")
    report("config.hadamard", int(bool(got_had) != want_had), 1)
    if meta.get("bits") != "4":
        report("metadata.bits==4", 1, 1)
    keys = set(pq.keys())
    L = cb.h["config"]["layers"]
    layers = range(L) if not a.layers else [int(x) for x in a.layers.split(",")]
    used = set()
    for i in layers:
        for n, src in PROJ:
            p, name = f"model.layers.{i}.{src}", f"layers.{i}.{n}"
            used |= {p + s for s in (".qweight", ".scales", ".offsets", ".qcodes")}
            qw, s, o = (pq.get_tensor(p + s) for s in (".qweight", ".scales", ".offsets"))
            K, N = qw.shape[0] * 8, qw.shape[1]
            g = K // s.shape[0]
            lin = cb.h["linears"].get(name, {})
            hdr = {"layout": "bpts", "k": K, "n": N, "group": g}
            report(name + " header", sum(lin.get(k) != v for k, v in hdr.items()), len(hdr), "" if not any(
                lin.get(k) != v for k, v in hdr.items()) else f"{lin} vs {hdr}")
            q = unpack_w4(qw)
            del qw
            hi = cb.get(name + ".hi")
            if list(hi.shape) != [K // 32 * 3, N]:
                report(name + ".codes", -1, K * N, f"hi shape {list(hi.shape)}")
            else:
                qd = decode_hi(hi, K, N) << 1
                qd |= decode_lo(cb.get(name + ".lo"), K, N)
                report(name + ".codes", ne(q, qd), K * N)
                del qd
            del q
            report(name + ".scales", ne(s, np.asarray(cb.get(name + ".scales"))), s.size)
            report(name + ".offsets", ne(o, np.asarray(cb.get(name + ".offsets"))), o.size)
            cs = np.repeat(s.astype(np.float32), g // 64, axis=0)
            report(name + ".cs", ne(cs, np.asarray(cb.get(name + ".cs"))), cs.size)
    if not a.layers:
        extra = sorted(keys - used)
        print(f"prequant tensors not consumed by the converter: {extra if extra else 'none'}")
        if extra:
            report("unconsumed prequant tensors", len(extra), len(keys))
    if a.model:
        from safetensors import safe_open as so
        ix = os.path.join(a.model, "model.safetensors.index.json")
        wm = json.load(open(ix))["weight_map"] if os.path.exists(ix) else None
        handles = {}

        def hf(n):
            f = os.path.join(a.model, wm[n] if wm else "model.safetensors")
            if f not in handles:
                handles[f] = so(f, "pt", device="cpu")
            return handles[f].get_tensor(n).half().numpy()

        names = wm.keys() if wm else so(os.path.join(a.model, "model.safetensors"), "pt").keys()
        pairs = [("embed", "model.embed_tokens.weight"), ("final_norm", "model.norm.weight")] if not a.layers else []
        for i in layers:
            pairs += [(f"layers.{i}.in_norm", f"model.layers.{i}.input_layernorm.weight"),
                      (f"layers.{i}.post_norm", f"model.layers.{i}.post_attention_layernorm.weight")]
            for n, src in PROJ:
                b = f"model.layers.{i}.{src}.bias"
                has = b in names
                if cb.h["linears"].get(f"layers.{i}.{n}", {}).get("has_bias") != has or (f"layers.{i}.{n}.bias" in cb.t) != has:
                    report(f"layers.{i}.{n}.has_bias", 1, 1)
                if has:
                    pairs.append((f"layers.{i}.{n}.bias", b))
        for cn, hn in pairs:
            x = hf(hn)
            report(cn, ne(x, np.asarray(cb.get(cn))) if cn in cb.t else -1, x.size)
            del x
    print(f"{rows} checks, {bad} failing; {time.time() - t0:.1f} s")
    return 0 if bad == 0 else 1


def diff(a):
    A, B = Cbin(a.a), Cbin(a.b)
    print(f"sizes: {a.a} {A.size} B, {a.b} {B.size} B (delta {B.size - A.size:+d})")
    print(f"data base: {A.base} vs {B.base}")
    nd = 0
    for name in sorted(set(A.t) | set(B.t)):
        ea, eb = A.t.get(name), B.t.get(name)
        if ea is None or eb is None:
            print(f"{'only in A' if eb is None else 'only in B'}: {name} {ea or eb}")
            nd += 1
            continue
        d = [f"{k}: {ea[k]} -> {eb[k]}" for k in ("shape", "dtype", "offset", "nbytes") if ea[k] != eb[k]]
        if d:
            print(f"{name}: " + "; ".join(d))
            nd += 1
    for sec in ("config", "linears"):
        ka, kb = A.h.get(sec, {}), B.h.get(sec, {})
        for k in sorted(set(ka) | set(kb)):
            if ka.get(k) != kb.get(k):
                print(f"{sec}.{k}: {ka.get(k)} -> {kb.get(k)}")
                nd += 1
    print(f"{len(A.t)} vs {len(B.t)} tensors, {nd} differences")
    return 0 if nd == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check")
    c.add_argument("prequant")
    c.add_argument("cbin")
    c.add_argument("--model", default=None, help="HF dir: also check the copied norms / bias / embed")
    c.add_argument("--layers", default=None, help="comma list of layers (subset run)")
    c.add_argument("-v", "--verbose", action="store_true")
    d = sp.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    a = ap.parse_args()
    sys.exit(check(a) if a.cmd == "check" else diff(a))


if __name__ == "__main__":
    main()
