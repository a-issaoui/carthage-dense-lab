#!/usr/bin/env python3
"""CPU-only entropy measurement of the stored integer codes of a .cbin (read-only mmap).

Per linear: order-0 entropy, per-group plug-in entropy (oracle), adaptive KT / Laplace (=two-part enumerative) code
length per tile (64-group, 64k x 4n = 256-weight tile, 64k x 64n = 4096-weight tile), static per-category Huffman,
order-1 conditional entropies (along k, along n), and scale/offset fp16 metadata entropy.
"""
from __future__ import annotations

import heapq
import json
import math
import struct
import sys
from collections import defaultdict

import numpy as np
from scipy.special import gammaln

W4_SLOT = np.array([0, 2, 4, 6, 1, 3, 5, 7])  # k-offset j stored at nibble slot W4_SLOT[j]
LN2 = math.log(2.0)


def load(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"CBIN0001"
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    base = (16 + n + 255) // 256 * 256
    return h, mm, base


def raw(h, mm, base, name, dt):
    t = h["tensors"][name]
    return np.asarray(mm[base + t["offset"]: base + t["offset"] + t["nbytes"]]).view(dt).reshape(t["shape"])


def codes_of(h, mm, base, name):
    """Returns (codes uint8 [K, N] in natural k order, levels)."""
    L = h["linears"][name]
    bits, K, N = L["bits"], L["k"], L["n"]
    qw = raw(h, mm, base, name + ".qweight", np.uint32)
    if bits == 8:
        q = qw.view(np.int8).reshape(K // 4, N, 4).transpose(0, 2, 1).reshape(K, N)
        return (q.astype(np.int16) + 128).astype(np.uint8), 256
    out = np.empty((K // 8, 8, N), np.uint8)
    for j in range(8):
        out[:, j, :] = (qw >> np.uint32(4 * W4_SLOT[j])) & np.uint32(15)
    q = out.reshape(K, N)
    if bits == 4:
        return q, 16
    hb = bits - 4
    hw, per = (4 if hb == 2 else 2), 32 // hb // 4
    qh = raw(h, mm, base, name + ".qhigh", np.uint32)
    R = qh.shape[0]
    w = qh.reshape(R // hw, hw, 1, 1, N)
    shift = (8 * np.arange(4).reshape(1, 1, 1, 4, 1) + hb * np.arange(per).reshape(1, 1, per, 1, 1)).astype(np.uint32)
    hi = ((w >> shift) & np.uint32(2 ** hb - 1)).reshape(R // hw * 64, N).astype(np.uint8)
    return q | (hi << 4), 2 ** bits


def ent_bits_from_counts(c):
    """Sum over rows of n*H_plugin (bits); c [rows, L] int."""
    c = c.astype(np.float64)
    n = c.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(c > 0, c * np.log2(c), 0.0).sum(1)
    nl = np.where(n > 0, n * np.log2(np.maximum(n, 1)), 0.0)
    return float((nl - t).sum())


def kt_bits(c, L):
    """Sum over rows of the Krichevsky-Trofimov adaptive code length (bits)."""
    c = c.astype(np.float64)
    n = c.sum(1)
    v = gammaln(L / 2) - gammaln(n + L / 2) + (gammaln(c + 0.5) - gammaln(0.5)).sum(1)
    return float(-(v.sum()) / LN2)


def laplace_bits(c, L):
    """Sum over rows of the Laplace (add-one) adaptive code length = two-part enumerative code
    log2 C(n+L-1, L-1) + log2 multinomial (the exact cost of sending each tile's own histogram, then its codes)."""
    c = c.astype(np.float64)
    n = c.sum(1)
    v = gammaln(L) - gammaln(n + L) + gammaln(c + 1).sum(1)
    return float(-(v.sum()) / LN2)


def tile_counts(q, L, tk, tn):
    """q [K, N] -> per-tile histograms [tiles, L] for tiles of tk (along k) x tn (along n)."""
    K, N = q.shape
    t = q.reshape(K // tk, tk, N // tn, tn).transpose(0, 2, 1, 3).reshape(-1, tk * tn).astype(np.int64)
    rows = t.shape[0]
    idx = (np.arange(rows, dtype=np.int64)[:, None] * L + t).ravel()
    return np.bincount(idx, minlength=rows * L).reshape(rows, L)


def huffman_lengths(hist):
    items = [(int(c), i, None) for i, c in enumerate(hist) if c > 0]
    if len(items) == 1:
        return {items[0][1]: 1}
    heap = [(c, i, [i]) for c, i, _ in items]
    heapq.heapify(heap)
    depth = defaultdict(int)
    uid = len(hist)
    while len(heap) > 1:
        c1, _, s1 = heapq.heappop(heap)
        c2, _, s2 = heapq.heappop(heap)
        for s in s1 + s2:
            depth[s] += 1
        heapq.heappush(heap, (c1 + c2, uid, s1 + s2))
        uid += 1
    return depth


def H(hist):
    p = np.asarray(hist, np.float64)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def category(name):
    return name if name in ("lm_head", "embed") else name.rsplit(".", 1)[-1]


def main():
    path, out = sys.argv[1], sys.argv[2]
    h, mm, base = load(path)
    cats = defaultdict(lambda: defaultdict(float))
    hists = {}
    joint_k = {}
    joint_n = {}
    meta_hist = defaultdict(lambda: np.zeros(65536, np.int64))
    meta_vals = defaultdict(int)
    for name, Ld in h["linears"].items():
        c = f"{category(name)}/w{h['linears'][name]['bits']}"
        q, L = codes_of(h, mm, base, name)
        K, N = q.shape
        g = Ld["group"]
        d = cats[c]
        d["weights"] += K * N
        d["bits"] = Ld["bits"]
        d["group"] = g
        d["levels"] = L
        d["stored_code_bits"] += K * N * Ld["bits"]
        d["stored_meta_bits"] += (K // g) * N * 16 * (2 if Ld["has_offsets"] else 1)
        hist = np.bincount(q.ravel(), minlength=L).astype(np.int64)
        hists[c] = hists.get(c, np.zeros(L, np.int64)) + hist
        d["tensor_H0_bits"] += K * N * H(hist)
        # chunk over columns to bound memory
        step = max(64, (1 << 22) // K // 64 * 64)
        for n0 in range(0, N, step):
            qs = q[:, n0:n0 + step]
            ns = qs.shape[1]
            cg = tile_counts(qs, L, g, 1)                      # one quantisation group (g codes, 1 column)
            d["group_plugin_bits"] += ent_bits_from_counts(cg)
            d["group_kt_bits"] += kt_bits(cg, L)
            d["group_laplace_bits"] += laplace_bits(cg, L)
            if ns % 4 == 0:
                c4 = tile_counts(qs, L, 64, 4)                 # 256-weight tile
                d["t256_plugin_bits"] += ent_bits_from_counts(c4)
                d["t256_laplace_bits"] += laplace_bits(c4, L)
                d["t256_kt_bits"] += kt_bits(c4, L)
                d["t256_tiles"] += c4.shape[0]
            if ns % 64 == 0:
                c64 = tile_counts(qs, L, 64, 64)               # 4096-weight tile
                d["t4096_plugin_bits"] += ent_bits_from_counts(c64)
                d["t4096_laplace_bits"] += laplace_bits(c64, L)
                d["t4096_kt_bits"] += kt_bits(c64, L)
                d["t4096_tiles"] += c64.shape[0]
            if L <= 256:
                a = qs[:-1, :].astype(np.int64) * L + qs[1:, :]   # along k (same output column)
                jk = np.bincount(a.ravel(), minlength=L * L)
                joint_k[c] = joint_k.get(c, 0) + jk
                if ns > 1:
                    b = qs[:, :-1].astype(np.int64) * L + qs[:, 1:]  # along n (same input index)
                    jn = np.bincount(b.ravel(), minlength=L * L)
                    joint_n[c] = joint_n.get(c, 0) + jn
        for s in ("scales", "offsets"):
            nm = f"{name}.{s}"
            if nm in h["tensors"]:
                v = raw(h, mm, base, nm, np.uint16).ravel()
                meta_hist[(c, s)] += np.bincount(v, minlength=65536)
                meta_vals[(c, s)] += v.size
        del q
        print(name, flush=True)

    res = {"model": path, "categories": {}}
    for c, d in cats.items():
        W = d["weights"]
        L = int(d["levels"])
        hist = hists[c]
        lens = huffman_lengths(hist)
        huff = sum(hist[i] * lens[i] for i in lens) / hist.sum()

        def condH(j):
            j = np.asarray(j, np.float64).reshape(L, L)
            return H(j.ravel()) - H(j.sum(1))
        row = {
            "weights": int(W), "bits": d["bits"], "group": d["group"], "levels": L,
            "stored_code_bpw": d["stored_code_bits"] / W,
            "stored_meta_bpw": d["stored_meta_bits"] / W,
            "H0_category_bpw": H(hist),
            "H0_per_tensor_bpw": d["tensor_H0_bits"] / W,
            "huffman_static_category_bpw": float(huff),
            "group_plugin_bpw (oracle, table free)": d["group_plugin_bits"] / W,
            "group_kt_adaptive_bpw": d["group_kt_bits"] / W,
            "group_laplace_two_part_bpw": d["group_laplace_bits"] / W,
        }
        if d["t256_tiles"]:
            n256 = d["t256_tiles"] * 256
            row["t256_plugin_bpw"] = d["t256_plugin_bits"] / n256
            row["t256_laplace_two_part_bpw"] = d["t256_laplace_bits"] / n256
            row["t256_kt_bpw"] = d["t256_kt_bits"] / n256
        if d["t4096_tiles"]:
            n4096 = d["t4096_tiles"] * 4096
            row["t4096_plugin_bpw"] = d["t4096_plugin_bits"] / n4096
            row["t4096_laplace_two_part_bpw"] = d["t4096_laplace_bits"] / n4096
            row["t4096_kt_bpw"] = d["t4096_kt_bits"] / n4096
            row["t4096_cover"] = n4096 / W
        if c in joint_k:
            row["H_given_prev_k_bpw"] = condH(joint_k[c])
        if c in joint_n:
            row["H_given_prev_n_bpw"] = condH(joint_n[c])
        meta = {}
        for (cc, s), mh in meta_hist.items():
            if cc == c:
                meta[s] = {"values": int(meta_vals[(cc, s)]), "H0_bits_per_value": H(mh),
                           "distinct": int((mh > 0).sum())}
        row["meta"] = meta
        row["meta_H0_bpw"] = sum(m["H0_bits_per_value"] * m["values"] for m in meta.values()) / W
        row["histogram"] = hist.tolist()
        res["categories"][c] = row
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({c: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                          if k not in ("histogram", "meta")} for c, r in res["categories"].items()}, indent=1))


if __name__ == "__main__":
    main()
