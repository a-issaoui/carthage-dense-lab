"""(6) certified vocabulary head, CPU re-screen on the CURRENT 0.6B head (qwen3-0.6b-c4a5 = production W4 g256 head) with
the LH1 dumps (research/head_pruning/dumps: real final states of Qwen3-0.6B, 3 WikiText-2 windows x 256 positions, from
the older gptq-had-v8-head4 body; the head input is RMSNorm(x) * final_norm in the plain basis).

New question vs LH1: does an offline ENERGY PERMUTATION of the head's input dims (chosen on window w0 only, evaluated on
w1 and w2) move the Cauchy-Schwarz cut below f = 0.75?  bound_i = W_i[P[:m]] . h[P[:m]] + ||W_i[P[m:]]|| * ||h[P[m:]]||.
Threshold C (implementable, exact): the largest full logit of the 8 rows with the largest prefix dot.
Bytes of a pruned pass (fraction of the head's code+metadata bytes): f (prefix, all rows) + survivors' tails read as
contiguous rows from a second row-major copy (no sector amplification: optimistic) + 4 B / row tail norm + the 8
candidate rows.  Ceiling only: no prefix-partials writes, no bound pass, no launch cost (LH1b measured those to exceed
the saving on the GPU).
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

R = "/home/anarchy/Dev/nvidia/"


def load_head(cbin):
    with open(cbin, "rb") as f:
        assert f.read(8) == b"CBIN0001"
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    off = 16 + n
    off += (256 - off % 256) % 256
    t, li = h["tensors"], h["linears"]["lm_head"]
    assert li["bits"] == 4 and li["has_offsets"] and not li["has_bias"], li
    N, K, G = li["n"], li["k"], li["group"]
    mm = np.memmap(cbin, dtype=np.uint8, mode="r")

    def arr(name, dt):
        e = t[name]
        return np.frombuffer(mm[off + e["offset"]: off + e["offset"] + e["nbytes"]], dtype=dt).reshape(e["shape"])

    qw = arr("lm_head.qweight", np.uint32)
    sc = arr("lm_head.scales", np.float16).astype(np.float32)
    of = arr("lm_head.offsets", np.float16).astype(np.float32)
    norm = arr("final_norm", np.float16).astype(np.float32)
    W = np.empty((N, K), np.float32)
    for r in range(K // 8):
        w = qw[r]
        g = (8 * r) // G
        for b in range(4):
            W[:, 8 * r + b] = sc[g] * ((w >> (8 * b)) & 0xF) + of[g]
            W[:, 8 * r + 4 + b] = sc[g] * ((w >> (8 * b + 4)) & 0xF) + of[g]
    return W, norm, h["config"]


def final_states(dump, H, V, n_ids, chunk=16):
    raw = Path(dump).read_bytes()
    lg = np.frombuffer(raw[len(raw) - 4 * V:], np.float32)
    x = np.frombuffer(raw[: len(raw) - 4 * V], np.float16)
    blocks = x.size // (n_ids * H)
    x = x.reshape(n_ids // chunk, blocks, chunk, H)
    return x[:, -1].reshape(n_ids, H), lg


def rms(x, w, eps):
    xf = x.astype(np.float32)
    y = xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + eps)
    return (y.astype(np.float16).astype(np.float32) * w).astype(np.float16).astype(np.float32)


def main():
    W, norm, cfg = load_head(R + "models/cbin/qwen3-0.6b-c4a5.cbin")
    N, K = W.shape
    S = int(json.loads(Path(R + "research/head_pruning/dumps/meta.json").read_text())["rows"])
    hs, checks = [], []
    for d in sorted(Path(R + "research/head_pruning/dumps").glob("w*.bin")):
        x, lg = final_states(d, K, N, S)
        h = rms(x, norm, cfg["eps"])
        hs.append(h)
        checks.append((int(np.argmax(h[-1] @ W.T)), int(np.argmax(lg))))
    print("argmax(c4a5 head on dumped state) vs dumped engine argmax (old head), last rows:", checks)
    energy = (hs[0] ** 2).mean(0)                     # calibration: window w0 only
    perms = {"original": np.arange(K), "energy-desc(w0)": np.argsort(-energy)}
    out = {}
    for pname, P in perms.items():
        Wp = W[:, P]
        tailn = {}
        for f in (0.25, 0.4, 0.5, 0.6, 0.75, 0.8):
            m = int(f * K)
            tailn[f] = np.linalg.norm(Wp[:, m:], axis=1)
        res = {}
        for f in tailn:
            m = int(f * K)
            outs, bys, tms = [], [], []
            for h in hs[1:]:                          # held-out windows w1, w2
                hp = h[:, P]
                Z = hp @ Wp.T
                Pd = hp[:, :m] @ Wp[:, :m].T
                hn = np.linalg.norm(hp[:, m:], axis=1)
                bound = Pd + hn[:, None] * tailn[f][None, :]
                cand = np.argpartition(-Pd, 8, axis=1)[:, :8]
                thr = np.take_along_axis(Z, cand, 1).max(1)
                surv = bound >= thr[:, None]
                # exactness of the rule on this data: the true argmax must survive
                assert np.all(surv[np.arange(len(h)), Z.argmax(1)])
                frac = surv.mean(1)
                outs += list(1 - frac)
                bys += list(1 - (f + (1 - f) * frac + 4 / (K / 2) + 8 / N))
                tms += list(hn ** 2 / (np.linalg.norm(hp, axis=1) ** 2))
            res[f] = {"tail_mass_med": float(np.median(tms)), "rows_out_med": float(np.median(outs)),
                      "rows_out_p10": float(np.percentile(outs, 10)), "head_bytes_saved_med": float(np.median(bys)),
                      "head_bytes_saved_p10": float(np.percentile(bys, 10))}
            print(f"{pname:16s} f={f:.2f} tail mass {res[f]['tail_mass_med']:.3f}  rows out med {res[f]['rows_out_med']:.3f}"
                  f" p10 {res[f]['rows_out_p10']:.3f}  head bytes saved med {res[f]['head_bytes_saved_med']:+.3f}"
                  f" p10 {res[f]['head_bytes_saved_p10']:+.3f}", flush=True)
        out[pname] = res
    json.dump({"checks": checks, "res": {k: {str(f): v for f, v in r.items()} for k, r in out.items()}},
              open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
