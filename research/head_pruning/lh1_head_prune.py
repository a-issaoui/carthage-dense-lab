"""LH1 (BACKLOG, expected to FAIL): can an exact pruned argmax skip most of the LM head?

Offline study, never during timing. Real final hidden states of Qwen3-0.6B (W4 head, gptq-had-v8-head4) on WikiText-2
token windows, dumped by `carthage-native dump`; the head is decoded from the .cbin exactly as the GEMV reads it
(qweight [K/8][N] words; word r holds k = 8r..8r+3 in the low nibbles and 8r+4..8r+7 in the high nibbles; w = s*q + o
per 64-wide group). The engine runs the head WITHOUT the Hadamard rotation (norm_quant(final_norm_, false)), so the
plain basis is the head's basis.

Per position and prefix fraction f (first m = f*K input dims, the order the [K/8][N] layout streams them):
  bound_i = W_i[:m] . h[:m] + ||W_i[m:]|| * ||h[m:]||   (Cauchy-Schwarz on the tail)
  row i is certified out iff bound_i < the exact top logit (optimistic: the best a real scheme could know).
Bytes of a pruned pass: the prefix for all rows (contiguous) + the tail of every 32-byte sector (8 adjacent rows)
holding a survivor + the tail norms (4 B / row); scales / offsets counted the same way.

Kill rule (BACKLOG LH1, written before this run): KILL PERMANENTLY unless some f <= 0.8 certifies at least half the
rows out (median over positions) AND the pruned pass reads > ~10% fewer head bytes.

  python3 tools/lh1_head_prune.py CBIN DUMP_DIR OUT.md
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np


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

    qw = arr("lm_head.qweight", np.uint32)  # [K/8, N]
    sc = arr("lm_head.scales", np.float16).astype(np.float32)  # [K/G, N]
    of = arr("lm_head.offsets", np.float16).astype(np.float32)
    norm = arr("final_norm", np.float16).astype(np.float32)
    W = np.empty((N, K), np.float32)
    for r in range(K // 8):
        w = qw[r]
        g = (8 * r) // G
        for b in range(4):
            lo = (w >> (8 * b)) & 0xF
            hi = (w >> (8 * b + 4)) & 0xF
            W[:, 8 * r + b] = sc[g] * lo + of[g]
            W[:, 8 * r + 4 + b] = sc[g] * hi + of[g]
    return W, norm, h["config"], {"qweight": qw.nbytes, "sc_of": sc.nbytes // 2 + of.nbytes // 2, "N": N, "K": K}


def final_states(dump, H, V, n_ids, chunk=16):
    """carthage-native dump (prefill in chunks of 16 rows): per chunk, every dump_x block [rows, H] fp16; then V fp32
    logits of the last token. Returns the final pre-norm state of every position (the last block of each chunk)."""
    raw = Path(dump).read_bytes()
    lg = np.frombuffer(raw[len(raw) - 4 * V:], np.float32)
    x = np.frombuffer(raw[: len(raw) - 4 * V], np.float16)
    assert n_ids % chunk == 0 and x.size % (n_ids * H) == 0, (x.size, n_ids)
    blocks = x.size // (n_ids * H)
    x = x.reshape(n_ids // chunk, blocks, chunk, H)
    return x[:, -1].reshape(n_ids, H), lg


def rms(x, w, eps):
    xf = x.astype(np.float32)
    y = xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + eps)
    return (y.astype(np.float16).astype(np.float32) * w).astype(np.float16).astype(np.float32)


def main(cbin, dump_dir, out):
    W, norm, cfg, nb = load_head(cbin)
    N, K = W.shape
    S = int(json.loads(Path(dump_dir, "meta.json").read_text())["rows"])
    FR = [0.25, 0.5, 0.75, 0.8, 0.9, 0.95]
    tails = {f: np.linalg.norm(W[:, int(f * K):], axis=1) for f in FR}
    res = {f: {"out": [], "bytes": [], "out_r": [], "bytes_r": [], "out_c": [], "bytes_c": []} for f in FR}
    tailmass = {f: [] for f in FR}
    zs, check = [], []
    for dump in sorted(Path(dump_dir).glob("*.bin")):
        xf, lg = final_states(dump, K, N, S)
        h = rms(xf, norm, cfg["eps"])
        Z = h @ W.T  # [S, N]
        check.append(int(np.argmax(Z[-1])) == int(np.argmax(lg)))
        tops = Z.max(1)
        zs += list((tops - Z.mean(1)) / Z.std(1))
        total = nb["qweight"] + nb["sc_of"]
        for f in FR:
            m = int(f * K)
            P = h[:, :m] @ W[:, :m].T  # [S, N] prefix dots (one slice per dump)
            bound = P + np.linalg.norm(h[:, m:], axis=1)[:, None] * tails[f][None, :]
            surv = bound >= tops[:, None]
            res[f]["out"] += list(1 - surv.mean(1))
            sect = surv.reshape(S, -1, 8).any(2).mean(1)
            res[f]["bytes"] += list(1 - (f * total + (1 - f) * total * sect + 4 * N) / total)
            # REALISTIC threshold (computable from the same prefix pass): the best LOWER bound of any row
            hn = np.linalg.norm(h[:, m:], axis=1)[:, None] * tails[f][None, :]
            lb = (P - hn).max(1)
            surv_r = bound >= lb[:, None]
            res[f]["out_r"] += list(1 - surv_r.mean(1))
            sect_r = surv_r.reshape(S, -1, 8).any(2).mean(1)
            res[f]["bytes_r"] += list(1 - (f * total + (1 - f) * total * sect_r + 4 * N) / total)
            # threshold C (implementable, exact): the full logit of the 8 rows with the largest prefix dot (their
            # tails are 8 extra rows read), then certify against the largest of those real logits
            cand = np.argpartition(-P, 8, axis=1)[:, :8]
            thr = np.take_along_axis(Z, cand, 1).max(1)
            surv_c = bound >= thr[:, None]
            res[f]["out_c"] += list(1 - surv_c.mean(1))
            sect_c = surv_c.reshape(S, -1, 8).any(2).mean(1)
            res[f]["bytes_c"] += list(1 - (f * total + (1 - f) * total * sect_c + 4 * N + 8 * 32 * (K // 8)) / total)
            tailmass[f] += list((np.linalg.norm(h[:, m:], axis=1) / np.linalg.norm(h, axis=1)) ** 2)
    lines = [f"# LH1 pruned-argmax study ({Path(cbin).name})", "",
             f"positions: {len(zs)} (WikiText-2 windows, {S} rows each); argmax of the decoded head == engine logits "
             f"argmax on {sum(check)}/{len(check)} dumps (last row)", "",
             f"winner z-score: median {np.median(zs):.2f}, p10 {np.percentile(zs, 10):.2f}, p90 {np.percentile(zs, 90):.2f}", "",
             "Threshold A = the exact top logit (optimistic); B = the best lower bound from the prefix pass itself "
             "(max_i prefix_i - tail bound_i: what a one-pass kernel can know); C = the largest FULL logit of the 8 rows with the largest prefix dot (exact, implementable as a third small stage). Tail mass = ||h[m:]||^2 / ||h||^2.", "",
             "| prefix f | tail mass (median) | A: rows out (median / p10) | A: bytes saved (median / p10) "
             "| B: rows out | B: bytes saved | C: rows out | C: bytes saved |", "|---|---|---|---|---|---|---|---|"]
    passed = False
    for f in FR:
        o, b = np.array(res[f]["out"]), np.array(res[f]["bytes"])
        o2, b2 = np.array(res[f]["out_r"]), np.array(res[f]["bytes_r"])
        q = lambda a: f"{np.median(a):.1%} / {np.percentile(a, 10):.1%}"
        o3, b3 = np.array(res[f]["out_c"]), np.array(res[f]["bytes_c"])
        lines.append(f"| {f:.2f} | {np.median(tailmass[f]):.1%} | {q(o)} | {q(b)} | {q(o2)} | {q(b2)} | {q(o3)} | {q(b3)} |")
        # the rule did not name a threshold; A is an oracle, so it is applied to the best IMPLEMENTABLE one (B or C)
        passed |= f <= 0.8 and max(np.median(o2), np.median(o3)) >= 0.5 and max(np.median(b2), np.median(b3)) > 0.10
    lines += ["", f"Kill rule on the best implementable threshold, B or C (some f <= 0.8 with median >= 50% rows out AND > 10% head bytes saved): "
              f"{'SURVIVES' if passed else 'KILL'}"]
    Path(out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:4])
