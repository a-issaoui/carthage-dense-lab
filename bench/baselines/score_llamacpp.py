"""llama.cpp SCORE path (PROTOCOL.md section 5): llama-perplexity -c 512 --chunks 40 with --kl-divergence-base, whose
file stores the chunk tokens and the second-half log-probabilities (uint16, 16-nat window: a target below the window
is clipped, so the per-token "nll" runs low). The unclipped per-chunk NLL comes from llama-perplexity's own running
estimates ("chunk_nll"; added 2026-10-27).

Checks that the tokens equal the reference chunks (first token of a chunk: llama.cpp overwrites it with BOS when the
vocabulary adds BOS, and the file keeps the original), then recomputes the perplexity per-token.

Usage: python3 score_llamacpp.py BIN_DIR GGUF CELL OUT.json [extra llama-perplexity args...]

Copied 2026-10-26 from the historical tree's bench/phase3/score_llamacpp.py (/home/anarchy/Dev/gpu @ deea3db); paths adapted.
"""
import json
import math
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

from common import CHUNK, FIRST, N_CHUNKS, file_sha, manifest, text_of


def running_chunk_nll(log, n_chunk):
    """Per-chunk mean NLL from llama-perplexity's running estimates "[k]PPL" (cumulative over chunks 1..k, every chunk
    scores the same number of tokens): k ln P_k - (k - 1) ln P_(k-1). Unclipped, unlike the uint16 KL-base file, and
    exact up to the printed 4 decimals (about 1e-4 nats per chunk; the mean telescopes to ln P_n)."""
    p = [(int(k), float(v)) for k, v in re.findall(r"\[(\d+)\]([0-9]+\.[0-9]+)", log)]
    if [k for k, _ in p] != list(range(1, n_chunk + 1)):
        raise SystemExit(f"llama-perplexity printed {len(p)} running estimates, expected chunks 1..{n_chunk}")
    cum = [0.0] + [k * math.log(v) for k, v in p]
    return [b - a for a, b in zip(cum, cum[1:], strict=False)]


def main():
    bindir, gguf, cell, out = sys.argv[1:5]
    extra = sys.argv[5:]
    man = manifest(cell)
    text, want = text_of(cell)
    if file_sha(text) != want or man["wikitext_sha256"] != want:  # the text llama-perplexity reads is the reference's
        raise SystemExit(f"{text}: not the text of cell {cell}'s reference")
    # about 3.1 GB of uint16 logits (151,936-token vocabulary): the system temp directory, deleted on every exit
    tmp = os.path.join(tempfile.gettempdir(), f"carthage_kl_{cell}_{os.getpid()}.bin")
    cmd = [os.path.join(bindir, "llama-perplexity"), "-m", gguf, "-f", str(text), "-c", str(CHUNK), "--chunks",
           str(N_CHUNKS), "-b", "512", "--kl-divergence-base", tmp] + (extra or ["-ngl", "99"])
    try:
        main_scored(cmd, tmp, gguf, cell, out, man)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)  # also after a failed run: the logits file is about 3.1 GB


def main_scored(cmd, tmp, gguf, cell, out, man):
    r = subprocess.run(cmd, capture_output=True, text=True)
    log = r.stdout + r.stderr
    m = re.search(r"Final estimate: PPL = ([0-9.]+)", log)
    if r.returncode or not m:
        raise SystemExit(f"llama-perplexity failed rc={r.returncode}: {log[-800:]}")
    native_ppl = float(m.group(1))
    chunk_nll = running_chunk_nll(log, N_CHUNKS)
    if abs(math.exp(sum(chunk_nll) / N_CHUNKS) / native_ppl - 1) > 1e-4:
        raise SystemExit("running estimates disagree with the final one")
    with open(tmp, "rb") as f:
        if f.read(8) != b"_logits_":
            raise SystemExit("bad logits file")
        n_ctx, n_vocab, n_chunk = np.frombuffer(f.read(12), dtype=np.int32)
        toks = np.frombuffer(f.read(4 * n_chunk * n_ctx), dtype=np.int32).reshape(n_chunk, n_ctx)
        nv = 2 * ((n_vocab + 1) // 2) + 4
        rows = n_ctx - 1 - FIRST
        nll, clipped, mism = [], 0, []
        for c in range(n_chunk):
            ref = man["chunks"][c]
            first_ok = man["bos"] is not None or int(toks[c, 0]) == ref[0]  # BOS overwrite only when the vocab adds BOS
            if toks[c, 1:].tolist() != ref[1:] or not first_ok:
                mism.append(c)
            blk = np.frombuffer(f.read(2 * rows * nv), dtype=np.uint16).reshape(rows, nv)
            hdr = blk[:, :4].copy().view(np.float32)  # scale, min_log_prob per row
            for i in range(rows):
                t = ref[FIRST + 1 + i]
                q = int(blk[i, 4 + t])
                clipped += q == 0
                nll.append(-(hdr[i, 1] + hdr[i, 0] * q))
    ppl = math.exp(float(np.mean(nll)))
    # round-2 H7: the number is bound to the bytes that produced it, not to paths that can be replaced
    res = {"cell": cell, "gguf": gguf, "gguf_sha256": file_sha(gguf), "scorer_sha256": file_sha(cmd[0]), "cmd": cmd,
           "native_ppl": native_ppl, "harness_ppl": ppl,
           "scored": len(nll), "token_mismatch_chunks": mism, "clipped_targets": int(clipped),
           "n_ctx": int(n_ctx), "n_chunk": int(n_chunk), "validated": not mism and len(nll) == N_CHUNKS * (CHUNK - 1 - FIRST),
           "ref_ppl": man["ppl"], "band_ppl": native_ppl, "nll": [float(v) for v in nll],
           # unclipped per-chunk mean NLL (the tier comparisons use it; "nll" runs low by the clipped targets)
           "chunk_nll": chunk_nll}
    json.dump(res, open(out, "w"))
    print(f"{cell}: llama-perplexity {native_ppl:.4f}, harness {ppl:.4f} over {len(nll)}; token-mismatch chunks "
          f"{len(mism)}; clipped {clipped}; reference {man['ppl']:.4f} -> native {100 * (native_ppl / man['ppl'] - 1):+.2f}%"
          " (the band uses the native value; the harness value runs low by the clipped targets)")


if __name__ == "__main__":
    main()
