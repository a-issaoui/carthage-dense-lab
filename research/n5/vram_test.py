#!/usr/bin/env python3
"""N5 E52 hypothesis (b): a VRAM bit error (the GTX 1650 has no ECC; X-DET only ever hit the 3B, the model that fills
the high addresses). Fills the free device memory (less a margin) with patterns and verifies them on the GPU, for P
passes: constant 0x00 / 0xFF / 0x55 / 0xAA words, each word's own index (address-dependent), its complement, and a
seeded random pattern (the same each pass, regenerated to verify). GPU: under tools/measuring_lock.py.

  python3 research/n5/vram_test.py PASSES OUT.json [--margin-mib 256]

Writes {"bytes_tested", "passes", "errors", "first_errors": [{pass, pattern, chunk, word, expected, got}]}; exits 1 on
any error."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

CHUNK_MIB = 256  # [stated bound] allocation granule: ~12 chunks span the free address space
SLICE = 4 << 20  # [stated bound] words per fill / verify slice (16 MiB): temporaries stay inside the margin
PATTERNS = ("0x00", "0xFF", "0x55", "0xAA", "index", "~index", "hash")


def pattern(name: str, start: int, n: int) -> torch.Tensor:
    """Words [start, start + n) of a pattern over the whole tested space, as int32 (computed, never stored)."""
    const = {"0x00": 0, "0xFF": -1, "0x55": 0x55555555, "0xAA": -0x55555556}
    if name in const:
        return torch.full((n,), const[name], dtype=torch.int32, device="cuda")
    i = torch.arange(start, start + n, dtype=torch.int64, device="cuda")
    if name == "hash":  # Knuth's multiplicative hash: every bit toggles across neighbouring words
        i = (i * 2654435761) & 0xFFFFFFFF
    elif name == "~index":
        i = ~i & 0xFFFFFFFF
    else:
        i = i & 0xFFFFFFFF
    return (i - ((i >> 31) << 32)).to(torch.int32)  # the unsigned word as its int32 bit pattern


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("passes", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--margin-mib", type=int, default=256, help="left free for the CUDA context and the slice temporaries")
    a = ap.parse_args(argv)
    free, total = torch.cuda.mem_get_info()
    n_chunks = max(1, (free // (1 << 20) - a.margin_mib) // CHUNK_MIB)
    words = CHUNK_MIB * (1 << 20) // 4
    chunks = [torch.empty(words, dtype=torch.int32, device="cuda") for _ in range(n_chunks)]
    errors, first, t0 = 0, [], time.time()
    for p in range(a.passes):
        for name in PATTERNS:
            for c, buf in enumerate(chunks):
                for s in range(0, words, SLICE):
                    buf[s:s + SLICE].copy_(pattern(name, c * words + s, min(SLICE, words - s)))
            torch.cuda.synchronize()
            for c, buf in enumerate(chunks):
                for s in range(0, words, SLICE):
                    n = min(SLICE, words - s)
                    want = pattern(name, c * words + s, n)
                    bad = (buf[s:s + n] != want).nonzero().flatten()
                    if bad.numel():
                        errors += int(bad.numel())
                        for w in bad[:4].tolist():
                            if len(first) < 32:
                                first.append({"pass": p, "pattern": name, "chunk": c, "word": s + w,
                                              "expected": int(want[w]), "got": int(buf[s + w])})
    out = {"device": torch.cuda.get_device_name(0), "free_before_mib": free >> 20, "total_mib": total >> 20,
           "bytes_tested": n_chunks * CHUNK_MIB << 20, "passes": a.passes, "patterns": list(PATTERNS), "errors": errors,
           "first_errors": first, "secs": round(time.time() - t0, 1)}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "first_errors"}))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
