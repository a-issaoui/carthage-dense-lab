"""N1: the dense engine with a CARTHAGE_ROPE_TABLE sidecar (tools/rope_extend.py). (1) Below the stored table's rows
(8,192 / 4,096), an engine at max_len = the native length with the sidecar gives bit-identical prefill logits and greedy
tokens to the engine at max_len = the stored rows without it. (2) Beyond them it loads, prefills and decodes greedily.
Needs the GPU; run under tools/measuring_lock.py run --.
  python3 research/n1/sidecar_identity.py CBIN SIDECAR NATIVE_LEN TOKENIZER_DIR OUT.txt
"""
import hashlib
import os
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime import native_dense  # noqa: E402
from runtime.native_tokenizer import NativeTokenizer  # noqa: E402


def rows(cbin):
    import json
    with open(cbin, "rb") as f:
        f.read(8)
        h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return h["tensors"]["rope_cos"]["shape"][0]


def run(cbin, max_len, sidecar, prompts, steps):
    if sidecar:
        os.environ["CARTHAGE_ROPE_TABLE"] = sidecar
    else:
        os.environ.pop("CARTHAGE_ROPE_TABLE", None)
    e = native_dense.NativeDense(cbin, max_len=max_len)
    try:
        out = []
        for p in prompts:
            t0 = time.time()
            _, toks, lg = e.debug_generate(p, steps)
            out.append((toks, hashlib.sha256(lg).hexdigest()[:16], time.time() - t0))
        return out
    finally:
        e.close()
        os.environ.pop("CARTHAGE_ROPE_TABLE", None)


def main(cbin, sidecar, native, tok_dir, out_path):
    n0, native = rows(cbin), int(native)
    text = open(ROOT / "data/wikitext2-test.raw").read() + open(ROOT / "data/carthage-source-eval.raw").read()
    tok = NativeTokenizer(tok_dir)
    ids = tok.encode(text)
    lines = [f"{cbin}: stored rows {n0}, native {native}, sidecar {sidecar}"]
    steps = 24
    short = [ids[:n] for n in (17, 1000, n0 // 2, n0 - steps - 1)]
    a = run(cbin, n0, None, short, steps)
    b = run(cbin, native, sidecar, short, steps)
    same = all(x[0] == y[0] and x[1] == y[1] for x, y in zip(a, b, strict=True))
    for p, x, y in zip(short, a, b, strict=True):
        lines.append(f"  len {len(p):>6}: tokens {'==' if x[0] == y[0] else '!='}, logits sha {x[1]} vs {y[1]}")
    lines.append(f"(1) below {n0}: {'IDENTICAL' if same else 'DIFFER'}")
    long = [ids[:n] for n in (n0 + 7, native // 2, native - steps - 1)]
    c = run(cbin, native, sidecar, long, steps)
    for p, x in zip(long, c, strict=True):
        lines.append(f"  len {len(p):>6}: {steps} greedy tokens in {x[2]:.1f} s: {tok.decode(x[0])!r}")
    lines.append(f"(2) beyond {n0}: loads, prefills and decodes to position {native - 1}")
    open(out_path, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main(*sys.argv[1:6])
