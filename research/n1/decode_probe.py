"""N1 A1 step 1: one long-context greedy decode for profilers. Loads CBIN at max_len 32,768 with SIDECAR, prefills
N tokens of WikiText-2 and decodes NEW tokens. Needs the GPU; run under tools/measuring_lock.py run --.
  python3 research/n1/decode_probe.py CBIN SIDECAR TOKENIZER_DIR N NEW
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime import native_dense  # noqa: E402
from runtime.native_tokenizer import NativeTokenizer  # noqa: E402


def main(cbin, sidecar, tok_dir, n, new):
    ids = NativeTokenizer(tok_dir).encode(open(ROOT / "data/wikitext2-test.raw").read(), add_special_tokens=False)
    os.environ["CARTHAGE_ROPE_TABLE"] = sidecar
    e = native_dense.NativeDense(cbin, max_len=32768)
    try:
        out = []
        e.stream(ids[:int(n)], int(new), on_token=lambda t: out.append(t) or True)
        print(f"{len(out)} tokens after {n}")
    finally:
        e.close()


if __name__ == "__main__":
    main(*sys.argv[1:6])
