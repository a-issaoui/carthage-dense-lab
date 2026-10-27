#!/usr/bin/env python3
"""ISO1 bits per weight, one definition for every engine's file (ROADMAP 1 / rule 6):

  stored  8 x every tensor's bytes in the file / the model's parameter count (from the HF config: tied weights once)
  matmul  8 x the bytes of every matrix one decode step multiplies (each layer's linears and the LM head, with their
          scales / offsets / super-block metadata) / those matrices' weight count. The embedding lookup reads one row
          and is left out; a tied head is the embedding matrix and is counted as the head.

  python3 tools/bpw.py FILE.cbin|FILE.gguf [...]      # one JSON line per file
"""
import json
import struct
import sys
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF = ROOT / "models/hf/Qwen3-0.6B"


def hf_params(hf=HF) -> int:
    """Parameter count of the HF model (tied embedding once), from its safetensors headers."""
    tied = json.loads((hf / "config.json").read_text()).get("tie_word_embeddings", False)
    n = 0
    for f in sorted(hf.glob("*.safetensors")):
        with open(f, "rb") as h:
            meta = json.loads(h.read(struct.unpack("<Q", h.read(8))[0]))
        # a tied checkpoint may still store lm_head.weight (Qwen3-0.6B does): it is the embedding, counted once
        n += sum(prod(t["shape"]) for k, t in meta.items() if k != "__metadata__" and not (tied and k == "lm_head.weight"))
    if not n:
        raise SystemExit(f"no safetensors under {hf}")
    return n


def cbin(path):
    with open(path, "rb") as f:
        if f.read(8) != b"CBIN0001":
            raise SystemExit(f"{path}: not a .cbin")
        h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    tensors, linears = h["tensors"], h["linears"]
    total = sum(t["nbytes"] for t in tensors.values())
    mm_bytes = mm_weights = 0
    for name, L in linears.items():
        if name == "embed":  # a lookup, not a matmul
            continue
        mm_bytes += sum(t["nbytes"] for k, t in tensors.items() if k.rsplit(".", 1)[0] == name)
        mm_weights += L["n"] * L["k"]
    return total, mm_bytes, mm_weights


def gguf(path):
    from gguf import GGUFReader
    r = GGUFReader(str(path))
    total = sum(int(t.n_bytes) for t in r.tensors)
    names = {t.name for t in r.tensors}
    mm = [t for t in r.tensors if t.name.startswith("blk.") and t.name.endswith(".weight") and len(t.shape) == 2]
    head = [t for t in r.tensors if t.name == ("output.weight" if "output.weight" in names else "token_embd.weight")]
    mm += head  # tied: token_embd is the head matrix
    return total, sum(int(t.n_bytes) for t in mm), sum(int(t.n_elements) for t in mm)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    params = hf_params()
    for p in sys.argv[1:]:
        total, mm_bytes, mm_weights = (gguf if p.endswith(".gguf") else cbin)(p)
        print(json.dumps({"file": Path(p).name, "params": params, "stored_bytes": total,
                          "stored_bpw": round(8 * total / params, 3), "matmul_bytes": mm_bytes,
                          "matmul_weights": mm_weights, "matmul_bpw": round(8 * mm_bytes / mm_weights, 3)}))


if __name__ == "__main__":
    main()
