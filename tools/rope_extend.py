"""X5 L4: extend a .cbin's stored RoPE tables (rope_cos / rope_sin, fp16 [rows, head_dim]) to more positions, for a
context beyond the converted max_len. The tables are stored, not recomputed, because CUDA cosf may differ from torch in
the last bit (tools/convert.py); so the extension is computed with the engine's own torch formula
(runtime/engine.py rope_frequencies + outer product + cos / sin + half), on whichever device reproduces EVERY stored
row bit for bit, and is written only then. Sidecar layout: b"ROPEX001", uint64 rows, uint64 head_dim, uint64 rows of
the base table, then cos then sin (fp16, row-major). The engine (CARTHAGE_ROPE_TABLE) checks the base rows again.
  python3 tools/rope_extend.py MODEL.cbin ROWS OUT.bin
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.engine import rope_frequencies  # noqa: E402


def base_tables(cbin):
    with open(cbin, "rb") as f:
        if f.read(8) != b"CBIN0001":
            raise SystemExit("not a CBIN0001 file")
        hlen = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(hlen))
        blob = 16 + hlen
        blob += (256 - blob % 256) % 256  # the engine's blob alignment (native/engine_bpts.cu)
        out = []
        for n in ("rope_cos", "rope_sin"):
            t = h["tensors"][n]
            if t["dtype"] != "f16":
                raise SystemExit(f"{n}: dtype {t['dtype']}")
            f.seek(blob + t["offset"])
            out.append(np.frombuffer(f.read(t["nbytes"]), dtype=np.float16).reshape(t["shape"]))
    return h["config"], out[0], out[1]


def tables(cfg, rows, device):
    if cfg.get("local_rope_theta"):
        raise SystemExit("models with a second (local) RoPE table are not supported")
    inv, att = rope_frequencies({}, cfg["head_dim"], cfg["rope_theta"], None, rows, device)
    freqs = torch.outer(torch.arange(rows, device=device).float(), inv)
    emb = torch.cat([freqs, freqs], -1)
    cos, sin = (emb.cos(), emb.sin()) if att == 1.0 else (emb.cos() * att, emb.sin() * att)
    return cos.half().cpu().numpy(), sin.half().cpu().numpy()


def main(cbin, rows, out):
    cfg, c0, s0 = base_tables(cbin)
    n0, d = c0.shape
    if rows <= n0:
        raise SystemExit(f"the stored table already has {n0} rows")
    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        c, s = tables(cfg, rows, dev)
        same = np.array_equal(c[:n0].view(np.uint16), c0.view(np.uint16)) and \
            np.array_equal(s[:n0].view(np.uint16), s0.view(np.uint16))
        print(f"{dev}: the first {n0} rows {'reproduce the stored table bit for bit' if same else 'DIFFER'}")
        if same:
            with open(out, "wb") as f:
                f.write(b"ROPEX001" + struct.pack("<QQQ", rows, d, n0))
                f.write(np.ascontiguousarray(c).tobytes())
                f.write(np.ascontiguousarray(s).tobytes())
            print(f"wrote {out}: {rows} x {d} (computed on {dev})")
            return
    raise SystemExit("no device reproduces the stored rows: not extended")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
