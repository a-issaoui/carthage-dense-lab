"""X5 L4 / N1: extend a .cbin's stored RoPE tables (rope_cos / rope_sin, fp16 [rows, rotary dim]) to more positions,
for a context beyond the converted max_len; the 7B (BPTS) and the dense engine both read it (CARTHAGE_ROPE_TABLE). The
tables are stored, not recomputed, because CUDA cosf may differ from torch in the last bit (tools/convert.py); so the
extension is computed with the engine's own torch formula (runtime/engine.py rope_frequencies, with the model's
rope_scaling, + outer product + cos / sin + half), on whichever device reproduces EVERY stored row bit for bit, and is
written only then. Never beyond the model's native length (max_position_embeddings): past it the model was not trained,
and dynamic / LongRoPE scaling switch formula. The model's config.json comes from the header (the 7B's "raw"), else its
"source" (a directory, or a Hugging Face id in the local cache), else CONFIG_DIR. MLA, a second (local) table and no RoPE
are refused. Sidecar layout: b"ROPEX001", uint64 rows, uint64 rotary dim, uint64 rows of the base table, then cos then
sin (fp16, row-major). The engine checks the base rows again.
  python3 tools/rope_extend.py MODEL.cbin ROWS OUT.bin [CONFIG_DIR]
"""
import glob
import json
import os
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
    return h, out[0], out[1]


def source_config(h, config_dir=None):
    """The model's config.json (rope_scaling, max_position_embeddings): the header's raw copy, else its source."""
    if h["config"].get("raw"):
        return h["config"]["raw"]
    src = config_dir or h.get("source") or ""
    for cand in [os.path.join(src, "config.json"), str(ROOT / src / "config.json"),
                 str(ROOT / "models/hf" / os.path.basename(src) / "config.json")]:
        if src and os.path.isfile(cand):
            return json.load(open(cand))
    hub = Path(os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))) / (
        "models--" + src.replace("/", "--"))
    if src and hub.is_dir():  # the snapshot refs/main names; several snapshots without it are ambiguous
        ref = hub / "refs" / "main"
        snaps = sorted(glob.glob(str(hub / "snapshots" / "*" / "config.json")))
        if ref.is_file():
            cand = hub / "snapshots" / ref.read_text().strip() / "config.json"
            if cand.is_file():
                return json.load(open(cand))
        elif len(snaps) == 1:
            return json.load(open(snaps[0]))
        elif snaps:
            raise SystemExit(f"{hub}: {len(snaps)} cached snapshots and no refs/main: pass CONFIG_DIR")
    raise SystemExit(f"cannot find the model's config.json (source {src!r}): pass CONFIG_DIR")


def tables(cfg, raw, rows, device, tensors=()):
    if cfg.get("local_rope_theta") or cfg.get("kv_lora_rank") or cfg.get("no_rope") or \
            {"rope_cos_local", "rope_sin_local"} & set(tensors):
        raise SystemExit("MLA, a second (local) RoPE table and no RoPE are not supported")
    native = raw.get("max_position_embeddings")
    if not native or rows > native:
        raise SystemExit(f"{rows} rows exceed the model's native length {native} (max_position_embeddings)")
    dim = cfg.get("qk_rope") or cfg.get("rotary_dim") or cfg["head_dim"]
    inv, att = rope_frequencies(raw, dim, cfg["rope_theta"], raw.get("rope_scaling"), rows, device)
    freqs = torch.outer(torch.arange(rows, device=device).float(), inv)
    emb = torch.cat([freqs, freqs], -1)
    cos, sin = (emb.cos(), emb.sin()) if att == 1.0 else (emb.cos() * att, emb.sin() * att)
    return cos.half().cpu().numpy(), sin.half().cpu().numpy()


def main(cbin, rows, out, config_dir=None):
    h, c0, s0 = base_tables(cbin)
    cfg, raw = h["config"], source_config(h, config_dir)
    n0, d = c0.shape
    if rows <= n0:
        raise SystemExit(f"the stored table already has {n0} rows")
    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        c, s = tables(cfg, raw, rows, dev, h["tensors"])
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
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) == 5 else None)
