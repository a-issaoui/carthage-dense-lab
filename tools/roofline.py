#!/usr/bin/env python3
"""Bandwidth roofline for single-user decode: how close each measured decode rate is to what the GPU's memory can
physically feed.

Decode at batch 1 reads every weight once per token, plus the KV cache of the context so far. The bytes read per
token here are a lower bound: every tensor of the artifact except those read one row per token (the embedding lookup
table when the head has its own copy, the RoPE tables), plus K and V for the mean decode context (prompt + half the
generated tokens). Activations, norms and kernel overheads are left out, so the ceiling (bandwidth / bytes) is an upper
bound on tok/s and the reported fraction is how much of the memory system's time a token used.

  python3 tools/measuring_lock.py run -- build/membw 1024 >> reports/performance/membw.jsonl   # the denominator
  python3 tools/roofline.py > reports/performance/ROOFLINE.md

Rows: every accepted single-user decode run (w128, w1, w1s, wlong:N) under reports/baselines/runs, any model cell.
Artifacts: .cbin (header tensor sizes), GGUF (llama.cpp's own gguf-py reader), HF checkpoints served in fp16 (vLLM).
"""
import json
import statistics as st
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "reports/baselines/runs"
MEMBW = ROOT / "reports/performance/membw.jsonl"
PROMPT = {"w128": 128, "w1": 512, "w1s": 512}


def bandwidth():
    """The median read bandwidth of the recorded build/membw runs (GB/s), and how many runs it is from."""
    rows = [json.loads(line) for line in MEMBW.read_text().splitlines() if line.strip()] if MEMBW.is_file() else []
    if not rows:
        raise SystemExit(f"{MEMBW}: no build/membw measurement (run it under the measuring lock first)")
    if len({(r.get("device"), r.get("pci"), r.get("buffer_mib")) for r in rows}) != 1:  # one card and buffer only
        raise SystemExit(f"{MEMBW}: records from different devices or buffer sizes; keep one set")
    return st.median(r["read_gbs"] for r in rows), len(rows), rows[-1].get("theoretical_gbs")


def cbin_bytes(path):
    """(weight bytes read per token, kv bytes per cached position at fp16, layers) from a .cbin header."""
    with open(path, "rb") as f:
        head = f.read(16)
        if head[:8] != b"CBIN0001":
            raise SystemExit(f"{path}: not a cbin file")
        h = json.loads(f.read(struct.unpack("<Q", head[8:16])[0]))
    t, c = h["tensors"], h["config"]
    # read one row per token: the RoPE tables, and the embedding table when the head is a separate tensor (a tied W8
    # table is stored once as lm_head.* and read in full by the head)
    has_head = any(k.startswith("lm_head.") for k in t)
    once = sum(v["nbytes"] for k, v in t.items() if k.startswith("rope_") or (has_head and k.startswith("embed.")))
    return sum(v["nbytes"] for v in t.values()) - once, c["layers"] * c["kv_heads"] * c["head_dim"], c["layers"]


def gguf_bytes(path):
    sys.path.insert(0, str(ROOT / "third_party/llama.cpp/gguf-py"))
    from gguf import GGUFReader
    r = GGUFReader(path)
    sizes = {t.name: int(t.n_bytes) for t in r.tensors}
    once = sizes.get("token_embd.weight", 0) if "output.weight" in sizes else 0  # tied: the head is token_embd
    once += sum(v for k, v in sizes.items() if k.startswith("rope_"))

    def field(key, default=None):
        f = next((f for name, f in r.fields.items() if name.endswith(key)), None)
        if f is not None:
            return int(f.parts[f.data[0]][0])
        if default is None:
            raise SystemExit(f"{path}: no {key} in the GGUF metadata")
        return default
    layers, heads = field(".block_count"), field(".attention.head_count")
    kv = field(".attention.head_count_kv", heads)
    dim = field(".attention.key_length", field(".embedding_length") // heads)
    if field(".attention.value_length", dim) != dim:  # K and V counted at one width below
        raise SystemExit(f"{path}: K and V widths differ; not modelled")
    return sum(sizes.values()) - once, layers * kv * dim, layers


def hf_bytes(path):
    """fp16 serving of an HF checkpoint: 2 bytes per parameter, the input embedding counted once when tied."""
    total, embed, has_head = 0, 0, False
    shards = sorted(Path(path).glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"{path}: no .safetensors shards (other weight formats are not counted)")
    for f in shards:
        with open(f, "rb") as fh:
            meta = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        for k, v in meta.items():
            if k == "__metadata__":
                continue
            n = 1
            for d in v["shape"]:
                n *= d
            total += 2 * n
            embed += 2 * n if k.endswith("embed_tokens.weight") else 0
            has_head |= k.endswith("lm_head.weight")
    cfg = json.loads((Path(path) / "config.json").read_text())
    heads = cfg["num_attention_heads"]
    dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
    kv = cfg.get("num_key_value_heads", heads)
    return total - (embed if has_head else 0), cfg["num_hidden_layers"] * kv * dim, cfg["num_hidden_layers"]


def artifact_bytes(model):
    p = Path(model)
    if p.is_dir():
        return hf_bytes(p)
    return gguf_bytes(p) if p.suffix == ".gguf" else cbin_bytes(p)


# Bytes per cached element by KV format, from each format's own block layout (N5 G177): Carthage's KV8 stores INT8 with
# one fp16 scale per 32 values (kernels/carthage_kv8.cu KV8_GROUP); GGML's q8_0 / q4_0 / q5_0 blocks hold 32 values in
# 34 / 18 / 22 bytes (ggml-common.h block_q8_0 / block_q4_0 / block_q5_0).
ELEM = {"f16": 2.0, "fp16": 2.0, "bf16": 2.0, "f32": 4.0, "kv8": 1 + 2 / 32, "q8_0": 34 / 32, "q4_0": 18 / 32,
        "q5_0": 22 / 32}


def kv_bytes(meta: dict) -> tuple[float, float, str]:
    """(K bytes, V bytes per cached element, label) for the format the run used: Carthage's from the cache line its server
    logged (run.json kv_cache: kv8v = INT8 V only, kv8 = both), llama.cpp's from its -ctk / -ctv arguments (default f16)."""
    kv = meta.get("kv_cache")
    if kv == "kv8v":
        return ELEM["fp16"], ELEM["kv8"], "kv8v"
    if kv == "kv8":
        return ELEM["kv8"], ELEM["kv8"], "kv8"
    args = [str(a) for a in meta.get("argv") or []]
    def arg(*names):
        for n in names:
            if n in args and args.index(n) + 1 < len(args):
                return args[args.index(n) + 1]
        return "f16"
    k, v = arg("-ctk", "--cache-type-k"), arg("-ctv", "--cache-type-v")
    if k not in ELEM or v not in ELEM:
        raise ValueError(f"{meta.get('engine')}: KV cache type {k} / {v} has no byte size in ELEM")
    return ELEM[k], ELEM[v], kv or ("fp16" if (k, v) == ("f16", "f16") else f"k {k} / v {v}")


def rows():
    cache = {}
    for run in sorted(RUNS.glob("*/*/*/*/run.json")):
        meta = json.loads(run.read_text())
        wl = meta.get("workload", "")
        kind = "wlong" if wl.startswith("wlong:") else wl
        if meta.get("rc") != 0 or kind not in ("w128", "w1", "w1s", "wlong") or not meta.get("model"):
            continue
        prompt = int(wl.split(":")[1]) if kind == "wlong" else PROMPT[kind]
        recs = [json.loads(line) for line in open(run.parent / "driver.jsonl")]
        recs = [r for r in recs if r.get("kind") == kind]
        if not recs:
            continue
        if meta["model"] not in cache:
            cache[meta["model"]] = artifact_bytes(meta["model"])
        weights, kv_pos, _ = cache[meta["model"]]
        gen = st.median(len(r["tok"]) for r in recs)
        kb, vb, kvname = kv_bytes(meta)
        per_pos = kv_pos * (kb + vb)
        yield {"engine": meta["engine"], "cell": run.parents[2].name, "workload": wl, "tag": meta["tag"],
               "decode": st.median(r["decode"] for r in recs), "weights_mb": weights / 1e6,
               "kv_mb": per_pos * (prompt + gen / 2) / 1e6, "kv": kvname}


def main():
    bw, n, theo = bandwidth()
    out = list(rows())
    print("# Decode bandwidth roofline (single user)\n")
    print(f"Generated by `tools/roofline.py`. Denominator: VRAM read bandwidth **{bw:.1f} GB/s**, the median of {n} "
          f"`build/membw` run(s) in `reports/performance/membw.jsonl` (theoretical {theo} GB/s). Bytes per token are a "
          "lower bound (weights read per token + K / V at the mean decode context; activations and overheads "
          "excluded), so the ceiling is an upper bound and `% of ceiling` is the share of a token's time the memory "
          "system was streaming. See the docstring of `tools/roofline.py` for the model.\n")
    print("| Cell | Engine | Workload | Tag | KV | Decode tok/s | MB / token (weights + KV) | Ceiling tok/s | "
          "% of ceiling |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in sorted(out, key=lambda r: (r["cell"], r["workload"], r["engine"], r["tag"])):
        mb = r["weights_mb"] + r["kv_mb"]
        ceil = bw * 1e3 / mb
        print(f"| {r['cell']} | `{r['engine']}` | {r['workload']} | {r['tag']} | {r['kv']} | {r['decode']:.1f} | "
              f"{mb:.0f} ({r['weights_mb']:.0f} + {r['kv_mb']:.0f}) | {ceil:.0f} | {100 * r['decode'] / ceil:.0f}% |")


if __name__ == "__main__":
    main()
