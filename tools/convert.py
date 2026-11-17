#!/usr/bin/env python3
"""Write a .cbin model file for the native runtime (docs/NATIVE_RUNTIME.md).

The weights are taken from the Python engine *after* it has quantized/repacked them, so the native runtime runs
byte-identical weights and the Python engine is an exact oracle (any output difference is a runtime bug).

Layout: b"CBIN0001" | uint64 header_len | JSON header | pad to 256 | tensor blobs (each 256-byte aligned).
RoPE tables rope_cos / rope_sin [max_len, head_dim] fp16 are stored, not recomputed, for bit-exactness.
Header: {"format": 1, "config": {...}, "linears": {name: {bits, group, n, k, has_offsets, has_bias}},
         "tensors": {name: {offset, nbytes, dtype, shape}}}
Tensor names: embed.* (the W8 embedding; tied models reuse lm_head.*), lm_head.{qweight,scales,offsets,bias},
final_norm, [rope_cos_local, rope_sin_local], layers.{i}.{[in_norm],[post_norm],[attn_out_norm],[mlp_out_norm],
[q_norm,k_norm]}, layers.{i}.{q,k,v,o,gate,up,down}.{qweight,scales,
offsets,bias}. Offsets are relative to the start of the blob region.

    python3 tools/convert.py Qwen/Qwen2.5-1.5B-Instruct out.cbin --bits 4 --group 64
"""
import argparse
import dataclasses
import json
import os
import struct
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cbin_checksum import seal  # noqa: E402
from runtime.engine import ROT_SITES, SUPPORTED_ARCHS, CarthageEngine, QLinear, ir_lowering  # noqa: E402

ALIGN = 256
DTYPES = {torch.int32: "i32", torch.float16: "f16", torch.float32: "f32", torch.uint8: "u8", torch.int8: "i8"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--head-bits", type=int, default=8)
    ap.add_argument("--bits-overrides", default=None, help='JSON, e.g. {"v": 8, "down": 8}')
    ap.add_argument("--max-len", type=int, default=8192, help="positions covered by the stored RoPE tables")
    ap.add_argument("--prequant", default=None, help="pre-quantized W4 linears (e.g. scripts/gptq_dense.py output)")
    ap.add_argument("--hadamard", action="store_true",
                    help="block-Hadamard rotate every layer linear (W R; the runtime rotates their inputs)")
    a = ap.parse_args()
    eng = CarthageEngine(a.model, bits=a.bits, group=a.group, head_bits=a.head_bits, max_len=a.max_len,
                         use_cuda_graph=False,
                         bits_overrides=json.loads(a.bits_overrides) if a.bits_overrides else None,
                         expert_weights=a.prequant, hadamard_sites=set(ROT_SITES) if a.hadamard else None)
    if eng.streamed or eng.cpu_layers:
        raise SystemExit("N1 converter supports fully resident models only")
    st = eng.experts  # MoE: every expert's flat slot buffer (runtime/moe.py layout) from the store's host copies
    if st is not None and (st.policy != "lru" or not st.host):
        raise SystemExit("MoE conversion needs the expert store's host copies (expert_policy lru)")
    if eng.rot_sites and set(eng.rot_sites) != set(ROT_SITES):
        raise SystemExit("native runtime: Hadamard rotation of all layer inputs or none (no per-site rotation)")
    tensors, linears = {}, {}

    def add(name, t):
        if t is not None:
            tensors[name] = t.detach().contiguous().cpu()

    def add_linear(name, ql: QLinear, n_in: int):
        linears[name] = {"bits": ql.bits, "group": ql.group, "n": ql.n, "k": n_in,
                         "has_offsets": ql.offsets is not None, "has_bias": ql.bias is not None}
        add(f"{name}.qweight", ql.qweight)
        add(f"{name}.scales", ql.scales)
        add(f"{name}.offsets", ql.offsets)
        add(f"{name}.bias", ql.bias)

    cfg = eng.cfg
    if eng.lm_head is None:  # the reference engine always builds a head; a .cbin needs one
        raise SystemExit("model has no LM head")
    add_linear("lm_head", eng.lm_head, cfg.hidden)
    tied = eng.embed_table is eng.lm_head
    if not tied:
        if eng.embed_table is None:  # embed_cpu: the table was left on the host
            raise SystemExit("the embedding was loaded to the CPU (embed_cpu); load it on the GPU to convert")
        add_linear("embed", eng.embed_table, cfg.hidden)
    add("final_norm", eng.final_norm)
    add("final_norm_b", eng.final_norm_b)  # LayerNorm shifts (GPT-NeoX); None elsewhere, so not written
    add("rope_cos", eng.rope_cos)  # the engine's exact fp16 tables: CUDA cosf may differ from torch in the last bit
    add("rope_sin", eng.rope_sin)
    if eng.rope_local is not None:  # Gemma 3 sliding-window layers
        add("rope_cos_local", eng.rope_local[0])
        add("rope_sin_local", eng.rope_local[1])
    inter = cfg.intermediate
    q_out, kv_out = cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim
    for i, L in enumerate(eng.layers):
        p = f"layers.{i}"
        add(f"{p}.in_norm", L.in_norm)         # absent (None) norms are simply not written
        add(f"{p}.post_norm", L.post_norm)
        add(f"{p}.in_norm_b", L.in_norm_b)
        add(f"{p}.post_norm_b", L.post_norm_b)
        add(f"{p}.attn_out_norm", L.attn_out_norm)
        add(f"{p}.mlp_out_norm", L.mlp_out_norm)
        if L.q_norm is not None:
            add(f"{p}.q_norm", L.q_norm)
            add(f"{p}.k_norm", L.k_norm)
        if cfg.kv_lora_rank:  # MLA: q_a / q_b (or q), kv_a, latent norms, kv_b as W_uk / W_uv (fp16)
            if L.q_a is not None:
                add_linear(f"{p}.q_a", L.q_a, cfg.hidden)
                add(f"{p}.q_a_norm", L.q_a_norm)
                add_linear(f"{p}.q_b", L.q_b, cfg.q_lora_rank)
            else:
                add_linear(f"{p}.q", L.q, cfg.hidden)
            add_linear(f"{p}.kv_a", L.kv_a, cfg.hidden)
            add(f"{p}.kv_a_norm", L.kv_a_norm)
            add(f"{p}.w_uk", L.w_uk)
            add(f"{p}.w_uv", L.w_uv)
            attn_linears = (("o", cfg.heads * cfg.v_head_dim),)
        else:
            attn_linears = (("q", cfg.hidden), ("k", cfg.hidden), ("v", cfg.hidden), ("o", q_out))
        for n, k_in in attn_linears + (("gate", cfg.hidden), ("up", cfg.hidden), ("down", inter)):
            if getattr(L, n) is not None:  # MoE layers: experts below, no dense MLP
                add_linear(f"{p}.{n}", getattr(L, n), k_in)
        if L.router is not None:  # MoE layer: router, all experts as [E, slot_bytes] in the store's slot format
            add(f"{p}.router", L.router)
            if st is None:  # MoE layers exist only with an expert store
                raise SystemExit(f"{p}: MoE layer without an expert store")
            # popped as stacked and the pinned blocks returned to the OS per layer: the store and the stack never both
            # hold the model (N5 G355 a: ~31 GB peak for the 30B on a 30 GB host, one extra layer with the pops)
            tensors[f"{p}.experts"] = torch.stack([st.host.pop((i, e)) for e in range(cfg.num_experts)]).contiguous()
            torch._C._host_emptyCache()
            if L.sh_gate is not None:
                for n in ("gate", "up", "down"):
                    add_linear(f"{p}.sh_{n}", getattr(L, f"sh_{n}"),
                               cfg.hidden if n != "down" else L.sh_gate.n)
                if L.sh_router is not None:  # Qwen2-MoE gate; DeepSeek's shared experts are ungated
                    add(f"{p}.sh_router", L.sh_router.reshape(-1))
    del kv_out
    table, off = {}, 0
    for name, t in tensors.items():
        nbytes = t.numel() * t.element_size()
        table[name] = {"offset": off, "nbytes": nbytes, "dtype": DTYPES[t.dtype], "shape": list(t.shape)}
        off += -(-nbytes // ALIGN) * ALIGN
    config = dataclasses.asdict(cfg)
    config.pop("raw")  # the source config.json: not needed by the runtime
    # options added after format 1 shipped are written only when they differ from their defaults: every existing model's
    # file stays byte-identical, and the native loader reads an absent key as the default
    for k, default in (("norm_kind", "rms"), ("rotary_dim", 0), ("mlp_gated", True), ("attn_gate", False),
                       ("deltanet_layers", ()), ("dn_key_heads", 0), ("dn_value_heads", 0), ("dn_key_dim", 0),
                       ("dn_value_dim", 0), ("dn_conv", 0)):
        if config.get(k) == default:
            config.pop(k)
    config["eos_token_ids"] = list(cfg.eos_token_ids)
    config["tied_embeddings"] = tied
    config["hadamard"] = eng.hadamard  # weights stored rotated (W R): the runtime rotates every layer's inputs
    if st is not None:  # slot layout: byte offsets of gate/up/down (qweight, scales, offsets) inside an expert slot
        config["moe"] = {"slot_bytes": st.slot_bytes, "offs": [off for off, _, _ in st.layout], "inter": st.inter,
                         "group": st.qmeta[0][1], "bits": [b for b, _, _ in st.qmeta],
                         "layers": [bool(m) for m in cfg.moe_layers]}
    # the IR (tools/ir, STEP4_PLAN 4b): written next to the legacy config; for architectures with a legacy branch the
    # IR-lowered config must equal it field by field (dual run); readers that do not know "ir" ignore the key
    core = ir_lowering(eng.path)[2]
    if json.load(open(os.path.join(eng.path, "config.json")))["model_type"] in SUPPORTED_ARCHS:
        from ir import equiv  # tools/ir: the tested equivalence rules (dead MoE-only fields excluded)
        d = equiv.diff(eng.path)
        if d:
            raise SystemExit(f"IR lowering differs from the legacy config: {str(d)[:500]}")
    header = json.dumps({"format": 1, "source": a.model, "config": config, "linears": linears,
                         "tensors": table, "ir": core}).encode()
    with open(a.out + ".tmp", "wb") as f:  # a failed run never destroys an existing model file
        f.write(b"CBIN0001")
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.write(b"\0" * (-(f.tell()) % ALIGN))
        base = f.tell()
        for name, t in tensors.items():
            f.seek(base + table[name]["offset"])
            f.write(t.view(torch.uint8).numpy().tobytes() if t.dtype != torch.uint8 else t.numpy().tobytes())
        f.truncate(base + off)
    seal(a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}: {len(tensors)} tensors, {off / 2**20:.1f} MB of blobs, header {len(header)} B")


if __name__ == "__main__":
    main()
