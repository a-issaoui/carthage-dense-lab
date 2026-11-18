"""Test-only helper (not a test): the tiny synthetic qwen3_5_moe checkpoint and its `.cbin` read back, shared by
tests/test_q35_convert.py (the converter's tests) and tools/make_q35_fixtures.py (the stage 4 fixtures).

`Tiny` is the geometry: the real checkpoint's tensor names and bf16 storage, distinct random values per tensor.
`Cbin` parses a `.cbin` with nothing from the converter. `FileCheckpoint` serves a `.cbin` to FloatOracle under the
checkpoint's canonical names. CPU only."""
import dataclasses
import json
import mmap
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

import runtime.engine as E
from runtime.qlinear import dequantize_weight

PRE = "model.language_model."
PARTS = ("gate", "up", "down")
NP_DTYPES = {"f32": np.float32, "f16": np.float16, "i32": np.int32, "u8": np.uint8, "i8": np.int8}


@dataclasses.dataclass(frozen=True)
class Tiny:
    """One tiny model: every size the checkpoint and its config need."""
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    types: Tuple[str, ...]            # per layer: linear_attention | full_attention
    experts: int
    topk: int
    inter: int
    key_heads: int
    value_heads: int
    key_dim: int
    value_dim: int
    conv: int
    rotary_factor: float = 0.25
    seed: int = 35

    def text_config(self) -> dict:
        return {"model_type": "qwen3_5_moe_text", "hidden_size": self.hidden, "num_hidden_layers": len(self.types),
                "vocab_size": self.vocab, "num_attention_heads": self.heads, "num_key_value_heads": self.kv_heads,
                "head_dim": self.head_dim, "num_experts": self.experts, "num_experts_per_tok": self.topk,
                "moe_intermediate_size": self.inter, "shared_expert_intermediate_size": self.inter,
                "linear_num_key_heads": self.key_heads, "linear_num_value_heads": self.value_heads,
                "linear_key_head_dim": self.key_dim, "linear_value_head_dim": self.value_dim,
                "linear_conv_kernel_dim": self.conv, "layer_types": list(self.types), "rms_norm_eps": 1e-6,
                "attn_output_gate": True, "hidden_act": "silu", "bos_token_id": 5, "eos_token_id": 5,
                "max_position_embeddings": 1024, "partial_rotary_factor": self.rotary_factor,
                "mtp_num_hidden_layers": 0,
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                                    "partial_rotary_factor": self.rotary_factor}}

    def source_shapes(self) -> Dict[str, Tuple[int, ...]]:
        H, D, inter = self.hidden, self.head_dim, self.inter
        kd, vd = self.key_heads * self.key_dim, self.value_heads * self.value_dim
        s: Dict[str, Tuple[int, ...]] = {"lm_head.weight": (self.vocab, H), PRE + "embed_tokens.weight": (self.vocab, H),
                                         PRE + "norm.weight": (H,)}
        for i, kind in enumerate(self.types):
            p = f"{PRE}layers.{i}."
            s.update({p + "input_layernorm.weight": (H,), p + "post_attention_layernorm.weight": (H,),
                      p + "mlp.gate.weight": (self.experts, H), p + "mlp.shared_expert_gate.weight": (1, H)})
            for who in ["shared_expert"] + [f"experts.{e}" for e in range(self.experts)]:
                s.update({f"{p}mlp.{who}.gate_proj.weight": (inter, H), f"{p}mlp.{who}.up_proj.weight": (inter, H),
                          f"{p}mlp.{who}.down_proj.weight": (H, inter)})
            if kind == "linear_attention":
                q = p + "linear_attn."
                s.update({q + "in_proj_qkv.weight": (2 * kd + vd, H), q + "in_proj_z.weight": (vd, H),
                          q + "in_proj_a.weight": (self.value_heads, H), q + "in_proj_b.weight": (self.value_heads, H),
                          q + "A_log": (self.value_heads,), q + "dt_bias": (self.value_heads,),
                          q + "conv1d.weight": (2 * kd + vd, 1, self.conv), q + "norm.weight": (self.value_dim,),
                          q + "out_proj.weight": (H, vd)})
            else:
                q = p + "self_attn."
                s.update({q + "q_proj.weight": (2 * self.heads * D, H), q + "k_proj.weight": (self.kv_heads * D, H),
                          q + "v_proj.weight": (self.kv_heads * D, H), q + "o_proj.weight": (H, self.heads * D),
                          q + "q_norm.weight": (D,), q + "k_norm.weight": (D,)})
        return s

    def write_checkpoint(self, path: Path) -> Dict[str, torch.Tensor]:
        """The tiny checkpoint in two safetensors shards (bf16) with its config files; returns {name: bf16 tensor}."""
        g = torch.Generator().manual_seed(self.seed)
        src = {}
        for name, shape in self.source_shapes().items():
            t = torch.randn(shape, generator=g) * 0.1
            if name.endswith(("mlp.gate.weight", "shared_expert_gate.weight", "in_proj_a.weight", "in_proj_b.weight")):
                t[0, :8] *= 1e-6  # below fp16's smallest subnormal: fp16 storage would flush these to zero (G506)
            src[name] = t.to(torch.bfloat16)
        path.mkdir()
        names = list(src)
        for si, part in enumerate((names[::2], names[1::2])):  # every layer straddles the shards, as in the real one
            head, blobs, at = {}, [], 0
            for name in part:
                raw = src[name].contiguous().view(torch.uint8).numpy().tobytes()
                head[name] = {"dtype": "BF16", "shape": list(src[name].shape), "data_offsets": [at, at + len(raw)]}
                blobs.append(raw)
                at += len(raw)
            hj = json.dumps(head).encode()
            hj += b" " * (-len(hj) % 8)
            (path / f"model-{si:05d}-of-00002.safetensors").write_bytes(struct.pack("<Q", len(hj)) + hj + b"".join(blobs))
        (path / "config.json").write_text(json.dumps(
            {"model_type": "qwen3_5_moe", "tie_word_embeddings": False, "text_config": self.text_config()}))
        (path / "generation_config.json").write_text(json.dumps({"bos_token_id": 5, "eos_token_id": [7, 5]}))
        return src


class Cbin:
    """A .cbin read back with nothing from the converter: the header and each tensor as a numpy array.
    mapped: the file is mapped read-only instead of read (the real model, N35 P11 Q6): only the pages a tensor's
    read touches are resident, and they stay reclaimable; `raw` then returns a view, not a copy."""

    def __init__(self, path: Path, mapped: bool = False):
        self.path, self.mapped = path, mapped
        self.data: Union[bytes, memoryview]
        if mapped:
            with open(path, "rb") as f:
                self.data = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        else:
            self.data = Path(path).read_bytes()
        assert bytes(self.data[:8]) == b"CBIN0001"
        (n,) = struct.unpack("<Q", self.data[8:16])
        self.header = json.loads(bytes(self.data[16:16 + n]))
        self.base = 16 + n + (-(16 + n) % 256)
        self.tensors, self.linears, self.config = self.header["tensors"], self.header["linears"], self.header["config"]

    def raw(self, name: str) -> Union[bytes, memoryview]:
        t = self.tensors[name]
        return self.data[self.base + t["offset"]:self.base + t["offset"] + t["nbytes"]]

    def get(self, name: str) -> torch.Tensor:
        t = self.tensors[name]
        return torch.from_numpy(np.frombuffer(self.raw(name), dtype=NP_DTYPES[t["dtype"]]).reshape(t["shape"]).copy())

    def linear(self, name: str) -> tuple:
        """(qweight, scales, offsets or None, bits, group) of a quantised matrix."""
        m = self.linears[name]
        off = self.get(name + ".offsets") if m["has_offsets"] else None
        return self.get(name + ".qweight"), self.get(name + ".scales"), off, m["bits"], m["group"]

    def expert(self, li: int, e: int, part: int) -> torch.Tensor:
        """The dequantised weight [N, K] of one expert matrix, from the CPU layout: byte j of a 32-k block holds
        q[k0 + j] in its low nibble and q[k0 + 16 + j] in its high one; w = scale * q + offset per (row, group)."""
        mo = self.config["moe"]
        assert mo["layout"] == "cpu" and not mo["symmetric"]
        hidden, inter = self.config["hidden"], mo["inter"]
        k, n = (hidden, inter) if part < 2 else (inter, hidden)
        g = mo["group"]
        slot = np.frombuffer(self.raw(f"layers.{li}.experts"), dtype=np.uint8).reshape(-1, mo["slot_bytes"])[e]
        o = mo["offs"]
        w = torch.from_numpy(slot[o[3 * part]:o[3 * part] + n * k // 2].copy()).view(n, k // 32, 16)
        q = torch.stack([w & 0xF, w >> 4], 2).reshape(n, k).float()
        s, f = (torch.from_numpy(slot[o[3 * part + j]:o[3 * part + j] + n * (k // g) * 2].copy().view(np.float16))
                .view(n, k // g).float().repeat_interleave(g, 1) for j in (1, 2))
        return q * s + f


class FileCheckpoint(E.FloatCheckpoint):
    """The .cbin under the checkpoint's canonical names, for FloatOracle: quantised matrices dequantised to fp32
    [N, K], q_proj rebuilt from q / q_gate, the conv unsqueezed. Norm gains come back as stored (1 + w already
    applied), so the oracle built on it runs with norm_offset off."""

    def __init__(self, c: Cbin):  # no shard is opened: every read below comes from the .cbin
        self.c, self.where = c, {}

    def _lin(self, name: str) -> torch.Tensor:
        qw, sc, off, bits, group = self.c.linear(name)
        return dequantize_weight(qw, sc, off, bits, group).T.contiguous()

    def get(self, name: str, rows: Optional[List[int]] = None) -> torch.Tensor:
        t = self._get(name)
        return t if rows is None else t[rows]

    def _get(self, name: str) -> torch.Tensor:
        c = self.c
        if name == "lm_head.weight":
            return self._lin("lm_head")
        if name == "model.embed_tokens.weight":
            return self._lin("embed")
        if name == "model.norm.weight":
            return c.get("final_norm")
        _, _, li, rest = name.split(".", 3)
        p, i = f"layers.{li}.", int(li)
        plain = {"input_layernorm.weight": "in_norm", "post_attention_layernorm.weight": "post_norm",
                 "mlp.gate.weight": "router", "self_attn.q_norm.weight": "q_norm", "self_attn.k_norm.weight": "k_norm",
                 "linear_attn.in_proj_a.weight": "dn_a", "linear_attn.in_proj_b.weight": "dn_b",
                 "linear_attn.A_log": "dn_A_log", "linear_attn.dt_bias": "dn_dt_bias", "linear_attn.norm.weight": "dn_norm"}
        lin = {"self_attn.k_proj.weight": "k", "self_attn.v_proj.weight": "v", "self_attn.o_proj.weight": "o",
               "linear_attn.in_proj_qkv.weight": "dn_qkv", "linear_attn.in_proj_z.weight": "dn_z",
               "linear_attn.out_proj.weight": "dn_out"}
        lin.update({f"mlp.shared_expert.{m}_proj.weight": f"sh_{m}" for m in PARTS})
        if rest in plain:
            return c.get(p + plain[rest])
        if rest in lin:
            return self._lin(p + lin[rest])
        if rest == "mlp.shared_expert_gate.weight":
            return c.get(p + "sh_router").reshape(1, -1)
        if rest == "linear_attn.conv1d.weight":
            return c.get(p + "dn_conv")[:, None, :]
        if rest == "self_attn.q_proj.weight":
            heads, D, hidden = c.config["heads"], c.config["head_dim"], c.config["hidden"]
            q, g = self._lin(p + "q").view(heads, D, hidden), self._lin(p + "q_gate").view(heads, D, hidden)
            return torch.cat([q, g], 1).reshape(2 * heads * D, hidden)
        _, _, e, m, _ = rest.split(".")  # mlp.experts.E.M_proj.weight
        return c.expert(i, int(e), PARTS.index(m[:-5]))


def file_oracle(src: str, c: Cbin, dtype: torch.dtype = torch.float32, max_len: int = 4096) -> E.FloatOracle:
    """FloatOracle over the file's tensors, on the CPU. The model's geometry is taken from the source directory `src`
    (a header-to-ModelConfig reader is stage 4); weights, norm gains and RoPE rows are the file's."""
    eng = E.FloatOracle(src, dtype=dtype, max_len=max_len, device="cpu")
    eng.ckpt = FileCheckpoint(c)
    eng.cfg = dataclasses.replace(eng.cfg, norm_offset=False)  # the file's gains are 1 + w already
    eng.rope_cos, eng.rope_sin = c.get("rope_cos").to(dtype), c.get("rope_sin").to(dtype)
    return eng
