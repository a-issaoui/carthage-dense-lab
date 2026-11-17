"""N35 stage 2: tools/convert_q35.py, the streaming checkpoint-to-.cbin writer for qwen3_5_moe
(research/n5/plans/2026-11-17_kat_stage2_format_converter.md, section 5), on a tiny synthetic checkpoint built here:
the real checkpoint's tensor names and bf16 storage, 3 layers (DeltaNet, attention, DeltaNet), 2 attention heads,
4 experts, distinct random values per tensor.

CPU only. Every expected value is computed here from the source tensors with `quantize_weight` and transforms written
in this file (the q split by row index, 1 + w, the slot order), not with the converter's helpers. The file is read
back by `Cbin` below, which parses the header itself.

Not here: the native reader's refusals (`build/carthage-native` opens CUDA before it parses a header) and the split
independence fixture (stage 4)."""
import dataclasses
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import q35_blocks_ref as qb
import runtime.engine as E
from runtime.qlinear import dequantize_weight, quantize_weight, to_cpu_layout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cbin_checksum  # noqa: E402
import convert_q35 as cq  # noqa: E402
from carthage_cost import moe  # noqa: E402

EXE = ROOT / "build/carthage-native"
PRE = "model.language_model."
# hidden 256 at group 128: two groups per row, so a wrong order of the scales cannot pass (review, G511)
H, HEADS, KVH, D, VOCAB, LAYERS, NEXP, TOPK, INTER = 256, 2, 1, 64, 96, 3, 4, 2, 128
KH, VH, DK, DV, CONV = 2, 4, 32, 64, 4
TYPES = ["linear_attention", "full_attention", "linear_attention"]
MAX_LEN = 64
PARTS = ("gate", "up", "down")
NP_DTYPES = {"f32": np.float32, "f16": np.float16, "i32": np.int32, "u8": np.uint8, "i8": np.int8}


def text_config() -> dict:
    return {"model_type": "qwen3_5_moe_text", "hidden_size": H, "num_hidden_layers": LAYERS, "vocab_size": VOCAB,
            "num_attention_heads": HEADS, "num_key_value_heads": KVH, "head_dim": D, "num_experts": NEXP,
            "num_experts_per_tok": TOPK, "moe_intermediate_size": INTER, "shared_expert_intermediate_size": INTER,
            "linear_num_key_heads": KH, "linear_num_value_heads": VH, "linear_key_head_dim": DK,
            "linear_value_head_dim": DV, "linear_conv_kernel_dim": CONV, "layer_types": TYPES, "rms_norm_eps": 1e-6,
            "attn_output_gate": True, "hidden_act": "silu", "bos_token_id": 5, "eos_token_id": 5,
            "max_position_embeddings": 1024, "partial_rotary_factor": 0.25, "mtp_num_hidden_layers": 0,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25}}


def source_shapes() -> dict:
    s = {"lm_head.weight": (VOCAB, H), PRE + "embed_tokens.weight": (VOCAB, H), PRE + "norm.weight": (H,)}
    for i, kind in enumerate(TYPES):
        p = f"{PRE}layers.{i}."
        s.update({p + "input_layernorm.weight": (H,), p + "post_attention_layernorm.weight": (H,),
                  p + "mlp.gate.weight": (NEXP, H), p + "mlp.shared_expert_gate.weight": (1, H)})
        for who in ["shared_expert"] + [f"experts.{e}" for e in range(NEXP)]:
            s.update({f"{p}mlp.{who}.gate_proj.weight": (INTER, H), f"{p}mlp.{who}.up_proj.weight": (INTER, H),
                      f"{p}mlp.{who}.down_proj.weight": (H, INTER)})
        if kind == "linear_attention":
            q = p + "linear_attn."
            s.update({q + "in_proj_qkv.weight": (2 * KH * DK + VH * DV, H), q + "in_proj_z.weight": (VH * DV, H),
                      q + "in_proj_a.weight": (VH, H), q + "in_proj_b.weight": (VH, H), q + "A_log": (VH,),
                      q + "dt_bias": (VH,), q + "conv1d.weight": (2 * KH * DK + VH * DV, 1, CONV),
                      q + "norm.weight": (DV,), q + "out_proj.weight": (H, VH * DV)})
        else:
            q = p + "self_attn."
            s.update({q + "q_proj.weight": (2 * HEADS * D, H), q + "k_proj.weight": (KVH * D, H),
                      q + "v_proj.weight": (KVH * D, H), q + "o_proj.weight": (H, HEADS * D),
                      q + "q_norm.weight": (D,), q + "k_norm.weight": (D,)})
    return s


def write_checkpoint(path: Path) -> dict:
    """The tiny checkpoint in two safetensors shards (bf16) with its config files; returns {name: bf16 tensor}."""
    g = torch.Generator().manual_seed(35)
    src = {}
    for name, shape in source_shapes().items():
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
        {"model_type": "qwen3_5_moe", "tie_word_embeddings": False, "text_config": text_config()}))
    (path / "generation_config.json").write_text(json.dumps({"bos_token_id": 5, "eos_token_id": [7, 5]}))
    return src


class Cbin:
    """A .cbin read back with nothing from the converter: the header and each tensor as a numpy array."""

    def __init__(self, path: Path):
        self.path, self.data = path, Path(path).read_bytes()
        assert self.data[:8] == b"CBIN0001"
        (n,) = struct.unpack("<Q", self.data[8:16])
        self.header = json.loads(self.data[16:16 + n])
        self.base = 16 + n + (-(16 + n) % 256)
        self.tensors, self.linears, self.config = self.header["tensors"], self.header["linears"], self.header["config"]

    def raw(self, name: str) -> bytes:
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
        k, n = (H, INTER) if part < 2 else (INTER, H)
        g = mo["group"]
        slot = np.frombuffer(self.raw(f"layers.{li}.experts"), dtype=np.uint8).reshape(NEXP, mo["slot_bytes"])[e]
        o = mo["offs"]
        w = torch.from_numpy(slot[o[3 * part]:o[3 * part] + n * k // 2].copy()).view(n, k // 32, 16)
        q = torch.stack([w & 0xF, w >> 4], 2).reshape(n, k).float()
        s, f = (torch.from_numpy(slot[o[3 * part + j]:o[3 * part + j] + n * (k // g) * 2].copy().view(np.float16))
                .view(n, k // g).float().repeat_interleave(g, 1) for j in (1, 2))
        return q * s + f


@pytest.fixture(scope="module", autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("q35") / "ckpt"
    return d, write_checkpoint(d)


@pytest.fixture(scope="module")
def cbin(tiny, tmp_path_factory):
    out = tmp_path_factory.mktemp("q35out") / "tiny.cbin"
    cq.convert(str(tiny[0]), str(out), max_len=MAX_LEN, threads=2)
    return Cbin(out)


def f32(src: dict, name: str) -> torch.Tensor:
    return src[PRE + name].float()


def q_rows(gate: bool) -> list:
    """q_proj's rows of the query (or the gate) part: head h owns rows [2hD, 2hD + D) query, then D gate rows."""
    return [2 * h * D + (D if gate else 0) + j for h in range(HEADS) for j in range(D)]


def expected_linears(src: dict) -> dict:
    """{stored name: source weight [N, K] in fp32} for every quantised matrix outside the experts."""
    out = {"lm_head": src["lm_head.weight"].float(), "embed": f32(src, "embed_tokens.weight")}
    for i, kind in enumerate(TYPES):
        p, s = f"layers.{i}.", f"layers.{i}."
        for m in PARTS:
            out[f"{s}sh_{m}"] = f32(src, f"{p}mlp.shared_expert.{m}_proj.weight")
        if kind == "linear_attention":
            for a, b in (("dn_qkv", "in_proj_qkv"), ("dn_z", "in_proj_z"), ("dn_out", "out_proj")):
                out[s + a] = f32(src, f"{p}linear_attn.{b}.weight")
        else:
            qp = f32(src, p + "self_attn.q_proj.weight")
            out[s + "q"], out[s + "q_gate"] = qp[q_rows(False)], qp[q_rows(True)]
            for m in ("k", "v", "o"):
                out[s + m] = f32(src, f"{p}self_attn.{m}_proj.weight")
    return out


def expected_fixed(src: dict) -> dict:
    """{stored name: fp32 tensor} for every class stored exactly."""
    out = {"final_norm": 1.0 + f32(src, "norm.weight")}
    for i, kind in enumerate(TYPES):
        p, s = f"layers.{i}.", f"layers.{i}."
        out[s + "in_norm"] = 1.0 + f32(src, p + "input_layernorm.weight")
        out[s + "post_norm"] = 1.0 + f32(src, p + "post_attention_layernorm.weight")
        out[s + "router"] = f32(src, p + "mlp.gate.weight")
        out[s + "sh_router"] = f32(src, p + "mlp.shared_expert_gate.weight").reshape(-1)
        if kind == "linear_attention":
            q = p + "linear_attn."
            out.update({s + "dn_a": f32(src, q + "in_proj_a.weight"), s + "dn_b": f32(src, q + "in_proj_b.weight"),
                        s + "dn_conv": f32(src, q + "conv1d.weight")[:, 0, :], s + "dn_A_log": f32(src, q + "A_log"),
                        s + "dn_dt_bias": f32(src, q + "dt_bias"), s + "dn_norm": f32(src, q + "norm.weight")})
        else:
            out[s + "q_norm"] = 1.0 + f32(src, p + "self_attn.q_norm.weight")
            out[s + "k_norm"] = 1.0 + f32(src, p + "self_attn.k_norm.weight")
    return out


def bits_of(name: str) -> int:
    return 8 if name == "embed" or name.endswith(".v") else 4  # the measured default set (G516)


# ---- the file against independently transformed sources ----------------------------------------------------------
def test_q35_tiny_roundtrip_every_class(tiny, cbin):
    src = tiny[1]
    fixed, lin = expected_fixed(src), expected_linears(src)
    for name, want in fixed.items():
        t = cbin.tensors[name]
        assert t["dtype"] == "f32" and t["shape"] == list(want.shape), name
        assert torch.equal(cbin.get(name), want), name
    for name, w in lin.items():
        qw, sc, off, bits, group = cbin.linear(name)
        want = quantize_weight(w, bits_of(name), 128)
        assert (bits, group) == (bits_of(name), 128), name
        assert cbin.linears[name] == {"bits": bits, "group": 128, "n": w.shape[0], "k": w.shape[1],
                                      "has_offsets": bits == 4, "has_bias": False}, name
        assert torch.equal(qw, want[0]) and torch.equal(sc, want[1]), name
        wo = want[2]
        assert (off is None) == (wo is None) and (off is None or wo is None or torch.equal(off, wo)), name
    cos, sin = qb.rope_cos_sin(text_config(), torch.arange(MAX_LEN), torch.float32)  # [n, rot / 2]
    assert torch.equal(cbin.get("rope_cos"), torch.cat([cos, cos], -1))
    assert torch.equal(cbin.get("rope_sin"), torch.cat([sin, sin], -1))
    experts = {f"layers.{i}.experts" for i in range(LAYERS)}
    stored = {n for n in cbin.tensors if "." not in n or not n.endswith((".qweight", ".scales", ".offsets"))}
    assert stored == set(fixed) | experts | {"rope_cos", "rope_sin"}  # nothing unexplained in the file
    assert set(cbin.linears) == set(lin)


def expert_slot(src: dict, li: int, e: int, group: int) -> bytes:
    """engine_load.cu's CPU slot: [gate w | up w | down w | gate s | gate o | up s | up o | down s | down o]."""
    cpu = [to_cpu_layout(*quantize_weight(f32(src, f"layers.{li}.mlp.experts.{e}.{m}_proj.weight"), 4, group), 4)
           for m in PARTS]
    raw = b"".join(w.numpy().tobytes() for w, _, _ in cpu)
    raw += b"".join(s.numpy().tobytes() + o.numpy().tobytes() for _, s, o in cpu)
    return raw + b"\0" * (-len(raw) % 256)


def test_expert_slot_is_cpu_layout(tiny, cbin):
    mo = cbin.config["moe"]
    assert mo["layout"] == "cpu" and mo["symmetric"] is False and mo["bits"] == [4, 4, 4] and mo["inter"] == INTER
    assert mo["layers"] == [True] * LAYERS and mo["group"] == 128
    assert mo["slot_bytes"] == moe.expert_raw_bytes(H, INTER, 128, symmetric=False)
    wb, s = INTER * H // 2, INTER * (H // 128) * 2  # hidden == inter here: every scale part has s bytes
    # offs[3 * part + field], field in (weights, scales, offsets)
    assert mo["offs"] == [0, 3 * wb, 3 * wb + s, wb, 3 * wb + 2 * s, 3 * wb + 3 * s, 2 * wb, 3 * wb + 4 * s, 3 * wb + 5 * s]
    for li in range(LAYERS):
        t = cbin.tensors[f"layers.{li}.experts"]
        assert t["dtype"] == "u8" and t["shape"] == [NEXP, mo["slot_bytes"]]
        raw = cbin.raw(f"layers.{li}.experts")
        for e in range(NEXP):
            assert raw[e * mo["slot_bytes"]:(e + 1) * mo["slot_bytes"]] == expert_slot(tiny[1], li, e, 128), (li, e)


def test_expert_layout_matches_the_engine_kernel(tiny):
    """runtime/qlinear.py's to_cpu_layout (used above) and the C++ cm_to_cpu_layout the engines run give one layout."""
    import carthage_cpu
    q = quantize_weight(f32(tiny[1], "layers.0.mlp.experts.1.down_proj.weight"), 4, 128)
    assert all(torch.equal(a, b) for a, b in zip(to_cpu_layout(*q, 4), carthage_cpu.to_cpu_layout(*q, 128, False), strict=True))


def test_q_split_matches_oracle(tiny):
    """The split weights reproduce the oracle's query and gate (runtime/engine.py FloatOracle.layer: q_proj's output
    viewed [n, heads, 2 D], query = [..., :D], gate = [..., D:]) on unquantised weights."""
    qp = f32(tiny[1], "layers.1.self_attn.q_proj.weight").double()
    q, gate = cq.split_q(qp, HEADS, D)
    h = torch.randn(5, H, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    full = (h @ qp.T).view(5, HEADS, 2 * D)
    assert torch.allclose((h @ q.T).view(5, HEADS, D), full[..., :D], rtol=0, atol=1e-12)
    assert torch.allclose(h @ gate.T, full[..., D:].reshape(5, HEADS * D), rtol=0, atol=1e-12)


def test_q_split_two_heads(tiny, cbin):
    """Per head, not per half: with two heads the query rows are [0, D) and [2D, 3D), the gate rows the other two
    blocks. A split by halves would put head 0's gate in the query."""
    assert HEADS >= 2
    qp = f32(tiny[1], "layers.1.self_attn.q_proj.weight")
    q, gate = cq.split_q(qp, HEADS, D)
    assert torch.equal(q, torch.cat([qp[0:D], qp[2 * D:3 * D]])) and torch.equal(gate, torch.cat([qp[D:2 * D], qp[3 * D:]]))
    assert not torch.equal(q, qp[:HEADS * D])
    assert cbin.linears["layers.1.q"]["n"] == cbin.linears["layers.1.q_gate"]["n"] == HEADS * D


def test_same_shape_tensors_not_swapped(tiny, cbin):
    src = tiny[1]
    a, b = f32(src, "layers.0.linear_attn.in_proj_a.weight"), f32(src, "layers.0.linear_attn.in_proj_b.weight")
    assert not torch.equal(a, b)
    assert torch.equal(cbin.get("layers.0.dn_a"), a) and torch.equal(cbin.get("layers.0.dn_b"), b)
    assert torch.equal(cbin.get("layers.0.dn_A_log"), f32(src, "layers.0.linear_attn.A_log"))
    assert not torch.equal(cbin.get("layers.0.dn_A_log"), cbin.get("layers.0.dn_dt_bias"))
    assert not torch.equal(cbin.get("layers.0.in_norm"), cbin.get("layers.0.post_norm"))
    assert not torch.equal(cbin.get("layers.0.in_norm"), cbin.get("layers.2.in_norm"))
    for li in range(LAYERS):  # gate / up share a shape; so do the experts of a layer and the layers
        for e in range(NEXP):
            for pi, m in enumerate(PARTS):
                w = f32(src, f"layers.{li}.mlp.experts.{e}.{m}_proj.weight")
                want = dequantize_weight(*quantize_weight(w, 4, 128), 4, 128).T
                assert torch.equal(cbin.expert(li, e, pi), want), (li, e, m)
        slots = np.frombuffer(cbin.raw(f"layers.{li}.experts"), dtype=np.uint8).reshape(NEXP, -1)
        assert len({s.tobytes() for s in slots}) == NEXP
    assert not torch.equal(cbin.get("layers.1.k.qweight"), cbin.get("layers.1.v.qweight"))
    assert not torch.equal(cbin.get("layers.0.sh_gate.qweight"), cbin.get("layers.0.sh_up.qweight"))


def test_fixed_classes_are_exact(tiny, cbin):
    """Router, dn_a / dn_b, the shared gate and the norms read back bit-equal to the bf16 source in fp32; the source
    holds values fp16 cannot (G506), and 1 + w is the fp32 sum (an fp16 sum rounds to 2^-10 steps)."""
    src = tiny[1]
    router = f32(src, "layers.0.mlp.gate.weight")
    assert not torch.equal(router.half().float(), router)  # the fixture would catch fp16 storage
    for name in ("router", "sh_router", "dn_a", "dn_b", "dn_conv", "dn_A_log", "dn_dt_bias", "dn_norm", "in_norm",
                 "post_norm"):
        assert cbin.tensors[f"layers.0.{name}"]["dtype"] == "f32"
    assert cbin.get("layers.0.router").numpy().tobytes() == router.numpy().tobytes()
    a = f32(src, "layers.0.linear_attn.in_proj_a.weight")
    assert cbin.get("layers.0.dn_a").numpy().tobytes() == a.numpy().tobytes()
    w = f32(src, "layers.0.input_layernorm.weight")
    assert torch.equal(cbin.get("layers.0.in_norm"), 1.0 + w)
    assert not torch.equal(cbin.get("layers.0.in_norm"), (1.0 + w.half()).float())
    assert torch.equal(cbin.get("layers.0.dn_norm"), f32(src, "layers.0.linear_attn.norm.weight"))  # the gain, no 1 +


# ---- header ----------------------------------------------------------------------------------------------------------
def test_header_requires_and_config(cbin):
    h, c = cbin.header, cbin.config
    assert h["format"] == 1
    assert h["requires"] == ["layer_types", "attn_gate", "partial_rotary", "moe_cpu_slots", "f32_norms"]
    assert c["layer_types"] == ["deltanet", "attention", "deltanet"] and "deltanet_layers" not in c and "raw" not in c
    assert c["model_type"] == "qwen3_5_moe" and c["attn_gate"] is True and c["rotary_dim"] == 16 and c["norm_offset"] is True
    assert (c["dn_key_heads"], c["dn_value_heads"], c["dn_key_dim"], c["dn_value_dim"], c["dn_conv"]) == (KH, VH, DK, DV, CONV)
    assert c["tied_embeddings"] is False and c["hidden"] == H and c["layers"] == LAYERS
    assert h["quant"]["classes"]["experts"] == {"bits": 4, "group": 128, "symmetric": False}
    assert h["quant"]["classes"]["embed"] == {"bits": 8, "group": 128, "symmetric": True}
    offs = sorted((t["offset"], t["nbytes"]) for t in cbin.tensors.values())
    assert all(o % 256 == 0 for o, _ in offs)
    assert all(o + n <= o2 for (o, n), (o2, _) in zip(offs, offs[1:], strict=False))  # no overlap
    assert cbin.base + offs[-1][0] + -(-offs[-1][1] // 256) * 256 == len(cbin.data)


def test_eos_from_generation_config(cbin):
    assert cbin.config["eos_token_ids"] == [7, 5]


def test_source_is_hashes_not_a_path(tiny, cbin):
    src = cbin.header["source"]
    files = sorted(p.name for p in tiny[0].glob("*.safetensors"))
    assert sorted(src["shards"]) == files and src["revision"] is None
    for f in files:
        assert src["shards"][f] == hashlib.sha256((tiny[0] / f).read_bytes()).hexdigest()
    assert src["config_sha256"] == hashlib.sha256((tiny[0] / "config.json").read_bytes()).hexdigest()
    assert str(tiny[0]) not in json.dumps(cbin.header) and str(tiny[0].parent) not in json.dumps(cbin.header)


def test_per_tensor_sha256(cbin):
    assert len(cbin.tensors) > 40
    for name, t in cbin.tensors.items():
        assert t["sha256"] == hashlib.sha256(cbin.raw(name)).hexdigest(), name
    assert cbin.header["blob_sha256"] == hashlib.sha256(cbin.data[cbin.base:]).hexdigest()
    assert cbin_checksum.verify(str(cbin.path)) is True


@pytest.mark.skipif(not EXE.exists(), reason="build/carthage-native absent")
def test_native_verify_accepts_the_checksum(cbin):
    """`carthage-native verify` hashes the blob on the CPU (no CUDA context): the in-stream digest is the file's."""
    r = subprocess.run([str(EXE), "verify", str(cbin.path)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and " ok" in r.stdout, r.stdout + r.stderr


def test_converter_is_deterministic(tiny, cbin, tmp_path):
    """The bytes depend on neither the output path nor the thread count (N5 G501)."""
    out = tmp_path / "elsewhere" / "other-name.cbin"
    out.parent.mkdir()
    cq.convert(str(tiny[0]), str(out), max_len=MAX_LEN, threads=1)
    assert out.read_bytes() == cbin.data


def test_cli_writes_the_same_file_and_its_stats(tiny, cbin, tmp_path):
    out = tmp_path / "cli.cbin"
    r = subprocess.run([sys.executable, str(ROOT / "tools/convert_q35.py"), str(tiny[0]), str(out), "--max-len",
                        str(MAX_LEN), "--threads", "3"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert out.read_bytes() == cbin.data
    stats = json.loads(Path(str(out) + ".convert.json").read_text())
    assert [x["after"] for x in stats["rss_kb"]] == ["lm_head", "embed"] + [f"layer {i}" for i in range(LAYERS)]
    assert all(x["ru_maxrss_kb"] > 0 for x in stats["rss_kb"])
    assert {"hash_source", "lm_head", "embed", "verify"} <= set(stats["seconds"])
    assert len(stats["seconds"]["layers"]) == LAYERS and stats["file_bytes"] == len(cbin.data)


def test_layers_option_writes_a_refused_partial_file(tiny, cbin, tmp_path):
    """--layers N (the first-layer check): the first N layers' tensors, byte-equal to the full file's, in a file no
    reader may load as the model."""
    out = tmp_path / "part.cbin"
    cq.convert(str(tiny[0]), str(out), max_len=MAX_LEN, threads=2, n_layers=2)
    part = Cbin(out)
    assert part.header["partial_layers"] == 2 and "partial_layers" in part.header["requires"]
    assert not any(n.startswith("layers.2.") for n in part.tensors) and "layers.1.q.qweight" in part.tensors
    for name, t in part.tensors.items():
        assert t["sha256"] == cbin.tensors[name]["sha256"] and t["offset"] == cbin.tensors[name]["offset"], name
    assert cbin_checksum.verify(str(out)) is True


def test_default_widths_are_the_measured_set(tiny, tmp_path):
    """S3 (held-out, G516): every class W4 group 128 with offsets, the embedding and attention v at W8."""
    w = cq.resolve_widths(None)
    assert {c for c, d in w.items() if d["bits"] == 8} == {"embed", "v"}
    assert all(d["group"] == 128 for d in w.values())
    out = tmp_path / "d.cbin"
    cq.convert(str(tiny[0]), str(out), max_len=MAX_LEN, threads=2)
    c = Cbin(out)
    assert c.linears["layers.1.v"]["bits"] == 8 and not c.linears["layers.1.v"]["has_offsets"]
    assert c.linears["layers.1.k"]["bits"] == 4 and c.linears["layers.1.k"]["has_offsets"]


def test_widths_spec(tiny, tmp_path):
    out = tmp_path / "w8.cbin"
    cq.convert(str(tiny[0]), str(out), max_len=MAX_LEN, threads=2, widths={"head": {"bits": 8}, "k": {"group": 64}})
    c = Cbin(out)
    w = tiny[1]["lm_head.weight"].float()
    assert c.linears["lm_head"]["bits"] == 8 and not c.linears["lm_head"]["has_offsets"]
    assert torch.equal(c.get("lm_head.qweight"), quantize_weight(w, 8, 128)[0])
    assert c.linears["layers.1.k"]["group"] == 64 and c.linears["layers.1.v"]["group"] == 128
    assert c.header["quant"]["classes"]["head"] == {"bits": 8, "group": 128, "symmetric": True}
    for bad in ({"experts": {"bits": 8}}, {"nope": {"bits": 4}}, {"head": {"bits": 5}}, {"q": {"symmetric": True}},
                {"k": {"group": 96}}, {"head": {"depth": 1}}):
        with pytest.raises(ValueError):
            cq.convert(str(tiny[0]), str(tmp_path / "bad.cbin"), max_len=MAX_LEN, widths=bad)
    assert not (tmp_path / "bad.cbin").exists()


def test_unknown_or_missing_source_tensor_is_refused(tiny, tmp_path):
    """A checkpoint with a tensor the writer would drop, or with a wrong shape, is never converted."""
    import shutil
    d = tmp_path / "ckpt"
    shutil.copytree(tiny[0], d)
    extra = json.dumps({PRE + "mtp.0.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode()
    extra += b" " * (-len(extra) % 8)
    (d / "model-00002-of-00002.safetensors").write_bytes(struct.pack("<Q", len(extra)) + extra + b"\0" * 4)
    with pytest.raises(ValueError, match="mtp"):
        cq.convert(str(d), str(tmp_path / "x.cbin"), max_len=MAX_LEN)
    assert not (tmp_path / "x.cbin").exists()


# ---- the quantiser -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("n, rows", [(37, 8), (16, 16), (5, 4096), (33, 7)])
def test_chunked_quantiser_byte_equal(bits, n, rows):
    """Groups run along a row, so quantising row chunks is exact: the chunked wrapper returns quantize_weight's bytes."""
    w = (torch.randn(n * 4, 256, generator=torch.Generator().manual_seed(n)) * 0.3).to(torch.bfloat16)
    got, want = cq.quantize_rows(w, bits, 128, rows=rows), quantize_weight(w, bits, 128)
    for a, b in zip(got, want, strict=True):
        assert (a is None) == (b is None)
        if a is not None and b is not None:
            assert a.dtype == b.dtype and a.shape == b.shape and a.numpy().tobytes() == b.numpy().tobytes()


# ---- the cost model --------------------------------------------------------------------------------------------------
def test_cost_model_reads_cpu_layout(cbin):
    """tools/carthage_cost/moe.py takes symmetry from a CPU-layout header (through `offs` it would compare scale
    bytes of the wrong parts) and its slot equals the stored one."""
    sym = moe.symmetric_experts(str(cbin.path), cbin.header)
    assert sym is False
    s = moe.shape(cbin.header, sym)
    assert s["raw"] == s["slot_bytes"] == cbin.config["moe"]["slot_bytes"]
    assert (s["layers"], s["E"], s["k"], s["H"], s["I"], s["group"]) == (LAYERS, NEXP, TOPK, H, INTER, 128)
    assert moe.expert_cpu_offs(H, INTER, 128, False) == cbin.config["moe"]["offs"]
    assert moe.expert_raw_bytes(2048, 512, 128, symmetric=False) == 1_671_168  # the design's KAT slot
    assert moe.expert_raw_bytes(2048, 512, 128, symmetric=True) == 1_622_016


# ---- the file as a model -----------------------------------------------------------------------------------------
class FileCheckpoint(E.FloatCheckpoint):
    """The .cbin under the checkpoint's canonical names, for FloatOracle: quantised matrices dequantised to fp32
    [N, K], q_proj rebuilt from q / q_gate, the conv unsqueezed. Norm gains come back as stored (1 + w already
    applied), so the oracle built on it runs with norm_offset off."""

    def __init__(self, c: Cbin):  # no shard is opened: every read below comes from the .cbin
        self.c, self.where = c, {}

    def _lin(self, name: str) -> torch.Tensor:
        qw, sc, off, bits, group = self.c.linear(name)
        return dequantize_weight(qw, sc, off, bits, group).T.contiguous()

    def get(self, name: str, rows=None) -> torch.Tensor:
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
            q, g = self._lin(p + "q").view(HEADS, D, H), self._lin(p + "q_gate").view(HEADS, D, H)
            return torch.cat([q, g], 1).reshape(2 * HEADS * D, H)
        _, _, e, m, _ = rest.split(".")  # mlp.experts.E.M_proj.weight
        return c.expert(i, int(e), PARTS.index(m[:-5]))


class QuantisedSource(E.FloatCheckpoint):
    """The source checkpoint with every class the file quantises replaced by quantize_weight's dequantisation of it
    (the design's section 3 emulation); the q split is quantised per part, as the file stores it."""

    def get(self, name: str, rows=None) -> torch.Tensor:
        w = super().get(name).float()
        if name == "model.embed_tokens.weight":
            w = self._dq(w, 8)
        elif name.endswith("self_attn.q_proj.weight"):
            q, g = (self._dq(w[q_rows(gate)], 4).view(HEADS, D, H) for gate in (False, True))
            w = torch.cat([q, g], 1).reshape(2 * HEADS * D, H)
        elif w.dim() == 2 and w.shape[0] > VH and not name.endswith("mlp.gate.weight"):
            w = self._dq(w, 8 if name.endswith("self_attn.v_proj.weight") else 4)
        return w if rows is None else w[rows]

    @staticmethod
    def _dq(w: torch.Tensor, bits: int) -> torch.Tensor:
        return dequantize_weight(*quantize_weight(w, bits, 128), bits, 128).T.contiguous()


def test_file_backed_logits_equal_oracle(tiny, cbin):
    """The file read back as a model: FloatOracle over the file's tensors gives, bit for bit, the logits of FloatOracle
    over the source with the quantised classes replaced by their dequantisation. Any tensor stored under the wrong
    name, a wrong q split, a wrong expert slot or a wrong norm fold changes the logits. The model's geometry is taken
    from the source directory (a header-to-ModelConfig reader is stage 4)."""
    ids = torch.randint(0, VOCAB, (12,), generator=torch.Generator().manual_seed(3)).tolist()
    ref = E.FloatOracle(str(tiny[0]), max_len=MAX_LEN)
    ref.ckpt = QuantisedSource(str(tiny[0]))
    want = ref.forward(ids)
    eng = E.FloatOracle(str(tiny[0]), max_len=MAX_LEN)
    eng.ckpt = FileCheckpoint(cbin)
    eng.cfg = dataclasses.replace(eng.cfg, norm_offset=False)  # the file's gains are 1 + w already
    eng.rope_cos, eng.rope_sin = cbin.get("rope_cos"), cbin.get("rope_sin")
    got = eng.forward(ids)
    assert torch.isfinite(want).all() and float(want.abs().max()) > 1e-3
    assert torch.equal(got, want), float((got - want).abs().max())
    plain = E.FloatOracle(str(tiny[0]), max_len=MAX_LEN).forward(ids)  # the comparison is not vacuous:
    assert not torch.equal(plain, want)                              # quantisation moves the logits


def test_truncated_shard_is_refused_before_any_work(tmp_path: Path) -> None:
    """A shard shorter than its own header says fails at the start, not at the last layer's read (G511)."""
    src = tmp_path / "src"
    write_checkpoint(src)
    shard = sorted(src.glob("*.safetensors"))[-1]
    with open(shard, "r+b") as f:
        f.truncate(shard.stat().st_size - 64)
    with pytest.raises(ValueError, match="beyond the file"):
        cq.convert(str(src), str(tmp_path / "out.cbin"), max_len=MAX_LEN)
