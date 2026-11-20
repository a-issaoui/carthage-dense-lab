"""N35 stage 2: tools/convert_q35.py, the streaming checkpoint-to-.cbin writer for qwen3_5_moe
(research/n5/plans/2026-11-17_kat_stage2_format_converter.md, section 5), on a tiny synthetic checkpoint built here:
the real checkpoint's tensor names and bf16 storage, 3 layers (DeltaNet, attention, DeltaNet), 2 attention heads,
4 experts, distinct random values per tensor.

CPU only. Every expected value is computed here from the source tensors with `quantize_weight` and transforms written
in this file (the q split by row index, 1 + w, the slot order), not with the converter's helpers. The file is read
back by `Cbin` (tests/q35_tiny.py, with the checkpoint builder; shared with tools/make_q35_fixtures.py), which
parses the header itself.

Not here: the native reader's refusals (`build/carthage-native` opens CUDA before it parses a header) and the split
independence fixture (stage 4)."""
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
from q35_tiny import PARTS, PRE, Cbin, Tiny, file_oracle
import runtime.engine as E
from runtime.qlinear import dequantize_weight, quantize_weight, to_cpu_layout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cbin_checksum  # noqa: E402
import convert_q35 as cq  # noqa: E402
from carthage_cost import moe  # noqa: E402

EXE = ROOT / "build/carthage-native"
# hidden 256 at group 128: two groups per row, so a wrong order of the scales cannot pass (review, G511)
H, HEADS, KVH, D, VOCAB, LAYERS, NEXP, TOPK, INTER = 256, 2, 1, 64, 96, 3, 4, 2, 128
KH, VH, DK, DV, CONV = 2, 4, 32, 64, 4
TYPES = ["linear_attention", "full_attention", "linear_attention"]
MAX_LEN = 64


TINY = Tiny(hidden=H, heads=HEADS, kv_heads=KVH, head_dim=D, vocab=VOCAB, types=tuple(TYPES), experts=NEXP, topk=TOPK,
            inter=INTER, key_heads=KH, value_heads=VH, key_dim=DK, value_dim=DV, conv=CONV)
text_config, write_checkpoint = TINY.text_config, TINY.write_checkpoint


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
    eng = file_oracle(str(tiny[0]), cbin, max_len=MAX_LEN)  # the file's weights, 1 + w gains and RoPE rows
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


# ---- the error-minimising quantiser and its importance file (N5 KAT format study) --------------------------------
def importance_file(src: dict, path: Path, seed: int = 7, skip_expert: tuple = (0, 1)) -> dict:
    """An input-moment file over the tiny checkpoint: per linear input, a sum of squares and a row count; one expert
    (`skip_expert`: layer, expert) has no rows, as an expert the calibration text never routed to."""
    g = torch.Generator().manual_seed(seed)
    sums, ns = {}, {}
    for name, t in src.items():
        if not name.endswith(".weight") or t.dim() != 2 or name.endswith(("up_proj.weight", "mlp.gate.weight")):
            continue
        if name.endswith(("in_proj_a.weight", "in_proj_b.weight", "shared_expert_gate.weight", "embed_tokens.weight")):
            continue
        n = int(torch.randint(3, 40, (1,), generator=g))
        name = "model." + name[len(PRE):] if name.startswith(PRE) else name  # the converter's canonical names
        if name == f"model.layers.{skip_expert[0]}.mlp.experts.{skip_expert[1]}.gate_proj.weight":
            n = 0
        sums[name] = torch.rand(t.shape[1], generator=g, dtype=torch.float64) * n * (0.1 + 10 * (torch.rand(1, generator=g) > 0.5))
        ns[name] = n
    blob = {"format": cq.IMPORTANCE_FORMAT, "sum": sums, "n": ns, "meta": {"texts": ["synthetic"], "tokens": 123}}
    torch.save(blob, path)
    return blob


def test_importance_reader_pools_experts_and_shares_the_gate_up_input(tiny, tmp_path):
    blob = importance_file(tiny[1], tmp_path / "imp.pt")
    imp = cq.Importance(str(tmp_path / "imp.pt"))
    p = "model.layers.0."
    # dense: the mean square; up_proj and q / q_gate read their input's entry
    want = blob["sum"][p + "mlp.shared_expert.gate_proj.weight"] / blob["n"][p + "mlp.shared_expert.gate_proj.weight"]
    assert torch.allclose(imp.dense(p + "mlp.shared_expert.up_proj.weight", H), want)
    # experts: (S_e + n0 mu) / (n_e + n0), mu the layer's pooled mean, n0 the mean row count of the layer's experts
    S = [blob["sum"][f"{p}mlp.experts.{e}.down_proj.weight"] for e in range(NEXP)]
    n = [blob["n"][f"{p}mlp.experts.{e}.down_proj.weight"] for e in range(NEXP)]
    mu, n0 = sum(S) / sum(n), sum(n) / NEXP
    assert torch.allclose(imp.expert(0, 2, "down", INTER, NEXP), (S[2] + n0 * mu) / (n[2] + n0))
    # the expert with no rows takes the layer's mean
    Sg = [blob["sum"][f"{p}mlp.experts.{e}.gate_proj.weight"] for e in range(NEXP)]
    ng = [blob["n"][f"{p}mlp.experts.{e}.gate_proj.weight"] for e in range(NEXP)]
    assert torch.allclose(imp.expert(0, 1, "up", H, NEXP), torch.stack(Sg).sum(0) / sum(ng))
    with pytest.raises(ValueError):
        imp.dense(p + "mlp.shared_expert.up_proj.weight", H + 1)  # a length other than the input's
    with pytest.raises(ValueError):
        imp.dense("model.layers.9.linear_attn.out_proj.weight", H)  # not in the file


def test_search_widths_write_the_search_quantiser(tiny, tmp_path):
    importance_file(tiny[1], tmp_path / "imp.pt")
    out = tmp_path / "s.cbin"
    widths = {"experts": {"search": True}, "head": {"search": True}, "dn_out": {"search": True}, "q_gate": {"search": True}}
    cq.convert(str(tiny[0]), str(out), max_len=MAX_LEN, threads=2, widths=widths, importance=str(tmp_path / "imp.pt"))
    c = Cbin(out)
    imp = cq.Importance(str(tmp_path / "imp.pt"))
    w = tiny[1]["lm_head.weight"].float()
    assert torch.equal(c.get("lm_head.qweight"), quantize_weight(w, 4, 128, imp=imp.dense("lm_head.weight", H), search=True)[0])
    assert not torch.equal(c.get("lm_head.qweight"), quantize_weight(w, 4, 128)[0]) or \
        not torch.equal(c.get("lm_head.scales"), quantize_weight(w, 4, 128)[1])
    w = f32(tiny[1], "layers.0.linear_attn.out_proj.weight")
    got = quantize_weight(w, 4, 128, imp=imp.dense("model.layers.0.linear_attn.out_proj.weight", w.shape[1]), search=True)
    assert got[2] is not None
    assert torch.equal(c.get("layers.0.dn_out.scales"), got[1]) and torch.equal(c.get("layers.0.dn_out.offsets"), got[2])
    qg = f32(tiny[1], "layers.1.self_attn.q_proj.weight")[q_rows(True)]
    got = quantize_weight(qg, 4, 128, imp=imp.dense("model.layers.1.self_attn.q_proj.weight", H), search=True)
    assert torch.equal(c.get("layers.1.q_gate.scales"), got[1])
    # a class without the search keeps the min-max bytes
    k = f32(tiny[1], "layers.1.self_attn.k_proj.weight")
    assert torch.equal(c.get("layers.1.k.scales"), quantize_weight(k, 4, 128)[1])
    # every expert slot: the search with that expert's pooled importance, per part
    slot = c.config["moe"]["slot_bytes"]
    for li in range(LAYERS):
        raw = c.raw(f"layers.{li}.experts")
        for e in range(NEXP):
            cpu = [to_cpu_layout(*quantize_weight(f32(tiny[1], f"layers.{li}.mlp.experts.{e}.{m}_proj.weight"), 4, 128,
                                                  imp=imp.expert(li, e, m, INTER if m == "down" else H, NEXP), search=True), 4)
                   for m in PARTS]
            want = b"".join(x.numpy().tobytes() for x, _, _ in cpu)
            want += b"".join(s.numpy().tobytes() + o.numpy().tobytes() for _, s, o in cpu)
            assert raw[e * slot:(e + 1) * slot] == want + b"\0" * (-len(want) % 256), (li, e)
    q = c.header["quant"]
    assert q["classes"]["experts"] == {"bits": 4, "group": 128, "symmetric": False, "search": True}
    assert q["classes"]["k"] == {"bits": 4, "group": 128, "symmetric": False}  # unchanged where not searched
    assert q["importance"]["sha256"] == cq.file_sha256(str(tmp_path / "imp.pt"))
    assert q["importance"]["meta"] == {"texts": ["synthetic"], "tokens": 123}
    assert str(tmp_path) not in json.dumps(c.header)
    assert cbin_checksum.verify(str(out)) is True


def test_search_without_importance_is_unweighted(tiny, tmp_path):
    out = tmp_path / "u.cbin"
    cq.convert(str(tiny[0]), str(out), max_len=MAX_LEN, threads=2, widths={"o": {"search": True}})
    c = Cbin(out)
    o = f32(tiny[1], "layers.1.self_attn.o_proj.weight")
    assert torch.equal(c.get("layers.1.o.scales"), quantize_weight(o, 4, 128, search=True)[1])
    assert "importance" not in c.header["quant"]


def test_search_widths_refused(tiny, tmp_path):
    importance_file(tiny[1], tmp_path / "imp.pt")
    for bad in ({"v": {"search": True}}, {"embed": {"search": True}}, {"head": {"search": 1}},
                {"head": {"bits": 8, "search": True}}):
        with pytest.raises(ValueError):
            cq.convert(str(tiny[0]), str(tmp_path / "bad.cbin"), max_len=MAX_LEN, widths=bad)
    with pytest.raises(ValueError, match="importance"):  # an importance file no class would read
        cq.convert(str(tiny[0]), str(tmp_path / "bad.cbin"), max_len=MAX_LEN, importance=str(tmp_path / "imp.pt"))
    blob = torch.load(tmp_path / "imp.pt", weights_only=True)
    k0 = next(iter(blob["n"]))
    for bad_n in (1.9, True):  # a row count that is not an integer is refused, not truncated
        torch.save({**blob, "n": {**blob["n"], k0: bad_n}}, tmp_path / "badn.pt")
        with pytest.raises(ValueError, match="integer"):
            cq.Importance(str(tmp_path / "badn.pt"))
    zero = next(k for k, v in blob["n"].items() if v == 0)  # the expert with no rows: its sum must be zero
    torch.save({**blob, "sum": {**blob["sum"], zero: blob["sum"][zero] + 1.0}}, tmp_path / "zero.pt")
    with pytest.raises(ValueError, match="zero rows"):
        cq.Importance(str(tmp_path / "zero.pt"))
    # a stray expert id (beyond the model's experts) is never pooled
    stray = "model.layers.0.mlp.experts.999.down_proj.weight"
    torch.save({**blob, "sum": {**blob["sum"], stray: torch.full((INTER,), 1e6, dtype=torch.float64)},
                "n": {**blob["n"], stray: 1000}}, tmp_path / "stray.pt")
    assert torch.equal(cq.Importance(str(tmp_path / "stray.pt")).expert(0, 2, "down", INTER, NEXP),
                       cq.Importance(str(tmp_path / "imp.pt")).expert(0, 2, "down", INTER, NEXP))
    # moments beyond float32's range are read as float64 (the search normalises them)
    big = {k: v * 1e100 for k, v in blob["sum"].items()}
    torch.save({**blob, "sum": big}, tmp_path / "big.pt")
    ib = cq.Importance(str(tmp_path / "big.pt"))
    w = f32(tiny[1], "layers.0.linear_attn.out_proj.weight")
    v = ib.dense("model.layers.0.linear_attn.out_proj.weight", w.shape[1])
    assert bool(torch.isfinite(v).all()) and bool(torch.isfinite(ib.expert(0, 2, "down", INTER, NEXP)).all())
    quantize_weight(w, 4, 128, imp=v, search=True)
    # a partial file whose planned tensors have no searched class does not take the importance (layer 0 is DeltaNet)
    with pytest.raises(ValueError, match="nothing would read it"):
        cq.convert(str(tiny[0]), str(tmp_path / "bad.cbin"), max_len=MAX_LEN, n_layers=1,
                   widths={"q": {"search": True}}, importance=str(tmp_path / "imp.pt"))
    torch.save({"format": "other", "sum": {}, "n": {}, "meta": {}}, tmp_path / "wrong.pt")
    with pytest.raises(ValueError, match="format"):
        cq.convert(str(tiny[0]), str(tmp_path / "bad.cbin"), max_len=MAX_LEN, widths={"o": {"search": True}},
                   importance=str(tmp_path / "wrong.pt"))
    assert not (tmp_path / "bad.cbin").exists()
