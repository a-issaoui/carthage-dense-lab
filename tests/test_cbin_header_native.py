"""N35 stage 4, package P4: native/cbin_header.h, the .cbin header read and validated on the CPU before any device is
selected (research/n5/plans/2026-11-17_kat_stage4_native_decode.md; N5 G510, G522, G523). build/cbin_header prints
what the engine's loader parses with the same functions; each refusal below is the tiny qwen3_5_moe file of
tools/make_q35_fixtures.py with its header rewritten.

CPU only: the binary links no CUDA library and reads the header's bytes, never the blobs. Fails, not skips, without
the build (make build/cbin_header); the two real headers skip when their files are absent."""
import copy
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_q35_fixtures as mf  # noqa: E402

EXE = ROOT / "build/cbin_header"
KAT = Path("/models/carthage-archive/cbin-kat-dev/kat-dev.cbin")
QWEN3_MOE = Path("/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin")
FEATURES = ["layer_types", "attn_gate", "partial_rotary", "moe_cpu_slots", "f32_norms"]
Header = Dict[str, Any]
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}


def run(path: Path, reader: Optional[str] = None) -> Tuple[int, Dict[str, Any], str]:
    assert EXE.is_file(), "build/cbin_header missing (make build/cbin_header)"
    cmd = [str(EXE), str(path)] + (["--reader", reader] if reader else [])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=ENV)
    return p.returncode, json.loads(p.stdout) if p.returncode == 0 else {}, p.stderr


def split(path: Path) -> Tuple[Header, bytes]:
    """The header and the blob region of a .cbin (magic | u64 header_len | JSON | pad 256 | blobs)."""
    data = path.read_bytes()
    assert data[:8] == b"CBIN0001"
    (hlen,) = struct.unpack("<Q", data[8:16])
    return json.loads(data[16:16 + hlen]), data[(16 + hlen + 255) // 256 * 256:]


def write(path: Path, head: Header, blob: bytes) -> Path:
    text = json.dumps(head).encode()
    raw = b"CBIN0001" + struct.pack("<Q", len(text)) + text
    path.write_bytes(raw + b"\0" * (-len(raw) % 256) + blob)
    return path


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    f = mf.Fixtures(tmp_path_factory.mktemp("q35hdr"))
    f.close()
    return f.out / "tiny.cbin"


@pytest.fixture(scope="module")
def parts(tiny) -> Tuple[Header, bytes]:
    return split(tiny)


@pytest.fixture
def mutated(parts, tmp_path) -> Callable[[Callable[[Header], None]], Path]:
    def make(change: Callable[[Header], None]) -> Path:
        head = copy.deepcopy(parts[0])
        change(head)
        return write(tmp_path / "m.cbin", head, parts[1])
    return make


def refused(path: Path, *needles: str) -> str:
    rc, _, err = run(path)
    assert rc == 1 and all(n in err for n in needles), err
    return err


def cpu_layout(hidden: int, inter: int, group: int, symmetric: bool) -> Tuple[List[int], int]:
    """One expert as the CPU kernel reads it, written from the sizes alone (not from native/cbin_header.h): the three
    W4 code blocks, then per part the fp16 scales and, unless symmetric, the fp16 offsets; padded to 256."""
    sizes = [inter * hidden // 2] * 3
    for n, k in ((inter, hidden), (inter, hidden), (hidden, inter)):
        sizes += [n * (k // group) * 2, 0 if symmetric else n * (k // group) * 2]
    offs = [sum(sizes[:i]) for i in range(9)]
    return offs, (sum(sizes) + 255) // 256 * 256


def test_binary_links_no_cuda():
    p = subprocess.run(["ldd", str(EXE)], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0 and "cuda" not in p.stdout.lower() and "nvidia" not in p.stdout.lower(), p.stdout


def test_tiny_header_is_described(tiny, parts):
    head = parts[0]
    c = head["config"]
    rc, d, err = run(tiny)
    assert rc == 0, err
    assert d["family"] == "qwen3_5_moe" and d["family_checked"] and d["layers"] == c["layers"] == 8
    assert d["layer_types"] == c["layer_types"] and d["layer_type_counts"] == {"attention": 2, "deltanet": 6}
    assert [i for i, t in enumerate(d["layer_types"]) if t == "attention"] == [3, 7]
    assert d["requires"] == head["requires"] == FEATURES and d["partial_layers"] is None
    assert d["tensors"] == len(head["tensors"]) and d["linears"] == len(head["linears"])
    assert d["blob_offset"] == tiny.stat().st_size - len(parts[1]) and d["file_bytes"] == tiny.stat().st_size
    assert d["reader"] == {"name": "family", "implements": FEATURES, "accepted": True, "refusal": None}
    # fp32 gains, routers, DeltaNet parameters and RoPE rows; the experts are bytes
    f32 = {"final_norm", "in_norm", "post_norm", "q_norm", "k_norm", "router", "sh_router", "rope_cos", "rope_sin",
           "dn_a", "dn_b", "dn_A_log", "dn_dt_bias", "dn_conv", "dn_norm"}
    assert {k for k, v in d["dtypes"].items() if set(v) == {"f32"}} == f32 and d["dtypes"]["experts"] == {"u8": 8}


def test_widths_by_class(tiny):
    """The converter's default widths: the embedding and attention v at W8 without offsets, the rest W4 g128 with
    offsets (G516)."""
    _, d, _ = run(tiny)
    w8 = [{"bits": 8, "group": 128, "offsets": False}]
    w4 = [{"bits": 4, "group": 128, "offsets": True}]
    strip = lambda rows: [{k: v for k, v in r.items() if k != "count"} for r in rows]  # noqa: E731
    assert strip(d["widths"]["embed"]) == w8 and strip(d["widths"]["v"]) == w8
    rest = set(d["widths"]) - {"embed", "v"}
    assert rest == {"lm_head", "q", "q_gate", "k", "o", "dn_qkv", "dn_z", "dn_out", "sh_gate", "sh_up", "sh_down"}
    assert all(strip(d["widths"][k]) == w4 for k in rest)


def test_expert_offsets_follow_the_index_map(tiny, parts):
    """The header's offs[3 * part + field] against the engine's order (weights x3, then scales and offsets per part):
    the expected values come from the sizes, and the header's own order is not that order, so an identity copy fails."""
    c = parts[0]["config"]
    mo = c["moe"]
    _, d, _ = run(tiny)
    want, slot = cpu_layout(c["hidden"], mo["inter"], mo["group"], False)
    assert d["moe"]["raw_off"] == want and d["moe"]["raw_bytes"] == slot == mo["slot_bytes"]
    assert d["moe"]["offs"] == mo["offs"] and d["moe"]["offs"] != want
    assert sorted(mo["offs"]) == want and len(set(want)) == 9
    assert [want[0], want[3], want[4], want[1], want[5], want[6], want[2], want[7], want[8]] == mo["offs"]
    assert d["moe"]["layout"] == "cpu" and d["moe"]["symmetric"] is False


def test_engine_order_in_the_header_is_refused(parts, mutated):
    """A header that already carried the engine's order (what an identity copy assumes) is not the CPU layout."""
    c = parts[0]["config"]
    want, _ = cpu_layout(c["hidden"], c["moe"]["inter"], c["moe"]["group"], False)
    refused(mutated(lambda h: h["config"]["moe"].update(offs=want)), "MoE expert slot layout", "CPU layout's offsets")


def test_symmetric_comes_from_the_header(parts, mutated):
    c = parts[0]["config"]
    mo = c["moe"]
    refused(mutated(lambda h: h["config"]["moe"].update(symmetric=True)), "symmetric expert slots", "not implemented")
    want, slot = cpu_layout(c["hidden"], mo["inter"], mo["group"], True)

    def symmetric(h: Header) -> None:  # a consistent symmetric file: no offsets fields, shorter slots
        h["config"]["moe"].update(symmetric=True, slot_bytes=slot,
                                  offs=[want[0], want[3], -1, want[1], want[5], -1, want[2], want[7], -1])
        for n, t in h["tensors"].items():
            if n.endswith(".experts"):
                t.update(nbytes=c["num_experts"] * slot, shape=[c["num_experts"], slot])
    # a consistent one too: refused by name on the CPU, not by the engine's generic slot check after a device is up
    refused(mutated(symmetric), "qwen3_5_moe: symmetric expert slots (moe.symmetric) are not implemented")
    assert want[4] == want[5] and slot < mo["slot_bytes"]
    refused(mutated(lambda h: h["config"]["moe"].pop("symmetric")), "json: missing key 'symmetric'")


def test_the_family_requires_renormalised_routing(parts, mutated):
    """The engine reads norm_topk_prob from the header (default off): the family's files must carry it, true."""
    assert parts[0]["config"]["norm_topk_prob"] is True
    refused(mutated(lambda h: h["config"].pop("norm_topk_prob")), "qwen3_5_moe: norm_topk_prob must be true")
    refused(mutated(lambda h: h["config"].update(norm_topk_prob=False)), "qwen3_5_moe: norm_topk_prob must be true")


def test_unknown_requires_entry_refused_by_name(mutated):
    path = mutated(lambda h: h["requires"].append("paged_kv"))
    rc, d, err = run(path)  # the header is still described; the reader is not accepted
    assert rc == 0 and d["family_checked"], err
    assert d["reader"]["accepted"] is False
    assert d["reader"]["refusal"] == ".cbin header: unsupported required feature 'paged_kv'"
    assert run(path, ",".join(FEATURES + ["paged_kv"]))[1]["reader"]["accepted"] is True


def test_engine_reader_refuses_the_family_by_name(tiny):
    """native/engine_load.cu implements one of the family's features (cbin::engine_features: f32_norms, N5 P5), so its
    read_header throws this message, naming the other four, before a device is selected."""
    _, d, _ = run(tiny, "engine")
    assert d["reader"]["implements"] == ["f32_norms"] and d["reader"]["accepted"] is False
    assert d["reader"]["refusal"] == (".cbin header: unsupported required feature " +
                                      ", ".join(f"'{f}'" for f in FEATURES if f != "f32_norms"))


def test_f32_norms_and_the_row_dtypes_agree_in_every_family(mutated):
    """check_features, the engine's reader and this tool alike (one function): the weight rows are fp32 exactly when
    requires lists f32_norms, whatever the family; a mismatch names the tensor."""
    def fp16_row(h: Header) -> None:
        h["tensors"]["layers.1.post_norm"]["dtype"] = "f16"
    refused(mutated(fp16_row), "layers.1.post_norm: dtype f16, but requires lists 'f32_norms' (every weight row is f32)")

    def other_family(h: Header) -> None:  # not checked as qwen3_5_moe: the cross-check does not depend on the family
        h["config"]["model_type"] = "qwen3_moe"
        h["tensors"]["rope_sin"]["dtype"] = "f16"
    for reader in (None, "engine", ",".join(FEATURES)):
        rc, _, err = run(mutated(other_family), reader)
        assert rc == 1 and "rope_sin: dtype f16, but requires lists 'f32_norms'" in err, err


def test_gpu_packing_reader_refuses_cpu_slots(tiny, mutated):
    """CPU-layout slots pass every size check of the GPU packing (G522): the reader that lacks moe_cpu_slots is
    refused by name, and a header whose layout and `requires` disagree is refused whoever reads it."""
    _, d, _ = run(tiny, ",".join(f for f in FEATURES if f != "moe_cpu_slots"))
    assert d["reader"]["refusal"] == ".cbin header: unsupported required feature 'moe_cpu_slots'"
    refused(mutated(lambda h: h["requires"].remove("moe_cpu_slots")), "uses 'moe_cpu_slots' but requires does not list it")
    refused(mutated(lambda h: h["config"]["moe"].update(layout="gpu")),
            "requires lists 'moe_cpu_slots' but the header does not use it")
    refused(mutated(lambda h: h["config"]["moe"].pop("layout")), "requires lists 'moe_cpu_slots'")
    refused(mutated(lambda h: h["config"]["moe"].update(layout="hybrid")), "config.moe.layout must be")

    def gpu(h: Header) -> None:
        h["requires"].remove("moe_cpu_slots")
        h["config"]["moe"]["layout"] = "gpu"
    refused(mutated(gpu), "qwen3_5_moe: requires does not list 'moe_cpu_slots'")


@pytest.mark.parametrize("name", ["layers.0.router", "layers.0.sh_router", "rope_cos", "rope_sin", "final_norm",
                                  "layers.0.in_norm", "layers.3.q_norm", "layers.0.dn_norm", "layers.0.dn_conv"])
def test_f16_where_the_family_stores_f32_is_refused(mutated, name):
    """The shipped families' loader expects fp16 routers, RoPE rows and gains; this family's are fp32, and the same
    bytes declared fp16 (twice the last dimension, so the table check passes) are refused by name: a weight row by
    check_features (every family), the family's other float tensors by its own check."""
    def f16(h: Header) -> None:
        t = h["tensors"][name]
        t.update(dtype="f16", shape=t["shape"][:-1] + [2 * t["shape"][-1]])
    refused(mutated(f16), name + (": dtype must be f32 (f32_norms), found f16" if name.endswith(".dn_conv") else
                                  ": dtype f16, but requires lists 'f32_norms' (every weight row is f32)"))


def test_f32_without_its_requires_entry_is_refused(mutated):
    refused(mutated(lambda h: h["requires"].remove("f32_norms")), ": dtype f32, but requires does not list 'f32_norms'")


def test_rope_table_shape(parts, mutated):
    c = parts[0]["config"]
    assert parts[0]["tensors"]["rope_cos"]["shape"] == [mf.MAX_LEN, c["rotary_dim"]] and c["rotary_dim"] < c["head_dim"]
    refused(mutated(lambda h: h["tensors"]["rope_sin"].update(shape=[mf.MAX_LEN // 2, 2 * c["rotary_dim"]])),
            "rope_sin: invalid shape")
    refused(mutated(lambda h: h["requires"].remove("partial_rotary")), "'partial_rotary' entry of requires disagree")


def test_partial_layers(parts, mutated):
    def partial(h: Header) -> None:
        h["requires"].append("partial_layers")
        h["partial_layers"] = 4
        for n in [n for n in h["tensors"] if n.startswith(("layers.4.", "layers.5.", "layers.6.", "layers.7."))]:
            del h["tensors"][n]
        for n in [n for n in h["linears"] if n.startswith(("layers.4.", "layers.5.", "layers.6.", "layers.7."))]:
            del h["linears"][n]
    path = mutated(partial)
    rc, d, err = run(path)  # described (four layers checked), and no reader runs it
    assert rc == 0 and d["partial_layers"] == 4 and d["family_checked"], err
    assert d["reader"]["refusal"] == ".cbin header: unsupported required feature 'partial_layers'"
    assert "'partial_layers'" in run(path, "engine")[1]["reader"]["refusal"]
    refused(mutated(lambda h: h.update(partial_layers=4)), "uses 'partial_layers' but requires does not list it")
    refused(mutated(lambda h: h["requires"].append("partial_layers")), "requires lists 'partial_layers'")

    def too_many(h: Header) -> None:
        h["requires"].append("partial_layers")
        h["partial_layers"] = 9
    refused(mutated(too_many), "partial_layers: must be 1 .. layers")


def test_intermediate_is_not_a_dense_mlp_width(mutated):
    """Every layer is MoE, so `intermediate` names no matrix: a value that is not a multiple of 64 (the shipped
    families' dense check) does not refuse this family."""
    rc, d, err = run(mutated(lambda h: h["config"].update(intermediate=100)))
    assert rc == 0 and d["family_checked"] and d["reader"]["accepted"], err


def test_truncated_header(tiny, tmp_path):
    data = tiny.read_bytes()
    (hlen,) = struct.unpack("<Q", data[8:16])
    cut = tmp_path / "cut.cbin"
    for size, msg in ((7, "not a .cbin v1 file"), (16 + hlen // 2, "truncated .cbin header"),
                      (16 + hlen, "truncated .cbin file"), (len(data) - 256, "lies outside the file")):
        cut.write_bytes(data[:size])
        refused(cut, msg)
    cut.write_bytes(data[:8] + struct.pack("<Q", hlen // 2) + data[16:])  # a header length that ends inside the JSON
    refused(cut, "json")


def test_offsets_out_of_bounds(parts, mutated):
    blob = len(parts[1])
    refused(mutated(lambda h: h["tensors"]["final_norm"].update(offset=blob)), "tensor final_norm lies outside the file")
    refused(mutated(lambda h: h["tensors"]["layers.7.experts"].update(offset=2 ** 50)), "lies outside the file")
    refused(mutated(lambda h: h["tensors"]["final_norm"].update(offset=-256)), "tensor final_norm lies outside the file")
    refused(mutated(lambda h: h["tensors"]["final_norm"].update(offset=h["tensors"]["final_norm"]["offset"] + 8)),
            "offset is not 256-byte aligned")
    refused(mutated(lambda h: h["tensors"]["final_norm"].update(offset=h["tensors"]["rope_cos"]["offset"])),
            "tensors overlap")


def test_width_and_shape_edits_are_refused(mutated):
    refused(mutated(lambda h: h["linears"]["embed"].update(bits=4)), "embed.qweight")
    refused(mutated(lambda h: h["linears"]["layers.3.v"].update(bits=3)), "layers.3.v: unsupported bits 3")
    refused(mutated(lambda h: h["linears"].pop("layers.3.q_gate")), "layers.3.q_gate: missing")
    refused(mutated(lambda h: h["config"].update(layer_types=h["config"]["layer_types"][:-1])), "one entry per layer")
    refused(mutated(lambda h: h["config"]["layer_types"].__setitem__(0, "mamba")), "unknown layer type 'mamba'")
    refused(mutated(lambda h: h["config"]["layer_types"].__setitem__(0, "attention")), "layers.0.q: missing")
    refused(mutated(lambda h: h["config"]["moe"].update(bits=[4, 8, 4])), "W4 experts only")
    refused(mutated(lambda h: h.update(format=2)), "format must be 1")


@pytest.mark.parametrize("bits", [8, "x", [], [4, 4, 8]])
def test_expert_bits_must_be_a_list_of_fours(mutated, bits):
    """P4 review: a value that is not a list has no entries to refuse."""
    def change(h: Header) -> None:
        h["config"]["moe"]["bits"] = bits
    refused(mutated(change), "W4 experts only" if bits == [4, 4, 8] else "bits must be a non-empty list")


def test_layer_count_is_bounded_by_the_tensor_table(parts, tmp_path):
    """P4 review: a 90-byte header with layers 2^31 - 1 asked for 64 GB."""
    head: Header = {"format": 1, "config": {"model_type": "qwen2", "layers": 2147483647}, "tensors": {}, "linears": {}}
    refused(write(tmp_path / "l.cbin", head, b""), "config.layers")
    big = copy.deepcopy(parts[0])
    big["config"]["layers"] = len(big["tensors"]) + 1
    refused(write(tmp_path / "b.cbin", big, parts[1]), "config.layers")


def test_family_fields_the_engine_reads_later(mutated):
    def edit(key: str, value: Any, sub: bool = False) -> Path:
        def change(h: Header) -> None:
            (h["config"]["moe"] if sub else h["config"])[key] = value
        return mutated(change)
    refused(edit("eos_token_ids", "x"), "eos_token_ids")
    refused(edit("eos_token_ids", [7, 128]), "eos_token_ids outside the vocabulary")
    refused(edit("layers", "x", sub=True), "moe.layers")
    refused(edit("layers", [True] * 7 + [False], sub=True), "every layer is MoE")
    refused(edit("kv_lora_rank", 5), "kv_lora_rank")
    refused(edit("dn_conv", 1), "dn_conv must be at least 2")  # the oracle keeps dn_conv - 1 columns: none at one tap


def test_offsets_flag_agrees_with_the_tensor_table(mutated):
    """A deleted offsets tensor must not turn an asymmetric W4 matrix into the symmetric format."""
    def change(h: Header) -> None:
        del h["tensors"]["lm_head.offsets"]
    refused(mutated(change), "lm_head: has_offsets / has_bias disagree")


def test_duplicate_requires_entry(mutated):
    refused(mutated(lambda h: h["requires"].append("f32_norms")), "requires lists 'f32_norms' twice")


def test_real_kat_header():
    """The converted KAT file, its header bytes only (the 18.8 GB of blobs are never read)."""
    if not KAT.is_file():
        pytest.skip(f"{KAT} absent")
    rc, d, err = run(KAT, "engine")
    assert rc == 0, err
    assert (d["tensors"], d["linears"], d["blob_offset"], d["family"], d["layers"]) == (1178, 262, 246272, "qwen3_5_moe", 40)
    assert d["family_checked"] and d["layer_type_counts"] == {"attention": 10, "deltanet": 30}
    assert [i for i, t in enumerate(d["layer_types"]) if t == "attention"] == list(range(3, 40, 4))
    assert d["requires"] == FEATURES and d["partial_layers"] is None
    w = {k: [(r["bits"], r["group"], r["offsets"], r["count"]) for r in v] for k, v in d["widths"].items()}
    assert w["embed"] == [(8, 128, False, 1)] and w["v"] == [(8, 128, False, 10)]
    assert all(len(v) == 1 and v[0][:3] == (4, 128, True) for k, v in w.items() if k not in ("embed", "v"))
    want, slot = cpu_layout(2048, 512, 128, False)
    assert d["moe"]["raw_off"] == want == [0, 524288, 1048576, 1572864, 1589248, 1605632, 1622016, 1638400, 1654784]
    assert d["moe"]["offs"] == [0, 1572864, 1589248, 524288, 1605632, 1622016, 1048576, 1638400, 1654784]
    assert d["moe"]["raw_bytes"] == slot == 1671168 and d["moe"]["layout"] == "cpu" and d["moe"]["symmetric"] is False
    assert d["reader"]["accepted"] is False and all(
        (f"'{f}'" in d["reader"]["refusal"]) == (f != "f32_norms") for f in FEATURES)
    assert run(KAT)[1]["reader"]["accepted"] is True


def test_real_shipped_family_header_is_accepted_by_the_engine_reader():
    """A shipped family through the same functions: no `requires`, GPU packing, nothing refused."""
    if not QWEN3_MOE.is_file():
        pytest.skip(f"{QWEN3_MOE} absent")
    rc, d, err = run(QWEN3_MOE, "engine")
    assert rc == 0, err
    assert d["family"] == "qwen3_moe" and d["family_checked"] is False and d["requires"] == []
    assert d["moe"]["layout"] == "gpu" and "raw_off" not in d["moe"]
    assert d["reader"] == {"name": "engine", "implements": ["f32_norms"], "accepted": True, "refusal": None}
    assert set(d["dtypes"]["router"]) == {"f16"} and set(d["dtypes"]["rope_cos"]) == {"f16"}
