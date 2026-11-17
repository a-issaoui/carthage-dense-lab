"""N35 stage 4, package P2: tools/make_q35_fixtures.py, the tiny qwen3_5_moe model and its per-layer oracle dumps
(research/n5/plans/2026-11-17_kat_stage4_native_decode.md; tests/fixtures/q35_model/README.md states each dump's
tier). The set is larger than 2 MB (the .cbin alone is 9 MB), so only its manifest and the measured tolerances are
committed: the fixtures below regenerate it into a temporary directory in about a second.

CPU only. The dumps are the precision-tier reference: nothing here compares them with a CUDA kernel."""
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch

import q35_blocks_ref as qb
from q35_tiny import Cbin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_q35_fixtures as mf  # noqa: E402

COMMITTED = ROOT / "tests/fixtures/q35_model"
G = mf.FIXTURE
L, DN = len(G.types), sum(t == "linear_attention" for t in G.types)
CUDA_BEFORE = torch.cuda.is_initialized()
Dump = Dict[str, np.ndarray]


@pytest.fixture(scope="module", autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(scope="module")
def made(tmp_path_factory) -> Tuple[Path, Dict[str, Any]]:
    out = tmp_path_factory.mktemp("q35fix")
    return out, mf.generate(out)


@pytest.fixture(scope="module")
def dumps(made) -> List[Dump]:
    return [dict(np.load(made[0] / f"p{i}.npz")) for i in range(len(mf.PROMPT_LENS))]


@pytest.fixture(scope="module")
def cbin(made) -> Cbin:
    return Cbin(made[0] / "tiny.cbin")


@pytest.fixture(scope="module")
def tolerance() -> Dict[str, Any]:
    return json.loads((COMMITTED / "tolerance.json").read_text())["summary"]


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    f = mf.Fixtures(tmp_path_factory.mktemp("q35split"))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield f
    torch.set_num_threads(threads)
    f.close()


# ---- the generator ---------------------------------------------------------------------------------------------------
def test_generator_is_deterministic(made, tmp_path):
    """Two runs give the same .cbin bytes and the same dump contents; the committed manifest is this run's."""
    again = mf.generate(tmp_path / "again")
    assert again == made[1]
    for name, f in again["files"].items():
        if name.endswith(".cbin"):
            assert hashlib.sha256((tmp_path / "again" / name).read_bytes()).hexdigest() == f["sha256"]
        else:
            assert mf.content_sha256(dict(np.load(tmp_path / "again" / name))) == f["content_sha256"]
    want = json.loads((COMMITTED / "manifest.json").read_text())
    assert json.loads((made[0] / "manifest.json").read_text()) == made[1]
    assert want["geometry"] == made[1]["geometry"] and want["prompt_lens"] == list(mf.PROMPT_LENS)
    assert want["files"]["tiny.cbin"] == made[1]["files"]["tiny.cbin"]  # quantisation is elementwise: host-independent
    for name, f in made[1]["files"].items():
        assert want["files"][name]["bytes"] == f["bytes"] and want["files"][name].get("arrays") == f.get("arrays"), name
    if want["environment"] == made[1]["environment"]:  # float dumps: a BLAS result may differ on another torch / CPU
        assert want["files"] == made[1]["files"]


def test_generator_stays_on_the_cpu(made, fx):
    eng = fx.oracle()
    assert eng.device == "cpu" and all(t.device.type == "cpu" for t in (eng.rope_cos, eng.dn_S[0], eng.k_cache[3]))
    assert torch.cuda.is_initialized() == CUDA_BEFORE  # generating opened no CUDA context


def test_fixture_set_is_documented(made, tolerance):
    """The committed directory holds the manifest, the measured tolerances and the tier statement, nothing heavy."""
    assert sorted(p.name for p in COMMITTED.iterdir()) == ["README.md", "manifest.json", "tolerance.json"]
    assert sum(p.stat().st_size for p in COMMITTED.iterdir()) < 2 * 2**20
    readme = (COMMITTED / "README.md").read_text()
    arrays = made[1]["files"]["p0.npz"]["arrays"]
    assert all(f"`{k}`" in readme for k in arrays), [k for k in arrays if f"`{k}`" not in readme]
    assert "precision" in readme and "byte_identical" in readme
    assert len(tolerance["per_layer"]) == L and tolerance["runs"] >= 4
    assert all(tolerance[k + "_rel"]["tolerance"] > 0 for k in mf.FLOAT_KEYS)


# ---- the file ----------------------------------------------------------------------------------------------------
def test_header_is_the_family(cbin):
    h, c = cbin.header, cbin.config
    assert h["format"] == 1 and "partial_layers" not in h
    assert h["requires"] == ["layer_types", "attn_gate", "partial_rotary", "moe_cpu_slots", "f32_norms"]
    assert c["model_type"] == "qwen3_5_moe" and c["layers"] == L >= 8
    assert c["layer_types"] == ["attention" if i % 4 == 3 else "deltanet" for i in range(L)]
    assert (c["head_dim"], c["rotary_dim"], c["heads"], c["kv_heads"]) == (256, 64, 4, 2)  # KAT's head: 256, 64 rotated
    assert c["attn_gate"] is True and c["norm_offset"] is True and c["shared_expert"] is True
    assert c["num_experts"] >= 16 and c["experts_per_tok"] >= 2
    assert (c["dn_key_heads"], c["dn_value_heads"], c["dn_key_dim"], c["dn_value_dim"], c["dn_conv"]) == (2, 4, 32, 64, 4)
    assert c["moe"]["layout"] == "cpu" and c["moe"]["symmetric"] is False and c["moe"]["group"] == 128
    assert cbin.tensors["rope_cos"]["shape"] == [mf.MAX_LEN, 64] and cbin.tensors["rope_cos"]["dtype"] == "f32"


def test_widths_and_classes(cbin):
    """The measured default widths (G516): embedding and attention v at W8, the rest W4 group 128 with offsets;
    routers, shared gates and norms in fp32; q_proj stored as query rows and gate rows."""
    for name, m in cbin.linears.items():
        w8 = name == "embed" or name.endswith(".v")
        assert (m["bits"], m["group"], m["has_offsets"]) == ((8, 128, False) if w8 else (4, 128, True)), name
    for li, kind in enumerate(cbin.config["layer_types"]):
        p = f"layers.{li}."
        for name, shape in (("router", [G.experts, G.hidden]), ("sh_router", [G.hidden]), ("in_norm", [G.hidden]),
                            ("post_norm", [G.hidden])):
            assert cbin.tensors[p + name]["dtype"] == "f32" and cbin.tensors[p + name]["shape"] == shape, p + name
        assert cbin.tensors[p + "experts"]["shape"] == [G.experts, cbin.config["moe"]["slot_bytes"]]
        assert all(p + f"sh_{m}" in cbin.linears for m in ("gate", "up", "down"))
        if kind == "attention":
            assert cbin.linears[p + "q"]["n"] == cbin.linears[p + "q_gate"]["n"] == G.heads * G.head_dim
            assert cbin.linears[p + "k"]["n"] == cbin.linears[p + "v"]["n"] == G.kv_heads * G.head_dim
            assert not torch.equal(cbin.get(p + "q.qweight"), cbin.get(p + "q_gate.qweight"))
        else:
            assert cbin.linears[p + "dn_qkv"]["n"] == 2 * G.key_heads * G.key_dim + G.value_heads * G.value_dim
            assert cbin.tensors[p + "dn_conv"]["shape"] == [cbin.linears[p + "dn_qkv"]["n"], G.conv]
    assert sum(k == "attention" for k in cbin.config["layer_types"]) == 2


# ---- the dumps -------------------------------------------------------------------------------------------------------
def test_dump_shapes(dumps):
    ch = 2 * G.key_heads * G.key_dim + G.value_heads * G.value_dim
    for d, n in zip(dumps, mf.PROMPT_LENS, strict=True):
        rows = n + mf.NEW_TOKENS - 1
        want = {"ids": (n,), "fed": (rows,), "greedy": (mf.NEW_TOKENS,), "logits": (mf.NEW_TOKENS, G.vocab),
                "mix": (L, rows, G.hidden), "moe": (L, rows, G.hidden), "route_ids": (L, rows, G.topk),
                "route_w": (L, rows, G.topk), "route_margin": (L, rows),
                "dn_S": (DN, G.value_heads, G.key_dim, G.value_dim), "dn_conv": (DN, ch, G.conv - 1),
                "dn_S_prompt": (DN, G.value_heads, G.key_dim, G.value_dim), "dn_conv_prompt": (DN, ch, G.conv - 1)}
        assert {k: v.shape for k, v in d.items()} == want
        ints = {"ids", "fed", "greedy", "route_ids"}
        assert all(v.dtype == (np.int32 if k in ints else np.float32) for k, v in d.items())
        assert all(np.isfinite(v).all() for k, v in d.items() if k not in ints)


def test_dumps_are_one_greedy_sequence(dumps):
    """fed = the prompt, then the greedy ids but the last; each logits row's argmax is the next greedy id; the state
    moved between the prompt's end and the last row; every layer changes the stream."""
    for d in dumps:
        n = len(d["ids"])
        assert d["fed"].tolist() == d["ids"].tolist() + d["greedy"].tolist()[:-1]
        assert d["logits"].argmax(-1).tolist() == d["greedy"].tolist()
        assert 0 <= d["fed"].min() and d["fed"].max() < G.vocab and d["greedy"].max() < G.vocab
        assert np.abs(d["dn_S_prompt"]).max() > 1e-3 and not np.array_equal(d["dn_S"], d["dn_S_prompt"])
        assert not np.array_equal(d["dn_conv"], d["dn_conv_prompt"])
        assert not np.array_equal(d["mix"], d["moe"])
        assert all(not np.array_equal(d["moe"][li], d["mix"][li + 1]) for li in range(L - 1))
        assert np.abs(d["mix"][0, :n]).max() > 1e-2


def test_conv_window_is_the_last_rows_oldest_first(dumps, cbin):
    """The conv window after the last row holds layer 0's last three pre-activation q | k | v rows: column 2 is the
    newest. A prompt shorter than the window keeps zeros in front."""
    short, n = dumps[0], mf.PROMPT_LENS[0]
    assert n >= G.conv - 1 and np.abs(short["dn_conv_prompt"][:, :, 0]).max() > 0
    for d in dumps:  # the window slid by NEW_TOKENS - 1 > kernel - 1 rows: nothing of the prompt's window is left
        assert not np.array_equal(d["dn_conv"][:, :, 0], d["dn_conv_prompt"][:, :, -1])


def test_routing_dump(dumps):
    for d in dumps:
        ids, w = d["route_ids"], d["route_w"]
        assert ids.min() >= 0 and ids.max() < G.experts
        assert (np.sort(ids, -1)[..., 1:] != np.sort(ids, -1)[..., :-1]).all()  # top-k ids of a row are distinct
        assert (w > 0).all() and (w[..., :-1] >= w[..., 1:]).all()               # descending
        assert np.abs(w.astype(np.float64).sum(-1) - 1.0).max() <= G.topk * 2.0 ** -24  # renormalised over the routed
        assert (d["route_margin"] >= 0).all()
    used = {int(e) for d in dumps for e in np.unique(d["route_ids"])}
    assert len(used) == G.experts  # every expert is routed somewhere in the set


def test_long_prompt_crosses_the_prefill_cap(dumps):
    n = len(dumps[-1]["ids"])
    assert n == max(mf.PROMPT_LENS) and n > 2 * mf.PREFILL_ROWS and n % mf.PREFILL_ROWS  # 16 + 16 + a short tail
    assert all(len(d["ids"]) < mf.PREFILL_ROWS for d in dumps[:-1])
    assert n + mf.NEW_TOKENS <= mf.MAX_LEN


# ---- split independence of the reference itself ----------------------------------------------------------------------
def passes(fed: List[int], split: int) -> List[List[int]]:
    """The rows as one pass of `split` rows, then one row at a time (split 1: decode only)."""
    return [fed[:split]] + [[t] for t in fed[split:]]


@pytest.mark.parametrize("split", [16, 29])
def test_decode_only_equals_prefill_then_decode_fp64(fx, dumps, split):
    """fp64: the long prompt fed one row at a time against a prefill of `split` rows and decode steps for the rest, at
    the cap (16) and at an odd point past it. Routing is equal, every dump agrees to 1e-10 of its scale."""
    fed = dumps[-1]["fed"].tolist()
    eng = fx.oracle(torch.float64)
    one = mf.feed(eng, passes(fed, 1))
    two = mf.feed(eng, passes(fed, split))
    assert torch.equal(one["route_ids"], two["route_ids"])
    assert torch.equal(one["logits"][split - 1:].argmax(-1), two["logits"].argmax(-1))
    for key in ("mix", "moe", "route_w", "dn_S", "dn_conv"):
        assert float((one[key] - two[key]).abs().max()) <= qb.FP64_REL * float(one[key].abs().max()), key
    assert float((one["logits"][split - 1:] - two["logits"]).abs().max()) <= qb.FP64_REL * float(one["logits"].abs().max())


@pytest.mark.parametrize("split", [16, 29])
def test_decode_only_equals_prefill_then_decode_fp32(fx, dumps, tolerance, split):
    """fp32, the dumps' arithmetic: decode only, prefill + decode, and the committed dump (a 40-row prefill) agree
    within the measured fp32 - fp64 tolerance of each dump (each is within half of it of the fp64 pass)."""
    d = dumps[-1]
    fed = d["fed"].tolist()
    eng = fx.oracle()
    one = mf.feed(eng, passes(fed, 1))
    two = mf.feed(eng, passes(fed, split))
    n = len(d["ids"])
    for other in (two, {k: torch.from_numpy(d[k]) for k in ("mix", "moe", "route_w", "route_ids", "dn_S", "dn_conv")}):
        assert torch.equal(one["route_ids"], other["route_ids"].long())
        for li in range(L):
            lay = tolerance["per_layer"][li]
            for key in mf.STREAM_KEYS:
                bound = lay[key + "_rel"]["tolerance"] * float(one[key][li].abs().max())
                assert float((one[key][li] - other[key][li]).abs().max()) <= bound, (key, li)
            assert float((one["route_w"][li] - other["route_w"][li]).abs().max()) <= lay["route_w_abs"]["tolerance"], li
        for key in mf.STATE_KEYS:
            bound = tolerance[key + "_rel"]["tolerance"] * float(one[key].abs().max())
            assert float((one[key] - other[key]).abs().max()) <= bound, key
    bound = tolerance["logits_rel"]["tolerance"] * float(one["logits"].abs().max())
    assert float((one["logits"][split - 1:] - two["logits"]).abs().max()) <= bound
    assert float((one["logits"][n - 1:] - torch.from_numpy(d["logits"])).abs().max()) <= bound
    assert one["logits"][n - 1:].argmax(-1).tolist() == d["greedy"].tolist()


def test_a_wrong_state_is_outside_the_tolerance(fx, dumps, tolerance):
    """The comparison above is not vacuous: a sequence that restarts its state at the split (what a rollback that only
    lowers the row count would do to a continued sequence, G523) is far outside every tolerance."""
    fed = dumps[-1]["fed"].tolist()
    eng = fx.oracle()
    one = mf.feed(eng, [fed])
    mf.start(eng)
    eng._forward(fed[:16], last_only=True)
    for s in eng.dn_S:
        if s is not None:
            s.zero_()
    eng._forward(fed[16:], last_only=True)
    bad = mf.collect(eng)
    li = L - 1
    bound = tolerance["per_layer"][li]["moe_rel"]["tolerance"] * float(one["moe"][li].abs().max())
    assert float((one["moe"][li][16:] - bad["moe"][li][16:]).abs().max()) > 100 * bound
    assert float((one["moe"][li][:16] - bad["moe"][li][:16]).abs().max()) <= bound
