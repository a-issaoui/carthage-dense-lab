"""Stage 5 P1 (research/n5/plans/2026-11-18_kat_stage5_native_prefill.md): the layer-typed batched pass and the
canonical-form prefill / TTFT of tools/carthage_cost/moe.py, against the counts the engine measured (KAT's 20-row
pass, the tiny model's), and the prediction record research/n5/results/n35/prefill_model regenerated in memory.
CPU only; the KAT file's header alone is read, and those tests skip without it."""
import importlib
import json
import sys
from pathlib import Path
from typing import Any, cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests"), str(ROOT / "research/n5/results/n35/prefill_model")]
from carthage_cost import moe  # noqa: E402
from test_carthage_cost_moe import hdr35  # noqa: E402

KAT_CBIN = Path("/models/carthage-archive/cbin-kat-dev/kat-dev.cbin")
RECORD = ROOT / "research/n5/results/n35/prefill_model/q35_prefill_prediction_p1.json"


@pytest.fixture(scope="module")
def kat() -> dict:
    if not KAT_CBIN.exists():
        pytest.skip("the KAT .cbin is not on this host")
    return moe.shape(moe.header(str(KAT_CBIN)))


@pytest.fixture(scope="module")
def s35() -> dict:
    return moe.shape(hdr35())


def test_kat_20_row_pass_is_the_measured_count(kat):
    """1,414 launches and 80 syncs [measured equal on the engine, research/n5/results/n35/decode_model]."""
    p = moe.prefill_pass(kat, 20)
    assert (p["path"], p["launches"], p["syncs"]) == ("cpu", 1414, 80)
    assert moe.decode_token(kat)["launches"] == 966  # the decode record's token, unchanged by the typed parts


def test_tiny_20_row_pass_is_the_measured_110(tmp_path):
    """tests/q35_dn.py TINY: 110 launches, 1 + 6 syncs [measured equal, research/n5/results/n35/p11/README.md]."""
    pytest.importorskip("torch")
    pytest.importorskip("carthage_qlinear")  # runtime.engine's extension, which tests/q35_dn.py imports
    import q35_dn
    s = moe.shape(moe.header(str(q35_dn.build(tmp_path))))
    p = moe.prefill_pass(s, 20)
    assert (p["launches"], p["syncs"]) == (110, 6)


def test_a_typed_record_is_the_sum_of_its_types(s35, kat):
    for s in (s35, kat):
        for rows in (2, 20, 48, 512):
            p = moe.prefill_pass(s, rows, pos=100)
            for key, v in p.items():
                if isinstance(v, (int, float)) and key != "mixer_launches":
                    assert sum(t.get(key, 0) for t in p["types"].values()) == v, (rows, key)
            assert p["mixer_launches"] == sum(p["types"][g]["launches"] for g in ("attention", "deltanet", "tail"))


def test_the_batched_pass_runs_each_mixer_on_its_own_layers(s35):
    """8 layers: 2 attention, 6 DeltaNet. The attention's scores grow with the attention layers only; the
    DeltaNet's state is read and written once a pass, whatever its rows."""
    a, b = moe.prefill_pass(s35, 512), moe.prefill_pass(s35, 512, pos=1024)
    qo = s35["heads"] * s35["head_dim"]
    assert b["types"]["attention"]["macs"] - a["types"]["attention"]["macs"] == 2 * 2 * qo * 512 * 1024
    assert b["types"]["deltanet"] == a["types"]["deltanet"]
    assert a["types"]["deltanet"]["launches"] == 6 * (moe.deltanet_launches(512) + 3)
    assert a["types"]["attention"]["launches"] == 2 * (moe.attention_launches(512) + 3)
    c = moe.prefill_pass(s35, 1024)
    assert c["types"]["deltanet"]["resident"] == a["types"]["deltanet"]["resident"]
    untyped = moe.prefill_pass(moe.shape(dict(hdr35(), config={k: v for k, v in hdr35()["config"].items()
                                                                if k != "layer_types"})), 512)
    assert "types" not in untyped  # without layer types: the 30B's record


def test_a_pass_without_logits_skips_the_head(s35):
    a, b = moe.prefill_pass(s35, 512), moe.prefill_pass(s35, 512, head=False)
    assert a["launches"] - b["launches"] == 3 and b["types"]["tail"]["resident"] == 0
    assert moe.prefill_pass(s35, 20)["launches"] - moe.prefill_pass(s35, 20, head=False)["launches"] == 3


@pytest.mark.parametrize("touched", [None, {16: 12.0, 512: 16.0}])
def test_the_prefill_grows_with_its_rows(s35, touched):
    t = None if touched is None else moe.touched_rows(s35, touched)
    last = None
    for n in (1, 2, 16, 17, 47, 48, 100, 512, 513, 1024, 1500, 4096):
        r = moe.prefill(s35, n, 512, touched=t)
        cur = (r["seconds"], r.get("macs", 0))
        if last is not None:
            assert r["seconds"] > last[0] and r["macs"] >= last[1], n
        last = cur


def test_the_prefill_is_a_function_of_the_prompt_alone(s35):
    """Review round 1, rule 1: 800 rows are 512 + 288 whether they came as 800 or as 600 then 200; without a
    restore (until stage 6 P1) every request prefills from row 0, so the value is the prompt's."""
    assert moe.pieces(800, 512) == [(512, 0), (288, 512)]
    whole = moe.prefill(s35, 800, 512)
    for committed in (0, 1, 288, 512, 600, 799, 800):
        assert moe.prefill(s35, 800, 512, committed=committed) == whole
    # with a restore, the last multiple of R of the committed rows is kept and the tail replayed with the new rows:
    # the second request of 600 + 200 runs the same tail piece a cold 800 ends with
    two = moe.prefill(s35, 800, 512, committed=600, restore=True)
    assert [g["pieces"] for g in two["groups"]] == [[(288, 512)]]
    assert two["launches"] == moe.prefill_pass(s35, 288, pos=512)["launches"]
    assert moe.prefill(s35, 800, 512, committed=800, restore=True)["start"] == 512  # its logits: the last piece again
    assert moe.prefill(s35, 800, 512, committed=300, restore=True) == whole
    assert moe.ttft(s35, 800, 512) == pytest.approx(whole["seconds"] + (2 * moe.rate("launch_us") + moe.rate("sync_us")) * 1e-6)


def test_one_row_pieces_are_the_decode_token(s35):
    for s in (s35,):
        one = moe.prefill(s, 1, 1)
        assert len(one["groups"]) == 1 and one["groups"][0]["path"] == "decode"
        d = moe.decode_token(s)
        assert all(one["groups"][0][key] == d[key] for key in d)
        assert moe.prefill(s, 3, 1)["launches"] == 3 * d["launches"]  # R = 1: one decode token per row


def test_the_cut_and_its_edges(s35):
    for bad in (0, -1):
        with pytest.raises(ValueError, match="prompt_rows"):
            moe.pieces(bad, 512)
        with pytest.raises(ValueError, match="prompt_rows"):
            moe.prefill(s35, bad, 512)
    with pytest.raises(ValueError, match="piece_rows"):
        moe.pieces(10, 0)
    with pytest.raises(ValueError, match="committed"):
        moe.prefill(s35, 10, 512, committed=11)
    assert moe.pieces(300, 512) == [(300, 0)]  # rows < R: one tail piece
    p = moe.prefill(s35, 300, 512)
    assert len(p["groups"]) == 1 and p["launches"] == moe.prefill_pass(s35, 300)["launches"]
    assert moe.pieces(1024, 512) == [(512, 0), (512, 512)]  # an exact multiple: no tail
    assert moe.pieces(1025, 512)[-1] == (1, 1024)


def test_groups_follow_the_engines_rule(s35):
    """Engine::prefill_rows: runs of batched pieces in groups of share; a run of share + 1 splits evenly."""
    cut = moe.pieces(4096, 512)
    assert [len(g) for g in moe.groups(cut, 2)] == [2, 2, 2, 2]
    assert [len(g) for g in moe.groups(cut[:4], 3)] == [2, 2]
    assert [len(g) for g in moe.groups(cut[:5], 3)] == [3, 2]
    assert [len(g) for g in moe.groups(moe.pieces(1040, 512), 3)] == [2, 1]  # a 16-row tail runs alone
    assert [len(g) for g in moe.groups(cut, 1)] == [1] * 8
    p = moe.prefill(s35, 4096, 512, share=2)
    g = p["groups"][0]
    one = moe.prefill_pass(s35, 512)
    assert g["stream"] == one["stream"] and p["stream"] == 4 * one["stream"]
    # only the last group makes logits
    assert [x["types"]["tail"]["launches"] for x in p["groups"]] == [2, 2, 2, 5]


def test_a_group_converts_the_union_of_its_experts_once(s35):
    t = moe.touched_rows(s35, {512: 10.0, 1024: 12.0})  # of E = 16
    assert t(512) == 10.0 and t(1024) == 12.0 and t(1) == s35["k"] and t(4096) == 12.0
    a = moe.prefill_pass(s35, 512, touched=10.0)
    g = moe.prefill_group(s35, [(512, 0), (512, 512)], touched=t)
    b = moe.prefill_pass(s35, 512, touched=10.0, pos=512)
    again = 10 + 10 - 12  # the second piece's experts the first converted
    assert g["launches"] == a["launches"] + b["launches"] - 3 * s35["layers"] * again - 3  # the first piece: no head
    assert t(3) < t(5) and moe.touched_rows(s35)(100) == min(s35["E"], 100 * s35["k"])


def test_the_group_size_hides_the_stream(s35):
    for R in (64, 512, 2048):
        g = moe.group_size(s35, R)
        p = moe.prefill_pass(s35, R)
        work = moe.seconds(dict(p, stream=0, pcie=p["pcie"] - p["stream"]))
        stream = p["stream"] / (moe.rate("pcie_gbs") * 1e9)
        assert g * work >= stream and (g == 1 or (g - 1) * work < stream)
    assert moe.group_size(s35, 16) == 1  # the row path has no stream


def test_the_prediction_record_regenerates(kat, monkeypatch):
    """G571's gap for this record: the generator's output, in memory, equals the committed JSON (at the CUDA context
    the record states: hwprofile.facts' measurement differs by host)."""
    gen = importlib.import_module("q35_prefill_prediction_p1")  # the record's generator, beside the record
    rec = json.loads(RECORD.read_text())
    monkeypatch.setattr(gen.moe, "context", lambda: tuple(rec["inputs"]["context_mib"]))
    assert gen.build() == rec


def test_the_record_reproduces_the_plans_estimates():
    """Plan D2: 12.3 s at 4,096 rows and 85.4 s at 24,576 for R = 512, g = 2, from its own simplified form; the
    model's value beside it with the terms that differ."""
    r = json.loads(RECORD.read_text())
    plan = r["plan_form"]["512"]
    assert plan["ttft_s"]["4096"] == pytest.approx(12.3, abs=0.05) and plan["ttft_s"]["24576"] == pytest.approx(85.4, abs=0.05)
    assert plan["launches_per_piece"] == 128752 and plan["g"] == 2
    model = r["arms"]["512"]
    assert model["g"] == 2 and model["prompts"]["4096"]["groups"] == 4


def test_a_zero_piece_size_is_refused_by_name_before_the_restore():
    """Codex s5p1 #3: prefill with restore and R = 0 refused by name, not a division by zero."""
    s = {"layers": 1}
    with pytest.raises(ValueError, match="piece_rows"):
        moe.prefill(s, 10, 0, committed=4, restore=True)


def test_the_row_path_charges_the_router_as_the_batched_path_does(s35):
    """Codex s5p1 #1: below the batch threshold the router still runs on the device, L x rows x E x H MACs, as on the
    batched path."""
    rows = moe.BATCH_MIN - 1
    L, E, H = s35["layers"], s35["E"], s35["H"]
    mix = sum(v["macs"] for v in moe.mixers(s35, rows, 0, True).values())
    p = moe.prefill_pass(s35, rows)
    assert p["path"] == "cpu"
    assert p["macs"] - rows * s35["lin_macs"]["shared"] - mix == L * rows * E * H


def test_a_row_pass_reads_the_shared_expert_once_per_sub_chunk(s35):
    """Codex s5p1 r2 #2: a 20-row pass below the batch threshold runs two MOE_ROWS sub-chunks, so the shared expert's
    weights are read twice."""
    s = dict(s35, type_weights=dict(s35["type_weights"], shared=1_000_000))  # the tiny model has no shared expert
    rows = moe.MOE_ROWS + 4
    mix = sum(v["resident"] for v in moe.mixers(s, rows, 0, True).values())
    assert moe.prefill_pass(s, rows)["resident"] == mix + 2 * 1_000_000
    one = sum(v["resident"] for v in moe.mixers(s, moe.MOE_ROWS, 0, True).values())
    assert moe.prefill_pass(s, moe.MOE_ROWS)["resident"] == one + 1_000_000  # one sub-chunk: read once


def test_a_tail_charges_each_sub_chunk_its_own_touched_experts(s35):
    """Codex s5p1 r2 #3: an 18-row tail is a 16-row and a 2-row sub-chunk, each charged touched(its own rows)."""
    E, k = s35["E"], s35["k"]
    vals = {16: 0.75 * min(E, 16 * k), 2: 0.5 * min(E, 2 * k)}  # distinct, within the bounds

    def f(m):
        return vals.get(m, float(min(E, m * k)))
    R = moe.BATCH_MIN * 4
    out = moe.prefill(s35, R + 18, R, touched=f)
    tail = [g for g in out["groups"] if g["pieces"] == [(18, R)]]
    assert len(tail) == 1 and vals[16] != vals[2]
    assert tail[0]["dram"] == round(s35["layers"] * (vals[16] + vals[2]) * s35["raw"])


def test_a_one_row_prompt_costs_the_decode_token(s35):
    """Codex s5p1 r3 #5: R = 1 reduces to the decode token, whose record already holds the greedy argmax."""
    assert moe.ttft(s35, 1, 1) == pytest.approx(moe.seconds(moe.decode_token(s35)))


def test_touched_is_refused_by_name_unless_a_function_in_range(s35):
    """Codex s5p1 r3 #2 and #4: prefill takes touched_rows' function only, and every value it gives is bounded."""
    with pytest.raises(ValueError, match="touched"):
        moe.prefill(s35, 512, 512, touched=cast(Any, 10.0))  # a number, which the signature does not allow
    with pytest.raises(ValueError, match="touched"):
        moe.prefill_pass(s35, moe.MOE_ROWS + 4, touched=lambda m: -1.0)


def test_a_one_row_tail_is_the_decode_token_at_its_position(s35):
    """Codex s5p1 r4 #1: a 513-row prompt at R = 512 ends in a 1-row tail at position 512."""
    out = moe.prefill(s35, 513, 512)
    assert out["groups"][-1]["path"] == "decode"
    want = moe.decode_token(s35, pos=512)
    assert out["groups"][-1]["resident"] == want["resident"] != moe.decode_token(s35)["resident"]


def test_the_group_size_charges_no_head_on_its_pieces(kat):
    """Codex s5p1 r4 #2: at R = 48 and 496 resident blocks two pieces' work (2.5748 s) does not cover the stream
    (2.5766 s) once the head is not charged per piece, so the group is 3."""
    assert moe.group_size(kat, 48, resident=496) == 3


def test_the_shared_experts_gate_is_counted_per_row(kat):
    """Codex s5p1 r4 #3: the gated shared expert's sh_router dot product, H MACs per gated layer and row."""
    lin = sum(v["n"] * v["k"] for n, v in moe.header(str(KAT_CBIN)).get("linears", {}).items()
              if n != "embed" and ".sh_" in n)
    assert kat["shared_gated"] > 0
    assert kat["lin_macs"]["shared"] - lin == kat["shared_gated"] * kat["H"]
