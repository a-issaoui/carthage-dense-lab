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
    """The work grows everywhere, the time within a path. Across BATCH_MIN it may fall on this small shape: the row
    path runs its CPU experts after the GPU's work (the serial DeltaNet step included) where the batched path hides
    its expert stream behind that work (47 rows 22.6 ms, 48 rows 15.8 ms [calc])."""
    t = None if touched is None else moe.touched_rows(s35, touched)
    last = None
    for n in (1, 2, 16, 17, 47, 48, 100, 512, 513, 1024, 1500, 4096):
        r = moe.prefill(s35, n, 512, touched=t)
        cur = (r["seconds"], r.get("macs", 0))
        if last is not None:
            assert r["macs"] >= last[1], n
            assert r["seconds"] > last[0] or n == moe.BATCH_MIN, n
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
    # after G605's recalibration one 512-row piece's work (2.58 s) covers its stream (2.35 s): g = 1, 8 groups
    model = r["arms"]["512"]
    assert model["g"] == 1 and model["prompts"]["4096"]["groups"] == 8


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
    """Codex s5p1 r4 #2: at R = 48 and 2,120 resident blocks three pieces' work (3 x 0.7138 s) does not cover the
    stream (2.1471 s) once the head is not charged per piece, so the group is 4 (3 with the head) [calc, the rates
    after G605's recalibration]."""
    assert moe.group_size(kat, 48, resident=2120) == 4
    p = moe.prefill_pass(kat, 48, resident=2120)  # with the head
    work = moe.seconds(dict(p, stream=0, pcie=p["pcie"] - p["stream"]))
    assert 3 * work > p["stream"] / (moe.rate("pcie_gbs") * 1e9)


def test_the_shared_experts_gate_is_counted_per_row(kat):
    """Codex s5p1 r4 #3: the gated shared expert's sh_router dot product, H MACs per gated layer and row."""
    lin = sum(v["n"] * v["k"] for n, v in moe.header(str(KAT_CBIN)).get("linears", {}).items()
              if n != "embed" and ".sh_" in n)
    assert kat["shared_gated"] > 0
    assert kat["lin_macs"]["shared"] - lin == kat["shared_gated"] * kat["H"]


# ---- the recalibration against the drill-down (FIXES G604, G605, G613; G608 b) --------------------------------------
DRILL = ROOT / "research/n5/results/n35/drill/results/q35_drill.json"
P12 = ROOT / "research/n5/results/n35/p12/results/q35_p12.json"
DECODE_RECORD = ROOT / "research/n5/results/n35/decode_model/q35_decode_prediction_p1.json"


def test_a_2_to_16_row_pass_takes_the_rows_hg1_path(s35):
    """G608 (b), G599 (a): S <= MOE_ROWS on CPU-expert layers runs moe.rows_hg1 (engine_moe.cu: hg1 && S <= hg1_rows
    && !on_gpu): one sub-chunk, one wait_flag launch and one HG1 event wait per layer in place of the stream sync.
    Measured on the tiny model: 77 launches, 3 + 1 event and 1 stream syncs (tests/test_q35_prefill.py T5)."""
    L = s35["layers"]
    for rows in (2, 9, moe.MOE_ROWS):
        p = moe.prefill_pass(s35, rows)
        assert p["path"] == "rows_hg1" and p["syncs"] == L, rows
        # 2 route + f32_to_f16 (+ the shared expert's), the add, and the wait_flag per layer
        assert p["launches"] == L * 3 + moe.shared_launches(s35) + L + L + p["mixer_launches"]
    over = moe.prefill_pass(s35, moe.MOE_ROWS + 1)  # two sub-chunks: the stream sync per layer and sub-chunk
    assert over["path"] == "cpu" and over["syncs"] == 2 * L


def test_kat_keeps_its_measured_counts(kat):
    """(launches, event waits, stream waits) against P12's nsys counts, exact: a decoded token 966 / 41 / 1 (its
    block waits are events, + stage_rows' event; the read-back's stream sync), the 20-row pass 1,414 / 1 / 81 (its
    sub-chunk stream syncs + the read-back; stage_rows' event)."""
    d, p = moe.decode_token(kat), moe.prefill_pass(kat, 20)
    assert p["path"] == "cpu"
    token, pass20 = (d["launches"], d["syncs"] + 1, 1), (p["launches"], 1, p["syncs"] + 1)
    assert token == (966, 41, 1) and pass20 == (1414, 1, 81)
    m = json.loads(P12.read_text())["nsys"]
    assert token == tuple(m["token_cache0"][k]["measured"] for k in ("launches", "event_syncs", "stream_syncs"))
    assert pass20 == tuple(m["prefill_20"][k]["measured"] for k in ("launches", "event_syncs", "stream_syncs"))


def test_the_decode_kv_read_is_charged_at_the_measured_attention_rate(s35):
    """G604 / G613: decode_attention_kv1_kernel reads K and V at the drill-down's per-position rate, not at the read
    ceiling. The token's K/V bytes are a part of its resident bytes (key kv) and only they move."""
    a, b = moe.decode_token(s35, pos=0), moe.decode_token(s35, pos=4096)
    kv_pos = 2 * s35["kv_heads"] * s35["head_dim"] * 2
    assert a["kv"] == 0 and b["kv"] == s35["attn_layers"] * kv_pos * 4096
    assert b["resident"] - a["resident"] == b["kv"]
    added = moe.seconds(b) - moe.seconds(a)
    assert added == pytest.approx(b["kv"] / (moe.rate("attn_decode_gbs") * 1e9))
    assert "kv" not in moe.prefill_pass(s35, 512, pos=4096)  # a prefill pass reads them in the prefill kernel


def test_a_typed_pass_carries_its_attention_and_deltanet_step_work(s35):
    """The attention's scores and values (attn_macs) and the DeltaNet step (dn_step_macs, dn_rows: rows x DeltaNet
    layers) are parts of the pass's MACs, each timed at its own measured rate."""
    for rows, pos in ((20, 0), (512, 1024)):
        p = moe.prefill_pass(s35, rows, pos=pos)
        qo, na, nd = s35["heads"] * s35["head_dim"], s35["attn_layers"], s35["dn_layers"]
        assert p["attn_macs"] == na * 2 * qo * (rows * pos + rows * (rows + 1) // 2)
        assert p["dn_rows"] == rows * nd and p["dn_step_macs"] == rows * nd * 2 * s35["dn_state"][0] // 4
        assert p["attn_macs"] + p["dn_step_macs"] < p["macs"]
    q = moe.prefill_pass(s35, 512, pos=1024)
    lin = q["macs"] - q["attn_macs"] - q["dn_step_macs"]
    quiet = dict(q, launches=0, syncs=0, vram=0, resident=0, kernel_bytes=0, stream=0, pcie=0, d2h=0, h2d=0)
    assert moe.seconds(quiet) == pytest.approx(lin / moe.rate("q35_macs") + q["attn_macs"] / moe.rate("attn_prefill_macs")
                                               + q["dn_rows"] * moe.rate("dn_step_us") * 1e-6)
    # a batched pass's launches are exposed at the measured gap; a row pass keeps the eager launch
    one = dict(quiet, launches=1000)
    assert moe.seconds(one) - moe.seconds(quiet) == pytest.approx(1000 * moe.rate("q35_launch_us") * 1e-6)
    row = moe.prefill_pass(s35, 20)
    rq = dict(row, syncs=0, vram=0, resident=0, d2h=0, h2d=0, dram=0)
    assert moe.seconds(rq) - moe.seconds(dict(rq, launches=0)) == pytest.approx(row["launches"] * moe.rate("launch_us") * 1e-6)


def test_the_measured_rates_are_the_drill_downs():
    """Each new rate is derived from the drill-down's record at 4,031 rows (prefill) and from its two decode contexts
    (the per-position slope of the decode attention kernel), never typed by hand."""
    d = json.loads(DRILL.read_text())
    dec, pf = d["analysis"]["decode"], d["analysis"]["prefill"]["4096"]["vs_model"]
    kern = next(r for r in dec["added_ms"] if r["kernel"].startswith("decode_attention_kv1_kernel"))
    km = dec["kv_read_model"]
    gbs = (km["24576"]["kv_bytes"] - km["4096"]["kv_bytes"]) / (kern["added"] * 1e-3) / 1e9
    assert moe.rate("attn_decode_gbs") == round(gbs, 2)
    assert moe.rate("attn_prefill_macs") == float(f"{pf['attention_effective_macs_per_s']:.4g}")
    assert moe.rate("dn_step_us") == round(pf["dn_step_us_per_row_layer"], 2)
    assert moe.rate("q35_launch_us") == round(pf["host_idle_us_per_launch"], 3)
    for name in ("attn_decode_gbs", "attn_prefill_macs", "dn_step_us", "q35_launch_us"):
        assert moe.RATES[name][1].startswith("measured") and "research/n5/results/n35/" in moe.RATES[name][1], name
    # the one fitted rate says so, and the records do not list it as measured
    assert moe.RATES["q35_macs"][1].startswith("calc: fitted to the 4,031-row TTFT")
    gen = importlib.import_module("q35_prefill_prediction_p1")
    assert "q35_macs" not in gen.MEASURED and "q35_macs" in gen.FITTED
    rec = json.loads(RECORD.read_text())
    assert "q35_macs" not in rec["measured_rates"] and "q35_macs" not in rec["calibration"]["rates"]
    assert rec["calibration"]["fitted"]["q35_macs"][0] == pytest.approx(moe.rate("q35_macs"), rel=5e-3)


def test_a_typed_prefill_pass_charges_each_byte_once(s35):
    """Codex r1 #1: the K / V the attention reads and the DeltaNet state the step reads and writes are inside those
    kernels' measured times, so the generic resident term leaves them out (kernel_bytes); the weights stay in it."""
    p = moe.prefill_pass(s35, 512, pos=1024)
    m = moe.mixers(s35, 512, 1024)
    kv = s35["attn_layers"] * 2 * s35["kv_heads"] * s35["head_dim"] * 2 * (1024 + 512 - 1)
    # dn_step_kernel's time covers the recurrent state only; the conv window is dn_conv's, read and written at vram_gbs
    state, window = 2 * s35["dn_layers"] * s35["dn_state"][0], 2 * s35["dn_layers"] * s35["dn_state"][1]
    assert window > 0
    assert p["kernel_bytes"] == kv + state == m["attention"]["kernel_bytes"] + m["deltanet"]["kernel_bytes"]
    only = {"path": "batch", "launches": 0, "syncs": 0, "resident": p["resident"], "kernel_bytes": p["kernel_bytes"],
            "macs": 0, "attn_macs": 0, "dn_step_macs": 0, "dn_rows": 0}
    assert moe.seconds(only) == pytest.approx((p["resident"] - kv - state) / (moe.rate("vram_gbs") * 1e9))
    # the window bytes exactly once: adding them again to the kernel bytes takes exactly their time off
    less = dict(only, kernel_bytes=p["kernel_bytes"] + window)
    assert moe.seconds(only) - moe.seconds(less) == pytest.approx(window / (moe.rate("vram_gbs") * 1e9))
    assert p["types"]["deltanet"]["resident"] - p["types"]["deltanet"]["kernel_bytes"] >= window
    # the whole pass: the kernel terms plus the rest, the K / V and state bytes nowhere else
    base = dict(p, resident=p["resident"] - p["kernel_bytes"], kernel_bytes=0)
    assert moe.seconds(p) == pytest.approx(moe.seconds(base))
    for rows in (20, 512):  # rows_hg1 / sub-chunk / batched passes alike
        q = moe.prefill_pass(s35, rows, pos=100)
        assert q["kernel_bytes"] == sum(v.get("kernel_bytes", 0) for v in q["types"].values())


def test_the_row_path_keeps_its_own_mac_rate(s35, monkeypatch):
    """Codex r1 #2: q35_macs is fitted on the batched GEMMs; a 2..47-row pass runs GEMVs and keeps gpu_macs."""
    for rows in (16, 20):
        p = moe.prefill_pass(s35, rows)
        before = moe.seconds(p)
        monkeypatch.setitem(moe.RATES, "q35_macs", (moe.rate("q35_macs") * 3, "test"))
        assert moe.seconds(p) == before, rows
        monkeypatch.setitem(moe.RATES, "gpu_macs", (moe.rate("gpu_macs") * 3, "test"))
        assert moe.seconds(p) < before, rows
        monkeypatch.undo()
    b = moe.prefill_pass(s35, 512)
    before = moe.seconds(b)
    monkeypatch.setitem(moe.RATES, "q35_macs", (moe.rate("q35_macs") * 3, "test"))
    assert moe.seconds(b) < before  # the batched pass takes it


def test_the_calibration_builds_on_the_solved_rate_not_the_stored_one(kat, monkeypatch):
    """Codex r2 #1: a stored q35_macs that has drifted from the fit does not reach the calibration's figures."""
    gen = importlib.import_module("q35_prefill_prediction_p1")
    ref = gen.calibration(kat)
    monkeypatch.setitem(moe.RATES, "q35_macs", (2.5e12, "a stale value"))
    cal = gen.calibration(kat)
    assert cal["q35_macs_fit"] == ref["q35_macs_fit"]
    assert cal["ttft_s"]["4031"]["model"] == 21.28 and cal["ttft_s"] == ref["ttft_s"]
    assert cal["fitted"]["q35_macs"][0] == cal["q35_macs_fit"]
    assert moe.rate("q35_macs") == 2.5e12  # the stored table is left as it was


def test_the_ttft_is_fitted_at_4031_rows_and_holds_at_24447(kat):
    """G605: the rates are taken at 4,031 rows (the drill-down's), q35_macs fitted so the 4,031-row TTFT is P12's;
    24,447 rows is the held-out point, within 15% of P12's 208.4 s."""
    gen = importlib.import_module("q35_prefill_prediction_p1")
    cal = gen.calibration(kat)
    assert cal["q35_macs_fit"] == pytest.approx(moe.rate("q35_macs"), rel=5e-3)
    p12 = json.loads(P12.read_text())["timed"]
    for ctx, n in (("4096", 4031), ("24576", 24447)):
        row = cal["ttft_s"][str(n)]
        assert row["measured"] == round(p12[ctx]["ttft_s"]["measured"], 2)
        assert abs(row["model"] / row["measured"] - 1) <= 0.15, (n, row)
    assert abs(cal["ttft_s"]["4031"]["miss_pct"]) < 1.0  # the fitted point


def test_the_decode_record_regenerates_and_is_within_15_percent(kat):
    """The decode record's generator, in memory, equals the committed JSON; its recalibrated prediction is within 15%
    of P12's measured tok/s at both contexts."""
    sys.path.insert(0, str(ROOT / "research/n5/results/n35/decode_model"))
    gen = importlib.import_module("q35_decode_prediction_p1")
    if not gen.B30_CBIN.exists():
        pytest.skip("the 30B .cbin is not on this host")
    rec = json.loads(DECODE_RECORD.read_text())
    assert gen.build() == rec
    p12 = json.loads(P12.read_text())["timed"]
    for ctx in ("4096", "24576"):
        r = rec["decode"][ctx]["recalibrated"]
        assert r["measured_tok_s"] == round(p12[ctx]["tok_s"]["measured"], 2)
        assert abs(r["bare_tok_s"] / r["measured_tok_s"] - 1) <= 0.15, (ctx, r)
