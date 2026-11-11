"""N5 G208 stage 1, tests first: the 7B VRAM model (tools/vram_model_bpts.py) in the KV8V allocation order of design G.1
(R1), with the G233 fix (PF-OV's second staging buffer lo_stage2_). CPU only: the model reads the .cbin header.
Interface the tests assume (tests_first.md): allocations(..., kv="fp16" | "kv8v", dt1_parts=PG, pf_overlap=True) and the
same keywords on predict(); groups "kv" (3 slabs in KV8V), "pf_ov" (lo_stage2_, after misc) and "dt1" (DT1 scratch +
tickets, after draft_vocab: init's last allocation)."""
import sys

import pytest

from g208_pending import CBIN, ROOT, pending, require, require_feature

sys.path.insert(0, str(ROOT / "tools"))
import vram_model_bpts as vm  # noqa: E402

MIB = 2**20
MAXR = 16
OFF_FROM = (10240, 3567.8)  # the measured fp16 after-load at 10,240 / LO 0 (X5; Q0a reproduced 3,568) anchors the offset


def header():
    assert CBIN.exists(), f"missing {CBIN}"  # fail, not skip (ROADMAP V7)
    return vm.header(str(CBIN))


def kw(kv, pg):
    """The stage-1 keywords (passed as a dict: today's model does not take them)."""
    return {"kv": kv, "dt1_parts": pg}


def kv8v_model():
    require_feature(*(("tools/vram_model_bpts.py", n) for n in ("kv8v", "dt1_parts", "pf_overlap")))


def test_fp16_kv_group_is_unchanged():
    """Correction d: fp16 mode keeps its per-layer allocations, so the rollback's VRAM equals today's."""
    h = header()
    c = h["config"]
    g, _ = vm.allocations(h, 10240, 1, 0.0)
    assert g["kv"] == [c["kv_heads"] * 10240 * c["head_dim"] * 2] * (2 * c["layers"])


def test_scale_slab_is_its_own_region_from_2341_positions():
    """G.1: the three slabs are >= 2 MiB (own regions, the shared chunks untouched) from N = 2,341 [calc]."""
    c = header()["config"]
    per_pos = c["layers"] * c["kv_heads"] * (c["head_dim"] // 32) * 2
    assert per_pos * 2341 >= 2 * MIB > per_pos * 2340


@pending
def test_kv8v_cache_is_three_slabs():
    kv8v_model()
    h = header()
    c = h["config"]
    L, KVH, D = c["layers"], c["kv_heads"], c["head_dim"]
    for n, slots in ((13696, 1), (6656, 2), (2048, 4)):
        rows = KVH * n * slots
        g, _ = vm.allocations(h, n, slots, 0.0, **kw("kv8v", 0))
        assert g["kv"] == [L * rows * D * 2, L * rows * D, L * rows * (D // 32) * 2], (n, slots)


@pending
@pytest.mark.parametrize("pg", [0, 3, 7, 32])
def test_dt1_scratch_is_the_last_init_group(pg):
    """G.1 item 13: DT1 scratch (DT1R_MAX_ROWS x dt1_scratch_floats(NH, PG) floats) + tickets (DT1R_MAX_ROWS x KVH
    ints), its own group after the draft vocabulary; family B (PG 0) has none."""
    kv8v_model()
    h = header()
    c = h["config"]
    g, _ = vm.allocations(h, 13696, 1, 0.0, **kw("kv8v", pg))
    keys = list(g)
    assert keys.index("dt1") == keys.index("draft_vocab") + 1
    want = [MAXR * c["heads"] * pg * (2 + c["head_dim"]) * 4, MAXR * c["kv_heads"] * 4] if pg else []
    assert g["dt1"] == want


@pending
def test_pf_overlap_second_stage_is_modelled():
    """G233 (design correction f): lo_stage2_ (I x H / 8 bytes, 8.1 MiB -> a 10 MiB region) is init's allocation after
    the V1 buffers and before the draft vocabulary; CARTHAGE_PF_OVERLAP=0 drops it. The measured after-load rows of
    tests/test_vram_plan.py still hold (ENGINE_INIT_MIB re-measured, not the totals)."""
    require("tools/vram_model_bpts.py", "pf_ov")
    h = header()
    c = h["config"]
    stage = c["intermediate"] * c["hidden"] // 8
    g, _ = vm.allocations(h, 10240, 1, 0.0)
    keys = list(g)
    assert g["pf_ov"] == [stage] and keys.index("misc") < keys.index("pf_ov") < keys.index("draft_vocab")
    assert g["misc"].count(stage) == 1  # lo_stage_ stays in misc
    off, _ = vm.allocations(h, 10240, 1, 0.0, **{"pf_overlap": False})
    assert off["pf_ov"] == []
    on = vm.predict(str(CBIN), 10240, 1, 0.0)["process_mib_exact"]
    assert on - vm.predict(str(CBIN), 10240, 1, 0.0, **{"pf_overlap": False})["process_mib_exact"] == 10.0


def after_load(n, pg, slots=1, lo=0.0):
    off = OFF_FROM[1] - vm.predict(str(CBIN), OFF_FROM[0], 1, 0.0)["process_mib_exact"]
    return vm.predict(str(CBIN), n, slots, lo, **kw("kv8v", pg))["process_mib_exact"] + off


# design G.2 (scratchpad ledger3 / research/n5/results/g208/kv8v_ledger.py) [calc]: KV8V at PG 3 by max_len
G2 = {10240: 3437.8, 12288: 3523.8, 13504: 3575.8, 13568: 3577.8, 13632: 3581.8, 13696: 3583.8, 13760: 3587.8}


@pending
@pytest.mark.parametrize("n", sorted(G2))
def test_kv8v_after_load_matches_the_design_ledger(n):
    kv8v_model()
    assert abs(after_load(n, 3) - G2[n]) <= 0.1, (n, after_load(n, 3))


@pending
@pytest.mark.parametrize("pg,cap", [(0, 13696), (3, 13696), (7, 13632), (32, 13504)])
def test_kv8v_capacity_candidates(pg, cap):
    """G.2 / G.3: the largest 64-step max_len with after-load + 16 <= 3,600 MiB at LO 0, 1 slot - the candidate list
    Q5 starts from (the claim itself is Q5's measurement, never this model)."""
    kv8v_model()
    fits = [n for n in range(cap - 256, cap + 257, 64) if after_load(n, pg) + 16 <= 3600]
    assert max(fits) == cap, (pg, fits)
