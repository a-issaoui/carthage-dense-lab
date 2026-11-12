"""X5: the 7B VRAM model (tools/vram_model_bpts.py) against the device memory measured right after load by
carthage-server (research/x5/results/vram_admission_calib.jsonl and the BT-PCIe runs), for multi-slot and streamed
configurations, the allocation probe's rows behind its rounding rule (v2, research/x5/results/alloc_probe_2026-11-02.txt),
and the slot planner built on it. CPU only (the model reads the .cbin header)."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vram_model_bpts as vm  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
IDLE = 4.0  # MiB in use on the idle device when the after-load values were measured
# (slots, max_len, LO MB, streamed layers) -> MiB in use on the device after load (measured; 7 x 512 and the streamed
# row re-measured from the --plan startup summary on 2026-11-02 - the streamed row's earlier 3,372 was 5.8 low; the
# LO 0 rows beyond the stored 4,096-row RoPE table from the startup summary on 2026-11-03, the same with an 8,192- and a
# 10,240-row sidecar: research/x5/results/rope_rows_mem.jsonl)
MEASURED = {(1, 2048, 240, 0): 3380, (2, 1024, 240, 0): 3384, (4, 1024, 120, 0): 3368, (4, 1024, 240, 0): 3502,
            (8, 512, 120, 0): 3384, (8, 512, 60, 14): 3377.8, (7, 512, 120, 0): 3383.8,
            (1, 6144, 0, 0): 3337.8, (1, 8192, 0, 0): 3449.8, (1, 10240, 0, 0): 3567.8}
TOL = 1.0  # MiB: v2 matches every row within 0.1 (the integer-rounded rows: +-0.5)
# the allocation probe (one process per entry): the cudaMalloc sizes in order -> the device growth in MiB
PROBE = [([458752] * 56, 28), ([524288] * 56, 28), ([393216] * 56, 24), ([3670016] * 56, 224), ([4194304] * 56, 224),
         ([4] * 1000, 2), ([600] * 1000, 2), ([1000] * 1000, 2), ([2000] * 1000, 2), ([700000] * 3 + [4000] * 100, 4),
         ([4000] * 100, 2), ([300000] * 7 + [900000], 4), ([1100] * 1600, 4), ([1030] * 1900, 4), ([520] * 3900, 4),
         ([260] * 7900, 4), ([1572864, 400000], 2), ([3000000, 1000000], 6), ([1048576, 400000], 2),
         ([400000, 1048576, 400000], 2), ([2097152, 400000], 4), ([1200000, 800000], 2), ([2000000, 90000], 2),
         ([2096640, 400], 2), ([1300000] * 3 + [700000] * 3, 6)]
# the model's allocation sequence replayed on the GPU (research/x5/alloc_replay.cu): (slots, max_len, LO, streamed) -> MiB
REPLAYED = {(7, 512, 120, 0): 3312, (4, 1024, 120, 0): 3296, (8, 512, 60, 14): 3306}


@pytest.mark.parametrize("sizes,mib", PROBE)
def test_rounding_rule_reproduces_the_allocation_probe(sizes, mib):
    assert vm.cost(sizes) == mib * vm.MIB, (sizes[:2], len(sizes), vm.cost(sizes) / vm.MIB)


@pytest.mark.parametrize("cfg", sorted(REPLAYED))
def test_modelled_sequence_costs_what_its_replay_measured(cfg):
    slots, max_len, lo, stream = cfg
    # the 2026-11-02 replay predates the model's pf_ov group (FIXES G233: lo_stage2_ was then inside ENGINE_INIT_MIB), so
    # it replays the sequence without it
    groups, _ = vm.allocations(vm.header(CBIN), max_len, slots, lo, stream, pf_overlap=False)
    assert vm.cost([s for v in groups.values() for s in v]) == REPLAYED[cfg] * vm.MIB


@pytest.mark.parametrize("cfg", sorted(MEASURED))
def test_prediction_matches_the_measured_after_load_memory(cfg):
    assert os.path.exists(CBIN), f"missing {CBIN}"  # fail, not skip (ROADMAP V7)
    slots, max_len, lo, stream = cfg
    p = vm.predict(CBIN, max_len, slots, lo, stream)
    assert abs(p["process_mib_exact"] + IDLE - MEASURED[cfg]) <= TOL, (cfg, p["process_mib_exact"] + IDLE)


def test_streaming_adds_the_ring_and_ger_buffers():
    a, b = vm.predict(CBIN, 512, 8, 60, 0), vm.predict(CBIN, 512, 8, 60, 14)
    assert 55 < b["process_mib_exact"] - a["process_mib_exact"] < 70


def test_planner_is_conservative_and_monotone():
    """The planned slot count never exceeds what fits the measured memory, and shrinks with context and LO cache."""
    margin = 16 + TOL  # the server's runtime reserve + the model's error budget
    for (slots, max_len, lo, stream), used in MEASURED.items():
        p = vm.plan(CBIN, max_len, 3400, IDLE, margin, lo, stream)
        if used + 16 > 3400:  # the server's admission would refuse this configuration
            assert p is None or p["slots_max"] < slots, (slots, max_len, lo, p)
    plans = [vm.plan(CBIN, n, 3400, IDLE, margin, 120, 0) for n in (512, 1024, 2048, 4096)]
    assert all(p is not None for p in plans), plans
    s = [p["slots_max"] for p in plans if p is not None]
    assert s == sorted(s, reverse=True) and s[0] > s[-1], s
    lo0, lo120 = vm.plan(CBIN, 1024, 3400, IDLE, margin, 0, 0), vm.plan(CBIN, 1024, 3400, IDLE, margin, 120, 0)
    assert lo0 is not None and lo120 is not None and lo0["slots_max"] >= lo120["slots_max"]


def test_draft_vocabulary_group():
    """N5 G221: the truncated draft head's allocations, only for an N the engine accepts."""
    h = vm.header(CBIN)
    V, H = h["config"]["vocab"], h["config"]["hidden"]
    g = vm.allocations(h, 512, 1, 240, 0, 32768)[0]["draft_vocab"]
    assert g == [H // 8 * 32768 * 4, H // 128 * 32768 * 2, H // 128 * 32768 * 2, 32768 * 4]
    for n in (0, 100, V + 64):
        assert vm.allocations(h, 512, 1, 240, 0, n)[0]["draft_vocab"] == []
