"""N5 G208 stage 1, tests first: the KV8V dispatch of the 7B in research/n5/dispatch.json (CLAUDE.md rule 2) and, on the
GPU, the kernels that actually launch per reader family (design B.1, I.6 "nsys kernel names must show no fp16 reader").
The entry ids and numerics classes below are the ones the design's B.2 numerics list implies (tests_first.md):
V quantisation = precision (the mode), DT1 / PA2 vs the per-position kernels = reassociation, the PERM ring writers and
kv8-rows vs decode_attention_kv8 M > 1 = byte_identical; the draft variants change proposals only (precision).
test_dispatch_table.py checks every anchor; this file checks that the KV8V entries exist and are classified.
The GPU test needs nsys and the lock (tools/measuring_lock.py run --)."""
import json
import os
import re

import pytest

from g208_pending import ROOT, CBIN, pending, require_kv_knob

# id -> (numerics, a kernel name the entry names, numerics_vs must name this existing entry or kernel)
KV8V = {
    "bpts.kv8v.prefill.writer": ("precision", "rope_kv8_kernel", "rope_kv"),
    "bpts.kv8v.prefill.attention.pa2": ("reassociation", "prefill_flash_kernel", "decode_attention_kv8"),
    "bpts.kv8v.verify.attention.kv8": ("precision", "decode_attention_kv8_kernel", "decode_attention_kernel"),
    "bpts.kv8v.verify.attention.kv8_rows": ("byte_identical", "decode_attention_rows_kernel", "decode_attention_kv8"),
    "bpts.kv8v.verify.attention.dt1": ("reassociation", "decode_tiled_quant_kernel", "decode_attention_kv8"),
    "bpts.kv8v.draft.ring_perm": ("byte_identical", "rope_kv_ring_kernel", "rope_kv_ring"),
    "bpts.kv8v.draft.attention.gqa": ("precision", "draft_attention_gqa_part_kernel", "draft_attention_gqa"),
    "bpts.kv8v.batch.draft_attention_rows": ("precision", "draft_attention_rows_kernel", "draft_attention_rows"),
}
KNOBS = {"CARTHAGE_BPTS_KV", "CARTHAGE_BPTS_ATTN"}


def table():
    return json.loads((ROOT / "research/n5/dispatch.json").read_text())


@pending
@pytest.mark.parametrize("eid", sorted(KV8V))
def test_kv8v_entry_is_tabled(eid):
    require_kv_knob()
    entries = {e["id"]: e for e in table()["entries"]}
    assert eid in entries, f"research/n5/dispatch.json has no {eid}"  # the knob exists: a missing entry is a failure
    e, (numerics, kernel, vs) = entries[eid], KV8V[eid]
    assert e["numerics"] == numerics, (eid, e["numerics"])
    assert re.search(rf"\b{kernel}\b", e["kernel"]), (eid, e["kernel"])
    assert vs in (e["numerics_vs"] or ""), (eid, e["numerics_vs"])
    assert (e.get("knob") or {}).get("env") in KNOBS, (eid, e.get("knob"))
    assert any(a["file"] == "native/engine_bpts.cu" for a in e["anchors"]), f"{eid}: no anchor in the engine's dispatch"
    assert e["shipped"]["qwen2.5-7b-bpts"].startswith(("band", "taken", "not_taken")), e["shipped"]


@pending
def test_the_mode_knob_is_registered():
    """F.1: CARTHAGE_BPTS_KV = fp16 | kv8v (default fp16, class candidate until the gates pass); CARTHAGE_BPTS_ATTN =
    auto | dt1 | kv8 (class test); CARTHAGE_TEST_DMALLOC_FAIL (class test, I.7)."""
    require_kv_knob()
    knobs = json.loads((ROOT / "tools/knob_registry.json").read_text())["knobs"]
    want = (("CARTHAGE_BPTS_KV", "candidate"), ("CARTHAGE_BPTS_ATTN", "test"), ("CARTHAGE_TEST_DMALLOC_FAIL", "test"))
    absent = [name for name, _ in want if name not in knobs]
    assert not absent, f"tools/knob_registry.json has no {absent}"  # the knob exists: a missing entry is a failure
    for name, cls in want:
        assert knobs[name]["class"] == cls, (name, knobs[name])
    assert knobs["CARTHAGE_BPTS_KV"]["default"] == "fp16"


# the kernels the 7B must (and must not) launch in KV8V, per family: prefill 1,100 tokens (PA2_kv8 chunks), K = 0 and
# K = 3 decode (one-row and 4-row verify, GQA drafts) - test_dispatch_kernels.py's probe
COMMON_WANT = ["prefill_flash_kernel", "rope_kv8_kernel", "draft_attention_gqa_part_kernel", "rope_kv_ring_kernel"]
COMMON_FORBID = ["prefill_attention_kernel", "decode_attention_kernel", "rope_kv_kernel", "draft_attention_kernel",
                 "rope_kv_kv1_kernel"]  # every fp16 reader / writer of the main cache
FAMILY = {"kv8": (["decode_attention_kv8_kernel", "decode_attention_rows_kernel"], ["decode_tiled_quant_kernel"]),
          "dt1": (["decode_tiled_quant_kernel"], ["decode_attention_kv8_kernel", "decode_attention_rows_kernel"])}


@pending
@pytest.mark.parametrize("family", sorted(FAMILY))
def test_kv8v_launches_no_fp16_reader(tmp_path, monkeypatch, family):
    require_kv_knob()
    from test_dispatch_kernels import kernel_name, kernels
    assert CBIN.exists(), f"missing {CBIN}"
    for k in [k for k in os.environ if k.startswith("CARTHAGE_") and k != "CARTHAGE_GPU_LOCK_HELD"]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("CARTHAGE_BPTS_KV", "kv8v")
    monkeypatch.setenv("CARTHAGE_BPTS_ATTN", family)
    names, _, err = kernels(tmp_path, "bpts", CBIN, 1100)
    assert f"family {'A' if family == 'dt1' else 'B'}" in err, err[-2000:]  # F.2's startup line
    base = {kernel_name(x) for x in names}
    want, forbid = FAMILY[family]
    assert set(COMMON_WANT + want) <= base, sorted(set(COMMON_WANT + want) - base)
    assert not set(COMMON_FORBID + forbid) & base, sorted(set(COMMON_FORBID + forbid) & base)
