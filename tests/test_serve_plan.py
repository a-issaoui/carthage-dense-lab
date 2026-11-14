"""X5 serve plans (tools/serve_plan.py): every measured preset fits its cap under the planning rule, "auto" takes the
planner's slot count without touching the numerics mode (LO cache, streamed layers), a plan that does not fit is not
written, and the model identity covers exactly the header the VRAM model reads. CPU only (the server's checks of a plan
are in tests/test_serve_gpu.py)."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import serve_plan as sp  # noqa: E402
import vram_model_bpts as vm  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
UUID = "GPU-770aac93-bf4d-5d57-83bc-7f0937c8971a"


def plan(slots, max_len, lo=120.0, stream=0, piece=0, cap=3400.0, idle=4.0, preset=None, prebuild=False):
    return sp.make_plan(CBIN, slots, max_len, lo, stream, piece, cap, "test", UUID, idle, 8.0, 16.0, preset, prebuild)


@pytest.mark.parametrize("name", sorted(sp.PRESETS))
def test_every_preset_fits_the_3400_cap_with_one_numerics_mode(name):
    assert os.path.exists(CBIN), f"missing {CBIN}"  # fail, not skip (ROADMAP V7)
    slots, max_len, lo, stream, piece, _ = sp.PRESETS[name]
    assert (lo, stream) == (120, 0)  # one numerics mode: answers do not depend on the preset
    p = plan(slots, max_len, lo, stream, piece, preset=name)
    m = p["memory"]
    assert m["pred_need_mib"] <= 3400 and p["config"]["slots"] == slots and p["preset"] == name, p
    assert m["pred_engine_mib"] == pytest.approx(m["pred_process_mib"] - m["context_mib"], abs=0.11)


def test_auto_takes_the_planners_slot_count_and_keeps_the_numerics_mode():
    for max_len, lo, stream in ((512, 120, 0), (1536, 120, 0), (1024, 0, 0), (512, 60, 14)):
        p = plan("auto", max_len, lo, stream)
        best = vm.plan(CBIN, max_len, 3400, 4.0, 24.0, lo, stream)
        assert best is not None and p["config"]["slots"] == best["slots_max"], (max_len, lo, p)
        assert (p["config"]["lo_cache_mb"], p["config"]["stream_layers"]) == (lo, stream)


def test_a_plan_that_does_not_fit_is_not_written():
    with pytest.raises(SystemExit, match="> the 3400 MiB cap"):
        plan(7, 512)  # 3,383.9 after load + 16 reserve + 8 margin
    with pytest.raises(SystemExit, match="no slot count fits"):
        plan("auto", 8192)
    with pytest.raises(SystemExit, match="> the 3300 MiB cap"):
        plan(4, 1024, cap=3300.0)
    with pytest.raises(SystemExit, match="batch-piece"):
        plan(4, 1024, piece=8)


def test_prebuilt_graphs_are_counted_and_recorded():
    """X5: with --prebuild-graphs the prediction includes the draft graphs built at load (1 per slot, plus one per batch
    size with more than one slot: 4 MiB each, measured +4 / +16 / +32 MiB at 1 / 2 / 4 slots), the plan records it, and
    "auto" counts them (they grow with the slots); without it nothing changes."""
    for slots, max_len, graphs in ((1, 2048, 1), (2, 1024, 4), (4, 1024, 8)):
        base, pre = plan(slots, max_len, cap=3904.0), plan(slots, max_len, cap=3904.0, prebuild=True)
        assert base["config"]["prebuild_graphs"] is False and base["memory"]["graph_mib"] == 0
        assert pre["config"]["prebuild_graphs"] is True and pre["memory"]["graph_mib"] == 4.0 * graphs
        for k in ("pred_process_mib", "pred_engine_mib", "pred_need_mib"):
            assert pre["memory"][k] == pytest.approx(base["memory"][k] + 4.0 * graphs, abs=0.11), (slots, k)
    with pytest.raises(SystemExit, match="prebuilt graphs 32"):
        plan(4, 1024, prebuild=True)  # the general preset fits 3,400 only with its graphs built lazily
    for max_len in (512, 1024):
        want = max(n for n in range(1, 17) if vm.predict(CBIN, max_len, n, 120.0, 0)["process_mib_exact"] +
                   vm.prebuilt_graphs(n) * vm.GRAPH_MIB + 4.0 + 24.0 <= 3400)
        got = plan("auto", max_len, prebuild=True)["config"]["slots"]
        assert got == want < plan("auto", max_len)["config"]["slots"], (max_len, got, want)


def test_header_identity_covers_the_header_only(tmp_path):
    def cbin(header, payload):
        f = tmp_path / "m.cbin"
        js = json.dumps(header).encode()
        f.write_bytes(b"CBIN0001" + len(js).to_bytes(8, "little") + js + payload)
        return sp.header_identity(str(f))
    a, b = cbin({"x": 1}, b"\0" * 64), cbin({"x": 1}, b"\1" * 64)
    assert a["header_fnv1a64"] == b["header_fnv1a64"] and a["bytes"] == b["bytes"]
    assert cbin({"x": 2}, b"\0" * 64)["header_fnv1a64"] != a["header_fnv1a64"]
    assert cbin({"x": 1}, b"\0" * 65)["bytes"] == a["bytes"] + 1
    # FNV-1a 64 of the empty-object header, computed independently
    h = 0xCBF29CE484222325
    for byte in b"CBIN0001" + (2).to_bytes(8, "little") + b"{}":
        h = ((h ^ byte) * 0x100000001B3) % 2**64
    assert cbin({}, b"")["header_fnv1a64"] == f"{h:016x}"


def test_cap_resolution_follows_the_servers_order(monkeypatch):
    monkeypatch.setenv("VRAM_KILL_MB", "3600")
    assert sp.resolve_cap(UUID, 3000.0) == (3000.0, "--vram-cap-mib")
    assert sp.resolve_cap(UUID, None) == (3600.0, "VRAM_KILL_MB")
    monkeypatch.delenv("VRAM_KILL_MB")
    cap, src = sp.resolve_cap(UUID, None)  # the smallest of this GPU's two profiles (3,400 / 3,600)
    assert cap == 3400.0 and src.endswith("gtx1650_i7-10750H.v2.json"), (cap, src)
    with pytest.raises(SystemExit, match="no VRAM cap"):
        sp.resolve_cap("GPU-00000000-0000-0000-0000-000000000000", None)


def test_vram_kill_mb_present_but_invalid_is_refused(monkeypatch):
    for bad in ("", "0", "-5", "inf", "nan", "x"):
        monkeypatch.setenv("VRAM_KILL_MB", bad)
        with pytest.raises(SystemExit, match="VRAM_KILL_MB must be a positive"):
            sp.resolve_cap(UUID, None)


def test_output_naming_the_model_is_refused(tmp_path):
    import subprocess
    f = tmp_path / "m.cbin"
    js = b"{}"
    f.write_bytes(b"CBIN0001" + len(js).to_bytes(8, "little") + js)
    (tmp_path / "link.cbin").hardlink_to(f)
    for out in (f, tmp_path / "link.cbin"):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/serve_plan.py"), "--cbin", str(f), "--max-len",
                            "512", "--cap-mib", "3400", "--idle-mib", "4", "--gpu-uuid", UUID, "-o", str(out)],
                           capture_output=True, text=True)
        assert r.returncode == 2 and "-o names the model file" in r.stderr, r.stderr
        assert f.read_bytes().startswith(b"CBIN0001"), "the model was overwritten"


def test_output_is_replaced_not_truncated(tmp_path):
    """-o is written to a temporary file and renamed over: a file -o was hard-linked to keeps its bytes."""
    import subprocess
    other, out = tmp_path / "other.bin", tmp_path / "plan.json"
    other.write_bytes(b"keep me")
    out.hardlink_to(other)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/serve_plan.py"), "--cbin", CBIN, "--preset", "general",
                        "--cap-mib", "3400", "--idle-mib", "4", "--gpu-uuid", UUID, "-o", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert other.read_bytes() == b"keep me" and json.loads(out.read_text())["preset"] == "general"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["other.bin", "plan.json"]  # no temporary left behind
