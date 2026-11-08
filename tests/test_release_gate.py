"""ROADMAP V1: release-gate plumbing (tools/release_gate.py), GPU-free. The byte-equality run itself is exercised by
`release_gate.py check` (reports/release/check-*.json), including a negative control that must FAIL."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import release_gate as rg  # noqa: E402

EXE = ROOT / "build/carthage-native"


def test_kernel_diff_names_changed_missing_and_new():
    assert rg.kernel_diff({"a": "1", "b": "2"}, {"a": "1", "b": "2"}) == []
    assert rg.kernel_diff({"a": "1", "b": "2"}, {"a": "9", "c": "3"}) == ["CHANGED a", "MISSING b", "NEW c"]


def test_a_rename_map_pairs_identical_kernels_and_fails_every_other_outcome():
    """N5 H27: a renamed kernel with identical SASS (and registers) passes; each way a pair can be wrong fails by name,
    and a mapped name no longer reads as MISSING / NEW."""
    pinned, regs_old = {"old": "h", "keep": "k", "gone": "g"}, {"old": 40}
    assert rg.kernel_diff(pinned, {"new": "h", "keep": "k", "gone": "g"}, {"old": "new"},
                          (regs_old, {"new": 40})) == ["RENAMED old -> new"]
    assert rg.kernel_failures(["carthage-native: RENAMED old -> new"]) == []
    cases = {  # now, renames, regs -> the failure line
        "RENAME-CHANGED old -> new": ({"new": "h2", "keep": "k", "gone": "g"}, {"old": "new"}, None),
        "RENAME-REGS old -> new: 40 -> 48 registers": ({"new": "h", "keep": "k", "gone": "g"}, {"old": "new"},
                                                       (regs_old, {"new": 48})),
        "RENAME-MISSING old -> new: not built": ({"keep": "k", "gone": "g"}, {"old": "new"}, None),
        "RENAME-STALE old -> new: the old name is still built": ({"old": "h", "new": "h", "keep": "k", "gone": "g"},
                                                                {"old": "new"}, None),
        "RENAME-UNKNOWN nope: not in the release": ({"old": "h", "keep": "k", "gone": "g"}, {"nope": "x"}, None),
        "RENAME-TAKEN old -> keep: the new name is already in the release": ({"gone": "g", "keep": "h"},
                                                                              {"old": "keep"}, None),
        "RENAME-REGS old -> new: None -> None registers": ({"new": "h", "keep": "k", "gone": "g"}, {"old": "new"},
                                                           ({}, {})),
    }
    for line, (now, ren, regs) in cases.items():
        got = rg.kernel_diff(pinned, now, ren, regs)
        assert got[0] == line and rg.kernel_failures(got), (line, got)
    # unmapped changes still fail as before, beside a good pair
    got = rg.kernel_diff(pinned, {"new": "h", "keep": "k2", "extra": "e"}, {"old": "new"}, (regs_old, {"new": 40}))
    assert got == ["RENAMED old -> new", "CHANGED keep", "MISSING gone", "NEW extra"]


def test_a_rename_of_the_built_engine_onto_itself_passes():
    """The pair check on real SASS and cuobjdump's register counts: every built kernel, pinned under a fake old name,
    is RENAMED onto its own name; one register more fails."""
    assert EXE.is_file(), "native build missing (ROADMAP rule 8: fail, not skip)"
    now, regs = rg.sass_hashes(EXE), rg.reg_counts(EXE)
    assert set(regs) >= set(now) and all(r > 0 for r in regs.values())
    ren = {f"old_{k}": k for k in now}
    pinned = {f"old_{k}": h for k, h in now.items()}
    old_regs = {f"old_{k}": regs[k] for k in now}
    got = rg.kernel_diff(pinned, now, ren, (old_regs, regs))
    assert len(got) == len(now) and not rg.kernel_failures(got)
    k = next(iter(now))
    assert rg.kernel_failures(rg.kernel_diff(pinned, now, ren, ({**old_regs, f"old_{k}": regs[k] + 1}, regs)))


def test_a_rename_map_refuses_two_old_names_on_one_new(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"renames": {"a": "n", "b": "n"}}))
    with pytest.raises(SystemExit, match="two old kernels"):
        rg.load_renames(f)
    assert rg.load_renames(None) == {}


def test_sass_hashes_cover_the_engine_and_are_stable():
    assert EXE.is_file(), "native build missing (ROADMAP rule 8: fail, not skip)"
    h = rg.sass_hashes(EXE)
    assert len(h) > 50 and all(len(v) == 64 for v in h.values())
    assert any("decode" in k for k in h)
    assert rg.sass_hashes(EXE) == h


def test_sass_parser_ignores_encodings_and_spacing(monkeypatch):
    text = ("\t\tFunction : _Z3fooPf\n"
            "        /*0000*/                   MOV R1, c[0x0][0x28] ;                 /* 0x00000a0000017a02 */\n"
            "        /*0010*/   EXIT ;  /* 0x000000000000794d */\n")
    other = text.replace("0x00000a0000017a02", "0x1111111111111111").replace("MOV R1,", "MOV  R1,")
    changed = text.replace("c[0x0][0x28]", "c[0x0][0x2c]")

    class R:
        def __init__(self, s):
            self.stdout = s
    for t, same in ((other, True), (changed, False)):
        monkeypatch.setattr(rg.subprocess, "run", lambda *a, s=text, **k: R(s))
        h0 = rg.sass_hashes("x")
        monkeypatch.setattr(rg.subprocess, "run", lambda *a, s=t, **k: R(s))
        assert (rg.sass_hashes("x") == h0) is same


def test_sass_parser_refuses_an_empty_disassembly(monkeypatch):
    monkeypatch.setattr(rg.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "Fatbin elf code:\n"})())
    with pytest.raises(SystemExit):
        rg.sass_hashes("x")


@pytest.mark.parametrize("tag", ["../x", "a b", "", "x/y"])
def test_freeze_refuses_unsafe_tags(tag):
    with pytest.raises(SystemExit):
        rg.freeze(tag)


def fake_release(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "RELEASES", tmp_path / "releases")
    monkeypatch.setattr(rg, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(rg, "ROOT", tmp_path)
    d = tmp_path / "releases/r0"
    d.mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    for b in rg.BINS:
        (d / b).write_bytes(b"binary " + b.encode())
    man = json.dumps({"files": {b: rg.sha(d / b) for b in rg.BINS}, "kernels": {}, "frozen": "2026-10-27T00:00:00"})
    (d / "manifest.json").write_text(man)
    (tmp_path / "reports/r0.json").write_text(man)
    committed = {"r0": json.loads(man)}  # what `git show HEAD:` would return
    monkeypatch.setattr(rg, "committed_manifest", lambda tag: committed.get(tag))
    return d


def test_release_refuses_a_modified_frozen_binary(tmp_path, monkeypatch):
    d = fake_release(tmp_path, monkeypatch)
    rg.release("r0")
    (d / "carthage-native").write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="modified"):
        rg.release("r0")


def test_release_refuses_a_rewritten_local_manifest(tmp_path, monkeypatch):
    d = fake_release(tmp_path, monkeypatch)
    (d / "carthage-native").write_bytes(b"tampered")
    m = json.loads((d / "manifest.json").read_text())
    m["files"]["carthage-native"] = rg.sha(d / "carthage-native")
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="committed"):
        rg.release("r0")


def test_release_ignores_the_working_tree_report(tmp_path, monkeypatch):
    d = fake_release(tmp_path, monkeypatch)
    (d / "carthage-native").write_bytes(b"tampered")
    m = json.loads((d / "manifest.json").read_text())
    m["files"]["carthage-native"] = rg.sha(d / "carthage-native")
    for f in (d / "manifest.json", tmp_path / "reports/r0.json"):  # an uncommitted edit of both copies
        f.write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="committed"):
        rg.release("r0")


def test_freeze_refuses_a_tag_with_a_committed_manifest(tmp_path, monkeypatch):
    fake_release(tmp_path, monkeypatch)
    import shutil
    shutil.rmtree(tmp_path / "releases/r0")  # a fresh checkout: releases/ is not committed
    (tmp_path / "reports/r0.json").unlink()
    with pytest.raises(SystemExit, match="frozen once"):
        rg.freeze("r0")


def test_freeze_refuses_an_existing_tag(tmp_path, monkeypatch):
    fake_release(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="frozen once"):
        rg.freeze("r0")


def test_latest_tag_is_the_last_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "RELEASES", tmp_path)
    for tag, when in (("b", "2026-10-02"), ("a", "2026-10-03")):
        (tmp_path / tag).mkdir()
        (tmp_path / tag / "manifest.json").write_text(json.dumps({"frozen": when}))
    assert rg.latest_tag() == "a"


def test_gated_accepts_only_recorded_binaries(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "REPORTS", tmp_path)
    monkeypatch.setattr(rg, "GATED", tmp_path / "gated.json")
    build = tmp_path / "build"
    build.mkdir()
    for b in rg.BINS:
        (build / b).write_bytes(b"x " + b.encode())
    files = lambda: {b: rg.sha(build / b) for b in rg.BINS}
    assert "no gated build" in (rg.gated(build) or "")
    rg.record_gated("freeze r0", "c0", {}, files())
    assert rg.gated(build) is None
    (build / "carthage-native").write_bytes(b"same kernels, other host code")
    assert "match no gated build" in (rg.gated(build) or "")
    rg.record_gated("check vs r0", "c1", {}, files())
    assert rg.gated(build) is None and len(json.loads((tmp_path / "gated.json").read_text())) == 2
    (build / "libcarthage_dense.so").unlink()  # one binary alone never matches
    assert "missing" in (rg.gated(build) or "")


def test_gated_ignores_rows_without_file_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "GATED", tmp_path / "gated.json")
    build = tmp_path / "build"
    build.mkdir()
    for b in rg.BINS:
        (build / b).write_bytes(b"x")
    (tmp_path / "gated.json").write_text(json.dumps([{"how": "old", "kernels": {}}]))
    assert "match no gated build" in (rg.gated(build) or "")


def long_window(tmp_path, monkeypatch, n):
    monkeypatch.setattr(rg, "LONG", tmp_path)
    (tmp_path / "items_wt2.txt").write_text(" ".join(["7"] * n) + "\n")


def test_sanitize_refuses_a_short_window(tmp_path, monkeypatch):
    long_window(tmp_path, monkeypatch, 2055)
    with pytest.raises(SystemExit, match="2,056"):
        rg.sanitize(Path("exe"), tmp_path)


def test_sanitize_records_a_missing_or_hung_tool_as_not_clean(tmp_path, monkeypatch):
    long_window(tmp_path, monkeypatch, 2056)
    errors = iter([FileNotFoundError("compute-sanitizer"), rg.subprocess.TimeoutExpired("cs", 7200)] * 8)

    def boom(*a, **k):
        raise next(errors)
    monkeypatch.setattr(rg, "run_group", boom)
    res = rg.sanitize(Path("exe"), tmp_path)
    assert len(res) == 3 * len(rg.SANITIZERS) and all(v.startswith("not run") for v in res.values())


def test_sanitizer_cases_run_with_openmp_unbound(tmp_path, monkeypatch):
    """N5 E57: a bound process pinned compute-sanitizer's own threads to one core (queue 36c's gate timed out)."""
    long_window(tmp_path, monkeypatch, 2056)
    monkeypatch.setenv("OMP_PROC_BIND", "close")
    envs = []

    def ok(argv, env, timeout):
        envs.append((argv, env))
        return rg.subprocess.CompletedProcess(argv, 0, "========= ERROR SUMMARY: 0 errors\n", "")
    monkeypatch.setattr(rg, "run_group", ok)
    res = rg.sanitize(Path("exe"), tmp_path)
    assert len(envs) == 3 * len(rg.SANITIZERS) and all(v == "clean" for v in res.values())
    assert not any(k in env for _, env in envs for k in ("OMP_PLACES", "OMP_PROC_BIND"))
    assert all(env["CARTHAGE_DENSE_LIB"].endswith("libcarthage_dense.so") for argv, env in envs
               if "capi_sanitize_case" in " ".join(argv))


def test_run_group_kills_the_sanitizer_target_on_timeout(tmp_path):
    marker = tmp_path / "survivor"
    with pytest.raises(rg.subprocess.TimeoutExpired):  # the grandchild would write the marker after 2 s if it survived
        rg.run_group(["bash", "-c", f"(sleep 2; touch {marker}) & wait"], None, 0.5)
    import time
    time.sleep(3)
    assert not marker.exists()


def test_a_stopped_gate_takes_its_sanitizer_run_with_it(tmp_path):
    """N5 E56: queue 36b's step timeout SIGTERMed the gate; its sanitizer run (its own session) kept the GPU."""
    import os
    import subprocess
    import time
    pidf = tmp_path / "pid"
    code = (f"import sys; sys.path.insert(0, {str(ROOT / 'tools')!r}); import release_gate as rg; rg.stop_on_sigterm(); "
            f"rg.run_group(['bash', '-c', 'echo $$ > {pidf}; exec sleep 300'], None, 600)")
    gate = subprocess.Popen([sys.executable, "-c", code])
    for _ in range(300):
        if pidf.exists() and pidf.read_text().strip():
            break
        time.sleep(0.1)
    target = int(pidf.read_text())
    gate.terminate()
    assert gate.wait(30) == 128 + 15
    with pytest.raises(ProcessLookupError):  # reaped by run_group, not left running
        os.kill(target, 0)


def test_queue_logs_and_reports_do_not_make_a_check_dirty():
    # N5 E6: a queue log modified during the run recorded every check as "+dirty"; git() strips the first line's space
    porcelain = "M research/n1/results/gpu_queue.log\n M reports/release/gated.json\nMM native/engine_load.cu\n" \
                " M research/n1/long_gates.py\nR  tools/a.py -> tools/b.py"
    assert rg.dirty_files(porcelain) == ["native/engine_load.cu", "research/n1/long_gates.py", "tools/b.py"]
    assert rg.dirty_files("M research/n5/results/quality/validate.txt") == []


@pytest.mark.parametrize("sw", [{"q25_1.5b": 1024, "q25_3b": 1024}, {"q25_1.5b": 1515, "q25_3b": 2940}])
def test_outputs_gate_the_shipped_qwen25_path_across_its_switch(tmp_path, monkeypatch, sw):
    """N5 G152 / G180: besides the 0.6B and the golden model, every check run covers the shipped Qwen2.5-1.5B / 3B
    default: one-row tfscore over sw - 64 .. sw + 76 (both decode classes), llscore rows below and from sw, detcheck;
    at sw 1,024 exactly r2's rows (960 - 1,100; 516 / 1,020)."""
    calls, envs = [], []

    def fake(argv, env=None, input=None, **k):
        calls.append((argv, input))
        envs.append(env or {})
        for a in argv[2:]:  # the output files a check reads back
            if Path(a).suffix in (".bin", ".gen", ".join", ".ll", ".gll", ".gdg", ".txt") and str(tmp_path) in a:
                Path(a).touch()
        return rg.subprocess.CompletedProcess(argv, 0, "{}\n", "")
    monkeypatch.setattr(rg.subprocess, "run", fake)
    monkeypatch.setattr(rg, "ITEMS", tmp_path / "items.llscore")  # data/ is local (untracked); the content is not read
    rg.ITEMS.write_text("1 2 3 | 4\n" * 8)
    res = rg.outputs(Path("exe"), tmp_path, sw)
    for name, model in rg.SHIPPED.items():
        assert {f"{name}/tfscore", f"{name}/llscore", f"{name}/detcheck"} <= set(res)
        w = sw[name]
        tf = [(a, i) for a, i in calls if a[1] == "tfscore" and a[2] == str(model)]
        assert len(tf) == 1 and tf[0][0][3:5] == [str(w - 64), str(w + 76)] and len(tf[0][1].split()) == w + 76
        rows = (tmp_path / f"{name}_rows.txt").read_text().splitlines()
        assert [len(r.split(" | ")[0].split()) for r in rows] == [w - 508, w - 4]
        assert all(len(r.split(" | ")[1].split()) == 8 for r in rows)
    if sw["q25_1.5b"] == 1024:
        assert [len(r.split(" | ")[0].split()) for r in (tmp_path / "q25_1.5b_rows.txt").read_text().splitlines()] == [
            516, 1020]
    # N5 E86: the 0.6B quality artifact's W6 path, decode and prefill, by default and under its quality env
    assert {f"q06_w6/{c}/{k}" for c in ("default", "quality") for k in ("detgen", "llscore")} <= set(res)
    w6 = [(a, e) for (a, _), e in zip(calls, envs, strict=True) if str(rg.QUALITY_MODEL) in a]
    assert len(w6) == 4 and "CARTHAGE_D_RESFUSE" not in rg.QUALITY and rg.QUALITY_MODEL.name.endswith("-down6.cbin")
    # the quality rows run under the quality flags, the default rows under none of them (Codex q48 #4)
    for i, (a, e) in enumerate(w6):
        assert all(e.get(k) == v for k, v in rg.QUALITY.items()) == (i >= 2), (a, {k: e.get(k) for k in rg.QUALITY})


def _uleb128(v):
    out = bytearray()
    while True:
        b, v = v & 0x7F, v >> 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _image(pid, mtime, build_id, code=b"\x90" * 64):
    """A stand-in for a build: code, nvcc's temp name, a line-table file entry, the build id (N5 E25's noise)."""
    return (code + b"tmpxft_%08x_00000000-6_engine_load.cudafe1.cpp\x00" % pid
            + b"carthage_decode_tiled.cu\x00\x01" + _uleb128(mtime) + _uleb128(4096) + build_id + code)


def test_same_sources_rebuilt_differ_only_in_build_noise():
    """N5 E25: a rebuild changes the build id, the tmpxft names and the source mtimes, and nothing else may differ."""
    a, b = _image(0x16A5DE, 1762300000, b"\x11" * 20), _image(0x1A65FF, 1762310000, b"\x22" * 20)
    fb = (0, len(a))  # the whole stand-in is the fatbin
    assert rg.outside_noise(a, b, b"\x11" * 20, b"\x22" * 20, fb, fb) == []
    # a source mtime outside the .nv_fatbin section is data, not noise (Codex q23 #1)
    assert rg.outside_noise(a, b, b"\x11" * 20, b"\x22" * 20)
    # one file's valid temp name does not mask non-hex bytes in the other (Codex q23 #2)
    junk = b.replace(b"tmpxft_001a65ff", b"tmpxft_zzzzzzzz")
    assert rg.outside_noise(a, junk, b"\x11" * 20, b"\x22" * 20, fb, fb)
    flipped = bytearray(b)
    flipped[3] ^= 1  # a code byte
    assert rg.outside_noise(a, bytes(flipped), b"\x11" * 20, b"\x22" * 20, fb, fb) == [3]
    assert rg.outside_noise(a, b + b"\x00") == [-1]  # another size: never the same build
    # without the build ids the id bytes are not noise; a source length (not a time) is not noise either
    assert rg.outside_noise(a, b)
    c = _image(0x16A5DE, 1762300000, b"\x11" * 20).replace(_uleb128(4096), _uleb128(4097))
    assert rg.outside_noise(a, c, b"\x11" * 20, b"\x11" * 20, fb, fb)


def test_switches_read_the_plan_and_default_to_r2s_1024(monkeypatch):
    """N5 G180: the shipped rows' switch comes from the binary's launch plan; a plan without the field (r2) is 1,024;
    a switch outside the gate's 4,096-token window is refused."""
    plans = iter(['{"plan_version": 1, "long_min_pos": 1515}'] * 2 + ['{"plan_version": 1}'] * 2)
    monkeypatch.setattr(rg.subprocess, "run", lambda argv, **k: rg.subprocess.CompletedProcess(argv, 0, next(plans), ""))
    assert rg.switches(Path("exe")) == {"q25_1.5b": 1515, "q25_3b": 1024}
    # a cache format switched by the rows' longer MAX_LEN moves the switch: refused (Codex q55 #1)
    lens, plans = [], iter(['{"long_min_pos": 2940}', '{"long_min_pos": 1024}'])

    def by_len(argv, env, **k):
        lens.append(env["CARTHAGE_MAX_LEN"])
        return rg.subprocess.CompletedProcess(argv, 0, next(plans), "")
    monkeypatch.setattr(rg.subprocess, "run", by_len)
    with pytest.raises(SystemExit, match="cache path changed"):
        rg.switches(Path("exe"))
    assert lens == ["2304", "3016"]
    with pytest.raises(SystemExit, match="outside the gate's window"):
        rg.shipped_checks(lambda *a, **k: None, Path("/nonexistent"), {}, {"q25_1.5b": 4021, "q25_3b": 1024})


def test_flags_equal_names_every_check_a_flag_set_changes(monkeypatch, tmp_path):
    """N5 A15: flags_equal runs the shipped checks once with no flags, then once per flag set, and lists the checks
    whose digest differs from the default's (CPU only: a fake check runner)."""
    def fake_shipped(run, tmp, flags, sw):
        for name in ("q25_1.5b/tfscore", "q25_1.5b/llscore", "q25_3b/detcheck"):
            changed = flags.get("CARTHAGE_X") == "1" and name.endswith("llscore")
            run(name, ["--changed" if changed else "--same"], {})

    def fake_runner(exe, res):
        return lambda name, argv, env, files=(), stdin=None, timeout=0: res.__setitem__(name, argv[0])
    monkeypatch.setattr(rg, "shipped_checks", fake_shipped)
    monkeypatch.setattr(rg, "_runner", fake_runner)
    monkeypatch.setattr(rg, "switches", lambda exe: {"q25_1.5b": 1515, "q25_3b": 2940})
    base, diff = rg.flags_equal(tmp_path / "exe", [{"CARTHAGE_Y": "1"}, {"CARTHAGE_X": "1"}], tmp_path)
    assert len(base) == 3 and diff == {"CARTHAGE_Y=1": [], "CARTHAGE_X=1": ["q25_1.5b/llscore"]}
