"""N5 H28 / E75: tools/plan_vs_capture.py compares slot by slot (base name, grid, block, registers in allocation units)
and reports exact register differences, flagging any that is not a round-up."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import plan_vs_capture as pvc  # noqa: E402


def plan(*ks):
    return {"launches": [{"kernel": f"void {k}<4, 1>(int const*)", "grid": [g, 1, 1], "block": [32, 8, 1], "regs": r}
                         for k, g, r in ks]}


def cap(*ks):
    return {"slots": [{"kernel": f"{k}<", "grid": g, "block": 256, "regs": r} for k, g, r in ks]}


def test_equal_launches_and_allocation_units():
    assert pvc.diff(plan(("a", 28, 80), ("b", 1, 14)), cap(("a", 28, 80), ("b", 1, 16))) == []  # 14 -> 16: one unit
    assert pvc.exact_regs(plan(("b", 1, 14)), cap(("b", 1, 16))) == {"differ": [["b", 14, 16]], "all_round_up": True,
                                                                    "at_or_above_16": 0}
    assert pvc.exact_regs(plan(("c", 1, 19)), cap(("c", 1, 24)))["at_or_above_16"] == 1


def test_differences_are_reported():
    assert pvc.diff(plan(("a", 28, 80)), cap(("a", 32, 80))) == ["slot 0: plan ('a', 28, 256, 10) != capture ('a', 32, 256, 10)"]
    assert pvc.diff(plan(("a", 28, 80), ("b", 1, 8)), cap(("a", 28, 80))) == ["plan 2 launches, capture 1"]
    assert not pvc.exact_regs(plan(("b", 1, 14)), cap(("b", 1, 24)))["all_round_up"]  # two units: not a rounding


def test_dimensions_compare_when_the_capture_has_them():
    p = plan(("a", 8, 80))
    p["launches"][0]["grid"] = [2, 4, 1]
    c = {"slots": [{"kernel": "a<", "grid": [4, 2, 1], "block": [32, 8, 1], "regs": 80}]}
    assert pvc.diff(p, c) != []  # Codex: equal sizes, different dimensions
    c["slots"][0]["grid"] = [2, 4, 1]
    assert pvc.diff(p, c) == []


def _sqlite(path, names):
    import sqlite3
    db = sqlite3.connect(path)
    db.execute("create table StringIds (id integer, value text)")
    db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL (demangledName integer, gridX, gridY, gridZ, blockX, blockY, "
               "blockZ, registersPerThread, staticSharedMemory, dynamicSharedMemory, start, end)")
    ids = {n: i for i, n in enumerate(sorted(set(names)))}
    db.executemany("insert into StringIds values (?, ?)", [(i, f"void {n}<4>(int)") for n, i in ids.items()])
    db.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, 28, 1, 1, 256, 1, 1, 32, 0, 0, ?, ?)",
                   [(ids[n], 10 * t, 10 * t + 5) for t, n in enumerate(names)])
    db.commit()
    db.close()
    return str(path)


def test_sqlite_reads_the_first_pass_and_refuses_setup_kernels(tmp_path):
    """Codex r3 #1: tokens() and load() order by the same start time, so the first N rows are the first pass; kernels
    before it make the first pass differ from the next, which tokens() refuses (never a silent slot shift)."""
    import pytest
    end = "argmax_final_kernel"
    p = ["qgemv2_kernel", "rmsnorm_kernel", end]
    got = pvc.load(_sqlite(tmp_path / "ok.sqlite", p + p))
    assert [pvc.base(s["kernel"]) for s in got["slots"]] == p and got["slots"][0]["grid"] == [28, 1, 1]
    with pytest.raises(ValueError, match="different sequences"):
        pvc.load(_sqlite(tmp_path / "setup.sqlite", ["memset_kernel"] + p + p))


def test_anonymous_namespace_kernels_keep_their_names():
    """N5 E80: '(anonymous namespace)::k<...>' (cudaFuncGetName) and '<unnamed>::k<' (nsys) were both cut to '' at their
    first '(' / '<', so any two such kernels compared equal."""
    assert pvc.base("void (anonymous namespace)::decode_tiled_quant_kernel<2, 128>(__half const*)") == "decode_tiled_quant_kernel"
    assert pvc.base("<unnamed>::decode_tiled_quant_kernel<") == "decode_tiled_quant_kernel"
    assert pvc.base("<unnamed>::other_kernel<") != pvc.base("<unnamed>::decode_tiled_quant_kernel<")


def test_instantiations_compare_when_the_table_has_them():
    """N5 E81: nsys's '(int)4, (bool)0' and cudaFuncGetName's '4, false' are one spelling; a W8 instantiation does not
    match a W4 plan at equal grid, block and registers."""
    assert pvc.instantiation("void qgemv2_kernel<(int)4, (int)1, (int)1, (bool)0>(const int *)") == \
        pvc.instantiation("void qgemv2_kernel<4, 1, 1, false>(int const*)") == "qgemv2_kernel<4, 1, 1, false>"
    p = plan(("qgemv2_kernel", 28, 58))
    w8 = {"slots": [{"kernel": "qgemv2_kernel<8, 1, 1, false>", "grid": 28, "block": 256, "regs": 58}]}
    assert pvc.diff(p, w8) != []
    p["launches"][0]["kernel"] = "void qgemv2_kernel<8, 1, 1, false>(int const*)"
    assert pvc.diff(p, w8) == []


def test_other_template_value_spellings_normalise():
    """Codex cc r2: an unsigned or enum cast is not cut at its '(' (a truncated name would switch the whole capture to
    base names), and an integer suffix is one spelling."""
    assert pvc.instantiation("void k<(unsigned int)4, (Mode)2>(int)") == "k<4, 2>"
    assert pvc.instantiation("void k<(Mode)1>(int)") != pvc.instantiation("void k<(Mode)2>(int)")
    assert pvc.instantiation("void k<4u, 8ul>(int const*)") == pvc.instantiation("void k<(unsigned int)4, (unsigned long)8>(const int *)")
    assert pvc.instantiation("void k<-1>(int)") == "k<-1>" and pvc.instantiation("void k<(int)-1>(int)") == "k<-1>"


def test_a_kernel_made_a_template_after_its_capture_compares_by_base_name():
    """N35 G596: the shared norm writer became a template on its element type (578385b3), so the plan names
    rope_kv_norm_kv1_kernel<__half> where a capture taken before records the plain kernel; a capture name with no
    template list matches the plan's base name, while two instantiations still compare in full."""
    p = {"launches": [{"kernel": "void rope_kv_norm_kv1_kernel<__half>(int const*)", "grid": [24, 1, 1],
                       "block": [256, 1, 1], "regs": 40}]}
    old = {"slots": [{"kernel": "rope_kv_norm_kv1_kernel", "grid": 24, "block": 256, "regs": 40}]}
    assert pvc.diff(p, old) == []
    old["slots"][0]["kernel"] = "rope_kv_kv1_kernel"
    assert pvc.diff(p, old) != []  # another kernel still differs
    f32 = {"slots": [{"kernel": "rope_kv_norm_kv1_kernel<float>", "grid": 24, "block": 256, "regs": 40}]}
    assert pvc.diff(p, f32) != []  # another instantiation still differs


def test_a_truncated_capture_slot_does_not_hide_another_slots_instantiation():
    """Codex s5p1 r2 #1: the base-name fallback is per slot; one truncated name ('legacy<') does not turn the
    full comparison off for a slot whose capture carries its instantiation."""
    p = {"launches": [{"kernel": f"void {k}(int)", "grid": [1, 1, 1], "block": [32, 1, 1], "regs": 16}
                      for k in ("legacy<int>", "typed<__half>")]}
    c = {"slots": [{"kernel": k, "grid": 1, "block": 32, "regs": 16} for k in ("legacy<", "typed<float>")]}
    assert pvc.diff(p, c) != []
    c["slots"][1]["kernel"] = "typed<__half>"
    assert pvc.diff(p, c) == []


def test_the_base_name_fallback_is_symmetric():
    """Codex s5p1 r3 #1: instantiations compare only when both names carry one; a plain plan name against a
    captured instantiation compares by base name, as the reverse does."""
    p = {"launches": [{"kernel": "void k(int)", "grid": [1, 1, 1], "block": [32, 1, 1], "regs": 16}]}
    assert pvc.diff(p, {"slots": [{"kernel": "k<float>", "grid": 1, "block": 32, "regs": 16}]}) == []
