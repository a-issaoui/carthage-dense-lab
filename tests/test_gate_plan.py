"""tools/gate_plan.py (N5 E24): gates scaled to the change. Cases from this branch's history: queue 16's commit
(tools, tests and a native test only: no release gate, no quality runs) and A14's (engine: refused without a tier;
byte_identical gives the release gate and DT1's tests, never GSM8K). CPU only."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gate_plan  # noqa: E402

Q16 = ("5994484", "aed756a")  # the cost-model fixes, the bench's part list, queue 16's script and predictions
A14 = ("aed756a", "196c150")  # the DT1 group split (kernels/, native/)


def names(gates):
    return " ".join(g for g, _ in gates)


def test_docs_only_needs_nothing_on_the_gpu():
    g = names(gate_plan.plan(["docs/ROADMAP.md", "research/n5/results/q16/queue.out", "research/n5/FIXES.md"]))
    assert "release gate" not in g and "GSM8K" not in g and "full suite" not in g
    assert "test_fixes_register" in g


def test_a_tools_change_runs_the_tests_that_name_it():
    g = names(gate_plan.plan(gate_plan.changed(*Q16)))
    assert "tests/test_cost_model.py" in g and "release gate" not in g and "GSM8K" not in g


def test_an_engine_change_needs_a_declared_tier():
    with pytest.raises(ValueError, match="--tier"):
        gate_plan.plan(gate_plan.changed(*A14))


def test_byte_identical_engine_change_is_the_release_gate_and_its_area():
    g = gate_plan.plan(gate_plan.changed(*A14), "byte_identical", lines=gate_plan.changed_lines(*A14), head=A14[1])
    s = names(g)
    assert "release gate r1" in s and "native/test_dt1_ref.cu" in s and "test_dispatch_table" in s
    assert "GSM8K" not in s and "long_nll" not in s and "full suite" not in s
    why = " ".join(w for _, w in g)
    assert "attn.fp16.dt1" in why and "attn.kv8.dt1" in why  # the touched dispatch entries are named ...
    assert "rope.trw1" not in why  # ... and only those: engine_forward.cu changing does not touch every entry


def test_tiers_and_merge_add_their_gates():
    files = gate_plan.changed(*A14)
    r = names(gate_plan.plan(files, "reassociation"))
    assert "GSM8K" in r and "long_nll" in r and "speed cells" in r and "needle" not in r
    p = names(gate_plan.plan(files, "precision"))
    assert "needle" in p and "LM NLL A / B" in p  # Codex gate_plan #11
    m = names(gate_plan.plan(files, "byte_identical", merge=True))
    assert "full suite" in m and "EC1" in m  # E32: any library source rebuilds what EC1 validated
    assert "EC1" in names(gate_plan.plan(["native/server_main.cpp"], "byte_identical", merge=True))
    assert "EC1" in names(gate_plan.plan(["native/engine_load.cu"], "byte_identical", merge=True))  # B6's change
    assert "EC1" not in names(gate_plan.plan(["tools/pred_check.py"], merge=True))  # no rebuild


def test_the_cli_refuses_an_untiered_engine_change(capsys):
    assert gate_plan.main(list(A14)) == 2
    assert "--tier" in capsys.readouterr().err


def test_classes_fail_safe():
    """Codex gate_plan #4 / #5 / #6: engine-loading Python is engine, verdict tools are gates, code under results/ is code."""
    c = gate_plan.classify(["runtime/native_bpts.py", "serving/app.py", "tools/release_gate.py",
                            "research/n5/results/run_queue.py", "research/n5/results/q16/queue.out", "native/test_x.cu"])
    assert c["engine"] == ["runtime/native_bpts.py", "serving/app.py"] and c["gate"] == ["tools/release_gate.py"]
    assert set(c["tools"]) == {"research/n5/results/run_queue.py", "native/test_x.cu"}
    assert c["docs"] == ["research/n5/results/q16/queue.out"]
    g = names(gate_plan.plan(["tools/release_gate.py"]))
    assert "re-run tools/release_gate.py on the last validated build" in g


def test_deleted_files_keep_their_removed_lines():
    """Codex gate_plan #3: a deletion's lines are filed under its old path."""
    diff = ("diff --git a/native/x.cu b/native/x.cu\ndeleted file mode 100644\n--- a/native/x.cu\n+++ /dev/null\n"
            "@@ -1,1 +0,0 @@\n-bool launch_decode_attention_dt1_quant(\n")
    assert gate_plan.parse_diff(diff) == {"native/x.cu": ["bool launch_decode_attention_dt1_quant("]}


def test_anchor_overlap_is_a_shared_run():
    """Codex gate_plan #8: neither contains the other, but 16 characters are shared."""
    assert gate_plan._overlap("abcdefghijklmnopQRST", "xxxxabcdefghijklmnop")
    assert not gate_plan._overlap("long_rows_", "long_rows_ ? 0 : dt1_gb_short_")  # under 16: never a match


def test_a_binary_engine_diff_fails_closed():
    """Codex gate_plan #7: an anchor file changed with no readable lines touches every entry anchored there."""
    es = gate_plan.dispatch_entries(["kernels/carthage_decode_tiled.cu"], {}, A14[1])
    assert {"attn.fp16.dt1", "attn.kv8.dt1"} <= {e["id"] for e in es}


def test_the_release_gate_is_the_newest_frozen_release_at_that_commit():
    """N5 E35: r1 before r2 was frozen, r2 after (c0765d3 merged queue 22 with r1 and r2 committed)."""
    assert gate_plan.newest_release(A14[1]) == "r1"
    assert gate_plan.newest_release("c0765d3") == "r2"


def test_the_release_gate_only_for_files_its_binaries_build():
    """N5 E59: queue 37's diff (server_main.cpp, a serving/app.py docstring) asked for the sanitizer gate on binaries
    neither file reaches; the Makefile's prerequisites decide, and an unlisted native/ file still fails closed."""
    deps = gate_plan.make_prerequisites()
    assert "native/server_main.cpp" in deps["build/carthage-server"]
    assert not gate_plan.needs_release_gate("native/server_main.cpp", deps)
    assert not gate_plan.needs_release_gate("serving/app.py", deps)
    for f in ("native/capi_dense.cpp", "kernels/carthage_qlinear.cu", "native/engine_internal.h",
              "runtime/native_dense.py", "Makefile", "native/not_in_any_rule.h"):
        assert gate_plan.needs_release_gate(f, deps), f
    assert gate_plan.needs_release_gate("kernels/cpu_moe.cpp", deps)  # Codex E59 #1: via build/cpu_moe_pic.o
    g = names(gate_plan.plan(["native/server_main.cpp", "serving/app.py"], "byte_identical"))
    assert "release gate" not in g and "test_dispatch_table" in g
    assert "release gate" in names(gate_plan.plan(["native/server_main.cpp", "native/ops.cu"], "byte_identical"))


def test_make_database_parsing_fails_closed(monkeypatch):
    """Codex E59 #1-#5 on synthetic databases: closure through objects, assignment records, any target, make errors."""
    db = ("build/carthage-native: a.cu\nbuild/libcarthage_dense.so: build/d.o\nbuild/d.o: native/d.cpp\n"
          "build/carthage-server: UNUSED := native/hidden.h\nbuild/x: private V := native/hidden2.h\n"
          "carthage-server: native/only_server.cpp\nMAKEFILE_LIST := -\n")

    def fake_run(argv, **kw):
        assert argv[-2:] == list(gate_plan.GATED_BINS) and "MAKEFILES" not in kw["env"]  # Codex E59 round 2 #2 / #4
        return subprocess.CompletedProcess(argv, fake_run.rc, fake_run.db, "boom")
    fake_run.db = db
    fake_run.rc = 1
    monkeypatch.setattr(gate_plan.subprocess, "run", fake_run)
    monkeypatch.setenv("MAKEFILES", "/elsewhere/deps.mk")
    monkeypatch.setattr(gate_plan, "git", lambda *a: "all:\n")
    deps = gate_plan.make_prerequisites()
    assert gate_plan.needs_release_gate("native/d.cpp", deps)
    assert gate_plan.needs_release_gate("native/hidden.h", deps)  # an assignment is not a prerequisite
    assert gate_plan.needs_release_gate("native/hidden2.h", deps)  # nor a modified one (round 2 #3)
    assert not gate_plan.needs_release_gate("native/only_server.cpp", deps)
    fake_run.db = db.replace("MAKEFILE_LIST := -", "MAKEFILE_LIST := - deps.mk")  # $(eval include ...) (#5)
    with pytest.raises(RuntimeError, match="other makefiles"):
        gate_plan.make_prerequisites()
    fake_run.db, fake_run.rc = db, 2
    with pytest.raises(RuntimeError, match="exit 2"):
        gate_plan.make_prerequisites()
    monkeypatch.setattr(gate_plan, "git", lambda *a: "include deps.mk\n")
    with pytest.raises(RuntimeError, match="includes"):
        gate_plan.make_prerequisites()
