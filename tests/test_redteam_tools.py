"""Regression tests for the 2026-10-26 red-team findings on the measurement, converter, calibration and quality tools
(groups 09-12). CPU only: no engine, GPU or model file is needed."""

from __future__ import annotations

import fcntl
import json
import math
import os
import struct
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUB = "import sys, types, runpy; sys.modules['carthage_qlinear'] = types.ModuleType('carthage_qlinear'); "


def run_stubbed(script: str, *argv: str) -> subprocess.CompletedProcess:
    """Run a tool whose imports pull in the compiled carthage_qlinear extension (absent in a fresh checkout)."""
    code = STUB + f"sys.argv = {[script, *argv]!r}; runpy.run_path({script!r}, run_name='__main__')"
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)


def write_cbin(path: Path, header: dict, blobs: dict[str, bytes]) -> Path:
    table, off = {}, 0
    for name, b in blobs.items():
        table[name] = {"offset": off, "nbytes": len(b), "dtype": "i32", "shape": [len(b) // 4]}
        off += -(-len(b) // 256) * 256
    raw = json.dumps({**header, "tensors": table}).encode()
    with path.open("wb") as f:
        f.write(b"CBIN0001" + struct.pack("<Q", len(raw)) + raw)
        f.write(b"\0" * (-f.tell() % 256))
        base = f.tell()
        for name, b in blobs.items():
            f.seek(base + table[name]["offset"])
            f.write(b)
        f.truncate(base + off)
    return path


# ---- 09: bench_stats / measuring_lock / chat / knob_inventory -------------------------------------------------------

def test_paired_summary_rejects_nonfinite_and_nonpositive():
    from tools.bench_stats import paired_summary
    for base, cand in (([1.0, 2.0], [1.0, math.nan]), ([0.0, 1.0], [1.0, 1.0]), ([1.0, -1.0], [1.0, 1.0])):
        with pytest.raises(ValueError):
            paired_summary(base, cand, higher_is_better=False)


def test_stale_lock_variable_does_not_count_as_held(monkeypatch, capsys):
    import tools.bench_stats as bs
    monkeypatch.setenv("CARTHAGE_GPU_LOCK_HELD", "1")  # not a live ancestor holder
    assert bs.warn_if_unlocked("t") is True
    assert "WARNING" in capsys.readouterr().err
    monkeypatch.setenv("CARTHAGE_GPU_LOCK_HELD", str(os.getpid()))  # this process holds it (measuring() in-process)
    assert bs.warn_if_unlocked("t") is False


def test_gpu_telemetry_bounded_and_never_raises(monkeypatch):
    import tools.bench_stats as bs

    def hang(*a, **kw):
        assert kw.get("timeout")
        raise subprocess.TimeoutExpired(a[0], kw["timeout"])
    monkeypatch.setattr(subprocess, "run", hang)
    assert "TimeoutExpired" in bs.gpu_telemetry()["error"]


def _fake_smi(monkeypatch, returncode, stdout):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr="driver gone")
    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_contamination_watch_probes_before_the_first_wait(monkeypatch, tmp_path, capsys):
    import tools.measuring_lock as ml
    monkeypatch.setattr(ml, "LOCKDIR", tmp_path)
    monkeypatch.setattr(ml._gpu_probe(), "_nvml", False)  # N5 G133: NVML off, so the probe's nvidia-smi fallback answers
    calls = _fake_smi(monkeypatch, 0, "1\n")  # pid 1 is never our descendant
    stop, seen = threading.Event(), set()
    stop.set()  # a run that ends before the first 2 s interval
    ml._watch_foreign("short run", stop, seen)
    assert len(calls) == 1 and seen == {1}
    assert "GPU CONTAMINATION" in capsys.readouterr().err


def test_occupied_lists_foreign_compute_processes_only(monkeypatch):
    """N5 G401: a top-level run refuses a GPU that a process outside the lock is on."""
    import tools.measuring_lock as ml
    monkeypatch.setattr(ml._gpu_probe(), "_nvml", False)
    _fake_smi(monkeypatch, 0, f"1\n{os.getpid()}\n")  # pid 1 is foreign; this process is the holder
    occ = ml.occupied(wait=0)
    assert [p for p, _ in occ] == [1] and occ[0][1]
    _fake_smi(monkeypatch, 0, f"{os.getpid()}\n")
    assert ml.occupied(wait=0) == []
    calls = _fake_smi(monkeypatch, 0, "1\n")
    monkeypatch.setattr(ml.time, "sleep", lambda s: None)
    assert ml.occupied(wait=0.05) and len(calls) >= 2  # polled: an exiting process of the previous step gets its time
    _fake_smi(monkeypatch, 9, "")  # no probe: the watch reports it, the run is not refused
    assert ml.occupied(wait=0) == []


def test_contamination_watch_reports_nvidia_smi_failure(monkeypatch, tmp_path, capsys):
    import tools.measuring_lock as ml
    monkeypatch.setattr(ml, "LOCKDIR", tmp_path)
    monkeypatch.setattr(ml._gpu_probe(), "_nvml", False)  # the fallback fails as the driver would
    _fake_smi(monkeypatch, 9, "")
    ml._watch_foreign("x", threading.Event(), set())  # returns (would loop forever if it read "no processes")
    assert "contamination watch disabled" in capsys.readouterr().err


def test_check_ignores_marker_of_reused_pid_when_flock_is_free(tmp_path):
    (tmp_path / "gpu.lock").touch()
    (tmp_path / str(os.getpid())).write_text("dead holder, pid reused")  # a LIVE pid that holds nothing
    env = {**os.environ, "CARTHAGE_LOCKDIR": str(tmp_path)}
    env.pop("CARTHAGE_GPU_LOCK_HELD", None)
    check = [sys.executable, str(ROOT / "tools/measuring_lock.py"), "check"]
    assert subprocess.run(check, env=env, capture_output=True).returncode == 0
    fd = os.open(tmp_path / "gpu.lock", os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)  # a real measurement: still refused, with the registered holder named
        proc = subprocess.run(check, env=env, capture_output=True, text=True)
        assert proc.returncode == 1 and "dead holder" in proc.stderr
    finally:
        os.close(fd)


def test_chat_holds_back_a_split_utf8_character():
    from tools.chat import stream_delta
    shown, out = "", []
    for text in ("Caf", "Caf�", "Café", "Café!"):  # the decoded text as each token arrives
        delta, shown = stream_delta(shown, text)
        out.append(delta)
    assert "".join(out) == "Café!" and "�" not in "".join(out)


def test_knob_scanner_sees_single_quoted_names():
    from tools.knob_inventory import PY_ENV
    found = {a or b for a, b in (m.groups() for m in PY_ENV.finditer(
        "os.getenv('CARTHAGE_A') os.environ.get(\"CARTHAGE_B\") os.environ['CARTHAGE_C']"))}
    assert found == {"CARTHAGE_A", "CARTHAGE_B", "CARTHAGE_C"}


# ---- 10: inspect_cbin / make_hb_cbin / gptq_dense -------------------------------------------------------------------

def _w5_cbin(path: Path, with_offsets: bool) -> Path:
    n, k = 4, 64
    blobs = {"x.qweight": b"\0" * (n * k // 2), "x.qhigh": b"\0" * (n * k // 8), "x.scales": b"\0" * (n * 2)}
    if with_offsets:
        blobs["x.offsets"] = b"\0" * (n * 2)
    return write_cbin(path, {"config": {}, "linears": {"x": {"bits": 5, "group": 64, "n": n, "k": k,
                                                              "has_offsets": False, "has_bias": False}}}, blobs)


def test_inspect_requires_w5_offsets_and_hashes_the_inspected_file(tmp_path):
    from tools.inspect_cbin import inspect
    import hashlib
    bad = inspect(_w5_cbin(tmp_path / "bad.cbin", False))
    assert "x: missing x.offsets" in bad["errors"]
    good_path = _w5_cbin(tmp_path / "good.cbin", True)
    good = inspect(good_path)
    assert good["errors"] == [] and good["sha256"] == hashlib.sha256(good_path.read_bytes()).hexdigest()


def test_inspect_refuses_to_write_its_report_over_an_input(tmp_path):
    model = _w5_cbin(tmp_path / "m.cbin", True)
    before = model.read_bytes()
    proc = subprocess.run([sys.executable, str(ROOT / "tools/inspect_cbin.py"), str(model), "--out",
                           str(tmp_path / "." / "m.cbin")], capture_output=True, text=True)
    assert proc.returncode == 2 and model.read_bytes() == before


def test_make_hb_rejects_codes_of_another_shape_from_a_metadata_free_file(tmp_path):
    import torch
    from safetensors.torch import save_file
    n, k = 64, 64
    lin = {"bits": 4, "group": 64, "n": n, "k": k, "has_offsets": True, "has_bias": False}
    base = write_cbin(tmp_path / "base.cbin", {"config": {"layers": 1, "hadamard": True},
                                               "linears": {"layers.0.q": lin}},
                      {"layers.0.q.qweight": b"\0" * (n * k // 2), "layers.0.q.scales": b"\0" * (n * 2),
                       "layers.0.q.offsets": b"\0" * (n * 2)})
    key = "model.layers.0.self_attn.q_proj"
    save_file({f"{key}.qcodes": torch.zeros(128, n, dtype=torch.uint8),  # K = 128: another model's projection
               f"{key}.scales": torch.ones(2, n, dtype=torch.float16),
               f"{key}.offsets": torch.zeros(2, n, dtype=torch.float16)}, str(tmp_path / "g.safetensors"))
    proc = run_stubbed("tools/make_hb_cbin.py", str(base), str(tmp_path / "o.cbin"),
                       "--recipe", '{"0.q": "a"}', "--files", f"a={tmp_path / 'g.safetensors'}")
    assert proc.returncode == 1 and "do not match the base linear" in proc.stderr
    assert not (tmp_path / "o.cbin").exists()


@pytest.mark.parametrize("argv", [["--stream", "--sequential"], ["--sequential"]])
def test_gptq_dense_rejects_sequential_modes_that_are_not_sequential(argv):
    proc = run_stubbed("scripts/gptq_dense.py", "Qwen/Qwen3-0.6B", *argv)
    assert proc.returncode == 2 and "--sequential" in proc.stderr


# ---- 11: calibrators ------------------------------------------------------------------------------------------------

def _import_tool(name: str):
    sys.modules.setdefault("carthage_qlinear", types.ModuleType("carthage_qlinear"))
    for p in (str(ROOT / "tools"), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return __import__(name)


def test_mlp_and_vproj_calibrators_reject_dumps_of_another_model(tmp_path):
    mlp = _import_tool("calibrate_gptq_w4_mlp")
    vproj = _import_tool("calibrate_gptq_w4_vproj")
    (tmp_path / "m.json").write_text(json.dumps({"schema": "carthage.mlp_a8_dump.v1", "model_sha256": "a", "files": []}))
    assert mlp.checked_manifest(tmp_path / "m.json", "a")["model_sha256"] == "a"
    with pytest.raises(RuntimeError, match="different model"):
        mlp.checked_manifest(tmp_path / "m.json", "b")
    (tmp_path / "meta.json").write_text(json.dumps({"model_sha256": "a", "rows": 16, "dumps": []}))
    assert vproj.checked_manifest(tmp_path, "a")["rows"] == 16
    with pytest.raises(RuntimeError, match="different model"):
        vproj.checked_manifest(tmp_path, "b")


@pytest.mark.parametrize("value", ["0", "-1"])
def test_head_calibrator_rejects_nonpositive_chunk_rows(value, tmp_path):
    proc = run_stubbed("tools/calibrate_gptq_w4_head.py", "b.cbin", "d", str(tmp_path / "o.safetensors"),
                       "--chunk-rows", value)
    assert proc.returncode == 1 and "--chunk-rows" in proc.stderr and not (tmp_path / "o.safetensors").exists()


def test_mlp_calibrator_rejects_duplicate_layers():
    proc = run_stubbed("tools/calibrate_gptq_w4_mlp.py", "b.cbin", "m.json", "o.safetensors", "--layers", "14,14")
    assert proc.returncode == 1 and "bad layers/projections" in proc.stderr


def test_mlp_dump_capture_rejects_negative_limit():
    proc = subprocess.run([sys.executable, str(ROOT / "tools/make_mlp_quant_dumps.py"), "m.cbin", "s.json", "out",
                           "--limit", "-1"], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 1 and "--limit" in proc.stderr


# ---- 12: quality / longctx / speculation / eval items ---------------------------------------------------------------

def test_model_family_reads_the_header_not_the_name(tmp_path):
    from tools import quality
    q3 = write_cbin(tmp_path / "phase-d-model.cbin", {"config": {"model_type": "qwen3"}, "linears": {}}, {})
    assert quality.model_family(q3) == "qwen3"  # the name says nothing (was: silently "qwen2")
    llama = write_cbin(tmp_path / "qwen3-renamed.cbin", {"config": {"model_type": "llama"}, "linears": {}}, {})
    with pytest.raises(ValueError, match="unsupported model family"):
        quality.model_family(llama)
    with pytest.raises(ValueError):
        quality.model_family("model.cbin")  # absent file whose name names no family


def test_quality_delta_refuses_runs_on_different_items(tmp_path, monkeypatch):
    from tools import quality
    monkeypatch.setattr(quality, "OUT", tmp_path)
    meta = [["lm", 0, 0, 0], ["lm", 1, 0, 0]]
    (tmp_path / "items_qwen2_B.meta.json").write_text(json.dumps(meta))
    for tag, digest in (("ref", "aaa"), ("cand", "bbb")):
        (tmp_path / f"{tag}_B.scores.txt").write_text("-1.0 1 0\n-2.0 1 0\n")
        (tmp_path / f"{tag}_B.run.json").write_text(json.dumps({"cbin": "qwen2.5-3b.cbin", "items_sha256": digest}))
    with pytest.raises(ValueError, match="different item files"):
        quality.paired_delta("ref", "cand", "B", samples=10)
    (tmp_path / "cand_B.run.json").write_text(json.dumps({"cbin": "qwen2.5-3b.cbin", "items_sha256": "aaa",
                                                          "meta_sha256": "stale"}))
    with pytest.raises(ValueError, match="item metadata changed"):
        quality.metrics("cand", "B")


def test_longctx_delta_refuses_different_windows(tmp_path, monkeypatch):
    import tools.longctx_gate as gate
    monkeypatch.setattr(gate, "OUT", tmp_path)
    for tag, digest in (("ref", "aaa"), ("cand", "bbb")):
        corpora = {"wt2": {"nll": [[1.0]] * 4, "argmax": [[0]] * 4, "items_sha256": digest}}
        (tmp_path / f"{tag}.json").write_text(json.dumps({"tag": tag, "corpora": corpora}))
    with pytest.raises(ValueError, match="different windows"):
        gate.delta("ref", "cand", samples=10)


def test_longctx_items_rejects_zero_windows(tmp_path, monkeypatch):
    import tools.longctx_gate as gate
    monkeypatch.setattr(gate, "OUT", tmp_path)  # never the tracked reports/ items, even on a regression
    monkeypatch.setattr(sys, "argv", ["longctx_gate.py", "items", "--max-windows", "0"])
    with pytest.raises(SystemExit) as e:
        gate.main()
    assert e.value.code == 2 and not list(tmp_path.iterdir())


def test_speculation_alpha_is_zero_when_one_token_per_pass_suffices():
    from tools.speculation_gate import alpha_for_tokens, gates
    assert alpha_for_tokens(0.1, 3) == 0.0 and alpha_for_tokens(1.0, 3) == 0.0
    out = gates({4: 1.0}, target_tok_s=100.0, target_step_ms=1.0, draft_fraction=0.0)
    assert out[0]["modes"]["zero"]["constant_conditional_alpha"] == 0.0


def test_make_eval_items_refuses_to_overwrite_its_corpus(tmp_path):
    import transformers  # noqa: F401 - required (ROADMAP rule 8: fail, not skip)
    text = tmp_path / "corpus.txt"
    text.write_text("corpus\n")
    proc = subprocess.run([sys.executable, str(ROOT / "tools/make_eval_items.py"), "--text", str(text),
                           "--out", str(text)], capture_output=True, text=True)
    assert proc.returncode == 2 and text.read_text() == "corpus\n"


def test_optional_capture_survives_a_missing_command():
    from tools.bench_models import optional_capture
    out = optional_capture(["/nonexistent/nvidia-smi"])
    assert out["returncode"] is None and "FileNotFoundError" in out["output"]


# ---- round 2: hard links, unbounded headers, mid-run item changes, one-sided hashes, staged writes ------------------

def test_inspect_refuses_a_hard_link_to_an_input(tmp_path):
    model = _w5_cbin(tmp_path / "m.cbin", True)
    before = model.read_bytes()
    os.link(model, tmp_path / "alias.json")  # resolve() differs, the inode is the model's
    proc = subprocess.run([sys.executable, str(ROOT / "tools/inspect_cbin.py"), str(model), "--out",
                           str(tmp_path / "alias.json")], capture_output=True, text=True)
    assert proc.returncode == 2 and model.read_bytes() == before


def test_make_eval_items_refuses_a_hard_link_to_its_corpus(tmp_path):
    import transformers  # noqa: F401 - required (ROADMAP rule 8: fail, not skip)
    text = tmp_path / "corpus.txt"
    text.write_text("corpus\n")
    os.link(text, tmp_path / "items.txt")
    proc = subprocess.run([sys.executable, str(ROOT / "tools/make_eval_items.py"), "--text", str(text),
                           "--out", str(tmp_path / "items.txt")], capture_output=True, text=True)
    assert proc.returncode == 2 and text.read_text() == "corpus\n"


def test_model_family_rejects_an_unbounded_header_length(tmp_path):
    from tools import quality
    bad = tmp_path / "qwen3.cbin"
    bad.write_bytes(b"CBIN0001" + struct.pack("<Q", 2 ** 64 - 1) + b"{}")
    with pytest.raises(ValueError, match="extends beyond the file"):
        quality.model_family(bad)


def test_quality_run_rejects_items_changed_while_llscore_ran(tmp_path, monkeypatch):
    from tools import quality
    monkeypatch.setattr(quality, "OUT", tmp_path)
    monkeypatch.setattr(quality, "ROOT", tmp_path)
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "carthage-native").write_text("")
    cbin = write_cbin(tmp_path / "m.cbin", {"config": {"model_type": "qwen3"}, "linears": {}}, {})
    items = tmp_path / "items_qwen3_A.txt"
    items.write_text("1 | 2\n")
    (tmp_path / "items_qwen3_A.meta.json").write_text(json.dumps([["lm", 0, 0, 0]]))

    def llscore(*a, **kw):  # the items are rebuilt while the scorer reads them
        items.write_text("3 | 4\n")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(quality.subprocess, "run", llscore)
    with pytest.raises(RuntimeError, match="changed while llscore ran"):
        quality.run("t", cbin, "A")
    assert not (tmp_path / "t_A.run.json").exists()


def test_quality_delta_refuses_a_hash_on_one_side_only(tmp_path, monkeypatch):
    from tools import quality
    monkeypatch.setattr(quality, "OUT", tmp_path)
    (tmp_path / "items_qwen2_B.meta.json").write_text(json.dumps([["lm", 0, 0, 0], ["lm", 1, 0, 0]]))
    for tag in ("ref", "cand"):
        (tmp_path / f"{tag}_B.scores.txt").write_text("-1.0 1 0\n-2.0 1 0\n")
        (tmp_path / f"{tag}_B.run.json").write_text(json.dumps({"cbin": "qwen2.5-3b.cbin"}))
    quality.paired_delta("ref", "cand", "B", samples=10)  # neither side hashed (the retained reports/ runs): paired
    (tmp_path / "cand_B.run.json").write_text(json.dumps({"cbin": "qwen2.5-3b.cbin", "items_sha256": "aaa"}))
    with pytest.raises(ValueError, match="ref_B has no items_sha256.*quality.py run ref"):
        quality.paired_delta("ref", "cand", "B", samples=10)


def test_longctx_items_writes_nothing_when_a_later_corpus_fails(tmp_path, monkeypatch):
    import tools.longctx_gate as gate
    tok = lambda text, add_special_tokens: {"input_ids": list(range(len(text)))}  # noqa: E731
    fake = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **kw: tok))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    (tmp_path / "long.raw").write_text("x" * 64)
    (tmp_path / "short.raw").write_text("x" * 4)
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "TOKENIZER", tmp_path / "tok")
    monkeypatch.setattr(gate, "CORPORA", {"wt2": tmp_path / "long.raw", "src": tmp_path / "short.raw"})
    monkeypatch.setattr(gate, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit, match="src"):
        gate.items(16, 8, 4)
    assert not (tmp_path / "out").exists()


def test_bench_prefill_creates_the_output_dir_before_the_warmup(tmp_path, monkeypatch):
    import tools.bench_prefill as bp
    out = tmp_path / "new" / "ab.json"

    class Ran(Exception):
        pass

    def warmup(*a, **kw):
        assert out.parent.is_dir()
        raise Ran
    for name, value in (("ensure_locked", lambda tool: False), ("sha256", lambda path: "0"),
                        ("gpu_telemetry", lambda: {}), ("launch_env", lambda model, base, variant: dict(variant))):
        monkeypatch.setattr(bp, name, value)
    monkeypatch.setattr(bp.subprocess, "run", warmup)
    monkeypatch.setattr(sys, "argv", ["bench_prefill.py", str(tmp_path / "m.cbin"), "--variant", "a:",
                                      "--variant", "b:", "--out", str(out)])
    with pytest.raises(Ran):
        bp.main()


def test_bench_prefill_checkpoint_never_truncates_the_previous_one(tmp_path):
    from tools.bench_prefill import write_json
    out = tmp_path / "ab.json"
    write_json(out, {"records": [1]})
    with pytest.raises(TypeError):
        write_json(out, {"records": [object()]})  # fails mid-serialisation
    assert json.loads(out.read_text()) == {"records": [1]} and [p.name for p in tmp_path.iterdir()] == ["ab.json"]


def test_chat_flushes_a_held_back_suffix_when_generation_ends():
    from tools.chat import stream_delta
    shown, out = "", []
    for text in ("ok", "ok�"):  # generation stops on a token that leaves an incomplete sequence
        delta, shown = stream_delta(shown, text)
        out.append(delta)
    out.append(stream_delta(shown, "ok�", final=True)[0])
    assert "".join(out) == "ok�"  # what is displayed is what the conversation stores
