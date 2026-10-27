"""ROADMAP V2, staggered joins: users that join a running batch (prompt prefilled between two decode steps, as a server
admits them) and a user that leaves early get exactly the tokens and fp32 logits each would get alone, under every KV
cache format (`carthage-native detjoin`). GPU: run under the measuring lock."""
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
MODEL = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"


@pytest.mark.parametrize("cache", [None, "CARTHAGE_KV8V", "CARTHAGE_KV8"])
def test_staggered_joins_match_each_user_alone(tmp_path, cache):
    assert EXE.is_file() and MODEL.is_file(), "native build or production model missing (ROADMAP rule 8: fail, not skip)"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    env.update(CARTHAGE_PAIR_SILUFUSE="1", CARTHAGE_O_RESFUSE="1", CARTHAGE_D_RESFUSE="1", CARTHAGE_HEAD_ARGMAX="1",
               CARTHAGE_TRW1="1", CARTHAGE_MAX_LEN="2304", **({cache: "1"} if cache else {}))
    r = subprocess.run([str(EXE), "detjoin", str(MODEL), str(tmp_path / "join.txt"), "128"], capture_output=True,
                       text=True, env=env, timeout=900)
    assert r.returncode == 0, r.stderr[-800:]
    axes = {a["axis"]: a for a in map(json.loads, (l for l in r.stdout.splitlines() if l.startswith('{"axis"')))}
    assert set(axes) == {"8_staggered_joins_greedy_tokens", "8_staggered_joins_logits"}
    assert all(a["identical"] for a in axes.values()), axes
    users = (tmp_path / "join.txt").read_text().splitlines()
    assert [len(u.split()) for u in users] == [128, 40, 128, 128] * 2  # user 1 leaves after 40 tokens


# ---- tools/determinism_matrix.py report(): classification on synthetic outputs (GPU-free) -------------------------

import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import determinism_matrix as dm  # noqa: E402


def fake_outputs(out, axis_override=None, file_override=None):
    """Every run of every cache with identical outputs; overrides: {(cache, tag): {axis: fields}} / {(cache, tag, ext): bytes}."""
    for cache in dm.CACHES:
        for v in dm.VARIANTS:
            for tag in (v, v + "_again"):
                p = lambda ext: out / f"{cache}.{tag}.{ext}"  # noqa: E731, B023
                for ext, data in (("bin", b"\0" * 16), ("gen.txt", b"1 2\n"), ("join.txt", b"3 4\n")):
                    p(ext).write_bytes((file_override or {}).get((cache, tag, ext), data))
                for name, want in (("detcheck.txt", dm.DETCHECK_AXES), ("detjoin.txt", dm.JOIN_AXES)):
                    lines = []
                    for ax in sorted(want):
                        a = {"axis": ax, "identical": ax not in dm.CONFIG_AXES, "variant_fnv64": "ab"}
                        a.update((axis_override or {}).get((cache, tag), {}).get(ax, {}))
                        lines.append(json.dumps(a))
                    p(name).write_text("\n".join(lines) + "\n")


def classes(out):
    return {(c, r): k for c, rows in json.loads((out / "matrix.json").read_text()).items() for r, k in rows}


def test_report_all_identical_is_class_a_and_chunk_b(tmp_path):
    fake_outputs(tmp_path)
    assert dm.report(tmp_path) == 0
    cl = classes(tmp_path)
    assert cl[("kv8", "in-process: 5a_prefill_chunk16_vs_chunk512")] == "B"
    assert {k for (c, r), k in cl.items() if "5a_" not in r} == {"A"}


def test_report_a_variant_run_with_differing_join_logits_is_d(tmp_path):
    fake_outputs(tmp_path, axis_override={("kv8v", "maxlen"): {"8_staggered_joins_logits": {"identical": False}}})
    assert dm.report(tmp_path) == 1
    assert classes(tmp_path)[("kv8v", "in-process: 8_staggered_joins_logits")] == "D"


def test_report_chunk_axis_that_does_not_reproduce_is_d(tmp_path):
    fake_outputs(tmp_path, axis_override={("fp16", "ref_again"): {"5a_prefill_chunk16_vs_chunk512": {"variant_fnv64": "cd"}}})
    assert dm.report(tmp_path) == 1


def test_report_variant_classes(tmp_path):
    fake_outputs(tmp_path, file_override={("fp16", "threads1", "bin"): b"\1" * 16, ("fp16", "threads1_again", "bin"): b"\1" * 16,
                                          ("kv8", "unbound_again", "gen.txt"): b"9 9\n"})
    assert dm.report(tmp_path) == 1
    cl = classes(tmp_path)
    assert cl[("fp16", dm.LABELS["threads1"])] == "B" and cl[("kv8", dm.LABELS["unbound"])] == "D"


def test_report_refuses_missing_axes_or_files(tmp_path):
    fake_outputs(tmp_path)
    (tmp_path / "kv8.ref.detjoin.txt").write_text('{"axis": "8_staggered_joins_greedy_tokens", "identical": true}\n')
    with pytest.raises(SystemExit, match="axes"):
        dm.report(tmp_path)
    fake_outputs(tmp_path)
    (tmp_path / "kv8v.unbound.bin").unlink()
    with pytest.raises(SystemExit, match="missing"):
        dm.report(tmp_path)


def test_report_join_digest_that_differs_across_processes_is_d(tmp_path):
    fake_outputs(tmp_path, axis_override={("fp16", "threads1"): {"8_staggered_joins_logits": {"variant_fnv64": "ff"}}})
    assert dm.report(tmp_path) == 1
    assert classes(tmp_path)[("fp16", "in-process: 8_staggered_joins_logits")] == "D"
