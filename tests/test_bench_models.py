from pathlib import Path

import pytest

from tools.bench_models import ROOT, interleaved_order, parse_variant, report_model_path


def test_interleaved_order_contains_every_cell_once_per_round():
    models = ["m1", "m2"]
    variants = [("base", {}), ("candidate", {"CARTHAGE_X": "1"})]
    order = interleaved_order(models, variants, runs=7, seed=20261019)
    expected = {(model, variant[0]) for model in models for variant in variants}
    width = len(expected)
    assert len(order) == 7 * width
    for start in range(0, len(order), width):
        assert {(model, variant[0]) for model, variant in order[start:start + width]} == expected
    assert order == interleaved_order(models, variants, runs=7, seed=20261019)


def test_report_model_path_accepts_repository_and_external_artifacts():
    assert report_model_path(ROOT / "models" / "inside.cbin") == "models/inside.cbin"
    external = Path("/models/gpu/cbin/outside.cbin")
    assert report_model_path(external) == str(external)


def test_a_variant_may_name_another_build():
    """N5 D18b: EXE=path pairs two builds; only CARTHAGE_* keys and one EXE are accepted."""
    assert parse_variant("prev:CARTHAGE_DT1F=0") == ("prev", {"CARTHAGE_DT1F": "0"}, None)
    name, env, exe = parse_variant("parent:EXE=build/x,CARTHAGE_DT1F=")
    assert (name, env) == ("parent", {"CARTHAGE_DT1F": ""}) and exe is not None and exe.is_absolute()
    for bad in ("x", "x:", "x:PATH=/bin", "x:EXE=", "x:EXE=a,EXE=b", "x:CARTHAGE_A"):
        with pytest.raises(ValueError):
            parse_variant(bad)


def test_a_model_replaced_during_the_run_is_reported(tmp_path):
    """Codex E40 r2 #1: the hash recorded before the runs is checked again after them."""
    from tools.bench_models import changed_models
    from tools.bench_stats import file_sha256
    a, b = tmp_path / "a.cbin", tmp_path / "b.cbin"
    a.write_bytes(b"model a"); b.write_bytes(b"model b")
    rows = [{"path": "a.cbin", "sha256": file_sha256(a)}, {"path": "b.cbin", "sha256": file_sha256(b)}]
    assert changed_models([a, b], rows) == []
    b.write_bytes(b"model b, replaced")
    assert changed_models([a, b], rows) == ["b.cbin"]
