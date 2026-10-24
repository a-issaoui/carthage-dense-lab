from pathlib import Path

from tools.bench_models import ROOT, interleaved_order, report_model_path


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
