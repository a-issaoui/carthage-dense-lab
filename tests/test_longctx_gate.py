import json

import pytest

import tools.longctx_gate as gate


def _write(tmp, tag, nll, argmax):
    corpora = {"wt2": {"nll": nll, "argmax": argmax}}
    (tmp / f"{tag}.json").write_text(json.dumps({"tag": tag, "corpora": corpora}))


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "OUT", tmp_path)
    return tmp_path


def test_delta_passes_small_shift_and_reports_agreement(out):
    ref = [[1.0 + 0.01 * i, 2.0] for i in range(40)]
    _write(out, "ref", ref, [[1, 2]] * 40)
    _write(out, "cand", [[a + 0.01, b + 0.01] for a, b in ref], [[1, 3]] * 40)
    res = gate.delta("ref", "cand", samples=500)
    c = res["corpora"]["wt2"]
    assert c["d_nll"] == pytest.approx(0.01)
    assert c["d_nll_ci95"][1] == pytest.approx(0.01)  # constant shift: degenerate CI
    assert c["greedy_agreement"] == pytest.approx(0.5)
    assert res["passes"] and c["passes"]
    assert (out / "delta_cand_vs_ref.json").is_file()


def test_delta_fails_when_upper_bound_exceeds_threshold(out):
    ref = [[2.0]] * 30
    _write(out, "ref", ref, [[0]] * 30)
    _write(out, "cand", [[2.0 + gate.D_NLL_MAX + 0.01]] * 30, [[0]] * 30)
    res = gate.delta("ref", "cand", samples=200)
    assert not res["passes"] and not res["corpora"]["wt2"]["passes"]
