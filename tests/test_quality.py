import json
from pathlib import Path

import numpy as np

from tools import quality


def test_model_family() -> None:
    assert quality.model_family("qwen3-0.6b.cbin") == "qwen3"
    assert quality.model_family("qwen2.5-3b.cbin") == "qwen2"


def test_metrics_and_paired_delta_use_retained_rows(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(quality, "OUT", tmp_path)
    metadata = [["lm", 0, 0, 0], ["lm", 1, 0, 0]]
    (tmp_path / "items_qwen2_B.meta.json").write_text(json.dumps(metadata))
    for tag, values in (("ref", (-10.0, -20.0)), ("cand", (-11.0, -20.0))):
        (tmp_path / f"{tag}_B.run.json").write_text(json.dumps({"cbin": "qwen2.5-3b.cbin"}))
        (tmp_path / f"{tag}_B.scores.txt").write_text(
            "\n".join(f"{value} 10 0" for value in values) + "\n")
    assert quality.metrics("ref", "B")["lm_nll"] == 1.5
    delta = quality.paired_delta("ref", "cand", "B", samples=32, seed=7)
    assert np.isclose(delta["d_lm_nll"], 0.05)
    # the point estimate sits exactly on the 0.05 limit, but with two windows the bootstrap upper bound (0.1) does not:
    # the gate must use the bound
    assert delta["passes_point_estimate"]
    assert not delta["passes_available_gates"]


def test_metrics_accepts_digest_column(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(quality, "OUT", tmp_path)
    (tmp_path / "items_qwen2_B.meta.json").write_text(json.dumps([["lm", 0, 0, 0]]))
    (tmp_path / "d_B.run.json").write_text(json.dumps({"cbin": "qwen2.5-3b.cbin"}))
    (tmp_path / "d_B.scores.txt").write_text("-10.0 10 0 0123456789abcdef\n")
    assert quality.metrics("d", "B")["lm_nll"] == 1.0
