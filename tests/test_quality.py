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
    assert delta["passes_available_gates"]
