from pathlib import Path

from tools.profile_decode import ROOT, report_model_path


def test_report_model_path_supports_internal_and_external_artifacts() -> None:
    assert report_model_path(ROOT / "models" / "test.cbin") == "models/test.cbin"
    assert report_model_path(Path("/models/gpu/cbin/test.cbin")) == "/models/gpu/cbin/test.cbin"
