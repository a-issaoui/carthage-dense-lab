from tools.screen_vector_ptq_stage_a import CONFIGS, select_calibration


def test_preregistered_grid_is_exactly_twelve_unique_cells():
    assert len(CONFIGS) == 12
    assert len(set(CONFIGS)) == 12


def test_selection_uses_only_rate_passing_calibration_error():
    rows = [
        {"name": "rate_fail", "bpw": 3.6, "calibration_weighted_sse": 0.1,
         "vector_dim": 4, "entries": 64, "scheme": "sym_g64"},
        {"name": "winner", "bpw": 3.4, "calibration_weighted_sse": 2.0,
         "vector_dim": 8, "entries": 256, "scheme": "sym_g128"},
        {"name": "loser", "bpw": 3.0, "calibration_weighted_sse": 3.0,
         "vector_dim": 4, "entries": 256, "scheme": "affine_g128"},
    ]
    assert select_calibration(rows)["name"] == "winner"
