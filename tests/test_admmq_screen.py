from research.admmq.screen_l14_down import sampled_rows


def test_sampled_rows_are_deterministic_unique_and_cover_range():
    rows = sampled_rows(1024, 64)
    assert rows.shape == (64,)
    assert rows.unique().numel() == 64
    assert rows.tolist() == sampled_rows(1024, 64).tolist()
    assert int(rows[0]) < 16
    assert int(rows[-1]) >= 1008

