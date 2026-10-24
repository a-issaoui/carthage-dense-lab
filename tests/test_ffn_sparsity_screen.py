import torch

from research.sparsity.screen_ffn_blocks import oracle_keep_mask, sampled_abs_quantiles


def test_oracle_keep_mask_skips_lowest_energy_groups_per_row():
    activation = torch.zeros(2, 256)
    activation[0, :64] = 1
    activation[0, 64:128] = 2
    activation[0, 128:192] = 3
    activation[0, 192:] = 4
    activation[1] = activation[0].flip(0)
    keep = oracle_keep_mask(activation, 0.5)
    assert keep.tolist() == [[False, False, True, True], [True, True, False, False]]


def test_oracle_keep_mask_zero_fraction_keeps_everything():
    keep = oracle_keep_mask(torch.randn(3, 128), 0.0)
    assert bool(keep.all())


def test_sampled_quantiles_are_bounded_and_deterministic():
    value = torch.arange(1000, dtype=torch.float32).reshape(10, 100)
    first, count = sampled_abs_quantiles(value, maximum=100)
    second, second_count = sampled_abs_quantiles(value, maximum=100)
    assert first == second
    assert count == second_count == 100
    assert first["0.25"] < first["0.99"]
