import math

import pytest

from tools.speculation_gate import alpha_for_tokens, gates, geometric_tokens, parse_rowcost


def test_parse_native_rowcost() -> None:
    rows = parse_rowcost("""
rows  1 (decode_greedy): 3.008 ms
rows  1 (verify): 2.890 ms = 0.96x one token
rows  4 (verify): 4.606 ms = 1.53x one token
""")
    assert rows == {1: 2.890, 4: 4.606}


def test_geometric_prefix_expectation_and_inverse() -> None:
    assert geometric_tokens(0.7, 3) == pytest.approx(2.533)
    assert alpha_for_tokens(2.533, 3) == pytest.approx(0.7)
    assert alpha_for_tokens(4.01, 3) is None


def test_measured_r4_gate_refutes_optimistic_formula() -> None:
    row = gates({4: 4.606}, 500.0, 2.890, 0.056)[0]
    assert row["modes"]["zero"]["required_tokens_per_pass"] == pytest.approx(2.303)
    assert row["modes"]["autoregressive"]["required_tokens_per_pass"] == pytest.approx(2.54576)
    assert row["modes"]["autoregressive"]["constant_conditional_alpha"] == pytest.approx(0.7032885)
    assert row["modes"]["one_pass_block"]["required_tokens_per_pass"] == pytest.approx(2.38392)
    assert row["modes"]["one_pass_block"]["constant_conditional_alpha"] == pytest.approx(0.6602272)


def test_corrected_context128_r4_gate_with_measured_proposer_byte_floor() -> None:
    target_step_ms = 1000.0 / 361.8
    draft_step_ms = 0.11009437808219177
    row = gates({4: 4.111}, 500.0, target_step_ms, draft_step_ms / target_step_ms)[0]
    assert row["modes"]["zero"]["required_tokens_per_pass"] == pytest.approx(2.0555)
    assert row["modes"]["autoregressive"]["draft_ms"] == pytest.approx(3 * draft_step_ms)
    assert row["modes"]["autoregressive"]["required_tokens_per_pass"] == pytest.approx(2.2206415671)


@pytest.mark.parametrize("bad", ["", "rows x", "rows 2 (verify): nan ms"])
def test_bad_rowcost_rejected(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_rowcost(bad)


def test_impossible_gate_is_explicit() -> None:
    row = gates({2: 10.0}, 500.0, 3.0, 0.0)[0]
    assert row["modes"]["zero"]["possible"] is False
    assert row["modes"]["zero"]["constant_conditional_alpha"] is None
