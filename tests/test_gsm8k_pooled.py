"""FIXES G266: the sequential GSM8K non-inferiority gate pooled over sets (queue 65). bench/baselines/gsm8k.py
pooled_decision: paired per-item diffs (candidate - base) of every set, concatenated; a bootstrap CI at the look's
level; PASS iff its lower bound >= the margin, FAIL iff its upper bound < the margin, else CONTINUE (an interim look)
or FAIL (the final look: non-inferiority not shown). Pocock, 2 looks, overall two-sided 0.05: 0.0294 per look."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/baselines"))
import gsm8k  # noqa: E402


def diffs(n, minus, plus):
    """n paired items: `minus` where the candidate loses an item the base got, `plus` where it gains one."""
    d = np.zeros(n)
    d[:minus] = -1.0
    d[minus:minus + plus] = 1.0
    return d


def test_pocock_two_look_tail():
    assert gsm8k.POCOCK_2_TAIL == pytest.approx(0.0147)


def test_a_clear_non_inferior_result_passes_at_the_interim_look():
    r = gsm8k.pooled_decision([diffs(619, 10, 10)], tail=gsm8k.POCOCK_2_TAIL, lower=-2.0, final=False)
    assert r["decision"] == "PASS" and r["n"] == 619 and r["ci"][0] >= -2.0 and r["delta_pts"] == 0.0


def test_an_undecided_interim_look_continues_and_the_same_at_the_final_look_fails():
    d = [diffs(619, 25, 21)]  # -0.65 points, CI about [-2.4, +1.1]: neither side of -2
    mid = gsm8k.pooled_decision(d, tail=gsm8k.POCOCK_2_TAIL, lower=-2.0, final=False)
    end = gsm8k.pooled_decision(d, tail=gsm8k.POCOCK_2_TAIL, lower=-2.0, final=True)
    assert mid["decision"] == "CONTINUE" and end["decision"] == "FAIL", (mid, end)
    assert mid["ci"][0] < -2.0 < mid["ci"][1]


def test_a_clearly_inferior_result_fails_at_the_interim_look():
    r = gsm8k.pooled_decision([diffs(619, 60, 10)], tail=gsm8k.POCOCK_2_TAIL, lower=-2.0, final=False)
    assert r["decision"] == "FAIL" and r["ci"][1] < -2.0


def test_sets_are_pooled_item_for_item():
    a, b = diffs(619, 25, 21), diffs(500, 5, 9)
    r = gsm8k.pooled_decision([a, b], tail=gsm8k.POCOCK_2_TAIL, lower=-2.0, final=True)
    assert r["n"] == 1119 and r["delta_pts"] == pytest.approx(100 * (a.sum() + b.sum()) / 1119)
    assert r["ci_level"] == pytest.approx(1 - 2 * gsm8k.POCOCK_2_TAIL)


def test_the_bootstrap_is_stratified_by_set():
    """Codex q65 r1 #4: one set all -1, the other all +1: every stratified resample keeps 10 of each, so its mean is
    exactly 0 and the CI is [0, 0]; a pooled (unstratified) resample would spread around 0."""
    r = gsm8k.pooled_decision([-np.ones(10), np.ones(10)], tail=0.0147, lower=-2.0, final=True)
    assert r["ci"] == [0.0, 0.0] and r["decision"] == "PASS"


def test_deterministic_for_a_seed():
    d = [diffs(619, 25, 21)]
    assert gsm8k.pooled_decision(d, tail=0.0147, lower=-2.0, final=False) == \
        gsm8k.pooled_decision(d, tail=0.0147, lower=-2.0, final=False)


@pytest.mark.parametrize("bad", [[], [np.array([])], [np.array([0.5])], [np.array([np.nan])]])
def test_empty_or_non_paired_input_is_refused(bad):
    with pytest.raises(SystemExit):
        gsm8k.pooled_decision(bad, tail=0.0147, lower=-2.0, final=True)
