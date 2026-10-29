"""bench/baselines/tier_claims.py and score_llamacpp.py: the gate on unrounded CIs, the unclipped NLL (CPU only)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench/baselines"))
import score_llamacpp as sl  # noqa: E402
import tier_claims as tc  # noqa: E402


def test_a_lower_ci_just_below_the_threshold_fails_although_it_rounds_to_it():
    ppl = (-0.01, [-0.02, 0.004])
    assert not tc.claim("c", "l", ppl, (0.5, [-3.04, 4.0], 619), (0.0, [-4.0, 4.0], 500), ppl)["gsm_pass"]
    r = tc.claim("c", "l", ppl, (0.5, [-3.0, 4.0], 619), (0.0, [-4.0, 4.0], 500), ppl)
    assert r["gsm_pass"] and r["status"] == "claimed"


def test_the_perplexity_rule_is_the_upper_ci_bound():
    gsm, ok = (1.0, [-2.0, 4.0], 619), (0.0, [-0.01, 0.005])
    assert tc.claim("c", "l", (0.0, [-0.01, 0.0051]), gsm, gsm, ok)["status"] == "not claimed"
    assert tc.claim("c", "l", ok, gsm, gsm, ok)["status"] == "claimed"


def test_a_pass_only_with_the_unclipped_nll_is_provisional():
    gsm = (1.0, [-2.0, 4.0], 619)
    r = tc.claim("c", "l", (-0.011, [-0.024, 0.002]), gsm, gsm, (-0.003, [-0.016, 0.010]))
    assert r["ppl_pass"] and not r["ppl_pass_clipped"] and r["status"] == "provisional"
    args = ("c", "l", (-0.011, [-0.024, 0.002]), gsm, gsm, (-0.003, [-0.016, 0.010]))
    assert tc.claim(*args, held=(-0.002, [-0.015, 0.0093]))["status"] == "not claimed (held-out miss)"
    assert tc.claim(*args, held=(-0.01, [-0.02, 0.004]))["status"] == "claimed"


def test_the_held_out_text_never_rescues_or_sinks_a_pair_decided_on_the_test_text():
    gsm, ok, bad = (1.0, [-2.0, 4.0], 619), (-0.02, [-0.03, -0.01]), (0.0, [-0.01, 0.02])
    assert tc.claim("c", "l", ok, gsm, gsm, ok, held=bad)["status"] == "claimed"
    assert tc.claim("c", "l", bad, gsm, gsm, bad, held=ok)["status"] == "not claimed"


def test_running_estimates_give_the_per_chunk_nll():
    nll = [2.0, 3.0, 2.5]
    log = "perplexity: calculating\n" + "".join(
        f"[{k}]{math.exp(sum(nll[:k]) / k):.4f}," for k in range(1, 4)) + "\nFinal estimate: PPL = 1.0\n"
    assert sl.running_chunk_nll(log, 3) == pytest.approx(nll, abs=1e-3)
    with pytest.raises(SystemExit, match="expected chunks 1..4"):
        sl.running_chunk_nll(log, 4)


def _ppl(d, name, cell, validated=True):
    d.mkdir(exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps({"cell": cell, "validated": validated, "nll": [2.0] * 40 * 255,
                                                "chunk_nll": [2.0] * 40, "chunk_logprob": [-510.0] * 40,
                                                "scored": 40 * 255}))


def test_scores_from_another_cell_or_unvalidated_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "OUT", tmp_path)
    _ppl(tmp_path / "ppl_wt2val", "a", "qwen3-0.6b")  # a test-text score filed as held-out
    _ppl(tmp_path / "ppl", "b", "qwen3-0.6b", validated=False)
    _ppl(tmp_path / "ppl", "c", "qwen3-0.6b")
    with pytest.raises(SystemExit, match="want 'qwen3-0.6b-wt2val'"):
        tc.chunk_nll("a", ppl="ppl_wt2val")
    with pytest.raises(SystemExit, match="validated False"):
        tc.chunk_nll("b")
    assert tc.chunk_nll("c").tolist() == [2.0] * 40


def test_llama_scoring_refuses_a_text_other_than_the_references(tmp_path, monkeypatch):
    t = tmp_path / "t.raw"
    t.write_text("changed")
    monkeypatch.setattr(sl, "manifest", lambda cell: {"wikitext_sha256": "0" * 64})
    monkeypatch.setattr(sl, "text_of", lambda cell: (t, "0" * 64))
    monkeypatch.setattr(sys, "argv", ["score_llamacpp.py", "bin", "x.gguf", "cell", str(tmp_path / "o.json")])
    with pytest.raises(SystemExit, match="not the text of cell"):
        sl.main()


def test_a_pair_preregistered_with_the_held_out_condition_needs_it_even_when_clipped_passes():
    ok, gsm, bad = (-0.03, [-0.04, -0.02]), (1.0, [-2.0, 4.0], 619), (-0.002, [-0.015, 0.0093])
    assert tc.claim("c", "l", ok, gsm, gsm, ok, held_required=True)["status"] == "provisional"
    assert tc.claim("c", "l", ok, gsm, gsm, ok, held=bad, held_required=True)["status"] == "not claimed (held-out miss)"
    assert tc.claim("c", "l", ok, gsm, gsm, ok, held=ok, held_required=True)["status"] == "claimed"
    assert ("carthage-c4a5", "llamacpp-q4km") in tc.HELD_REQUIRED


def test_m0_pairs_are_per_model_and_need_the_held_out_text():
    for m in ("1.5b", "3b"):
        pair = (f"carthage-m0-q25-{m}", f"llamacpp-q4km-q25-{m}")
        assert pair in tc.PAIRS and pair in tc.HELD_REQUIRED and tc.MODEL_OF[pair] == f"qwen2.5-{m}"
        assert tc.cells(tc.MODEL_OF[pair]) == {"ppl": f"qwen2.5-{m}", tc.HELD: f"qwen2.5-{m}-wt2val"}
    gsm, ok = (1.0, [-2.0, 4.0], 619), (-0.02, [-0.03, -0.01])
    assert tc.claim("c", "l", ok, gsm, gsm, ok, None, True)["status"] == "provisional"  # not claimed without it


def test_a_score_file_from_another_models_cell_is_refused(tmp_path, monkeypatch):
    (tmp_path / "ppl").mkdir()
    (tmp_path / "ppl" / "e.json").write_text(json.dumps({"cell": "qwen3-0.6b", "validated": True, "chunk_logprob": [-1.0] * 40,
                                                         "scored": 40 * 255}))
    monkeypatch.setattr(tc, "OUT", tmp_path)
    assert tc.chunk_nll("e").shape == (40,)
    with pytest.raises(SystemExit, match="want 'qwen2.5-1.5b'"):
        tc.chunk_nll("e", model="qwen2.5-1.5b")


def test_m0b_is_decided_at_the_bonferroni_split_level(tmp_path, monkeypatch):
    assert all(tc.TAIL[(f"carthage-m0h8-q25-{m}", f"llamacpp-q4km-q25-{m}")] == 0.0125 for m in ("1.5b", "3b"))
    assert all(p not in tc.TAIL for p in tc.PAIRS if not p[0].startswith("carthage-m0h8"))  # the others stay at 95%
    (tmp_path / "ppl").mkdir()
    rng = np.random.default_rng(1)
    for e, v in (("c", -1.0 - rng.normal(0, 0.02, 40)), ("l", -np.ones(40))):
        (tmp_path / "ppl" / f"{e}.json").write_text(json.dumps({"cell": "qwen3-0.6b", "validated": True,
                                                                 "chunk_logprob": [float(x) * 255 for x in v],
                                                                 "scored": 40 * 255}))
    monkeypatch.setattr(tc, "OUT", tmp_path)
    m95, ci95 = tc.ppl_delta("c", "l")
    m975, ci975 = tc.ppl_delta("c", "l", tail=0.0125)
    assert m95 == m975 and ci975[0] <= ci95[0] and ci975[1] >= ci95[1] and ci975 != ci95
