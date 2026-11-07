"""tools/spec_sim.py (N5 G157a): the lookup draft matches the CLI's rule, a repeated phrase is accepted, a stream
without repeats gains nothing, and the hindsight optimum is never below a simulated policy. CPU only."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import spec_sim  # noqa: E402

TM = {"decode_ms": 6.0, "verify_ms": {str(m): 6.0 + 0.25 * (m - 1) for m in range(1, 10)}}


def test_lookup_draft_is_the_most_recent_ngram_match():
    ctx = [1, 2, 3, 9, 9, 1, 2, 3, 7, 7, 1, 2, 3]
    assert spec_sim.lookup_draft(ctx, 3, 4) == [7, 7, 1, 2]  # the later match wins (the CLI scans backwards)
    assert spec_sim.lookup_draft([5, 6, 7], 3, 4) == []
    assert spec_sim.longest_draft([4, 5, 6, 0, 4, 5, 6], 2) == [0, 4]


def test_repeats_gain_and_no_repeats_do_not():
    phrase = list(range(100, 110))
    prompt, out = phrase + [1, 2, 3], [7] + phrase * 3
    r = spec_sim.simulate(prompt, out, TM, "s6")
    assert r["tok_per_pass"] > 2 and r["speedup"] > 2
    flat = spec_sim.simulate([1, 2, 3], [5, 6, 7, 8, 9, 10], TM, "s6")
    assert flat["tok_per_pass"] == 1.0 and abs(flat["speedup"] - 1.0) < 1e-9
    best, _ = spec_sim.oracle(prompt, out, TM, sources=("ngram", "longest"))
    assert best >= r["speedup"] - 1e-9  # the optimum bounds the policy


def test_lookup_bench_parses_the_queue_s_configs():
    """Codex q30: '--config -8:3' is read as an option; the queues pass --config=-8:3."""
    import argparse
    import lookup_bench
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=lookup_bench.parse_config, action="append")
    assert ap.parse_args(["--config=-8:3", "--config=-7:0", "--config=-7:0:4"]).config == [(-8, 3, 0), (-7, 0, 0), (-7, 0, 4)]


def test_lookdraft_drafts_only_where_lookup_finds_nothing():
    """G157c's C ABI policy: no repeat -> the draft's next dk tokens (charged its cost); a repeat -> lookup (free)."""
    out = [7, 20, 21, 22, 23, 24, 25, 26]
    r = spec_sim.simulate([1, 2, 3], out, TM, "lookdraft", kmax=7, ngram=0, draft_am=list(out), t_draft=1.0,
                          t_catchup=0.5, dk=3)
    assert r["passes"] == 2 and r["accepted"] == 5  # the perfect draft: 3 + 2 (the stream's end) accepted
    assert abs(r["ms"] - (TM["verify_ms"]["4"] + 3.5 + TM["verify_ms"]["3"] + 2.5)) < 1e-9
    phrase = list(range(100, 110))  # no draft model: lookdraft is the longest-repeat lookup exactly
    prompt, rep = phrase + [1], [7] + phrase * 2
    assert spec_sim.simulate(prompt, rep, TM, "lookdraft", kmax=7, ngram=0) == spec_sim.simulate(prompt, rep, TM, "longest", kmax=7)


def test_lookup_bench_acceptance_is_the_counters_delta():
    """N5 E68: accepted per pass and per drafted token from the engine's (passes, drafted, accepted) counters."""
    import lookup_bench
    assert lookup_bench.acceptance((10, 30, 20), (14, 42, 29)) == {
        "passes": 4, "drafted": 12, "accepted": 9, "accepted_per_pass": 2.25, "acceptance_rate": 0.75}
    assert lookup_bench.acceptance((5, 5, 5), (5, 5, 5))["accepted_per_pass"] is None  # a config that never speculated
