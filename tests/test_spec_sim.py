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
    assert ap.parse_args(["--config=-8:3", "--config=-7:0"]).config == [(-8, 3), (-7, 0)]
