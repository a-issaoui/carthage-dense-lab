"""tools/moe_route_stats.py (N5 G354, trace M0) on synthetic traces: the reader, the per-pass statistics and the
held-out placement score. CPU only."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import moe_route_stats as mrs  # noqa: E402


def dump(path, calls):
    with open(path, "wb") as f:
        for picks in calls:
            a = np.asarray(picks, dtype=np.int32)
            np.asarray(a.shape, dtype=np.int32).tofile(f)
            a.tofile(f)


def test_statistics_of_a_known_trace(tmp_path):
    # 2 layers, 4 passes of 2 rows, k 2; layer 0 always picks experts 0 and 1, layer 1 moves from (2, 3) to (4, 5)
    early, late = [[0, 1], [0, 1]], [[0, 1], [0, 1]]
    calls = [early, [[2, 3], [2, 3]]] * 2 + [late, [[4, 5], [4, 5]]] * 2
    p = tmp_path / "r.bin"
    dump(p, calls)
    s = mrs.stats(mrs.passes(mrs.read_calls(str(p)), 2), [2, 4], experts=8)
    assert (s["passes"], s["layers"], s["k"], s["rows_per_pass"], s["picks"]) == (4, 2, 2, [2], 32)
    assert s["touched"] == {"mean": 2.0, "max": 2} and s["rows_hist"] == {"2": 16}
    assert (s["blocks_used"], s["blocks"]) == (6, 16)
    # two blocks: layer 0's pair serves half of the picks, in sample and held out
    assert s["placement"]["2"] == {"held_out": 0.5, "in_sample": 0.5}
    # four blocks chosen on the first half miss layer 1's later experts; in sample the count ties break by (layer, expert)
    assert s["placement"]["4"] == {"held_out": 0.5, "in_sample": 0.75}


def test_refuses_a_broken_trace(tmp_path):
    p = tmp_path / "r.bin"
    np.asarray([2, 2, 0, 1, 2], dtype=np.int32).tofile(p)  # one id short
    with pytest.raises(ValueError, match="bad call"):
        mrs.read_calls(str(p))
    dump(p, [[[0, 1]], [[0, 1]], [[0, 1]]])
    with pytest.raises(ValueError, match="whole passes"):
        mrs.passes(mrs.read_calls(str(p)), 2)
    dump(p, [[[0, 1]], [[0, 1], [2, 3]]])
    with pytest.raises(ValueError, match="differ"):
        mrs.passes(mrs.read_calls(str(p)), 2)


def test_cli_writes_the_placement_in_the_engines_format(tmp_path):
    p, out = tmp_path / "r.bin", tmp_path / "place.txt"
    dump(p, [[[0, 1], [0, 2]], [[3, 3], [3, 1]]])  # layer 0: expert 0 twice; layer 1: expert 3 three times
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "moe_route_stats.py"), str(p), "2", "--blocks", "1",
                        "--place", str(out), "--place-blocks", "2"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["placement"]["1"]["in_sample"] == 3 / 8
    assert out.read_text() == "1 3\n0 0\n"  # "layer expert" lines, most used first (CARTHAGE_NE1_PLACEMENT)


def test_a_placement_fills_its_budget_and_passes_share_one_k(tmp_path):
    # the first half routes expert 0 only, the second expert 1: a two-block budget holds both (Codex n32 round 1 #1)
    p = tmp_path / "r.bin"
    dump(p, [[[0]], [[0]], [[1]], [[1]]])
    s = mrs.stats(mrs.passes(mrs.read_calls(str(p)), 1), [1, 2], experts=2)
    assert s["placement"]["1"]["held_out"] == 0.0 and s["placement"]["2"]["held_out"] == 1.0
    assert mrs.top(mrs.block_counts([[np.array([[1]])]]), 3, layers=2, experts=2) == [(0, 1), (0, 0), (1, 0)]
    dump(p, [[[0, 1]], [[0]]])
    with pytest.raises(ValueError, match="different k"):
        mrs.passes(mrs.read_calls(str(p)), 1)


def one_row(tokens):
    """Every token's layers as one-row calls: tokens[t][layer] = that layer's picks."""
    return [np.asarray([picks], dtype=np.int32) for tok in tokens for picks in tok]


def test_adaptive_cache_promotes_by_count_and_margin():
    # N5 G359: 2 layers, 4 experts, k 2, two blocks holding layer 1's experts 0 and 1 (the engine's default content)
    calls = one_row([[[0, 1], [0, 1]]] * 2)
    first = mrs.last_layers(2, 4, 2)
    assert first == [(1, 0), (1, 1)]
    # margin 1: token 1's layer 0 picks (count 1) replace both blocks (count 0), layer 1's picks then tie and stay out
    a = mrs.adaptive(calls, 2, 4, first, 2, margin=1, half_life=100)
    assert (a["picks"], a["hits"], a["uploads"], a["tokens"]) == (8, 2, 2, 2)
    # margin 2: nothing is ever 2 ahead, the first content serves layer 1
    a = mrs.adaptive(calls, 2, 4, first, 2, margin=2, half_life=100)
    assert (a["hits"], a["uploads"]) == (4, 0)


def test_adaptive_cache_fills_empty_blocks_and_ignores_batched_passes():
    tokens = [[[0, 1], [2, 3]]] * 2
    calls = one_row(tokens)
    a = mrs.adaptive(calls, 2, 4, [], 3, margin=1, half_life=100)
    assert (a["picks"], a["hits"], a["uploads"]) == (8, 3, 3)  # three empty blocks filled in token 1, expert 3 stays out
    batched = [np.asarray([[0, 1], [2, 3]], dtype=np.int32)] * 2  # a two-row pass: neither counted nor promoting
    assert mrs.adaptive(batched + calls + batched, 2, 4, [], 3, 1, 100) == a
    assert mrs.adaptive(calls, 2, 4, [], 0, 1, 100)["uploads"] == 0  # no blocks: nothing to place


def test_adaptive_cache_halves_its_counts():
    # one layer, k 1, one block: expert 0 for four tokens, then expert 1 for four
    calls = one_row([[[0]]] * 4 + [[[1]]] * 4)
    assert [mrs.adaptive(calls, 1, 2, [], 1, 1, hl)[k] for hl in (100, 2) for k in ("hits", "uploads")] == [3, 1, 5, 2]
    assert mrs.adaptive(calls, 1, 2, [], 1, 1, 2)["hit_share_by_quarter"] == [0.5, 1.0, 0.0, 1.0]


def test_rows_of_a_multi_row_trace_replay_as_tokens():
    tokens = [[[0, 1], [2, 3]], [[1, 2], [0, 3]], [[0, 1], [2, 3]]]
    two_layer_pass = [np.asarray([t[layer] for t in tokens], dtype=np.int32) for layer in range(2)]
    got = mrs.rows_as_tokens([two_layer_pass])
    assert [c.tolist() for c in got] == [c.tolist() for c in one_row(tokens)]
    assert mrs.adaptive(got, 2, 4, [], 3, 1, 100) == mrs.adaptive(one_row(tokens), 2, 4, [], 3, 1, 100)


def test_adaptive_cache_refuses_bad_parameters():
    calls = one_row([[[0]]])
    for kw in ({"margin": 0}, {"half_life": 0}, {"blocks": -1}, {"margin": 1000001}, {"half_life": 1000001}):
        with pytest.raises(ValueError):
            a = {"blocks": 1, "margin": 1, "half_life": 1, **kw}
            mrs.adaptive(calls, 1, 2, [], blocks=a["blocks"], margin=a["margin"], half_life=a["half_life"])
    with pytest.raises(ValueError, match="twice"):
        mrs.adaptive(calls, 1, 2, [(0, 0), (0, 0)], 2, 1, 1)
    for pair in ((-1, 0), (1, 0), (0, -1), (0, 2)):  # the engine refuses a pair outside the model
        with pytest.raises(ValueError, match="outside"):
            mrs.adaptive(calls, 1, 2, [pair], 2, 1, 1)
    assert mrs.adaptive(calls, 1, 2, [(0, 1)], 2, 1000000, 1000000)["picks"] == 1


def test_adaptive_cli(tmp_path):
    p = tmp_path / "r.bin"
    dump(p, [[[0, 1]], [[0, 1]]] * 2)
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "moe_route_stats.py"), str(p), "2", "--experts", "4",
                        "--adaptive", "2"], capture_output=True, text=True, check=True)
    assert {k: json.loads(r.stdout)[k] for k in ("hits", "uploads")} == {"hits": 2, "uploads": 2}
    cli = [sys.executable, str(ROOT / "tools" / "moe_route_stats.py"), str(p), "2"]
    r = subprocess.run([*cli, "--adaptive", "2"], capture_output=True, text=True)
    assert r.returncode != 0 and "--experts" in r.stderr  # the default placement depends on the model's count
    # placement files name model layers (CARTHAGE_NE1_PLACEMENT): with one dense layer first, model layer 1 is the
    # trace's layer 0, in --initial and in --place
    place = tmp_path / "place.txt"
    place.write_text("1 0\n1 1\n")
    r = subprocess.run([*cli, "--experts", "4", "--adaptive", "2", "--initial", str(place), "--first-layer", "1"],
                       capture_output=True, text=True, check=True)
    assert {k: json.loads(r.stdout)[k] for k in ("hits", "uploads")} == {"hits": 4, "uploads": 0}
    subprocess.run([*cli, "--first-layer", "1", "--place", str(place), "--place-blocks", "1"], capture_output=True,
                   check=True)
    assert place.read_text() == "1 0\n"
