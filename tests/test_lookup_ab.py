"""N5 E71 / E68: tools/lookup_ab.py interleaves its arms (round 0 discarded, the order reversed every other round) and
compares them paired by prompt; tools/lookup_bench.py's per-prompt "cut" closes the token identity."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import lookup_ab  # noqa: E402
import lookup_bench  # noqa: E402


def det(secs, draft=(4, 12, 8), plain=1):
    return {"tokens": 15, "runs": 2, "secs": secs, "finish": "length", "draft": list(draft), "lookup": [0, 0, 0],
            "spec": {"plain_steps": plain, "draft_decode_steps": 12, "draft_catchup_rows": 0, "draft_merges": 0},
            "verify": {"graph_verify_passes": 4, "eager_verify_passes": 0}}


def bench(secs_by_prompt, sha="ab12", **kw):
    return {"configs": ["-7:0:3"], "prompts": [{"name": n, "tokens_sha": sha,
                                                "detail": {"plain": det(s, (0, 0, 0), 14), "-7:0:3": det(s, **kw)}}
                                               for n, s in secs_by_prompt.items()]}


def test_cut_is_zero_when_the_passes_account_for_every_token():
    d = det(1.0, (4, 12, 8), plain=16)  # 2 runs of 15 tokens: (2 x (1 - 15) + 4 passes + 8 accepted + 16 plain) / 2 = 0
    assert lookup_bench.cut(d) == 0
    assert lookup_bench.cut(det(1.0, (4, 12, 8), plain=18)) == 1  # one token per run cut from a last pass


def test_arms_are_interleaved_and_compared_by_prompt(tmp_path, monkeypatch):
    calls = []

    def run(cmd, env, **_):
        name = Path(cmd[4]).stem.split("_r")[0]
        calls.append((name, env.get("X")))
        secs = {"a": 1.0, "b": 2.0} if name == "base" else {"a": 0.5, "b": 2.0}  # the arm halves prompt a's time
        Path(cmd[4]).write_text(json.dumps(bench(secs)))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(lookup_ab.subprocess, "run", run)
    monkeypatch.setenv("X", "inherited")
    assert lookup_ab.main(["m", "p.json", str(tmp_path), "--arm", "base:", "--arm", "new:X=1", "--rounds", "2",
                           "--config=-7:0:3"]) == 0
    assert [c[0] for c in calls] == ["base", "new", "new", "base", "base", "new"]  # round 0 discarded, then B A, A B
    assert {c[1] for c in calls if c[0] == "base"} == {None} and {c[1] for c in calls if c[0] == "new"} == {"1"}
    v = json.loads((tmp_path / "summary.json").read_text())["compare"]["new"]["-7:0:3"]
    assert v["speedup"] == round(3.0 / 2.5, 5) and v["ci95"][0] <= v["speedup"] <= v["ci95"][1]
    assert v["pass_ratio"] == 1 and v["counters_equal"] and v["prompts"] == 2


def test_unequal_counters_are_reported():
    base, new = [bench({"a": 1.0})], [bench({"a": 1.0}, draft=(5, 15, 8))]
    v = lookup_ab.compare(base, new, "-7:0:3")
    assert not v["counters_equal"] and v["pass_ratio"] == round(5 / 6, 5)


def test_identical_arms_under_a_linear_drift_read_one(tmp_path, monkeypatch):
    """Codex r1 #1: every call 1 s slower than the last; an even round count gives each arm the same mean slot."""
    clock = iter(range(1, 100))

    def run(cmd, env, **_):
        Path(cmd[4]).write_text(json.dumps(bench({"a": float(next(clock))})))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(lookup_ab.subprocess, "run", run)
    assert lookup_ab.main(["m", "p.json", str(tmp_path), "--arm", "x:", "--arm", "y:K=1", "--config=-7:0:3"]) == 0
    assert json.loads((tmp_path / "summary.json").read_text())["compare"]["y"]["-7:0:3"]["speedup"] == 1.0


def test_every_round_and_the_verify_counters_are_compared():
    same = bench({"a": 1.0})
    later = bench({"a": 1.0}, draft=(5, 15, 8))  # Codex r1 #3: a mismatch in the second round only
    v = lookup_ab.compare([same, same], [same, later], "-7:0:3")
    assert not v["counters_equal"] and v["pass_ratio"] == round(10 / 11, 5)  # (4 + 1) x 2 vs 5 + (5 + 1)
    flipped = bench({"a": 1.0})
    flipped["prompts"][0]["detail"]["-7:0:3"]["verify"] = {"graph_verify_passes": 0, "eager_verify_passes": 4}
    assert not lookup_ab.compare([same], [flipped], "-7:0:3")["counters_equal"]  # Codex r1 #4


def test_unequal_outputs_and_duplicate_prompts_are_refused():
    with pytest.raises(SystemExit, match="outputs differ"):  # Codex r1 #2
        lookup_ab.compare([bench({"a": 1.0})], [bench({"a": 0.5}, sha="ff00")], "-7:0:3")
    dup = bench({"a": 1.0})
    dup["prompts"] *= 2
    with pytest.raises(SystemExit, match="duplicate"):  # Codex r1 #5
        lookup_ab.compare([dup], [dup], "-7:0:3")


@pytest.mark.parametrize("bad", ["/tmp/x:", "../x:", "a/b:", ".x:", "summary:", "x"])
def test_arm_names_are_plain_file_names(bad):
    with pytest.raises(argparse.ArgumentTypeError):  # Codex r1 #6
        lookup_ab.arm(bad)
