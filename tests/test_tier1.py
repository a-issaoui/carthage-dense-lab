"""tools/tier1.py: spec validation, stage order and fail-fast, the A/B verdict and protocol, the sanitizer verdict,
dry-run (CPU only: the runner is injected)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import tier1  # noqa: E402

MODEL = "qwen2.5-1.5b-m0"


class Fake:
    """Records every argv; answers decodeprof with scripted ms, sanitizers with a clean summary, others rc 0."""

    def __init__(self, ms=None, fail=None, sanitizer_out="========= ERROR SUMMARY: 0 errors"):
        self.calls, self.ms, self.fail, self.san = [], dict(ms or {}), fail, sanitizer_out
        self.n = {}

    def __call__(self, argv, env, timeout):
        self.calls.append((list(argv), dict(env)))
        joined = " ".join(argv)
        if self.fail and self.fail in joined:
            return 1, "", "boom"
        if "compute-sanitizer" in joined:
            return 0, "", self.san
        if "decodeprof" in argv:
            arm = env.get("ARM")
            i = self.n.get(arm, 0)
            self.n[arm] = i + 1
            return 0, json.dumps({"ms_per_token": self.ms[arm][i % len(self.ms[arm])]}), ""
        return 0, "", ""


def spec(**kw):
    s = {"name": "t", "build": ["all"], "lint": True, "tests": ["tests/test_gemv_tune.py"],
         "sanitize": {"model": MODEL, "context": 128, "tokens": 2, "tools": ["memcheck"]},
         "ab": {"models": [MODEL], "context": 128, "tokens": 64, "reps": 4,
                "a": {"exe": "build/carthage-native", "env": {"ARM": "a"}},
                "b": {"exe": "build/carthage-native", "env": {"ARM": "b"}}}}
    s.update(kw)
    return s


@pytest.mark.parametrize("bad", [
    {"name": "../x"}, {"name": "a b"}, {"bogus": 1}, {"lint": "yes"}, {"tests": []},
    {"ab": {"models": [MODEL], "context": 128, "tokens": 64, "reps": 1, "a": {}, "b": {}}},
    {"ab": {"models": [MODEL], "context": 0, "tokens": 64, "reps": 3, "a": {}, "b": {}}},
    {"ab": {"models": [MODEL], "context": 128, "tokens": 64, "reps": 3, "a": {}, "b": {}, "x": 1}},
    {"sanitize": {"model": MODEL, "context": 128, "tokens": 2, "tools": ["memcheck", "memcheck"]}},
    {"build": ["-j9"]},
    {"sanitize": {"model": MODEL, "context": 128, "tokens": 2, "tools": [[]]}},
    {"ab": {"models": [{}], "context": 128, "tokens": 64, "reps": 3, "a": {}, "b": {}}},
    {"ab": {"models": [MODEL], "context": 128, "tokens": 64, "reps": 3, "a": {"env": {"K": "\ud800"}}, "b": {}}},
    {"ab": {"models": [MODEL], "context": 128, "tokens": 64, "reps": 3, "a": {"env": {"BAD=KEY": "x"}}, "b": {}}},
    {"ab": {"models": [MODEL], "context": 128, "tokens": 64, "reps": 3, "a": {"env": {"K": "a\0b"}}, "b": {}}}])
def test_invalid_specs_are_refused(bad):
    with pytest.raises(tier1.SpecError):
        tier1.validate({**spec(), **bad}, check_files=False)


def test_stage_order_and_fail_fast():
    f = Fake(ms={"a": [10.0], "b": [10.0]}, fail="pytest")
    r = tier1.run(tier1.validate(spec(), check_files=False), f, gpu_wrap=lambda a: a)
    assert [s["stage"] for s in r["stages"]] == ["build", "lint", "tests", "sanitize", "ab"]
    assert [s["status"] for s in r["stages"]] == ["pass", "pass", "fail", "skipped", "skipped"]
    assert r["status"] == "fail"


def test_ab_alternates_arms_and_judges_against_noise():
    f = Fake(ms={"a": [10.0, 10.1], "b": [9.5, 9.6]})
    r = tier1.run(tier1.validate(spec(build=None, lint=None, tests=None, sanitize=None), check_files=False), f,
                  gpu_wrap=lambda a: a)
    arms = [e["ARM"] for a, e in f.calls if "decodeprof" in a]
    assert arms == ["a", "b", "b", "a", "a", "b", "b", "a"]
    m = r["stages"][-1]["models"][MODEL]
    assert m["verdict"] == "faster" and abs(m["ratio"] - 9.55 / 10.05) < 1e-9
    assert r["status"] == "pass"


def test_ab_rejects_a_bad_sample():
    f = Fake(ms={"a": [10.0, float("nan")], "b": [9.0]})
    r = tier1.run(tier1.validate(spec(build=None, lint=None, tests=None, sanitize=None), check_files=False), f,
                  gpu_wrap=lambda a: a)
    assert r["stages"][-1]["status"] == "fail"


def test_ab_prediction_is_checked():
    s = spec(build=None, lint=None, tests=None, sanitize=None)
    s["ab"]["predict"] = {MODEL: [0.99, 1.01]}
    r = tier1.run(tier1.validate(s, check_files=False), Fake(ms={"a": [10.0], "b": [9.0]}), gpu_wrap=lambda a: a)
    assert r["stages"][-1]["models"][MODEL]["in_prediction"] is False
    assert r["status"] == "model_bug"  # a missed prediction is never a plain pass (Codex tier1 r1 #1)


def test_sanitizer_needs_a_clean_summary():
    s = spec(build=None, lint=None, tests=None, ab=None)
    v = tier1.validate(s, check_files=False)
    assert tier1.run(v, Fake(), gpu_wrap=lambda a: a)["status"] == "pass"
    dirty = Fake(sanitizer_out="========= ERROR SUMMARY: 3 errors")
    assert tier1.run(v, dirty, gpu_wrap=lambda a: a)["status"] == "fail"
    silent = Fake(sanitizer_out="")
    assert tier1.run(v, silent, gpu_wrap=lambda a: a)["status"] == "fail"


def test_carthage_env_is_stripped_and_arm_env_added(monkeypatch):
    monkeypatch.setenv("CARTHAGE_KTUNE", "off")
    f = Fake(ms={"a": [10.0], "b": [10.0]})
    tier1.run(tier1.validate(spec(build=None, lint=None, tests=None, sanitize=None), check_files=False), f,
              gpu_wrap=lambda a: a)
    for _argv, env in f.calls:
        assert "CARTHAGE_KTUNE" not in env and env["ARM"] in ("a", "b")


def test_dry_run_runs_nothing():
    f = Fake()
    r = tier1.run(tier1.validate(spec(), check_files=False), f, gpu_wrap=lambda a: a, dry_run=True)
    assert f.calls == [] and r["status"] == "dry_run" and all(s["commands"] for s in r["stages"])
    ab = [c["env"]["ARM"] for c in r["stages"][-1]["commands"]]
    assert ab == ["a", "b", "b", "a", "a", "b", "b", "a"]  # the exact alternating order is visible (r1 #5)


def test_a_stage_has_one_deadline():  # Codex tier1 r1 #4
    ticks = iter(range(0, 10_000, 400))
    f = Fake(ms={"a": [10.0], "b": [10.0]})
    s = spec(build=None, lint=None, tests=None, sanitize=None, timeouts={"ab": 1000})
    r = tier1.run(tier1.validate(s, check_files=False), f, gpu_wrap=lambda a: a, clock=lambda: next(ticks))
    assert r["stages"][-1]["status"] == "fail" and len([c for c in f.calls if "decodeprof" in c[0]]) < 8


def test_a_missing_program_fails_instead_of_crashing():  # Codex tier1 r1 #3
    assert tier1.real_runner(["/nonexistent/tier1-x"], {}, 5)[0] == 127


def test_bounds_must_be_finite():  # Codex tier1 r1 #7
    s = spec()
    s["ab"]["predict"] = {MODEL: [float("-inf"), 1.0]}
    with pytest.raises(tier1.SpecError):
        tier1.validate(s, check_files=False)


def test_cpu_stages_split_from_gpu_stages():  # the build must run before the GPU lock (the Makefile refuses under it)
    cpu, gpu = tier1.split(tier1.validate(spec(), check_files=False))
    assert cpu["build"] and cpu["lint"] and not (cpu["tests"] or cpu["sanitize"] or cpu["ab"])
    assert gpu["tests"] and gpu["sanitize"] and gpu["ab"] and not (gpu["build"] or gpu["lint"])


def test_merge_keeps_stage_order_and_failure():
    a = {"status": "pass", "stages": [{"stage": "build", "status": "pass"}]}
    b = {"status": "fail", "stages": [{"stage": "tests", "status": "fail"}]}
    m = tier1.merge_runs(a, b)
    assert [s["stage"] for s in m["stages"]] == ["build", "tests"] and m["status"] == "fail"
    assert tier1.merge_runs({"status": "pass", "stages": []}, {"status": "model_bug", "stages": []})["status"] == "model_bug"


def test_sanitizer_runs_never_tune_or_cache():  # G198: a sanitizer-timed GEMV choice was cached for the real build
    f = Fake(ms={"a": [10.0], "b": [10.0]})
    tier1.run(tier1.validate(spec(build=None, lint=None, tests=None, ab=None), check_files=False), f,
              gpu_wrap=lambda a: a)
    san = [e for a, e in f.calls if "compute-sanitizer" in a]
    assert san and all(e.get("CARTHAGE_GEMV_AUTOTUNE") == "off" for e in san)


def test_g403_logs_are_written_without_local_paths():
    """N5 G403: Tier 1's committed logs name <repo-root> and <home>, not the machine's absolute paths."""
    home = str(Path.home())
    text = f"{tier1.ROOT}/build/x and {home}/.cache/y"
    out = tier1.scrub_paths(text)
    assert str(tier1.ROOT) not in out and home not in out and out == "<repo-root>/build/x and <home>/.cache/y"
