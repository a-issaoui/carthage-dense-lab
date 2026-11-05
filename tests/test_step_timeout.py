"""tools/step_timeout.py (N5 E29 / E47): a step's timeout is 2 x its longest completed duration from the queue log; a killed
step is not a duration; with no measurement only a stated default is used. CPU only."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import step_timeout  # noqa: E402

LOG = """== 2026-11-04 10:00:00 preflight | git a 0 tracked changes | load 1
   preflight OK
== 2026-11-04 10:00:10 full suite | git a 0 tracked changes | load 1
   rc=1 SUITE: {'failed': 1}
== 2026-11-04 10:50:10 sanitize racecheck 3b | git a 0 tracked changes | load 1
   rc=124
== 2026-11-04 12:50:10 full suite | git b 0 tracked changes | load 1
   rc=0 SUITE: {'failed': 0}
== 2026-11-04 13:43:10 queue done (rc 1) | git b 0 tracked changes | load 1
"""


def test_the_longest_completed_run_sets_the_timeout():
    s, src = step_timeout.timeout(LOG, "full suite")
    assert s == 2 * 53 * 60 and "3180 s measured" in src  # the longest run (53 min), a failed test still finished
    with pytest.raises(LookupError):  # killed at its bound: a lower bound, not a duration
        step_timeout.timeout(LOG, "racecheck 3b")
    assert step_timeout.timeout(LOG, "racecheck 3b", 21600) == (21600, "default (no completed step logged)")
    for rc in (125, 126, 127, 137):  # refused by timeout (no bound / no command) or killed: not a duration
        refused = LOG.replace("   rc=124", f"   rc={rc}")
        assert step_timeout.timeout(refused, "racecheck 3b", 7) == (7, "default (no completed step logged)")


def test_a_step_without_its_rc_line_or_next_stamp_is_not_a_duration():
    assert [n for n, _, _ in step_timeout.durations(LOG)] == ["full suite", "sanitize racecheck 3b", "full suite"]
    assert step_timeout.durations(LOG + "== 2026-11-04 14:00:00 EC1 | git b 0 tracked changes |\n   rc=0\n")[-1][0] \
        == "full suite"  # EC1 has no following stamp yet


def test_the_cli_prints_seconds_or_refuses(tmp_path):
    f = tmp_path / "q.log"
    f.write_text(LOG)
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "tools/step_timeout.py"), *a, "--log", str(f)],  # noqa: E731
                                    capture_output=True, text=True)
    r = run("full suite")
    assert r.returncode == 0 and r.stdout.strip() == "6360"
    assert run("EC1").returncode == 1


def test_a_shorter_match_never_lowers_the_stated_default():
    """N5 E47: queue 25's 3-round 'decodebench 128' (113 s) set 226 s for queue 26's 20-run step; the queue's own
    --default (2400) must win, and the longest matching run counts, not the last."""
    log = "\n".join([
        "== 2026-11-05 18:00:00 decodebench 128: both models, 10 rounds | git a",
        "   rc=0 done",
        "== 2026-11-05 18:20:00 decodebench 128: the table, 3 rounds | git a",
        "   rc=0 done",
        "== 2026-11-05 18:21:53 next | git a"])
    assert step_timeout.timeout(log, "decodebench 128")[0] == 2400  # 2 x the 20-minute run, not 2 x 113 s
    assert step_timeout.timeout(log, "decodebench 128", default=3000)[0] == 3000
    assert step_timeout.timeout(log, "decodebench 128", default=600)[0] == 2400
