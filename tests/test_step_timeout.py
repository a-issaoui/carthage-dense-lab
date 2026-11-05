"""tools/step_timeout.py (N5 E29): a step's timeout is 2 x its last completed duration from the queue log; a killed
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


def test_the_last_completed_run_sets_the_timeout():
    s, src = step_timeout.timeout(LOG, "full suite")
    assert s == 2 * 53 * 60 and "3180 s measured" in src  # the latest run (53 min), a failed test still finished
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
