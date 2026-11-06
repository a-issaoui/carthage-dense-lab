# E52 ad hoc runs (2026-11-06, 0010f0a's build, under tools/measuring_lock.py, host at load ~1)

The scratch predecessor of research/n5/e52_repro.py wrote repro_{mode}.json (the mismatch events only: empty) and
printed its summary to the session log:

| run | output [measured] |
|---|---|
| single x100 (the 'LCP 513' case, align 64, one process) | `{"mode": "single", "n": 100, "mismatches": 0, "secs": 234}` |
| sequence x10 (every EC1 warm case in the test's order) | `{"mode": "sequence", "n": 10, "mismatches": 0, "secs": 602}` |
| compute-sanitizer initcheck, once | `{"mode": "once", "n": 1, "mismatches": 0, "secs": 240}`, ERROR SUMMARY: 0 errors |
| compute-sanitizer synccheck, once | timeout 7200 s (rc 124), no report: incomplete |
| compute-sanitizer racecheck, once | timeout 7200 s (rc 124), no report: incomplete |
