"""tools/dt1_probe_report.py (N5 D18d): launches are grouped by grid, waves and per-SM residency are counted, and a
broken record stream refuses. CPU only: synthetic records."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import dt1_probe_report as rep  # noqa: E402

COLS = ["seq", "blk", "smid", "part", "nparts", "grid", "gt_entry", "gt_exit", "c_entry", "c_work", "c_loaded",
        "c_tiles", "c_reduced", "c_exit"]


def rec(blk, sm, part, nparts, grid, t0, t1, work=True):
    c0, c1 = t0 * 2 + 10**6, t1 * 2 + 10**6  # 2 cycles per ns; a real clock64 is never 0 (0 = mark not reached)
    if not work:
        return [0, blk, sm, part, nparts, grid, t0, t1, c0, 0, 0, 0, 0, c1]
    return [0, blk, sm, part, nparts, grid, t0, t1, c0, c0 + 100, c0 + 300, c0 + 1500, c0 + 1600, c1]


def write(path, rows, renumber=True):
    rows = [[i, *r[1:]] for i, r in enumerate(rows)] if renumber else rows  # seq = the dump's record index
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    return path


def test_one_wave_and_a_second_wave(tmp_path):
    # launch 1: 4 blocks, parts 0 work (blocks 0, 2), parts 1 exit at once; every block on its own SM
    l1 = [rec(1, 1, 1, 1, 4, 0, 50, False), rec(3, 3, 1, 1, 4, 0, 60, False),
          rec(0, 0, 0, 1, 4, 0, 1000), rec(2, 2, 0, 1, 4, 10, 1010)]
    # launch 2: block 2 works on SM 0 after block 0 left it: a second wave
    l2 = [rec(1, 1, 1, 1, 4, 2000, 2050, False), rec(3, 3, 1, 1, 4, 2000, 2060, False),
          rec(0, 0, 0, 1, 4, 2000, 3000), rec(2, 0, 0, 1, 4, 3005, 4005)]
    out = tmp_path / "o.json"
    assert rep.main([str(write(tmp_path / "p.csv", l1 + l2)), "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["launches"] == 2 and d["working"] == 2 and d["late_working_max"] == 1 and d["max_per_sm_max"] == 1
    assert d["skew_ns_max"] == 1005 and d["ns_per_cycle"] == 0.5 and d["tiles_cycles"] == 1200
    assert d["exit_cycles"] == 110  # median of 100 and 120 cycles (50 / 60 ns at 2 cycles per ns)


def test_a_broken_stream_refuses(tmp_path):
    rows = [rec(0, 0, 0, 1, 2, 0, 100), rec(0, 1, 0, 1, 2, 0, 100)]  # block 0 twice: not one launch
    out = tmp_path / "o.json"
    assert rep.main([str(write(tmp_path / "p.csv", rows)), "--out", str(out)]) == 1 and not out.exists()
    assert rep.main([str(write(tmp_path / "q.csv", rows[:1])), "--out", str(out)]) == 1  # a launch cut short


def test_each_damaged_stream_refuses(tmp_path):
    """Codex D18d #1, #2, #4, #5, #6."""
    out = tmp_path / "o.json"
    good = tmp_path / "g.csv"
    write(good, [rec(0, 0, 0, 1, 1, 0, 1000)])  # 1000 ns = 2000 cycles: the fixture phases fit (1600)
    assert rep.main([str(good), "--out", str(good)]) == 1 and good.exists()  # the trace is kept
    assert rep.main([str(write(tmp_path / "e.csv", [])), "--out", str(out)]) == 1
    assert rep.main([str(write(tmp_path / "z.csv", [rec(0, 0, 0, 1, 0, 0, 100)])), "--out", str(out)]) == 1
    mixed = [rec(0, 0, 0, 1, 2, 0, 100), rec(1, 1, 0, 1, 3, 0, 100)]
    assert rep.main([str(write(tmp_path / "m.csv", mixed)), "--out", str(out)]) == 1
    bad = rec(0, 0, 0, 1, 1, 0, 1000)
    bad[11] = 0  # c_tiles missing on a working block
    assert rep.main([str(write(tmp_path / "b.csv", [bad])), "--out", str(out)]) == 1
    flat = rec(0, 0, 0, 1, 1, 0, 1000)
    flat[8:14] = [5] * 6  # six equal clocks: zero duration (Codex D18d r2 #1)
    assert rep.main([str(write(tmp_path / "f.csv", [flat])), "--out", str(out)]) == 1
    back = [rec(0, 0, 0, 1, 2, 0, 1000), rec(1, 1, 1, 1, 2, 500, 400, False)]  # an exiting block leaves before it enters
    assert rep.main([str(write(tmp_path / "x.csv", back)), "--out", str(out)]) == 1
    short = tmp_path / "s.csv"
    short.write_text(",".join(COLS) + "\n0,0,0,0,1,1\n")  # a truncated row (Codex D18d r2 #3)
    assert rep.main([str(short), "--out", str(out)]) == 1
    swapped = [[1, *rec(0, 0, 0, 1, 1, 0, 1000)[1:]], [0, *rec(0, 0, 0, 1, 1, 2000, 3000)[1:]]]  # Codex q26 r2 #2
    assert rep.main([str(write(tmp_path / "w.csv", swapped, renumber=False)), "--out", str(out)]) == 1
    assert rep.main([str(good), "--out", str(out)]) == 0
