"""tools/ncu_metrics.py (N5 E41 / E45): only the requested metrics are read, units convert, and a missing metric or
kernel refuses. CPU only: a synthetic details CSV."""
import csv
import json

import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import ncu_metrics  # noqa: E402

COLS = ["Kernel Name", "Grid Size", "Invocations", "Metric Name", "Metric Unit", "Average"]


def write(path: Path, rows: list[tuple]) -> Path:
    with path.open("w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(COLS)
        w.writerows(rows)
    return path


def test_requested_metrics_only_with_units(tmp_path):
    k = "void decode_tiled_quant_kernel<2>(...)"
    p = write(tmp_path / "d.csv", [
        (k, "(12, 1, 1)", "28", "gpu__time_duration.sum", "usecond", "10.31"),
        (k, "(12, 1, 1)", "28", "sm__cycles_active.max", "cycle", "14,210.00"),
        (k, "(12, 1, 1)", "28", "dram__bytes_read.sum", "Kbyte", "173.5"),
        (k, "(12, 1, 1)", "28", "DRAM Frequency", "Ghz", "5.97"),  # E41: not requested, never converted
    ])
    out = tmp_path / "o.json"
    assert ncu_metrics.main([str(p), "--kernel", "dt1=decode_tiled", "--metrics",
                             "gpu__time_duration.sum,sm__cycles_active.max,dram__bytes_read.sum", "--out", str(out)]) == 0
    d = json.loads(out.read_text())["dt1"]
    assert d == {"gpu__time_duration.sum": 10.31, "sm__cycles_active.max": 14210.0, "dram__bytes_read.sum": 173500.0,
                 "calls": 28, "grid": "(12, 1, 1)"}


def test_missing_metric_kernel_or_unit_refuses(tmp_path):
    k = "void kv1_quant_kernel<4>(...)"
    p = write(tmp_path / "d.csv", [(k, "(12, 1, 1)", "28", "gpu__time_duration.sum", "usecond", "7.89"),
                                   (k, "(12, 1, 1)", "28", "odd.metric", "furlong", "1")])
    out = tmp_path / "o.json"
    assert ncu_metrics.main([str(p), "--kernel", "kv1=kv1_quant", "--metrics", "gpu__time_duration.sum,x.sum",
                             "--out", str(out)]) == 1
    assert ncu_metrics.main([str(p), "--kernel", "dt1=decode_tiled", "--metrics", "gpu__time_duration.sum",
                             "--out", str(out)]) == 1
    assert ncu_metrics.main([str(p), "--kernel", "kv1=kv1_quant", "--metrics", "odd.metric", "--out", str(out)]) == 1
    assert not out.exists()


def test_a_ratio_of_two_metrics(tmp_path):
    k = "void decode_tiled_quant_kernel<2>(...)"
    p = write(tmp_path / "d.csv", [(k, "(12, 1, 1)", "28", "sm__cycles_active.max", "cycle", "12,000"),
                                   (k, "(12, 1, 1)", "28", "gpc__cycles_elapsed.max", "cycle", "15,000"),
                                   (k, "(12, 1, 1)", "28", "sm__ctas_launched.sum", "block", "0")])
    out = tmp_path / "o.json"
    assert ncu_metrics.main([str(p), "--kernel", "dt1=decode_tiled", "--metrics",
                             "sm__cycles_active.max,gpc__cycles_elapsed.max,sm__ctas_launched.sum",
                             "--ratio", "busy=sm__cycles_active.max/gpc__cycles_elapsed.max",
                             "--ratio", "z=gpc__cycles_elapsed.max/sm__ctas_launched.sum", "--out", str(out)]) == 0
    d = json.loads(out.read_text())["dt1"]
    assert d["busy"] == 0.8 and d["z"] is None
    assert ncu_metrics.main([str(p), "--kernel", "dt1=decode_tiled", "--metrics", "sm__cycles_active.max",
                             "--ratio", "r=sm__cycles_active.max/nope.max", "--out", str(tmp_path / "x.json")]) == 1


def test_a_failed_run_leaves_no_old_json_and_duplicates_refuse(tmp_path):
    """Codex q25 #1 / #4."""
    out = tmp_path / "o.json"
    out.write_text('{"dt1": {"gpu__time_duration.sum": 1.0}}')  # an earlier run's output
    p = write(tmp_path / "d.csv", [("void decode_tiled_quant_kernel<2>(...)", "(12, 1, 1)", "28", "gpu__time_duration.sum", "usecond", "10"),
                                   ("void decode_tiled_quant_kernel<4>(...)", "(12, 1, 1)", "36", "gpu__time_duration.sum", "usecond", "20")])
    assert ncu_metrics.main([str(p), "--kernel", "dt1=decode_tiled", "--metrics", "gpu__time_duration.sum", "--out", str(out)]) == 1
    assert not out.exists()
    assert ncu_metrics.main([str(p), "--kernel", "dt1=kernel<4>", "--metrics", "gpu__time_duration.sum", "--out", str(out)]) == 0


def test_all_reports_every_instantiation(tmp_path):
    """N5 A19: two template instantiations of one kernel are two keys, each read exactly."""
    p = write(tmp_path / "d.csv", [("void (anonymous namespace)::qgemv2_kernel<4, 2>(int)", "(24, 1, 1)", "57", "gpu__time_duration.sum", "usecond", "40"),
                                   ("void (anonymous namespace)::qgemv2_kernel<8, 1>(int)", "(8, 1, 1)", "28", "gpu__time_duration.sum", "usecond", "10")])
    out = tmp_path / "o.json"
    assert ncu_metrics.main([str(p), "--all", "--metrics", "gpu__time_duration.sum", "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert {k: v["gpu__time_duration.sum"] for k, v in d.items()} == {"qgemv2_kernel<4, 2>@(24,1,1)": 40.0, "qgemv2_kernel<8, 1>@(8,1,1)": 10.0}
    assert ncu_metrics.main([str(p), "--all", "--total", "--metrics", "gpu__time_duration.sum", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["_total"] == {"gpu__time_duration.sum": 40 * 57 + 10 * 28}
    with pytest.raises(SystemExit):  # neither --kernel nor --all: a usage error
        ncu_metrics.main([str(p), "--metrics", "gpu__time_duration.sum", "--out", str(out)])


def test_all_counts_each_kernel_once_and_refuses_an_empty_report(tmp_path):
    """Codex q31 #1 / #2: an overload's further metric rows add no key; an empty report writes no JSON."""
    a, b = "void k(int)", "void k(float)"
    p = write(tmp_path / "d.csv", [(a, "(1, 1, 1)", "2", "gpu__time_duration.sum", "usecond", "1"),
                                   (a, "(1, 1, 1)", "2", "dram__bytes_read.sum", "byte", "10"),
                                   (b, "(1, 1, 1)", "3", "gpu__time_duration.sum", "usecond", "2"),
                                   (b, "(1, 1, 1)", "3", "dram__bytes_read.sum", "byte", "20")])
    out = tmp_path / "o.json"
    assert ncu_metrics.main([str(p), "--all", "--total", "--metrics", "gpu__time_duration.sum,dram__bytes_read.sum",
                             "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert sorted(d) == ["_total", "k@(1,1,1)", "k@(1,1,1)#1"] and d["_total"]["dram__bytes_read.sum"] == 10 * 2 + 20 * 3
    empty = write(tmp_path / "e.csv", [])
    assert ncu_metrics.main([str(empty), "--all", "--total", "--metrics", "gpu__time_duration.sum", "--out", str(out)]) == 1
    assert not out.exists()


def test_all_keeps_one_instantiation_run_with_two_grids_apart(tmp_path):
    """N5 E50: the pair GEMV runs for gate / up and for q / k in one pass: two grids, two rows per metric."""
    k = "void qgemv2_pair_kernel<4, 2, 2, 0>(const int *)"
    p = write(tmp_path / "d.csv", [(k, "(140, 1, 1)", "28", "dram__bytes_read.sum", "byte", "100"),
                                   (k, "(24, 1, 1)", "28", "dram__bytes_read.sum", "byte", "10")])
    out = tmp_path / "o.json"
    assert ncu_metrics.main([str(p), "--all", "--total", "--metrics", "dram__bytes_read.sum", "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert sorted(d) == ["_total", "qgemv2_pair_kernel<4, 2, 2, 0>@(140,1,1)", "qgemv2_pair_kernel<4, 2, 2, 0>@(24,1,1)"]
    assert d["_total"]["dram__bytes_read.sum"] == (100 + 10) * 28


def test_all_refuses_a_configuration_without_the_requested_metrics(tmp_path):
    """Codex q32 #1 / #4: a configuration with only other metrics is incomplete, not absent; two block sizes refuse."""
    k = "void g(int)"
    p = write(tmp_path / "d.csv", [(k, "(2, 1, 1)", "1", "dram__bytes_read.sum", "byte", "1"),
                                   ("void h(int)", "(4, 1, 1)", "1", "Other Metric", "", "1")])
    out = tmp_path / "o.json"
    assert ncu_metrics.main([str(p), "--all", "--metrics", "dram__bytes_read.sum", "--out", str(out)]) == 1
    rows = [(k, "(2, 1, 1)", "1", "dram__bytes_read.sum", "byte", "1")]
    two = tmp_path / "b.csv"
    with two.open("w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(COLS + ["Block Size"])
        w.writerow(list(rows[0]) + ["(256, 1, 1)"])
        w.writerow([k, "(2, 1, 1)", "1", "gpu__time_duration.sum", "usecond", "1", "(128, 1, 1)"])
    assert ncu_metrics.main([str(two), "--all", "--metrics", "dram__bytes_read.sum", "--out", str(out)]) == 1
