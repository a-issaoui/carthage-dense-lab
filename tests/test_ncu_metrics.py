"""tools/ncu_metrics.py (N5 E41 / E45): only the requested metrics are read, units convert, and a missing metric or
kernel refuses. CPU only: a synthetic details CSV."""
import csv
import json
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
