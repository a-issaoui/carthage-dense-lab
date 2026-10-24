import csv

import pytest

from tools.check_ncu_kernel_gate import check


FIELDS = ["Kernel Name", "Metric Name", "Invocations", "Average"]


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_gate_pass_and_fail(tmp_path):
    path = tmp_path / "ncu.csv"
    write_rows(path, [{"Kernel Name": "weight_kernel", "Metric Name": "DRAM Throughput",
                       "Invocations": "56", "Average": "80.25"}])
    assert check(path, r"weight_kernel", 80.0)["pass"] is True
    assert check(path, r"weight_kernel", 81.0)["pass"] is False


def test_gate_rejects_ambiguous_or_missing_kernel(tmp_path):
    path = tmp_path / "ncu.csv"
    write_rows(path, [
        {"Kernel Name": "weight_kernel_a", "Metric Name": "DRAM Throughput", "Invocations": "1", "Average": "81"},
        {"Kernel Name": "weight_kernel_b", "Metric Name": "DRAM Throughput", "Invocations": "1", "Average": "82"},
    ])
    with pytest.raises(ValueError, match="exactly one"):
        check(path, r"weight_kernel", 80.0)
    with pytest.raises(ValueError, match="exactly one"):
        check(path, r"missing", 80.0)
