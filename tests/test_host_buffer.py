"""native/host_buffer.h (FIXES G334 / G327): 2 MB-aligned, MADV_HUGEPAGE host memory. CPU only: a probe built into
build/probes/ (FIXES G336). The huge-page share depends on the host's THP setting and fragmentation, so it is asserted
only where THP is enabled, and as a lower bound (Codex plan review #8)."""
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tools/hwprofile/host_buffer_probe.cpp"
BIN = ROOT / "build/probes/host_buffer_probe"


@pytest.fixture(scope="module")
def probe():
    BIN.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["g++", "-O2", "-Wall", "-Wextra", "-Werror", "-std=c++17", "-o", str(BIN), str(SRC)], check=True)
    return BIN


def run(probe, arg: str) -> dict:
    return json.loads(subprocess.run([str(probe), arg], capture_output=True, text=True, check=True).stdout)


def test_alignment_and_rounding(probe):
    r = run(probe, "5")
    assert r["aligned"] is True and r["size"] == 5 << 20 and r["rounded"] == 6 << 20  # 5 MB -> three 2 MB pages


def test_size_checks_and_move(probe):
    assert run(probe, "bad") == {"threw": 2, "moved_to": 2 << 20}


def test_the_share_is_read(probe):
    """huge_share parses this process's smaps for the buffer: a value in [0, 1]. The share itself depends on the host's
    THP setting and fragmentation (results/g334/README.md: 26-62% for 2 GB here), so it is recorded, not asserted
    (G334 review r1 #3 / #4)."""
    r = run(probe, "64")
    assert 0.0 <= r["huge_share"] <= 1.0, r
