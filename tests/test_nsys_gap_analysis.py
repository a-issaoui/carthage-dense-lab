import sqlite3

import pytest

from tools.analyze_nsys_gaps import analyze, load_kernels


def make_trace(path, rows):
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
          start INTEGER NOT NULL, end INTEGER NOT NULL, streamId INTEGER NOT NULL,
          graphId INTEGER, graphNodeId INTEGER, shortName INTEGER, demangledName INTEGER);
        """
    )
    names = sorted({row[-1] for row in rows})
    ids = {name: i + 1 for i, name in enumerate(names)}
    con.executemany("INSERT INTO StringIds VALUES (?, ?)", [(i, n) for n, i in ids.items()])
    con.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(start, end, stream, 1, node, ids[name], ids[name]) for start, end, stream, node, name in rows],
    )
    con.commit()
    con.close()


def test_exact_gap_accounting(tmp_path):
    db = tmp_path / "trace.sqlite"
    make_trace(db, [
        (100, 120, 7, 1, "gemv"),
        (125, 135, 7, 2, "argmax_final_kernel"),
        (150, 180, 7, 1, "gemv"),
        (183, 193, 7, 2, "argmax_final_kernel"),
    ])
    report = analyze(load_kernels(db), "argmax_final_kernel")
    assert report["complete_tokens"] == 2
    assert report["kernels_per_token"] == [2, 2]
    assert report["covered_timeline"] == {
        "kernel_us": pytest.approx(0.070),
        "within_gap_us": pytest.approx(0.008),
        "inter_token_gap_us": pytest.approx(0.015),
        "total_us": pytest.approx(0.093),
        "kernel_fraction": pytest.approx(70 / 93),
        "within_gap_fraction": pytest.approx(8 / 93),
        "inter_token_gap_fraction": pytest.approx(15 / 93),
    }
    assert report["token_cycle_start_to_start"]["mean_us"] == pytest.approx(0.050)


def test_rejects_overlapping_or_multistream_traces(tmp_path):
    db = tmp_path / "overlap.sqlite"
    make_trace(db, [
        (100, 130, 7, 1, "gemv"),
        (120, 140, 8, 2, "argmax_final_kernel"),
    ])
    with pytest.raises(ValueError, match="streams"):
        analyze(load_kernels(db), "argmax_final_kernel")


def test_requires_complete_boundary(tmp_path):
    db = tmp_path / "partial.sqlite"
    make_trace(db, [(100, 130, 7, 1, "gemv")])
    with pytest.raises(ValueError, match="no complete token"):
        analyze(load_kernels(db), "argmax_final_kernel")


def test_default_boundary_prefers_fused_head():
    from tools.analyze_nsys_gaps import default_boundary
    assert default_boundary([{"name": "qgemv2_head_argmax_kernel<2, 8>"}, {"name": "x"}]) == "qgemv2_head_argmax"
    assert default_boundary([{"name": "argmax_final_kernel"}]) == "argmax_final_kernel"


def test_leading_fragment_is_dropped(tmp_path):
    db = tmp_path / "lead.sqlite"
    make_trace(db, [
        (90, 95, 7, 3, "tail_of_previous_token"),
        (96, 99, 7, 2, "argmax_final_kernel"),
        (100, 120, 7, 1, "gemv"),
        (121, 122, 7, 4, "norm"),
        (125, 135, 7, 2, "argmax_final_kernel"),
        (150, 180, 7, 1, "gemv"),
        (181, 182, 7, 4, "norm"),
        (183, 193, 7, 2, "argmax_final_kernel"),
    ])
    report = analyze(load_kernels(db), "argmax_final_kernel")
    assert report["complete_tokens"] == 2 and report["leading_kernels_dropped"] == 2
    assert report["kernels_per_token"] == [3, 3]
