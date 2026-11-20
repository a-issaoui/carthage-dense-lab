"""N5 G692: tools/row_timeline.py, where a task row's time goes (first token, decode, other server time, client and
tools), from the row's own record. CPU only."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import row_timeline as rt  # noqa: E402


def _turn(wall: float, ttft: float, tokens: int, tok_s: float) -> dict:
    return {"wall_s": wall, "ttft_server_s": ttft, "output_tokens": tokens, "decode_tok_s": tok_s}


def test_a_tasks_time_splits_into_first_token_decode_other_and_client():
    task = {"name": "a", "wall_s": 30.0, "success": True, "timeout": False,
            "turns": [_turn(10.0, 3.0, 120, 30.0), _turn(6.0, 1.0, 60, 20.0)]}
    s = rt.split(task)
    assert s["first_token_s"] == pytest.approx(4.0) and s["decode_s"] == pytest.approx(7.0)
    assert s["server_other_s"] == pytest.approx(5.0) and s["client_s"] == pytest.approx(14.0)
    assert s["first_token_s"] + s["decode_s"] + s["server_other_s"] + s["client_s"] == pytest.approx(task["wall_s"])


def test_a_turn_without_its_numbers_counts_as_other_server_time_and_is_reported():
    task = {"name": "a", "wall_s": 9.0, "success": False, "timeout": True,
            "turns": [{"wall_s": 5.0, "ttft_server_s": None, "output_tokens": None, "decode_tok_s": None}]}
    s = rt.split(task)
    assert (s["first_token_s"], s["decode_s"], s["server_other_s"], s["incomplete_turns"]) == (0.0, 0.0, 5.0, 1)


def test_the_slowest_turns_come_first_and_name_their_task():
    tasks = [{"name": "a", "wall_s": 20.0, "turns": [_turn(2.0, 1.0, 10, 10.0), _turn(9.0, 1.0, 10, 10.0)]},
             {"name": "b", "wall_s": 20.0, "turns": [_turn(5.0, 1.0, 10, 10.0)]}]
    assert [(t["task"], t["turn"], t["wall_s"]) for t in rt.slowest(tasks, 2)] == [("a", 1, 9.0), ("b", 0, 5.0)]


def test_the_row_total_is_the_sum_of_its_tasks():
    tasks = [{"name": n, "wall_s": 10.0, "turns": [_turn(4.0, 1.0, 20, 10.0)]} for n in "ab"]
    tot = rt.total([rt.split(t) for t in tasks])
    assert (tot["wall_s"], tot["first_token_s"], tot["decode_s"], tot["client_s"]) == (20.0, 2.0, 4.0, 12.0)


def test_tokens_of_a_cut_request_are_kept_and_a_request_without_wall_adds_no_parts():
    task = {"name": "a", "wall_s": 9.0, "turns": [
        {"wall_s": 5.0, "ttft_server_s": None, "output_tokens": 20, "decode_tok_s": None},
        {"wall_s": None, "ttft_server_s": 2.0, "output_tokens": 10, "decode_tok_s": 10.0}]}
    s = rt.split(task)
    assert (s["output_tokens"], s["incomplete_turns"], s["first_token_s"], s["server_other_s"]) == (30, 2, 0.0, 5.0)


def test_a_request_with_no_output_tokens_is_complete():
    s = rt.split({"name": "a", "wall_s": 4.0, "turns": [
        {"wall_s": 3.0, "ttft_server_s": 3.0, "output_tokens": 0, "decode_tok_s": None}]})
    assert (s["first_token_s"], s["decode_s"], s["incomplete_turns"]) == (3.0, 0.0, 0)


def test_an_empty_row_prints_without_a_share_line(tmp_path, capsys, monkeypatch):
    row = tmp_path / "row.json"
    row.write_text('{"tasks": []}')
    monkeypatch.setattr(sys, "argv", ["row_timeline.py", str(row)])
    rt.main()
    out = capsys.readouterr().out
    assert "share" not in out and "requests without numbers 0" in out


def test_a_negative_first_token_time_is_incomplete():
    s = rt.split({"name": "a", "wall_s": 2.0, "turns": [
        {"wall_s": 1.0, "ttft_server_s": -1.0, "output_tokens": 0, "decode_tok_s": None}]})
    assert (s["first_token_s"], s["server_other_s"], s["incomplete_turns"]) == (0.0, 1.0, 1)


def test_a_request_without_a_wall_is_not_ranked_and_a_bad_rate_is_incomplete():
    tasks = [{"name": "a", "wall_s": 9.0, "turns": [
        {"wall_s": None, "ttft_server_s": 1.0, "output_tokens": 5, "decode_tok_s": 5.0},
        {"wall_s": 5.0, "ttft_server_s": 1.0, "output_tokens": 10, "decode_tok_s": -2.0}]}]
    assert [t["turn"] for t in rt.slowest(tasks, 5)] == [1]
    s = rt.split(tasks[0])
    assert (s["decode_s"], s["server_other_s"], s["incomplete_turns"]) == (0.0, 5.0, 2)


def test_a_negative_count_is_refused(tmp_path, monkeypatch):
    row = tmp_path / "row.json"
    row.write_text('{"tasks": []}')
    monkeypatch.setattr(sys, "argv", ["row_timeline.py", str(row), "--slowest", "-1"])
    with pytest.raises(SystemExit):
        rt.main()
