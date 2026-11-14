"""N5 G274 queue 66 (research/n5/gpu_queue66.sh): research/n5/results/g274/q66/q66_verdict.py on synthetic records of
the exact shapes the queue produces (G292 / G293's lesson). CPU only."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "research/n5/results/g274/q66/q66_verdict.py"
spec = importlib.util.spec_from_file_location("q66_verdict", P)
assert spec and spec.loader
v = importlib.util.module_from_spec(spec)
sys.modules["q66_verdict"] = v
spec.loader.exec_module(v)

KNOBS = 'BPTS knobs: {"kv": "fp16", "family": "none", "max_len": 10240}'


def h(x: str) -> str:  # a token label -> a real-shaped tokens_sha256 (64 hex)
    return hashlib.sha256(x.encode()).hexdigest()


def sess(path: Path, arm: str | None, ttft=(16.0, 46.0, 65.0), tok=("a", "b", "c"), rc=0, reqs=None, raw=False) -> Path:
    err = KNOBS + "\n" + (f"BPTS prefill attention: {arm}\n" if arm else "") + "carthage: GEMV PF ...\n"
    reqs = reqs or v.REQS
    cases = [{"prompt_tokens": p, "n_tokens": n, "tokens_sha256": t if raw else h(t), "ttft_s": s}
             for (p, n), t, s in zip(reqs, tok, ttft, strict=False)]
    path.write_text(json.dumps({"rc": rc, "cases": cases, "stderr": err}))
    return path


# --- attn --------------------------------------------------------------------------------------------------------------

def test_attn_reads_a_session_record_stderr_string(tmp_path):
    assert v.cmd_attn("pa2", [str(sess(tmp_path / "a.json", "pa2"))]) == 0
    assert v.cmd_attn("pa1", [str(sess(tmp_path / "b.json", "pa2"))]) == 1


def test_attn_reads_plain_text_logs(tmp_path):
    (tmp_path / "x.err").write_text(KNOBS + "\nBPTS prefill attention: pa2\n")
    (tmp_path / "driver.log").write_text("BPTS prefill attention: pa2\nother\n")
    assert v.cmd_attn("pa2", [str(tmp_path / "x.err"), str(tmp_path / "driver.log")]) == 0


@pytest.mark.parametrize("content", [None, "no line here\n", '{"rc": 0}', "[1, 2]"])
def test_attn_fails_closed(tmp_path, content):
    f = tmp_path / ("r.json" if content and content[:1] in "{[" else "r.err")
    if content is not None:
        f.write_text(content)
    assert v.cmd_attn("pa2", [str(f)]) == 1


def test_attn_mixed_values_fail(tmp_path):
    (tmp_path / "x.err").write_text("BPTS prefill attention: pa2\nBPTS prefill attention: pa1\n")
    assert v.cmd_attn("pa2", [str(tmp_path / "x.err")]) == 1
    assert v.cmd_attn("pa2-kv8", [str(tmp_path / "x.err")]) == 1  # KV8V's value is not pa2


# --- ttft --------------------------------------------------------------------------------------------------------------

def ab(tmp_path: Path, pa2_ttft=(11.9, 28.0, 37.5), pa1_tok=("a", "b", "c"), pa2_tok=("x", "y", "z"), skip=None,
       pa2_arm="pa2") -> tuple[Path, Path]:
    d = tmp_path / "ab"
    d.mkdir()
    ref = sess(tmp_path / "ref.json", None)
    for r in range(1, v.ROUNDS + 1):
        sess(d / f"pa1_r{r}.json", "pa1", ttft=(16.4 + r / 100, 46.4, 65.5), tok=pa1_tok)
        if (r, "pa2") != skip:
            sess(d / f"pa2_r{r}.json", pa2_arm, ttft=tuple(x + r / 100 for x in pa2_ttft), tok=pa2_tok)
    return d, ref


def test_ttft_passes_on_the_predicted_gain(tmp_path):
    d, ref = ab(tmp_path)
    assert v.cmd_ttft(str(d), str(tmp_path / "v.json"), str(ref)) == 0
    rec = json.loads((tmp_path / "v.json").read_text())
    assert rec["passes"] and [x["prompt_tokens"] for x in rec["lengths"]] == [3952, 8048, 9900]
    assert all(x["model_within_15pct"] for x in rec["lengths"])


def test_ttft_gain_below_15_percent_fails(tmp_path):
    d, ref = ab(tmp_path, pa2_ttft=(14.5, 40.0, 55.0))  # x0.88 at 3,952: faster, but not the 15% the flip needs
    assert v.cmd_ttft(str(d), str(tmp_path / "v.json"), str(ref)) == 1


def test_ttft_regression_at_any_length_fails(tmp_path):
    d, ref = ab(tmp_path, pa2_ttft=(11.9, 28.0, 70.0))
    assert v.cmd_ttft(str(d), str(tmp_path / "v.json"), str(ref)) == 1


def test_ttft_disturbed_row_fails(tmp_path):
    d, ref = ab(tmp_path)
    (d / "pa2_r3.json.disturbed").touch()
    assert v.cmd_ttft(str(d), str(tmp_path / "v.json"), str(ref)) == 1


def test_ttft_pa1_tokens_must_match_the_reference(tmp_path):
    d, ref = ab(tmp_path, pa1_tok=("a", "b", "DIFF"))
    assert v.cmd_ttft(str(d), str(tmp_path / "v.json"), str(ref)) == 2


def test_ttft_pa2_must_be_deterministic(tmp_path):
    d, ref = ab(tmp_path)
    sess(d / "pa2_r4.json", "pa2", ttft=(11.9, 28.0, 37.5), tok=("x", "y", "OTHER"))
    assert v.cmd_ttft(str(d), str(tmp_path / "v.json"), str(ref)) == 2


def test_ttft_wrong_startup_line_is_inexact(tmp_path):
    d, ref = ab(tmp_path, pa2_arm="pa1")
    assert v.cmd_ttft(str(d), str(tmp_path / "v.json"), str(ref)) == 2


def test_ttft_wrong_request_shape_is_inexact(tmp_path):  # G292: one request vs the three-request reference
    d, ref = ab(tmp_path)
    sess(d / "pa2_r2.json", "pa2", ttft=(11.9,), tok=("x",), reqs=[(3952, 128)])
    assert v.cmd_ttft(str(d), str(tmp_path / "v.json"), str(ref)) == 2


def test_ttft_missing_round_exits_2(tmp_path, capsys):  # Codex q66 r1 #4: malformed = 2, the queue's stop code
    d, ref = ab(tmp_path, skip=(5, "pa2"))
    assert v.main(["ttft", str(d), str(tmp_path / "v.json"), str(ref)]) == 2
    assert "rounds" in capsys.readouterr().err


def test_ttft_reference_shape_exits_2(tmp_path):
    d, ref = ab(tmp_path)
    sess(ref, None, ttft=(16.0,), tok=("a",), reqs=[(3952, 128)])
    assert v.main(["ttft", str(d), str(tmp_path / "v.json"), str(ref)]) == 2


@pytest.mark.parametrize("bad", ["{not json", '{"rc": 0, "cases": [{"prompt_tokens": 3952}], "stderr": ""}', "[]"])
def test_ttft_malformed_record_exits_2(tmp_path, bad):
    d, ref = ab(tmp_path)
    (d / "pa2_r2.json").write_text(bad)
    assert v.main(["ttft", str(d), str(tmp_path / "v.json"), str(ref)]) == 2


def test_ttft_record_without_ttft_exits_2(tmp_path):
    d, ref = ab(tmp_path)
    rec = json.loads((d / "pa2_r3.json").read_text())
    rec["cases"][1]["ttft_s"] = None
    (d / "pa2_r3.json").write_text(json.dumps(rec))
    assert v.main(["ttft", str(d), str(tmp_path / "v.json"), str(ref)]) == 2


# --- same-nll ----------------------------------------------------------------------------------------------------------

def jl(path: Path, rows: list[list[float]]) -> Path:
    path.write_text("".join(json.dumps({"nll": r, "argmax": [1] * len(r)}) + "\n" for r in rows))
    return path


def test_same_nll_compares_the_first_windows_exactly(tmp_path):
    ref = jl(tmp_path / "ref.jsonl", [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    assert v.same_nll(jl(tmp_path / "a.jsonl", [[1.0, 2.0], [3.0, 4.0]]), ref, 2)[1]
    assert not v.same_nll(jl(tmp_path / "b.jsonl", [[1.0, 2.0], [3.0, 4.0000001]]), ref, 2)[1]


def test_same_nll_needs_n_windows_on_both_sides(tmp_path):
    ref = jl(tmp_path / "ref.jsonl", [[1.0], [2.0]])
    assert not v.same_nll(jl(tmp_path / "a.jsonl", [[1.0]]), ref, 2)[1]  # a short run
    assert not v.same_nll(ref, ref, 0)[1]


def test_same_nll_compares_complete_rows(tmp_path):  # Codex q66 r1 #3: identical nll, other fields differ -> fail
    ref = jl(tmp_path / "ref.jsonl", [[1.0, 2.0]])
    other_argmax = tmp_path / "a.jsonl"
    other_argmax.write_text(json.dumps({"nll": [1.0, 2.0], "argmax": [1, 2]}) + "\n")
    extra = tmp_path / "b.jsonl"
    extra.write_text(json.dumps({"nll": [1.0, 2.0], "argmax": [1, 1], "t_ms": 5}) + "\n")
    assert not v.same_nll(other_argmax, ref, 1)[1]
    assert not v.same_nll(extra, ref, 1)[1]
    assert v.EXCLUDED_FIELDS == ()  # a real q63 row has exactly nll + argmax: nothing legitimately differs


@pytest.mark.parametrize("bad", ["{not json\n", "[1, 2]\n", '{"argmax": [1]}\n'])
def test_same_nll_malformed_exits_2(tmp_path, bad):
    ref = jl(tmp_path / "ref.jsonl", [[1.0]])
    (tmp_path / "a.jsonl").write_text(bad)
    assert v.main(["same-nll", str(tmp_path / "a.jsonl"), str(ref), "1"]) == 2


# --- tokens_sha256 shape (Codex q66 r3 #1) -----------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [None, "", "abc", "A" * 64, "0" * 63, 7])
def test_ttft_bad_token_hash_in_a_row_exits_2(tmp_path, bad):
    d, ref = ab(tmp_path)
    rec = json.loads((d / "pa2_r2.json").read_text())
    rec["cases"][0]["tokens_sha256"] = bad
    (d / "pa2_r2.json").write_text(json.dumps(rec))
    assert v.main(["ttft", str(d), str(tmp_path / "v.json"), str(ref)]) == 2


@pytest.mark.parametrize("bad", [None, "", "x" * 64])
def test_ttft_bad_token_hash_in_the_reference_exits_2(tmp_path, bad):
    d, ref = ab(tmp_path)
    sess(ref, None, tok=(bad, h("b"), h("c")), raw=True)
    assert v.main(["ttft", str(d), str(tmp_path / "v.json"), str(ref)]) == 2


# --- same-nll byte for byte (Codex q66 r3 #3) --------------------------------------------------------------------------

@pytest.mark.parametrize("line", ['{"argmax": [1, 1], "nll": [1.0, 2.0]}', '{"nll": [1.00, 2.0], "argmax": [1, 1]}',
                                  '{"nll": [1.0, 2.0],  "argmax": [1, 1]}'])
def test_same_nll_is_byte_for_byte(tmp_path, line):  # key order, 1.0 vs 1.00, spacing: equal JSON, other bytes -> fail
    ref = tmp_path / "ref.jsonl"
    ref.write_text('{"nll": [1.0, 2.0], "argmax": [1, 1]}\n')
    (tmp_path / "a.jsonl").write_text(line + "\n")
    assert json.loads(line) == json.loads(ref.read_text())
    assert v.main(["same-nll", str(tmp_path / "a.jsonl"), str(ref), "1"]) == 1
    assert v.main(["same-nll", str(ref), str(ref), "1"]) == 0


# --- the timed rows' foreign CPU, per second (Codex q66 r1 #1, r2 #2, r3 #2) ------------------------------------------

def fake_proc(root: Path, procs: dict[int, tuple[int, int, int, int, int]], busy: int) -> Path:
    """procs: pid -> (ppid, utime, stime, cutime, cstime) in a /proc-shaped tree; busy = /proc/stat's busy jiffies."""
    root.mkdir(exist_ok=True)
    (root / "stat").write_text(f"cpu  {busy} 0 0 999999 0 0 0 0 0 0\ncpu0 1 0 0 0 0 0 0 0 0 0\n")
    for pid, (ppid, u, s, cu, cs) in procs.items():
        (root / str(pid)).mkdir(exist_ok=True)
        f = ["S", ppid] + [0] * 9 + [u, s, cu, cs] + [0] * 20  # fields 3.. after "pid (comm)"
        (root / str(pid) / "stat").write_text(f"{pid} (a b) c) " + " ".join(map(str, f)) + "\n")
    return root


def test_sample_counts_the_tree_and_not_the_rest(tmp_path):
    proc = fake_proc(tmp_path / "proc", {10: (1, 5, 5, 100, 0), 11: (10, 7, 3, 0, 0), 12: (11, 1, 1, 0, 0),
                                         20: (1, 500, 500, 0, 0)}, busy=4321)
    busy, own = v.sample_once(10, proc)
    assert busy == 4321
    assert own == (5 + 5 + 100) + (7 + 3) + (1 + 1)  # root incl. its waited children, every live descendant, not pid 20


def samples(rows: list[tuple[float, int, int]]) -> str:
    return "".join(f"{t} {b} {o}\n" for t, b, o in rows)


def series(base_cores: float, row: list[float], hz: int = 100, t_row: float = 10.0) -> str:
    """10 s of baseline at base_cores, then one sample per second with the given foreign cores per second."""
    t, b, rows = 0.0, 0, []
    for _ in range(11):
        rows.append((t, int(b), 0))
        t += 1
        b += base_cores * hz
    rows.pop()
    t, b = t_row, rows[-1][1] + base_cores * hz
    for c in row:
        rows.append((t, int(b), 0))
        t += 1
        b += c * hz
    rows.append((t, int(b), 0))
    return samples(rows)


def burst(tmp_path, text: str, t0: float = 10.0, t1: float | None = None) -> int:
    f = tmp_path / "s.cpu"
    f.write_text(text)
    t1 = t1 if t1 is not None else float(text.strip().splitlines()[-1].split()[0])
    return v.main(["burst", str(f), str(t0), str(t1)])


def test_burst_quiet_row_passes(tmp_path):
    assert burst(tmp_path, series(0.15, [0.2] * 100)) == 0


def test_burst_short_8_core_burst_in_a_long_row_is_disturbed(tmp_path):
    row = [0.15] * 100
    row[10:20] = [8.0] * 10  # the row average stays at 0.93 < base + 1: the r1 rule missed it (Codex r3 #2)
    assert sum(row) / len(row) < 0.15 + 1
    assert burst(tmp_path, series(0.15, row)) == 1


def test_burst_two_second_window(tmp_path):
    row = [0.1] * 30
    row[5] = 2.0  # one second at 2 cores: the 2 s window mean 1.05 < base 0.1 + 1
    assert burst(tmp_path, series(0.1, row)) == 0
    row[6] = 2.0  # two seconds: 2.0 >= 1.1
    assert burst(tmp_path, series(0.1, row)) == 1


def test_burst_subtracts_own_cpu(tmp_path):
    rows = [(float(t), t * 1000, t * 990) for t in range(0, 40)]  # 10 busy cores, 9.9 of them the row's own
    assert burst(tmp_path, samples(rows)) == 0


def test_burst_needs_an_idle_baseline(tmp_path):
    assert burst(tmp_path, series(4.0, [4.0] * 30)) == 1


@pytest.mark.parametrize("text", ["", "1 2\n", "0 0 0\n1 100 0\n"])
def test_burst_malformed_exits_2(tmp_path, text):
    assert burst(tmp_path, text, t1=20.0) == 2


def test_burst_sampler_gap_exits_2(tmp_path):
    text = series(0.1, [0.1] * 30).splitlines()
    del text[20:25]  # the sampler stalled for 5 s: the row is not observed, fail closed
    assert burst(tmp_path, "\n".join(text) + "\n") == 2


def test_sampler_stops_on_its_stop_file_and_never_outlives_its_root(tmp_path):  # an orphaned sampler (dry run, r3)
    import os
    import subprocess
    import time
    stop = tmp_path / "stop"
    p = subprocess.Popen([sys.executable, str(P), "sample", str(tmp_path / "a.cpu"), str(os.getpid()), str(stop)])
    time.sleep(2.5)
    stop.touch()
    assert p.wait(timeout=5) == 0
    assert len((tmp_path / "a.cpu").read_text().splitlines()) >= 2
    gone = subprocess.Popen(["true"])
    gone.wait()  # a root pid that no longer exists
    q = subprocess.Popen([sys.executable, str(P), "sample", str(tmp_path / "b.cpu"), str(gone.pid), str(stop) + "x"])
    assert q.wait(timeout=5) == 0
