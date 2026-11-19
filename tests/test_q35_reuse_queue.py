"""N35 KAT stage 6 P3 reuse queue (research/n5/results/n35/reuse/q35_reuse_queue.py): what is held without the GPU.
The conversation's turns, the predictions' arithmetic (the cost model at the levers' rates, held to the levers queue's
measured rows), the parsers (economics, stream rows, exactness, the noise floor, /proc), the worker's protocol against
a stand-in engine, and the dry run (every command built, every parser fed, a mismatch stopping the queue). The queue
itself takes the lock, the GPU and about 30 minutes, so it is not a test."""
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "research/n5/results/n35/reuse/q35_reuse_queue.py"


def _load():
    spec = importlib.util.spec_from_file_location("q35_reuse_queue", QUEUE)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


q = _load()
LEVERS = json.loads((q.levers.RESULTS / "q35_levers.json").read_text())
needs_model = pytest.mark.skipif(not q.p12.MODEL.exists(), reason="the KAT file's header is not on this host")


# ---- the conversation -----------------------------------------------------------------------------------------------
def test_the_turns_grow_by_800_rows_from_p12s_prompt_to_within_max_len():
    assert q.turn_rows(1) == 4031 and q.turn_rows(21) == 20031 and q.turn_rows(q.TURNS) == 24031
    assert q.turn_rows(q.TURNS) + q.ANSWER <= q.p12.MAX_LEN
    assert q.plan_fits(30813) == []
    assert any("corpus" in b for b in q.plan_fits(10_000))


def test_next_prompt_is_the_previous_prompt_its_answer_then_the_corpus():
    corpus = list(range(10_000))
    p, cur = q.first_prompt(corpus)
    assert p == corpus[:4031] and cur == 4031
    nxt, cur2 = q.next_prompt(p, [-1] * q.ANSWER, corpus, cur)
    assert len(nxt) == q.turn_rows(2) and nxt[:4031] == p and nxt[4031:4047] == [-1] * 16
    assert nxt[4047:] == corpus[4031:4031 + 784] and cur2 == 4031 + 784
    short, _ = q.next_prompt(p, [-1] * 3, corpus, cur)  # a shorter answer: still 800 rows added
    assert len(short) == q.turn_rows(2)
    with pytest.raises(ValueError):
        q.next_prompt(p, [], corpus, len(corpus) - 10)


def test_the_exactness_and_cold_turns_are_disjoint_and_cover_the_stated_contexts():
    assert not set(q.EXACT_TURNS) & set(q.COLD_TURNS)
    assert {q.turn_rows(t) for t in q.COLD_TURNS} >= {4031, 20031, 24031}
    assert len(q.EXACT_TURNS) >= 2 and 1 not in q.EXACT_TURNS  # a warm turn restores; turn 1 cannot


# ---- the predictions ------------------------------------------------------------------------------------------------
def test_lever_factor_interpolates_between_the_two_measured_contexts_and_clamps():
    pts = [(4096, 3.0), (24448, 2.0)]
    assert q.lever_factor(pts, 1000) == 3.0 and q.lever_factor(pts, 30000) == 2.0
    assert q.lever_factor(pts, (4096 + 24448) // 2) == pytest.approx(2.5, abs=1e-4)


@needs_model
def test_lever_rates_are_restored_after_use():
    m = q.model_inputs()
    before = dict(m["moe"].RATES)
    with q.lever_rates(m["moe"], 8000):
        assert m["moe"].RATES["attn_prefill_macs"][0] > before["attn_prefill_macs"][0]
        assert m["moe"].RATES["dn_step_us"][0] < before["dn_step_us"][0]
    assert m["moe"].RATES == before


@needs_model
def test_the_predictions_match_the_levers_measured_cold_rows_and_follow_the_reuse_rule():
    p = q.predictions(q.model_inputs(), LEVERS)
    for c in p["calibration_vs_levers_on"].values():
        assert abs(c["miss_pct"]) < 5  # the recalibrated model reproduces the ON arm's TTFT at both contexts
    t = p["turns"]
    assert t[0]["restore_point"] == 0 and t[0]["replay_rows"] == 4031
    for prev, row in zip(t, t[1:], strict=False):
        k = row["restore_point"]
        assert k % q.R == 0 and k <= prev["rows"] and prev["rows"] - k < q.R
        assert row["replay_rows"] == row["rows"] - k
        assert row["snapshots_published"] == len(range(k + q.R, row["rows"], q.R))
        assert row["warm_ttft_s"] < row["cold_ttft_s"]
    # the stated figures: 20,031 rows about 98 s cold against about 6.6 s warm; 24,031 about 124 s cold
    s = p["stated"]
    assert 85 < s["cold_ttft_s_at_20031"] < 110 and 4 < s["warm_ttft_s_at_20031"] < 10
    assert 110 < s["cold_ttft_s_at_24031"] < 135


# ---- the parsers ----------------------------------------------------------------------------------------------------
def _stats(**kw):
    s = dict.fromkeys(q.levers_stats_fields(), 0)
    s.update(kw)
    return s


def test_the_stats_fields_are_native_denses():
    sys.path.insert(0, str(ROOT))
    from runtime import native_dense
    assert q.levers_stats_fields() == native_dense.REUSE_STATS


def test_economics_takes_counters_as_deltas_and_levels_as_read():
    a = _stats(restores=3, published=10, restore_us=30_000, entries=10, evicted=1)
    b = _stats(restores=4, published=12, restore_us=41_000, entries=12, evicted=1, last_k=4608, last_rows=1023,
               ledger_bytes=12 * 2**20)
    e = q.economics(a, b)
    assert (e["restores"], e["published"], e["evicted"], e["restore_ms"]) == (1, 2, 0, 11.0)
    assert (e["entries"], e["last_k"], e["last_rows"], e["store_mib"]) == (12, 4608, 1023, 12.0)


def test_stream_row_reads_ttft_and_decode_and_refuses_bad_times():
    rep = {"t": [5.0, 5.05, 5.1], "tok": [1, 2, 3], "wall_s": 5.11,
           "stats": {"prefill_ms": 4900.0, "reused": 3584}}
    r = q.stream_row(rep)
    assert r["ttft_s"] == 5.0 and r["decode_tok_s"] == pytest.approx(20.0) and r["reused_rows"] == 3584
    with pytest.raises(ValueError):
        q.stream_row({**rep, "t": [5.0, 4.0, 6.0]})
    with pytest.raises(ValueError):
        q.stream_row({**rep, "t": [5.0], "tok": [1]})


@pytest.mark.parametrize("key", ["tok", "sha", "fnv", "digest"])
def test_exact_fails_on_any_key(key):
    w = {"tok": [1, 2, 3], "sha": "a", "fnv": "b", "digest": "c", "finite": True}
    c = dict(w)
    assert q.exact(w, c, q.EXACT_GEN)["equal"]
    c[key] = [1, 9, 3] if key == "tok" else "x"
    got = q.exact(w, c, q.EXACT_GEN)
    assert not got["equal"] and not got["keys"][key]
    assert got["first_divergence"] == (1 if key == "tok" else None)


def test_exact_fails_on_non_finite_logits():
    w = {"tok": [1], "sha": "a", "fnv": "b", "digest": "c", "finite": False}
    assert not q.exact(w, dict(w), q.EXACT_GEN)["equal"]


def test_the_floor_verdict_calls_a_reference_inside_the_widened_band_noise():
    v = q.floor_verdict([29.0, 29.2, 29.4], {"p12": 32.04, "off": 29.24})
    assert v["band"] == pytest.approx([28.6, 29.8])
    assert v["p12"]["verdict"] == "drift" and v["off"]["verdict"] == "noise"


def test_mem_status_parses_proc():
    st = "Name:\tx\nVmHWM:\t 20480 kB\nVmRSS:\t 10240 kB\n"
    mi = "MemTotal: 32000000 kB\nMemAvailable:    5242880 kB\n"
    assert q.mem_status(st, mi) == {"rss_mib": 10.0, "hwm_mib": 20.0, "mem_available_gib": 5.0}


# ---- the worker's protocol, against a stand-in engine ---------------------------------------------------------------
FAKE_CHILD = '''
import types
class NativeDense:
    def __init__(self, model, max_len):
        self.launch_env, self.vocab, self.align = {}, 10, 0
    def set_reuse(self, a): self.align = a
    def reuse_grid(self): return 512 if self.align else 0
    def reuse_stats(self): return {"restores": 0}
    def state_digest(self): return "d"
    def snapshot_list(self): return [(512, "f", 0, "i")]
    def stream(self, ids, n, on_token):
        for t in range(n):
            on_token(t)
        return n, {"prefill_ms": 1.0, "reused": 0}
    def close(self): pass
native_dense = types.SimpleNamespace(NativeDense=NativeDense)
def gen(eng, ids, steps):
    if not ids:
        raise RuntimeError("empty prompt")
    return {"error": None, "k": 0, "tok": [0] * steps, "sha": "s", "fnv": "f", "finite": True, "digest": "d",
            "stats": eng.reuse_stats()}
'''


def test_the_worker_answers_one_json_line_per_op(tmp_path, monkeypatch, capsys):
    child = tmp_path / "child.py"
    child.write_text(FAKE_CHILD)
    monkeypatch.setattr(q, "CHILD", child)
    ops = [{"op": "set_reuse", "align": 512}, {"op": "stream", "ids": [1, 2], "max_new": 3},
           {"op": "gen", "ids": [1], "steps": 2}, {"op": "gen", "ids": [], "steps": 2}, {"op": "snaps"}, {"op": "nope"}]
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(json.dumps(o) + "\n" for o in ops)))
    assert q.worker_main("m.cbin", 100) == 0
    out = [json.loads(ln) for ln in capsys.readouterr().out.splitlines()]
    assert out[0]["ready"] and out[1]["grid"] == 512
    assert out[2]["tok"] == [0, 1, 2] and len(out[2]["t"]) == 3 and out[2]["digest"] == "d" and "rss_mib" in out[2]["mem"]
    assert out[3]["tok"] == [0, 0] and out[3]["reuse"] == {"restores": 0} and "wall_s" in out[3]
    assert "empty prompt" in out[4]["error"]  # an engine error is a reply, the worker goes on
    assert out[5]["n"] == 1 and out[5]["pos"] == [512]
    assert "unknown op" in out[6]["error"]


# ---- the dry run ----------------------------------------------------------------------------------------------------
@needs_model
def test_the_dry_run_builds_every_command_and_feeds_every_parser(tmp_path):
    assert q.main(["--dry-run", "--scratch", str(tmp_path)]) == 0
    rec = json.loads((tmp_path / "dry_results" / "q35_reuse.json").read_text())
    assert rec["verdict"] == "done" and rec["misses"] == []
    assert [s["step"] for s in rec["steps"]] == q.STEPS
    assert len(rec["conv_warm"]["turns"]) == q.TURNS and rec["summary"]["replay_all_equal_calc"]
    assert all(x["equal"] for x in rec["cold"]["exact"]) and len(rec["cold"]["exact"]) == len(q.EXACT_TURNS)
    assert [x["turn"] for x in rec["cold"]["turns"]] == list(q.COLD_TURNS)
    assert rec["decode_floor"]["env"] == {"CARTHAGE_PA2": "0", "CARTHAGE_AS1": "0"}
    assert len(rec["decode_floor"]["rows"]) == q.FLOOR_ROWS
    tags = [c["tag"] for c in rec["commands"]]
    assert tags == ["gemv_cache", "conv_warm", "cold", "decode_floor"]
    assert "nice" not in rec["commands"][1]["cmd"] and rec["commands"][0]["cmd"][0] == "nice"
    assert len(json.loads((tmp_path / "prompts.json").read_text())) == q.TURNS
    text = (tmp_path / "dry_results" / "q35_reuse.json").read_text()
    assert "/home/" not in text and str(tmp_path) not in text
    assert (tmp_path / "dry_results" / "predictions.json").exists()


@needs_model
def test_a_mismatch_stops_the_queue_before_the_cold_timed_turns(tmp_path):
    assert q.main(["--dry-run", "--scratch", str(tmp_path), "--fake-mismatch", "13"]) == 5
    rec = json.loads((tmp_path / "dry_results" / "q35_reuse.json").read_text())
    assert rec["verdict"] == "mismatch" and "turn 13" in rec["mismatch"]
    assert [x["equal"] for x in rec["cold"]["exact"]] == [True, False]
    assert rec["cold"]["turns"] == [] and "decode_floor" not in rec
    assert not rec["cold"]["exact"][1]["keys"]["sha"] and rec["cold"]["exact"][1]["keys"]["tok"]


@needs_model
def test_a_refused_preflight_starts_nothing(tmp_path):
    assert q.main(["--dry-run", "--scratch", str(tmp_path), "--fake-refuse", "ram_gib=12.0"]) == 2
    rec = json.loads((tmp_path / "dry_results" / "q35_reuse.json").read_text())
    assert rec["verdict"] == "refused" and any("RAM" in b for b in rec["refused"]) and rec["commands"] == []
