"""N35 P12, the timed-trace queue of the real KAT file (research/n5/results/n35/p12/q35_p12_queue.py): what is held
without the GPU. The parsers of what nsys, the session and the bench print, the launch-and-sync arithmetic, the 15%
miss rule, the preflight's refusals, the scrub of the committed record, and the dry run: every step's command built
and every parser fed, with no process started. The queue itself takes the lock, the GPU and about half an hour, so
it is not a test."""
import importlib.util
import json
import statistics
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P12 = ROOT / "research/n5/results/n35/p12"
RECORD = ROOT / "research/n5/results/n35/decode_model/q35_decode_prediction_p1.json"


def _load():
    spec = importlib.util.spec_from_file_location("q35_p12_queue", P12 / "q35_p12_queue.py")
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


q = _load()

API_CSV = """Generating SQLite file trace.sqlite from trace.nsys-rep
Processing [==========================================================100%]
Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
61.0,900000,1006,894.6,800.0,700,9000,90.1,cudaLaunchKernel_v7000
20.0,300000,41,7317.0,7000.0,6000,9000,300.0,cudaEventSynchronize_v7000
10.0,150000,1,150000.0,150000.0,150000,150000,0.0,cudaStreamSynchronize_v7000
9.0,130000,90,1444.4,1400.0,1000,2000,100.0,cudaMemcpyAsync_v7000
"""
KERN_CSV = """Processing [==========================================================100%]
Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
70.0,7000000,1000,7000.0,7000.0,6000,9000,10.0,"void carthage::qgemv2_pair<int=4>(float const *, int)"
30.0,3000000,6,500000.0,500000.0,400000,600000,10.0,carthage::<unnamed>::argmax_final_kernel(int)
"""


def test_the_prediction_is_the_regenerated_record():
    """G541: the queue's counts are read from the record the generator writes, and that record is the cost model's
    form measured on the tiny model (24 per layer + 6; + 6 launches and one event wait per layer holding a block)."""
    r = json.loads(RECORD.read_text())["launches_and_syncs"]
    assert r["decode_token_no_resident_block"]["launches"] == 966 == 24 * 40 + 6
    assert r["decode_token_every_layer_resident"] == {"launches": 1206, "syncs": 80}
    assert r["per_layer_holding_a_resident_block"] == {"launches": 6, "syncs": 1}
    assert r["prefill_pass_20_rows"]["launches"] == 1414
    p = q.predictions()
    assert p["token"]["launches"] == 966 and p["token_every_layer"]["launches"] == 1206
    assert p["token"]["event_syncs"] == 41 and p["token"]["stream_syncs"] == 1  # the engine's staging wait, P11
    assert p["prefill_20"]["launches"] == 1414
    assert p["tok_s"]["4096"]["plan"] == {"central": 32.3, "range": [29.8, 39.5]}
    assert p["tok_s"]["24576"]["plan"] == {"central": 29.2, "range": [27.1, 35.8]}
    assert p["tok_s"]["4096"]["restated_range"] == [27.5, 36.7] and p["tok_s"]["24576"]["restated_range"] == [25.2, 36.7]
    assert p["vram_fit_mib"] == 3545.9 and p["fit_room_mib"] == 1690


def test_nsys_csv_parsers_skip_the_progress_lines_and_the_version_suffix():
    api = q.api_counts(API_CSV)
    assert api["cudaLaunchKernel"] == 1006 and api["cudaEventSynchronize"] == 41 and api["cudaStreamSynchronize"] == 1
    assert q.kernel_instances(KERN_CSV) == {"qgemv2_pair": 1000, "argmax_final_kernel": 6}
    c = q.counts(API_CSV, KERN_CSV)
    assert c == {"launches": 1006, "kernel_instances": 1006, "event_syncs": 41, "stream_syncs": 1, "memcpy_async": 90}
    with pytest.raises(ValueError, match="no CSV header"):
        q.api_counts("Processing...\nnothing\n")
    with pytest.raises(ValueError, match="cudaLaunchKernel"):
        q.counts("Time (%),Total Time (ns),Num Calls,Name\n1,1,3,cudaMalloc\n", KERN_CSV)
    none = q.counts("Time (%),Total Time (ns),Num Calls,Name\n1,1,3,cudaMalloc\n", "", allow_none=True)
    assert none["launches"] == 0 and none["kernel_instances"] == 0  # a cached load launches nothing (P11)


# the tiny model's load on a cold GEMV cache (tests/test_native_driver_p12.py traces it: 730 launches, 532 waits)
TUNE_COLD = "".join(f"carthage: GEMV W{b} {n} x 256 (group 128){band}: rule 4.35 us (timed)\n"
                    for band in ("", ", 5-7 rows") for b, n in ((4, 96), (4, 128), (4, 256), (8, 128)))


def test_the_gemv_tuning_a_load_issues():
    """nsys_counts.gemv_tune_calc [calc]: per timed shape of I instances 10 x I x 8 + 3 x I x 22 launches, 70 + 63
    event waits, 2 stream syncs; a cached line adds nothing."""
    inst = {"4:256:256:128": 2}
    c = q.gemv_tune_calc(TUNE_COLD, inst)
    assert (c["launches"], c["event_syncs"], c["stream_syncs"], c["memset_async"]) == (730, 532, 8, 3)
    assert c["timed_shapes"] == 4 and c["timed_band8_shapes"] == 4 and len(c["instances_assumed"]) == 3
    cached = q.gemv_tune_calc(TUNE_COLD.replace("(timed)", "(cached)"))
    assert cached["launches"] == cached["event_syncs"] == cached["stream_syncs"] == 0 and cached["cached_lines"] == 8
    # a timing that failed midway (kernels/carthage_qlinear.cu: "timing failed: the rules decide") launched candidates:
    # it counts as tuned (its launches an upper bound), never as cached
    failed = q.gemv_tune_calc("carthage: GEMV W4 96 x 256 (group 128): rule 0.00 us (timing failed: the rules decide)\n"
                              "carthage: GEMV W4 96 x 256 (group 128), 5-7 rows: rule 0.00 us (timing failed: the rules "
                              "decide)\n")
    assert failed["timed_shapes"] == 1 and failed["timed_band8_shapes"] == 1 and failed["failed_shapes"] == 2
    assert failed["cached_lines"] == 0 and failed["launches"] == 146


def test_counts_by_difference_and_how_resident_blocks_enter():
    base = {"launches": 100, "kernel_instances": 100, "event_syncs": 3, "stream_syncs": 2, "memcpy_async": 7}

    def run(tokens, per):
        return {k: base[k] + tokens * per.get(k, 0) for k in base}
    none = {"launches": 966, "kernel_instances": 966, "event_syncs": 41, "stream_syncs": 1}
    t = q.per_token(run(9, none), run(33, none), 24)
    assert t["launches"] == 966 and t["event_syncs"] == 41 and t["stream_syncs"] == 1
    p = q.predictions()
    r = q.resident_rule(t, p)
    assert r["layers_holding_blocks"] == 0 and r["consistent"] and r["predicted_launches"] == 966
    six = {"launches": 966 + 36, "kernel_instances": 966 + 36, "event_syncs": 47, "stream_syncs": 1}
    r = q.resident_rule(q.per_token(run(9, six), run(33, six), 24), p)
    assert r["layers_holding_blocks"] == 6 and r["consistent"] and r["predicted_launches"] == 1002
    odd = {"launches": 966 + 20, "kernel_instances": 966 + 20, "event_syncs": 47, "stream_syncs": 1}
    assert not q.resident_rule(q.per_token(run(9, odd), run(33, odd), 24), p)["consistent"]
    with pytest.raises(ValueError, match="more tokens"):
        q.per_token(run(33, none), run(9, none), 0)


def test_the_miss_rule_is_fifteen_percent_of_the_prediction():
    assert q.miss(100.0, 115.0)["miss"] is False and q.miss(100.0, 115.1)["miss"] is True
    assert q.miss(100.0, 85.0)["miss"] is False and q.miss(100.0, 84.9)["miss"] is True
    m = q.miss(32.3, 29.2)
    assert m == {"predicted": 32.3, "measured": 29.2, "miss_pct": -9.6, "miss": False}
    assert q.miss(966, 966)["miss_pct"] == 0.0
    with pytest.raises(ValueError):
        q.miss(0.0, 1.0)


def test_a_session_line_gives_ttft_tok_s_and_the_per_token_times():
    t = [2.0 + 0.03 * i for i in range(129)]
    r = q.row_stats({"rep": -1, "prompt": -1, "t": t, "tok": list(range(129))}, prompt_rows=4032)
    assert r["ttft_s"] == 2.0 and r["decoded_tokens"] == 128 and r["tok_s"] == pytest.approx(33.33, abs=0.01)
    assert r["token_ms"]["median"] == pytest.approx(30.0, abs=1e-6) and r["context"] == [4033, 4160]
    assert r["halves_tok_s"][0] == pytest.approx(r["halves_tok_s"][1], rel=1e-6)
    with pytest.raises(ValueError, match="2 tokens"):
        q.row_stats({"t": [1.0], "tok": [5]}, prompt_rows=12)
    with pytest.raises(ValueError, match="not increasing"):
        q.row_stats({"t": [1.0, 0.5, 2.0], "tok": [5, 6, 7]}, prompt_rows=12)


def test_the_noise_floor_is_the_spread_of_repeat_rows():
    n = q.noise_floor([30.0, 31.0, 29.0, 30.5, 30.0])
    assert n["n"] == 5 and n["median"] == 30.0 and n["spread_pct"] == pytest.approx(6.67, abs=0.01)
    with pytest.raises(ValueError):
        q.noise_floor([30.0])


def test_the_engine_lines_on_stderr():
    err = ("NE1: 1348 expert blocks (2148.4 MiB) resident over 6 layers\n"
           "MoE decode: 48.2 ms/token = GPU work before each MoE layer's sync 9.5 + CPU experts 30.9 + the rest 7.8 "
           "(40 MoE sub-blocks/token)\n"
           "NE1: 17040 routed experts served from the cache, 40960 picks, 420 uploads\n")
    assert q.ne1_load(err) == {"blocks": 1348, "mib": 2148.4, "layers": 6}
    assert q.ne1_counters(err) == {"hits": 17040, "picks": 40960, "uploads": 420, "hit_share": pytest.approx(0.416, abs=1e-3)}
    assert q.moe_prof(err) == {"token_ms": 48.2, "gpu_before_sync_ms": 9.5, "cpu_experts_ms": 30.9, "rest_ms": 7.8,
                               "sub_blocks": 40.0}
    assert q.ne1_load("") is None and q.ne1_counters("x") is None and q.moe_prof("") is None
    two = ("MoE decode: 1.250 ms/token = GPU work before each MoE layer's sync 0.500 + CPU experts 0.760 + the rest "
           "-0.010 (3 MoE sub-blocks/token)\nx\nMoE decode: 2.000 ms/token = GPU work before each MoE layer's\n sync "
           "1.000 + CPU experts 0.500 + the rest 0.500 (3 MoE sub-blocks/token)\n")
    got = q.moe_profs(two)
    assert [g["token_ms"] for g in got] == [1.25, 2.0] and got[0]["rest_ms"] == -0.01 and q.moe_prof(two) == got[0]


def _probe(**kw):
    ok = {"lock_held": True, "binary": (True, "fresh"), "nsys": "/usr/local/cuda/bin/nsys", "model_bytes": 18772584960,
          "ram_gib": 25.0, "disk_gb": 100.0, "gpu_pids": [], "prompt_ids": 30813}
    return {**ok, **kw}


def test_the_preflight_refuses_each_condition_by_name():
    assert q.preflight(_probe()) == []
    cases = {"lock": {"lock_held": False}, "stamp": {"binary": (False, "source changed since the build")},
             "nsys": {"nsys": None}, "kat-dev.cbin": {"model_bytes": None}, "19 GiB": {"ram_gib": 18.9},
             "20 GB": {"disk_gb": 19.9}, "GPU": {"gpu_pids": [4242]}, "prompt": {"prompt_ids": 100}}
    for word, kw in cases.items():
        bad = q.preflight(_probe(**kw))
        assert len(bad) == 1 and word in bad[0], (word, bad)
    assert q.preflight(_probe(ram_gib=19.0, disk_gb=20.0)) == []  # the bounds are inclusive
    assert q.preflight(_probe(gpu_pids=None)) != []  # a failed probe is not an idle GPU
    assert len(q.preflight(_probe(lock_held=False, nsys=None, ram_gib=1.0))) == 3


def test_the_scrub_leaves_no_home_path_key_or_address(tmp_path):
    s = tmp_path / "scr"
    rec = {"cmd": [f"{q.ROOT}/build/carthage-native", f"{s}/nsys_a.nsys-rep"], "note": f"see {Path.home()}/x and me@example.org",
           str(s): 1}
    out = q.scrub(rec, s)
    assert out == {"cmd": ["<repo-root>/build/carthage-native", "<scratch>/nsys_a.nsys-rep"], "note": "see <home>/x and <email>",
                   "<scratch>": 1}
    q.assert_clean(json.dumps(out))
    for leak in ("/home/someone/x", "a.b@c.io", "hf_" + "a" * 30, "sk-" + "B" * 24):
        with pytest.raises(ValueError, match="scrub"):
            q.assert_clean(json.dumps({"x": leak}))


def test_the_budget_is_stated_and_under_an_hour():
    b = q.BUDGET_MIN
    assert set(b) == {s for s, _ in q.STEPS} and sum(b.values()) <= 60
    assert [s for s, _ in q.STEPS][0] == "preflight" and [s for s, _ in q.STEPS][-1] == "verdict"


def test_the_prompts_are_real_ids_and_fit_the_context():
    ids = q.prompt_ids()
    p = q.session_rows(ids)
    assert [r["context"] for r in p] == ["noise"] * q.NOISE_ROWS + ["4096"] * q.REPEATS_4096 + ["24576"]
    for r in p:
        n, rows = int(r["line"].split()[1]), len(r["line"].split()) - 2
        assert r["line"].startswith("G ") and rows == r["prompt_rows"] and rows + n <= q.MAX_LEN
    long = p[-1]
    assert long["prompt_rows"] + q.TOKENS == q.MAX_LEN  # the last decoded token sits on the last position
    mid = p[q.NOISE_ROWS]
    assert mid["prompt_rows"] + 1 + (q.TOKENS - 1) // 2 == 4096  # the decoded tokens are centred on 4,096


def _dry(tmp_path, monkeypatch, *extra):
    def refuse(*a, **k):
        raise AssertionError(f"the dry run started a process: {a} {k}")
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.delenv("CARTHAGE_GPU_LOCK_HELD", raising=False)
    before = sorted(p.name for p in P12.iterdir())
    rc = q.main(["--dry-run", "--scratch", str(tmp_path), *extra])
    assert sorted(p.name for p in P12.iterdir() if p.name != "__pycache__") == [n for n in before if n != "__pycache__"]
    text = (tmp_path / "dry_results" / "q35_p12.json").read_text()
    q.assert_clean(text)
    assert str(tmp_path) not in text and str(ROOT) not in text
    return rc, json.loads(text), (tmp_path / "dry_results" / "queue.log").read_text()


def test_the_dry_run_builds_every_command_and_feeds_every_parser(tmp_path, monkeypatch):
    rc, d, log = _dry(tmp_path, monkeypatch)
    assert rc == 0 and d["dry_run"] is True and d["verdict"] == "pass" and d["misses"] == []
    assert [s["step"] for s in d["steps"]] == [s for s, _ in q.STEPS]
    cmds = [" ".join(c["cmd"]) for c in d["commands"]]
    assert sum("nsys profile" in c for c in cmds) == 6 and sum("nsys stats" in c for c in cmds) == 12
    warm = [c for c in d["commands"] if c["tag"] == "gemv_cache"]  # one untraced load first writes the GEMV cache
    assert len(warm) == 1 and d["commands"].index(warm[0]) == 0 and "nsys" not in " ".join(warm[0]["cmd"])
    assert all("<repo-root>/build/carthage-native session <model> 1 24576 512" in c for c in cmds if "nsys profile" in c)
    assert sum(c.endswith("bench <model> 16 64") for c in cmds) == 1 and sum("moe_route_stats.py" in c for c in cmds) == 1
    assert all(c["env"].get("CARTHAGE_Q35_LAYOUT") == "1" for c in d["commands"] if "carthage-native" in " ".join(c["cmd"]))
    n = d["nsys"]
    assert n["token_cache0"]["launches"]["measured"] == 966 and n["token_cache0"]["launches"]["miss"] is False
    assert n["prefill_20"]["launches"]["measured"] == 1414 and n["token_fitted"]["rule"]["consistent"]
    assert n["token_fitted"]["launches"]["predicted"] == 966 + 6 * n["token_fitted"]["rule"]["layers_holding_blocks"]
    assert "resident" in n["how_resident_blocks_enter"]
    assert n["load_only"]["launches"] == {"predicted": 0, "measured": 0, "label": n["load_only"]["launches"]["label"]}
    assert all(v["launches"] == 0 for v in n["load_only"]["gemv_tune"].values())
    for ctx in ("4096", "24576"):
        r = d["timed"][ctx]
        assert r["tok_s"]["predicted"] == q.predictions()["tok_s"][ctx]["plan"]["central"] and r["tok_s"]["miss"] is False
        assert r["ttft_s"]["measured"] > 0 and r["token_ms"]["median"] > 0
        split = r["per_token_split"]["measured"]
        assert set(split) == set(q.SPLIT_KEYS) and split["sub_blocks"] == 40
        assert abs(split["token_ms"] - 1e3 / statistics.median(x["tok_s"] for x in r["rows"])) < 0.01
        assert all(x["split"]["token_ms"] > 0 for x in r["rows"])
        assert all("loadavg" in row for row in r["rows"])
    assert d["timed"]["noise_floor"]["n"] == q.NOISE_ROWS and d["timed"]["peak_vram_mib"]["miss"] is False
    assert d["split_cache0"]["cpu_experts_ms"]["predicted"] == 30.79
    assert d["route"]["counters_equal"] is True and set(d["g539"]) == {"1", "2", "3", "4"}
    assert all(k in d["labels"] for k in ("calc", "measured", "estimate"))
    assert "load " in log and "preflight" in log and "DRY RUN" in log


def test_a_traced_load_that_tunes_fails_the_nsys_step_by_name(tmp_path, monkeypatch):
    """G589: after the cache-writing load no traced load may tune (its launches would not cancel by difference)."""
    real = q.FakeRunner.run

    def tuning(self, tag, cmd, extra, stdin="", timeout=600):
        res = real(self, tag, cmd, extra, stdin, timeout)
        return {**res, "stderr": TUNE_COLD} if tag == "nsys_load_only" else res
    monkeypatch.setattr(q.FakeRunner, "run", tuning)
    rc, d, _ = _dry(tmp_path, monkeypatch)
    assert rc == 3 and d["verdict"] == "error" and d["error"]["step"] == "nsys"
    assert "load_only" in d["error"]["error"] and "tuned 4 GEMV shapes" in d["error"]["error"]


def test_a_traced_load_whose_tuning_failed_also_fails_the_nsys_step(tmp_path, monkeypatch):
    real = q.FakeRunner.run
    line = "carthage: GEMV W8 128 x 256 (group 128): rule 0.00 us (timing failed: the rules decide)\n"

    def failing(self, tag, cmd, extra, stdin="", timeout=600):
        res = real(self, tag, cmd, extra, stdin, timeout)
        return {**res, "stderr": line} if tag == "nsys_one_row_9" else res
    monkeypatch.setattr(q.FakeRunner, "run", failing)
    rc, d, _ = _dry(tmp_path, monkeypatch)
    assert rc == 3 and d["error"]["step"] == "nsys" and "one_row_9" in d["error"]["error"]


def test_the_dry_run_reports_a_miss_and_a_refusal(tmp_path, monkeypatch):
    rc, d, _ = _dry(tmp_path, monkeypatch, "--fake-tok-s-scale", "0.8")
    assert rc == 1 and d["verdict"] == "miss" and "timed.4096.tok_s" in d["misses"] and "timed.24576.tok_s" in d["misses"]
    assert d["timed"]["4096"]["tok_s"]["drill_down"].startswith("by layer type")
    rc, d, log = _dry(tmp_path, monkeypatch, "--fake-refuse", "ram_gib=12.5")
    assert rc == 2 and d["verdict"] == "refused" and "19 GiB" in d["refused"][0]
    assert [s["step"] for s in d["steps"]] == ["preflight", "verdict"] and d["commands"] == [] and "REFUSED" in log


def test_a_real_run_needs_the_lock(tmp_path, monkeypatch):
    monkeypatch.delenv("CARTHAGE_GPU_LOCK_HELD", raising=False)
    seen = []
    monkeypatch.setattr(q, "gather_probe", lambda scratch: seen.append(scratch) or _probe(lock_held=False))
    monkeypatch.setattr(q, "RESULTS", tmp_path / "results")
    assert q.main(["--scratch", str(tmp_path)]) == 2 and seen == [tmp_path]
    d = json.loads((tmp_path / "results" / "q35_p12.json").read_text())
    assert d["verdict"] == "refused" and "lock" in d["refused"][0] and d["commands"] == []
