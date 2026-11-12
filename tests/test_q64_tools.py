"""N5 queue 64 (research/n5/gpu_queue64.sh): the TTFT step-0 trace helpers under research/n5/results/ttft/q64/, on
synthetic inputs. CPU only: no GPU, no nvidia-smi, no systemctl (every external call is injected)."""
import importlib.util
import json
import re
import sqlite3
import struct
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT / "research/n5/results/ttft/q64"


def _load(name):  # research/ is outside the import path (as tests/test_q63_verdict.py)
    spec = importlib.util.spec_from_file_location(name, Q / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


t = _load("q64_tools")

T0 = 1_794_460_875_000_000_000  # the session's epoch ns
CFG7 = {"hidden": 3584, "intermediate": 18944, "layers": 28, "heads": 28, "kv_heads": 4, "head_dim": 128}
CFG15 = {"hidden": 1536, "intermediate": 8960, "layers": 28, "heads": 12, "kv_heads": 2, "head_dim": 128}


def _lin(cfg):
    h, i, kv = cfg["hidden"], cfg["intermediate"], cfg["kv_heads"] * cfg["head_dim"]
    one = {"q": (h, h), "k": (kv, h), "v": (kv, h), "o": (h, h), "gate": (i, h), "up": (i, h), "down": (h, i)}
    lin = {f"layers.{n}.{k}": v for n in range(cfg["layers"]) for k, v in one.items()}
    lin.update({"embed": (151936, h), "lm_head": (151936, h)})
    return lin


def _hdr(cfg):
    lin = _lin(cfg)
    return {"config": cfg, "linears": lin,
            "weights": sum(n * k for name, (n, k) in lin.items() if name not in ("embed", "lm_head"))}


def _db(path, kern, metrics=True, metric_names=("GPC Clock Frequency [MHz]", "SYS Clock Frequency [MHz]"),
        samples=()):
    """kern: [(start, end, name, gx, gy)] in ns from the session start."""
    con = sqlite3.connect(path)
    con.execute("create table StringIds (id integer, value text)")
    con.execute("create table CUPTI_ACTIVITY_KIND_KERNEL (start int, end int, shortName int, gridX int, gridY int, "
                "gridZ int)")
    names = {n: i for i, n in enumerate(sorted({k[2] for k in kern}))}
    con.executemany("insert into StringIds values (?, ?)", [(i, n) for n, i in names.items()])
    con.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?, ?, ?, ?, 1)",
                    [(a, b, names[n], x, y) for a, b, n, x, y in kern])
    con.execute("create table TARGET_INFO_SESSION_START_TIME (utcEpochNs int)")
    con.execute("insert into TARGET_INFO_SESSION_START_TIME values (?)", (T0,))
    con.execute("create table TARGET_INFO_GPU (name text, smCount int, computeMajor int, computeMinor int, "
                "clockRate int, memoryBandwidth int)")
    con.execute("insert into TARGET_INFO_GPU values ('NVIDIA GeForce GTX 1650', 14, 7, 5, 1515000000, 192032000000)")
    if metrics:
        con.execute("create table TARGET_INFO_GPU_METRICS (typeId int, sourceId int, typeName text, metricId int, "
                    "metricName text)")
        con.executemany("insert into TARGET_INFO_GPU_METRICS values (1, 0, 'tu10x', ?, ?)", list(enumerate(metric_names)))
        con.execute("create table GPU_METRICS (timestamp int, typeId int, metricId int, value int)")
        con.executemany("insert into GPU_METRICS values (?, 1, ?, ?)", samples)
    con.commit()
    con.close()
    return path


def _smi_line(t_rel_ns, sm, mem, w, reasons="0x0000000000000004"):
    ts = datetime.fromtimestamp((T0 + t_rel_ns) / 1e9).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
    return f"{ts}, {sm}, {mem}, {w:.2f}, {reasons}"


MS = 1_000_000


# --- inputs ----------------------------------------------------------------------------------------------------------

def test_ids_writes_the_first_n(tmp_path):
    src = tmp_path / "tok.i32"
    np.arange(10, dtype=np.int32).tofile(src)
    t.ids(4, tmp_path / "o.txt", src)
    assert (tmp_path / "o.txt").read_text() == "0 1 2 3\n"
    with pytest.raises(SystemExit):
        t.ids(11, tmp_path / "o.txt", src)


def test_header_reads_config_and_matmul_weights(tmp_path):
    h = {"config": CFG15, "linears": {k: {"n": n, "k": kk} for k, (n, kk) in _lin(CFG15).items()}}
    raw = json.dumps(h).encode()
    p = tmp_path / "m.cbin"
    p.write_bytes(b"CBIN0001" + struct.pack("<Q", len(raw)) + raw)
    got = t.header(p)
    assert got["weights"] == _hdr(CFG15)["weights"] == 1_310_195_712  # embed and lm_head excluded (the real header: the same)
    assert got["linears"]["layers.0.gate"] == (8960, 1536)
    p.write_bytes(b"NOTACBIN")
    with pytest.raises(SystemExit):
        t.header(p)


def test_smi_rows_parse_and_skip_na():
    txt = "\n".join([_smi_line(5 * MS, 1605, 6001, 49.8), "2026/11/12 06:00:00.000, [N/A], 6001, 10.00, 0x0",
                     "garbage"])
    rows = t.smi_rows(txt)
    assert len(rows) == 1
    assert rows[0]["sm"] == 1605 and rows[0]["mem"] == 6001 and rows[0]["reasons"] == "0x0000000000000004"
    assert abs(rows[0]["t_ns"] - (T0 + 5 * MS)) < MS  # ms resolution


def test_kernel_classes():
    assert t.kclass("qgemm2_kernel") == "qgemm2"
    assert t.kclass("prefill_flash_kernel") == "prefill_flash"
    assert t.kclass("prefill_attention_kernel") == "prefill_attention"
    assert t.kclass("rebuild_w4_kernel") == "rebuild_w4"
    assert t.kclass("gemv3_kernel") == "decode"
    assert t.kclass("silu_mul_kernel") == "other"


# --- the sampler ------------------------------------------------------------------------------------------------------

class _P:
    def __init__(self, rc=0, exited=None):
        self.rc, self.terminated, self.signals, self.exited = rc, False, [], exited

    def poll(self):
        return self.exited

    def wait(self, timeout=None):
        return self.rc

    def terminate(self):
        self.terminated = True

    def kill(self):
        pass

    def send_signal(self, s):
        self.signals.append(s)


def test_sample_returns_the_command_rc_and_stops_the_sampler(tmp_path):
    made = []

    def popen(cmd, **kw):
        made.append((cmd, _P(rc=0 if cmd[0] == "nvidia-smi" else 3)))
        return made[-1][1]
    assert t.sample(tmp_path / "s.csv", 100, ["true"], popen) == 3
    smi_cmd, smi = made[0]
    assert smi_cmd[0] == "nvidia-smi" and f"--query-gpu={t.SMI_QUERY}" in smi_cmd and "100" in smi_cmd
    assert "clocks_throttle_reasons.active" in t.SMI_QUERY and t.SMI_QUERY.startswith("timestamp,")
    assert smi.terminated


def test_sample_stops_the_sampler_when_the_command_cannot_start(tmp_path):
    made = []

    def popen(cmd, **kw):
        if cmd[0] != "nvidia-smi":
            raise FileNotFoundError(cmd[0])
        made.append(_P())
        return made[-1]
    with pytest.raises(FileNotFoundError):
        t.sample(tmp_path / "s.csv", 100, ["nope"], popen)
    assert made[0].terminated


# --- nsys clocks ------------------------------------------------------------------------------------------------------

def _trace(tmp_path, **kw):
    # load: one qgemm2 before the request; the request's prefill from 100 ms: qgemm2 10 ms, flash 10 ms, rebuild 5 ms
    kern = [(10 * MS, 12 * MS, "qgemm2_kernel", 8, 1),
            (100 * MS, 110 * MS, "qgemm2_kernel", 296, 2), (110 * MS, 120 * MS, "prefill_flash_kernel", 4, 29),
            (120 * MS, 125 * MS, "rebuild_w4_kernel", 148, 112), (125 * MS, 135 * MS, "qgemm2_kernel", 296, 2),
            (135 * MS, 140 * MS, "qgemm2_kernel", 56, 2),
            (300 * MS, 301 * MS, "gemv3_kernel", 16, 1)]  # decode, after the window
    samples = [(105 * MS, 0, 1600), (115 * MS, 0, 1590), (122 * MS, 0, 1620), (130 * MS, 0, 1610),
               (105 * MS, 1, 1100), (200 * MS, 0, 1785), (11 * MS, 0, 1785)]
    return _db(tmp_path / "t.sqlite", kern, samples=samples, **kw)


REC = {"cases": [{"start_ns": T0 + 100 * MS, "ttft_s": 0.045, "prompt_tokens": 4096}]}


def test_clocks_per_class_inside_the_prefill_window(tmp_path):
    db = _trace(tmp_path)
    smi = "\n".join([_smi_line(107 * MS, 1600, 6001, 50.1), _smi_line(117 * MS, 1590, 6001, 49.9),
                     _smi_line(250 * MS, 1785, 6001, 30.0)])
    c = t.clocks(db, smi, REC)
    q, f, r = (c["classes"][k] for k in ("qgemm2", "prefill_flash", "rebuild_w4"))
    assert q["launches"] == 3 and abs(q["gpu_s"] - 0.025) < 1e-9  # the load-time launch is outside the window
    assert q["gpc_mhz_median"] == 1605 and q["nsys_samples"] == 2 and q["sys_mhz_median"] == 1100
    assert f["gpc_mhz_median"] == 1590 and r["gpc_mhz_median"] == 1620
    assert q["smi_samples"] == 1 and q["smi_sm_mhz_median"] == 1600 and q["smi_mem_mhz_median"] == 6001
    assert q["smi_reasons"] == {"0x0000000000000004": 1}
    assert c["smi_samples"] == 2  # the 250 ms sample is past the window
    assert abs(q["dp4a_ceiling_tops"] - 14 * 64 * 8 * 1605e6 / 1e12) < 1e-9
    assert abs(f["fp32_ceiling_tflops"] - 14 * 64 * 2 * 1590e6 / 1e12) < 1e-9
    assert "decode" not in c["classes"]


def test_clocks_whole_trace_without_a_session(tmp_path):
    c = t.clocks(_trace(tmp_path), "")
    assert c["classes"]["qgemm2"]["launches"] == 4 and c["classes"]["decode"]["launches"] == 1


def test_clocks_refuses_a_trace_without_gpu_metrics(tmp_path):
    db = _db(tmp_path / "n.sqlite", [(0, 1, "qgemm2_kernel", 1, 1)], metrics=False)
    with pytest.raises(SystemExit, match="gpu-metrics"):
        t.clocks(db, "")
    db2 = _db(tmp_path / "m.sqlite", [(0, 1, "qgemm2_kernel", 1, 1)], metric_names=("SM Active",))
    with pytest.raises(SystemExit, match="GPC clock"):
        t.clocks(db2, "")


def test_ncuskip_counts_from_process_start(tmp_path):
    db = _trace(tmp_path)
    s = t.ncuskip(db, "qgemm2", REC)
    # qgemm2 launches: load (0), 100 ms (1), 125 ms (2), 135 ms (3): the last 3 in the window are 1, 2, 3
    assert s["skip"] == 1 and s["grids"] == ["296x2", "296x2", "56x2"] and s["nsys_us"] == [10000, 10000, 5000]
    assert s["launches_total"] == 4 and s["in_prefill"] == 3
    with pytest.raises(SystemExit, match="needed"):
        t.ncuskip(db, "prefill_flash", REC)  # one flash launch in the window


# --- ncu --------------------------------------------------------------------------------------------------------------

WIDE_HEAD = ('"ID","Kernel Name","Grid Size","gpu__time_duration.sum","sm__cycles_elapsed.avg.per_second",'
             '"dram__bytes_read.sum","dram__bytes_write.sum","sm__inst_executed_pipe_fma.sum","sm__inst_executed.sum",'
             '"smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",'
             '"smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio"')
WIDE_UNITS = '"","","","msecond","Ghz","Mbyte","Mbyte","inst","inst","",""'


def _wide(rows):
    return "\n".join(["==PROF== noise", WIDE_HEAD, WIDE_UNITS] + rows) + "\n"


def test_ncu_wide_units_and_stalls():
    txt = _wide(['"0","qgemm2_kernel","(296, 2, 1)","5.2","1.6","60","8","1,000","4000","0.5","2.5"'])
    (x,) = [t.ncu_launch(r) for r in t.ncu_table(txt)]
    assert x["grid"] == "296x2" and abs(x["dur_us"] - 5200) < 1e-6 and abs(x["sm_mhz"] - 1600) < 1e-6
    assert x["dram_bytes"] == 68e6 and abs(x["dram_gbps"] - 68e6 / 5.2e-3 / 1e9) < 1e-9
    assert x["pipes"]["fma"] == 1000 and x["pipe_share"]["fma"] == 0.25 and x["pipes"]["alu"] is None
    assert x["stalls_top"][0] == ("math_pipe_throttle", 2.5)


def test_ncu_long_layout():
    txt = ('"ID","Kernel Name","Grid Size","Metric Name","Metric Unit","Metric Value"\n'
           '"0","rebuild_w4_kernel","(28, 592, 1)","gpu__time_duration.sum","usecond","470"\n'
           '"0","rebuild_w4_kernel","(28, 592, 1)","dram__bytes_read.sum","Mbyte","50"\n')
    (x,) = [t.ncu_launch(r) for r in t.ncu_table(txt)]
    assert x["grid"] == "28x592" and abs(x["dur_us"] - 470) < 1e-9 and x["dram_bytes"] == 50e6


def test_ncu_summary_refuses_other_launches():
    exp = {"kernel": "qgemm2", "skip": 7, "grids": ["296x2", "296x2", "56x2"], "nsys_us": [5200.0, 5100.0, 5300.0]}
    rows = ['"0","qgemm2_kernel","(296, 2, 1)","5","1.6","1","1","1","4","0","0"',
            '"1","qgemm2_kernel","(296, 2, 1)","5","1.6","1","1","1","4","0","0"',
            '"2","qgemm2_kernel","(56, 2, 1)","5","1.6","1","1","1","4","0","0"']
    rec, ok = t.ncu_summary(_wide(rows), exp, ["gate", "up", "down"])
    assert ok and [x["role"] for x in rec["launches"]] == ["gate", "up", "down"]
    assert rec["launches"][2]["nsys_us"] == 5300.0
    _rec, ok = t.ncu_summary(_wide(rows[:2]), exp)
    assert not ok
    with pytest.raises(SystemExit, match="gpu__time_duration"):
        t.ncu_launch({"ID": ("0", "")})


# --- A/B --------------------------------------------------------------------------------------------------------------

def _rec(p, ttfts, toks="a", rc=0):
    p.write_text(json.dumps({"rc": rc, "cases": [{"ttft_s": x, "tokens_sha256": toks} for x in ttfts]}))
    return p


def test_ab_pairs_in_abba_order(tmp_path):
    runs = [("ACTIVE", _rec(tmp_path / "1.json", [10.0, 10.2, 10.1])),
            ("PASSIVE", _rec(tmp_path / "2.json", [9.9, 9.9, 9.9])),
            ("PASSIVE", _rec(tmp_path / "3.json", [9.8, 9.8, 9.8])),
            ("ACTIVE", _rec(tmp_path / "4.json", [10.0, 10.0, 10.0]))]
    rec, ok = t.ab(runs)
    assert ok and rec["ratio_is"] == "PASSIVE / ACTIVE"
    assert rec["ratio_pairs"] == pytest.approx([9.9 / 10.1, 9.8 / 10.0])
    assert rec["ttft_median_s"]["ACTIVE"] == pytest.approx(10.05)


def test_ab_fails_on_tokens_rc_or_disturbed(tmp_path):
    a = _rec(tmp_path / "1.json", [10.0])
    assert not t.ab([("A", a), ("B", _rec(tmp_path / "2.json", [9.0], toks="b"))])[1]
    assert not t.ab([("A", a), ("B", _rec(tmp_path / "3.json", [9.0], rc=1))])[1]
    b = _rec(tmp_path / "4.json", [9.0])
    (tmp_path / "4.json.disturbed").touch()
    rec, ok = t.ab([("A", a), ("B", b)])
    assert not ok and rec["disturbed"] == [str(b)]
    assert not t.ab([("A", a), ("B", tmp_path / "missing.json")])[1]


# --- persistence A/B --------------------------------------------------------------------------------------------------

class _Sys:
    """A fake systemctl / sudo: the unit's state and every call."""

    def __init__(self, state="inactive", fail_on=None):
        self.state, self.calls, self.fail_on = state, [], fail_on

    def __call__(self, cmd, check=False, **kw):
        self.calls.append(cmd)
        if cmd[:2] == ["systemctl", "cat"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:2] == ["systemctl", "is-active"]:
            return subprocess.CompletedProcess(cmd, 0, self.state + "\n", "")
        assert cmd[:3] == ["sudo", "-n", "systemctl"] and cmd[4] == "nvidia-persistenced"
        self.state = "active" if cmd[3] == "start" else "inactive"
        return subprocess.CompletedProcess(cmd, 0, "", "")


def _cold(load=None, fail_at=None):
    n = {"i": 0}

    def f(out, binary, k, max_len, reqs):
        n["i"] += 1
        if fail_at == n["i"]:
            raise RuntimeError("engine died")
        r = {"rc": 0, "load_s": (load or {}).get(n["i"], 2.0), "cases": [{"ttft_s": 12.3, "tokens_sha256": "x"}]}
        out.write_text(json.dumps(r))
        return r
    return f


def test_pm_ab_order_restore_and_summary(tmp_path):
    sy = _Sys("inactive")
    rec, ok = t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8"], 0, run=sy, cold_fn=_cold({1: 3.0, 2: 2.0, 3: 2.2,
                                                                                               4: 2.8}),
                      sleep=lambda s: None)
    assert ok and rec["restored_ok"] and sy.state == "inactive"
    assert [r["arm"] for r in rec["runs"]] == ["off", "on", "on", "off"] and rec["states_ok"]
    assert rec["ready_on_over_off"] == pytest.approx(2.1 / 2.9)  # a ratio: every number passes pos()
    assert rec["ttft_on_over_off"] == pytest.approx(1.0)
    sets = [c[3] for c in sy.calls if c[0] == "sudo"]
    assert sets == ["stop", "start", "start", "stop", "stop"]  # the last one restores 'inactive'


def test_pm_ab_restores_an_active_start_state_after_a_failure(tmp_path):
    sy = _Sys("active")
    with pytest.raises(RuntimeError):
        t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8"], 0, run=sy, cold_fn=_cold(fail_at=2), sleep=lambda s: None)
    assert sy.state == "active" and sy.calls[-2][3] == "start"


def test_pm_ab_refuses_a_missing_unit(tmp_path):
    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1 if cmd[:2] == ["systemctl", "cat"] else 0, "", "")
    with pytest.raises(SystemExit, match="no such unit"):
        t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8"], 0, run=run, cold_fn=_cold(), sleep=lambda s: None)


def test_pm_ab_fails_on_different_tokens(tmp_path):
    def cold_fn(out, *a):
        r = {"rc": 0, "load_s": 2.0, "cases": [{"ttft_s": 12.0, "tokens_sha256": out.name}]}
        return r
    _rec, ok = t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8"], 0, run=_Sys(), cold_fn=cold_fn,
                       sleep=lambda s: None)
    assert not ok


def test_cold_refuses_an_oversized_request(tmp_path):
    with pytest.raises(SystemExit, match="does not fit"):
        t.cold(tmp_path / "c.json", Path("bin"), 3, 4100, ["4096:8"], popen=None)


# --- predictions and the report ---------------------------------------------------------------------------------------

def test_predictions_7b_at_4096():
    p = t.predictions_7b(4096, _hdr(CFG7))
    assert p["ttft_kv8v_s"] == pytest.approx(33.5 * 4096 / 13496 + 23.0 * (4096 / 13496) ** 2)
    assert p["ttft_kv8v_s"] == pytest.approx(12.29, abs=0.01) and p["ttft_fp16_s"] == pytest.approx(17.16, abs=0.01)
    assert p["chunks"] == 16 and p["rebuild_s"] == pytest.approx(5.84 * 16 / 53)
    assert _hdr(CFG7)["weights"] == 6_525_288_448  # the 7B header's matmul weights (plan: 6.53e9)
    assert p["attn_flop"] == 7168 * 28 * 4096 ** 2  # the plan's 7168 T^2 per layer
    assert p["gate_ms"] == pytest.approx(2 * 256 * 18944 * 3584 / 6.65e12 * 1e3)
    keys = 256 * 3840 + 256 * 257 // 2
    assert p["flash_late_ms"] == pytest.approx(4 * 3584 * keys / 1.59e12 * 1e3) and 9.0 < p["flash_late_ms"] < 9.3


def test_predictions_dense_15b():
    h = _hdr(CFG15)
    assert t.predictions_dense(13500, h) == pytest.approx(15.3, abs=0.1)  # the ~15 s at 13.5k
    assert t.predictions_dense(4096, h) == pytest.approx(2.5, abs=0.1)


def test_row_flags_a_15pct_miss():
    assert t.row("x", 10.0, 11.6, "s", "calc", "")["miss_15pct"]
    assert not t.row("x", 10.0, 11.4, "s", "calc", "")["miss_15pct"]
    r = t.row("x", None, 3.0, "s", "estimate", "")
    assert r["diff_pct"] is None and not r["miss_15pct"]


def test_report_on_partial_results(tmp_path):
    (tmp_path / "s1").mkdir()
    (tmp_path / "s4").mkdir()
    (tmp_path / "s1/kv8v.json").write_text(json.dumps({"rc": 0, "cases": [{"prompt_tokens": 4096, "ttft_s": 12.5}]}))
    (tmp_path / "s1/kv8v_clocks.json").write_text(json.dumps({"classes": {
        "qgemm2": {"gpu_s": 8.11, "gpc_mhz_median": 1600, "dp4a_ceiling_tops": 11.5},
        "prefill_flash": {"gpu_s": 2.5}, "rebuild_w4": {"gpu_s": 1.76}}}))
    (tmp_path / "s4/ab.json").write_text(json.dumps({"ratio_median": 0.99}))
    rep = t.report(tmp_path, _hdr(CFG7), _hdr(CFG15))
    by = {r["quantity"]: r for r in rep["rows"]}
    assert by["7B TTFT kv8v at 4096"]["measured"] == 12.5 and not by["7B TTFT kv8v at 4096"]["miss_15pct"]
    assert by["7B kv8v prefill_flash GPU s"]["miss_15pct"]  # 2.5 vs 2.12: +18%
    assert "7B kv8v prefill_flash GPU s" in rep["calc_misses"]
    assert by["OMP PASSIVE / ACTIVE TTFT"]["measured"] == 0.99
    assert by["7B TTFT fp16 at 4096"]["measured"] is None and "7B TTFT fp16 at 4096" in rep["unmeasured"]
    assert by["1.5B dense TTFT at 13500"]["predicted"] == pytest.approx(15.3, abs=0.1)


def test_main_dense_parses_prefillprof_lines(tmp_path):
    log = tmp_path / "d.log"
    log.write_text('nsys noise\n{"S": 4096, "chunk": 512, "ttft_ms_median": 2500.0, "first_token": 7}\n'
                   '{"S": 13500, "chunk": 512, "ttft_ms_median": 15000.0, "first_token": 9}\n')
    assert t.main(["dense", str(log), str(tmp_path / "d.json"), "4096,13500"]) == 0
    assert len(json.loads((tmp_path / "d.json").read_text())["prefillprof"]) == 2
    log.write_text('{"S": 4096, "ttft_ms_median": 1.0, "first_token": -2}\n')  # repetitions disagreed
    assert t.main(["dense", str(log), str(tmp_path / "d.json"), "4096"]) == 1


# --- Codex q64 round 1 (each a failing test first) ----------------------------------------------------------------------

LIB = Q / "q64_lib.sh"


def _bash(script, env=None, cwd=None):
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, cwd=cwd)


def test_r1_1_report_fails_closed_on_missing_results(tmp_path):
    rep = t.report(tmp_path, _hdr(CFG7), _hdr(CFG15))
    assert rep["unmeasured"] and not rep["complete"]
    assert t.main(["report", str(tmp_path), str(tmp_path / "r.json")]) == 1


def test_r1_2_knobs_off_clears_every_arm_knob():
    env = {"PATH": "/usr/bin:/bin", "CARTHAGE_BPTS_KV": "kv8v", "CARTHAGE_BPTS_ATTN": "dt1", "CARTHAGE_PF_OVERLAP": "0",
           "CARTHAGE_LO_CACHE_MB": "240", "OMP_WAIT_POLICY": "PASSIVE", "CARTHAGE_ROPE_TABLE": "x", "KEEP": "1"}
    r = _bash(f". {LIB}; knobs_off; env", env)
    assert r.returncode == 0, r.stderr
    left = {ln.split("=", 1)[0] for ln in r.stdout.splitlines()}
    assert "KEEP" in left and not left & set(env) - {"PATH", "KEEP"}


def test_r1_2_every_arm_environment_starts_from_knobs_off():
    q = (ROOT / "research/n5/gpu_queue64.sh").read_text().splitlines()
    arms = [ln for ln in q if re.search(r"\bE=\"", ln)]
    assert arms and all("knobs_off;" in ln.split('E="', 1)[0] for ln in arms), arms


def test_r1_3_8_finite_positive_check():
    assert t.pos(3.0) == 3.0 and t.pos(1) == 1.0
    for bad in (float("nan"), float("inf"), -1.0, 0.0, None, "3", True):
        assert t.pos(bad) is None


def test_r1_3_report_rejects_nan_and_writes_strict_json(tmp_path):
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1/kv8v.json").write_text('{"rc": 0, "cases": [{"prompt_tokens": 4096, "ttft_s": NaN}]}')
    rep = t.report(tmp_path, _hdr(CFG7), _hdr(CFG15))
    by = {r["quantity"]: r for r in rep["rows"]}
    assert by["7B TTFT kv8v at 4096"]["measured"] is None and "7B TTFT kv8v at 4096" in rep["unmeasured"]
    json.dumps(rep, allow_nan=False)
    with pytest.raises(ValueError):
        t.emit(tmp_path / "x.json", {"v": float("nan")})


def test_r1_4_sample_fails_when_the_sampler_died(tmp_path):
    def popen(cmd, **kw):
        return _P(rc=0, exited=2) if cmd[0] == "nvidia-smi" else _P(rc=0)
    assert t.sample(tmp_path / "s.csv", 100, ["true"], popen) != 0


def _lib_env(tmp_path, fp="FP1"):
    stub = tmp_path / f"fakefp_{fp}"  # one stub per fingerprint: two prefixes can coexist in one test
    stub.write_text(f"#!/bin/sh\necho {fp}\n")
    stub.chmod(0o755)
    return f"R={tmp_path}; V={stub}; st=0; . {LIB}; "


def test_r1_5_fresh_needs_its_outputs(tmp_path):
    pre = _lib_env(tmp_path)
    (tmp_path / "s2").mkdir()
    (tmp_path / "s2/dense.json").write_text("{}")
    miss = pre + 'fresh s2/dense "" "s2/dense.json" a b; r=$?; [ $r = 0 ] || echo produced > $R/s2/dense.json; '
    assert _bash(miss + 'seal s2/dense 0; exit $r').returncode == 1  # no .fp yet: a miss; the producer runs
    assert _bash(pre + 'fresh s2/dense "" "s2/dense.json" a b').returncode == 0
    reseal = pre + "FP=FP1; seal s2/dense 0"  # a valid record, so each case below misses for its own reason only
    (tmp_path / "s2/dense.json").unlink()
    assert _bash(reseal).returncode == 0 and _bash(pre + 'fresh s2/dense "" "s2/dense.json" a b').returncode == 1
    (tmp_path / "s2/dense.json").write_text("")
    assert _bash(reseal).returncode == 0
    assert _bash(pre + 'fresh s2/dense "" "s2/dense.json" a b').returncode == 1  # empty
    (tmp_path / "s2/dense.json").write_text("{}")
    assert _bash(reseal).returncode == 0
    assert _bash(_lib_env(tmp_path, "FP2") + 'fresh s2/dense "" "s2/dense.json" a b').returncode == 1  # stale


def _dense(tmp_path, lines):
    log = tmp_path / "d.log"
    log.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return t.main(["dense", str(log), str(tmp_path / "d.json"), "4096,13500"])


def test_r1_6_dense_needs_exactly_both_sizes_finite(tmp_path):
    a = {"S": 4096, "ttft_ms_median": 2500.0, "first_token": 7}
    b = {"S": 13500, "ttft_ms_median": 15000.0, "first_token": 9}
    assert _dense(tmp_path, [a, b]) == 0
    assert _dense(tmp_path, [a]) == 1
    assert _dense(tmp_path, [a, a, b]) == 1
    assert _dense(tmp_path, [a, dict(b, ttft_ms_median=float("nan"))]) == 1


def test_r1_7_ab_needs_four_runs_in_abba(tmp_path):
    r = [_rec(tmp_path / f"{i}.json", [10.0]) for i in range(4)]
    assert t.ab([("A", r[0]), ("B", r[1]), ("B", r[2]), ("A", r[3])])[1]
    assert not t.ab([("A", r[0]), ("A", r[1]), ("B", r[2]), ("B", r[3])])[1]
    assert not t.ab([("A", r[0]), ("A", r[1])])[1]
    assert not t.ab([("A", r[0]), ("B", r[1]), ("B", r[2])])[1]
    assert not t.ab([("A", r[0]), ("A", r[1]), ("A", r[2]), ("A", r[3])])[1]


def test_r1_8_nan_ttft_fails_ab_and_pm(tmp_path):
    r = [_rec(tmp_path / f"{i}.json", [10.0]) for i in range(4)]
    _rec(r[1], [float("nan")])
    assert not t.ab([("A", r[0]), ("B", r[1]), ("B", r[2]), ("A", r[3])])[1]

    def cold_fn(out, *a):
        return {"rc": 0, "load_s": 2.0, "cases": [{"ttft_s": float("inf"), "tokens_sha256": "x"}]}
    rec, ok = t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8"], 0, run=_Sys(), cold_fn=cold_fn, sleep=lambda s: None)
    assert not ok and rec["restored_ok"]
    json.dumps(rec, allow_nan=False)


@pytest.mark.parametrize("state", ["failed", "activating", "unknown", ""])
def test_r1_9_pm_ab_refuses_an_unclear_start_state(tmp_path, state):
    sy = _Sys(state)
    with pytest.raises(SystemExit, match="active or inactive"):
        t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8"], 0, run=sy, cold_fn=_cold(), sleep=lambda s: None)
    assert not [c for c in sy.calls if c[0] == "sudo"]


def test_r1_9_queue_refuses_an_unclear_start_state(tmp_path):
    for s, rc in (("active", 0), ("inactive", 0), ("failed", 1), ("", 1)):
        assert _bash(f". {LIB}; pm_check '{s}'").returncode == rc


def test_r1_10_token_files_are_regenerated_every_run():
    q = (ROOT / "research/n5/gpu_queue64.sh").read_text()
    assert not re.search(r'\[ -s "\$R/(ids|req)_', q)
    assert re.search(r'^step "dense ids', q, re.M) and re.search(r'^step "ncu request', q, re.M)


# --- Codex q64 round 2 (each a failing test first) ----------------------------------------------------------------------

def _stubs(tmp_path, state, stop_fails=0, start_fails=0):
    """PATH stubs: systemctl keeps the unit's state in a file; `sudo -n CMD` runs CMD; the first STOP_FAILS stops and
    START_FAILS starts fail without changing the state."""
    b = tmp_path / "bin"
    b.mkdir()
    (tmp_path / "state").write_text(state)
    (tmp_path / "stopf").write_text(str(stop_fails))
    (tmp_path / "startf").write_text(str(start_fails))
    (b / "systemctl").write_text(f"""#!/bin/bash
d={tmp_path}
case $1 in
  is-active) cat $d/state ;;
  start|stop) n=$(cat $d/${{1}}f); if [ "$n" -gt 0 ]; then echo $((n - 1)) > $d/${{1}}f; exit 1; fi
    [ $1 = start ] && echo active > $d/state || echo inactive > $d/state ;;
esac
""")
    (b / "sudo").write_text('#!/bin/bash\n[ "$1" = -n ] && shift\nexec "$@"\n')
    for f in ("systemctl", "sudo"):
        (b / f).chmod(0o755)
    import os
    return {"PATH": f"{b}:/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp")}


def _guarded(tmp_path, env, body="echo active > $D/state; exit 0"):
    script = (f'D={tmp_path}; stamp() {{ echo "$1" >> $D/log; }}; PM0=inactive; . {LIB}; pm_guard; {body}')
    r = _bash(script, env)
    log = (tmp_path / "log").read_text() if (tmp_path / "log").exists() else ""
    return r.returncode, log, (tmp_path / "state").read_text().strip()


def test_r2_1_exit_restore_succeeds(tmp_path):
    rc, log, state = _guarded(tmp_path, _stubs(tmp_path, "inactive"))
    assert rc == 0 and state == "inactive" and "NOT RESTORED" not in log


def test_r2_1_exit_restore_retries_once(tmp_path):
    rc, log, state = _guarded(tmp_path, _stubs(tmp_path, "inactive", stop_fails=1))
    assert rc == 0 and state == "inactive" and "NOT RESTORED" not in log


def test_r2_1_exit_restore_fails_loudly(tmp_path):
    rc, log, state = _guarded(tmp_path, _stubs(tmp_path, "inactive", stop_fails=2))
    assert rc != 0 and state == "active" and "HOST STATE NOT RESTORED" in log


def test_r2_1_term_restores_too(tmp_path):
    rc, _log, state = _guarded(tmp_path, _stubs(tmp_path, "inactive"), "echo active > $D/state; kill -TERM $$; sleep 5")
    assert rc == 143 and state == "inactive"


def test_r2_1_pm_restore_verifies_the_state(tmp_path):
    env = _stubs(tmp_path, "inactive", start_fails=2)  # both attempts fail: the state is verified, not assumed
    assert _bash(f'. {LIB}; pm_restore active', env).returncode == 1
    assert (tmp_path / "state").read_text().strip() == "inactive"
    (tmp_path / "startf").write_text("1")  # the first attempt fails, the retry succeeds
    assert _bash(f'. {LIB}; pm_restore active', env).returncode == 0
    assert (tmp_path / "state").read_text().strip() == "active"


def test_r2_2_ncu_fingerprint_hashes_the_skip_json(tmp_path, monkeypatch):
    qs = importlib.import_module("q63_session")  # on sys.path via q64_tools (research/ is outside the import path)
    monkeypatch.setattr(qs, "model_id", lambda path=None: {"sha256": "m", "size": 1})
    b, sk = tmp_path / "bin", tmp_path / "x.skip.json"
    b.write_text("binary")
    sk.write_text('{"grids": ["296x2"]}')
    a = qs.fingerprint(b, ["ncu", str(sk)], {})
    sk.write_text('{"grids": ["56x2"]}')
    assert qs.fingerprint(b, ["ncu", str(sk)], {}) != a
    q = (ROOT / "research/n5/gpu_queue64.sh").read_text()
    line = next(ln for ln in q.splitlines() if ln.strip().startswith("fresh $t") and " ncu " in ln)
    assert '"$R/s3/${kk}.skip.json"' in line


def test_r2_3_abba_block_is_fresh_only_as_a_whole():
    ok = _bash(f". {LIB}; member_fresh() {{ :; }}; abba_fresh")
    one_stale = _bash(f". {LIB}; member_fresh() {{ [ $1 != 3 ]; }}; abba_fresh")
    assert ok.returncode == 0 and one_stale.returncode == 1


def test_r2_3_queue_reruns_the_whole_omp_block():
    q = (ROOT / "research/n5/gpu_queue64.sh").read_text()
    s4 = q[q.index("# 4. timed"):q.index("# 5. persistence")]
    assert "abba_fresh" in s4 and "continue" not in s4  # no per-member skip: all four rerun together
    assert 'rm -f "$R"/s4/omp_' in s4


def test_r2_4_missing_token_hashes_fail(tmp_path):
    r = [tmp_path / f"{i}.json" for i in range(4)]
    for p in r:
        p.write_text(json.dumps({"rc": 0, "cases": [{"ttft_s": 10.0}]}))
    assert not t.ab([("A", r[0]), ("B", r[1]), ("B", r[2]), ("A", r[3])])[1]
    for p in r:
        p.write_text(json.dumps({"rc": 0, "cases": [{"ttft_s": 10.0, "tokens_sha256": ""}]}))
    assert not t.ab([("A", r[0]), ("B", r[1]), ("B", r[2]), ("A", r[3])])[1]

    def cold_fn(out, *a):
        return {"rc": 0, "load_s": 2.0, "cases": [{"ttft_s": 12.0}]}
    assert not t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8"], 0, run=_Sys(), cold_fn=cold_fn,
                       sleep=lambda s: None)[1]


def test_r2_5_clocks_requires_samples_in_the_named_classes(tmp_path):
    db = _trace(tmp_path)
    good = "\n".join([_smi_line(107 * MS, 1600, 6001, 50.1), _smi_line(117 * MS, 1590, 6001, 49.9),
                      _smi_line(122 * MS, 1620, 6001, 50.0)])
    need = ["qgemm2", "prefill_flash|prefill_attention", "rebuild_w4"]
    assert t.clocks_ok(t.clocks(db, good, REC), need)[0]
    na = "\n".join(ln.replace("1600", "[N/A]").replace("1590", "[N/A]").replace("1620", "[N/A]")
                   for ln in good.splitlines())
    ok, why = t.clocks_ok(t.clocks(db, na, REC), need)
    assert not ok and why
    assert not t.clocks_ok(t.clocks(db, good, REC), ["qgemm2", "decode"])[0]  # a class with no launch
    out = tmp_path / "c.json"
    smi = tmp_path / "s.csv"
    smi.write_text(na)
    rs = tmp_path / "rec.json"
    rs.write_text(json.dumps(REC))
    assert t.main(["clocks", str(db), str(smi), str(out), "--session", str(rs), "--require", ",".join(need)]) == 1


def test_r2_6_sampler_is_scoped_to_device_0(tmp_path):
    made = []

    def popen(cmd, **kw):
        made.append(cmd)
        return _P()
    t.sample(tmp_path / "s.csv", 100, ["true"], popen)
    smi = made[0]
    assert smi[smi.index("-i") + 1] == "0"


def test_r2_7_a_long_kernel_under_several_short_ones():
    ks = [(0, 100, "prefill_flash_kernel", "4x29"), (10, 20, "qgemm2_kernel", "8x2"), (30, 40, "qgemm2_kernel", "8x2"),
          (50, 60, "qgemm2_kernel", "8x2")]
    idx = t.timeline(ks)
    assert t.class_at(idx, 70) == "prefill_flash"
    assert t.class_at(idx, 35) == t.AMBIGUOUS  # flash and qgemm2 both run at 35: the sample is dropped (r5 #2)
    assert t.class_at(idx, 100) is None and t.class_at(idx, -1) is None


# --- Codex q64 round 3 (each a failing test first) ----------------------------------------------------------------------

def test_r3_1_a_disturbed_timed_unit_fails_and_is_not_sealed(tmp_path):
    pre = _lib_env(tmp_path)
    (tmp_path / "s5").mkdir()
    (tmp_path / "s5/pm.json").write_text("{}")
    (tmp_path / "s5/pm.disturbed").touch()
    r = _bash(pre + 'fresh s5/pm "" "s5/pm.json" a || echo produced > $R/s5/pm.json; seal_timed s5/pm 0; echo "rc=$? st=$st"')
    assert "rc=1 st=1" in r.stdout, r.stdout + r.stderr
    assert not (tmp_path / "s5/pm.rc").exists() and not (tmp_path / "s5/pm.fp").exists()
    assert _bash(pre + 'fresh s5/pm "" "s5/pm.json" a').returncode == 1  # never reused
    (tmp_path / "s5/pm.disturbed").unlink()
    r = _bash(pre + 'fresh s5/pm "" "s5/pm.json" a || echo produced > $R/s5/pm.json; seal_timed s5/pm 0; echo "rc=$? st=$st"')
    assert "rc=0 st=0" in r.stdout and _bash(pre + 'fresh s5/pm "" "s5/pm.json" a').returncode == 0


def test_r3_1_queue_seals_the_persistence_ab_through_seal_timed():
    q = (ROOT / "research/n5/gpu_queue64.sh").read_text()
    s5 = q[q.index("# 5. persistence"):q.index("# 6. CPU")]
    assert "seal_timed $t" in s5 and "seal $t" not in s5


def test_r3_2_both_sampler_intervals_are_in_the_s1_fingerprint(tmp_path, monkeypatch):
    q = (ROOT / "research/n5/gpu_queue64.sh").read_text()
    s1 = q[q.index("# 1. the 7B"):q.index("# 2. the dense")]
    fresh = next(ln for ln in s1.splitlines() if ln.strip().startswith("fresh $t"))
    assert "smi_ms=$SMI_MS" in fresh and "sess_ms=$SESS_MS" in fresh
    run = s1[s1.index('step "S1 nsys clocks'):s1.index("idle || busy")]
    assert 'sample "$R/$t.smi.csv" $SMI_MS --' in run and "--sample-ms $SESS_MS" in run
    assert re.search(r"^SMI_MS=\d+; SESS_MS=\d+", q, re.M)
    qs = importlib.import_module("q63_session")  # a changed interval changes the fingerprint
    monkeypatch.setattr(qs, "model_id", lambda path=None: {"sha256": "m", "size": 1})
    b = tmp_path / "bin"
    b.write_text("binary")
    fps = {qs.fingerprint(b, ["nsys-gm", f"smi_ms={x}", f"sess_ms={y}"], {}) for x, y in ((100, 100), (50, 100),
                                                                                           (100, 20))}
    assert len(fps) == 3


# --- Codex q64 round 4 (each a failing test first) ----------------------------------------------------------------------

def test_r4_1_a_cache_miss_invalidates_the_stored_record(tmp_path):
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1/x.json").write_text("{}")
    a, b = _lib_env(tmp_path, "FPA"), _lib_env(tmp_path, "FPB")
    assert _bash(a + 'fresh s1/x "" "s1/x.json" q || echo produced > $R/s1/x.json; seal s1/x 0').returncode == 0
    assert _bash(a + 'fresh s1/x "" "s1/x.json" q').returncode == 0  # A is cached
    assert _bash(b + 'fresh s1/x "" "s1/x.json" q').returncode == 1  # miss B: the producer would overwrite x.json ...
    assert not (tmp_path / "s1/x.rc").exists() and not (tmp_path / "s1/x.fp").exists()
    assert _bash(a + 'fresh s1/x "" "s1/x.json" q').returncode == 1  # ... and an interrupted B never revives A


NCU_HEAD = ('"ID","Kernel Name","Grid Size","gpu__time_duration.sum","sm__cycles_elapsed.avg.per_second",'
            '"smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",'
            '"launch__occupancy_limit_registers","sass__inst_executed_per_opcode"')
NCU_UNITS = '"","","","msecond","Ghz","","block",""'


def _ncu_csv(cols, vals):
    return "\n".join([",".join(f'"{c}"' for c in cols), ",".join('""' for _ in cols),
                      ",".join(f'"{v}"' for v in vals)]) + "\n"


def test_r4_2_ncu_requires_every_configured_metric_and_section():
    exp = {"kernel": "qgemm2", "skip": 0, "grids": ["296x2"], "nsys_us": [5000.0]}
    want = ["gpu__time_duration.sum", "sm__cycles_elapsed.avg.per_second"]
    secs = ["WarpStateStats", "Occupancy", "InstructionStats"]
    full = "\n".join([NCU_HEAD, NCU_UNITS, '"0","qgemm2_kernel","(296, 2, 1)","5","1.6","0.5","2","IDP4A: 10; FFMA: 2"'])
    assert t.ncu_summary(full, exp, None, want, secs)[1]
    only_dur = _ncu_csv(["ID", "Kernel Name", "Grid Size", "gpu__time_duration.sum"],
                        ["0", "qgemm2_kernel", "(296, 2, 1)", "5"])
    rec, ok = t.ncu_summary(only_dur, exp, None, want, secs)
    assert not ok and "sm__cycles_elapsed.avg.per_second" in rec["missing"] and "WarpStateStats" in rec["missing"]
    blank = full.replace('"1.6"', '"n/a"')  # present but not a number
    assert not t.ncu_summary(blank, exp, None, want, secs)[1]
    assert not t.ncu_summary(full, exp, None, want, ["NoSuchSection"])[1]


class _Sess:
    """A fake `carthage-bpts session`: READY, then one reply of TOK tokens per request."""

    def __init__(self, tok):
        import io
        self.stdout = io.StringIO("READY\n" + json.dumps({"tok": tok, "t": [1.5] + [1.6] * max(len(tok) - 1, 0)}) + "\n")
        self.stdin, self.stderr, self.returncode = io.StringIO(), io.StringIO(""), None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def kill(self):
        pass


def test_r4_3_cold_needs_exactly_n_tokens(tmp_path):
    rec = t.cold(tmp_path / "ok.json", Path("bin"), 3, 4128, ["4096:8"], popen=lambda *a, **k: _Sess(list(range(8))))
    assert rec["rc"] == 0 and rec["cases"][0]["n_tokens"] == 8
    for tok in ([], [1, 2, 3]):
        with pytest.raises(SystemExit, match="8 tokens"):
            t.cold(tmp_path / "bad.json", Path("bin"), 3, 4128, ["4096:8"], popen=lambda *a, tok=tok, **k: _Sess(tok))
        assert json.loads((tmp_path / "bad.json").read_text())["rc"] != 0


def test_r4_4_complete_needs_every_calc_prediction(tmp_path, monkeypatch):
    rep = t.report(tmp_path, _hdr(CFG7), _hdr(CFG15))
    monkeypatch.setattr(t, "M15", tmp_path / "gone.cbin")
    for r in rep["rows"]:
        r["measured"] = 1.0
    rows = rep["rows"]
    assert t.complete(rows)
    rep2 = t.report(tmp_path, _hdr(CFG7))  # the 1.5B header is gone: its calc predictions are None
    for r in rep2["rows"]:
        r["measured"] = 1.0
    dense = [r for r in rep2["rows"] if r["quantity"].startswith("1.5B")]
    assert dense and all(r["predicted"] is None for r in dense)
    assert not t.complete(rep2["rows"])


# --- Codex q64 round 5 (each a failing test first; #4 declined: the requirement is per class, restated) -----------------

def test_r5_1_cold_never_pipes_stderr(tmp_path):
    seen = {}

    def popen(cmd, **kw):
        seen.update(kw)
        return _Sess(list(range(8)))
    t.cold(tmp_path / "c.json", Path("bin"), 3, 4128, ["4096:8"], popen=popen)
    assert seen["stderr"] is not subprocess.PIPE and hasattr(seen["stderr"], "write")
    assert (tmp_path / "c.stderr").exists()


def test_r5_1_a_chatty_engine_does_not_hang(tmp_path):
    fake = tmp_path / "engine"
    fake.write_text("#!/usr/bin/env python3\nimport sys, json\nsys.stderr.write('x' * 300000); sys.stderr.flush()\n"
                    "print('READY', flush=True)\nfor ln in sys.stdin:\n"
                    "    n = int(ln.split()[1]); print(json.dumps({'tok': list(range(n)), 't': [0.5] * n}), flush=True)\n")
    fake.chmod(0o755)
    code = (f"import sys; sys.path.insert(0, {str(Q)!r}); import q64_tools as t; from pathlib import Path; "
            f"r = t.cold(Path({str(tmp_path / 'c.json')!r}), Path({str(fake)!r}), 3, 4128, ['16:8']); sys.exit(r['rc'])")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "c.stderr").stat().st_size >= 300000


def test_r5_2_a_sample_inside_two_classes_is_dropped_and_counted(tmp_path):
    kern = [(100 * MS, 140 * MS, "qgemm2_kernel", 296, 2), (110 * MS, 120 * MS, "rebuild_w4_kernel", 148, 112),
            (140 * MS, 150 * MS, "prefill_flash_kernel", 4, 29)]
    samples = [(105 * MS, 0, 1600), (115 * MS, 0, 1500), (130 * MS, 0, 1610), (145 * MS, 0, 1590)]
    db = _db(tmp_path / "o.sqlite", kern, samples=samples)
    smi = "\n".join([_smi_line(107 * MS, 1600, 6001, 50.0), _smi_line(116 * MS, 1500, 6001, 50.0)])
    rec = {"cases": [{"start_ns": T0 + 100 * MS, "ttft_s": 0.05, "prompt_tokens": 4096}]}
    c = t.clocks(db, smi, rec)
    q = c["classes"]["qgemm2"]
    assert q["gpc_mhz_median"] == 1605 and q["nsys_samples"] == 2  # 115 ms (qgemm2 and rebuild) is not in either
    assert c["classes"]["rebuild_w4"]["nsys_samples"] == 0 and c["classes"]["rebuild_w4"]["smi_samples"] == 0
    assert c["ambiguous"] == {"nsys": 1, "smi": 1}
    idx = t.timeline([(0, 10, "qgemm2_kernel", "g"), (2, 4, "qgemm2_kernel", "g")])
    assert t.class_at(idx, 3) == "qgemm2"  # two launches of ONE class are not ambiguous


def test_r5_3_a_cache_miss_deletes_the_declared_outputs(tmp_path):
    (tmp_path / "s1").mkdir()
    for f in ("x.json", "x.csv"):
        (tmp_path / "s1" / f).write_text("A's data")
    (tmp_path / "s1/other.txt").write_text("keep")
    a, b = _lib_env(tmp_path, "FPA"), _lib_env(tmp_path, "FPB")
    assert _bash(a + 'fresh s1/x "" "s1/x.json s1/x.csv" q || { echo A > $R/s1/x.json; echo A > $R/s1/x.csv; }; seal s1/x 0').returncode == 0
    assert _bash(a + 'fresh s1/x "" "s1/x.json s1/x.csv" q').returncode == 0
    assert _bash(b + 'fresh s1/x "" "s1/x.json s1/x.csv" q').returncode == 1  # B misses; its producer then fails
    assert not (tmp_path / "s1/x.json").exists() and not (tmp_path / "s1/x.csv").exists()
    assert (tmp_path / "s1/other.txt").exists()  # only the declared outputs


def test_r5_4_the_requirement_is_per_class_and_says_so(tmp_path):
    """Declined as per-launch: a required class needs >= 1 nsys clock sample and >= 1 nvidia-smi sample overall."""
    kern = [(100 * MS, 110 * MS, "qgemm2_kernel", 296, 2), (110 * MS, 120 * MS, "qgemm2_kernel", 296, 2)]
    db = _db(tmp_path / "p.sqlite", kern, samples=[(105 * MS, 0, 1600)])  # nsys only in launch 1
    rec = {"cases": [{"start_ns": T0 + 100 * MS, "ttft_s": 0.02, "prompt_tokens": 4096}]}
    c = t.clocks(db, _smi_line(115 * MS, 1600, 6001, 50.0), rec)  # smi only in launch 2
    assert t.clocks_ok(c, ["qgemm2"])[0]  # the class has both kinds: passes, as stated
    _ok, why = t.clocks_ok(t.clocks(db, "", rec), ["qgemm2"])
    assert why == ["qgemm2: no nvidia-smi clock sample in this class (>= 1 nsys and >= 1 nvidia-smi sample per class)"]
    readme = (Q / "README.md").read_text()
    assert "no launch with both" not in readme and "per class" in readme


# --- Codex q64 round 6 (#1 fixed by the coordinator: all_present; its regression test; #2 / #3 failing tests first) ----

def test_r6_1_first_output_missing_last_present_is_a_miss(tmp_path):
    pre = _lib_env(tmp_path)
    (tmp_path / "s3").mkdir()
    (tmp_path / "s3/q.json").write_text("{}")  # the last declared output is present ...
    (tmp_path / "s3/q.rc").write_text("0\n")
    (tmp_path / "s3/q.fp").write_text("FP1\n")  # ... with a matching fingerprint and rc 0
    assert _bash(pre + 'fresh s3/q "" "s3/q.csv s3/q.json" a').returncode == 1  # the first (q.csv) is missing
    assert not (tmp_path / "s3/q.rc").exists()


def test_r6_2_a_state_change_during_the_settle_fails_the_run(tmp_path):
    sy = _Sys("inactive")

    def flip(_s):  # the service changes state while the run settles
        sy.state = "inactive" if sy.state == "active" else "active"
    rec, ok = t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8"], 0, run=sy, cold_fn=_cold(), sleep=flip)
    assert not ok and not rec["states_ok"]
    assert rec["runs"][0]["state_before"] != "inactive"
    assert rec["restored_ok"]


def test_r6_2_a_state_change_during_the_cold_run_fails_it(tmp_path):
    sy = _Sys("inactive")
    base = _cold()

    def cold_fn(out, *a):
        r = base(out, *a)
        sy.state = "active" if sy.state == "inactive" else "inactive"  # changed while the engine ran
        return r
    rec, ok = t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8"], 0, run=sy, cold_fn=cold_fn, sleep=lambda s: None)
    assert not ok and not rec["states_ok"] and rec["runs"][0]["state_after"] != rec["runs"][0]["state_before"]


def test_r6_2_steady_states_still_pass(tmp_path):
    rec, ok = t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8"], 0, run=_Sys("inactive"), cold_fn=_cold(),
                      sleep=lambda s: None)
    assert ok and all(r["state_before"] == r["state_after"] for r in rec["runs"])


def test_r6_3_an_ncu_launch_without_nsys_us_makes_the_report_incomplete(tmp_path):
    (tmp_path / "s3").mkdir()
    launches = [{"id": i, "role": r, "dur_us": 5000.0, "nsys_us": 5100.0} for i, r in enumerate(("gate", "up", "down"))]
    (tmp_path / "s3/qgemm2_none.json").write_text(json.dumps({"launches": launches}))
    rep = t.report(tmp_path, _hdr(CFG7), _hdr(CFG15))
    assert not rep["ncu_without_nsys"]
    del launches[1]["nsys_us"]
    (tmp_path / "s3/qgemm2_none.json").write_text(json.dumps({"launches": launches}))
    rep = t.report(tmp_path, _hdr(CFG7), _hdr(CFG15))
    assert rep["ncu_without_nsys"] == ["qgemm2 none launch 1"]
    for r in rep["rows"]:
        r["measured"], r["predicted"] = 1.0, 1.0
    assert t.complete(rep["rows"]) and not t.report_complete(rep)


# --- Codex q64 round 7 (each a failing test first) ----------------------------------------------------------------------

def test_r7_1_settled_waits_then_runs_inside_the_same_process(tmp_path):
    loads, ran, slept = iter([5.0, 4.0, 1.2]), [], []
    rc = t.settled(tmp_path / "x.disturbed", 0.5, ["cmd"], load=lambda: next(loads), sleep=slept.append,
                   run=lambda c: ran.append(c) or 0, max_wait_s=1200, poll_s=15)
    assert rc == 0 and ran == [["cmd"]] and slept == [15, 15] and not (tmp_path / "x.disturbed").exists()


def test_r7_1_settled_marks_a_host_that_never_quiets(tmp_path):
    ran = []
    rc = t.settled(tmp_path / "x.disturbed", 0.5, ["cmd"], load=lambda: 9.0, sleep=lambda s: None,
                   run=lambda c: ran.append(c) or 0, max_wait_s=60, poll_s=15)
    assert rc == 0 and ran == [["cmd"]] and (tmp_path / "x.disturbed").exists()  # measured, marked, verdict fails
    (tmp_path / "x.disturbed").touch()
    t.settled(tmp_path / "x.disturbed", 0.5, ["cmd"], load=lambda: 0.1, sleep=lambda s: None, run=lambda c: 0)
    assert not (tmp_path / "x.disturbed").exists()  # a stale mark from an earlier run is cleared


def test_r7_1_a_competing_job_cannot_slip_between_settle_and_lock(tmp_path):
    """A fake lock: whatever runs between 'quiet' and the measurement must be inside the locked command. The timed
    rows' only settle is `settled` inside `$L ... timeout ...`, and no `quiet` runs outside the lock for them."""
    q = (ROOT / "research/n5/gpu_queue64.sh").read_text()
    for a, b in (("# 4. timed", "# 5. persistence"), ("# 5. persistence", "# 6. CPU")):
        blk = q[q.index(a):q.index(b)]
        code = "\n".join(ln for ln in blk.splitlines() if not ln.lstrip().startswith("#"))
        assert not re.search(r"(^|[;&|]\s*)quiet\b", code, re.M), code  # no settle outside the lock
        runs = [ln for ln in blk.replace("\\\n", " ").splitlines() if ln.lstrip().startswith("step ") and "$L" in ln]
        assert runs and all(re.search(r'\$L\s+env\s+\$E\s+timeout\s+--kill-after=30s\s+\d+\s+\$T64\s+settled\s+'
                                      r'"\$R/\$\S+\.disturbed"\s+"\$QL_IDLE_LOAD"\s+--', ln) for ln in runs), runs
    lock = tmp_path / "lock"
    lock.write_text('#!/bin/bash\necho acquire >> "$LOG"; "$@"; echo release >> "$LOG"\n')
    lock.chmod(0o755)
    log = tmp_path / "order.log"
    code = (f"import sys; sys.path.insert(0, {str(Q)!r}); import q64_tools as t; from pathlib import Path; "
            f"sys.exit(t.settled(Path({str(tmp_path / 'd')!r}), 100.0, ['bash', '-c', 'echo measure >> \"$LOG\"']))")
    r = subprocess.run([str(lock), sys.executable, "-c", code], env={"PATH": "/usr/bin:/bin", "LOG": str(log)},
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert log.read_text().split() == ["acquire", "measure", "release"]  # settle + measure under one hold


def test_r7_2_every_outer_timeout_has_a_kill_after():
    q = (ROOT / "research/n5/gpu_queue64.sh").read_text()
    code = "\n".join(ln.split(" #", 1)[0] for ln in q.splitlines() if not ln.lstrip().startswith("#"))
    uses = re.findall(r"\btimeout\s+(\S+)", code)
    assert uses and all(u == "--kill-after=30s" for u in uses), uses


def test_r7_2_a_sigterm_ignoring_child_dies_within_kill_after(tmp_path):
    b = tmp_path / "bin"
    b.mkdir()
    (b / "nvidia-smi").write_text("#!/bin/bash\nwhile :; do sleep 0.1; done\n")  # a stub: no GPU is touched
    (b / "nvidia-smi").chmod(0o755)
    pidf = tmp_path / "child.pid"
    child = f"trap '' TERM; echo $$ > {pidf}; while :; do sleep 0.2; done"
    import time as _time
    t0 = _time.monotonic()
    r = subprocess.run(["timeout", "--kill-after=2s", "1", sys.executable, str(Q / "q64_tools.py"), "sample",
                        str(tmp_path / "s.csv"), "100", "--", "bash", "-c", child],
                       env={"PATH": f"{b}:/usr/bin:/bin"}, capture_output=True, text=True, timeout=30)
    took = _time.monotonic() - t0
    # KILL after TERM was ignored: 137, or -9 when timeout's group-wide KILL also reaches timeout itself
    assert r.returncode in (137, -9) and took < 1 + 2 + 3, (r.returncode, took)
    _time.sleep(0.3)
    pid = int(pidf.read_text())
    st = Path(f"/proc/{pid}/stat")
    assert not st.exists() or st.read_text().split()[2] == "Z"  # the grandchild is gone too


# --- Codex q64 round 8 + the self-scan (each a failing test first) ------------------------------------------------------

EXP3 = [(4096, 8)] * 3


def _rec3(p, n_cases=3, prompt=4096, n=8, rc=0, ttft=10.0):
    p.write_text(json.dumps({"rc": rc, "cases": [{"prompt_tokens": prompt, "n_tokens": n, "ttft_s": ttft,
                                                    "tokens_sha256": "h"} for _ in range(n_cases)]}))
    return p


def _abba(tmp_path, **kw):
    r = [_rec3(tmp_path / f"{i}.json", **kw) for i in range(4)]
    return [("A", r[0]), ("B", r[1]), ("B", r[2]), ("A", r[3])]


def test_r8_1_ab_needs_exactly_the_expected_requests(tmp_path):
    assert t.ab(_abba(tmp_path), EXP3)[1]
    assert not t.ab(_abba(tmp_path, n_cases=1), EXP3)[1]  # one request each instead of three
    assert not t.ab(_abba(tmp_path, prompt=1024), EXP3)[1]
    assert not t.ab(_abba(tmp_path, n=7), EXP3)[1]
    log = tmp_path / "ab.json"
    runs = [f"{a}={p}" for a, p in _abba(tmp_path, n_cases=1)]
    assert t.main(["ab", str(log), "--expect", "4096:8,4096:8,4096:8", *runs]) == 1


def test_r8_3_scan_a_boolean_is_not_an_rc_or_a_token(tmp_path):
    assert not t.ab(_abba(tmp_path, rc=False), EXP3)[1]  # False == 0 in Python: not an rc
    assert t.rc_ok(0) and not t.rc_ok(False) and not t.rc_ok(None) and not t.rc_ok(0.0)
    rec, ok = t.dense('{"S": 4096, "ttft_ms_median": 2500.0, "first_token": true}', [4096])
    assert not ok
    assert not t.dense('{"S": 4096, "ttft_ms_median": 2500.0, "first_token": 7.0}', [4096])[1]

    def cold_fn(out, *a):
        return {"rc": False, "load_s": 2.0, "cases": [{"ttft_s": 12.0, "tokens_sha256": "x"}]}
    assert not t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8"], 0, run=_Sys(), cold_fn=cold_fn,
                       sleep=lambda s: None)[1]


def test_r8_scan_pm_ab_needs_one_case_per_request(tmp_path):
    def cold_fn(out, *a):
        return {"rc": 0, "load_s": 2.0, "cases": [{"ttft_s": 12.0, "tokens_sha256": "x"}]}
    assert not t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8", "4096:8"], 0, run=_Sys(), cold_fn=cold_fn,
                       sleep=lambda s: None)[1]


def _full_inputs(d):
    """A results tree whose every input passes its own verdict (the values themselves are not checked here)."""
    for s in ("s1", "s2", "s3", "s4", "s5"):
        (d / s).mkdir(exist_ok=True)
    for kv in ("kv8v", "fp16"):  # the queue's step-1 shape, 4096:16
        (d / f"s1/{kv}.json").write_text(json.dumps({"rc": 0, "cases": [{"prompt_tokens": 4096, "n_tokens": 16,
                                                                           "ttft_s": 12.0}]}))
        (d / f"s1/{kv}_clocks.json").write_text(json.dumps({"classes": {}, "missing": []}))
    (d / "s2/dense_clocks.json").write_text(json.dumps({"classes": {}, "missing": []}))
    (d / "s2/dense.json").write_text(json.dumps({"prefillprof": [
        {"S": 4096, "ttft_ms_median": 2500.0, "first_token": 7}, {"S": 13500, "ttft_ms_median": 15000.0,
                                                                   "first_token": 9}]}))
    for kk in ("qgemm2", "flash", "rebuild"):
        for cc in ("none", "locked"):
            (d / f"s3/{kk}_{cc}.json").write_text(json.dumps({"grids_match": True, "missing": [], "launches": []}))
    (d / "s4/ab.json").write_text(json.dumps({"abba": True, "tokens_identical": True, "cases_ok": True, "failed": [],
                                              "disturbed": [], "ratio_median": 1.0}))
    (d / "s5/pm.json").write_text(json.dumps({"tokens_identical": True, "states_ok": True, "restored_ok": True,
                                              "finite": True, "ttft_on_over_off": 1.0, "ready_on_over_off": 0.9,
                                              "runs": [{"run": i, "arm": a, "requests": [[4096, 8]]} for i, a in
                                                       enumerate(("off", "on", "on", "off"), 1)]}))


def test_r8_2_report_validates_the_persistence_flags(tmp_path):
    _full_inputs(tmp_path)
    assert t.input_problems(tmp_path) == []
    for flag, bad in (("tokens_identical", False), ("states_ok", None), ("restored_ok", 0)):
        pm = json.loads((tmp_path / "s5/pm.json").read_text())
        good = pm[flag]
        pm[flag] = bad
        (tmp_path / "s5/pm.json").write_text(json.dumps(pm))
        assert any(flag in x for x in t.input_problems(tmp_path)), flag
        pm[flag] = good
        (tmp_path / "s5/pm.json").write_text(json.dumps(pm))
    pm = json.loads((tmp_path / "s5/pm.json").read_text())
    del pm["restored_ok"]
    (tmp_path / "s5/pm.json").write_text(json.dumps(pm))
    rep = t.report(tmp_path, _hdr(CFG7), _hdr(CFG15))
    assert rep["input_problems"] and not t.report_complete(rep)


@pytest.mark.parametrize("path,patch", [
    ("s1/kv8v.json", {"rc": 1}),
    ("s1/fp16.json", {"rc": False}),
    ("s1/kv8v.json", {"cases": []}),
    ("s1/fp16.json", {"cases": [{"prompt_tokens": 1024, "n_tokens": 16, "ttft_s": 1.0}]}),  # another prompt than kv8v
    ("s1/kv8v_clocks.json", {"missing": ["qgemm2: ..."]}),
    ("s2/dense_clocks.json", {"missing": None}),
    ("s2/dense.json", {"prefillprof": [{"S": 4096, "ttft_ms_median": 2500.0, "first_token": True}]}),
    ("s3/qgemm2_none.json", {"grids_match": False}),
    ("s3/rebuild_locked.json", {"missing": ["Occupancy"]}),
    ("s4/ab.json", {"abba": False}),
    ("s4/ab.json", {"disturbed": ["x"]}),
    ("s4/ab.json", {"cases_ok": None}),
])
def test_r8_scan_report_validates_every_input(tmp_path, path, patch):
    _full_inputs(tmp_path)
    p = tmp_path / path
    rec = json.loads(p.read_text())
    rec.update(patch)
    p.write_text(json.dumps(rec))
    probs = t.input_problems(tmp_path)
    assert probs and any(path.split("/")[1].split(".")[0].split("_")[0] in x for x in probs), probs


def test_r8_scan_a_missing_input_is_a_problem(tmp_path):
    _full_inputs(tmp_path)
    (tmp_path / "s3/flash_locked.json").unlink()
    assert any("flash_locked" in x for x in t.input_problems(tmp_path))


# --- Codex q64 round 9 + the last safety pass (each a failing test first; #4 declined, README) --------------------------

def test_r9_1_cuda_visible_devices_set_at_all_is_refused(tmp_path):
    base = f'LOG={tmp_path}/log; stamp() {{ echo "$1" >> $LOG; }}; . {LIB}; '
    assert _bash(base + "unset CUDA_VISIBLE_DEVICES; cvd_check").returncode == 0
    for v in ("1", "0", ""):
        r = _bash(base + f"export CUDA_VISIBLE_DEVICES='{v}'; cvd_check || exit 1; echo after")  # as the queue
        assert r.returncode == 1 and "after" not in r.stdout
    assert "CUDA_VISIBLE_DEVICES" in (tmp_path / "log").read_text()
    q = (ROOT / "research/n5/gpu_queue64.sh").read_text()
    assert q.index("\ncvd_check") < q.index("\npreflight ")  # before anything else runs


def test_r9_2_shapes_match_the_queue():
    q = (ROOT / "research/n5/gpu_queue64.sh").read_text()
    m = re.search(r"^P=(\d+); N=(\d+);", q, re.M)
    assert m
    p, n = int(m.group(1)), int(m.group(2))
    assert t.S1_REQ == (p, n) == (4096, 16)
    assert "$P:$N" in q[q.index("# 1. the 7B"):q.index("# 2. the dense")]
    assert t.PM_REQ == (p, 8) and "pm-ab \"$R/s5\" \"$BIN\" 3 $ML $P:8" in q


def test_r9_2_s1_records_must_serve_the_queues_request(tmp_path):
    _full_inputs(tmp_path)
    for kv in ("kv8v", "fp16"):
        (tmp_path / f"s1/{kv}.json").write_text(json.dumps({"rc": 0, "cases": [
            {"prompt_tokens": 4096, "n_tokens": 16, "ttft_s": 12.0}]}))
    assert t.input_problems(tmp_path) == []
    for prompt, n in ((1024, 8), (4096, 8), (1024, 16)):  # wrong but matching in both arms
        for kv in ("kv8v", "fp16"):
            (tmp_path / f"s1/{kv}.json").write_text(json.dumps({"rc": 0, "cases": [
                {"prompt_tokens": prompt, "n_tokens": n, "ttft_s": 1.0}]}))
        assert any("4096:16" in x for x in t.input_problems(tmp_path)), (prompt, n)


def _pm_runs(arms):
    return [{"run": i, "arm": a, "requests": [[4096, 8]]} for i, a in enumerate(arms, 1)]


@pytest.mark.parametrize("runs", [None, [], _pm_runs(["off", "on", "on"]), _pm_runs(["off", "off", "on", "on"]),
                                  _pm_runs(["on", "off", "off", "on"]), _pm_runs(["off", "on", "on", "off", "off"]),
                                  "x"])
def test_r9_3_pm_json_needs_four_runs_off_on_on_off(tmp_path, runs):
    _full_inputs(tmp_path)
    pm = json.loads((tmp_path / "s5/pm.json").read_text())
    pm["runs"] = _pm_runs(["off", "on", "on", "off"])
    (tmp_path / "s5/pm.json").write_text(json.dumps(pm))
    assert t.input_problems(tmp_path) == []
    if runs is None:
        del pm["runs"]
    else:
        pm["runs"] = runs
    (tmp_path / "s5/pm.json").write_text(json.dumps(pm))
    assert any("off,on,on,off" in x for x in t.input_problems(tmp_path))


def test_r9_5_kernels_are_clipped_to_the_window(tmp_path):
    kern = [(95 * MS, 105 * MS, "qgemm2_kernel", 296, 2),  # starts 5 ms before the window: 5 ms inside
            (110 * MS, 120 * MS, "prefill_flash_kernel", 4, 29),  # wholly inside: 10 ms
            (139 * MS, 149 * MS, "rebuild_w4_kernel", 148, 112)]  # ends 9 ms after it: 1 ms inside
    db = _db(tmp_path / "w.sqlite", kern, samples=[(100 * MS, 0, 1600)])
    rec = {"cases": [{"start_ns": T0 + 100 * MS, "ttft_s": 0.040, "prompt_tokens": 4096}]}  # window [100, 140) ms
    c = t.clocks(db, "", rec)["classes"]
    assert c["qgemm2"]["gpu_s"] == pytest.approx(0.005) and c["qgemm2"]["launches"] == 1
    assert c["prefill_flash"]["gpu_s"] == pytest.approx(0.010)
    assert c["rebuild_w4"]["gpu_s"] == pytest.approx(0.001)
    assert c["qgemm2"]["nsys_samples"] == 1  # the 100 ms sample, inside the clipped part, still counts


def test_safety_systemctl_calls_are_bounded(tmp_path):
    text = LIB.read_text().replace("\\\n", " ") + (ROOT / "research/n5/gpu_queue64.sh").read_text().replace("\\\n", " ")
    calls = [ln for ln in text.splitlines() if re.search(r"(^|[\s(])systemctl ", ln) and not ln.lstrip().startswith("#")
             and "stamp " not in ln]
    assert calls and all(re.search(r"timeout --kill-after=\S+ \S+ (sudo -n )?systemctl", ln) for ln in calls), calls
    seen = []

    def run(cmd, **kw):
        seen.append(kw.get("timeout"))
        return subprocess.CompletedProcess(cmd, 0, "inactive\n", "")
    t.pm_state(run)
    t.pm_set(False, run)
    assert seen and all(isinstance(x, (int, float)) and 0 < x <= 120 for x in seen)


def test_safety_a_wedged_systemctl_cannot_hang_the_exit_trap(tmp_path):
    env = _stubs(tmp_path, "inactive")
    (tmp_path / "bin/systemctl").write_text("#!/bin/bash\ntrap '' TERM\nsleep 300\n")  # wedged, ignores TERM
    script = (f'D={tmp_path}; stamp() {{ echo "$1" >> $D/log; }}; PM0=inactive; . {LIB}; '
              f'QL_PM_TIMEOUT=1 QL_PM_KILL=1; pm_guard; exit 0')
    r = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "HOST STATE NOT RESTORED" in (tmp_path / "log").read_text()


def test_safety_locked_ncu_is_followed_by_a_clock_check():
    q = (ROOT / "research/n5/gpu_queue64.sh").read_text()
    s3 = q[q.index("# 3. ncu"):q.index("# 4. timed")]
    assert "clocks_unlocked" in s3 and re.search(r'\[ \$cc = locked \] && \{? ?clocks_unlocked', s3)


# --- Codex q64 round 10 (the round-9 diff; each a failing test first) ---------------------------------------------------

def test_r10_1_samples_just_outside_the_window_are_never_credited(tmp_path):
    kern = [(95 * MS, 105 * MS, "qgemm2_kernel", 296, 2), (135 * MS, 145 * MS, "rebuild_w4_kernel", 148, 112)]
    lo_out, hi_out = 100 * MS - 1, 140 * MS  # one ns before lo, and exactly hi (the window is [lo, hi))
    db = _db(tmp_path / "b.sqlite", kern, samples=[(96 * MS, 0, 1700), (lo_out, 0, 1700), (hi_out, 0, 1700),
                                                    (142 * MS, 0, 1700)])
    smi = "\n".join([_smi_line(96 * MS, 1700, 6001, 50.0), _smi_line(143 * MS, 1700, 6001, 50.0)])
    rec = {"cases": [{"start_ns": T0 + 100 * MS, "ttft_s": 0.040, "prompt_tokens": 4096}]}
    c = t.clocks(db, smi, rec)
    for k in ("qgemm2", "rebuild_w4"):
        assert c["classes"][k]["nsys_samples"] == 0 and c["classes"][k]["smi_samples"] == 0, k
    assert not t.clocks_ok(c, ["qgemm2"])[0]  # out-of-window samples cannot satisfy the coverage rule
    ks = [(a, b, n, f"{x}x{y}") for a, b, n, x, y in kern]  # kernels()'s row shape
    assert t.clipped(ks, 100 * MS, 140 * MS) == [(100 * MS, 105 * MS, "qgemm2_kernel", "296x2"),
                                                 (135 * MS, 140 * MS, "rebuild_w4_kernel", "148x112")]
    assert t.clipped(ks, 106 * MS, 134 * MS) == []  # nothing overlaps


def test_r10_2_every_pm_run_must_serve_pm_req(tmp_path):
    _full_inputs(tmp_path)
    pm = json.loads((tmp_path / "s5/pm.json").read_text())
    for x in pm["runs"]:
        x["requests"] = [list(t.PM_REQ)]
    (tmp_path / "s5/pm.json").write_text(json.dumps(pm))
    assert t.input_problems(tmp_path) == []
    for bad in ([[1024, 8]], [], [[4096, 8], [4096, 8]], None, [[4096, True]]):
        pm["runs"][2]["requests"] = bad
        (tmp_path / "s5/pm.json").write_text(json.dumps(pm))
        assert any("4096:8" in x for x in t.input_problems(tmp_path)), bad


def test_r10_2_pm_ab_records_each_runs_requests(tmp_path):
    def cold_fn(out, *a):
        return {"rc": 0, "load_s": 2.0, "cases": [{"prompt_tokens": 4096, "n_tokens": 8, "ttft_s": 12.0,
                                                   "tokens_sha256": "x"}]}
    rec, ok = t.pm_ab(tmp_path, Path("bin"), 3, 4128, ["4096:8"], 0, run=_Sys(), cold_fn=cold_fn,
                      sleep=lambda s: None)
    assert ok and all(r["requests"] == [[4096, 8]] for r in rec["runs"])


def test_dr4_gpc_clock_in_hz_despite_its_mhz_label_is_converted(tmp_path):
    # DR4, 2026-11-12: nsys 2026.x on the GTX 1650 labels the metric 'GPC Clock Frequency [MHz]' but stores Hz
    # (median 1.70e9 against nvidia-smi's 1,695 MHz); the ceilings came out 1e6 too large
    db = _db(tmp_path / "hz.sqlite", [(0, 10 * MS, "qgemm2_kernel", 296, 2)],
             samples=[(1 * MS, 0, 1605000000), (2 * MS, 0, 1605000000), (1 * MS, 1, 1100000000)])
    g = t.gpu_metrics(sqlite3.connect(db))
    assert [v for _, v in g["gpc_mhz"]] == [1605.0, 1605.0] and [v for _, v in g["sys_mhz"]] == [1100.0]
    c = t.clocks(db, "")
    assert c["classes"]["qgemm2"]["gpc_mhz_median"] == 1605
    assert abs(c["classes"]["qgemm2"]["dp4a_ceiling_tops"] - 14 * 64 * 8 * 1605e6 / 1e12) < 1e-9


def test_dr4_a_clock_in_neither_mhz_nor_hz_range_is_refused(tmp_path):
    db = _db(tmp_path / "bad.sqlite", [(0, 10 * MS, "qgemm2_kernel", 296, 2)], samples=[(1 * MS, 0, 1605000)])
    with pytest.raises(SystemExit, match="GPC clock"):
        t.gpu_metrics(sqlite3.connect(db))
