"""N5 G208 queue 63 (research/n5/gpu_queue63.sh): the verdict, record and parsing helpers under
research/n5/results/g208/q63/, on synthetic inputs. CPU only (the VRAM model reads the 7B's header, not the GPU)."""
import hashlib
import importlib.util
import json
import math
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT / "research/n5/results/g208/q63"
sys.path.insert(0, str(Q))  # the helpers import each other


def _load(name):  # research/ is outside the import path (as tests/test_long_gates_score.py)
    spec = importlib.util.spec_from_file_location(name, Q / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


q63_verdict = v = _load("q63_verdict")
q63_session = _load("q63_session")
q63_items = _load("q63_items")

HAVE_CBIN = v.CBIN.exists()
needs_cbin = pytest.mark.skipif(not HAVE_CBIN, reason="the 7B .cbin is not on this host")


# --- q63_session parsing ---------------------------------------------------------------------------------------------

def test_startup_lines_give_family_probe_and_knobs():
    lines = ["hwtune: something", "BPTS KV8V: family A, SMs 14, bps 1, PS 1, PL 3, MINPOS 1024",
             'BPTS knobs: {"kv": "kv8v", "family": "A", "max_len": 13696}']
    s = q63_session.parse_startup(lines)
    assert s["family"] == "A" and s["probe"] == {"sms": 14, "bps": 1, "PS": 1, "PL": 3, "MINPOS": 1024}
    assert s["knobs"]["max_len"] == 13696
    assert q63_session.parse_startup(['BPTS knobs: {"kv": "fp16"}'])["family"] is None  # fp16 mode: no family line


def test_smi_streams_give_device_and_own_process_peaks():
    dev = "3500\n3584\n\n3586\nbogus\n"
    apps = "123, 3570\n999, 4000\n123, 3576\n"
    assert q63_session.peaks(dev, apps, 123) == (3586.0, 3576.0, 3)
    assert q63_session.peaks("", "", 1) == (None, None, 0)


def test_request_spec():
    assert q63_session.parse_req("9900:128") == (9900, 128)
    with pytest.raises(SystemExit):
        q63_session.parse_req("0:5")


def test_truncated_windows_keep_the_last_ids(tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("1 2 3 4 5\n6 7 8 9 10\n")
    q63_items.truncate(src, tmp_path / "b.txt", keep=3)
    assert (tmp_path / "b.txt").read_text() == "3 4 5\n8 9 10\n"
    with pytest.raises(SystemExit):
        q63_items.truncate(src, tmp_path / "c.txt", keep=6)


# --- rope -----------------------------------------------------------------------------------------------------------

def sidecar(path, rows, d=4, n0=2, bump=None):
    cos = bytearray(b"".join(int(i).to_bytes(2, "little") for i in range(rows * d)))
    sin = bytearray(b"".join(int(i + 7).to_bytes(2, "little") for i in range(rows * d)))
    if bump is not None:
        cos[bump] ^= 1
    path.write_bytes(b"ROPEX001" + rows.to_bytes(8, "little") + d.to_bytes(8, "little") + n0.to_bytes(8, "little")
                     + bytes(cos) + bytes(sin))
    return str(path)


def test_rope_sidecar_extends_the_base(tmp_path):
    base = sidecar(tmp_path / "b.bin", 5)
    assert v.cmd_rope(sidecar(tmp_path / "s.bin", 8), base, "8") == 0
    assert v.cmd_rope(sidecar(tmp_path / "s.bin", 8), base, "9") == 1          # too few rows
    assert v.cmd_rope(sidecar(tmp_path / "t.bin", 8, bump=3), base, "8") == 1  # a base row differs


# --- Q3 replay --------------------------------------------------------------------------------------------------------

def test_runs_and_probe_total():
    assert v.runs([5, 5, 7, 5]) == [[2, 5], [1, 7], [1, 5]]
    text = "2 x 5 B (0.0 KiB): +2.0 MiB device (sum 0.00 MiB)\n1 x 7 B (0.0 KiB): +0.0 MiB device (sum 0.00 MiB)\n"
    assert v.probe_total(text) == (2.0, 2)


def test_replay_verdict_tolerance(monkeypatch):
    class M:
        @staticmethod
        def cost(seq):
            return 100 * v.MIB
    monkeypatch.setattr(v, "vm", lambda: M)
    seq = [1, 1, 2]
    ok_text = "2 x 1 B: +98.5 MiB device\n1 x 2 B: +0.0 MiB device\n"
    assert v.replay_verdict(seq, ok_text)[1]
    assert not v.replay_verdict(seq, "2 x 1 B: +97.0 MiB device\n1 x 2 B: +0.0 MiB device\n")[1]  # 3 MiB off
    assert not v.replay_verdict(seq, "2 x 1 B: +100.0 MiB device\n")[1]  # a pair missing (the probe died)


@needs_cbin
def test_replay_args_cover_the_modelled_sequence():
    seq = v.sequence(13696, 0)
    assert sum(n for n, _ in v.runs(seq)) == len(seq) and len(seq) > 100


# --- nsys driver-level memory ---------------------------------------------------------------------------------------

def nsys_db(path, events, t0=1_000_000_000):
    con = sqlite3.connect(str(path))
    con.execute("create table TARGET_INFO_SESSION_START_TIME (utcEpochNs integer, utcTime text, localTime text)")
    con.execute("insert into TARGET_INFO_SESSION_START_TIME values (?, '', '')", (t0,))
    con.execute("create table ENUM_CUDA_DEV_MEM_EVENT_OPER (id integer, name text, label text)")
    con.executemany("insert into ENUM_CUDA_DEV_MEM_EVENT_OPER values (?, ?, '')",
                    [(0, "CUDA_DEV_MEM_EVENT_OPR_ALLOCATION"), (1, "CUDA_DEV_MEM_EVENT_OPR_DEALLOCATION")])
    con.execute("create table ENUM_CUDA_MEM_KIND (id integer, name text, label text)")
    con.executemany("insert into ENUM_CUDA_MEM_KIND values (?, ?, '')",
                    [(0, "CUDA_MEMOPR_MEMORY_KIND_PAGEABLE"), (1, "CUDA_MEMOPR_MEMORY_KIND_DEVICE"),
                     (2, "CUDA_MEMOPR_MEMORY_KIND_PINNED")])
    con.execute("create table CUDA_GPU_MEMORY_USAGE_EVENTS (start integer, globalPid integer, bytes integer, "
                "memKind integer, memoryOperationType integer)")
    con.executemany("insert into CUDA_GPU_MEMORY_USAGE_EVENTS values (?, ?, ?, ?, ?)", events)
    con.commit()
    con.close()
    return path


def test_nsys_growth_after_ready(tmp_path):
    mib = v.MIB
    ev = [(10, 7, 100 * mib, 1, 0), (20, 7, 50 * mib, 2, 0),   # device 100 MiB before READY; pinned ignored
          (40, 7, 4 * mib, 1, 0), (50, 7, 2 * mib, 1, 0),       # after READY: a graph and a transient
          (60, 7, 2 * mib, 1, 1),                                # the transient freed
          (15, 9, 1 * mib, 1, 0)]                                # another process (smaller)
    r = v.nsys_memory(nsys_db(tmp_path / "a.sqlite", ev), 1_000_000_030)
    assert r["pid"] == 7 and r["live_at_ready_mib"] == 100 and r["max_live_mib"] == 106
    assert r["growth_after_ready_mib"] == 6


def test_nsys_missing_tables_are_refused(tmp_path):
    con = sqlite3.connect(str(tmp_path / "b.sqlite"))
    con.execute("create table X (a)")
    con.close()
    with pytest.raises(SystemExit, match="lacks"):
        v.nsys_memory(tmp_path / "b.sqlite", 0)


# --- Q5 capacity ------------------------------------------------------------------------------------------------------

def sess(after=3584.0, peak=3588.0, fam="B", n=13696, rc=0, knobs=None):
    return {"rc": rc, "max_len": n, "family": fam, "knobs": knobs or {"kv": "kv8v", "max_len": n},
            "device_used_after_load_mib": after, "device_peak_mib": peak, "binary_sha256": "x",
            "cases": [{"prompt_tokens": n - 200, "n_tokens": 184, "device_used_after_mib": after + 4}] * 3}


NSYS = {"growth_after_ready_mib": 4.0}


def test_capacity_accepts_the_g2_candidate():
    rec, ok = v.capacity(13696, [sess(), sess(), sess()], NSYS, "B", 3583.8)
    assert ok, rec["why_not"]
    assert rec["reserve_mib"] == 16.0  # growth 4 MiB < the 16 MiB floor


@pytest.mark.parametrize("bad, why", [
    (lambda s: [s(), s(), s(after=3585.0, peak=3589.0)], "spread"),
    (lambda s: [s(after=3585.0), s(after=3585.0), s(after=3585.0)], "reserve"),     # 3,585 + 16 > 3,600
    (lambda s: [s(), s(), s(peak=3601.0)], "peak"),
    (lambda s: [s(), s(), s(fam="A")], "families"),
    (lambda s: [s(), s(), s(knobs={"kv": "kv8v", "max_len": 1})], "knob"),
    (lambda s: [s(), s(), s(rc=1)], "exit 0"),
    (lambda s: [s(), s()], "cold starts"),
    (lambda s: [s(), s(), {**s(), "cases": []}], "full requests"),                   # r1 #6: a load-only record
    (lambda s: [s(), s(), {**s(), "cases": s()["cases"][:2]}], "full requests"),
    (lambda s: [s(), s(), {**s(), "cases": [{**c, "n_tokens": 1} for c in s()["cases"]]}], "full requests"),
])
def test_capacity_refusals(bad, why):
    rec, ok = v.capacity(13696, bad(sess), NSYS, "B", 3583.8)
    assert not ok and any(why in w for w in rec["why_not"]), rec["why_not"]


@pytest.mark.parametrize("field", ["device_peak_mib", "device_used_after_load_mib", "case", "nsys", "missing"])
def test_capacity_refuses_non_finite_or_missing_numbers(field):
    """Codex r1 #3: NaN compares false against every bound, so a NaN peak used to pass; now any non-finite or missing
    number fails the candidate."""
    runs, nsys = [sess(), sess(), sess()], dict(NSYS)
    if field == "case":
        runs[2] = {**runs[2], "cases": [{**c, "device_used_after_mib": float("nan")} for c in runs[2]["cases"]]}
    elif field == "nsys":
        nsys["growth_after_ready_mib"] = float("inf")
    elif field == "missing":
        runs[0] = {k: x for k, x in runs[0].items() if k != "device_peak_mib"}
    else:
        runs[1] = {**runs[1], field: float("nan")}
    rec, ok = v.capacity(13696, runs, nsys, "B", 3583.8)
    assert not ok and rec["why_not"], rec


def test_capacity_reserve_follows_the_largest_growth_and_the_model_bound():
    rec, ok = v.capacity(13696, [sess(after=3570.0, peak=3590.0)] * 3, NSYS, "B", 3570.0)
    assert ok and rec["reserve_mib"] == 20.0  # nvidia-smi growth 20 MiB above after-load
    rec, ok = v.capacity(13696, [sess(after=3570.0, peak=3574.0)] * 3, {"growth_after_ready_mib": 31.0}, "B", 3570.0)
    assert not ok and rec["reserve_mib"] == 31.0  # the driver-level growth the 20 ms sampler missed
    rec, ok = v.capacity(13696, [sess()] * 3, NSYS, "B", 3580.0)
    assert not ok and any("model" in w for w in rec["why_not"])  # 4 MiB off the model: a model bug
    rec, ok = v.capacity(13696, [sess()] * 3, None, "B", 3583.8)
    assert not ok and any("nsys" in w for w in rec["why_not"])


def test_cert_is_written_only_for_a_passing_verdict(tmp_path):
    rec, ok = v.capacity(13696, [sess()] * 3, NSYS, "B", 3583.8)
    p = tmp_path / "v.json"
    v.emit(p, rec, ok)
    assert v.cmd_cert(str(tmp_path / "cert.json"), str(p)) == 0
    c = json.loads((tmp_path / "cert.json").read_text())
    assert c["certified"] == [{"max_len": 13696, "knobs": {"kv": "kv8v", "max_len": 13696}}]
    v.emit(p, rec, False)
    assert v.cmd_cert(str(tmp_path / "cert2.json"), str(p)) == 1 and not (tmp_path / "cert2.json").exists()


@needs_cbin
def test_predicted_after_load_matches_the_design_ledger():
    assert round(v.predicted_after_load(13696, "kv8v", 0), 1) == 3583.8  # G.2 / engine_predictions section 3
    assert round(v.predicted_after_load(10240, "fp16", 0), 1) == 3567.8  # the anchor itself


# --- Q7 records and deltas ----------------------------------------------------------------------------------------------

def ppllong_out(path, windows, shift=0.0, rc="0", err="[window 0] mean NLL 1.0\n"):
    """A ppllong run as the queue's pl() leaves it: TAG.jsonl, TAG.err, TAG.rc."""
    path.write_text("".join(json.dumps({"nll": [x + shift for x in w], "argmax": [1] * len(w)}) + "\n" for w in windows))
    path.with_suffix(".err").write_text(err)
    if rc is not None:
        path.with_suffix(".rc").write_text(rc + "\n")
    return str(path)


def test_record_and_ppl_ratio_gate(tmp_path):
    items = tmp_path / "items.txt"
    items.write_text("1 2\n3 4\n5 6\n")
    w = [[1.0, 2.0], [1.5, 1.5], [3.0, 1.0]]
    ref = v.record("ref", 2, 2, {"wt2": (str(items), [ppllong_out(tmp_path / "r.jsonl", w)])}, {})
    same = v.record("c", 2, 2, {"wt2": (str(items), [ppllong_out(tmp_path / "c.jsonl", w, 0.0005)])}, {})
    worse = v.record("d", 2, 2, {"wt2": (str(items), [ppllong_out(tmp_path / "d.jsonl", w, 0.01)])}, {})
    r, ok = v.delta(ref, same, math.log(1.002))
    assert ok and abs(r["corpora"]["wt2"]["d_nll"] - 0.0005) < 1e-12
    assert not v.delta(ref, worse, math.log(1.002))[1]
    assert v.delta(ref, worse, 0.05)[1]  # the long-NLL threshold (D_NLL_MAX) is looser


def test_record_refuses_short_or_non_finite_output(tmp_path):
    items = tmp_path / "items.txt"
    items.write_text("1 2\n3 4\n")
    with pytest.raises(SystemExit, match="windows"):
        v.record("x", 2, 2, {"wt2": (str(items), [ppllong_out(tmp_path / "a.jsonl", [[1.0, 2.0]])])}, {})
    with pytest.raises(SystemExit, match="non-finite"):
        v.record("x", 2, 2, {"wt2": (str(items), [ppllong_out(tmp_path / "b.jsonl", [[1.0, float("nan")]] * 2)])}, {})


@pytest.mark.parametrize("rc, err, why", [("1", "", "exit 0"), (None, "", "exit 0"),
                                          ("0", "ppllong: non-finite logit at index 3, window 1 row 0\n", "non-finite")])
def test_record_requires_rc_0_and_no_non_finite_error(tmp_path, rc, err, why):
    """Codex r1 #10: every bpts quality mode throws 'non-finite logit' on any non-finite value of a scored row
    (native/bpts_score.h), so the run exits non-zero; a record needs rc 0 and no such error, even with every line."""
    items = tmp_path / "items.txt"
    items.write_text("1 2\n")
    out = ppllong_out(tmp_path / "a.jsonl", [[1.0, 2.0]], rc=rc, err=err)
    with pytest.raises(SystemExit, match=why):
        v.record("x", 2, 2, {"wt2": (str(items), [out])}, {})


def test_record_sha_from_pairs_truncated_windows(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("1 2 3\n")
    b.write_text("2 3\n")
    out = ppllong_out(tmp_path / "o.jsonl", [[1.0]])
    r = v.record("x", 2, 1, {"wt2": (str(b), [out])}, {"wt2": str(a)})
    assert r["corpora"]["wt2"]["items_sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()


def test_family_and_gsm8k(tmp_path):
    log = tmp_path / "x.err"
    log.write_text("BPTS KV8V: family B, SMs 14, bps 1, PS 1, PL 3, MINPOS 1024\n")
    assert v.cmd_family("B", [str(log)]) == 0 and v.cmd_family("A", [str(log)]) == 1
    (tmp_path / "y.err").write_text("no line\n")
    assert v.cmd_family("B", [str(log), str(tmp_path / "y.err")]) == 1



def gsm_runs(tmp_path, rcs=(0, 0)):
    dirs = []
    for i, rc in enumerate(rcs):
        d = tmp_path / f"run{i}"
        d.mkdir()
        (d / "run.json").write_text(json.dumps({"rc": rc}))
        (d / "driver.log").write_text("ok\n")
        dirs.append(str(d))
    return dirs


def test_gsm8k_gate(tmp_path):
    a, b = gsm_runs(tmp_path)
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps([[1]] * 5))  # the item count comes from the set's file (r1 #8)
    s = tmp_path / "s.json"
    s.write_text(json.dumps([{"run": a, "acc": 0.8, "n": 5}, {"run": b, "acc": 0.8, "n": 5, "delta_pts": -1.0,
                                                               "ci95": [-1.9, 0.1]}]))
    assert v.cmd_gsm8k(str(s), str(ids), "-2") == 0
    s.write_text(json.dumps([{"run": a, "acc": 0.8, "n": 5}, {"run": b, "acc": 0.8, "n": 5, "delta_pts": -2.0,
                                                               "ci95": [-3.1, -0.9]}]))
    assert v.cmd_gsm8k(str(s), str(ids), "-2") == 1


@pytest.mark.parametrize("case", ["n_short", "one_row", "nan_ci", "rc"])
def test_gsm8k_gate_refusals(tmp_path, case):
    """r1 #8: every item of the set in both runs; r1 #3: a finite bound; r1 #10: both runs exited 0."""
    a, b = gsm_runs(tmp_path, (0, 1) if case == "rc" else (0, 0))
    rows = [{"run": a, "acc": 0.8, "n": 5}, {"run": b, "acc": 0.8, "n": 5, "delta_pts": 0.0, "ci95": [-0.5, 0.5]}]
    if case == "n_short":
        rows[1]["n"] = 1
    elif case == "one_row":
        rows = rows[:1]
    elif case == "nan_ci":
        rows[1]["ci95"] = [float("nan"), 0.5]
    rec, ok = v.gsm8k_verdict(rows, 5, -2.0)
    assert not ok and rec["why_not"]


# --- Q6 speed ---------------------------------------------------------------------------------------------------------

EXP = {"session_w10240_lo0": {"K3_base": {"cases": [{"prompt_tokens": 9900, "tokens_sha256": "q0a9900"}]}}}


def write_rows(d, tok, rounds=5, noise=0.002):
    """tok(variant, K, length) -> decode tok/s; prefill = 150 tok/s for all; tokens identical K3 / K0."""
    for r in range(1, rounds + 1):
        for var in ("fp16", "A", "B"):
            for k in (3, 0):
                eps = 1 + noise * ((r % 3) - 1)
                cases = [{"prompt_tokens": p, "n_tokens": 128, "decode_tok_s": tok(var, k, length) * eps, "prefill_tok_s": 150.0 * eps,
                          "tokens_sha256": "q0a9900" if p == 9900 else f"{var}{p}"} for p, length in v.LENGTHS.items()]
                (d / f"q6_{var}_k{k}_r{r}.json").write_text(json.dumps(
                    {"rc": 0, "family": None if var == "fp16" else var, "cases": cases}))


def test_family_a_wins_at_10240(tmp_path):
    write_rows(tmp_path, lambda var, k, n: {"fp16": 10.0, "A": 10.6, "B": 10.2}[var])
    rec, exact, gates = v.speed(v.speed_rows(tmp_path), EXP)
    assert exact and rec["selection"]["family"] == "A" and rec["selection"]["decided_at"] == 10240 and gates


def test_no_family_decides_then_b_and_the_gates(tmp_path):
    write_rows(tmp_path, lambda var, k, n: {"fp16": 10.0, "A": 9.95, "B": 10.0}[var])
    rec, exact, gates = v.speed(v.speed_rows(tmp_path), EXP)
    assert rec["selection"] == {"family": "B", "decided_at": None, "tried": rec["selection"]["tried"]}
    assert exact and gates  # B == fp16: every floor (0.98 / 1.00 / 0.97) holds at ratio 1.0


def test_fallback_to_8192_and_a_gate_miss(tmp_path):
    write_rows(tmp_path, lambda var, k, n: {"fp16": 10.0, "A": 10.0 if n == 10240 else 9.0, "B": 10.0}[var])
    rec, _, gates = v.speed(v.speed_rows(tmp_path), EXP)
    assert rec["selection"]["family"] == "B" and rec["selection"]["decided_at"] == 8192
    write_rows(tmp_path, lambda var, k, n: {"fp16": 10.0, "A": 9.0, "B": 9.7}[var])
    rec, exact, gates = v.speed(v.speed_rows(tmp_path), EXP)
    assert rec["selection"]["family"] == "B" and exact and not gates  # 0.97x < 0.98 at 4,096


def test_speed_exactness(tmp_path):
    write_rows(tmp_path, lambda var, k, n: 10.0)
    p = tmp_path / "q6_B_k0_r2.json"
    s = json.loads(p.read_text())
    s["cases"][0]["tokens_sha256"] = "other"
    p.write_text(json.dumps(s))
    p2 = tmp_path / "q6_fp16_k3_r1.json"
    s = json.loads(p2.read_text())
    for c in s["cases"]:
        c["tokens_sha256"] = "x" if c["prompt_tokens"] == 9900 else c["tokens_sha256"]
    p2.write_text(json.dumps(s))
    (tmp_path / "q6_A_k3_r4.json.disturbed").write_text("")
    rec, exact, _ = v.speed(v.speed_rows(tmp_path), EXP)
    assert not exact and rec["disturbed"] == [4]
    assert any("B round 2" in m for m in rec["exactness_mismatches"])
    assert any("differ from Q0a" in m for m in rec["exactness_mismatches"])
    (tmp_path / "q6_A_k3_r5.json").unlink()
    with pytest.raises(SystemExit, match="unequal"):
        v.speed(v.speed_rows(tmp_path), EXP)


# --- profilers ---------------------------------------------------------------------------------------------------------

def ncu_csv(launches):
    out = ['"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"']
    for i, (name, grid, nbytes, hit) in enumerate(launches):
        for m, u, x in (("dram__bytes_read.sum", "Mbyte", nbytes / 1e6), ("lts__t_sector_hit_rate.pct", "%", hit),
                        ("launch__grid_size", "", grid), ("gpu__time_duration.sum", "usecond", 100.0)):
            out.append(f'"{i}","void {name}<7, false, true, false>(int)","{m}","{u}","{x}"')
    return "\n".join(out) + "\n"


def test_ncu_dt1r_no_reuse_and_kv8_rows_one_read():
    t = 9900
    one = t * v.BPP["kv8v"]
    a = ncu_csv([("decode_tiled_quant_kernel", 48, 4 * one, 5.0)] * 5 + [("decode_tiled_quant_kernel", 12, one, 1.0)])
    rec, ok = v.ncu_verdict(a, t, 3)
    assert ok and rec["rows_M"] == 4 and rec["grid"] == 48 and abs(rec["reads_equivalent"] - 4) < 1e-6
    rec, ok = v.ncu_verdict(ncu_csv([("decode_tiled_quant_kernel", 48, 1.3 * one, 70.0)] * 3), t, 3)
    assert not ok and abs(rec["reads_equivalent"] - 1.3) < 1e-6  # L2 reuse: the B.2 'no reuse' bound is a miss
    rec, ok = v.ncu_verdict(ncu_csv([("decode_attention_rows_kernel", 112, 1.1 * one, 2.0)] * 3), t, 0)
    assert ok and rec["rows_M"] == 1


def kern(name, inst, ns):
    return {"Name": name, "Instances": str(inst), "Total Time (ns)": str(ns)}


def test_nsys_kernels_fp16_reader_check_and_time_per_pass():
    t = 9900
    b = [kern("void decode_attention_rows_kernel<4, 4, true, false>(const __half *)", 28 * 10, 28 * 10 * 90_000),
         kern("void prefill_flash_kernel<1>(int)", 100, 1)]
    rec, ok = v.nsys_kern_verdict(b, "B", t)
    assert ok and rec["verify_passes"] == 10 and rec["fp16_readers"] == []
    assert rec["us_per_pass"] == pytest.approx(28 * 90.0)
    bad = b + [kern("void decode_attention_rows_kernel<4, 4, false, false>(const __half *)", 28, 1)]
    assert not v.nsys_kern_verdict(bad, "B", t)[1]  # an fp16 main-cache reader in a KV8V row
    f = [kern("void decode_attention_rows_kernel<(int)4, (int)4, (bool)0, (bool)0>(const __half *)", 28, 1)]
    assert v.nsys_kern_verdict(f, "fp16", t)[1]  # the fp16 row shows its reader: the names are recognised
    assert not v.nsys_kern_verdict(b, "fp16", t)[1]


def test_have_reuses_only_a_matching_fingerprint(tmp_path, monkeypatch):
    """Codex r1 #7: a stored record is reused only while the binary, the model header / size, the arguments, the
    CARTHAGE_* / OMP_* environment and the files they name are unchanged; the lock's flag and nsys / ncu's injection
    variables do not count."""
    model, toks, binary, rope = (tmp_path / n for n in ("m.cbin", "t.i32", "bin", "rope.bin"))
    model.write_bytes(b"CBIN0001" + (4).to_bytes(8, "little") + b"{}  " + b"x" * 100)
    toks.write_bytes(b"\0" * 64)
    binary.write_bytes(b"abc")
    rope.write_bytes(b"r1")
    monkeypatch.setattr(q63_session, "MODEL", model)
    monkeypatch.setattr(q63_session, "TOKENS", toks)
    for k in [k for k in __import__("os").environ if k.startswith(("CARTHAGE_", "OMP_", "CUDA_"))]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("CARTHAGE_BPTS_KV", "kv8v")
    monkeypatch.setenv("CARTHAGE_ROPE_TABLE", str(rope))
    args = ["3", "4096", "--sample-ms", "100", "1000:32"]

    def store():
        fp = q63_session.fingerprint(binary, q63_session.canonical(*q63_session.parse_args(args)), __import__("os").environ)
        s = tmp_path / "s.json"
        s.write_text(json.dumps({"rc": 0, "fingerprint": fp}))
        return str(s)
    s = store()
    assert v.cmd_have(s, str(binary), *args) == 0
    monkeypatch.setenv("CARTHAGE_GPU_LOCK_HELD", "1")
    monkeypatch.setenv("CUDA_INJECTION64_PATH", "/x")
    assert v.cmd_have(s, str(binary), *args) == 0                        # not part of the run's identity
    assert v.cmd_have(s, str(binary), "3", "4096", "1000:32") == 1      # another sampling period
    assert v.cmd_have(s, str(binary), "0", "4096", "--sample-ms", "100", "1000:32") == 1
    monkeypatch.setenv("CARTHAGE_BPTS_ATTN", "dt1")
    assert v.cmd_have(s, str(binary), *args) == 1                        # another environment
    monkeypatch.delenv("CARTHAGE_BPTS_ATTN")
    rope.write_bytes(b"r2")
    assert v.cmd_have(s, str(binary), *args) == 1                        # a file the environment names changed
    rope.write_bytes(b"r1")
    model.write_bytes(model.read_bytes() + b"y")
    assert v.cmd_have(s, str(binary), *args) == 1                        # the model's size changed
    s = store()
    binary.write_bytes(b"abd")
    assert v.cmd_have(s, str(binary), *args) == 1                        # another binary
    assert v.cmd_have(str(tmp_path / "missing.json"), str(binary), *args) == 1
    s2 = tmp_path / "f.json"
    s2.write_text(json.dumps({"rc": 1, "fingerprint": json.loads(Path(s).read_text())["fingerprint"]}))
    assert v.cmd_have(str(s2), str(binary), *args) == 1                  # a failed run is never reused


def test_same_tokens():
    a = {"rc": 0, "cases": [{"prompt_tokens": 5, "tokens_sha256": "x"}]}
    assert v.same_tokens(a, json.loads(json.dumps(a)))
    assert not v.same_tokens(a, {"rc": 0, "cases": [{"prompt_tokens": 5, "tokens_sha256": "y"}]})
    assert not v.same_tokens(a, {**a, "rc": 1}) and not v.same_tokens({"rc": 0, "cases": []}, {"rc": 0, "cases": []})


# --- Codex q63 round 1: the speed verdict's status, disturbed rows, the ppl windows -------------------------------------

def test_cmd_speed_fails_when_a_gate_misses_although_the_tokens_are_exact(tmp_path):
    """r1 #1: exact tokens but K3 0.90x at every length -> "passes": false, exit 1 (not 0); inexact -> exit 2 (stop)."""
    write_rows(tmp_path, lambda var, k, n: {"fp16": 10.0, "A": 9.0, "B": 9.0}[var])
    exp = tmp_path / "exp.json"
    exp.write_text(json.dumps(EXP))
    out = tmp_path / "verdict.json"
    assert v.cmd_speed(str(tmp_path), str(out), str(exp)) == 1
    assert json.loads(out.read_text())["passes"] is False
    assert json.loads((tmp_path / "selection.json").read_text())["family"] == "B"
    write_rows(tmp_path, lambda var, k, n: 10.0)
    assert v.cmd_speed(str(tmp_path), str(out), str(exp)) == 0 and json.loads(out.read_text())["passes"] is True
    p = tmp_path / "q6_A_k0_r1.json"
    s = json.loads(p.read_text())
    s["cases"][1]["tokens_sha256"] = "other"
    p.write_text(json.dumps(s))
    assert v.cmd_speed(str(tmp_path), str(out), str(exp)) == 2


def test_a_disturbed_row_fails_closed(tmp_path):
    """r1 #5: a row whose settle() never reached a quiet host fails the speed verdict and the cap K3 == K0 check."""
    write_rows(tmp_path, lambda var, k, n: 10.0)
    (tmp_path / "q6_fp16_k0_r3.json.disturbed").write_text("")
    rec, exact, gates = v.speed(v.speed_rows(tmp_path), EXP)
    assert exact and not gates and rec["disturbed"] == [3]
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"rc": 0, "cases": [{"prompt_tokens": 5, "tokens_sha256": "x"}]}))
    b = tmp_path / "b.json"
    b.write_text(a.read_text())
    assert v.cmd_same_tokens(str(a), str(b)) == 0
    (tmp_path / "b.json.disturbed").write_text("")
    assert v.cmd_same_tokens(str(a), str(b)) == 1


def test_ppl_windows_need_all_583_chunks(tmp_path):
    """r1 #9: a token file holding 582 complete chunks is refused, not written as a shorter set."""
    src = tmp_path / "t.i32"
    import numpy as np
    np.arange(582 * 512 + 100, dtype=np.int32).tofile(src)
    with pytest.raises(SystemExit, match="583 expected"):
        q63_items.ppl512(tmp_path, src)
    np.arange(583 * 512 + 3, dtype=np.int32).tofile(src)
    f = q63_items.ppl512(tmp_path, src)
    assert len(f.read_text().splitlines()) == 583


# --- Codex q63 round 2 --------------------------------------------------------------------------------------------------

def test_speed_needs_all_five_rounds(tmp_path):
    """r2 #2: arms holding only rounds 1-4 (equal lengths) must not pass or select a family."""
    write_rows(tmp_path, lambda var, k, n: 10.0, rounds=4)
    with pytest.raises(SystemExit, match="rounds"):
        v.speed(v.speed_rows(tmp_path), EXP)


@pytest.mark.parametrize("bad", ["short", "prompt", "extra"])
def test_speed_needs_the_three_full_requests_in_every_row(tmp_path, bad):
    """r2 #4: a row that returned 2 tokens per request (or other prompts) is refused, not timed."""
    write_rows(tmp_path, lambda var, k, n: 10.0)
    for k in (3, 0):  # both K rows, so K3 == K0 still holds and only the shape check can catch it
        p = tmp_path / f"q6_A_k{k}_r2.json"
        s = json.loads(p.read_text())
        if bad == "short":
            s["cases"] = [{**c, "n_tokens": 2} for c in s["cases"]]
        elif bad == "prompt":
            s["cases"][0]["prompt_tokens"] = 1000
        else:
            s["cases"].append(dict(s["cases"][0]))
        p.write_text(json.dumps(s))
    with pytest.raises(SystemExit, match="requests"):
        v.speed(v.speed_rows(tmp_path), EXP)


def test_same_tokens_checks_the_requested_shape(tmp_path):
    a = {"rc": 0, "cases": [{"prompt_tokens": 5, "n_tokens": 2, "tokens_sha256": "x"}]}
    assert v.same_tokens(a, a) and not v.same_tokens(a, a, [(5, 128)])
    b = {"rc": 0, "cases": [{"prompt_tokens": 5, "n_tokens": 128, "tokens_sha256": "x"}]}
    assert v.same_tokens(b, b, [(5, 128)])


def test_capacity_needs_exactly_one_binary():
    """r2 #7: three otherwise identical runs from two binaries never certify."""
    runs = [sess(), sess(), {**sess(), "binary_sha256": "y"}]
    rec, ok = v.capacity(13696, runs, NSYS, "B", 3583.8)
    assert not ok and any("binar" in w for w in rec["why_not"])
    rec, ok = v.capacity(13696, [{**sess(), "binary_sha256": None}] * 3, NSYS, "B", 3583.8)
    assert not ok


def test_model_identity_covers_every_byte_and_is_cached(tmp_path, monkeypatch):
    """r2 #6: a same-size change of a weight byte (outside the header) changes the identity; the full-file hash is
    cached by (path, size, mtime_ns) in Q63_SHA_CACHE."""
    m = tmp_path / "m.cbin"
    m.write_bytes(b"CBIN0001" + (2).to_bytes(8, "little") + b"{}" + b"w" * 1000)
    cache = tmp_path / "cache.json"
    monkeypatch.setenv("Q63_SHA_CACHE", str(cache))
    a = q63_session.model_id(m)
    assert cache.exists() and str(m.resolve()) in cache.read_text()
    b = bytearray(m.read_bytes())
    b[500] ^= 1
    m.write_bytes(bytes(b))  # same size, new mtime
    assert q63_session.model_id(m) != a
    st = m.stat()
    key = q63_session.cache_key(m)
    cache.write_text(json.dumps({key: "f" * 64}))  # a cached entry for exactly this (path, size, mtime) is used
    assert q63_session.file_sha(m) == "f" * 64 and st.st_size == m.stat().st_size


def test_gsm8k_needs_finite_evidence_from_both_runs(tmp_path):
    """r2 #5: the GSM8K session path has no finite check (check_finite_logits is false outside specplain,
    native/bpts_main.cpp:717), so the only evidence is the absence of an error in each run's driver.log; a missing log
    or one naming a non-finite logit fails."""
    a, b = gsm_runs(tmp_path)
    rows = [{"run": a, "acc": 0.8, "n": 5}, {"run": b, "acc": 0.8, "n": 5, "delta_pts": 0.0, "ci95": [-0.5, 0.5]}]
    for d in (a, b):
        (Path(d) / "driver.log").write_text("BPTS KV8V: family B, SMs 14\n")
    rec, ok = v.gsm8k_verdict(rows, 5, -2.0)
    assert ok, rec["why_not"]
    (Path(b) / "driver.log").write_text("terminate: non-finite logit at index 7\n")  # NaN injection
    assert not v.gsm8k_verdict(rows, 5, -2.0)[1]
    (Path(b) / "driver.log").unlink()
    assert not v.gsm8k_verdict(rows, 5, -2.0)[1]


def test_delta_log_shows_only_the_queue_threshold(tmp_path, capsys):
    """DR5 (2026-11-12): longctx_gate.delta printed its own '-> PASS' (0.05 nats) above the ppl gate's FAIL; its lines
    now go to stderr, so stdout carries only this verdict."""
    items = tmp_path / "items.txt"
    items.write_text("1 2\n3 4\n5 6\n")
    w = [[1.0, 2.0], [1.5, 1.5], [3.0, 1.0]]
    ref = v.record("ref", 2, 2, {"wt2": (str(items), [ppllong_out(tmp_path / "r.jsonl", w)])}, {})
    worse = v.record("d", 2, 2, {"wt2": (str(items), [ppllong_out(tmp_path / "d.jsonl", w, 0.01)])}, {})
    capsys.readouterr()
    assert not v.delta(ref, worse, math.log(1.002))[1]
    assert "-> PASS" not in capsys.readouterr().out


def test_nsyskern_file_keeps_the_pass_count(tmp_path):
    """DR7 (2026-11-12): the verdict's own "passes" (pass / fail) overwrote the verify-pass count in the written JSON."""
    csv = tmp_path / "k_cuda_gpu_kern_sum.csv"
    csv.write_text("Time (%),Total Time (ns),Instances,Avg (ns),Name\n"
                   '50.0,2520000,280,9000,"void decode_attention_rows_kernel<4, 4, true, false>(const __half *)"\n')
    assert v.cmd_nsyskern(str(csv), "B", "9900") == 0
    rec = json.loads(csv.with_suffix(".verdict.json").read_text())
    assert rec["passes"] is True and rec["verify_passes"] == 10


def test_session_request_file_for_profilers(tmp_path):
    """DR8 (2026-11-12): python dies under ncu (its injection: 'unknown encoding: utf-8-sig'), so the ncu rows drive
    `carthage-bpts session` directly from a request file: 'G N' + the first P ids of the token file."""
    src = tmp_path / "t.i32"
    import numpy as np
    np.arange(10, dtype=np.int32).tofile(src)
    out = tmp_path / "req.txt"
    q63_items.request(4, 7, out, src)
    assert out.read_text() == "G 7 0 1 2 3\n"
    with pytest.raises(SystemExit):
        q63_items.request(11, 7, out, src)


def test_dt1_grid_from_the_startup_line(tmp_path):
    log = tmp_path / "x.log"
    log.write_text("POWER: x\nBPTS KV8V: family A, SMs 14, bps 1, PS 1, PL 3, MINPOS 1024\n")
    assert v.dt1_pg(log) == 3
    log.write_text("BPTS KV8V: family B, SMs 14, bps 1, PS 1, PL 3, MINPOS 1024\n")
    assert v.dt1_pg(log) == 0
    log.write_text("nothing\n")
    with pytest.raises(SystemExit):
        v.dt1_pg(log)


def test_nsys_kernel_names_in_an_anonymous_namespace_are_recognised():
    """Queue 63, 2026-11-12: nsys prints the anonymous namespace as '<unnamed>::' (seen on the family-A DT1 kernel), not
    '(anonymous namespace)::'; the name cleaner must strip both, or family A counts zero verify passes."""
    a = [kern("void <unnamed>::decode_tiled_quant_kernel<(int)7, (bool)0, (bool)1, (bool)0>(const __half *)",
              28 * 10, 28 * 10 * 600_000)]
    rec, ok = v.nsys_kern_verdict(a, "A", 9900)
    assert ok and rec["verify_passes"] == 10, rec
    assert v.bare("void (anonymous namespace)::k<1>(int)") == v.bare("void <unnamed>::k<1>(int)") == "k<1>(int)"
