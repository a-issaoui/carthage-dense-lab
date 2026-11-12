#!/usr/bin/env python3
"""N5 G208 queue 63: every pass / fail verdict of the stage-1 measurement queue (research/n5/gpu_queue63.sh), CPU only.

Design: research/n5/plans/2026-11-11_g208_stage1_design.md (H.2 Q3 / Q5 / Q6 / Q7, I.6, Codex rounds 3-6, the
amendments); predictions: research/n5/results/g208/engine_predictions.md. Unit tests: tests/test_q63_verdict.py.
Exit 0 = pass, 1 = fail (the queue's step() makes a failure sticky; gate() stops the queue after a correctness one).

  rope SIDECAR BASE ROWS            the sidecar holds >= ROWS rows and its first rows are BASE's byte for byte (G239)
  replay-args N PG                  the modelled KV8V allocation sequence (1 slot, LO 0) as alloc_probe's `n s` pairs
  replay N PG PROBE_OUT [KV]        Q3: alloc_probe's measured total vs the model's, within 2 MiB
  nsysmem SQLITE SESSION.json       driver-level device memory (nsys --cuda-memory-usage): growth after READY -> JSON
  capacity OUT N S1 S2 S3 [--nsys NSYS.json] [--family F] [--lo MB]
                                    Q5 at one candidate: rules of H.2 Q5 + Codex rounds 3 #3 / 4 #3 (see capacity())
  cert OUT VERDICT.json             the CARTHAGE_BPTS_CERT file {"certified": [{"max_len", "knobs"}]} (G244)
  offset ON.json OFF.json           G233: PF-OV off loads 10.0 MiB lower [calc]; the after-load offset (3.9 [calc])
  record OUT TAG W SCORE NAME=ITEMS:JSONL[,JSONL...] [...] [--sha-from NAME=FILE]
                                    ppllong stdout -> tools/longctx_gate.py's record format; each X.jsonl needs X.rc
                                    = 0 and an X.err without an error (Codex q63 r1 #10)
  delta OUT REF.json CAND.json (--max-nats X | --max-ppl-ratio R)
                                    paired per-window delta through longctx_gate.delta (one implementation); the
                                    upper 95% bound must be <= X nats, or <= ln(R) for a ppl ratio
  family WANT LOG...                every log's `BPTS KV8V: family` line names WANT (round 4 #5: run through auto)
  gsm8k SCORE.json IDS.json MIN_PTS bench/baselines/gsm8k.py score's paired delta: lower 95% bound >= MIN_PTS, both
                                    runs rc 0 over every item of IDS.json
  speed DIR OUT EXPECTED.json       Q6: the round-5 #3 family rule, the I.6 speed gates, K3 == K0, fp16 == Q0a;
                                    exit 2 = inexact (a stop), 1 = a speed gate or a disturbed row, 0 = pass
  ncu CSV T PG                      DT1R / kv8-rows DRAM bytes per launch vs B.2 (15% rule), L2 hit rate
  pg LOG                            the DT1 grid PG = max(PS, PL) from LOG's `BPTS KV8V: family A` line (0 for B)
  nsyskern CSV FAMILY T             verify attention time per pass vs B.2; no fp16 main-cache reader in KV8V
  have SESSION.json BIN K MAX_LEN [--sample-ms MS] REQ...
                                    a session record still valid: rc 0 and q63_session's fingerprint (binary, model
                                    header, arguments, environment, input files) equal to this call's (r1 #7)
  fp BIN ARGS...                    that fingerprint for any other run (ppllong, GSM8K tags)
  same-tokens S1.json S2.json [P:N ...]
                                    two session records exited 0 and emitted the same tokens per request (K3 == K0),
                                    each serving exactly the requests P:N when given
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import statistics
import struct
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
CBIN = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"
CAP_MIB = 3600.0          # the 4 GiB GTX 1650's policy cap (hwfacts.vram_cap_mib)
MIN_RESERVE_MIB = 16.0    # round 3 #3: never below 16 MiB
MODEL_TOL_MIB = 2.0       # H.2 Q3 / Q5: the model within 2 MiB
OFF_FROM = (10240, 3567.8)  # the measured fp16 after-load at 10,240 / LO 0 (X5; Q0a 3,568): anchors the offset
L, KVH, D = 28, 4, 128    # qwen2.5-7b
BPP = {"kv8v": 1024 + 512 + 32, "fp16": 2048}  # cache bytes per position per layer (K fp16 + V int8 + scales)
BW_FLOOR_GBS = (165.0, 173.0)  # 85-90% of ~192 GB/s [estimate] (engine_predictions.md section 1)
LENGTHS = {3952: 4096, 8048: 8192, 9900: 10240}
ROUNDS, Q6_TOKENS = 5, 128  # round 5 #3: 5 interleaved pairs; 128 generated tokens per request  # Q6 prompt -> the design's fixed length (prompt + 128 + 16 <= max_len)
FAMILY_RE = re.compile(r"^BPTS KV8V: family (\w),", re.M)
MIB = 2**20


def num(x: object) -> float:
    """A finite number, else ValueError (Codex q63 r1 #3: NaN compares false, so it must never reach a bound)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"missing or non-finite value {x!r}")
    return float(x)


def session_mod():
    import importlib.util
    if "q63_session" in sys.modules:  # one instance (tests patch its MODEL / TOKENS)
        return sys.modules["q63_session"]
    spec = importlib.util.spec_from_file_location("q63_session", Path(__file__).with_name("q63_session.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["q63_session"] = mod
    spec.loader.exec_module(mod)
    return mod


def load(p: str | Path) -> dict:
    return json.loads(Path(p).read_text())


def emit(out: str | Path | None, rec: dict, ok: bool) -> int:
    rec["passes"] = bool(ok)
    text = json.dumps(rec, indent=1)
    if out:
        Path(out).write_text(text + "\n")
    print(("PASS " if ok else "FAIL ") + json.dumps({k: v for k, v in rec.items() if not isinstance(v, (list, dict))}))
    return 0 if ok else 1


def vm():
    import vram_model_bpts
    return vram_model_bpts


# --- rope ---------------------------------------------------------------------------------------------------------

def rope_tables(path: str | Path) -> tuple[int, int, bytes, bytes]:
    b = Path(path).read_bytes()
    if b[:8] != b"ROPEX001":
        raise SystemExit(f"{path}: not a ROPEX001 sidecar")
    rows, d, _n0 = struct.unpack("<3Q", b[8:32])
    n = rows * d * 2
    if len(b) != 32 + 2 * n:
        raise SystemExit(f"{path}: {len(b)} bytes, a {rows} x {d} sidecar has {32 + 2 * n}")
    return rows, d, b[32:32 + n], b[32 + n:]


def cmd_rope(side: str, base: str, rows: str) -> int:
    r1, d1, c1, s1 = rope_tables(side)
    r0, d0, c0, s0 = rope_tables(base)
    k = r0 * d0 * 2
    ok = d1 == d0 and r1 >= int(rows) and c1[:k] == c0 and s1[:k] == s0
    return emit(None, {"step": "rope", "rows": r1, "base_rows": r0, "base_rows_equal": c1[:k] == c0 and s1[:k] == s0}, ok)


# --- Q3 replay ----------------------------------------------------------------------------------------------------

def sequence(n: int, pg: int, kv: str = "kv8v", lo: float = 0.0, slots: int = 1) -> list[int]:
    m = vm()
    groups, _ = m.allocations(m.header(str(CBIN)), n, slots, lo, kv=kv, dt1_parts=pg)
    return [s for v in groups.values() for s in v]


def runs(seq: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for s in seq:
        if out and out[-1][1] == s:
            out[-1][0] += 1
        else:
            out.append([1, s])
    return out


def probe_total(text: str) -> tuple[float, int]:
    vals = [float(x) for x in re.findall(r": \+(-?\d+(?:\.\d+)?) MiB device", text)]
    return sum(vals), len(vals)


def replay_verdict(seq: list[int], probe_text: str) -> tuple[dict, bool]:
    model = vm().cost(seq) / MIB
    meas, n = probe_total(probe_text)
    want = len(runs(seq))
    rec = {"step": "Q3 replay", "pairs": want, "pairs_measured": n, "model_mib": round(model, 1),
           "measured_mib": round(meas, 1), "diff_mib": round(meas - model, 1), "tol_mib": MODEL_TOL_MIB}
    return rec, n == want and abs(meas - model) <= MODEL_TOL_MIB


# --- nsys driver-level memory --------------------------------------------------------------------------------------

def nsys_memory(db: str | Path, ready_ns: int) -> dict:
    """Live device bytes per process from CUDA_GPU_MEMORY_USAGE_EVENTS: at READY (wall clock) and their maximum after.
    The table, its enums and the session start time must all be there (a missing one is refused, never guessed)."""
    con = sqlite3.connect(str(db))
    have = {r[0] for r in con.execute("select name from sqlite_master where type = 'table'")}
    need = {"CUDA_GPU_MEMORY_USAGE_EVENTS", "ENUM_CUDA_DEV_MEM_EVENT_OPER", "ENUM_CUDA_MEM_KIND",
            "TARGET_INFO_SESSION_START_TIME"}
    if need - have:
        raise SystemExit(f"{db}: lacks {sorted(need - have)} (has {sorted(have)[:40]})")
    t0 = con.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    oper = {i: n.upper() for i, n in con.execute("select id, name from ENUM_CUDA_DEV_MEM_EVENT_OPER")}
    kind = {i: n.upper() for i, n in con.execute("select id, name from ENUM_CUDA_MEM_KIND")}
    per: dict[int, dict] = {}
    for start, pid, nbytes, mk, op in con.execute("select start, globalPid, bytes, memKind, memoryOperationType from "
                                                  "CUDA_GPU_MEMORY_USAGE_EVENTS order by start"):
        if "DEVICE" not in kind.get(mk, ""):
            continue  # pinned / managed host memory is not device memory
        name = oper.get(op, "")
        sign = -1 if ("DEALLOC" in name or "FREE" in name) else 1 if "ALLOC" in name else 0
        if not sign:
            raise SystemExit(f"{db}: memory operation {op} ({name!r}) is neither an allocation nor a free")
        p = per.setdefault(pid, {"live": 0, "at_ready": 0, "max_after": 0, "max_all": 0, "events": 0})
        p["live"] += sign * abs(int(nbytes))
        p["events"] += 1
        p["max_all"] = max(p["max_all"], p["live"])
        if t0 + start < ready_ns:
            p["at_ready"] = p["live"]
        else:
            p["max_after"] = max(p["max_after"], p["live"])
    if not per:
        raise SystemExit(f"{db}: no device memory events")
    pid, p = max(per.items(), key=lambda kv: kv[1]["max_all"])
    after = max(p["max_after"], p["at_ready"])
    return {"pid": pid, "events": p["events"], "live_at_ready_mib": round(p["at_ready"] / MIB, 2),
            "max_live_mib": round(p["max_all"] / MIB, 2), "growth_after_ready_mib": round((after - p["at_ready"]) / MIB, 2)}


def cmd_nsysmem(db: str, sess: str) -> int:
    r = nsys_memory(db, int(load(sess)["ready_ns"]))
    print(json.dumps(r))
    return 0


# --- Q5 capacity --------------------------------------------------------------------------------------------------

def predicted_after_load(n: int, kv: str, pg: int, lo: float = 0.0, slots: int = 1) -> float:
    m = vm()
    off = OFF_FROM[1] - m.predict(str(CBIN), OFF_FROM[0], 1, 0.0)["process_mib_exact"]
    return m.predict(str(CBIN), n, slots, lo, kv=kv, dt1_parts=pg)["process_mib_exact"] + off


def capacity(n: int, sessions: list[dict], nsys: dict | None, family: str | None, pred: float) -> tuple[dict, bool]:
    """Accept N iff (H.2 Q5 + rounds 3 #3 / 4 #3, read together with G.2's 'after-load + 16 <= 3,600'):
    - every run exited 0 at max_len N, resolved the expected family, with one knob vector;
    - after-load equal over the cold starts (0.0 MiB spread);
    - reserve = max(16, the largest runtime growth seen: nvidia-smi peak - after-load over every run, nsys's
      driver-level growth after READY); max(after-load) + reserve <= 3,600 and every observed peak <= 3,600;
    - the model (vram_model_bpts + the 3.9 MiB offset) within 2 MiB of the measured after-load;
    - each run served exactly the protocol's 3 full requests (prompt N - 200, 184 tokens; r1 #6);
    - every number is finite (r1 #3)."""
    try:
        return _capacity(n, sessions, nsys, family, pred)
    except (ValueError, TypeError, KeyError) as e:
        return {"step": "Q5 capacity", "max_len": n, "why_not": [f"invalid record: {e}"]}, False


def _capacity(n: int, sessions: list[dict], nsys: dict | None, family: str | None, pred: float) -> tuple[dict, bool]:
    why = []
    want = [(n - 200, 184)] * 3
    if any([(c["prompt_tokens"], c["n_tokens"]) for c in s.get("cases", [])] != want for s in sessions):
        why.append(f"a run did not serve the 3 full requests {want[0]}")
    if len(sessions) < 3:
        why.append(f"{len(sessions)} cold starts, 3 wanted")
    if any(s.get("rc") != 0 or s.get("max_len") != n for s in sessions):
        why.append("a run did not exit 0 at this max_len")
    fams = {s.get("family") for s in sessions}
    if family and fams != {family}:
        why.append(f"families {sorted(map(str, fams))}, want {family}")
    knobs = [json.dumps(s.get("knobs"), sort_keys=True) for s in sessions]
    if len(set(knobs)) != 1 or sessions[0].get("knobs") is None:
        why.append("the knob vector is missing or differs between runs")
    after = [num(s["device_used_after_load_mib"]) for s in sessions]
    peaks = [max([num(s["device_peak_mib"])] + [num(c["device_used_after_mib"]) for c in s["cases"]]) for s in sessions]
    growth = max(p - a for p, a in zip(peaks, after, strict=True))
    nsys_growth = num(nsys["growth_after_ready_mib"]) if nsys else 0.0
    pred = num(pred)
    reserve = max(MIN_RESERVE_MIB, growth, nsys_growth)
    spread = max(after) - min(after)
    if spread != 0.0:
        why.append(f"after-load spread {spread} MiB")
    if max(after) + reserve > CAP_MIB:
        why.append(f"after-load {max(after)} + reserve {reserve} > {CAP_MIB}")
    if max(peaks) > CAP_MIB:
        why.append(f"peak {max(peaks)} > {CAP_MIB}")
    if abs(max(after) - pred) > MODEL_TOL_MIB:
        why.append(f"model {pred:.1f} vs measured {max(after)}: off by more than {MODEL_TOL_MIB} MiB (a model bug)")
    if nsys is None:
        why.append("no driver-level (nsys) record (round 5 #1)")
    bins = {s.get("binary_sha256") for s in sessions}
    if len(bins) != 1 or None in bins:  # Codex q63 r2 #7: one certificate, one binary
        why.append(f"binaries {sorted(map(str, bins))}: exactly one wanted")
    rec = {"step": "Q5 capacity", "max_len": n, "family": sorted(map(str, fams)), "after_load_mib": after,
           "peak_mib": peaks, "smi_growth_mib": round(growth, 1), "nsys": nsys, "reserve_mib": reserve,
           "model_after_load_mib": round(pred, 1), "model_diff_mib": round(max(after) - pred, 1),
           "knobs": sessions[0].get("knobs") if sessions else None,
           "binary_sha256": sorted({s.get("binary_sha256") for s in sessions}), "why_not": why}
    return rec, not why


def cmd_capacity(a: list[str]) -> int:
    opts = {"--nsys": None, "--family": None, "--lo": "0"}
    for k in list(opts):
        if k in a:
            i = a.index(k)
            opts[k] = a[i + 1]
            del a[i:i + 2]
    out, n, files = a[0], int(a[1]), a[2:]
    sessions = [load(f) for f in files]
    kv = sessions[0].get("env", {}).get("CARTHAGE_BPTS_KV", "fp16") or "fp16"
    pr = sessions[0].get("probe") or {}
    pg = max(pr.get("PS", 0), pr.get("PL", 0)) if sessions[0].get("family") == "A" else 0
    pred = predicted_after_load(n, kv, pg, float(opts["--lo"]))
    rec, ok = capacity(n, sessions, load(opts["--nsys"]) if opts["--nsys"] else None, opts["--family"], pred)
    return emit(out, rec, ok)


def cmd_cert(out: str, verdict: str) -> int:
    v = load(verdict)
    if not v.get("passes") or not v.get("knobs"):
        return emit(None, {"step": "cert", "why": "the capacity verdict did not pass"}, False)
    Path(out).write_text(json.dumps({"certified": [{"max_len": v["max_len"], "knobs": v["knobs"]}],
                                     "binary_sha256": v["binary_sha256"], "verdict": str(verdict)}, indent=1) + "\n")
    return emit(None, {"step": "cert", "file": out, "max_len": v["max_len"]}, True)


def cmd_offset(on: str, off: str) -> int:
    a, b = load(on), load(off)
    raw = vm().predict(str(CBIN), a["max_len"], 1, 0.0)["process_mib_exact"]
    d = num(a["device_used_after_load_mib"]) - num(b["device_used_after_load_mib"])
    rec = {"step": "G233 PF-OV / ENGINE_INIT", "max_len": a["max_len"], "pf_ov_on_mib": a["device_used_after_load_mib"],
           "pf_ov_off_mib": b["device_used_after_load_mib"], "diff_mib": d, "diff_pred_mib": 10.0,
           "offset_measured_mib": round(a["device_used_after_load_mib"] - raw, 1), "offset_pred_mib": 3.9}
    ok = a["rc"] == b["rc"] == 0 and abs(d - 10.0) <= MODEL_TOL_MIB and abs(rec["offset_measured_mib"] - 3.9) <= MODEL_TOL_MIB
    return emit(None, rec, ok)


# --- Q7 records and deltas ------------------------------------------------------------------------------------------

def jsonl_rows(paths: list[str]) -> list[dict]:
    return [json.loads(ln) for p in paths for ln in Path(p).read_text().splitlines() if ln.startswith("{")]


def record(tag: str, w: int, score: int, corpora: dict[str, tuple[str, list[str]]], sha_from: dict[str, str]) -> dict:
    rec = {"tag": tag, "window": w, "score": score, "corpora": {}}
    for name, (items, outs) in corpora.items():
        for o in outs:  # r1 #10: a run that failed (a "non-finite logit" throw included) never makes a record
            rc, err = Path(o).with_suffix(".rc"), Path(o).with_suffix(".err")
            if not rc.exists() or rc.read_text().strip() != "0":
                raise SystemExit(f"{tag} {name}: {o} did not exit 0 ({rc})")
            text = err.read_text(errors="replace") if err.exists() else ""
            if "non-finite" in text:
                raise SystemExit(f"{tag} {name}: {err} reports a non-finite logit")
        rows = jsonl_rows(outs)
        want = sum(1 for ln in Path(items).read_text().splitlines() if ln.strip())
        if len(rows) != want or any(len(r["nll"]) != score or len(r["argmax"]) != score for r in rows):
            raise SystemExit(f"{tag} {name}: {len(rows)} windows, expected {want} x {score}")
        bad = [x for r in rows for x in r["nll"] if not math.isfinite(x)]
        if bad:
            raise SystemExit(f"{tag} {name}: non-finite NLL")
        src = sha_from.get(name, items)
        rec["corpora"][name] = {"nll": [r["nll"] for r in rows], "argmax": [r["argmax"] for r in rows],
                                "items_sha256": hashlib.sha256(Path(src).read_bytes()).hexdigest()}
    return rec


def cmd_record(a: list[str]) -> int:
    sha_from: dict[str, str] = {}
    while "--sha-from" in a:
        i = a.index("--sha-from")
        k, v = a[i + 1].split("=", 1)
        sha_from[k] = v
        del a[i:i + 2]
    out, tag, w, score = a[0], a[1], int(a[2]), int(a[3])
    corpora = {}
    for spec in a[4:]:
        name, rest = spec.split("=", 1)
        items, outs = rest.split(":", 1)
        corpora[name] = (items, outs.split(","))
    rec = record(tag, w, score, corpora, sha_from)
    Path(out).write_text(json.dumps(rec) + "\n")
    print(f"record {tag}: " + ", ".join(f"{n} {len(c['nll'])} windows" for n, c in rec["corpora"].items()))
    return 0


def delta(ref: dict, cand: dict, max_nats: float) -> tuple[dict, bool]:
    import longctx_gate as lg
    import contextlib
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(sys.stderr):  # its PASS is at its own 0.05
        lg.OUT = Path(d)
        (Path(d) / "ref.json").write_text(json.dumps(ref))
        (Path(d) / "cand.json").write_text(json.dumps(cand))
        r = lg.delta("ref", "cand")
    r["reference"], r["candidate"] = ref.get("tag"), cand.get("tag")
    ok = True
    for c in r["corpora"].values():
        c["passes"] = c["d_nll_ci95"][1] <= max_nats + 1e-12
        ok &= c["passes"]
    r["threshold_upper_nats"] = max_nats
    return r, ok


def cmd_delta(a: list[str]) -> int:
    out, ref, cand, how, x = a[0], a[1], a[2], a[3], float(a[4])
    mx = x if how == "--max-nats" else math.log(x) if how == "--max-ppl-ratio" else None
    if mx is None:
        raise SystemExit("delta: --max-nats X | --max-ppl-ratio R")
    r, ok = delta(load(ref), load(cand), mx)
    for c in r["corpora"].values():
        c["ratio_ci95"] = [math.exp(v) for v in c["d_nll_ci95"]]  # a ppl ratio when the windows are ppl chunks
    return emit(out, r, ok)


def cmd_family(want: str, logs: list[str]) -> int:
    got = {log: FAMILY_RE.findall(Path(log).read_text(errors="replace")) for log in logs}
    ok = all(v and set(v) == {want} for v in got.values())
    return emit(None, {"step": "family", "want": want, "found": {k: sorted(set(v)) for k, v in got.items()}}, ok)


def gsm8k_verdict(rows: list[dict], items: int, min_pts: float) -> tuple[dict, bool]:
    """Two paired runs over every item of the set (r1 #8), each run.json rc 0 (r1 #10), a finite lower bound >= MIN.
    Finite logits (r2 #5): GSM8K runs `carthage-bpts session` (bench/baselines/adapter_bpts.py), whose engine never checks
    them (check_finite_logits defaults to false, native/engine_bpts.h:153; only specplain sets it, bpts_main.cpp:717),
    and greedy argmax does not throw on NaN. The verdict can only require a driver.log naming no non-finite logit:
    that is weak evidence, recorded as such (a FIXES row for the engine side)."""
    why = []
    if len(rows) != 2 or any(r.get("n") != items for r in rows):
        why.append(f"want 2 runs of {items} items, got {[r.get('n') for r in rows]}")
    for r in rows:
        rj = Path(str(r.get("run", ""))) / "run.json"
        try:
            rc = load(rj).get("rc")
        except (OSError, ValueError):
            rc = None
        if rc != 0:
            why.append(f"{rj}: rc {rc}")
        log = rj.with_name("driver.log")  # r2 #5: the only finite evidence the session path gives (see the docstring)
        if not log.exists():
            why.append(f"{log}: missing")
        elif "non-finite" in log.read_text(errors="replace"):
            why.append(f"{log}: reports a non-finite logit")
    c = rows[-1] if rows else {}
    try:
        lo = num(c["ci95"][0])
        if lo < min_pts:
            why.append(f"lower bound {lo} < {min_pts}")
    except (KeyError, IndexError, TypeError, ValueError) as e:
        why.append(f"no finite CI: {e}")
    return {"step": "GSM8K D", "finite_evidence": "driver.log only (the session path has no finite check)",
            "acc": [r.get("acc") for r in rows], "n": [r.get("n") for r in rows],
            "delta_pts": c.get("delta_pts"), "ci95": c.get("ci95"), "min_lower_pts": min_pts, "why_not": why}, not why


def cmd_gsm8k(score: str, ids: str, min_pts: str) -> int:
    rec, ok = gsm8k_verdict(load(score), len(json.loads(Path(ids).read_text())), float(min_pts))
    return emit(None, rec, ok)


# --- Q6 speed -----------------------------------------------------------------------------------------------------

def paired(base: list[float], cand: list[float]) -> dict:
    from bench_stats import paired_summary  # the project's paired statistic (bootstrap CI of the median ratio)
    return paired_summary(base, cand, higher_is_better=True)


def speed_rows(d: str | Path) -> dict:
    """{(variant, K): {round: session}} from q6_{fp16|A|B}_k{K}_r{R}.json."""
    rows: dict = {}
    for f in sorted(Path(d).glob("q6_*_k*_r*.json")):
        m = re.fullmatch(r"q6_(fp16|A|B)_k(\d)_r(\d+)\.json", f.name)
        if m:
            s = load(f)
            s["disturbed"] = Path(f"{f}.disturbed").exists()  # the queue's settle() timed out before this row
            rows.setdefault((m.group(1), int(m.group(2))), {})[int(m.group(3))] = s
    return rows


def metric(rows: dict, v: str, k: int, length: int, key: str = "decode_tok_s") -> list[float]:
    out = []
    for r in sorted(rows[(v, k)]):
        c = [c for c in rows[(v, k)][r]["cases"] if LENGTHS.get(c["prompt_tokens"]) == length]
        if len(c) != 1 or c[0][key] is None:
            raise SystemExit(f"{v} K{k} round {r}: no {key} at {length}")
        out.append(num(c[0][key]))
    return out


def select_family(rows: dict) -> dict:
    """Round 5 #3 (pre-registered): K3 tok/s at 10,240 over the interleaved pairs; a family wins iff the paired 95%
    lower bound of its ratio over the other > 1.01; else the same test at 8,192, then 4,096; none decides: B."""
    tried = []
    for length in (10240, 8192, 4096):
        a, b = metric(rows, "A", 3, length), metric(rows, "B", 3, length)
        ab, ba = paired(b, a), paired(a, b)
        tried.append({"length": length, "A_over_B": ab["ratio_median"], "A_over_B_ci95": ab["ratio_ci95"],
                      "B_over_A_ci95": ba["ratio_ci95"]})
        if ab["ratio_ci95"][0] > 1.01:
            return {"family": "A", "decided_at": length, "tried": tried}
        if ba["ratio_ci95"][0] > 1.01:
            return {"family": "B", "decided_at": length, "tried": tried}
    return {"family": "B", "decided_at": None, "tried": tried}


GATES = [(3, 4096, "decode_tok_s", 0.98), (3, 8192, "decode_tok_s", 1.00), (3, 10240, "decode_tok_s", 1.00),
         (0, 4096, "decode_tok_s", 0.98), (3, 10240, "prefill_tok_s", 0.97)]  # I.6; prefill at 9,900 prompt tokens


def speed(rows: dict, expected: dict) -> tuple[dict, bool, bool]:
    """-> (record, exact, speed gates pass). Exactness: K3 == K0 tokens per variant / round / request, and the fp16
    rows' 9,900-token tokens equal Q0a's (the rollback, on the queue's binary)."""
    need = {(v, k) for v in ("fp16", "A", "B") for k in (3, 0)}
    if need - set(rows) or any(set(x) != set(range(1, ROUNDS + 1)) for x in rows.values()):  # r2 #2
        raise SystemExit(f"speed: rows missing, unequal or not rounds 1-{ROUNDS}: "
                         f"{sorted((v, k, sorted(x)) for (v, k), x in rows.items())}")
    want_req = [(p, Q6_TOKENS) for p in LENGTHS]
    for (v, k), by in rows.items():  # r2 #4: every row served exactly the three full requests
        for r, s in by.items():
            got = [(c.get("prompt_tokens"), c.get("n_tokens")) for c in s.get("cases", [])]
            if got != want_req:
                raise SystemExit(f"speed: {v} K{k} round {r} served requests {got}, want {want_req}")
    sel = select_family(rows)
    f = sel["family"]
    gates = []
    for k, length, key, floor in GATES:
        s = paired(metric(rows, "fp16", k, length, key), metric(rows, f, k, length, key))
        gates.append({"K": k, "length": length, "metric": key, "floor": floor, "ratio_median": s["ratio_median"],
                      "ratio_ci95": s["ratio_ci95"], "passes": s["ratio_median"] >= floor})
    mism = []
    for v in ("fp16", "A", "B"):
        for r, s3 in rows[(v, 3)].items():
            s0 = rows[(v, 0)][r]
            for c3, c0 in zip(s3["cases"], s0["cases"], strict=True):
                if c3["tokens_sha256"] != c0["tokens_sha256"]:
                    mism.append(f"{v} round {r} prompt {c3['prompt_tokens']}: K3 != K0")
    want = {c["prompt_tokens"]: c["tokens_sha256"] for c in expected["session_w10240_lo0"]["K3_base"]["cases"]}
    for (v, k), by in rows.items():
        for r, s in by.items():
            if s.get("rc") != 0:
                mism.append(f"{v} K{k} round {r}: rc {s.get('rc')}")
            if v == "fp16":
                for c in s["cases"]:
                    if c["prompt_tokens"] in want and c["tokens_sha256"] != want[c["prompt_tokens"]]:
                        mism.append(f"fp16 K{k} round {r}: tokens at {c['prompt_tokens']} differ from Q0a")
            elif s.get("family") != v:
                mism.append(f"{v} K{k} round {r}: resolved family {s.get('family')}")
    dist = sorted({r for by in rows.values() for r, s in by.items() if s.get("disturbed")})
    rec = {"step": "Q6 speed", "selection": sel, "gates": gates, "exactness_mismatches": mism,
           "rounds": len(rows[("fp16", 3)]), "speed_gates_pass": all(g["passes"] for g in gates) and not dist,
           "disturbed": dist}  # r1 #5: a disturbed row fails the speed verdict (fail closed)
    return rec, not mism, rec["speed_gates_pass"]


def cmd_speed(d: str, out: str, exp: str) -> int:
    rec, exact, _ = speed(speed_rows(d), load(exp))
    env = {"A": "dt1", "B": "kv8"}[rec["selection"]["family"]]
    Path(Path(out).with_name("selection.json")).write_text(json.dumps(
        {"family": rec["selection"]["family"], "CARTHAGE_BPTS_ATTN": env, "rule": "design round 5 #3",
         "selection": rec["selection"]}, indent=1) + "\n")
    emit(out, rec, exact and rec["speed_gates_pass"])  # r1 #1: "passes" covers the gates too
    return 2 if not exact else 0 if rec["speed_gates_pass"] else 1  # 2 = inexact: the queue stops


# --- profilers ----------------------------------------------------------------------------------------------------

NCU_METRICS = "dram__bytes_read.sum,lts__t_sector_hit_rate.pct,launch__grid_size,gpu__time_duration.sum"
NCU_KERNELS = ("decode_tiled_quant_kernel", "decode_attention_rows_kernel")


def ncu_verdict(text: str, t: int, pg: int) -> tuple[dict, bool]:
    """Family A (DT1R, grid KVH * PG x M) or B (kv8-rows, one read for all M rows): measured DRAM bytes per launch
    (one layer) of the most frequent grid vs B.2: one read = T x 1,568 B; DT1R without cross-row L2 reuse = M x that.
    The 15% rule: B within 15% of one read; A within 15% of M reads ('no reuse' holds) - else a model miss to explain."""
    from launch_histogram import ncu_rows
    rows = [(n, m) for n, m in ncu_rows(text, NCU_METRICS) if n in NCU_KERNELS]
    if not rows:
        raise SystemExit("ncu: no DT1 / kv8-rows launch in the capture")
    name, grid = Counter((n, int(m["launch__grid_size"])) for n, m in rows).most_common(1)[0][0]
    sel = [m for n, m in rows if n == name and int(m["launch__grid_size"]) == grid]
    one = t * BPP["kv8v"]
    rows_m = grid // (KVH * pg) if name == "decode_tiled_quant_kernel" and pg else 1
    pred = one * rows_m
    meas = statistics.median(m["dram__bytes_read.sum"] for m in sel)
    rec = {"step": "ncu", "kernel": name, "grid": grid, "rows_M": rows_m, "launches": len(sel), "T": t,
           "bytes_measured": meas, "bytes_one_read": one, "bytes_pred": pred, "measured_over_pred": meas / pred,
           "reads_equivalent": meas / one, "l2_hit_pct": statistics.median(m["lts__t_sector_hit_rate.pct"] for m in sel),
           "us_median": statistics.median(m["gpu__time_duration.sum"] for m in sel) * 1e6}
    return rec, abs(meas / pred - 1) <= 0.15


def dt1_pg(log: str | Path) -> int:
    m = re.search(r"^BPTS KV8V: family (\w), SMs \d+, bps \d+, PS (\d+), PL (\d+),", Path(log).read_text(errors="replace"), re.M)
    if not m:
        raise SystemExit(f"{log}: no `BPTS KV8V: family` line")
    return max(int(m.group(2)), int(m.group(3))) if m.group(1) == "A" else 0


def cmd_ncu(csv: str, t: str, pg: str) -> int:
    rec, ok = ncu_verdict(Path(csv).read_text(), int(t), int(pg))
    return emit(Path(csv).with_suffix(".verdict.json"), rec, ok)


# fp16 main-cache readers of the 7B (verify / decode / prefill); the fp16 row must show one (self-check of the names)
FP16_READERS = [re.compile(p) for p in (r"^decode_attention_kernel\b", r"^prefill_attention_kernel\b",
                                         r"^decode_attention_kv1", r"^prefill_attention_kv1",
                                         r"^decode_attention_rows_kernel<[^,>]+,[^,>]+,\s*(?:\(bool\))?(?:false|0)\b")]
ATTN = {"A": [r"^decode_tiled_quant_kernel\b"],
        "B": [r"^decode_attention_rows_kernel<[^,>]+,[^,>]+,\s*(?:\(bool\))?(?:true|1)\b", r"^decode_attention_kv8_kernel\b"],
        "fp16": [r"^decode_attention_rows_kernel<[^,>]+,[^,>]+,\s*(?:\(bool\))?(?:false|0)\b", r"^decode_attention_kernel\b"]}


def bare(name: str) -> str:
    name = name.replace("(anonymous namespace)::", "").replace("<unnamed>::", "").strip()  # nsys prints the latter
    return name[5:] if name.startswith("void ") else name


def nsys_kern_verdict(rows: list[dict], family: str, t: int) -> tuple[dict, bool]:
    names = [(bare(r["Name"]), int(r["Instances"]), int(r["Total Time (ns)"])) for r in rows]
    fp16 = sorted({n.split("(")[0] for n, _, _ in names if any(p.search(n) for p in FP16_READERS)})
    att = [(n, i, ns) for n, i, ns in names if any(re.search(p, n) for p in ATTN[family])]
    inst, tot = sum(i for _, i, _ in att), sum(ns for _, _, ns in att)
    vpasses = inst / L
    m = 4 if family == "A" else 1  # DT1R re-reads per row (no-reuse bound); kv8-rows / O18b read once
    pred_bytes = L * t * BPP["fp16" if family == "fp16" else "kv8v"] * m
    us = tot / vpasses / 1e3 if vpasses else None
    pred_us = [pred_bytes / (bw * 1e9) * 1e6 for bw in reversed(BW_FLOOR_GBS)]
    rec = {"step": "nsys verify attention", "family": family, "T": t, "kernels": sorted({n.split("(")[0] for n, _, _ in att}),
           "verify_passes": vpasses, "us_per_pass": us, "pred_us_per_pass_at_floor": pred_us, "pred_bytes_per_pass": pred_bytes,
           "measured_over_pred_mid": (us / statistics.mean(pred_us)) if us else None, "fp16_readers": fp16,
           "model_within_15pct": bool(us and pred_us[0] * 0.85 <= us <= pred_us[1] * 1.15)}
    ok = bool(att) and (bool(fp16) if family == "fp16" else not fp16)
    return rec, ok


def cmd_nsyskern(csv: str, family: str, t: str) -> int:
    from analyze_dense_ncu import _nsys_rows
    rec, ok = nsys_kern_verdict(list(_nsys_rows(Path(csv))), family, int(t))
    return emit(Path(csv).with_suffix(".verdict.json"), rec, ok)


def cmd_have(sess: str, binary: str, *args: str) -> int:
    import os
    try:
        s = load(sess)
    except (OSError, ValueError):
        return 1
    m = session_mod()
    want = m.fingerprint(binary, m.canonical(*m.parse_args(args)), os.environ)
    return 0 if s.get("rc") == 0 and s.get("fingerprint") == want else 1


def cmd_fp(binary: str, *args: str) -> int:
    import os
    print(session_mod().fingerprint(binary, list(args), os.environ))
    return 0


def same_tokens(a: dict, b: dict, expect: list[tuple[int, int]] | None = None) -> bool:
    """Both exited 0 with the same tokens per request; with EXPECT, both served exactly those (prompt, n) (r2 #4)."""
    ka = [(c["prompt_tokens"], c["tokens_sha256"]) for c in a.get("cases", [])]
    kb = [(c["prompt_tokens"], c["tokens_sha256"]) for c in b.get("cases", [])]
    shape = all([(c.get("prompt_tokens"), c.get("n_tokens")) for c in x.get("cases", [])] == expect for x in (a, b))
    return a.get("rc") == b.get("rc") == 0 and bool(ka) and ka == kb and (expect is None or shape)


def cmd_same_tokens(x: str, y: str, *expect: str) -> int:
    dist = [f for f in (x, y) if Path(f"{f}.disturbed").exists()]  # r1 #5: fail closed
    exp = [tuple(map(int, e.split(":"))) for e in expect] or None
    return emit(None, {"step": "same tokens", "a": x, "b": y, "disturbed": dist, "expect": exp},
                same_tokens(load(x), load(y), exp) and not dist)


def main(a: list[str]) -> int:
    if not a:
        raise SystemExit(__doc__)
    c, r = a[0], a[1:]
    if c == "rope":
        return cmd_rope(*r)
    if c == "replay-args":
        print(" ".join(f"{n} {s}" for n, s in runs(sequence(int(r[0]), int(r[1])))))
        return 0
    if c == "replay":
        kv = r[3] if len(r) > 3 else "kv8v"
        rec, ok = replay_verdict(sequence(int(r[0]), int(r[1]), kv), Path(r[2]).read_text())
        rec.update(max_len=int(r[0]), dt1_pg=int(r[1]), kv=kv)
        return emit(None, rec, ok)
    cmds = {"nsysmem": cmd_nsysmem, "cert": cmd_cert, "offset": cmd_offset, "gsm8k": cmd_gsm8k, "speed": cmd_speed,
            "ncu": cmd_ncu, "nsyskern": cmd_nsyskern, "have": cmd_have, "fp": cmd_fp, "same-tokens": cmd_same_tokens,
            "pg": lambda log: print(dt1_pg(log)) or 0}
    if c in cmds:
        return cmds[c](*r)
    if c == "capacity":
        return cmd_capacity(r)
    if c == "record":
        return cmd_record(r)
    if c == "delta":
        return cmd_delta(r)
    if c == "family":
        return cmd_family(r[0], r[1:])
    raise SystemExit(f"unknown command {c}\n{__doc__}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
