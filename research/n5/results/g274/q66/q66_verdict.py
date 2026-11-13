#!/usr/bin/env python3
"""N5 G274 queue 66 (research/n5/gpu_queue66.sh): the two verdicts queue 63's q63_verdict.py has no command for, CPU only.
Unit tests: tests/test_q66_verdict.py. Exit 0 = pass, 1 = a gate miss, 2 = inexact or malformed (the queue stops).

  attn WANT FILE...     every FILE names the effective fp16 prefill attention WANT on its engine startup line
                        `BPTS prefill attention: X` (native/engine_bpts.cu): a q63_session.py record (.json: the
                        engine's stderr is its "stderr" string, G293) or a plain-text log (ppllong .err, run.py's
                        driver.log). A file without the line, or with any other value, fails (fail closed).
  ttft DIR OUT REF.json the interleaved TTFT A/B (design Gates, Codex plan #10): DIR/{pa1,pa2}_r{1..5}.json, each one
                        session serving exactly 3,952 / 8,048 / 9,900 : 128 at K3. Exactness first (exit 2): rc 0,
                        the arm's startup line, every pa1 row's tokens == REF's (queue 63's fp16 reference: the
                        guard, every round), every pa2 row's tokens equal across rounds (determinism over fresh
                        processes, plan #11). Then the flip rule (exit 1 on a miss or a disturbed row): the pa2 / pa1
                        ratio of the median TTFTs <= 0.85 at 3,952, and the paired 95% upper bound of the per-round
                        ratio < 1.0 at every length. The [calc] model (pa2 TTFT within 15% of the prediction) is
                        reported, not gated: a miss is a model bug to register (CLAUDE.md rule 5).
  same-nll A.jsonl B.jsonl N
                        the first N ppllong lines of A and B are byte for byte identical, after each is validated as a
                        row with an nll list (a real q63 row is {"nll", "argmax"}: no field legitimately differs). The
                        pa1 guard for queue 63's NLL references (its session guard proves tokens, not NLLs).
  sample OUT ROOT_PID STOP
                        (background, until STOP exists, ROOT_PID is gone or SIGTERM) one line per second "t busy own": /proc/stat's busy jiffies and
                        the CPU jiffies of ROOT_PID's process tree (utime + stime + cutime + cstime of every live
                        descendant, read children before parents so a reaped child is never missed) (Codex q66 r3 #2)
  burst SAMPLES T0 T1   a timed row [T0, T1] is disturbed (exit 1) when the baseline before T0 is not idle (mean
                        foreign cores >= 1, settle()'s idle + 1) or any 2-second window inside the row reaches baseline
                        + 1 foreign cores; foreign = busy - own. A sampler gap > 3 s or too few samples exits 2
Exit 2 on a missing round, a malformed or unreadable input, or bad arguments (the diagnostic is on stderr).
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "tools"))

ATTN_RE = re.compile(r"^BPTS prefill attention: (\S+)", re.M)  # tests/test_bpts_prefill_pa2.py's LINE
REQS = [(3952, 128), (8048, 128), (9900, 128)]  # queue 63's Q6 requests (q6_fp16_k3_r1.json)
ROUNDS = 5
FLIP_LENGTH, FLIP_MAX_RATIO = 3952, 0.85  # median TTFT improves >= 15% at 3,952
PRED_PA2_S = {3952: 11.7, 8048: 28.0, 9900: 37.5}  # [calc] design "Prediction" (G284's KV8V proxy)
MODEL_TOL = 0.15
EXCLUDED_FIELDS: tuple[str, ...] = ()  # q63/q7/fp16_ppl512.jsonl and fp16_w12288_wt2.jsonl rows: {"nll", "argmax"} only
SHA_RE = re.compile(r"[0-9a-f]{64}")
PROC = Path("/proc")
WINDOW_S, MAX_GAP_S, MIN_BASE_S = 2.0, 3.0, 5.0
MAX_SAMPLE_S = 3 * 3600  # a timed row's own timeout is 1,800 s
HZ = os.sysconf("SC_CLK_TCK")
IDLE_MAX_CORES = 1.0  # settle()'s rule (idle + 1, one runnable process) as foreign cores: an idle host measures ~0.1


class Malformed(Exception):
    """An input the verdict cannot judge: a missing round, a bad record, a bad argument (exit 2)."""


def startup_text(path: str | Path) -> str:
    """The engine's stderr in FILE: a session record's "stderr" string, else the file's text."""
    text = Path(path).read_text(errors="replace")
    if Path(path).suffix == ".json":
        rec = json.loads(text)
        if not isinstance(rec, dict) or not isinstance(rec.get("stderr"), str):
            raise ValueError(f"{path}: a .json file must be a session record with a stderr string")
        return rec["stderr"]
    return text


def attention(path: str | Path) -> list[str]:
    return ATTN_RE.findall(startup_text(path))


def cmd_attn(want: str, files: list[str]) -> int:
    if not files:
        raise SystemExit("attn WANT FILE...")
    found, ok = {}, True
    for f in files:
        try:
            got = attention(f)
        except (OSError, ValueError) as e:
            found[f], ok = f"unreadable: {e}", False
            continue
        found[f] = sorted(set(got))
        ok &= bool(got) and set(got) == {want}
    print(json.dumps({"step": "prefill attention", "want": want, "found": found, "passes": ok}))
    return 0 if ok else 1


def load_rows(d: str | Path) -> dict[str, dict[int, dict]]:
    rows: dict[str, dict[int, dict]] = {"pa1": {}, "pa2": {}}
    for f in sorted(Path(d).glob("pa*_r*.json")):
        m = re.fullmatch(r"(pa1|pa2)_r(\d+)\.json", f.name)
        if m:
            s = json.loads(f.read_text())
            if not isinstance(s, dict):
                raise Malformed(f"{f}: not a session record")
            s["_path"] = str(f)
            s["disturbed"] = Path(f"{f}.disturbed").exists()  # the queue's settle() timed out before this row
            rows[m.group(1)][int(m.group(2))] = s
    return rows


def ttft(rows: dict[str, dict[int, dict]], ref: dict) -> tuple[dict, bool, bool]:
    """-> (record, exact, flip rule passes)."""
    from bench_stats import paired_summary  # the project's paired statistic (bootstrap CI of the median ratio)

    want_rounds = set(range(1, ROUNDS + 1))
    if any(set(by) != want_rounds for by in rows.values()):
        raise Malformed(f"ttft: want rounds 1-{ROUNDS} per arm, got {({a: sorted(by) for a, by in rows.items()})}")
    for name, rec in [("reference", ref)] + [(f"{a} round {r}", x) for a, by in rows.items() for r, x in by.items()]:
        for c in rec.get("cases", []) if isinstance(rec.get("cases"), list) else []:
            t = c.get("tokens_sha256") if isinstance(c, dict) else None
            if not isinstance(t, str) or not SHA_RE.fullmatch(t):  # Codex q66 r3 #1
                raise Malformed(f"ttft: {name}: tokens_sha256 {t!r} is not 64 lowercase hex")
    ref_tok = {c["prompt_tokens"]: c["tokens_sha256"] for c in ref.get("cases", [])}
    if [(c.get("prompt_tokens"), c.get("n_tokens")) for c in ref.get("cases", [])] != REQS or ref.get("rc") != 0:
        raise Malformed(f"ttft: the reference must be an rc 0 session serving exactly {REQS}")
    bad: list[str] = []
    for a, by in rows.items():
        for r, s in sorted(by.items()):
            got = [(c.get("prompt_tokens"), c.get("n_tokens")) for c in s.get("cases", [])]
            if s.get("rc") != 0 or got != REQS:
                bad.append(f"{a} round {r}: rc {s.get('rc')}, requests {got} (want {REQS})")
                continue
            att = attention(s["_path"])
            if not att or set(att) != {a}:
                bad.append(f"{a} round {r}: startup line says {att}")
            if a == "pa1":
                bad += [f"pa1 round {r} prompt {c['prompt_tokens']}: tokens differ from the fp16 reference"
                        for c in s["cases"] if c["tokens_sha256"] != ref_tok[c["prompt_tokens"]]]
    if not bad:
        first = rows["pa2"][1]["cases"]
        bad += [f"pa2 round {r} prompt {c['prompt_tokens']}: tokens differ from round 1 (nondeterministic)"
                for r, s in sorted(rows["pa2"].items()) for c, c1 in zip(s["cases"], first, strict=True)
                if c["tokens_sha256"] != c1["tokens_sha256"]]
    if bad:
        return {"step": "q66 TTFT A/B", "exactness_mismatches": bad, "passes": False}, False, False
    lengths = []
    for i, (p, _) in enumerate(REQS):
        t = {a: [num(rows[a][r]["cases"][i].get("ttft_s"), f"{a} round {r} ttft_s at {p}") for r in range(1, ROUNDS + 1)]
             for a in ("pa1", "pa2")}
        med = {a: statistics.median(v) for a, v in t.items()}
        s = paired_summary(t["pa1"], t["pa2"], higher_is_better=False)
        miss = med["pa2"] / PRED_PA2_S[p] - 1
        lengths.append({"prompt_tokens": p, "ttft_s": t, "median_s": med, "ratio_of_medians": med["pa2"] / med["pa1"],
                        "ratio_median": s["ratio_median"], "ratio_ci95": s["ratio_ci95"],
                        "no_regression": s["ratio_ci95"][1] < 1.0, "predicted_pa2_s": PRED_PA2_S[p],
                        "pa2_vs_prediction": miss, "model_within_15pct": abs(miss) <= MODEL_TOL})
    gain = next(x for x in lengths if x["prompt_tokens"] == FLIP_LENGTH)["ratio_of_medians"] <= FLIP_MAX_RATIO
    dist = sorted(f"{a} r{r}" for a, by in rows.items() for r, s in by.items() if s["disturbed"])
    flip = gain and all(x["no_regression"] for x in lengths) and not dist
    rec = {"step": "q66 TTFT A/B", "rounds": ROUNDS, "lengths": lengths, "gain_at_3952": gain, "disturbed": dist,
           "flip_rule": f"ratio of medians <= {FLIP_MAX_RATIO} at {FLIP_LENGTH}; ratio_ci95 upper < 1.0 everywhere",
           "exactness_mismatches": [], "passes": flip}
    return rec, True, flip


def num(x: object, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
        raise Malformed(f"{what}: {x!r} is not a finite positive number")
    return float(x)


def cmd_ttft(d: str, out: str, ref: str) -> int:
    rec, exact, flip = ttft(load_rows(d), json.loads(Path(ref).read_text()))
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec.get(k) for k in ("passes", "gain_at_3952", "disturbed", "exactness_mismatches")}))
    return 2 if not exact else 0 if flip else 1


def same_nll(a: str | Path, b: str | Path, n: int) -> tuple[dict, bool]:
    rows = []
    for p in (a, b):
        lines = Path(p).read_bytes().splitlines()[:n]
        for i, x in enumerate(lines):
            r = json.loads(x)
            if not isinstance(r, dict) or not isinstance(r.get("nll"), list) or not r["nll"]:
                raise Malformed(f"{p} window {i + 1}: not a ppllong row with an nll list")
        rows.append(lines)
    diff = [i + 1 for i, (x, y) in enumerate(zip(*rows, strict=False)) if x != y]  # Codex q66 r3 #3: the bytes
    ok = n > 0 and len(rows[0]) == len(rows[1]) == n and not diff
    return {"step": "same nll", "a": str(a), "b": str(b), "windows": n, "got": [len(r) for r in rows],
            "differing_windows": diff, "passes": ok}, ok


def proc_stat(pid: int, proc: Path) -> tuple[int, int] | None:
    """(ppid, utime + stime + cutime + cstime) from /proc/PID/stat; None if it is gone."""
    try:
        f = (proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return int(f[1]), int(f[11]) + int(f[12]) + int(f[13]) + int(f[14])


def sample_once(root: int, proc: Path = PROC) -> tuple[int, int]:
    """(/proc/stat busy jiffies, ROOT's tree CPU jiffies). The tree is built first, then read deepest first: a child
    reaped between two reads is then counted twice (a transient under-report), never zero times."""
    ppid = {}
    for d in proc.iterdir():
        if d.name.isdigit() and (st := proc_stat(int(d.name), proc)):
            ppid[int(d.name)] = st[0]
    kids: dict[int, list[int]] = {}
    for c, p in ppid.items():
        kids.setdefault(p, []).append(c)
    order, stack = [], [(root, 0)]
    while stack:
        pid, depth = stack.pop()
        order.append((depth, pid))
        stack += [(c, depth + 1) for c in kids.get(pid, [])]
    own = sum(st[1] for _, pid in sorted(order, reverse=True) if (st := proc_stat(pid, proc)))
    cpu = (proc / "stat").read_text().splitlines()[0].split()
    busy = sum(int(cpu[i]) for i in (1, 2, 3, 6, 7, 8))  # user nice system irq softirq steal
    return busy, own


def cmd_sample(out: str, root: str, stop: str) -> int:
    """Until STOP exists, ROOT_PID is gone, SIGTERM, or MAX_SAMPLE_S: a sampler can never be left running."""
    import signal
    import time
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    pid, t_end = int(root), time.time() + MAX_SAMPLE_S
    with open(out, "w") as f:
        while not Path(stop).exists() and (PROC / str(pid)).exists() and time.time() < t_end:
            t = time.time()
            busy, own = sample_once(pid)
            f.write(f"{t:.3f} {busy} {own}\n")
            f.flush()
            time.sleep(max(0.0, 1.0 - (time.time() - t)))
    return 0


def burst(rows: list[tuple[float, float, float]], t0: float, t1: float) -> tuple[dict, bool]:
    def fc(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
        return max(0.0, ((b[1] - a[1]) - (b[2] - a[2])) / HZ / (b[0] - a[0]))
    pre = [r for r in rows if r[0] <= t0]
    row = [r for r in rows if t0 - 1.0 <= r[0] <= t1 + 1.0]
    if len(pre) < 2 or pre[-1][0] - pre[0][0] < MIN_BASE_S or len(row) < 3:
        raise Malformed(f"burst: too few samples ({len(pre)} before the row, {len(row)} in it)")
    if row[0][0] > t0 + MAX_GAP_S or row[-1][0] < t1 - MAX_GAP_S:
        raise Malformed("burst: the samples do not cover the row")
    gaps = [b[0] - a[0] for a, b in zip(rows, rows[1:], strict=False)]
    if min(gaps) <= 0 or max(gaps) > MAX_GAP_S:
        raise Malformed(f"burst: sampler gap {max(gaps):.1f} s (or time went backwards)")
    base = fc(pre[0], pre[-1])
    win, j = [], 0
    for i, a in enumerate(row):  # each window: the first sample >= WINDOW_S after a
        j = max(j, i + 1)
        while j < len(row) and row[j][0] - a[0] < WINDOW_S - 0.5:
            j += 1
        if j < len(row):
            win.append(fc(a, row[j]))
    peak = max(win) if win else float("nan")
    bad = not (base < IDLE_MAX_CORES and peak < base + 1.0)  # Codex q66 r2 #2: the baseline itself must be idle
    return {"step": "row burst", "base_cores": round(base, 3), "peak_2s_cores": round(peak, 3), "windows": len(win),
            "idle_max_cores": IDLE_MAX_CORES, "disturbed": bad}, bad


def fin(x: str) -> float:
    f = float(x)
    if not math.isfinite(f):
        raise ValueError(f"{x!r} is not finite")
    return f


def _main(a: list[str]) -> int:
    if a[:1] == ["attn"] and len(a) >= 3:
        return cmd_attn(a[1], a[2:])
    if a[:1] == ["same-nll"] and len(a) == 4:
        rec, ok = same_nll(a[1], a[2], int(a[3]))
        print(json.dumps(rec))
        return 0 if ok else 1
    if a[:1] == ["ttft"] and len(a) == 4:
        return cmd_ttft(a[1], a[2], a[3])
    if a[:1] == ["sample"] and len(a) == 4:
        return cmd_sample(a[1], a[2], a[3])
    if a[:1] == ["burst"] and len(a) == 4:
        rows = []
        for ln in Path(a[1]).read_text().splitlines():
            x = ln.split()
            if len(x) != 3:
                raise Malformed(f"burst: bad sample line {ln!r}")
            rows.append((fin(x[0]), fin(x[1]), fin(x[2])))
        rec, bad = burst(rows, fin(a[2]), fin(a[3]))
        print(json.dumps(rec))
        return 1 if bad else 0
    raise Malformed(f"bad arguments {a}\n{__doc__}")


def main(a: list[str]) -> int:
    try:
        return _main(a)
    except (Malformed, OSError, ValueError, KeyError, TypeError, IndexError) as e:  # Codex q66 r1 #4: exit 2
        print(f"q66_verdict: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
