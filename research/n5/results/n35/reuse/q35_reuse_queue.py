#!/usr/bin/env python3
"""N35 KAT stage 6 P3 on the real file: warm-turn TTFT, exactness and snapshot economics of prefix reuse, and the decode
noise floor (N5 G619 h, G607 round 4, G618 b, G612 c; 2026-11-19).

The conversation: P12's 4,031-row prompt (the levers queue's prompt source, ../route/routes10.npz) is turn 1; each
next turn is the previous prompt + its 16-token greedy answer + the next 784 corpus ids (800 new rows), 26 turns, up to
24,031 rows (turn 21: 20,031). Everything on kat-dev.cbin behind CARTHAGE_Q35_LAYOUT=1 at max_len 24,576, P12's fitted
expert cache, through the C ABI (runtime/native_dense.py, ABI 16) in a worker process (this file, --worker).

Budget about 30 minutes [estimate, BUDGET_MIN below; a process is killed at three times its step's budget, a stated
bound], plus the quiet-host wait before the timed rows (up to 60 minutes, recorded). Cheap fail-fast steps first:

  preflight     P12's refusals (the lock, the binary's source stamp, the file, RAM >= 19 GiB, scratch >= 20 GB, the
                GPU idle), the C ABI library's stamp, the turn plan inside max_len and the corpus
  warm          one untraced `session` load writes the GEMV choice cache (G191 2b), so no later load tunes
  conv_warm     one engine, reuse on (cdense_set_reuse 512): a 12-row warm-up, then the 26 turns. Each turn streams 16
                tokens (TTFT = the first token's callback after the call), except the exactness turns (EXACT_TURNS),
                which run debug_generate (every step's logits hashed). After each: cdense_reuse_stats, the state
                digest, the process's RSS and peak RSS (/proc/self/status), MemAvailable
  cold          one engine, reuse off (each request reset, prefilled from row 0): the warm-up, the exactness turns
                first (tokens, the sha256 and FNV of every step's logits, the state digest: a mismatch stops the
                queue), then the cold timed turns (COLD_TURNS; tokens and state digest held too)
  decode_floor  one `session` load, the levers queue's OFF arm (CARTHAGE_PA2=0 CARTHAGE_AS1=0, P12's knobs): the warm-up
                and three repeat rows of 129 greedy tokens on P12's 4,031-row prompt: the noise floor at 4,096 against
                P12's 32.04 tok/s and the OFF arm's 29.20 / 29.24 (G618 b)
  verdict       results/q35_reuse.json: predicted against measured, labelled, scrubbed

Every step logs the load average and the CPU seconds of processes outside this queue's tree (N5 G606). Helpers are
imported from ../p12/q35_p12_queue.py, ../levers/q35_levers_queue.py (and its ../drill module) and
tests/q35_serving_child.py (the logits digests).

    python3 tools/measuring_lock.py run -- python3 -P research/n5/results/n35/reuse/q35_reuse_queue.py --scratch <scratch>
    python3 -P research/n5/results/n35/reuse/q35_reuse_queue.py --dry-run --scratch <scratch>   (no GPU, no process)
    python3 -P research/n5/results/n35/reuse/q35_reuse_queue.py --predict                       (the predictions only)
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RESULTS = HERE / "results"


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


levers = _load("q35_levers_queue", HERE.parent / "levers" / "q35_levers_queue.py")
p12, drill = levers.p12, levers.drill

CHILD = ROOT / "tests" / "q35_serving_child.py"          # the logits digests (session_fnv) and debug_generate's record
LIB = ROOT / "build" / "libcarthage_dense.so"
PREFILL_PY = HERE.parent / "prefill_model" / "q35_prefill_prediction_p1.py"  # TOUCHED (the routes' distinct experts)
DRILL_RECORD = HERE.parent / "drill" / "results" / "q35_drill.json"           # the resident blocks of the fitted cache
R = 512                     # the reuse grid (cdense_reuse_grid on a recurrent family = the prefill piece, R)
FIRST = levers.PROMPTS["4096"]  # 4,031 rows: P12's prompt at 4,096
NEW_ROWS = 800              # rows a turn adds: the previous answer + the next corpus ids
ANSWER = 16                 # greedy tokens per turn (the answer the next prompt carries)
TURNS = 26                  # 4,031 + 25 x 800 = 24,031 rows; + 16 decoded = 24,047 <= max_len
EXACT_TURNS = (2, 13, 19)   # debug_generate in both engines: the first warm turn, a middle one, a deep one
COLD_TURNS = (1, 6, 11, 16, 21, 26)  # streamed in both engines: 4,031, 8,031, 12,031, 16,031, 20,031, 24,031 rows
WARMUP_ROWS = p12.NOISE_PROMPT
FLOOR_ROWS, FLOOR_TOKENS = 3, p12.TOKENS
FLOOR_ARM = levers.ARMS["off"]
STATE_BYTES = 65_863_680    # one snapshot: 30 DeltaNet layers' S and conv windows, fp32 (plan D1) [calc]
RAM_GUARD_GIB = 1.0         # a stated bound: the conversation stops before the host has less than this available
LEVER_POINTS = {  # the levers' measured kernel speed-ups (levers.KERNEL), by the prompt's rows [measured]
    "attn": [(r["rows"], r["pa1"] / r["pa2"]) for r in levers.KERNEL["pa2_ms_per_layer"].values()],
    "dn": [(int(c), v["serial"] / v["chunked"]) for c, v in levers.KERNEL["dn_all_layers_s"].items()],
}
STEPS = ["preflight", "warm", "conv_warm", "cold", "decode_floor", "verdict"]
BUDGET_MIN = {"preflight": 1, "warm": 2, "conv_warm": 8, "cold": 14, "decode_floor": 4, "verdict": 1}  # [estimate]
FORMULA = ("TTFT(n, c) = moe.ttft(shape, n, R=512, share=SHARE, resident=B, touched=TOUCHED, committed=c, "
           "restore=c > 0) + [c > 0] x 65,863,680 B / pcie_gbs, with the family's prefill rates recalibrated to the "
           "levers (G618 g): attn_prefill_macs x a(n) and dn_step_us / d(n), a(n) and d(n) the measured PA2 and "
           "chunked-DeltaNet kernel speed-ups (levers.KERNEL) linear in n between their two measured contexts, "
           "clamped outside; cold c = 0; warm c = the previous turn's prompt rows (its snapshots: every grid "
           "point its prefills crossed; decoded rows are never snapshotted), so the restore point is "
           "floor(c / R) x R and the replay n - that")
assert not set(EXACT_TURNS) & set(COLD_TURNS) and max(EXACT_TURNS + COLD_TURNS) <= TURNS and 1 not in EXACT_TURNS


class Mismatch(RuntimeError):
    """A warm turn differs from the cold engine's on the same prompt: the queue stops."""


# ---- the conversation (pure) ----------------------------------------------------------------------------------------
def turn_rows(t: int) -> int:
    return FIRST + (t - 1) * NEW_ROWS


def first_prompt(corpus: Sequence[int]) -> Tuple[List[int], int]:
    return [int(x) for x in corpus[:FIRST]], FIRST


def next_prompt(prev: Sequence[int], answer: Sequence[int], corpus: Sequence[int], cursor: int) -> Tuple[List[int], int]:
    """The next turn: the previous prompt, its answer, then the corpus from `cursor` up to NEW_ROWS added rows."""
    take = NEW_ROWS - len(answer)
    if take < 0 or cursor + take > len(corpus):
        raise ValueError(f"next_prompt: {len(answer)} answer ids and {len(corpus) - cursor} corpus ids left for {NEW_ROWS} rows")
    return [*prev, *(int(x) for x in answer), *(int(x) for x in corpus[cursor:cursor + take])], cursor + take


def plan_fits(corpus_len: int) -> List[str]:
    bad = []
    if turn_rows(TURNS) + ANSWER > p12.MAX_LEN:
        bad.append(f"the last turn's {turn_rows(TURNS)} rows + {ANSWER} tokens exceed max_len {p12.MAX_LEN}")
    need = FIRST + (TURNS - 1) * (NEW_ROWS - ANSWER)
    if corpus_len < need:
        bad.append(f"{corpus_len} corpus ids: the conversation needs {need}")
    return bad


# ---- the predictions ------------------------------------------------------------------------------------------------
def lever_factor(points: Sequence[Tuple[int, float]], n: int) -> float:
    """A measured speed-up at n rows: linear between the two measured contexts, the nearer one's outside."""
    (x0, y0), (x1, y1) = sorted(points)
    if n <= x0:
        return y0
    if n >= x1:
        return y1
    return y0 + (y1 - y0) * (n - x0) / (x1 - x0)


@contextlib.contextmanager
def lever_rates(moe: Any, n: int) -> Iterator[None]:
    """moe.RATES with the family's prefill attention and DeltaNet step at the levers' rates for an n-row prompt."""
    keep = {k: moe.RATES[k] for k in ("attn_prefill_macs", "dn_step_us")}
    a, d = lever_factor(LEVER_POINTS["attn"], n), lever_factor(LEVER_POINTS["dn"], n)
    moe.RATES["attn_prefill_macs"] = (keep["attn_prefill_macs"][0] * a, f"x {a:.3f} (PA2, levers.KERNEL)")
    moe.RATES["dn_step_us"] = (keep["dn_step_us"][0] / d, f"/ {d:.3f} (chunked DeltaNet, levers.KERNEL)")
    try:
        yield
    finally:
        moe.RATES.update(keep)


def model_inputs() -> Dict[str, Any]:
    moe = p12._tool("tools.carthage_cost.moe")
    s = moe.shape(moe.header(str(p12.MODEL)))  # the header only
    touched = moe.touched_rows(s, _load("q35_prefill_prediction_p1", PREFILL_PY).TOUCHED)
    blocks = int(json.loads(DRILL_RECORD.read_text())["predictions"]["resident_blocks"])
    return {"moe": moe, "s": s, "touched": touched, "blocks": blocks}


def ttft_calc(m: Dict[str, Any], n: int, committed: int = 0) -> float:
    moe = m["moe"]
    with lever_rates(moe, n):
        t = moe.ttft(m["s"], n, R, share=moe.SHARE, resident=m["blocks"], touched=m["touched"],
                     committed=committed, restore=committed > 0)
    return t + (STATE_BYTES / (moe.rate("pcie_gbs") * 1e9) if committed else 0.0)


def restore_point(prev_rows: int, rows: int) -> int:
    return min(prev_rows, rows - 1) // R * R


def predictions(m: Dict[str, Any], levers_rec: Dict[str, Any]) -> Dict[str, Any]:
    """Per turn: cold and warm TTFT [estimate], the restore point and replay rows [calc]; the cold model held to the
    levers queue's measured ON rows first (its calibration check)."""
    turns = []
    for t in range(1, TURNS + 1):
        n = turn_rows(t)
        cold = ttft_calc(m, n)
        row: Dict[str, Any] = {"turn": t, "rows": n, "cold_ttft_s": round(cold, 2)}
        if t > 1:
            prev = turn_rows(t - 1)
            k = restore_point(prev, n)
            warm = ttft_calc(m, n, prev)
            row.update(restore_point=k, replay_rows=n - k, warm_ttft_s=round(warm, 2), cold_over_warm=round(cold / warm, 2),
                       snapshots_published=len(range(k + R, n, R)))
        else:
            row.update(restore_point=0, replay_rows=n, warm_ttft_s=round(cold, 2), cold_over_warm=1.0,
                       snapshots_published=len(range(R, n, R)))
        turns.append(row)
    check = {}
    for ctx, rows in levers.PROMPTS.items():
        meas = statistics.median(levers_rec["timed"][ctx]["on"]["ttft_s"]["values"])
        check[ctx] = {**p12.miss(round(ttft_calc(m, rows), 2), round(meas, 2)), "rows": rows,
                      "label": "estimate (this model) vs measured (the levers queue's ON arm)"}
    return {"label": "estimate: the cost model at the levers' measured rates (FORMULA); restore points and replay rows calc",
            "formula": FORMULA, "lever_points": LEVER_POINTS, "resident_blocks": m["blocks"], "R": R,
            "calibration_vs_levers_on": check, "turns": turns,
            "stated": {"warm_ttft_s_at_20031": turns[20]["warm_ttft_s"], "cold_ttft_s_at_20031": turns[20]["cold_ttft_s"],
                       "warm_ttft_s_at_24031": turns[25]["warm_ttft_s"], "cold_ttft_s_at_24031": turns[25]["cold_ttft_s"]}}


# ---- parsers (pure) -------------------------------------------------------------------------------------------------
ECON_DELTA = ("restores", "reuse_miss", "rows_prefilled", "published", "evicted", "refused", "invalidated", "restore_us", "discarded")
ECON_LEVEL = ("last_k", "last_rows", "entries", "ledger_bytes", "cap_bytes", "ledger_peak", "held_peak", "slot_bytes", "grid")


def economics(before: Dict[str, int], after: Dict[str, int]) -> Dict[str, Any]:
    """One request's snapshot economics from cdense_reuse_stats before and after it (counters as deltas)."""
    out: Dict[str, Any] = {k: after[k] - before[k] for k in ECON_DELTA}
    out.update({k: after[k] for k in ECON_LEVEL})
    out["restore_ms"] = round(out.pop("restore_us") / 1e3, 3)
    out["store_mib"] = round(after["ledger_bytes"] / 2**20, 1)
    return out


def stream_row(reply: Dict[str, Any]) -> Dict[str, Any]:
    """A stream reply: t = seconds from the call to each token's callback."""
    t, tok = [float(x) for x in reply["t"]], reply["tok"]
    if len(t) != len(tok) or len(t) < 2:
        raise ValueError(f"stream_row: {len(t)} times for {len(tok)} tokens (at least 2)")
    if any(b <= a for a, b in zip(t, t[1:], strict=False)) or t[0] <= 0:
        raise ValueError("stream_row: the token times are not increasing")
    return {"ttft_s": round(t[0], 4), "prefill_s": round(reply["stats"]["prefill_ms"] / 1e3, 4),
            "decode_tok_s": round((len(t) - 1) / (t[-1] - t[0]), 2), "wall_s": round(reply["wall_s"], 3),
            "reused_rows": reply["stats"]["reused"]}


EXACT_GEN = ("tok", "sha", "fnv", "digest")
EXACT_STREAM = ("tok", "digest")


def exact(warm: Dict[str, Any], cold: Dict[str, Any], keys: Sequence[str]) -> Dict[str, Any]:
    eq = {k: warm.get(k) == cold.get(k) for k in keys}
    finite = all(x.get("finite", True) for x in (warm, cold))
    return {"equal": all(eq.values()) and finite, "keys": eq, "finite": finite,
            "first_divergence": levers.first_divergence([warm.get("tok", []), cold.get("tok", [])])}


def floor_verdict(values: Sequence[float], refs: Dict[str, float]) -> Dict[str, Any]:
    """The noise floor of the repeat rows and each reference against it: inside the band widened by its own spread on
    each side (a stated rule) is noise, outside is drift."""
    nf = p12.noise_floor(values)
    lo, hi = min(values), max(values)
    w = hi - lo
    out: Dict[str, Any] = {"floor": {**nf, "label": "measured, tok/s of the repeat rows (one load)"}, "band": [lo - w, hi + w],
                           "rule": "a reference within [min - spread, max + spread] of the repeat rows is noise, else drift"}
    for name, v in refs.items():
        out[name] = {"reference": v, "median_over_reference": round(nf["median"] / v, 4),
                     "verdict": "noise" if lo - w <= v <= hi + w else "drift"}
    return out


def mem_status(text: str, meminfo: str) -> Dict[str, float]:
    f = {ln.split(":")[0]: ln.split()[1] for ln in text.splitlines() if ln.startswith(("VmRSS", "VmHWM"))}
    avail = next(int(ln.split()[1]) for ln in meminfo.splitlines() if ln.startswith("MemAvailable:"))
    return {"rss_mib": round(int(f["VmRSS"]) / 1024, 1), "hwm_mib": round(int(f["VmHWM"]) / 1024, 1),
            "mem_available_gib": round(avail / 2**20, 2)}


# ---- the worker (one engine, JSON lines in and out) -----------------------------------------------------------------
def _mem() -> Dict[str, float]:
    return mem_status(Path("/proc/self/status").read_text(), Path("/proc/meminfo").read_text())


def worker_main(model: str, max_len: int) -> int:
    child = _load("q35_serving_child", CHILD)  # it puts the repository on sys.path and imports runtime.native_dense
    t0 = time.perf_counter()
    eng = child.native_dense.NativeDense(model, max_len=max_len)
    print(json.dumps({"ready": True, "create_s": round(time.perf_counter() - t0, 2), "launch_env": eng.launch_env,
                      "vocab": eng.vocab, "mem": _mem()}), flush=True)

    def do(op: Dict[str, Any]) -> Dict[str, Any]:
        if op["op"] == "set_reuse":
            eng.set_reuse(int(op["align"]))
            return {"grid": eng.reuse_grid(), "reuse": eng.reuse_stats(), "mem": _mem()}
        if op["op"] == "stream":
            times: List[float] = []
            toks: List[int] = []

            def cb(tok: int) -> bool:
                times.append(time.perf_counter())
                toks.append(tok)
                return True
            a = time.perf_counter()
            _, st = eng.stream(op["ids"], int(op["max_new"]), on_token=cb)
            b = time.perf_counter()
            return {"tok": toks, "t": [x - a for x in times], "wall_s": b - a, "stats": st, "reuse": eng.reuse_stats(),
                    "digest": eng.state_digest(), "mem": _mem()}
        if op["op"] == "gen":
            a = time.perf_counter()
            got = child.gen(eng, op["ids"], int(op["steps"]))
            got["wall_s"] = time.perf_counter() - a
            got["reuse"] = got.pop("stats")
            got["mem"] = _mem()
            return got
        if op["op"] == "snaps":
            s = eng.snapshot_list()
            return {"n": len(s), "pos": [x[0] for x in s], "nonfinite": sum(x[2] for x in s)}
        raise ValueError(f"unknown op {op['op']}")

    for line in sys.stdin:
        try:
            out = {"error": None, **do(json.loads(line))}
        except (RuntimeError, ValueError, KeyError) as e:
            out = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps(out), flush=True)
    eng.close()
    return 0


class Worker:
    """The queue's side of one worker process: a line in, a line out, killed at its timeout."""

    def __init__(self, r: Any, tag: str, extra: Dict[str, str], timeout: float) -> None:
        cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "--worker", str(p12.MODEL), str(p12.MAX_LEN)]
        r.note(tag, cmd, extra, timeout)
        self.errp, self.t0 = r.scratch / f"{tag}.stderr", time.perf_counter()
        self.err = open(self.errp, "w")  # closed in close()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True,
                                  env=p12.engine_env(extra))
        self.killer = threading.Timer(timeout, self.p.kill)
        self.killer.start()
        self.ready = self._read()
        if not self.ready.get("ready"):
            self.close()
            raise RuntimeError(f"{tag}: the engine did not start: {self.errp.read_text()[-600:]}")

    def _read(self) -> Dict[str, Any]:
        assert self.p.stdout is not None
        line = self.p.stdout.readline()
        if not line.startswith("{"):
            return {"error": f"the worker ended (exit {self.p.poll()})"}
        return json.loads(line)

    def call(self, op: Dict[str, Any]) -> Dict[str, Any]:
        assert self.p.stdin is not None
        self.p.stdin.write(json.dumps(op) + "\n")
        self.p.stdin.flush()
        got = self._read()
        if got.get("error"):
            raise RuntimeError(f"worker {op['op']}: {got['error']}")
        return got

    def close(self) -> Dict[str, Any]:
        try:
            if self.p.stdin:
                self.p.stdin.close()
            rc = self.p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.p.kill()
            rc = self.p.wait()
        finally:
            self.killer.cancel()
            self.err.close()
        err = self.errp.read_text()
        return {"rc": rc, "at_load": p12.ne1_load(err), "seconds": round(time.perf_counter() - self.t0, 1)}


class FakeWorker(Worker):
    """The dry run: no process. Replies of the worker's shape, timed from the predictions; the store simulated from
    the reuse rule (deepest grid point at or below the common prefix with what the slot's prefills crossed)."""

    def __init__(self, r: Any, tag: str, extra: Dict[str, str], timeout: float, pred: Dict[str, Any],
                 mismatch_turn: int = 0) -> None:
        r.note(tag, ["python3", "-P", str(Path(__file__).resolve()), "--worker", str(p12.MODEL), str(p12.MAX_LEN)], extra, timeout)
        self.pred, self.mismatch_rows = {x["rows"]: x for x in pred["turns"]}, turn_rows(mismatch_turn) if mismatch_turn else -1
        self.align, self.snaps, self.cold_tag = 0, {}, tag == "cold"
        self.stats = dict.fromkeys(levers_stats_fields(), 0)
        self.stats.update(slot_bytes=STATE_BYTES + 99_328, cap_bytes=49 * (STATE_BYTES + 99_328))
        self.ready = {"ready": True, "create_s": 55.0, "launch_env": {}, "vocab": 1000, "mem": self._mem()}

    def _mem(self) -> Dict[str, float]:
        return {"rss_mib": 17800.0 + 63 * len(self.snaps), "hwm_mib": 17900.0 + 63 * len(self.snaps), "mem_available_gib": 5.5}

    def _prefill(self, ids: List[int]) -> int:
        n, k = len(ids), 0
        if self.align:
            for p in sorted(self.snaps, reverse=True):
                if p <= n - 1 and self.snaps[p] == hashlib.sha256(json.dumps(ids[:p]).encode()).hexdigest():
                    k = p
                    break
            self.stats["restores" if k else "reuse_miss"] += 1
            self.stats["restore_us"] += 10400 if k else 0
            for p in range(k + R, n, R):
                self.snaps[p] = hashlib.sha256(json.dumps(ids[:p]).encode()).hexdigest()
                self.stats["published"] += 1
            self.stats.update(entries=len(self.snaps), ledger_bytes=len(self.snaps) * self.stats["slot_bytes"])
        self.stats.update(last_k=k, last_rows=n - k, rows_prefilled=self.stats["rows_prefilled"] + n - k)
        return k

    def _ttft(self, n: int, k: int) -> float:
        row = self.pred.get(n)
        return (row["warm_ttft_s"] if k else row["cold_ttft_s"]) if row else 0.02 * n / 512 + 0.05

    def call(self, op: Dict[str, Any]) -> Dict[str, Any]:
        if op["op"] == "set_reuse":
            self.align = int(op["align"])
            self.stats["grid"] = R if self.align else 0
            return {"error": None, "grid": self.stats["grid"], "reuse": dict(self.stats), "mem": self._mem()}
        if op["op"] == "snaps":
            return {"error": None, "n": len(self.snaps), "pos": sorted(self.snaps), "nonfinite": 0}
        ids = op["ids"]
        k = self._prefill(ids)
        steps = int(op.get("max_new", op.get("steps", 0)))
        tok = [(len(ids) * 7 + i * 13) % 1000 for i in range(steps)]
        flip = self.cold_tag and len(ids) == self.mismatch_rows
        digest = hashlib.sha256(json.dumps([ids, tok]).encode()).hexdigest()[:16]
        base = {"error": None, "tok": tok, "reuse": dict(self.stats), "mem": self._mem(), "digest": digest}
        if op["op"] == "gen":
            sha = hashlib.sha256(json.dumps([ids, tok, "logits"]).encode()).hexdigest()
            return {**base, "k": k, "sha": ("0" + sha[1:]) if flip else sha, "fnv": sha[:16], "finite": True,
                    "wall_s": self._ttft(len(ids), k) + 0.045 * steps}
        t0 = self._ttft(len(ids), k)
        t = [t0 + 0.045 * i for i in range(steps)]
        return {**base, "t": t, "wall_s": t[-1] + 0.001,
                "stats": {"prefill_ms": (t0 - 0.03) * 1e3, "decode_ms": 0.045 * steps * 1e3, "finish": "length",
                          "emitted": steps, "reused": k, "prompt": len(ids), "draft_reused": 0}}

    def close(self) -> Dict[str, Any]:
        return {"rc": 0, "at_load": {"blocks": 1348, "mib": 2146.8, "layers": 6}, "seconds": 0.0}


def levers_stats_fields() -> Tuple[str, ...]:
    """cdense_reuse_stats' field names (runtime/native_dense.REUSE_STATS), read without loading the library."""
    src = (ROOT / "runtime" / "native_dense.py").read_text()
    body = src.split("REUSE_STATS = (", 1)[1].split(")", 1)[0]
    return tuple(x.strip().strip('"') for x in body.replace("\n", " ").split(",") if x.strip())


# ---- the steps ------------------------------------------------------------------------------------------------------
def turn_record(t: int, kind: str, reply: Dict[str, Any], before: Dict[str, int], pred_row: Dict[str, Any]) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"turn": t, "rows": turn_rows(t), "kind": kind, "tok": reply["tok"], "digest": reply["digest"],
                           "economics": economics(before, reply["reuse"]), "mem": reply["mem"]}
    if kind == "stream":
        rec.update(stream_row(reply))
    else:
        rec.update(k=reply["k"], sha=reply["sha"], fnv=reply["fnv"], finite=reply["finite"], wall_s=round(reply["wall_s"], 3))
    e = rec["economics"]
    rec["replay_check"] = {"restore_point": {"calc": pred_row["restore_point"], "measured": e["last_k"]},
                           "replay_rows": {"calc": pred_row["replay_rows"], "measured": e["last_rows"]},
                           "published": {"calc": pred_row["snapshots_published"], "measured": e["published"]},
                           "equal": (e["last_k"], e["last_rows"], e["published"])
                           == (pred_row["restore_point"], pred_row["replay_rows"], pred_row["snapshots_published"])}
    return rec


def conv_warm(r: Any, host: Any, make: Callable[..., Worker], ids: Sequence[int], pred: Dict[str, Any], log: Any,
              out: Dict[str, Any]) -> None:
    """Fills `out` as it goes: a failed turn leaves the turns before it."""
    out.update(ram_before=host.wait_ram(), turns=[], prompts=[])
    w = make(r, "conv_warm", drill.fit_env(), BUDGET_MIN["conv_warm"] * 180)
    out["ready"] = w.ready
    try:
        got = w.call({"op": "set_reuse", "align": R})
        if got["grid"] != R:
            raise RuntimeError(f"reuse grid {got['grid']}, expected R = {R}")
        out["after_set_reuse"] = {"reuse": got["reuse"], "mem": got["mem"]}
        before = w.call({"op": "stream", "ids": list(ids[:WARMUP_ROWS]), "max_new": 2})["reuse"]
        p, cursor = first_prompt(ids)
        for t in range(1, TURNS + 1):
            kind = "gen" if t in EXACT_TURNS else "stream"
            op = {"op": kind, "ids": p, **({"steps": ANSWER} if kind == "gen" else {"max_new": ANSWER})}
            reply = w.call(op)
            rec = turn_record(t, kind, reply, before, pred["turns"][t - 1])
            before = reply["reuse"]
            out["turns"].append(rec)
            out["prompts"].append(p)
            e = rec["economics"]
            log(f"   turn {t}: {len(p)} rows {kind} " + (f"ttft {rec['ttft_s']:.2f} s" if kind == "stream" else f"wall {rec['wall_s']:.2f} s")
                + f", restore {e['last_k']} replay {e['last_rows']}, {e['entries']} entries {e['store_mib']} MiB, "
                f"rss {rec['mem']['rss_mib']:.0f} MiB, available {rec['mem']['mem_available_gib']} GiB")
            if rec["mem"]["mem_available_gib"] < RAM_GUARD_GIB:
                raise RuntimeError(f"turn {t}: {rec['mem']['mem_available_gib']} GiB available, below the {RAM_GUARD_GIB} GiB guard")
            if t < TURNS:
                p, cursor = next_prompt(p, reply["tok"], ids, cursor)
        out["snapshots"] = w.call({"op": "snaps"})
    finally:
        out["process"] = w.close()


def cold(r: Any, host: Any, make: Callable[..., Worker], warm: Dict[str, Any], log: Any, out: Dict[str, Any]) -> None:
    """Fills `out` as it goes: a mismatch leaves every comparison before it and the one that failed."""
    out.update(ram_before=host.wait_ram(), exact=[], turns=[])
    w = make(r, "cold", drill.fit_env(), BUDGET_MIN["cold"] * 180)
    out["ready"] = w.ready
    try:
        if w.call({"op": "set_reuse", "align": 0})["grid"] != 0:
            raise RuntimeError("reuse still on after cdense_set_reuse 0")
        w.call({"op": "stream", "ids": warm["prompts"][0][:WARMUP_ROWS], "max_new": 2})
        for t in EXACT_TURNS:
            got = w.call({"op": "gen", "ids": warm["prompts"][t - 1], "steps": ANSWER})
            ex = {"turn": t, "rows": turn_rows(t), **exact(warm["turns"][t - 1], got, EXACT_GEN),
                  "warm_k": warm["turns"][t - 1]["k"], "cold_k": got["k"], "cold_wall_s": round(got["wall_s"], 3)}
            out["exact"].append(ex)
            log(f"   exact turn {t}: {ex['equal']} {ex['keys']}")
            if not ex["equal"]:
                raise Mismatch(f"turn {t} ({turn_rows(t)} rows): warm != cold {ex['keys']}, first divergence {ex['first_divergence']}")
        for t in COLD_TURNS:
            got = w.call({"op": "stream", "ids": warm["prompts"][t - 1], "max_new": ANSWER})
            row = {"turn": t, "rows": turn_rows(t), **stream_row(got), "tok": got["tok"], "digest": got["digest"],
                   "mem": got["mem"], "exact": exact(warm["turns"][t - 1], got, EXACT_STREAM)}
            out["turns"].append(row)
            log(f"   cold turn {t}: {turn_rows(t)} rows ttft {row['ttft_s']:.2f} s, equal {row['exact']['equal']}")
            if not row["exact"]["equal"]:
                raise Mismatch(f"turn {t} ({turn_rows(t)} rows): the streamed warm turn != cold {row['exact']['keys']}")
    finally:
        out["process"] = w.close()


def summary(pred: Dict[str, Any], warm: Dict[str, Any], cold_out: Dict[str, Any]) -> Dict[str, Any]:
    """Per turn: warm TTFT predicted vs measured; on the cold turns cold TTFT and the ratio too."""
    cold_by = {x["turn"]: x for x in cold_out.get("turns", [])}
    rows = []
    for rec in warm["turns"]:
        t, pr = rec["turn"], pred["turns"][rec["turn"] - 1]
        row: Dict[str, Any] = {"turn": t, "rows": rec["rows"], "kind": rec["kind"],
                               "restore_point": rec["economics"]["last_k"], "replay_rows": rec["economics"]["last_rows"],
                               "replay_equal_calc": rec["replay_check"]["equal"]}
        if rec["kind"] == "stream":
            row["warm_ttft_s"] = {**p12.miss(pr["warm_ttft_s"], rec["ttft_s"]), "label": "estimate vs measured"}
        else:
            row["warm_gen_wall_s"] = {"measured": rec["wall_s"], "label": "measured: debug_generate's wall time (16 steps, the logits' copies and hashing included), not a TTFT"}
        if t in cold_by:
            c = cold_by[t]
            row["cold_ttft_s"] = {**p12.miss(pr["cold_ttft_s"], c["ttft_s"]), "label": "estimate vs measured"}
            row["cold_over_warm"] = {"predicted": pr["cold_over_warm"], "measured": round(c["ttft_s"] / rec["ttft_s"], 2),
                                     "label": "estimate vs measured"}
        rows.append(row)
    warm_misses = [r["warm_ttft_s"]["miss_pct"] for r in rows if "warm_ttft_s" in r and r["turn"] > 1]
    return {"turns": rows, "replay_all_equal_calc": all(r["replay_equal_calc"] for r in rows),
            "warm_miss_pct": {"median": statistics.median(warm_misses) if warm_misses else None,
                              "min": min(warm_misses, default=None), "max": max(warm_misses, default=None)}}


def decode_floor(r: Any, host: Any, ids: Sequence[int], p12rec: Dict[str, Any], levers_rec: Dict[str, Any]) -> Dict[str, Any]:
    def g(rows: int) -> str:
        return f"G {FLOOR_TOKENS} " + " ".join(str(i) for i in ids[:rows])
    lines = [g(WARMUP_ROWS)] + [g(FIRST)] * FLOOR_ROWS
    ram = host.wait_ram()
    res = r.session("decode_floor", p12.session_cmd(), {**drill.fit_env(), **FLOOR_ARM}, lines, timeout=BUDGET_MIN["decode_floor"] * 180)
    outs = [o for o in res["out"] if "t" in o]
    if res["rc"] != 0 or len(outs) != len(lines):
        raise RuntimeError(f"decode floor session: exit {res['rc']}, {len(outs)} of {len(lines)} rows")
    rows = [{**p12.row_stats(o, FIRST), **s} for o, s in zip(outs[1:], res["rows"][1:], strict=True)]
    refs = {"p12": float(p12rec["timed"]["4096"]["tok_s"]["measured"])}
    for i, v in enumerate(levers_rec["timed"]["4096"]["off"]["tok_s"]["values"]):
        refs[f"levers_off_{i}"] = float(v)
    return {"env": FLOOR_ARM, "ram_before": ram, "ready_s": res["ready_s"], "at_load": p12.ne1_load(res["stderr"]),
            "tokens_equal": all(o["tok"] == outs[1]["tok"] for o in outs[1:]),
            "ttft_s": [x["ttft_s"] for x in rows], "verdict": floor_verdict([x["tok_s"] for x in rows], refs), "rows": rows}


# ---- main -----------------------------------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="N35 KAT stage 6 P3 on the real file (see the module docstring)")
    ap.add_argument("--scratch", type=Path, help="raw outputs and the prompts' ids (outside the repository)")
    ap.add_argument("--dry-run", action="store_true", help="no GPU and no process: commands built, parsers fed fake outputs")
    ap.add_argument("--predict", action="store_true", help="print the predictions [estimate] and exit (no GPU)")
    ap.add_argument("--fake-mismatch", type=int, default=0, help="dry run: the cold engine differs at this exactness turn")
    ap.add_argument("--fake-refuse", default="", help="dry run: KEY=VALUE of the preflight probe (a refusal)")
    ap.add_argument("--worker", nargs=2, metavar=("MODEL", "MAX_LEN"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.worker:
        return worker_main(a.worker[0], int(a.worker[1]))
    p12rec = json.loads(levers.P12_RECORD.read_text())
    levers_rec = json.loads((levers.RESULTS / "q35_levers.json").read_text())
    pred = predictions(model_inputs(), levers_rec)
    if a.predict:
        print(json.dumps(pred, indent=1))
        return 0
    if a.scratch is None:
        ap.error("--scratch is required")
    a.scratch.mkdir(parents=True, exist_ok=True)
    results = a.scratch / "dry_results" if a.dry_run else RESULTS
    results.mkdir(parents=True, exist_ok=True)  # the queue creates its own directory and writes its own log
    logp = results / "queue.log"

    def log(msg: str) -> None:
        with open(logp, "a") as f:
            f.write(f"{time.strftime('%F %T')} load {os.getloadavg()[0]:.2f} {p12.scrub(msg, a.scratch)}\n")

    r: Any = levers.LeversFake(a.scratch, log) if a.dry_run else p12.Runner(a.scratch, log)
    host: Any = levers.FakeHost(log) if a.dry_run else levers.Host(log)

    def make(r_: Any, tag: str, extra: Dict[str, str], timeout: float) -> Worker:
        if a.dry_run:
            return FakeWorker(r_, tag, extra, timeout, pred, a.fake_mismatch)
        return Worker(r_, tag, extra, timeout)

    out: Dict[str, Any] = {
        "what": "N35 KAT stage 6 P3 on the real file: warm against cold TTFT over a 26-turn conversation, exactness, "
                "snapshot economics, and the decode noise floor at 4,096",
        "dry_run": a.dry_run, "date": time.strftime("%F"), "max_len": p12.MAX_LEN, "budget_min": BUDGET_MIN,
        "conversation": {"first_rows": FIRST, "new_rows": NEW_ROWS, "answer_tokens": ANSWER, "turns": TURNS,
                         "exact_turns": EXACT_TURNS, "cold_turns": COLD_TURNS,
                         "source": "../route/routes10.npz token ids (the levers / P12 prompt source); each next prompt = "
                                   "the previous one + its greedy answer + the next corpus ids"},
        "labels": {"estimate": "the TTFT predictions (FORMULA) and the budget", "calc": "restore points, replay rows, "
                   "snapshot counts and bytes", "measured": "this run"},
        "predictions": pred, "steps": [], "commands": r.commands}
    (results / "predictions.json").write_text(json.dumps({"written": time.strftime("%F %T"), **pred}, indent=1) + "\n")
    log(f"== N35 reuse queue {'DRY RUN (no process started) ' if a.dry_run else ''}budget {sum(BUDGET_MIN.values())} min "
        "[estimate] plus the quiet-host wait")
    log(f"   predictions [estimate]: {json.dumps(pred['stated'])}; calibration {json.dumps(pred['calibration_vs_levers_on'])}")

    def finish(verdict: str, rc: int) -> int:
        out["steps"].append({"step": "verdict", "loadavg": round(os.getloadavg()[0], 2)})
        out["misses"] = p12.find_misses({k: out[k] for k in ("summary", "decode_floor") if k in out})
        out["verdict"] = verdict
        text = json.dumps(p12.scrub(out, a.scratch), indent=1) + "\n"
        p12.assert_clean(text)
        (results / "q35_reuse.json").write_text(text)
        log(f"== verdict {verdict}; misses {out['misses']}")
        return rc

    if a.dry_run:
        probe: Dict[str, Any] = {"lock_held": True, "binary": (True, "dry run"), "nsys": "nsys", "model_bytes": 1, "ram_gib": 25.0,
                                 "disk_gb": 100.0, "gpu_pids": [], "prompt_ids": len(p12.prompt_ids())}
        if a.fake_refuse:
            k, v = a.fake_refuse.split("=", 1)
            probe[k] = json.loads(v)
    else:
        probe = p12.gather_probe(a.scratch)
    bad = p12.preflight(probe) + plan_fits(probe["prompt_ids"])
    if not a.dry_run:
        try:
            _load("lib_stamp", ROOT / "runtime" / "lib_stamp.py").require_current(str(LIB))
        except (RuntimeError, OSError, ImportError) as e:
            bad.append(f"the C ABI library fails its stamp: {e}")
    out["steps"].append({"step": "preflight", "loadavg": round(os.getloadavg()[0], 2), "probe": probe})
    log(f"-- preflight {probe}")
    if bad:
        out["refused"] = bad
        for b in bad:
            log(f"   REFUSED: {b}")
        return finish("refused", 2)
    out["stamp"] = r.stamp()
    log(f"   stamp {out['stamp']}")
    ids = p12.prompt_ids()
    state: Dict[str, Any] = {}
    out["quiet"] = []

    def quiet(wait_s: int) -> None:
        q = host.wait_quiet(wait_s)
        out["quiet"].append({"before": len(out["steps"]), **q})
        log(f"   quiet {q}")

    def warm() -> Dict[str, Any]:
        ram = host.wait_ram()
        res = r.run("gemv_cache", ["nice", "-n", "19", *p12.session_cmd()], {}, stdin="", timeout=BUDGET_MIN["warm"] * 180)
        if res["rc"] != 0:
            raise RuntimeError(f"the cache-writing load: exit {res['rc']}")
        return {"ram_before": ram, "gemv_tune": p12.gemv_tune_calc(res["stderr"]), "seconds": res["seconds"]}

    def conv_step() -> Dict[str, Any]:
        quiet(levers.QUIET_WAIT_S)
        w: Dict[str, Any] = {}
        state["warm"] = w
        try:
            conv_warm(r, host, make, ids, pred, log, w)
        finally:
            (a.scratch / "prompts.json").write_text(json.dumps(w.get("prompts", [])))  # the raw ids (G618 d)
            out["conv_warm"] = {k: v for k, v in w.items() if k != "prompts"}
        return {"turns": len(w["turns"]), "process": w["process"]}

    def cold_step() -> Dict[str, Any]:
        quiet(600)
        c: Dict[str, Any] = {}
        out["cold"] = c
        try:
            cold(r, host, make, state["warm"], log, c)
        finally:
            out["summary"] = summary(pred, state["warm"], c)
        return {"exact_equal": all(x["equal"] for x in c["exact"]), "process": c["process"]}

    def floor_step() -> Dict[str, Any]:
        quiet(600)
        out["decode_floor"] = decode_floor(r, host, ids, p12rec, levers_rec)
        return {"floor_median": out["decode_floor"]["verdict"]["floor"]["median"]}

    steps = {"warm": warm, "conv_warm": conv_step, "cold": cold_step, "decode_floor": floor_step}
    for name in STEPS[1:-1]:
        t0, c0 = time.perf_counter(), drill.cpu_stamp()
        log(f"-- {name} (budget {BUDGET_MIN[name]} min [estimate])")
        try:
            got = steps[name]()
        except Mismatch as e:
            out["mismatch"] = str(e)
            log(f"   MISMATCH {name}: {e}; the queue stops")
            out["steps"].append({"step": name, "failed": True, **drill.others_cpu(c0, drill.cpu_stamp())})
            return finish("mismatch", 5)
        except (RuntimeError, ValueError, KeyError, OSError, subprocess.SubprocessError) as e:
            out["error"] = {"step": name, "error": f"{type(e).__name__}: {e}"}
            log(f"   FAILED {name}: {type(e).__name__}: {e}")
            out["steps"].append({"step": name, "failed": True, **drill.others_cpu(c0, drill.cpu_stamp())})
            return finish("error", 3)
        cpu = drill.others_cpu(c0, drill.cpu_stamp())
        out["steps"].append({"step": name, "seconds": round(time.perf_counter() - t0, 1), "budget_min": BUDGET_MIN[name],
                             "result": got, **cpu})
        log(f"   done {name} in {time.perf_counter() - t0:.0f} s; others' CPU {cpu['others_cpu_s']} s "
            f"({cpu['others_cores']} cores), load {cpu['loadavg']}")
    return finish("done", 0)


if __name__ == "__main__":
    sys.exit(main())
