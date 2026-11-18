#!/usr/bin/env python3
"""N35 KAT stage 4, package P12: the timed trace of the real KAT file in the native engine (2026-11-18).

Budget about 47 minutes [estimate, BUDGET_MIN below; a step is killed at three times its budget, a stated bound].
One queue, cheap fail-fast steps first, everything on kat-dev.cbin behind CARTHAGE_Q35_LAYOUT=1 at max_len 24,576:

  preflight     the lock, the binary's source stamp, nsys, the file, RAM >= 19 GiB, scratch disk >= 20 GB, GPU idle
  nsys          launches and waits by difference of runs (P11's method, `nsys profile --trace=cuda` of `session`,
                counted by nsys_counts.py beside this file): a decoded token = (G 33 - G 9) / 24 on a one-row prompt,
                without the cache and with the fitted cache; a 20-row prefill pass = (G 1 of 20 rows) - (load only).
                One untraced load first writes the GEMV choice cache (G191 2b), so no traced load tunes; a traced
                load that still tunes is refused by name (G589: the tuning's launches do not cancel between runs)
  split_cache0  `bench` under CARTHAGE_MOE_PROF: the per-token split the driver prints (context 1, no cache)
  timed         one session with the fitted cache: repeat rows (the noise floor), then tok/s, TTFT, the per-token
                times, the per-token split `session` prints per row (G572) and device memory at contexts 4,096
                (three rows) and 24,576 (one row)
  route         one row at 4,096 with CARTHAGE_ROUTE_DUMP; the engine's cache counters against the replay
  g539          no GPU work: which of G539's open items fit this model load (none; stated in the record)
  verdict       q35_p12.json: predicted vs measured, labelled, the 15% miss rule, scrubbed

The predictions are read from the records the cost model's generators write (../decode_model/
q35_decode_prediction_p1.json, ../p11/q35_token_prediction.json) and from the plan's section 4.1 as written
(research/n5/plans/2026-11-17_kat_stage4_native_decode.md); README.md beside this file states them before any run.

    python3 tools/measuring_lock.py run -- python3 -P research/n5/results/n35/p12/q35_p12_queue.py --scratch <scratch>
    python3 -P research/n5/results/n35/p12/q35_p12_queue.py --dry-run --scratch <scratch>    (no GPU, no process)

The queue creates results/ beside this file and writes queue.log and q35_p12.json there; traces and raw outputs go
to --scratch (never the repository). The dry run writes to <scratch>/dry_results instead and starts no process:
every command is built and every parser is fed an output of the recorded shape.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
EXE = ROOT / "build" / "carthage-native"
MODEL = Path("/models/carthage-archive/cbin-kat-dev/kat-dev.cbin")
RESULTS = HERE / "results"
RECORD = HERE.parent / "decode_model" / "q35_decode_prediction_p1.json"
TOKEN_RECORD = HERE.parent / "p11" / "q35_token_prediction.json"
ROUTES = HERE.parent / "route" / "routes10.npz"  # the ten E2E-2 sequences' real token ids (30,813)
MAX_LEN = 24576          # the plan's context (section 4.2)
TOKENS = 129             # greedy tokens per timed row: the first comes with the prompt pass, 128 are timed
NOISE_ROWS, REPEATS_4096 = 5, 3
NOISE_PROMPT = 12        # rows of the repeat rows' prompt (P11's prompt length)
MISS = 0.15              # the project's rule: a prediction off by more than 15% is a model bug
MIN_RAM_GIB, MIN_DISK_GB = 19.0, 20.0  # the engine pins 17.1 GiB (P11); nsys traces and the route dump
# the plan's section 4.1 as written before the engine [calc]: construction C central, the range L to H
PLAN = {"4096": {"central": 32.3, "range": [29.8, 39.5]}, "24576": {"central": 29.2, "range": [27.1, 35.8]}}
STEPS = [("preflight", "refusals by name, nothing started"), ("nsys", "launch and wait counts, six traced loads"),
         ("split_cache0", "the bench's per-token split, one load"), ("timed", "noise floor, 4,096 and 24,576, one load"),
         ("route", "the route dump and its replay, one load"), ("g539", "open items against this load, no GPU"),
         ("verdict", "the record")]
BUDGET_MIN = {"preflight": 1, "nsys": 15, "split_cache0": 3, "timed": 22, "route": 5, "g539": 0, "verdict": 1}  # [estimate]
G539 = {
    "1": "an explicit CUDA_MODULE_LOADING=LAZY still hangs this family: a load-time refusal, engine code, not a timed row",
    "2": "a CUDA context created before the library loads: a detection in the engine, not a timed row",
    "3": "the 7B engine and the torch extension: another engine and model (tools/vram_model_bpts.py), not this load",
    "4": "the 30B's resident-block count before and after eager loading: needs the 30B through the served admission "
         "(free device memory); `session` fits relative to the memory in use, so the count cannot move here",
}
_KEY = re.compile(r"\b(?:sk|hf|ghp|gho|xox[a-z])[-_][A-Za-z0-9_-]{16,}")
_MAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_HOME = re.compile(r"/(?:home|Users)/[^/\s\"']+")


# ---- the predictions -----------------------------------------------------------------------------------------------
def predictions() -> Dict[str, Any]:
    """Every figure the queue is held to, from the generators' records [calc] and the plan as written."""
    r = json.loads(RECORD.read_text())
    k = json.loads(TOKEN_RECORD.read_text())["kat_shaped"]
    c = r["launches_and_syncs"]
    assert k["token"]["launches"] == c["decode_token_no_resident_block"]["launches"], "the two records disagree"
    assert k["prefill_pass_20_rows"]["launches"] == c["prefill_pass_20_rows"]["launches"], "the two records disagree"
    loaded = r["vram_24576"]["as_the_drivers_load"]
    tok = {}
    for ctx, plan in PLAN.items():
        d = r["decode"][ctx]
        tok[ctx] = {"plan": plan, "restated_range": d["prediction"]["range_bare_tok_s"],
                    "constructions": {n: v["bare_tok_s"] for n, v in d["constructions"].items()}}
    return {"token": k["token"], "token_every_layer": k["token_every_block_resident"], "prefill_20": k["prefill_pass_20_rows"],
            "per_resident_layer": c["per_layer_holding_a_resident_block"], "tok_s": tok,
            "vram_fit_mib": loaded["cache_fit_mib"]["calc_with_eager_modules"],
            "fit_room_mib": int(loaded["table"]["chunk_rule_mib"]["experts"]),
            "blocks_elastic": loaded["blocks"]["calc_with_the_elastic_kv_slab_at_1024_rows"],
            "cpu_experts_cache0_ms": c["decode_token_no_resident_block"]["cpu_expert_ms"],
            "hit_share_replay_1114": r["inputs"]["hit"][0]}


# ---- parsers (pure) ------------------------------------------------------------------------------------------------
def _load_counts() -> Any:
    """nsys_counts.py beside this file (this file runs with -P, so not by import): one counting for the queue and a
    hand run (G589)."""
    spec = importlib.util.spec_from_file_location("p12_nsys_counts", HERE / "nsys_counts.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nsys_counts = _load_counts()
api_counts, kernel_instances, counts = nsys_counts.api_counts, nsys_counts.kernel_instances, nsys_counts.counts
per_token, gemv_tune_calc = nsys_counts.per_token, nsys_counts.gemv_tune_calc


def resident_rule(token: Dict[str, float], p: Dict[str, Any]) -> Dict[str, Any]:
    """How resident blocks enter: each layer holding at least one adds 6 launches and one event wait to the token
    (the cached experts' launches and their wait); the two readings of that layer count must agree."""
    add = p["per_resident_layer"]
    by_launch = (token["launches"] - p["token"]["launches"]) / add["launches"]
    by_sync = (token["event_syncs"] - p["token"]["event_syncs"]) / add["syncs"]
    n1 = round(by_sync, 3)
    return {"layers_holding_blocks": int(n1) if n1 == int(n1) else n1, "by_launches": round(by_launch, 3),
            "consistent": abs(by_launch - by_sync) < 0.05 and by_sync >= -0.05,
            "predicted_launches": p["token"]["launches"] + add["launches"] * n1}


def miss(predicted: float, measured: float, limit: float = MISS) -> Dict[str, Any]:
    if not predicted:
        raise ValueError("miss: no prediction")
    rel = measured / predicted - 1.0
    return {"predicted": predicted, "measured": measured, "miss_pct": round(rel * 100, 1), "miss": abs(rel) > limit + 1e-12}


def row_stats(line: Dict[str, Any], prompt_rows: int) -> Dict[str, Any]:
    """One `G n ids` line of the session: t is cumulative seconds from the prompt pass's start, t[0] the first token."""
    t = [float(x) for x in line["t"]]
    if len(t) < 3:
        raise ValueError("row_stats: a timed row needs at least 2 tokens after the first")
    ms = [(b - a) * 1e3 for a, b in zip(t, t[1:], strict=False)]
    if min(ms) <= 0:
        raise ValueError("row_stats: the token times are not increasing")
    s, h = sorted(ms), len(ms) // 2
    return {"prompt_rows": prompt_rows, "context": [prompt_rows + 1, prompt_rows + len(ms)], "ttft_s": t[0],
            "decoded_tokens": len(ms), "tok_s": len(ms) / (t[-1] - t[0]),
            "halves_tok_s": [h / (sum(ms[:h]) / 1e3), (len(ms) - h) / (sum(ms[h:]) / 1e3)],
            "token_ms": {"median": statistics.median(ms), "p10": s[len(s) // 10], "p90": s[len(s) * 9 // 10], "max": s[-1]}}


def noise_floor(values: Sequence[float]) -> Dict[str, Any]:
    if len(values) < 2:
        raise ValueError("noise_floor: at least two repeat rows")
    med = statistics.median(values)
    return {"n": len(values), "median": med, "spread_pct": round((max(values) - min(values)) / med * 100, 2),
            "cv_pct": round(statistics.stdev(values) / statistics.mean(values) * 100, 2), "values": list(values)}


def ne1_load(err: str) -> Optional[Dict[str, Any]]:
    m = re.findall(r"NE1: (\d+) expert blocks \(([\d.]+) MiB\) resident over (\d+) layers", err)
    return {"blocks": int(m[-1][0]), "mib": float(m[-1][1]), "layers": int(m[-1][2])} if m else None


def ne1_counters(err: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"NE1: (\d+) routed experts served from the cache, (\d+) picks, (\d+) uploads", err)
    if not m:
        return None
    h, p, u = (int(x) for x in m.groups())
    return {"hits": h, "picks": p, "uploads": u, "hit_share": h / p if p else 0.0}


_SPLIT = re.compile(r"MoE decode: ([\d.]+) ms/token = GPU work before each MoE layer's sync ([\d.]+) \+ CPU experts "
                    r"([\d.]+) \+ the rest (-?[\d.]+) \(([\d.]+) MoE sub-blocks/token\)")
SPLIT_KEYS = ("token_ms", "gpu_before_sync_ms", "cpu_experts_ms", "rest_ms", "sub_blocks")


def moe_profs(err: str) -> List[Dict[str, float]]:
    """Every per-token split line, in order: `bench` prints one, `session` one per G / C command that decodes past
    its prompt pass (G572). The rest is the token time less the two measured parts (it can round below 0)."""
    return [dict(zip(SPLIT_KEYS, (float(x) for x in m.groups()), strict=True)) for m in _SPLIT.finditer(" ".join(err.split()))]


def moe_prof(err: str) -> Optional[Dict[str, float]]:
    got = moe_profs(err)
    return got[0] if got else None


def _tool(name: str) -> Any:
    """A module of the repository's tools (this file runs with -P from anywhere)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return importlib.import_module(name)


# ---- preflight -------------------------------------------------------------------------------------------------------
def gather_probe(scratch: Path) -> Dict[str, Any]:
    """What the preflight reads; nothing is started on the GPU."""
    gpu_probe, src_stamp = _tool("tools.gpu_probe"), _tool("tools.src_stamp")
    try:
        pids: Optional[List[int]] = list(gpu_probe.compute_pids())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):  # a failed probe is not an idle GPU
        pids = None
    stamp: Tuple[bool, str] = (False, "build/carthage-native missing")
    if EXE.exists():
        try:
            got = src_stamp.check(EXE)
            stamp = (bool(got[0]), str(got[1]))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
            stamp = (False, f"src_stamp.check failed: {e}")
    mem = {ln.split(":")[0]: int(ln.split()[1]) for ln in Path("/proc/meminfo").read_text().splitlines() if ":" in ln}
    return {"lock_held": bool(os.environ.get("CARTHAGE_GPU_LOCK_HELD")), "binary": stamp, "nsys": shutil.which("nsys"),
            "model_bytes": MODEL.stat().st_size if MODEL.exists() else None, "ram_gib": round(mem["MemAvailable"] / 2**20, 2),
            "disk_gb": round(shutil.disk_usage(scratch).free / 1e9, 1), "gpu_pids": pids,
            "prompt_ids": len(prompt_ids()) if ROUTES.exists() else 0}


def preflight(p: Dict[str, Any]) -> List[str]:
    """The refusals, each by name; an empty list starts the queue."""
    bad = []
    if not p["lock_held"]:
        bad.append("not under the measuring lock (python3 tools/measuring_lock.py run -- ...)")
    if not p["binary"][0]:
        bad.append(f"build/carthage-native fails its source stamp: {p['binary'][1]}")
    if not p["nsys"]:
        bad.append("nsys is not on PATH")
    if not p["model_bytes"]:
        bad.append(f"{MODEL.name} is not on this host ({MODEL.parent})")
    if p["ram_gib"] < MIN_RAM_GIB:
        bad.append(f"{p['ram_gib']} GiB of RAM available: below 19 GiB (the engine pins 17.1 GiB)")
    if p["disk_gb"] < MIN_DISK_GB:
        bad.append(f"{p['disk_gb']} GB free on the scratch disk: below 20 GB")
    if p["gpu_pids"] is None or p["gpu_pids"]:
        bad.append(f"the GPU is not idle: compute processes {p['gpu_pids']} (None: the probe failed)")
    if p["prompt_ids"] < MAX_LEN:
        bad.append(f"{p['prompt_ids']} real prompt ids in {ROUTES.name}: the long row needs {MAX_LEN - TOKENS}")
    return bad


# ---- the rows --------------------------------------------------------------------------------------------------------
def prompt_ids() -> List[int]:
    import numpy as np
    return [int(x) for x in np.load(ROUTES)["token"]]


def session_rows(ids: Sequence[int]) -> List[Dict[str, Any]]:
    """The timed session's lines. 4,096: the 128 timed tokens are centred on the context; 24,576: the last one sits on
    the last position of the slot. The repeat rows share one prompt, so they differ by noise (and the cache's state)."""
    def g(rows: int) -> str:
        return f"G {TOKENS} " + " ".join(str(i) for i in ids[:rows])
    mid, long = 4096 - 1 - (TOKENS - 1) // 2, MAX_LEN - TOKENS
    return ([{"context": "noise", "prompt_rows": NOISE_PROMPT, "line": g(NOISE_PROMPT)}] * NOISE_ROWS
            + [{"context": "4096", "prompt_rows": mid, "line": g(mid)}] * REPEATS_4096
            + [{"context": "24576", "prompt_rows": long, "line": g(long)}])


def nsys_runs(ids: Sequence[int]) -> List[Tuple[str, Dict[str, str], List[str]]]:
    one, wide = str(ids[0]), " ".join(str(i) for i in ids[:20])
    fit = {"CARTHAGE_EXPERT_GPU_MB": "auto", "CARTHAGE_TEST_EXPERT_FIT_MIB": str(predictions()["fit_room_mib"])}
    return [("load_only", {}, []), ("prefill_20", {}, [f"G 1 {wide}"]), ("one_row_9", {}, [f"G 9 {one}"]),
            ("one_row_33", {}, [f"G 33 {one}"]), ("fit_one_row_9", fit, [f"G 9 {one}"]), ("fit_one_row_33", fit, [f"G 33 {one}"])]


# ---- running ---------------------------------------------------------------------------------------------------------
def engine_env(extra: Dict[str, str]) -> Dict[str, str]:
    """The caller's environment without its engine knobs (the launcher's defaults are what runs), as P11."""
    e = {k: v for k, v in os.environ.items()
         if (not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD") and k != "CUDA_MODULE_LOADING"}
    return {**e, "CARTHAGE_Q35_LAYOUT": "1", **extra}


class Runner:
    """Starts the queue's processes. `commands` holds what was run: the argv and the engine knobs, never the whole
    environment."""

    def __init__(self, scratch: Path, log: Any) -> None:
        self.scratch, self.log = scratch, log
        self.commands: List[Dict[str, Any]] = []
        self.idle_load = os.getloadavg()[0]

    def note(self, tag: str, cmd: Sequence[str], extra: Dict[str, str], timeout: float) -> None:
        short = [c if len(c) < 400 else f"{c[:60]}... ({len(c.split())} ids)" for c in cmd]
        self.commands.append({"tag": tag, "cmd": short, "env": {"CARTHAGE_Q35_LAYOUT": "1", **extra}, "killed_after_s": timeout})
        self.log(f"   run {tag}: {' '.join(short)[:300]}")

    def stamp(self) -> Dict[str, Any]:
        git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "-uno"], capture_output=True, text=True, check=False)
        return {"git": git.stdout.strip(), "tracked_changes": len(dirty.stdout.splitlines()),
                "binary_sha256": hashlib.sha256(EXE.read_bytes()).hexdigest() if EXE.exists() else None}

    def loadavg(self) -> float:
        return os.getloadavg()[0]

    def mem_mib(self) -> int:
        return int(_tool("tools.gpu_probe").memory_used_mib())

    def settle(self, wait_s: int = 600) -> bool:
        """research/n5/queue_lib.sh settle(): the 1-minute load below the queue's idle load + 1 before a timed step."""
        t0 = time.monotonic()
        while self.loadavg() >= self.idle_load + 1:
            if time.monotonic() - t0 > wait_s:
                self.log(f"   settle: load {self.loadavg():.2f} still >= {self.idle_load + 1:.2f}: the next rows are disturbed")
                return False
            time.sleep(15)
        return True

    def run(self, tag: str, cmd: Sequence[str], extra: Dict[str, str], stdin: str = "", timeout: float = 600) -> Dict[str, Any]:
        self.note(tag, cmd, extra, timeout)
        t0 = time.perf_counter()
        p = subprocess.run(list(cmd), input=stdin, capture_output=True, text=True, timeout=timeout, env=engine_env(extra), check=False)
        (self.scratch / f"{tag}.stderr").write_text(p.stderr)
        return {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr, "seconds": round(time.perf_counter() - t0, 1)}

    def session(self, tag: str, cmd: Sequence[str], extra: Dict[str, str], lines: Sequence[str], timeout: float) -> Dict[str, Any]:
        """One `session` process: a line in, a line out, device memory and the load read between rows (never during)."""
        self.note(tag, cmd, extra, timeout)
        errp = self.scratch / f"{tag}.stderr"
        t0 = time.perf_counter()
        with open(errp, "w") as err:
            p = subprocess.Popen(list(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=engine_env(extra))
            killer = threading.Timer(timeout, p.kill)
            killer.start()
            assert p.stdin is not None and p.stdout is not None
            out: List[Dict[str, Any]] = []
            rows: List[Dict[str, Any]] = []
            ready = None
            try:
                for ln in p.stdout:
                    if ln.strip() == "READY":
                        ready = round(time.perf_counter() - t0, 1)
                        break
                mem = [self.mem_mib()] if ready is not None else []
                for line in lines if ready is not None else []:
                    before = self.loadavg()
                    p.stdin.write(line + "\n")
                    p.stdin.flush()
                    got = p.stdout.readline()
                    if not got.startswith("{"):
                        break
                    out.append(json.loads(got))
                    mem.append(self.mem_mib())
                    rows.append({"loadavg": [round(before, 2), round(self.loadavg(), 2)]})
                p.stdin.close()
                out += [json.loads(ln) for ln in p.stdout if ln.startswith("{")]
                rc = p.wait()
            finally:
                killer.cancel()
                if p.poll() is None:
                    p.kill()
        return {"rc": rc, "ready_s": ready, "out": out, "mem_mib": mem, "rows": rows, "stderr": errp.read_text(),
                "seconds": round(time.perf_counter() - t0, 1)}


class FakeRunner(Runner):
    """The dry run: no process. Each call returns an output of the recorded shape, built from the predictions (times
    scaled by tok_s_scale), so every parser and the verdict run on what the real tools print."""

    def __init__(self, scratch: Path, log: Any, tok_s_scale: float = 1.0) -> None:
        self.scratch, self.log, self.idle_load = scratch, log, 0.3
        self.commands: List[Dict[str, Any]] = []
        self.traces: Dict[str, Dict[str, int]] = {}
        self.scale, self.p = tok_s_scale, predictions()
        self.n1 = 6  # layers holding resident blocks in the fake fitted load (P11 measured 6 at load)

    def stamp(self) -> Dict[str, Any]:
        return {"git": "dry", "tracked_changes": 0, "binary_sha256": None}

    def loadavg(self) -> float:
        return 0.3

    def mem_mib(self) -> int:
        return 4

    def _trace(self, extra: Dict[str, str], stdin: str) -> Dict[str, int]:
        p, n1 = self.p, self.n1 if extra.get("CARTHAGE_EXPERT_GPU_MB") else 0
        c = {"launches": 0, "event_syncs": 0, "stream_syncs": 2, "memcpy_async": 2000}  # a cached load: no launch (P11)
        for line in stdin.splitlines():
            f = line.split()
            n, rows = int(f[1]), len(f) - 2
            passes = [p["prefill_20"]] if rows > 1 else []
            tok = {"launches": p["token"]["launches"] + 6 * n1, "event_syncs": p["token"]["event_syncs"] + n1,
                   "stream_syncs": p["token"]["stream_syncs"]}
            for q in passes + [tok] * (n - 1 + (rows == 1)):
                for k in ("launches", "event_syncs", "stream_syncs"):
                    c[k] += q[k]
        return c

    def run(self, tag: str, cmd: Sequence[str], extra: Dict[str, str], stdin: str = "", timeout: float = 600) -> Dict[str, Any]:
        self.note(tag, cmd, extra, timeout)
        out, err = "", ""
        if "profile" in cmd:
            self.traces[cmd[cmd.index("--output") + 1] + ".nsys-rep"] = self._trace(extra, stdin)
        elif "stats" in cmd:
            c = self.traces[cmd[-1]]
            head = "Processing [====100%]\nTime (%),Total Time (ns),{},Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
            if "cuda_api_sum" in cmd:
                out = head.format("Num Calls") + "".join(
                    f"1.0,1000,{c[k]},1.0,1.0,1,1,0.0,{n}_v7000\n" for k, n in (
                        ("launches", "cudaLaunchKernel"), ("event_syncs", "cudaEventSynchronize"),
                        ("stream_syncs", "cudaStreamSynchronize"), ("memcpy_async", "cudaMemcpyAsync")))
            else:
                out = head.format("Instances") + f'1.0,1000,{c["launches"]},1.0,1.0,1,1,0.0,"void carthage::qgemv2_pair<int=4>(int)"\n'
        elif "bench" in cmd:
            cpu = self.p["cpu_experts_cache0_ms"]
            err = (f"MoE decode: {cpu + 14.0:.1f} ms/token = GPU work before each MoE layer's sync 9.0 + CPU experts "
                   f"{cpu:.1f} + the rest 5.0 (40 MoE sub-blocks/token)\n")
            out = '{"pp16_tok_s": 30.0, "tg64_tok_s": 22.3, "weights_mb": 1086.1, "vram_used_mb": 1792.0}\n'
        elif any("moe_route_stats.py" in c for c in cmd):
            out = json.dumps({"blocks": self.p["blocks_elastic"], "margin": 3, "half_life": 128, "tokens": TOKENS - 1,
                              "picks": 40960, "hits": 17040, "uploads": 420, "hit_share": 17040 / 40960})
        return {"rc": 0, "stdout": out, "stderr": err, "seconds": 0.0}

    def session(self, tag: str, cmd: Sequence[str], extra: Dict[str, str], lines: Sequence[str], timeout: float) -> Dict[str, Any]:
        self.note(tag, cmd, extra, timeout)
        out: List[Dict[str, Any]] = []
        for line in lines:
            f = line.split()
            n, rows = int(f[1]), len(f) - 2
            ctx = "24576" if rows > 8192 else "4096"
            tok_s = (self.p["tok_s"][ctx]["plan"]["central"] if rows > 1024 else 34.0) * self.scale
            t = [rows * 0.02 + 0.03]
            for i in range(n - 1):
                t.append(t[-1] + (1.0 + 0.01 * (i % 2 * 2 - 1)) / tok_s)
            out.append({"rep": -1, "prompt": -1, "t": [round(x, 6) for x in t], "tok": [7] * n})
        out.append({"kv_state": [1, 1024, self.p["blocks_elastic"], 0, 0, 0]})
        err = f"NE1: {self.p['blocks_elastic']} expert blocks (2146.8 MiB) resident over {self.n1} layers\n"
        for o in out[:-1]:  # the driver's per-command split (G572), from the row's own times
            ms = (o["t"][-1] - o["t"][0]) * 1e3 / (len(o["t"]) - 1)
            cpu = self.p["cpu_experts_cache0_ms"] * 0.6
            err += (f"MoE decode: {ms:.3f} ms/token = GPU work before each MoE layer's sync 9.000 + CPU experts "
                    f"{cpu:.3f} + the rest {ms - 9.0 - cpu:.3f} (40 MoE sub-blocks/token)\n")
        err += "NE1: 17040 routed experts served from the cache, 40960 picks, 420 uploads\n"
        fit = int(self.p["vram_fit_mib"]) + 4
        return {"rc": 0, "ready_s": 54.0, "out": out, "mem_mib": [fit] * (len(lines) + 1),
                "rows": [{"loadavg": [0.3, 0.3]} for _ in lines], "stderr": err, "seconds": 0.0}


# ---- the steps -------------------------------------------------------------------------------------------------------
def session_cmd() -> List[str]:
    return [str(EXE), "session", str(MODEL), "1", str(MAX_LEN), "512"]


def step_nsys(r: Runner, p: Dict[str, Any], ids: Sequence[int]) -> Dict[str, Any]:
    got: Dict[str, Dict[str, int]] = {}
    loads: Dict[str, Any] = {}
    tune: Dict[str, Any] = {}
    # G589: a load whose GEMV choice cache misses tunes (on the tiny model 730 launches and 532 event waits [measured]
    # = gemv_tune_calc [calc]); the first load after a build writes the cache, so it runs untraced here
    warm = r.run("gemv_cache", ["nice", "-n", "19", *session_cmd()], {}, stdin="", timeout=BUDGET_MIN["nsys"] * 60)
    if warm["rc"] != 0:
        raise RuntimeError(f"the cache-writing load: exit {warm['rc']}")
    tune["untraced_load"] = gemv_tune_calc(warm["stderr"])
    for tag, extra, lines in nsys_runs(ids):
        rep = str(r.scratch / f"nsys_{tag}")
        res = r.run(f"nsys_{tag}", nsys_counts.profile_argv(rep, session_cmd()),
                    extra, stdin="".join(ln + "\n" for ln in lines), timeout=BUDGET_MIN["nsys"] * 60)
        if res["rc"] != 0:
            raise RuntimeError(f"nsys profile {tag}: exit {res['rc']}")
        loads[tag] = ne1_load(res["stderr"])
        tune[tag] = gemv_tune_calc(res["stderr"])
        if tune[tag]["timed_shapes"] or tune[tag]["timed_band8_shapes"]:  # a failed timing launched too
            raise RuntimeError(f"nsys profile {tag}: the load tuned {tune[tag]['timed_shapes']} GEMV shapes after the "
                               "cache-writing load (the cache did not hold): its launches would not cancel")
        csvs = [r.run(f"stats_{tag}_{name}", nsys_counts.stats_argv(rep + ".nsys-rep", name), {}, timeout=600)["stdout"]
                for name in nsys_counts.REPORTS]
        got[tag] = counts(csvs[0], csvs[1], allow_none=tag == "load_only")  # a cached load may launch nothing
    tok0 = per_token(got["one_row_9"], got["one_row_33"], 24)
    tokf = per_token(got["fit_one_row_9"], got["fit_one_row_33"], 24)
    pre = {k: got["prefill_20"][k] - got["load_only"][k] for k in got["load_only"]}
    rule = resident_rule(tokf, p)

    def held(pred: Dict[str, Any], meas: Dict[str, Any]) -> Dict[str, Any]:
        return {k: {**miss(pred[k], meas[k]), "equal": pred[k] == meas[k], "label": "calc vs measured"}
                for k in ("launches", "event_syncs", "stream_syncs")}
    fit_pred = {"launches": rule["predicted_launches"], "event_syncs": p["token"]["event_syncs"] + rule["layers_holding_blocks"],
                "stream_syncs": p["token"]["stream_syncs"]}
    return {"method": "nsys profile --trace=cuda of `session`; counts by difference of runs (the load and the prompt pass "
                      "cancel): token = (G 33 - G 9) / 24 on a one-row prompt; the 20-row pass = (G 1 of 20 rows) - (load only)",
            "how_resident_blocks_enter": "each layer holding at least one resident block adds 6 launches and one event "
                                         "wait per token [calc]: 966 with none, 1,206 with all 40. The fitted cache places "
                                         "its blocks adaptively, so the layer count is read from the trace's event waits "
                                         "and the launches are held to 966 + 6 x that count (rule.consistent)",
            "token_cache0": held(p["token"], tok0), "prefill_20": held(p["prefill_20"], pre),
            "token_fitted": {**held(fit_pred, tokf), "rule": rule, "at_load": loads["fit_one_row_33"],
                             "every_layer_bound": p["token_every_layer"]},
            "kernel_instances_equal_launch_calls": all(c["launches"] == c["kernel_instances"] for c in got.values()),
            "load_only": {"launches": {"predicted": 0, "measured": got["load_only"]["launches"],
                                       "label": "calc (no launch outside the GEMV tuning, cached) vs measured"},
                          "gemv_tune": tune},
            "runs": got}


def step_split(r: Runner, p: Dict[str, Any]) -> Dict[str, Any]:
    res = r.run("bench_split", [str(EXE), "bench", str(MODEL), "16", "64"], {"CARTHAGE_MOE_PROF": "1", "CARTHAGE_MAX_LEN": str(MAX_LEN)},
                timeout=BUDGET_MIN["split_cache0"] * 180)
    s = moe_prof(res["stderr"])
    if res["rc"] != 0 or s is None:
        raise RuntimeError(f"bench: exit {res['rc']}, no 'MoE decode' line" if s is None else f"bench: exit {res['rc']}")
    return {"what": "`bench 16 64` under CARTHAGE_MOE_PROF: no cache, random ids, decode from context 1 [measured]", "split": s,
            "cpu_experts_ms": {**miss(p["cpu_experts_cache0_ms"], s["cpu_experts_ms"]), "label": "calc (534.8 MB at 17.37 GB/s) vs measured"},
            "bench": json.loads(res["stdout"].strip().splitlines()[-1])}


def step_timed(r: Runner, p: Dict[str, Any], ids: Sequence[int], idle_mib: int) -> Dict[str, Any]:
    rows = session_rows(ids)
    fit = {"CARTHAGE_EXPERT_GPU_MB": "auto", "CARTHAGE_TEST_EXPERT_FIT_MIB": str(p["fit_room_mib"])}
    settled = r.settle()
    res = r.session("timed", session_cmd(), fit, [x["line"] for x in rows], timeout=BUDGET_MIN["timed"] * 180)
    lines = [o for o in res["out"] if "t" in o]
    if res["rc"] != 0 or len(lines) != len(rows):
        raise RuntimeError(f"timed session: exit {res['rc']}, {len(lines)} of {len(rows)} rows")
    split = moe_profs(res["stderr"])  # one per row (G572)
    if len(split) != len(rows):
        raise RuntimeError(f"timed session: {len(split)} split lines for {len(rows)} rows")
    stats = [{**row_stats(o, x["prompt_rows"]), **s, "split": sp}
             for o, x, s, sp in zip(lines, rows, res["rows"], split, strict=True)]
    by = {c: [s for s, x in zip(stats, rows, strict=True) if x["context"] == c] for c in ("noise", "4096", "24576")}
    out: Dict[str, Any] = {"settled_before": settled, "ready_s": res["ready_s"], "at_load": ne1_load(res["stderr"]),
                           "cache_counters": ne1_counters(res["stderr"]),
                           "kv_state": next((o["kv_state"] for o in res["out"] if "kv_state" in o), None),
                           "noise_floor": {**noise_floor([s["tok_s"] for s in by["noise"]]), "label": "measured, tok/s of repeat rows"},
                           "peak_vram_mib": {**miss(p["vram_fit_mib"], max(res["mem_mib"]) - idle_mib),
                                             "label": "calc vs measured (device memory above idle, read between rows)"}}
    for ctx in ("4096", "24576"):
        med = statistics.median(s["tok_s"] for s in by[ctx])
        pr = p["tok_s"][ctx]
        m = miss(pr["plan"]["central"], round(med, 2))
        near = min(pr["constructions"], key=lambda k: abs(pr["constructions"][k] - med))
        out[ctx] = {
            "tok_s": {**m, "label": "calc (plan 4.1, construction C) vs measured (median of the rows)", "plan_range": pr["plan"]["range"],
                      "restated_range": pr["restated_range"], "in_restated_range": pr["restated_range"][0] <= med <= pr["restated_range"][1],
                      "constructions": pr["constructions"], "nearest_construction": near,
                      **({"drill_down": "by layer type first (plan P12): the per-token split at this context"} if m["miss"] else {})},
            "ttft_s": {"measured": statistics.median(s["ttft_s"] for s in by[ctx]), "predicted": None,
                       "label": "measured; the plan states no prefill prediction for this family", "prompt_rows": by[ctx][0]["prompt_rows"]},
            "token_ms": {k: statistics.median(s["token_ms"][k] for s in by[ctx]) for k in ("median", "p10", "p90", "max")},
            "per_token_split": {"measured": {k: statistics.median(s["split"][k] for s in by[ctx]) for k in SPLIT_KEYS},
                                "label": "measured: the median over the rows of the line `session` prints per row (host "
                                         "timestamps around the engine's existing waits; no sync added)"},
            "repeat_spread_pct": noise_floor([s["tok_s"] for s in by[ctx]])["spread_pct"] if len(by[ctx]) > 1 else None,
            "rows": by[ctx]}
    out["noise_rows"] = by["noise"]
    return out


def step_route(r: Runner, p: Dict[str, Any], ids: Sequence[int], layers: int, experts: int) -> Dict[str, Any]:
    dump = r.scratch / "route.bin"
    row = session_rows(ids)[NOISE_ROWS]
    fit = {"CARTHAGE_EXPERT_GPU_MB": "auto", "CARTHAGE_TEST_EXPERT_FIT_MIB": str(p["fit_room_mib"]), "CARTHAGE_ROUTE_DUMP": str(dump)}
    res = r.session("route", ["nice", "-n", "19", *session_cmd()], fit, [row["line"]], timeout=BUDGET_MIN["route"] * 180)
    eng = ne1_counters(res["stderr"])
    kv = next((o["kv_state"] for o in res["out"] if "kv_state" in o), None)
    if res["rc"] != 0 or eng is None or kv is None:
        raise RuntimeError(f"route session: exit {res['rc']}, counters {eng}, kv_state {kv}")
    rep = r.run("replay", ["nice", "-n", "19", sys.executable, str(ROOT / "tools" / "moe_route_stats.py"), str(dump), str(layers),
                           "--experts", str(experts), "--adaptive", str(kv[2]), "--margin", "3", "--half-life", "128"], {}, timeout=600)
    replay = json.loads(rep["stdout"])
    return {"what": "one row at 4,096 with the route dump; the engine's counters against tools/moe_route_stats.py --adaptive at "
                    "the engine's final block count (margin 3, half-life 128: native/engine.h)",
            "engine": eng, "replay": {k: replay[k] for k in ("blocks", "tokens", "picks", "hits", "uploads", "hit_share")},
            "counters_equal": all(eng[k] == replay[k] for k in ("picks", "hits", "uploads")),
            "hit_share": {**miss(round(replay["hit_share"], 4), round(eng["hit_share"], 4)), "label": "replay of the same dump vs the engine [measured]"},
            "plan_hit_share_at_1114_blocks": [p["hit_share_replay_1114"], "measured replay, ten tasks; another trace and block count"],
            "kv_state": kv}


# ---- the record ------------------------------------------------------------------------------------------------------
def scrub(o: Any, scratch: Path) -> Any:
    """No home path, key or address in a committed record: the repository, the scratch directory and the model by name."""
    if isinstance(o, dict):
        return {scrub(k, scratch): scrub(v, scratch) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [scrub(v, scratch) for v in o]
    if not isinstance(o, str):
        return o
    for a, b in ((str(scratch), "<scratch>"), (str(ROOT), "<repo-root>"), (str(MODEL), "<model>"), (sys.executable, "python3")):
        o = o.replace(a, b)
    return _KEY.sub("<key>", _MAIL.sub("<email>", _HOME.sub("<home>", o)))


def assert_clean(text: str) -> None:
    for name, rx in (("a home path", _HOME), ("an address", _MAIL), ("a key", _KEY)):
        m = rx.search(text)
        if m:
            raise ValueError(f"the record holds {name} after the scrub: {m.group(0)[:12]}...")


def find_misses(o: Any, path: str = "") -> List[str]:
    if isinstance(o, dict):
        here = [path] if o.get("miss") is True else []
        return here + [m for k, v in o.items() if k != "runs" for m in find_misses(v, f"{path}.{k}" if path else str(k))]
    return []


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="N35 P12: the timed trace of the real KAT file (see the module docstring)")
    ap.add_argument("--scratch", type=Path, required=True, help="traces and raw outputs (outside the repository)")
    ap.add_argument("--dry-run", action="store_true", help="no GPU and no process: commands built, parsers fed fake outputs")
    ap.add_argument("--fake-tok-s-scale", type=float, default=1.0, help="dry run: scale the fake rows' speed (a miss)")
    ap.add_argument("--fake-refuse", default="", help="dry run: KEY=VALUE of the preflight probe (a refusal)")
    a = ap.parse_args(argv)
    a.scratch.mkdir(parents=True, exist_ok=True)
    results = a.scratch / "dry_results" if a.dry_run else RESULTS
    results.mkdir(parents=True, exist_ok=True)  # the queue creates its own directory and writes its own log
    logp = results / "queue.log"

    def log(msg: str) -> None:
        with open(logp, "a") as f:
            f.write(f"{time.strftime('%F %T')} load {os.getloadavg()[0]:.2f} {scrub(msg, a.scratch)}\n")

    p = predictions()
    r: Runner = FakeRunner(a.scratch, log, a.fake_tok_s_scale) if a.dry_run else Runner(a.scratch, log)
    out: Dict[str, Any] = {
        "what": "N35 P12: the timed trace of kat-dev.cbin in the native engine, predicted vs measured",
        "dry_run": a.dry_run, "date": time.strftime("%F"), "max_len": MAX_LEN, "budget_min": BUDGET_MIN,
        "labels": {"calc": "from the cost model's records, written before the run", "measured": "this run",
                   "estimate": "the budget and the launch / wait unit costs"},
        "predictions": p, "steps": [], "commands": r.commands}
    log(f"== N35 P12 queue {'DRY RUN (no process started) ' if a.dry_run else ''}budget {sum(BUDGET_MIN.values())} min [estimate]")

    def finish(verdict: str, rc: int) -> int:
        out["steps"].append({"step": "verdict", "loadavg": round(r.loadavg(), 2)})
        out["misses"] = find_misses({k: out[k] for k in ("nsys", "split_cache0", "timed", "route") if k in out})
        out["verdict"] = "miss" if verdict == "pass" and out["misses"] else verdict
        text = json.dumps(scrub(out, a.scratch), indent=1) + "\n"
        assert_clean(text)
        (results / "q35_p12.json").write_text(text)
        log(f"== verdict {out['verdict']} misses {out['misses']}")
        return 1 if out["verdict"] == "miss" else rc

    # 1. preflight
    if a.dry_run:
        probe: Dict[str, Any] = {"lock_held": True, "binary": (True, "dry run"), "nsys": "nsys", "model_bytes": 1, "ram_gib": 25.0,
                                 "disk_gb": 100.0, "gpu_pids": [], "prompt_ids": MAX_LEN}
        if a.fake_refuse:
            k, v = a.fake_refuse.split("=", 1)
            probe[k] = json.loads(v)
    else:
        probe = gather_probe(a.scratch)
    bad = preflight(probe)
    out["steps"].append({"step": "preflight", "loadavg": round(r.loadavg(), 2), "probe": probe})
    log(f"-- preflight {probe}")
    if bad:
        out["refused"] = bad
        for b in bad:
            log(f"   REFUSED: {b}")
        return finish("refused", 2)
    out["stamp"] = r.stamp()
    log(f"   stamp {out['stamp']}")
    ids = prompt_ids()
    layers, experts = 40, 256
    if not a.dry_run:
        moe = _tool("tools.carthage_cost.moe")
        s = moe.shape(moe.header(str(MODEL)))  # the header only
        layers, experts = s["layers"], s["E"]  # the MoE layers: the dump holds one call per MoE layer
    idle_mib = r.mem_mib()
    steps = {"nsys": lambda: step_nsys(r, p, ids), "split_cache0": lambda: step_split(r, p),
             "timed": lambda: step_timed(r, p, ids, idle_mib), "route": lambda: step_route(r, p, ids, layers, experts),
             "g539": lambda: dict(G539)}  # none of the four fits this load: each entry says why
    for name, _ in STEPS[1:-1]:
        t0, before = time.perf_counter(), r.loadavg()
        log(f"-- {name} (budget {BUDGET_MIN[name]} min [estimate])")
        try:
            out[name] = steps[name]()
        except (RuntimeError, ValueError, KeyError, OSError, subprocess.SubprocessError) as e:
            # the record says which step failed; the steps before it stay
            out["error"] = {"step": name, "error": f"{type(e).__name__}: {e}"}
            log(f"   FAILED {name}: {type(e).__name__}: {e}")
            out["steps"].append({"step": name, "failed": True})
            return finish("error", 3)
        out["steps"].append({"step": name, "seconds": round(time.perf_counter() - t0, 1), "loadavg": [round(before, 2), round(r.loadavg(), 2)],
                             "budget_min": BUDGET_MIN[name]})
        log(f"   done {name} in {time.perf_counter() - t0:.0f} s")
    return finish("pass", 0)


if __name__ == "__main__":
    sys.exit(main())
