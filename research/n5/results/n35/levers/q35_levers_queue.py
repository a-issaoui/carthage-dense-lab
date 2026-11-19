#!/usr/bin/env python3
"""N35 KAT, the three prefill / decode levers on the real file (N5 G613, G614 a and b; 2026-11-19).

  AS1     split-over-positions decode attention at head_dim 256 for the gated layers (G613, byte_identical; CARTHAGE_AS1)
  PA2     flash prefill attention at head_dim 256 for the gated layers (G614 a, reassociation; CARTHAGE_PA2)
  dnchunk the chunked (WY) gated delta rule for prefill passes (G614 b, reassociation; dispatch.json
          mixer.deltanet.chunked has no knob: it is on in both arms, and its effect is read against P12's committed
          baseline, binary de08bc4e, labelled as such)

Budget about 51 minutes [estimate, BUDGET_MIN below; a process is killed at three times its step's budget, a stated
bound], plus the quiet-host wait before the timed rows (up to 60 minutes, recorded). Everything on kat-dev.cbin behind
CARTHAGE_Q35_LAYOUT=1 at max_len 24,576, cheap fail-fast steps first:

  preflight     P12's refusals (the lock, the binary's source stamp, nsys, the file, RAM, scratch disk >= 20 GB, GPU
                idle) and the gate's inputs (the oracle's hidden states, G544's record)
  warm          one untraced load writes the GEMV choice cache, so no later load tunes (a traced load that tunes is
                refused by name, G589)
  levelb_native the quality gate's engine half: ../p11/q35_levelb_native.py `native` with G544's --runs list, tag
                `levers` (every prefill piece of up to 1,301 rows takes PA2 and the chunked step)
  levelb_score  its CPU half (`score`) against the oracle's hidden states already computed for G544; the gate: the
                upper 95% bound of the pooled output delta-NLL <= 0.05 nats (G544's rule). A failed gate stops here
  timed         interleaved A/B, arms ON (every lever) and OFF (CARTHAGE_PA2=0 CARTHAGE_AS1=0), order ABBA, one
                `session` load per arm visit: a warm-up row (P12's 12-row prompt), then P12's 4,031- and 24,447-row
                prompts, 129 greedy tokens each (TTFT, decode tok/s at 4,096 and 24,576). Before it the host must be
                quiet: no make / nvcc / cicc / ptxas / pytest outside this queue and the load under 3
  drill         only on a miss over 15%: one `nsys --trace=cuda` load per arm at the missed context (`G 2`), kernel
                sums by group (the drill queue's grouping) against the levers' measured kernel savings
  verdict       results/q35_levers.json: predicted against measured, labelled, scrubbed

Every step logs the load average and the CPU seconds of processes outside this queue's tree (N5 G606). Helpers are
imported from ../p12/q35_p12_queue.py and ../drill/q35_drill_queue.py.

    python3 tools/measuring_lock.py run -- python3 -P research/n5/results/n35/levers/q35_levers_queue.py --scratch <scratch>
    python3 -P research/n5/results/n35/levers/q35_levers_queue.py --dry-run --scratch <scratch>   (no GPU, no process)
    python3 -P research/n5/results/n35/levers/q35_levers_queue.py --predict                       (the predictions only)
"""
import argparse
import importlib.util
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RESULTS = HERE / "results"


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p12 = _load("q35_p12_queue", HERE.parent / "p12" / "q35_p12_queue.py")
drill = _load("q35_drill_queue", HERE.parent / "drill" / "q35_drill_queue.py")

LEVELB = HERE.parent / "p11" / "q35_levelb_native.py"
G544_RECORD = HERE.parent / "p11" / "q35_levelb_native.json"
P12_RECORD = HERE.parent / "p12" / "results" / "q35_p12.json"
ORACLE_DIR = Path("/var/tmp/kat_p11")
ORACLE_FILES = ("levelb_oracle_hidden.npz", "levelb_oracle_state.npz", "levelb_oracle.json")
TAG = "levers"
GATE_NATS = 0.05
PROMPTS = {"4096": 4031, "24576": 24447}  # P12's prompt rows at its two contexts
WARMUP_ROWS = p12.NOISE_PROMPT            # P12's 12-row repeat prompt, one row per load, not scored
ARMS = {"on": {}, "off": {"CARTHAGE_PA2": "0", "CARTHAGE_AS1": "0"}}
ORDER = ("on", "off", "off", "on")        # ABBA
AS1_ARMS = {"on": {}, "as1_off": {"CARTHAGE_AS1": "0"}}  # --as1-check: AS1 alone, at 4,096
AS1_ORDER = ("on", "as1_off", "as1_off", "on")
AS1_NOT_COMPARABLE = ("withheld: a visit's tokens differ, so AS1's byte_identical claim failed on this run and its "
                      "decode ratio would compare two workloads")
DECODE_NOT_COMPARABLE = ("not comparable: tokens differ (PA2's reassociation moves a token, so the arms decode other "
                         "tokens through other experts); the decode evidence is the AS1-only check, q35_levers_as1.json")
NO_SWITCH = ("dnchunk (mixer.deltanet.chunked, G614 b) has no off switch (dispatch.json knob env null): it runs in both "
             "arms; its effect is ON or OFF against P12's committed baseline (binary de08bc4e, 2026-11-18), which also "
             "carries every other change since that binary")
BUSY = ("make", "gmake", "nvcc", "cicc", "ptxas", "cudafe++", "fatbinary", "nvlink")
QUIET_LOAD = 3.0
QUIET_WAIT_S = 3600
MIN_RAM_GIB = 19.0
STEPS = ["preflight", "warm", "levelb_native", "levelb_score", "timed", "drill", "verdict"]
BUDGET_MIN = {"preflight": 1, "warm": 2, "levelb_native": 11, "levelb_score": 4, "timed": 22, "drill": 10, "verdict": 1,
              "as1_check": 7}  # [estimate]

# The levers' measured kernel figures (one KAT layer's shape on the GTX 1650, nsys kernel sums) [measured]
KERNEL = {
    "pa2_ms_per_layer": {"4096": {"pa1": 333.0, "pa2": 97.0, "rows": 4096},
                         "24576": {"pa1": 9988.0, "pa2": 3337.0, "rows": 24448}},  # dispatch.json attn.gate.pa2
    "attn_layers": 10,
    "dn_all_layers_s": {"4096": {"serial": 4.76, "chunked": 1.22}, "24576": {"serial": 26.2, "chunked": 6.76}},  # dnchunk README
    "as1_attention_ratio": 0.845,  # G613: AS1 / the generic kernel per launch at ~24,570 positions, KAT's shape
    "decode_attention_ms": {"4096": 1.997, "24576": 11.476},  # drill q35_drill.json, attention group per token
}


# ---- the predictions (pure) ------------------------------------------------------------------------------------------
def predictions(p12rec: Dict[str, Any], k: Dict[str, Any] = KERNEL) -> Dict[str, Any]:
    """Per arm and context: TTFT and decode tok/s [estimate] = P12's measured row less each lever's measured kernel
    saving. PA2 at 4,031 rows scales the 4,096-row pair by rows squared (the scores' MACs); AS1's saving is the
    attention group's per-token time x (1 - its per-launch ratio), the ratio measured at ~24,570 positions and assumed
    at 4,096 too."""
    out: Dict[str, Any] = {"label": "estimate: P12 measured (binary de08bc4e) less the levers' measured kernel savings",
                           "baseline_p12": {}, "off": {}, "on": {}, "savings_s": {}}
    for ctx, rows in PROMPTS.items():
        t = p12rec["timed"][ctx]
        ttft, tok_s = float(t["ttft_s"]["measured"]), float(t["tok_s"]["measured"])
        pa = k["pa2_ms_per_layer"][ctx]
        pa2 = (pa["pa1"] - pa["pa2"]) * (rows / pa["rows"]) ** 2 * k["attn_layers"] / 1e3
        dn = k["dn_all_layers_s"][ctx]["serial"] - k["dn_all_layers_s"][ctx]["chunked"]
        as1_ms = k["decode_attention_ms"][ctx] * (1.0 - k["as1_attention_ratio"])
        on_tok = 1e3 / (1e3 / tok_s - as1_ms)
        out["baseline_p12"][ctx] = {"ttft_s": ttft, "tok_s": tok_s}
        out["savings_s"][ctx] = {"pa2": round(pa2, 2), "dnchunk": round(dn, 2), "as1_ms_per_token": round(as1_ms, 3)}
        out["off"][ctx] = {"ttft_s": round(ttft - dn, 2), "tok_s": round(tok_s, 2)}
        out["on"][ctx] = {"ttft_s": round(ttft - dn - pa2, 2), "tok_s": round(on_tok, 2)}
    return out


# ---- the gate (pure) ------------------------------------------------------------------------------------------------
def gate(score: Dict[str, Any], g544: Dict[str, Any], limit: float = GATE_NATS) -> Dict[str, Any]:
    """The serve schedule's output tokens: the pooled delta-NLL, its upper 95% bound (t over the task means) against
    the limit, and the deltas against G544's record (the same runs on the pre-lever engine)."""
    o, b = score["serve"]["output"], g544["serve"]["output"]
    ub = float(o["ci95_t"][1])
    out = {"pooled": o["pooled"], "upper_bound": ub, "limit": limit, "passes": ub <= limit,
           "kl_pooled": o["kl_pooled"], "top1_agreement": o["top1_agreement"], "n": o["n"],
           "g544": {"pooled": b["pooled"], "upper_bound": b["ci95_t"][1], "kl_pooled": b["kl_pooled"],
                    "top1_agreement": b["top1_agreement"]},
           "pooled_minus_g544": o["pooled"] - b["pooled"], "upper_bound_minus_g544": ub - b["ci95_t"][1],
           "tasks_minus_g544": {n: o["tasks"][n]["delta_nll"] - b["tasks"][n]["delta_nll"] for n in o["tasks"] if n in b["tasks"]},
           "label": "measured (both records: the native engine against the same fp32 oracle hidden states)"}
    if "rows" in score and "rows" in g544:
        out["rows_mode_pooled"] = {"levers": score["rows"]["output"]["pooled"], "g544": g544["rows"]["output"]["pooled"]}
    return out


def g544_runs(g544: Dict[str, Any]) -> str:
    return ",".join(f"{r['task']}:{r['mode']}" for r in g544["runs"])


# ---- the timed rows (pure) ------------------------------------------------------------------------------------------
def session_lines(ids: Sequence[int]) -> List[Dict[str, Any]]:
    def g(rows: int) -> str:
        return f"G {p12.TOKENS} " + " ".join(str(i) for i in ids[:rows])
    return ([{"context": "warmup", "prompt_rows": WARMUP_ROWS, "line": g(WARMUP_ROWS)}]
            + [{"context": c, "prompt_rows": n, "line": g(n)} for c, n in PROMPTS.items()])


def ab_summary(visits: List[Dict[str, Any]], pred: Dict[str, Any], p12rec: Dict[str, Any]) -> Dict[str, Any]:
    """visits: [{arm, rows: {ctx: row_stats + tok}}] in run order. Per context: each arm's median TTFT and tok/s
    against its prediction, ON / OFF, the ABBA pairs, the token streams (equal within an arm: the same config gives
    the same tokens), and ON / OFF against P12's committed rows (dnchunk's only comparison)."""
    out: Dict[str, Any] = {"order": [v["arm"] for v in visits], "no_switch": NO_SWITCH}
    for ctx in PROMPTS:
        by = {a: [v["rows"][ctx] for v in visits if v["arm"] == a] for a in ARMS}
        ent: Dict[str, Any] = {}
        for a, rows in by.items():
            ttft = statistics.median(r["ttft_s"] for r in rows)
            tok = statistics.median(r["tok_s"] for r in rows)
            ent[a] = {"ttft_s": {**p12.miss(pred[a][ctx]["ttft_s"], round(ttft, 2)), "values": [r["ttft_s"] for r in rows],
                                 "label": "estimate vs measured (median of the arm's rows)"},
                      "tok_s": {**p12.miss(pred[a][ctx]["tok_s"], round(tok, 2)), "values": [r["tok_s"] for r in rows],
                                "label": "estimate vs measured (median of the arm's rows)"},
                      "tokens_equal_within_arm": all(r["tok"] == rows[0]["tok"] for r in rows)}
        on, off = ent["on"], ent["off"]
        ent["on_over_off"] = {"ttft": on["ttft_s"]["measured"] / off["ttft_s"]["measured"],
                              "tok_s": on["tok_s"]["measured"] / off["tok_s"]["measured"],
                              "predicted_ttft": pred["on"][ctx]["ttft_s"] / pred["off"][ctx]["ttft_s"],
                              "predicted_tok_s": pred["on"][ctx]["tok_s"] / pred["off"][ctx]["tok_s"],
                              "label": "measured (estimate for predicted_*)"}
        ref = by["on"][0]["tok"]  # every visit of both arms must decode this sequence before a decode ratio is published
        ent["tokens_equal_on_off"] = all(r["tok"] == ref for rows in by.values() for r in rows)
        ent["first_divergence_on_off"] = first_divergence([r["tok"] for rows in by.values() for r in rows])
        if not ent["tokens_equal_on_off"]:  # another token stream routes other experts: a workload, not a lever, moved
            ent["on_over_off"]["tok_s"] = ent["on_over_off"]["predicted_tok_s"] = DECODE_NOT_COMPARABLE
        t = p12rec["timed"][ctx]
        base = {"ttft_s": float(t["ttft_s"]["measured"]), "tok_s": float(t["tok_s"]["measured"])}
        vs: Dict[str, Any] = {
            a: {"ttft": ent[a]["ttft_s"]["measured"] / base["ttft_s"], "tok_s": ent[a]["tok_s"]["measured"] / base["tok_s"]}
            for a in ARMS}
        vs["base"] = base
        vs["label"] = "measured against P12's committed rows (another binary and day: dnchunk's only comparison, plus drift)"
        ent["vs_p12_baseline"] = vs
        out[ctx] = ent
    return out


def as1_summary(visits: List[Dict[str, Any]], pred: Dict[str, Any]) -> Dict[str, Any]:
    """The AS1-only check at 4,096 (PA2 and dnchunk on in both arms): AS1 is byte_identical, so every visit's tokens
    are equal, and the decode ratio isolates AS1 (the main A/B's arms decode different tokens once PA2's reassociation
    moves one: other experts, another CPU expert time)."""
    by = {a: [v["rows"]["4096"] for v in visits if v["arm"] == a] for a in AS1_ARMS}
    tok = {a: statistics.median(r["tok_s"] for r in rows) for a, rows in by.items()}
    first = by["on"][0]["tok"]
    equal = all(r["tok"] == first for rows in by.values() for r in rows)
    ratio: Any = AS1_NOT_COMPARABLE
    if equal:
        ratio = {**p12.miss(round(pred["on"]["4096"]["tok_s"] / pred["off"]["4096"]["tok_s"], 4), round(tok["on"] / tok["as1_off"], 4)),
                 "label": "estimate (AS1's measured per-launch ratio on the attention group) vs measured"}
    return {"order": [v["arm"] for v in visits],
            "tok_s": {a: {"median": tok[a], "values": [r["tok_s"] for r in by[a]]} for a in by},
            "ttft_s": {a: [r["ttft_s"] for r in by[a]] for a in by},
            "tokens_equal_every_visit": equal,
            "first_divergence": first_divergence([r["tok"] for rows in by.values() for r in rows]),
            "on_over_as1_off": ratio}


def first_divergence(seqs: Sequence[Sequence[int]]) -> Optional[int]:
    """The first token index where any sequence differs from the first one (a length difference counts), or None."""
    out: Optional[int] = None
    for t in seqs[1:]:
        i = next((j for j, (x, y) in enumerate(zip(seqs[0], t, strict=False)) if x != y),
                 None if len(t) == len(seqs[0]) else min(len(t), len(seqs[0])))
        if i is not None:
            out = i if out is None else min(out, i)
    return out


# ---- the host (pure parts tested) -----------------------------------------------------------------------------------
def busy_procs(own: Optional[int] = None) -> List[Dict[str, Any]]:
    """Build and test processes outside this queue's tree: make / nvcc / cicc and friends, and any pytest."""
    own = os.getpid() if own is None else own
    procs: Dict[int, int] = {}
    info: Dict[int, Dict[str, Any]] = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            comm = Path(f"/proc/{p}/comm").read_text().strip()
            cmd = Path(f"/proc/{p}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            ppid = int(Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        procs[int(p)] = ppid
        info[int(p)] = {"comm": comm, "cmd": cmd}
    mine, todo = set(), [own]
    while todo:
        x = todo.pop()
        mine.add(x)
        todo += [c for c, pp in procs.items() if pp == x and c not in mine]
    return [{"pid": p, "comm": i["comm"]} for p, i in sorted(info.items())
            if p not in mine and is_busy(i["comm"], i["cmd"])]


def is_busy(comm: str, cmd: str) -> bool:
    return comm in BUSY or "pytest" in comm or any(w.endswith("pytest") or w == "pytest" for w in cmd.split()[:3]) \
        or " -m pytest" in cmd


def ram_gib() -> float:
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) / 2**20
    raise RuntimeError("no MemAvailable")


class Host:
    """The waits: RAM before each load, a quiet host before the timed rows. Each returns its record."""

    def __init__(self, log: Any) -> None:
        self.log = log

    def wait_ram(self, wait_s: int = 900) -> Dict[str, Any]:
        t0 = time.monotonic()
        while ram_gib() < MIN_RAM_GIB:
            if time.monotonic() - t0 > wait_s:
                raise RuntimeError(f"{ram_gib():.1f} GiB of RAM available after {wait_s} s: below {MIN_RAM_GIB} GiB")
            time.sleep(20)
        return {"ram_gib": round(ram_gib(), 2), "waited_s": round(time.monotonic() - t0)}

    def wait_quiet(self, wait_s: int = QUIET_WAIT_S) -> Dict[str, Any]:
        t0 = time.monotonic()
        while True:
            busy, load = busy_procs(), os.getloadavg()[0]
            if not busy and load < QUIET_LOAD:
                return {"quiet": True, "waited_s": round(time.monotonic() - t0), "load": round(load, 2), "busy": []}
            if time.monotonic() - t0 > wait_s:
                self.log(f"   quiet: not reached in {wait_s} s (load {load:.2f}, {len(busy)} busy): the rows are disturbed")
                return {"quiet": False, "waited_s": round(time.monotonic() - t0), "load": round(load, 2),
                        "busy": sorted({b["comm"] for b in busy})}
            time.sleep(30)


class FakeHost(Host):
    def wait_ram(self, wait_s: int = 900) -> Dict[str, Any]:
        return {"ram_gib": 25.0, "waited_s": 0}

    def wait_quiet(self, wait_s: int = QUIET_WAIT_S) -> Dict[str, Any]:
        return {"quiet": True, "waited_s": 0, "load": 0.3, "busy": []}


class LeversFake(drill.DrillFake):
    """The dry run: P12's fake session with token ids, the Level B commands writing a record of G544's shape."""

    def __init__(self, scratch: Path, log: Any, nll_shift: float = 0.0) -> None:
        super().__init__(scratch, log)
        self.nll_shift = nll_shift

    def run(self, tag: str, cmd: Sequence[str], extra: Dict[str, str], stdin: str = "", timeout: float = 600) -> Dict[str, Any]:
        if any(str(c).endswith("q35_levelb_native.py") for c in cmd):
            self.note(tag, cmd, extra, timeout)
            lb = Path(cmd[cmd.index("--scratch") + 1])
            if "score" in cmd:
                rec = json.loads(G544_RECORD.read_text())
                o = rec["serve"]["output"]
                o["pooled"] += self.nll_shift
                o["ci95_t"] = [o["ci95_t"][0] + self.nll_shift, o["ci95_t"][1] + self.nll_shift]
                (lb / f"levelb_score_{TAG}.json").write_text(json.dumps(rec))
            return {"rc": 0, "stdout": "", "stderr": "", "seconds": 0.0}
        return super().run(tag, cmd, extra, stdin, timeout)

    def session(self, tag: str, cmd: Sequence[str], extra: Dict[str, str], lines: Sequence[str], timeout: float) -> Dict[str, Any]:
        got = p12.FakeRunner.session(self, tag, cmd, extra, lines, timeout)
        for o, ln in zip(got["out"], lines, strict=False):
            if "t" in o:
                rows = len(ln.split()) - 2
                o["t"] = [rows * (0.005 if extra.get("CARTHAGE_PA2") != "0" else 0.008) + x - o["t"][0] for x in o["t"]]
        return got


# ---- the steps ------------------------------------------------------------------------------------------------------
def levelb_dir(scratch: Path, oracle: Path) -> Path:
    """<scratch>/levelb with the oracle's files linked in (read-only use: `score` reads them, `native` writes its own)."""
    d = scratch / "levelb"
    d.mkdir(parents=True, exist_ok=True)
    for f in ORACLE_FILES:
        dst, want = d / f, (oracle / f).resolve()
        if dst.is_symlink():
            if dst.resolve() != want:  # a reused scratch: never score against another oracle
                raise ValueError(f"{dst} links to {dst.resolve()}, not the requested oracle's {want}")
        elif dst.exists():
            raise ValueError(f"{dst} is not a link to the oracle's file: remove it or use another --scratch")
        else:
            dst.symlink_to(want)
    return d


def levelb_cmd(sub: str, lb: Path, runs: str) -> List[str]:
    cmd = ["nice", "-n", "19", sys.executable, "-P", str(LEVELB), sub, "--scratch", str(lb), "--tag", TAG]
    return cmd + (["--runs", runs] if sub == "native" else [])


def visit(r: Any, host: Host, arm: str, n: int, ids: Sequence[int], arms: Optional[Dict[str, Dict[str, str]]] = None,
          contexts: Sequence[str] = tuple(PROMPTS)) -> Dict[str, Any]:
    arms = ARMS if arms is None else arms
    rows = [x for x in session_lines(ids) if x["context"] in ("warmup", *contexts)]
    ram = host.wait_ram()
    c0 = drill.cpu_stamp()
    res = r.session(f"timed_{n}_{arm}", p12.session_cmd(), {**drill.fit_env(), **arms[arm]}, [x["line"] for x in rows],
                    timeout=BUDGET_MIN["timed"] * 60)
    lines = [o for o in res["out"] if "t" in o]
    if res["rc"] != 0 or len(lines) != len(rows):
        raise RuntimeError(f"timed session {n} ({arm}): exit {res['rc']}, {len(lines)} of {len(rows)} rows")
    stats = {x["context"]: {**p12.row_stats(o, x["prompt_rows"]), "tok": o["tok"], **s}
             for o, x, s in zip(lines, rows, res["rows"], strict=True)}
    return {"arm": arm, "env": arms[arm], "ram_before": ram, "ready_s": res["ready_s"], "at_load": p12.ne1_load(res["stderr"]),
            "rows": stats, "cpu": drill.others_cpu(c0, drill.cpu_stamp())}


def drill_one(r: Any, arm: str, ctx: str, ids: Sequence[int]) -> Dict[str, Any]:
    """One traced load, `G 2` of the context's prompt: the prompt pass's kernels by group (one decoded token is in it:
    the decode's per-token groups are under 0.1 s, below this step's reading)."""
    rep = str(r.scratch / f"nsys_{ctx}_{arm}")
    res = r.run(f"nsys_{ctx}_{arm}", drill.nsys_counts.profile_argv(rep, p12.session_cmd()), {**drill.fit_env(), **ARMS[arm]},
                stdin="G 2 " + " ".join(str(i) for i in ids[:PROMPTS[ctx]]) + "\n", timeout=BUDGET_MIN["drill"] * 60)
    if res["rc"] != 0:
        raise RuntimeError(f"nsys profile {ctx} {arm}: exit {res['rc']}")
    tune = p12.gemv_tune_calc(res["stderr"])
    if tune["timed_shapes"] or tune["timed_band8_shapes"]:
        raise RuntimeError(f"nsys profile {ctx} {arm}: the load tuned {tune['timed_shapes']} GEMV shapes after the "
                           "cache-writing load (the cache did not hold)")
    got = r.run(f"stats_{ctx}_{arm}", ["nice", "-n", "19", *drill.nsys_counts.stats_argv(rep + ".nsys-rep", "cuda_gpu_kern_sum")],
                {}, timeout=900)
    if got["rc"] != 0:
        raise RuntimeError(f"nsys stats {ctx} {arm}: exit {got['rc']}")
    k = drill.kernel_times(got["stdout"])
    lines = drill.session_out(res["stdout"])
    return {"groups_s": {g: round(v / 1e9, 3) for g, v in drill.by_group(k).items()},
            "kernels_s": {n: round(v["ns"] / 1e9, 3) for n, v in sorted(k.items(), key=lambda kv: -kv[1]["ns"])[:15]},
            "ttft_traced_s": lines[0]["t"][0] if lines else None}


def drill_compare(on: Dict[str, Any], off: Dict[str, Any], sav: Dict[str, float]) -> Dict[str, Any]:
    """OFF - ON by group against the levers' predicted savings (PA2 in attention; dnchunk is on in both arms)."""
    d = {g: round(off["groups_s"].get(g, 0.0) - on["groups_s"].get(g, 0.0), 3) for g in set(on["groups_s"]) | set(off["groups_s"])}
    return {"off_minus_on_s": d, "attention": p12.miss(sav["pa2"], d.get("attention", 0.0)),
            "label": "measured (nsys kernel sums) vs the PA2 saving [estimate]"}


# ---- main -----------------------------------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="N35 KAT levers: the quality gate and the timed A/B (see the module docstring)")
    ap.add_argument("--scratch", type=Path, help="traces, Level B files and raw outputs (outside the repository)")
    ap.add_argument("--oracle", type=Path, default=ORACLE_DIR, help="the directory of G544's oracle files")
    ap.add_argument("--dry-run", action="store_true", help="no GPU and no process: commands built, parsers fed fake outputs")
    ap.add_argument("--predict", action="store_true", help="print the predictions [estimate] and exit (no GPU)")
    ap.add_argument("--as1-check", action="store_true",
                    help="only the AS1-alone ABBA at 4,096 after the main queue (writes q35_levers_as1.json)")
    ap.add_argument("--fake-nll-shift", type=float, default=0.0, help="dry run: shift the fake gate record's delta-NLL")
    a = ap.parse_args(argv)
    p12rec = json.loads(P12_RECORD.read_text())
    pred = predictions(p12rec)
    if a.predict:
        print(json.dumps(pred, indent=1))
        return 0
    if a.scratch is None:
        ap.error("--scratch is required")
    a.scratch.mkdir(parents=True, exist_ok=True)
    results = a.scratch / "dry_results" if a.dry_run else RESULTS
    results.mkdir(parents=True, exist_ok=True)  # the queue creates its own directory and writes its own log
    logp = results / "queue.log"

    def scrub(o: Any) -> Any:
        return _scrub_oracle(p12.scrub(o, a.scratch), a.oracle)

    def log(msg: str) -> None:
        with open(logp, "a") as f:
            f.write(f"{time.strftime('%F %T')} load {os.getloadavg()[0]:.2f} {scrub(msg)}\n")

    r: Any = LeversFake(a.scratch, log, a.fake_nll_shift) if a.dry_run else p12.Runner(a.scratch, log)
    host: Host = FakeHost(log) if a.dry_run else Host(log)
    g544 = json.loads(G544_RECORD.read_text())
    out: Dict[str, Any] = {
        "what": "N35 KAT levers AS1 (G613), PA2 (G614 a), dnchunk (G614 b) on the real file: Level B gate and an "
                "interleaved TTFT / decode A/B, predicted vs measured",
        "dry_run": a.dry_run, "date": time.strftime("%F"), "prompts": PROMPTS, "arms": ARMS, "order": ORDER,
        "no_switch": NO_SWITCH, "budget_min": BUDGET_MIN, "kernel_inputs": KERNEL, "predictions": pred,
        "labels": {"estimate": "the predictions (P12 measured less the levers' measured kernel savings) and the budget",
                   "measured": "this run", "calc": "none in this record"},
        "steps": [], "commands": r.commands}
    log(f"== N35 levers queue {'DRY RUN (no process started) ' if a.dry_run else ''}budget {sum(BUDGET_MIN.values())} min "
        "[estimate] plus the quiet-host wait")
    log(f"   predictions [estimate]: {json.dumps({k: pred[k] for k in ('off', 'on')})}")

    def finish(verdict: str, rc: int) -> int:
        out["steps"].append({"step": "verdict", "loadavg": round(os.getloadavg()[0], 2)})
        out["misses"] = p12.find_misses({k: out[k] for k in ("gate", "timed", "drill", "as1_check") if k in out})
        out["verdict"] = verdict
        text = json.dumps(scrub(out), indent=1) + "\n"
        p12.assert_clean(text)
        (results / ("q35_levers_as1.json" if a.as1_check else "q35_levers.json")).write_text(text)
        log(f"== verdict {verdict}; misses {out['misses']}")
        return rc

    if a.dry_run:
        probe: Dict[str, Any] = {"lock_held": True, "binary": (True, "dry run"), "nsys": "nsys", "model_bytes": 1, "ram_gib": 25.0,
                                 "disk_gb": round(shutil.disk_usage(a.scratch).free / 1e9, 1), "gpu_pids": [],
                                 "prompt_ids": p12.MAX_LEN}
    else:
        probe = p12.gather_probe(a.scratch)
    bad = p12.preflight(probe)
    bad += [f"the oracle's {f} is not in {a.oracle} (G544's oracle step)" for f in ORACLE_FILES if not (a.oracle / f).exists()]
    if not LEVELB.exists() or not G544_RECORD.exists():
        bad.append("the Level B script or G544's record is missing")
    out["steps"].append({"step": "preflight", "loadavg": round(os.getloadavg()[0], 2), "probe": probe})
    log(f"-- preflight {probe}")
    lb = a.scratch / "levelb"
    if not bad:
        try:
            lb = levelb_dir(a.scratch, a.oracle)
        except ValueError as e:  # Codex round 2: a reused scratch linked to another oracle
            bad.append(f"oracle link mismatch: {e}")
    if bad:
        out["refused"] = bad
        for b in bad:
            log(f"   REFUSED: {b}")
        return finish("refused", 2)
    out["stamp"] = r.stamp()
    log(f"   stamp {out['stamp']}")
    ids = p12.prompt_ids()
    runs = g544_runs(g544)
    visits: List[Dict[str, Any]] = []

    def warm() -> Dict[str, Any]:
        ram = host.wait_ram()
        res = r.run("gemv_cache", ["nice", "-n", "19", *p12.session_cmd()], {}, stdin="", timeout=BUDGET_MIN["warm"] * 180)
        if res["rc"] != 0:
            raise RuntimeError(f"the cache-writing load: exit {res['rc']}")
        return {"ram_before": ram, "gemv_tune": p12.gemv_tune_calc(res["stderr"]), "seconds": res["seconds"]}

    def levelb_native() -> Dict[str, Any]:
        ram = host.wait_ram()
        res = r.run("levelb_native", levelb_cmd("native", lb, runs), {}, timeout=BUDGET_MIN["levelb_native"] * 180)
        if res["rc"] != 0:
            raise RuntimeError(f"Level B native: exit {res['rc']}: {res['stderr'][-400:]}")
        return {"ram_before": ram, "runs": runs, "tag": TAG, "seconds": res["seconds"]}

    def levelb_score() -> Dict[str, Any]:
        res = r.run("levelb_score", levelb_cmd("score", lb, runs), {}, timeout=BUDGET_MIN["levelb_score"] * 180)
        if res["rc"] != 0:
            raise RuntimeError(f"Level B score: exit {res['rc']}: {res['stderr'][-400:]}")
        score = json.loads((lb / f"levelb_score_{TAG}.json").read_text())
        out["gate"] = gate(score, g544)
        (results / f"levelb_score_{TAG}.json").write_text(json.dumps(scrub(score), indent=1) + "\n")
        return {"seconds": res["seconds"], "passes": out["gate"]["passes"]}

    def timed() -> Dict[str, Any]:
        q = host.wait_quiet()
        out["quiet_before_timed"] = q
        log(f"   quiet {q}")
        for n, arm in enumerate(ORDER):
            visits.append(visit(r, host, arm, n, ids))
            v = visits[-1]
            log(f"   {arm}: " + ", ".join(f"{c} ttft {v['rows'][c]['ttft_s']:.2f} s tok/s {v['rows'][c]['tok_s']:.2f}"
                                          for c in PROMPTS) + f"; others' CPU {v['cpu']}")
        out["timed"] = ab_summary(visits, pred, p12rec)
        out["visits"] = [{**v, "rows": {c: {k: x for k, x in s.items() if k != "tok"} for c, s in v["rows"].items()}}
                         for v in visits]
        return {"quiet": q["quiet"], "visits": len(visits)}

    def drill_step() -> Dict[str, Any]:
        missed = [c for c in PROMPTS if any(out["timed"][c][a][m]["miss"] for a in ARMS for m in ("ttft_s",))]
        if not missed:
            return {"skipped": "no TTFT miss over 15%"}
        got: Dict[str, Any] = {}
        for ctx in missed[-1:]:  # the longer context first holds the larger signal; one context bounds the budget
            arms = {}
            for arm in ("on", "off"):
                host.wait_ram()
                arms[arm] = drill_one(r, arm, ctx, ids)
            got[ctx] = {**arms, "compare": drill_compare(arms["on"], arms["off"], pred["savings_s"][ctx])}
        out["drill"] = got
        return {"contexts": list(got)}

    def as1_check() -> Dict[str, Any]:
        q = host.wait_quiet()
        out["quiet_before_timed"] = q
        log(f"   quiet {q}")
        for n, arm in enumerate(AS1_ORDER):
            visits.append(visit(r, host, arm, n, ids, AS1_ARMS, ("4096",)))
            v = visits[-1]["rows"]["4096"]
            log(f"   {arm}: 4096 ttft {v['ttft_s']:.2f} s tok/s {v['tok_s']:.2f}; others' CPU {visits[-1]['cpu']}")
        out["as1_check"] = as1_summary(visits, pred)
        out["visits"] = [{**v, "rows": {c: {k: x for k, x in s.items() if k != "tok"} for c, s in v["rows"].items()}}
                         for v in visits]
        return {"quiet": q["quiet"], "visits": len(visits)}

    steps = {"warm": warm, "levelb_native": levelb_native, "levelb_score": levelb_score, "timed": timed, "drill": drill_step, "as1_check": as1_check}
    for name in (["warm", "as1_check"] if a.as1_check else STEPS[1:-1]):
        t0, c0 = time.perf_counter(), drill.cpu_stamp()
        log(f"-- {name} (budget {BUDGET_MIN[name]} min [estimate])")
        try:
            got = steps[name]()
        except (RuntimeError, ValueError, KeyError, OSError, sqlite3.Error, subprocess.SubprocessError) as e:
            out["error"] = {"step": name, "error": f"{type(e).__name__}: {e}"}
            log(f"   FAILED {name}: {type(e).__name__}: {e}")
            out["steps"].append({"step": name, "failed": True, **drill.others_cpu(c0, drill.cpu_stamp())})
            return finish("error", 3)
        cpu = drill.others_cpu(c0, drill.cpu_stamp())
        out["steps"].append({"step": name, "seconds": round(time.perf_counter() - t0, 1), "budget_min": BUDGET_MIN[name],
                             "result": got, **cpu})
        log(f"   done {name} in {time.perf_counter() - t0:.0f} s; others' CPU {cpu['others_cpu_s']} s "
            f"({cpu['others_cores']} cores), load {cpu['loadavg']}")
        if name == "levelb_score" and not out["gate"]["passes"]:
            log(f"   GATE FAILED: upper bound {out['gate']['upper_bound']:.4f} > {GATE_NATS} nats; no timed row")
            return finish("gate_failed", 4)
    return finish("done", 0)


def _scrub_oracle(o: Any, oracle: Path) -> Any:
    if isinstance(o, dict):
        return {k: _scrub_oracle(v, oracle) for k, v in o.items()}
    if isinstance(o, list):
        return [_scrub_oracle(v, oracle) for v in o]
    return o.replace(str(oracle), "<oracle>") if isinstance(o, str) else o


if __name__ == "__main__":
    sys.exit(main())
