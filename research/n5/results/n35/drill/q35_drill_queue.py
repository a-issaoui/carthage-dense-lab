#!/usr/bin/env python3
"""N35 KAT, the drill-down of P12's two misses (N5 G604 decode at 24,576, G605 prefill), by kernel time (2026-11-18).

Budget about 20 minutes [estimate, BUDGET_MIN below; a step is killed at three times its budget, a stated bound].
Everything on kat-dev.cbin behind CARTHAGE_Q35_LAYOUT=1 at max_len 24,576 with the fitted expert cache, as P12's timed
rows, on P12's real prompt ids (../route/routes10.npz) cut to P12's lengths (4,031 and 24,447 rows):

  preflight     P12's refusals (the lock, the binary's source stamp, nsys, the file, RAM, scratch disk, GPU idle)
  warm          one untraced load writes the GEMV choice cache, so no traced load tunes (a traced load that tunes
                is refused by name, G589)
  trace_4096    `nsys profile --trace=cuda` of `session` with `G 9` and then `G 33` of the 4,031-row prompt
  trace_24576   the same at 24,447 rows
  analysis      per kernel: a decoded token = (G 33 - G 9) / 24, the prompt pass = G 9 - 8 tokens (P11's method, from
                `nsys stats` cuda_gpu_kern_sum totals; the load launches nothing on a warm cache, P12); busy and idle
                time from the trace's kernel and copy intervals (sqlite), windowed at each token's argmax; the
                per-token split `session` prints (CARTHAGE_MOE_PROF lines, P12's parser); against the cost model
                (tools/carthage_cost/moe.py) term by term
  verdict       results/q35_drill.json: predicted [calc] against measured, scrubbed as P12's record

Every step logs the load average and the CPU seconds of processes outside this queue's process tree (/proc, N5 G606),
so a disturbed step shows as such. The queue reuses P12's queue by import (its Runner, preflight, scrub, parsers).

    python3 tools/measuring_lock.py run -- python3 -P research/n5/results/n35/drill/q35_drill_queue.py --scratch <scratch>
    python3 -P research/n5/results/n35/drill/q35_drill_queue.py --dry-run --scratch <scratch>   (no GPU, no process)
    python3 -P research/n5/results/n35/drill/q35_drill_queue.py --predict                       (the predictions only)
"""
import argparse
import bisect
import csv
import importlib.util
import json
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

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
nsys_counts = p12.nsys_counts
P12_RECORD = HERE.parent / "p12" / "results" / "q35_p12.json"
PREFILL_RECORD = HERE.parent / "prefill_model" / "q35_prefill_prediction_p1.json"  # G605's 15.5 / 105.0 s [calc]

PROMPTS = {"4096": 4031, "24576": 24447}  # P12's prompt rows at its two contexts
SHORT, LONG = 9, 33                        # P11's difference: (G 33 - G 9) / 24
TOKENS = LONG - SHORT
CHUNK = 512                                # session's prefill chunk (P12's command)
REPORTS = ("cuda_api_sum", "cuda_gpu_kern_sum", "cuda_gpu_mem_time_sum")
MARKER = "argmax_final_kernel"             # one per decoded token (the prompt pass's token is the host's argmax)
STEPS = ["preflight", "warm", "trace_4096", "trace_24576", "analysis", "verdict"]
BUDGET_MIN = {"preflight": 1, "warm": 1, "trace_4096": 3, "trace_24576": 11, "analysis": 3, "verdict": 1}  # [estimate]
GROUPS = (("host_wait", r"^wait_flag"), ("attention", r"attention|^rope_kv|^attn_gate"), ("dn_step", r"^dn_step|^dn_chunk"),
          ("deltanet_other", r"^dn_"), ("linears", r"qgemv|qgemm|gemm|qlinear|dp4a"),
          ("moe", r"^moe_|^ne1_|cpu_to_gpu|expert|gather|scatter|^silu|^gate_sigmoid|^f32_to_f16"))


# ---- names and the nsys CSV reports (pure) -------------------------------------------------------------------------
def kernel_name(raw: str) -> str:
    """A kernel's demangled name without `void`, namespaces and its argument list; template arguments kept (the
    decode attention's <8, 2> and <8, 1> are different paths), their casts dropped: `qgemv2_kernel<4, 1, 2, 0>`."""
    n = raw.replace("(anonymous namespace)::", "").replace("<unnamed>::", "").strip()
    n = n[5:] if n.startswith("void ") else n
    depth, cut = 0, len(n)
    for i, ch in enumerate(n):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0:
            cut = i
            break
    n = re.sub(r"\((?:unsigned |signed )?(?:int|bool|long|char|short)\)", "", n[:cut]).strip()
    i = n.find("<")
    return n.split("::")[-1] if i < 0 else n[:i].split("::")[-1] + n[i:]


def group_of(name: str) -> str:
    for g, rx in GROUPS:
        if re.search(rx, name):
            return g
    return "other"


def _rows(text: str) -> List[Dict[str, str]]:
    lines = text.splitlines()
    i = next((j for j, ln in enumerate(lines) if ln.startswith("Time (%)")), None)  # nsys prints progress lines first
    if i is None:
        raise ValueError("no CSV header ('Time (%)...') in the nsys stats output")
    return list(csv.DictReader(lines[i:]))


def kernel_times(text: str) -> Dict[str, Dict[str, int]]:
    """{kernel name: {"ns": total time, "n": instances}} of `nsys stats --report cuda_gpu_kern_sum --format csv`."""
    out: Dict[str, Dict[str, int]] = {}
    for r in _rows(text):
        k = out.setdefault(kernel_name(r["Name"]), {"ns": 0, "n": 0})
        k["ns"] += int(float(r["Total Time (ns)"]))
        k["n"] += int(r["Instances"])
    return out


def mem_times(text: str) -> Dict[str, int]:
    """Copy and memset time of `nsys stats --report cuda_gpu_mem_time_sum --format csv` (an empty report: zeros)."""
    out = {"h2d_ns": 0, "h2d_n": 0, "d2h_ns": 0, "d2h_n": 0, "memset_ns": 0, "other_ns": 0}
    for r in _rows(text) if "Time (%)" in text else []:
        op, ns, n = r["Operation"], int(float(r["Total Time (ns)"])), int(r["Count"])
        key = "h2d" if "Host-to-Device" in op else "d2h" if "Device-to-Host" in op else "memset" if "memset" in op else "other"
        out[f"{key}_ns"] += ns
        if key in ("h2d", "d2h"):
            out[f"{key}_n"] += n
    return out


# ---- the difference arithmetic (pure) ------------------------------------------------------------------------------
def diff_per(short: Dict[str, Dict[str, float]], long: Dict[str, Dict[str, float]], n: int) -> Dict[str, Dict[str, float]]:
    """Per kernel (long - short) / n: the work the n tokens between the two runs added (the load and the prompt pass
    cancel). A kernel only one run has counts as 0 in the other."""
    if n < 1:
        raise ValueError("diff_per: n >= 1")
    z = {"ns": 0, "n": 0}
    return {k: {f: (long.get(k, z)[f] - short.get(k, z)[f]) / n for f in ("ns", "n")} for k in sorted(set(short) | set(long))}


def prefill_of(short: Dict[str, Dict[str, float]], token: Dict[str, Dict[str, float]], decoded: int) -> Dict[str, Dict[str, float]]:
    """The prompt pass per kernel: the shorter run less its `decoded` tokens (G 9: the pass's own token, 8 decoded)."""
    z = {"ns": 0, "n": 0}
    return {k: {f: short.get(k, z)[f] - decoded * token.get(k, z)[f] for f in ("ns", "n")} for k in sorted(set(short) | set(token))}


def by_group(table: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in table.items():
        out[group_of(k)] = out.get(group_of(k), 0.0) + v["ns"]
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def top_added(a: Dict[str, Dict[str, float]], b: Dict[str, Dict[str, float]], n: int = 12, scale: float = 1e-6) -> List[Dict[str, Any]]:
    """The kernels by time b adds over a (ms with the default scale), largest first."""
    z = {"ns": 0.0, "n": 0.0}
    rows = [{"kernel": k, "group": group_of(k), "a": round(a.get(k, z)["ns"] * scale, 4), "b": round(b.get(k, z)["ns"] * scale, 4),
             "added": round((b.get(k, z)["ns"] - a.get(k, z)["ns"]) * scale, 4), "n_a": a.get(k, z)["n"], "n_b": b.get(k, z)["n"]}
            for k in set(a) | set(b)]
    return sorted(rows, key=lambda r: -abs(r["added"]))[:n]


# ---- the trace's intervals (sqlite) --------------------------------------------------------------------------------
class Cover:
    """The time a set of intervals (the H2D copies) covers inside [a, b]: merged, then bisected."""

    def __init__(self, ivs: Iterable[Tuple[int, int]]) -> None:
        merged: List[List[int]] = []
        for s, e in sorted(ivs):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            elif e > s:
                merged.append([s, e])
        self.s = [m[0] for m in merged]
        self.e = [m[1] for m in merged]
        self.pre = [0]
        for s, e in merged:
            self.pre.append(self.pre[-1] + e - s)

    def covered(self, a: int, b: int) -> int:
        if b <= a:
            return 0
        i, j = bisect.bisect_right(self.e, a), bisect.bisect_left(self.s, b)
        if i >= j:
            return 0
        return self.pre[j] - self.pre[i] - max(0, a - self.s[i]) - max(0, self.e[j - 1] - b)


def windows(kernels: Iterable[Tuple[int, int, str]], copies: Iterable[Tuple[int, int]], marker: str = MARKER,
            keep_by_kernel: int = 1) -> Dict[str, Any]:
    """Cut a trace's kernels (sorted by start) into windows ending at each `marker` kernel's end. The prompt pass's
    token is taken on the host (session's argmax_host of the logits), so window 0 runs from the first kernel (the load
    launches none on a warm cache) through the prompt pass and decoded token 1; window i is decoded token i + 1: a
    `G n` run has n - 1 windows. Per window: span (GPU clock), kern (sum of kernel times), busy (their union),
    idle = span - busy, copy (H2D copy time inside it), idle_copy (idle time an H2D copy covers: the expert stream)
    and host_wait (wait_flag: the GPU spinning for the CPU experts). The first keep_by_kernel windows also keep time
    per kernel."""
    cov = Cover(copies)
    out: List[Dict[str, Any]] = []
    w: Optional[Dict[str, Any]] = None
    cur_end = 0
    tail = 0
    for s, e, name in kernels:
        if w is None:
            w = {"start": s, "kern": 0, "busy": 0, "idle_copy": 0, "host_wait": 0, "n": 0, "by_kernel": {}}
            cur_end = s
        if s > cur_end:
            w["idle_copy"] += cov.covered(cur_end, s)
        w["busy"] += max(0, e - max(s, cur_end))
        cur_end = max(cur_end, e)
        w["kern"] += e - s
        w["n"] += 1
        if name.startswith("wait_flag"):
            w["host_wait"] += e - s
        if len(out) < keep_by_kernel:
            k = w["by_kernel"].setdefault(name, {"ns": 0, "n": 0})
            k["ns"] += e - s
            k["n"] += 1
        if name.startswith(marker):
            w["span"] = cur_end - w["start"]
            w["idle"] = w["span"] - w["busy"]
            w["copy"] = cov.covered(w["start"], cur_end)
            if len(out) >= keep_by_kernel:
                del w["by_kernel"]
            out.append(w)
            w = {"start": cur_end, "kern": 0, "busy": 0, "idle_copy": 0, "host_wait": 0, "n": 0, "by_kernel": {}}
    if w is not None and w["n"]:
        tail = w["n"]
    return {"windows": out, "tail_kernels": tail}


def read_trace(db: Path, keep_by_kernel: int = 1) -> Dict[str, Any]:
    """windows() of an exported trace: kernels by start time, the H2D copies."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        names = {i: kernel_name(v) for i, v in con.execute(
            "SELECT id, value FROM StringIds WHERE id IN (SELECT DISTINCT demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL)")}
        try:
            copies = con.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = 1").fetchall()
        except sqlite3.OperationalError:  # a trace without copies has no table
            copies = []
        cur = con.execute("SELECT start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")
        return windows(((s, e, names[i]) for s, e, i in cur), copies, keep_by_kernel=keep_by_kernel)
    finally:
        con.close()


def window_sums(w: List[Dict[str, Any]], first: int, last: int) -> Dict[str, float]:
    keys = ("span", "kern", "busy", "idle", "copy", "idle_copy", "host_wait", "n")
    return {k: float(sum(x[k] for x in w[first:last])) for k in keys}


# ---- the CPU time of other processes (/proc, N5 G606) --------------------------------------------------------------
TICK = os.sysconf("SC_CLK_TCK")


def _stat(pid: str) -> Optional[Tuple[int, int, int]]:
    """(ppid, own ticks, reaped children's ticks) of one process, None if it is gone."""
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return int(f[1]), int(f[11]) + int(f[12]), int(f[13]) + int(f[14])


def cpu_stamp(root: Optional[int] = None) -> Dict[str, float]:
    """The machine's busy CPU ticks (/proc/stat) and those of `root`'s process tree (itself, its live descendants and
    the children each reaped). others = busy - tree between two stamps: processes outside the tree, short-lived ones
    included (their ticks are in busy)."""
    root = os.getpid() if root is None else root
    v = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    busy = sum(v[:8]) - v[3] - v[4]  # user nice system idle iowait irq softirq steal: all but idle and iowait
    procs = {p: _stat(p) for p in os.listdir("/proc") if p.isdigit()}
    kids: Dict[int, List[int]] = {}
    for p, st in procs.items():
        if st:
            kids.setdefault(st[0], []).append(int(p))
    tree, todo = 0, [root]
    while todo:
        p = todo.pop()
        st = procs.get(str(p))
        if st:
            tree += st[1] + st[2]
        todo += kids.get(p, [])
    return {"t": time.monotonic(), "busy": busy, "tree": tree, "load": round(os.getloadavg()[0], 2)}


def others_cpu(a: Dict[str, float], b: Dict[str, float]) -> Dict[str, Any]:
    """CPU seconds of processes outside the tree between two stamps, and the mean cores they kept busy."""
    s = max(0.0, ((b["busy"] - a["busy"]) - (b["tree"] - a["tree"])) / TICK)
    dt = max(1e-9, b["t"] - a["t"])
    return {"others_cpu_s": round(s, 2), "others_cores": round(s / dt, 2), "wall_s": round(dt, 1),
            "loadavg": [a["load"], b["load"]]}


# ---- the model's terms [calc] --------------------------------------------------------------------------------------
def _moe() -> Any:
    return p12._tool("tools.carthage_cost.moe")


def model_shape() -> Dict[str, Any]:
    moe = _moe()
    return moe.shape(moe.header(str(p12.MODEL)))  # the header only


def predictions(s: Dict[str, Any], blocks: int) -> Dict[str, Any]:
    """What the cost model says of the two misses, term by term [calc]: the decoded token's KV read at both contexts
    (G570 a), and each prompt pass's TTFT with the attention scores / values and the DeltaNet step apart (their MACs at
    gpu_macs: the model's only charge for them; dn_step's serial walk is not a term, ESTIMATES dn_step_serial)."""
    moe = _moe()
    tbl = _load("q35_prefill_prediction_p1", PREFILL_RECORD.with_suffix(".py")).TOUCHED
    t = moe.touched_rows(s, tbl)
    vram, macs = moe.rate("vram_gbs") * 1e9, moe.rate("gpu_macs")
    out: Dict[str, Any] = {"rates": {k: list(v) for k, v in moe.RATES.items()}, "resident_blocks": blocks, "decode": {}, "prefill": {}}
    for ctx, n in PROMPTS.items():
        pos = n + (SHORT + LONG) // 2 - 1  # the mean position of the 24 differenced tokens
        kv = moe.mixers(s, 1, pos)["attention"]["resident"] - s["type_weights"]["attention"]
        out["decode"][ctx] = {"mean_pos": pos, "kv_bytes": kv, "kv_read_ms": round(kv / vram * 1e3, 3)}
        att = dn = 0.0
        for rows, p in moe.pieces(n, CHUNK):
            m = moe.mixers(s, rows, p)
            att += m["attention"]["macs"] - rows * s["lin_macs"]["attention"]
            dn += m["deltanet"]["macs"] - rows * s["lin_macs"]["deltanet"]
        pf = moe.prefill(s, n, CHUNK, share=moe.SHARE, resident=blocks, touched=t)
        out["prefill"][ctx] = {
            "rows": n, "ttft_s": round(moe.ttft(s, n, CHUNK, share=moe.SHARE, resident=blocks, touched=t), 2),
            "attention_core_macs": att, "attention_core_s": round(att / macs, 3),
            "dn_step_macs": dn, "dn_step_s": round(dn / macs, 3),
            "stream_s": round(pf["stream"] / (moe.rate("pcie_gbs") * 1e9), 2),
            "launches": pf["launches"], "launch_s": round(pf["launches"] * moe.rate("launch_us") * 1e-6, 2),
            "syncs": pf["syncs"], "groups": len(pf["groups"]), "dn_layers": s["dn_layers"]}
    a, b = out["decode"]["4096"], out["decode"]["24576"]
    out["decode"]["added_kv_read_ms"] = round(b["kv_read_ms"] - a["kv_read_ms"], 3)
    try:
        g605 = json.loads(PREFILL_RECORD.read_text())["arms"]["512"]["prompts"]
        out["g605_record_ttft_s"] = {k: g605[k]["ttft_s"] for k in ("4096", "24576")}
    except (OSError, KeyError, ValueError):
        out["g605_record_ttft_s"] = None
    return out


# ---- the runs -------------------------------------------------------------------------------------------------------
def fit_env() -> Dict[str, str]:
    """P12's timed rows' cache. Not CARTHAGE_MOE_PROF: it adds an event wait per batched MoE layer (engine_moe.cu
    moe_block_batch), and `session` prints its per-token split without it (G572)."""
    return {"CARTHAGE_EXPERT_GPU_MB": "auto", "CARTHAGE_TEST_EXPERT_FIT_MIB": str(p12.predictions()["fit_room_mib"])}


def session_out(stdout: str) -> List[Dict[str, Any]]:
    """The session's JSON lines with token times (nsys prints its own lines around them)."""
    out = []
    for ln in stdout.splitlines():
        if ln.startswith("{"):
            o = json.loads(ln)
            if "t" in o:
                out.append(o)
    return out


def trace_one(r: Any, tag: str, ids: Sequence[int], n: int) -> Dict[str, Any]:
    """One traced load with one `G n` command; returns what the stats and the session printed."""
    rep = str(r.scratch / f"nsys_{tag}")
    before = cpu_stamp()
    res = r.run(f"nsys_{tag}", nsys_counts.profile_argv(rep, p12.session_cmd()), fit_env(),
                stdin=f"G {n} " + " ".join(str(i) for i in ids) + "\n", timeout=BUDGET_MIN["trace_24576"] * 60)
    stamp = others_cpu(before, cpu_stamp())
    if res["rc"] != 0:
        raise RuntimeError(f"nsys profile {tag}: exit {res['rc']}")
    tune = p12.gemv_tune_calc(res["stderr"])
    if tune["timed_shapes"] or tune["timed_band8_shapes"]:
        raise RuntimeError(f"nsys profile {tag}: the load tuned {tune['timed_shapes']} GEMV shapes after the "
                           "cache-writing load (the cache did not hold): its launches would not cancel")
    lines = session_out(res["stdout"])
    split = p12.moe_profs(res["stderr"])
    if len(lines) != 1 or len(lines[0]["t"]) != n or len(split) != 1:
        raise RuntimeError(f"nsys profile {tag}: {len(lines)} session rows, {len(split)} split lines")
    csvs = {}
    for j, name in enumerate(REPORTS):  # one export (the first report), then the sqlite it wrote
        src = rep + ".nsys-rep" if j == 0 else rep + ".sqlite"
        argv = nsys_counts.stats_argv(src, name) if j == 0 else ["nsys", "stats", "--report", name, "--format", "csv", src]
        got = r.run(f"stats_{tag}_{name}", ["nice", "-n", "19", *argv], {}, timeout=900)
        if got["rc"] != 0:
            raise RuntimeError(f"nsys stats {name} of {tag}: exit {got['rc']}")
        csvs[name] = got["stdout"]
    return {"counts": nsys_counts.counts(csvs["cuda_api_sum"], csvs["cuda_gpu_kern_sum"]),
            "kernels": kernel_times(csvs["cuda_gpu_kern_sum"]), "mem": mem_times(csvs["cuda_gpu_mem_time_sum"]),
            "trace": read_trace(Path(rep + ".sqlite")), "t": lines[0]["t"], "split": split[0],
            "at_load": p12.ne1_load(res["stderr"]), "seconds": res["seconds"], "cpu": stamp}


def step_trace(r: Any, ctx: str, ids: Sequence[int]) -> Dict[str, Any]:
    n = PROMPTS[ctx]
    settled = r.settle(wait_s=120)
    got = {"settled_before": settled}
    for k in (SHORT, LONG):
        got[str(k)] = trace_one(r, f"{ctx}_G{k}", ids[:n], k)
    return got


def analyse(tr: Dict[str, Any], pred: Dict[str, Any]) -> Dict[str, Any]:
    """The tables, from the two traced runs per context."""
    dec: Dict[str, Any] = {}
    pre: Dict[str, Any] = {}
    tok: Dict[str, Dict[str, Dict[str, float]]] = {}
    for ctx, n in PROMPTS.items():
        a, b = tr[ctx][str(SHORT)], tr[ctx][str(LONG)]
        tok[ctx] = diff_per(a["kernels"], b["kernels"], TOKENS)
        wa, wb = a["trace"]["windows"], b["trace"]["windows"]
        if len(wa) != SHORT - 1 or len(wb) != LONG - 1 or a["trace"]["tail_kernels"] or b["trace"]["tail_kernels"]:
            raise ValueError(f"{ctx}: {len(wa)} and {len(wb)} argmax windows, expected {SHORT - 1} and {LONG - 1}, "
                             "and no kernel after the last")
        w_tok = {k: (window_sums(wb, 0, LONG)[k] - window_sums(wa, 0, SHORT)[k]) / TOKENS for k in window_sums(wb, 0, 1)}
        # the prompt pass by window: window 0 less its one decoded token (each run, then their mean)
        w0 = {k: statistics.mean(window_sums(w, 0, 1)[k] for w in (wa, wb)) - w_tok[k] for k in w_tok}
        wall_ms = (b["t"][LONG - 1] - b["t"][SHORT - 1]) / TOKENS * 1e3  # host clock, the same 24 tokens' place
        sp = {k: (LONG - 1) * b["split"][k] - (SHORT - 1) * a["split"][k] for k in ("token_ms", "gpu_before_sync_ms", "cpu_experts_ms")}
        g = by_group(tok[ctx])
        dec[ctx] = {
            "per_token_ms": {
                "wall_host": round(wall_ms, 3), "gpu_span": round(w_tok["span"] / 1e6, 3),
                "kernel_sum": round(sum(v["ns"] for v in tok[ctx].values()) / 1e6, 3),
                "kernel_sum_without_host_wait": round((sum(v["ns"] for v in tok[ctx].values()) - g.get("host_wait", 0)) / 1e6, 3),
                "host_wait_wait_flag": round(g.get("host_wait", 0) / 1e6, 3), "gpu_idle": round(w_tok["idle"] / 1e6, 3),
                "split_by_difference": {k: round(v / TOKENS, 3) for k, v in sp.items()},
                "label": "measured under nsys --trace=cuda (24 tokens by difference of runs)"},
            "groups_ms": {k: round(v / 1e6, 3) for k, v in g.items()},
            "kernels_ms": {k: round(v["ns"] / 1e6, 4) for k, v in sorted(tok[ctx].items(), key=lambda kv: -kv[1]["ns"])[:25]},
            "launches_per_token": sum(v["n"] for v in tok[ctx].values())}
        pk = prefill_of(a["kernels"], tok[ctx], SHORT - 1)
        direct = {k: statistics.mean(w[0]["by_kernel"].get(k, {"ns": 0})["ns"] for w in (wa, wb)) - tok[ctx].get(k, {"ns": 0})["ns"]
                  for k in pk}
        ttft = statistics.mean([a["t"][0], b["t"][0]])
        busy = w0["busy"] / 1e9
        gp = by_group(pk)
        kern = sum(v["ns"] for v in pk.values()) / 1e9
        m = pred["prefill"][ctx]
        att, dn = gp.get("attention", 0) / 1e9, gp.get("dn_step", 0) / 1e9
        pre[ctx] = {
            "rows": n, "ttft_s": {"traced": round(ttft, 2), "p12_untraced": _p12_ttft(ctx),
                                  **{k: v for k, v in p12.miss(m["ttft_s"], round(ttft, 2)).items() if k != "measured"},
                                  "label": "calc (moe.ttft) vs measured (this trace)"},
            "kernel_s": round(kern, 2), "busy_s": round(busy, 2),
            "gpu_span_s": round(w0["span"] / 1e9, 2), "idle_s": round(ttft - busy, 2),
            "idle_under_h2d_copy_s": round(w0["idle_copy"] / 1e9, 2),
            "idle_host_s": round(ttft - busy - w0["idle_copy"] / 1e9, 2),
            "h2d_copy_s": round(w0["copy"] / 1e9, 2),
            "label": "measured: kernel totals by difference (cuda_gpu_kern_sum); busy, idle and copies from the "
                     "trace's intervals, window 0 less one decoded token; TTFT on the host clock (session's t[0])",
            "cpu_experts_s": {"measured": 0.0, "label": "calc: every piece has >= 48 rows (moe_batch_min_), so "
                              "moe_block_batch runs the experts on the GPU from the PCIe ring; no CPU expert call, "
                              "and `session` prints no prefill split (its CARTHAGE_MOE_PROF line covers decode only)"},
            "groups_s": {k: round(v / 1e9, 3) for k, v in gp.items()},
            "kernels_s": {k: round(v["ns"] / 1e9, 3) for k, v in sorted(pk.items(), key=lambda kv: -kv[1]["ns"])[:25]},
            "window_check_max_dev_s": round(max(abs(direct[k] - pk[k]["ns"]) for k in pk) / 1e9, 3),
            "launches": int(sum(v["n"] for v in pk.values())),
            "model": m,
            "vs_model": {"attention_core": p12.miss(m["attention_core_s"], round(att, 3)),
                         "dn_step": p12.miss(m["dn_step_s"], round(dn, 3)),
                         "attention_effective_macs_per_s": att and m["attention_core_macs"] / att,
                         "dn_step_us_per_row_layer": dn / n / m["dn_layers"] * 1e6,
                         "host_idle_us_per_launch": (ttft - busy) / max(1, sum(v["n"] for v in pk.values())) * 1e6}}
    d = {"4096": dec["4096"], "24576": dec["24576"],
         "added_ms": top_added(tok["4096"], tok["24576"], 14),
         "added_groups_ms": {k: round((by_group(tok["24576"]).get(k, 0) - by_group(tok["4096"]).get(k, 0)) / 1e6, 3)
                             for k in set(by_group(tok["4096"])) | set(by_group(tok["24576"]))},
         "kv_read_model": pred["decode"]}
    att = {c: by_group(tok[c]).get("attention", 0) / 1e6 for c in PROMPTS}
    kv = {c: pred["decode"][c]["kv_bytes"] for c in PROMPTS}
    d["attention_vs_kv_model"] = {
        "added_ms": p12.miss(pred["decode"]["added_kv_read_ms"], round(att["24576"] - att["4096"], 3)),
        "effective_gbs": {c: round(kv[c] / (att[c] * 1e-3) / 1e9, 1) if att[c] else None for c in PROMPTS},
        "label": "calc (the KV bytes at 85% of the read ceiling, G570 a) vs measured (all attention-group kernels)"}
    # the structure test: the per-row and per-MAC rates fitted at 4,031 rows, used at 24,447 [calc from measured]
    s4, s24 = pre["4096"], pre["24576"]
    m4, m24 = s4["model"], s24["model"]
    att4 = s4["groups_s"].get("attention", 0.0)
    dn4 = s4["groups_s"].get("dn_step", 0.0)
    rest4 = s4["ttft_s"]["traced"] - att4 - dn4
    fit = (att4 / m4["attention_core_macs"] * m24["attention_core_macs"] + dn4 * s24["rows"] / s4["rows"]
           + rest4 * s24["rows"] / s4["rows"])
    p = {"4096": s4, "24576": s24,
         "growth_per_row": {k: round((s24["groups_s"].get(k, 0) / s24["rows"]) / (s4["groups_s"].get(k, 0) / s4["rows"]), 2)
                            for k in s4["groups_s"] if s4["groups_s"].get(k, 0) > 0},
         "idle_growth_per_row": round((s24["idle_s"] / s24["rows"]) / (s4["idle_s"] / s4["rows"]), 2) if s4["idle_s"] > 0 else None,
         "fit_at_4031_predicts_24447": {**p12.miss(round(fit, 1), s24["ttft_s"]["traced"]),
                                        "label": "calc: attention at its MACs x the 4,031-row seconds per MAC, everything "
                                                 "else linear in rows from 4,031, against measured"}}
    return {"decode": d, "prefill": p}


def _p12_ttft(ctx: str) -> Optional[float]:
    try:
        return round(json.loads(P12_RECORD.read_text())["timed"][ctx]["ttft_s"]["measured"], 2)
    except (OSError, KeyError, ValueError):
        return None


# ---- the dry run ----------------------------------------------------------------------------------------------------
_RAW = {"attn_pf": "void prefill_attention_kv1_kernel<(int)8>(const __half *, const __half *, int)",
        "attn_dec": "void decode_attention_kv1_kernel<(int)8, (int)2>(const __half *, const __half *, int)",
        "dn_step": "dn_step_kernel(const float *, const float *, int)",
        "gemm": "void qgemv2_kernel<(int)4, (int)1, (int)2, (bool)0>(const int *, const float *, int)",
        "wait": "wait_flag_kernel(const volatile unsigned int *, unsigned int, unsigned int *)",
        "argmax": "argmax_final_kernel(const float *, const int *, int *)"}


class DrillFake(p12.FakeRunner):
    """No process: each traced `G n` of a prompt of R rows yields a timeline (prompt pass, then n - 1 tokens whose
    attention grows with the context), its nsys reports and its sqlite, so every parser and the analysis run on the
    shapes the real tools print."""

    def __init__(self, scratch: Path, log: Any, scale: float = 1.0) -> None:
        super().__init__(scratch, log)
        self.k_scale = scale
        self.tl: Dict[str, List[Tuple[int, int, str]]] = {}
        self.cp: Dict[str, List[Tuple[int, int]]] = {}

    def settle(self, wait_s: int = 600) -> bool:
        return True

    def _timeline(self, rows: int, n: int) -> Tuple[List[Tuple[int, int, str]], List[Tuple[int, int]], List[float]]:
        ks: List[Tuple[int, int, str]] = []
        cps: List[Tuple[int, int]] = []
        t = 10**9

        def k(name: str, ns: float, gap: int = 2000) -> None:
            nonlocal t
            ks.append((t + gap, t + gap + int(ns), _RAW[name]))
            t += gap + int(ns)
        t0 = t
        for p in range(0, rows, CHUNK):
            m = min(CHUNK, rows - p)
            cps.append((t, t + 400_000))
            k("gemm", 9000 * m * self.k_scale, 500_000)  # an idle gap the expert copy partly covers
            k("attn_pf", 0.26 * m * (p + m / 2) * self.k_scale)
            k("dn_step", 30 * 300 * m * self.k_scale)
        times = [(t - t0) / 1e9 + 0.05]
        for i in range(1, n):
            ctx = rows + i
            k("gemm", 9e6)
            for _ in range(10):
                k("attn_dec", (2000 + 0.3 * ctx) * self.k_scale)
            k("dn_step", 30 * 65000)
            k("wait", 18e6)
            k("argmax", 2000, 400_000)
            times.append(times[-1] + 0.031 + ctx * 1e-7)
        return ks, cps, times

    def run(self, tag: str, cmd: Sequence[str], extra: Dict[str, str], stdin: str = "", timeout: float = 600) -> Dict[str, Any]:
        self.note(tag, cmd, extra, timeout)
        out, err = "", ""
        if "profile" in cmd:
            f = stdin.split()
            n, rows = int(f[1]), len(f) - 2
            rep = cmd[cmd.index("--output") + 1]
            ks, cps, times = self._timeline(rows, n)
            self.tl[rep], self.cp[rep] = ks, cps
            out = "Collecting data...\n" + json.dumps({"rep": -1, "prompt": -1, "t": times, "tok": [7] * n}) + "\nGenerating '/tmp/x.qdstrm'\n"
            per = (times[-1] - times[0]) * 1e3 / (n - 1)
            cpu = 17.9 + rows * 2e-4
            err = ("carthage: GEMV W4 512 x 2048 (group 128): rule 7.00 us (cached)\n"
                   "NE1: 1348 expert blocks (2148.4 MiB) resident over 6 layers\n"
                   f"MoE decode: {per:.3f} ms/token = GPU work before each MoE layer's sync 8.000 + CPU experts {cpu:.3f} + "
                   f"the rest {per - 8 - cpu:.3f} (40 MoE sub-blocks/token)\n")
        elif "stats" in cmd:
            src = cmd[-1]
            rep = src.rsplit(".", 1)[0]
            ks, cps = self.tl[rep], self.cp[rep]
            if src.endswith(".nsys-rep"):
                self._sqlite(Path(rep + ".sqlite"), ks, cps)
            out = self._csv(cmd[cmd.index("--report") + 1], ks, cps)
        return {"rc": 0, "stdout": out, "stderr": err, "seconds": 0.0}

    @staticmethod
    def _sqlite(path: Path, ks: List[Tuple[int, int, str]], cps: List[Tuple[int, int]]) -> None:
        path.unlink(missing_ok=True)
        con = sqlite3.connect(path)
        ids = {v: i for i, v in enumerate(sorted({x[2] for x in ks}))}
        con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, demangledName INT)")
        con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, copyKind INT)")
        con.executemany("INSERT INTO StringIds VALUES (?, ?)", [(i, v) for v, i in ids.items()])
        con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?)", [(s, e, ids[n]) for s, e, n in ks])
        con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, 1)", cps)
        con.commit()
        con.close()

    @staticmethod
    def _csv(report: str, ks: List[Tuple[int, int, str]], cps: List[Tuple[int, int]]) -> str:
        head = "Processing [====100%]\nTime (%),Total Time (ns),{},Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),{}\n"
        if report == "cuda_gpu_mem_time_sum":
            tot = sum(e - s for s, e in cps)
            return head.format("Count", "Operation") + f"100.0,{tot},{len(cps)},1.0,1.0,1,1,0.0,[CUDA memcpy Host-to-Device]\n"
        agg: Dict[str, List[int]] = {}
        for s, e, n in ks:
            a = agg.setdefault(n, [0, 0])
            a[0] += e - s
            a[1] += 1
        if report == "cuda_api_sum":
            return head.format("Num Calls", "Name") + f"1.0,1000,{len(ks)},1.0,1.0,1,1,0.0,cudaLaunchKernel_v7000\n"
        return head.format("Instances", "Name") + "".join(f'1.0,{v[0]},{v[1]},1.0,1.0,1,1,0.0,"{n}"\n' for n, v in agg.items())


# ---- main -----------------------------------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="N35 drill-down of G604 / G605 by kernel time (see the module docstring)")
    ap.add_argument("--scratch", type=Path, help="traces and raw outputs (outside the repository)")
    ap.add_argument("--dry-run", action="store_true", help="no GPU and no process: commands built, parsers fed fake outputs")
    ap.add_argument("--predict", action="store_true", help="print the predictions [calc] and exit (no GPU)")
    ap.add_argument("--fake-kernel-scale", type=float, default=1.0, help="dry run: scale the fake prompt-pass kernels")
    a = ap.parse_args(argv)
    if a.predict:
        print(json.dumps(predictions(model_shape(), 1348), indent=1))  # P12's blocks at load [measured]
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

    r: Any = DrillFake(a.scratch, log, a.fake_kernel_scale) if a.dry_run else p12.Runner(a.scratch, log)
    out: Dict[str, Any] = {
        "what": "N35 drill-down of P12's misses G604 (decode at 24,576) and G605 (prefill) by kernel time, predicted vs measured",
        "dry_run": a.dry_run, "date": time.strftime("%F"), "prompts": PROMPTS, "difference": f"(G {LONG} - G {SHORT}) / {TOKENS}",
        "budget_min": BUDGET_MIN,
        "labels": {"calc": "the cost model (tools/carthage_cost/moe.py) at this load, written before the run",
                   "measured": "this run, under nsys --trace=cuda (no sampling)", "estimate": "the budget"},
        "steps": [], "commands": r.commands}
    log(f"== N35 drill queue {'DRY RUN (no process started) ' if a.dry_run else ''}budget {sum(BUDGET_MIN.values())} min [estimate]")

    def finish(verdict: str, rc: int) -> int:
        out["steps"].append({"step": "verdict", "loadavg": round(os.getloadavg()[0], 2)})
        out["misses"] = p12.find_misses({k: out[k] for k in ("analysis",) if k in out})
        out["verdict"] = verdict
        text = json.dumps(p12.scrub(out, a.scratch), indent=1) + "\n"
        p12.assert_clean(text)
        (results / "q35_drill.json").write_text(text)
        log(f"== verdict {verdict}; model misses {out['misses']}")
        return rc

    if a.dry_run:
        probe: Dict[str, Any] = {"lock_held": True, "binary": (True, "dry run"), "nsys": "nsys", "model_bytes": 1, "ram_gib": 25.0,
                                 "disk_gb": 100.0, "gpu_pids": [], "prompt_ids": p12.MAX_LEN}
    else:
        probe = p12.gather_probe(a.scratch)
    bad = p12.preflight(probe)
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
    traces: Dict[str, Any] = {}

    def warm() -> Dict[str, Any]:
        res = r.run("gemv_cache", ["nice", "-n", "19", *p12.session_cmd()], {}, stdin="", timeout=BUDGET_MIN["warm"] * 180)
        if res["rc"] != 0:
            raise RuntimeError(f"the cache-writing load: exit {res['rc']}")
        return {"gemv_tune": p12.gemv_tune_calc(res["stderr"]), "seconds": res["seconds"]}

    def trace(ctx: str) -> Dict[str, Any]:
        traces[ctx] = step_trace(r, ctx, ids)
        return {k: ({kk: vv for kk, vv in v.items() if kk not in ("kernels", "trace")} if isinstance(v, dict) else v)
                for k, v in traces[ctx].items()}

    def analysis() -> Dict[str, Any]:
        blocks = traces["4096"][str(SHORT)]["at_load"]
        out["predictions"] = predictions(model_shape(), blocks["blocks"] if blocks else 1348)
        return analyse(traces, out["predictions"])

    steps = {"warm": warm, "trace_4096": lambda: trace("4096"), "trace_24576": lambda: trace("24576"), "analysis": analysis}
    for name in STEPS[1:-1]:
        t0, c0 = time.perf_counter(), cpu_stamp()
        log(f"-- {name} (budget {BUDGET_MIN[name]} min [estimate])")
        try:
            out[name] = steps[name]()
        except (RuntimeError, ValueError, KeyError, OSError, sqlite3.Error, subprocess.SubprocessError) as e:
            out["error"] = {"step": name, "error": f"{type(e).__name__}: {e}"}
            log(f"   FAILED {name}: {type(e).__name__}: {e}")
            out["steps"].append({"step": name, "failed": True, **others_cpu(c0, cpu_stamp())})
            return finish("error", 3)
        cpu = others_cpu(c0, cpu_stamp())
        out["steps"].append({"step": name, "seconds": round(time.perf_counter() - t0, 1), "budget_min": BUDGET_MIN[name], **cpu})
        log(f"   done {name} in {time.perf_counter() - t0:.0f} s; others' CPU {cpu['others_cpu_s']} s "
            f"({cpu['others_cores']} cores), load {cpu['loadavg']}")
    return finish("done", 0)


if __name__ == "__main__":
    sys.exit(main())
