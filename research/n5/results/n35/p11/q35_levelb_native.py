"""N35 P11, N5 G544: level B's end-to-end part with the native engine's own logits, on the five-task row of
../precision (N5 G529): movefn, roman, undo, unique, weekdays of ../route/seqs10.json, teacher-forced, the same
output-token mask (part == 2), the 0.05-nat limit of docs/GATES.md G1 on the upper 95% bound of the mean delta-NLL.

Reference: the fp32 float oracle over the file's own dequantised weights (q35_real.py make_oracle), so the difference
is the engine's numerics convention and kernels alone, not the weight format.
Engine: `build/carthage-native tfdump`, two schedules per task (`schedule`):
  serve  what a served conversation runs: every prompt piece appended as a prefill (chunk 512, pieces cut at the
         absolute multiples of the chunk), every output token after a piece's first as a one-row decode pass. The
         last output token of a turn is fed with the next prompt piece, as a request's prompt is.
  rows   every token a one-row pass (the mode of `tfscore`): every position has logits, so the prefix and the prompt
         are scored too. Above 16 rows a pass differs numerically from its rows one at a time (N5 G540).

One command per process, never the engine and the oracle together (the engine pins 15.94 GiB):

  oracle   CPU. The oracle's final hidden state of every row of the tasks, layer by layer over the tasks (a layer's
           weights are dequantised once), resumable from <scratch>/levelb_oracle_state.npz.
  native   GPU, under the lock. The engine's logits rows -> <scratch>/levelb_native_<tag>.f32 and their index.
  score    CPU. The oracle's head on its hidden rows against the engine's rows -> the record q35_levelb_native.json
           and the per-token arrays <scratch>/levelb_tokens_<tag>.npz (the drill-down's input).

  python3 -P research/n5/results/n35/p11/q35_levelb_native.py oracle --scratch <scratch>
  python3 tools/measuring_lock.py run -- python3 -P research/n5/results/n35/p11/q35_levelb_native.py native \
      --scratch <scratch> --tag full --runs movefn:serve,roman:serve,undo:serve,unique:serve,weekdays:serve,unique:rows
  python3 -P research/n5/results/n35/p11/q35_levelb_native.py score --scratch <scratch> --tag full
Not a benchmark: no timed row.
"""
import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "sens")]

SEQS = HERE.parent / "route/seqs10.json"
TASKS = ("movefn", "roman", "undo", "unique", "weekdays")  # the held-out tasks of ../sens/q35_s2.py, G529's row
GATE_NATS = 0.05          # docs/GATES.md G1, fixed for this row in N5 G529
CHUNK = 512               # the drivers' and the C API's prefill chunk
MAX_LEN = 24576           # the context the real-file runs of q35_real.py were made at
OUTPUT, PROMPT, PREFIX = 2, 1, 0
CATEGORY = {PREFIX: "prefix", PROMPT: "prompt", OUTPUT: "output"}
# Written before the run (README "Level B, five tasks, native"); `score` compares against it.
PREDICTION = {
    "label": "calc, written before the run",
    "output_delta_nll_pooled": 0.005,
    "output_delta_nll_upper_bound_at_most": GATE_NATS,
    "output_kl_pooled": 0.003,
    "output_top1_agreement_at_least": 0.98,
    "prefix_kl_rows_mode": 0.3,
    "mode": "serve and rows give the same verdict on `unique`: their delta-NLL differ by under 0.01 nats",
    "miss_rule": "a figure off by more than 15% of the gate (0.0075 nats) from its prediction, or a failed gate, is "
                 "drilled down before any claim",
    "basis": "G529's five-task row (the emulation of this convention against the fp32 oracle, fp32 weights): "
             "+0.0037 pooled, upper bound +0.0061, KL 0.0029, prefix KL 0.35; the two-task row gave +0.0053. Here "
             "the weights are the file's W4 on both sides and the engine adds the kernels' summation order and the "
             "prefill's reassociation, which the emulation has not: a 1e-6 perturbation alone gave output KL 0.0005 "
             "(G529 section 2b)."}


def load_tasks(names: Sequence[str] = TASKS, path: Path = SEQS) -> Dict[str, Dict[str, List[int]]]:
    seqs = json.loads(path.read_text())["sequences"]
    pre = seqs[names[0]]["prefix_tokens"]
    for n in names:
        s = seqs[n]
        assert s["prefix_tokens"] == pre and s["ids"][:pre] == seqs[names[0]]["ids"][:pre], n
        assert len(s["ids"]) == len(s["part"]) and set(s["part"][:pre]) == {PREFIX} and set(s["part"][pre:]) <= {1, 2}
    return {n: {"ids": list(seqs[n]["ids"]), "part": list(seqs[n]["part"])} for n in names}


# ---- the engine's schedule (pure) ------------------------------------------------------------------------------------
def schedule(part: Sequence[int], mode: str) -> Tuple[List[Tuple[str, int, int]], List[int]]:
    """The `tfdump` commands of one sequence after a reset, as (command, first, end) over its token positions, and the
    position of the token each written logits row follows (row i of the run predicts token rows[i] + 1).
    serve: for each run of output tokens [a, b): P over the positions not yet fed up to a (the row after a - 1), then
    S over a .. b - 2 (b - 1 opens the next P). rows: S over 0 .. n - 2."""
    n = len(part)
    if mode == "rows":
        return [("S", 0, n - 1)], list(range(n - 1))
    assert mode == "serve", mode
    cmds: List[Tuple[str, int, int]] = []
    rows: List[int] = []
    fed, p = 0, 0
    while p < n:
        if part[p] != OUTPUT:
            p += 1
            continue
        a = b = p
        while b < n and part[b] == OUTPUT:
            b += 1
        assert a > fed, "an output token with nothing before it"
        cmds.append(("P", fed, a))
        rows.append(a - 1)
        if b - 1 > a:
            cmds.append(("S", a, b - 1))
            rows += list(range(a, b - 1))
        fed, p = b - 1, b
    return cmds, rows


def command_lines(ids: Sequence[int], cmds: Sequence[Tuple[str, int, int]]) -> List[str]:
    return ["R"] + [f"{c} " + " ".join(map(str, ids[a:b])) for c, a, b in cmds]


# ---- scoring (pure) --------------------------------------------------------------------------------------------------
def score_rows(ref: torch.Tensor, got: torch.Tensor, gold: torch.Tensor) -> Dict[str, np.ndarray]:
    """ref, got [n, vocab] fp32 logits (the oracle's, the engine's), gold [n]: per row the two NLLs of gold, KL(ref ||
    got), whether the top-1 changed (../sens/q35_s2.py score_logits: one scorer), and the oracle's margin (its top
    logit over its second) and entropy, the drill-down's classes."""
    import q35_s2
    nr, nq, kl, chg = q35_s2.score_logits(ref, got, gold)
    lp = torch.log_softmax(ref.double(), -1)
    top = ref.topk(2, dim=-1).values.double()
    return {"nll_ref": nr.numpy(), "nll": nq.numpy(), "kl": kl.numpy(), "changed": chg.numpy(),
            "margin": (top[:, 0] - top[:, 1]).numpy(), "entropy": -(lp.exp() * lp).sum(-1).numpy(),
            "gold_is_top1_ref": (ref.argmax(-1) == gold).numpy(), "gold_is_top1": (got.argmax(-1) == gold).numpy(),
            "top1": got.argmax(-1).numpy()}


def mode_effect(s: Dict[str, np.ndarray], w: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """One task's output tokens in the serve (s) and rows (w) schedules, paired by position: the delta-NLL between
    them, and how often the engine's top-1 token is the same id in both (top1_equal_between_modes; N5 G593 (c)) or
    the gold token is top-1 in both or in neither (gold_is_top1_equal_between_modes: a weaker figure, both may agree
    on the gold token's place with different top-1 ids)."""
    assert np.array_equal(s["pos"], w["pos"])
    d = (s["nll"] - s["nll_ref"]) - (w["nll"] - w["nll_ref"])
    return {"n": int(d.size), "serve_delta_nll": float((s["nll"] - s["nll_ref"]).mean()),
            "rows_delta_nll": float((w["nll"] - w["nll_ref"]).mean()), "serve_minus_rows": float(d.mean()),
            "serve_minus_rows_abs_max": float(np.abs(d).max()), "serve_kl": float(s["kl"].mean()),
            "rows_kl": float(w["kl"].mean()), "top1_equal_between_modes": float((s["top1"] == w["top1"]).mean()),
            "gold_is_top1_equal_between_modes": float((s["gold_is_top1"] == w["gold_is_top1"]).mean())}


def summarise(tok: Dict[str, np.ndarray], task: np.ndarray, names: List[str]) -> Dict[str, Any]:
    """Output-token rows of several tasks -> the gate's statistics (q35_s2.cluster_stats: the t-interval over the task
    means and the cluster bootstrap) and the verdict against GATE_NATS on the t-interval's upper bound. One task: no
    interval, no verdict."""
    d = tok["nll"] - tok["nll_ref"]
    out: Dict[str, Any] = {"n": int(d.size), "pooled": float(d.mean()), "kl_pooled": float(tok["kl"].mean()),
                           "top1_agreement": float(1.0 - tok["changed"].mean()), "ref_nll": float(tok["nll_ref"].mean()),
                           "tasks": {n: {"n": int((task == t).sum()), "delta_nll": float(d[task == t].mean()),
                                         "kl": float(tok["kl"][task == t].mean()),
                                         "top1_agreement": float(1.0 - tok["changed"][task == t].mean()),
                                         "ref_nll": float(tok["nll_ref"][task == t].mean())}
                                     for t, n in enumerate(names)}}
    if len(names) > 1:
        import q35_s2
        st = q35_s2.cluster_stats(d, tok["kl"], task, names)
        out.update({k: st[k] for k in ("mean_of_tasks", "sd_tasks", "half_width", "ci95_t", "ci95_boot_pooled")})
        out["gate_nats"] = GATE_NATS
        out["gate_passes"] = bool(st["ci95_t"][1] <= GATE_NATS)
    return out


def classes(tok: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """The drill-down by position class: the oracle's margin and entropy bins, each with its share of the summed
    delta-NLL."""
    d = tok["nll"] - tok["nll_ref"]
    total = float(d.sum())

    def bins(v: np.ndarray, edges: Sequence[float]) -> List[Dict[str, Any]]:
        out = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            m = (v >= lo) & (v < hi)
            if m.any():
                out.append({"from": lo, "to": hi if hi < float("inf") else None, "n": int(m.sum()), "delta_nll": float(d[m].mean()),
                            "kl": float(tok["kl"][m].mean()), "top1_agreement": float(1.0 - tok["changed"][m].mean()),
                            "share_of_delta_nll": float(d[m].sum() / total) if total else 0.0})
        return out
    order = np.argsort(-np.abs(d))
    k = max(1, d.size // 100)
    return {"by_oracle_margin": bins(tok["margin"], (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf"))),
            "by_oracle_entropy": bins(tok["entropy"], (0.0, 0.01, 0.1, 0.5, 1.0, 2.0, float("inf"))),
            "worst_1pct_share_of_abs_delta_nll": float(np.abs(d[order[:k]]).sum() / np.abs(d).sum()),
            "delta_nll_quantiles": {str(q): float(np.quantile(d, q)) for q in (0.01, 0.25, 0.5, 0.75, 0.99)},
            "max_abs_delta_nll": float(np.abs(d).max())}


def dumps(obj: Any) -> str:
    """The record as strict JSON (N5 G593 (m)): a non-finite number is refused, never written as Infinity / NaN."""
    return json.dumps(obj, indent=1, allow_nan=False)


# ---- the oracle ------------------------------------------------------------------------------------------------------
def oracle_hidden(eng: Any, seqs: Dict[str, List[int]], state: Path = None, log: Any = None,  # type: ignore[assignment]
                  model_bytes: int = 0) -> Dict[str, torch.Tensor]:
    """The final hidden state [rows, hidden] of every sequence, layer by layer over the sequences: each layer starts
    every sequence at position 0 (its DeltaNet state zeroed, its KV rows rewritten), so a layer's weights are read
    once. Equal to FloatOracle.forward's rows before the final norm (tests/test_q35_levelb.py). `state`: the resumable
    stream after the last finished layer, keyed by the sha256 of each sequence's ids and the model file's size
    (`model_bytes`): a stream of other ids or another file is refused, never resumed (N5 G593 (b))."""
    xs = {n: eng.ckpt.get("model.embed_tokens.weight", rows=list(ids)).to(eng.device, eng.dtype) for n, ids in seqs.items()}
    key = json.dumps({"ids": {n: hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest() for n, ids in seqs.items()},
                      "model_bytes": model_bytes}, sort_keys=True)
    first = 0
    if state is not None and state.exists():
        z = np.load(state)
        assert sorted(z.files) == sorted([*xs, "__layer__", "__key__"]) and all(z[n].shape == tuple(xs[n].shape) for n in xs)
        assert str(z["__key__"]) == key, f"{state}: the stream of other ids or another model file"
        xs, first = {n: torch.from_numpy(z[n]) for n in xs}, int(z["__layer__"]) + 1
    with torch.no_grad():
        for li in range(first, eng.n_layers):
            t0 = time.perf_counter()
            for n in xs:
                xs[n] = eng.layer(li, xs[n], 0)
                assert bool(torch.isfinite(xs[n]).all()), f"layer {li}, {n}: a non-finite hidden state"
            if state is not None:
                tmp = state.with_suffix(".tmp.npz")
                np.savez(tmp, __layer__=np.array(li), __key__=np.array(key), **{n: x.numpy() for n, x in xs.items()})
                os.replace(tmp, state)
            if log is not None:
                log(li, time.perf_counter() - t0)
    return xs


def oracle_head(eng: Any, hidden: torch.Tensor) -> torch.Tensor:
    """FloatOracle's head (runtime/engine.py _forward's last two lines) on rows of the final hidden state."""
    import runtime.engine as E
    eng._enter(-1)
    return E.rms_norm_ref(hidden, eng._t(-1, "model.norm.weight", gain=True), eng.cfg.eps) @ eng._t(-1, "lm_head.weight").T


def peak_gib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)


def cmd_oracle(a: argparse.Namespace) -> None:
    import q35_real as R
    tasks = load_tasks(a.tasks.split(","))
    t0 = time.perf_counter()
    eng = R.make_oracle(max(len(t["ids"]) for t in tasks.values()) + 1)
    if a.last is not None:
        eng.n_layers = a.last + 1
    logf = open(a.scratch / "levelb_oracle.log", "a")

    def log(li: int, s: float) -> None:
        ln = json.dumps({"layer": li, "seconds": round(s, 1), "peak_rss_gib": peak_gib(), **R.host()})
        logf.write(ln + "\n")
        logf.flush()
        print(ln, flush=True)
    xs = oracle_hidden(eng, {n: t["ids"] for n, t in tasks.items()}, a.scratch / "levelb_oracle_state.npz", log,
                       R.MODEL.stat().st_size)
    if a.last is None:
        np.savez(a.scratch / "levelb_oracle_hidden.npz", **{n: x.numpy() for n, x in xs.items()})
    R.write(a.scratch, "levelb_oracle.json", {
        "tasks": {n: len(t["ids"]) for n, t in tasks.items()}, "layers_done": eng.n_layers,
        "seconds_this_invocation": round(time.perf_counter() - t0, 1), "peak_rss_gib": peak_gib(),
        "threads": torch.get_num_threads(), "host": R.host()})


# ---- the engine ------------------------------------------------------------------------------------------------------
def cmd_native(a: argparse.Namespace) -> None:
    import q35_real as R
    assert os.environ.get("CARTHAGE_GPU_LOCK_HELD"), "run under tools/measuring_lock.py"
    assert R.available_gib() >= 19, f"{R.available_gib():.1f} GiB available: the engine pins 17.1 GiB"
    runs = [tuple(r.split(":")) for r in a.runs.split(",")]
    tasks = load_tasks(sorted({n for n, _ in runs}))
    lines: List[str] = []
    index: List[Dict[str, Any]] = []
    at = 0
    for name, mode in runs:
        cmds, rows = schedule(tasks[name]["part"], mode)
        lines += command_lines(tasks[name]["ids"], cmds)
        index.append({"task": name, "mode": mode, "first_row": at, "rows": len(rows), "commands": len(cmds),
                      "prefill_rows": sum(e - s for c, s, e in cmds if c == "P"),
                      "prefill_largest": max((e - s for c, s, e in cmds if c == "P"), default=0)})
        at += len(rows)
    n_cmds = sum(e["commands"] for e in index)
    out = a.scratch / f"levelb_native_{a.tag}.f32"
    rec: Dict[str, Any] = {"tag": a.tag, "runs": index, "rows": at, "chunk": CHUNK, "max_len": MAX_LEN,
                           "host_before": R.host(), "smi_before": R.smi()}
    err = open(a.scratch / f"levelb_native_{a.tag}.stderr", "w")
    t0 = time.perf_counter()
    p = subprocess.Popen(["nice", "-n", "19", str(R.EXE), "tfdump", str(R.MODEL), str(out), str(MAX_LEN), str(CHUNK)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=R.native_env())
    killer = threading.Timer(a.timeout, p.kill)
    killer.start()
    assert p.stdout is not None and p.stdin is not None
    got: List[Dict[str, Any]] = []

    def feed() -> None:  # a thread: the commands are megabytes, the pipe is not
        assert p.stdin is not None
        try:
            p.stdin.write("\n".join(lines) + "\n")
            p.stdin.close()
        except BrokenPipeError:
            pass
    try:
        for ln in p.stdout:
            if ln.startswith("READY"):
                rec.update({"ready_seconds": round(time.perf_counter() - t0, 1), "status_ready_gib": R.status(p.pid),
                            "smi_ready": R.smi(), "host_ready": R.host()})
                threading.Thread(target=feed, daemon=True).start()
            elif ln.startswith("{"):
                got.append(json.loads(ln))
                if len(got) % 50 == 0 or len(got) == n_cmds:
                    print(f"{len(got)}/{n_cmds} commands, {time.perf_counter() - t0:.0f} s, load {os.getloadavg()[0]:.1f}", flush=True)
    finally:
        killer.cancel()
    _, rc, ru = os.wait4(p.pid, 0)
    rec.update({"returncode": rc, "seconds": round(time.perf_counter() - t0, 1), "peak_rss_gib": round(ru.ru_maxrss / 2**20, 3),
                "commands_answered": len(got), "rows_written": sum(g["rows"] for g in got),
                "file_bytes": out.stat().st_size if out.exists() else 0, "host_after": R.host()})
    R.write(a.scratch, f"levelb_native_{a.tag}.json", rec)
    assert rc == 0 and rec["rows_written"] == at and len(got) == n_cmds, "the engine did not answer every command"


# ---- the record ------------------------------------------------------------------------------------------------------
def cmd_score(a: argparse.Namespace) -> None:
    import q35_real as R
    import q35_s2
    t0 = time.perf_counter()
    rec = json.loads((a.scratch / f"levelb_native_{a.tag}.json").read_text())
    hid = np.load(a.scratch / "levelb_oracle_hidden.npz")
    tasks = load_tasks(sorted({r["task"] for r in rec["runs"]}))
    eng = R.make_oracle(8)
    V = eng.ckpt.c.config["vocab"]
    logits = np.memmap(a.scratch / f"levelb_native_{a.tag}.f32", np.float32, "r").reshape(-1, V)
    assert logits.shape[0] == rec["rows"], (logits.shape, rec["rows"])
    per_run: List[Dict[str, np.ndarray]] = []
    with torch.no_grad():
        for r in rec["runs"]:
            t = tasks[r["task"]]
            _, rows = schedule(t["part"], r["mode"])
            assert len(rows) == r["rows"]
            pos = np.array(rows)
            gold = torch.tensor(t["ids"])[pos + 1]
            h = torch.from_numpy(hid[r["task"]])
            parts: Dict[str, List[np.ndarray]] = {}
            for c0 in range(0, len(rows), q35_s2.SCORE_CHUNK):
                sl = slice(c0, c0 + q35_s2.SCORE_CHUNK)
                got = torch.from_numpy(np.array(logits[r["first_row"] + c0:r["first_row"] + c0 + len(pos[sl])]))  # a copy off the map
                assert bool(torch.isfinite(got).all()), "a non-finite engine logit"
                for k, v in score_rows(oracle_head(eng, h[pos[sl]]), got, gold[sl]).items():
                    parts.setdefault(k, []).append(v)
            tok = {k: np.concatenate(v) for k, v in parts.items()}
            tok["pos"], tok["cat"] = pos + 1, np.array(t["part"])[pos + 1]  # the predicted token's position and part
            per_run.append(tok)
            print(r["task"], r["mode"], len(rows), f"{time.perf_counter() - t0:.0f} s", flush=True)
    np.savez(a.scratch / f"levelb_tokens_{a.tag}.npz",
             **{f"{r['task']}.{r['mode']}.{k}": v for r, tok in zip(rec["runs"], per_run, strict=True) for k, v in tok.items()})

    def cat(tok: Dict[str, np.ndarray], c: int) -> Dict[str, np.ndarray]:
        return {k: v[tok["cat"] == c] for k, v in tok.items()}
    out: Dict[str, Any] = {
        "what": "N5 G544: level B's end-to-end part on the five-task row with the native engine's own logits "
                "(build/carthage-native tfdump), against the fp32 float oracle over the same file's dequantised "
                "weights, teacher-forced on the same tokens; delta-NLL of the next token, nats",
        "label": "every figure is [measured] unless its key says prediction",
        "model": f"{R.MODEL.name} ({R.MODEL.stat().st_size:,} B, qwen3_5_moe)", "scratch": "<scratch>",
        "sequences": "<repo-root>/research/n5/results/n35/route/seqs10.json", "prediction": PREDICTION,
        "gate": "docs/GATES.md G1: the upper 95% bound (t-interval over the task means) of the mean delta-NLL on "
                f"output tokens at most +{GATE_NATS} nats",
        "engine": {k: rec[k] for k in ("chunk", "max_len", "rows", "ready_seconds", "seconds", "peak_rss_gib",
                                       "status_ready_gib", "smi_ready", "host_before", "host_after") if k in rec},
        "runs": rec["runs"]}
    for mode in ("serve", "rows"):
        sel = [(r, tok) for r, tok in zip(rec["runs"], per_run, strict=True) if r["mode"] == mode]
        if not sel:
            continue
        names = [r["task"] for r, _ in sel]
        outs = [cat(tok, OUTPUT) for _, tok in sel]
        pooled = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
        task = np.concatenate([np.full(o["nll"].size, i) for i, o in enumerate(outs)])
        ent: Dict[str, Any] = {"output": summarise(pooled, task, names), "output_classes": classes(pooled)}
        for c in (PREFIX, PROMPT):
            rows_c = [cat(tok, c) for _, tok in sel]
            if sum(x["nll"].size for x in rows_c):
                pc = {k: np.concatenate([x[k] for x in rows_c]) for k in rows_c[0]}
                ent[CATEGORY[c]] = {"n": int(pc["nll"].size), "delta_nll": float((pc["nll"] - pc["nll_ref"]).mean()),
                                    "kl": float(pc["kl"].mean()), "top1_agreement": float(1.0 - pc["changed"].mean()),
                                    "ref_entropy": float(pc["entropy"].mean())}
        out[mode] = ent
    # the mode's effect: tasks run in both schedules, their output tokens paired by position
    both = {}
    for r, tok in zip(rec["runs"], per_run, strict=True):
        both.setdefault(r["task"], {})[r["mode"]] = cat(tok, OUTPUT)
    out["mode_effect"] = {}
    for name, m in both.items():
        if len(m) == 2:
            out["mode_effect"][name] = mode_effect(m["serve"], m["rows"])
    if "serve" in out and "gate_passes" in out["serve"]["output"]:
        o = out["serve"]["output"]
        miss = 0.15 * GATE_NATS
        out["verdict"] = {
            "gate_passes": o["gate_passes"], "upper_bound": o["ci95_t"][1], "pooled": o["pooled"],
            "pooled_minus_prediction": o["pooled"] - PREDICTION["output_delta_nll_pooled"],
            "prediction_held": bool(abs(o["pooled"] - PREDICTION["output_delta_nll_pooled"]) <= miss and o["gate_passes"]),
            "miss_threshold_nats": miss}
    out.update(scoring_seconds=round(time.perf_counter() - t0, 1), scoring_peak_rss_gib=peak_gib())
    name = "q35_levelb_native.json" if a.tag == "full" else f"levelb_score_{a.tag}.json"
    ((HERE if a.tag == "full" else a.scratch) / name).write_text(dumps(out) + "\n")
    print(json.dumps({k: out[k] for k in ("verdict", "mode_effect") if k in out}, indent=1))
    for mode in ("serve", "rows"):
        if mode in out:
            print(mode, json.dumps({k: v for k, v in out[mode].items() if k != "output_classes"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("cmd", choices=("oracle", "native", "score"))
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--tasks", default=",".join(TASKS), help="oracle: the tasks")
    ap.add_argument("--last", type=int, help="oracle: stop after this layer (the timing preflight; a later call resumes)")
    ap.add_argument("--runs", default=",".join(f"{n}:serve" for n in TASKS) + ",unique:rows", help="native: task:mode,...")
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    {"oracle": cmd_oracle, "native": cmd_native, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
