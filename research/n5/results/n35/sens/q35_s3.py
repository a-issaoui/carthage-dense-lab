#!/usr/bin/env python3
"""N35 KAT stage 2, sensitivity stage S3 (research/n5/plans/2026-11-17_kat_stage2_format_converter.md, section 3):
four nested width sets, each paired against the fp32 FloatOracle and against set A on identical inputs, on the five
held-out tasks (never read by S0-S2) and on the five fit tasks. CPU only. The study, the scoring and the statistics
are q35_s2.py's, imported (nothing is copied); S2's reference, all-default and chosen rows on the fit tasks are
reused from its scratch directory (final hidden states), only sets B and C run there.

    python3 -B -P q35_s3.py unit                                  the paired statistics on synthetic numbers
    python3 -B -P q35_s3.py predict MODEL_DIR                     q35_s3_prediction.json, before the run [calc]
    CUDA_VISIBLE_DEVICES="" nice -n 19 python3 -B -P q35_s3.py dry SEQS.json MODEL_DIR SCRATCH_DIR
    CUDA_VISIBLE_DEVICES="" nice -n 19 python3 -B -P q35_s3.py run SEQS.json MODEL_DIR SCRATCH_DIR S2_SCRATCH_DIR
Outputs next to this file: q35_s3_prediction.json, q35_s3_results.json (one entry per split, written when the split
is scored; a rerun skips a finished split and resumes an interrupted pass at its last finished layer).

Sets (one width per class; A is the writer's default):
    A  every class W4 g128, embed W8 g128
    B  A + v W8
    C  B + experts W4 g64
    D  C + dn_qkv and q_gate W8 (S2's chosen set)
Per set and split: delta-NLL on model-output tokens with the two-sided 95% t-interval over the five task means,
the exact full-vocabulary KL(reference || set), the top-1 agreement with the oracle on output tokens, and the paired
difference to A per token (same interval, clustered by task). `undo` (5,601 tokens) is also reported by position.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q35_s2 as S2  # noqa: E402
import q35_sens as S  # noqa: E402

W4, W4G64, W8 = list(S2.W4), list(S2.W4G64), list(S2.W8)
PER_ROW_S, S2_TOKENS = 415.0, 8906            # S2 [measured]: a row's layer pass and scoring, on its sample
QUANT_PASS_S = 435.0                          # S2 [measured]: one expert width quantised over the 40 layers
COLD_LAYER0_S = 140.0                         # S2 [measured]: layer 0 on a cold page cache, over a later layer
POS_BIN = 512                                 # `undo` by position: bins of absolute position
# the q36 plan's budget at a 24,576 context (2026-11-16_q36_kat_engine_family.md:66-67), back-derived [calc]:
# 1,263.8 MiB resident + 480 KV + 63 state + 917 blocks of 1,671,168 B
KV_MIB, STATE_MIB = 480.0, 63.0
BUDGET_MIB = 1263.8 + KV_MIB + STATE_MIB + 917 * 1671168 / 2**20
BUDGET_LEN = 24576


def sets(default: Dict[str, tuple]) -> Dict[str, dict]:
    a = {c: list(w) for c, w in default.items()}
    b = {**a, "v": W8}
    c = {**b, "experts": W4G64}
    d = {**c, "dn_qkv": W8, "q_gate": W8}
    return {"A": {"w": a}, "B": {"w": b}, "C": {"w": c}, "D": {"w": d}}


def paired(tok: Dict[str, dict], names: List[str]) -> Dict[str, dict]:
    """tok: set -> its per-token arrays (S2's tok_<row>.npz). Output tokens only."""
    a = tok["A"]
    m = a["cat"] == 2
    task = a["task"][m].astype(int)
    out = {}
    for n, t in tok.items():
        assert (t["cat"] == a["cat"]).all() and (t["task"] == a["task"]).all(), "the sets were not scored on the same tokens"
        chg = t["top1_changed"][m]
        row = {"top1_agreement": float(1.0 - chg.mean()),
               "top1_agreement_by_task": {x: float(1.0 - chg[task == i].mean()) for i, x in enumerate(names)}}
        if n != "A":
            d = t["dnll"][m].astype(np.float64) - a["dnll"][m].astype(np.float64)
            kl = t["kl"][m].astype(np.float64) - a["kl"][m].astype(np.float64)
            st = S2.cluster_stats(d, kl, task, names)
            row["minus_A"] = {k: st[k] for k in ("pooled", "mean_of_tasks", "half_width", "ci95_t", "task_means")}
            row["minus_A"]["kl_pooled_difference"] = st["kl_pooled"]
            row["minus_A"]["better_than_A"] = st["ci95_t"][1] < 0.0
        out[n] = row
    return out


def by_position(tok: Dict[str, dict], names: List[str], task_name: str, P: int) -> List[dict]:
    """Delta-NLL of every set on one task's output tokens, in bins of absolute position."""
    a = tok["A"]
    sel = np.flatnonzero(a["task"] == names.index(task_name))
    pos = P + np.arange(len(sel))                # the task's tokens are scored in order, from position P
    out = []
    for lo in range(P - P % POS_BIN, int(pos.max()) + 1, POS_BIN):
        m = (pos >= lo) & (pos < lo + POS_BIN) & (a["cat"][sel] == 2)
        if m.any():
            out.append({"positions": [lo, lo + POS_BIN], "output_tokens": int(m.sum()),
                        **{n: float(t["dnll"][sel][m].astype(np.float64).mean()) for n, t in tok.items()},
                        **{f"kl_{n}": float(t["kl"][sel][m].astype(np.float64).mean()) for n, t in tok.items()}})
    return out


def memory(model_dir: str, default: Dict[str, tuple]) -> Dict[str, dict]:
    """[calc] per set: resident bytes (the writer's table without the experts' slots and the embedding), the expert
    slot, the host bytes of the slots, and the expert blocks that fit the q36 plan's budget at 24,576."""
    _, _, C = S.setup()
    out = {}
    for n, r in sets(default).items():
        spec = {c: {"bits": w[0], "group": w[1]} for c, w in r["w"].items()}
        res = {}
        for max_len in (32768, BUDGET_LEN):
            m = C.Model(model_dir, spec, max_len, None)
            table = m.table()[0]
            res[max_len] = sum(v["nbytes"] for k, v in table.items() if not k.endswith(".experts") and not k.startswith("embed."))
        host = sum(v["nbytes"] for k, v in table.items() if k.endswith(".experts"))
        free = BUDGET_MIB - res[BUDGET_LEN] / 2**20 - KV_MIB - STATE_MIB
        out[n] = {"resident_bytes": res[32768], "resident_mib": res[32768] / 2**20, "expert_slot_bytes": m.slot_bytes,
                  "expert_host_bytes": host, "resident_mib_at_24576": res[BUDGET_LEN] / 2**20,
                  "cache_blocks_at_budget": int(free * 2**20 // m.slot_bytes), "blocks_total": host // m.slot_bytes}
    return out


def cmd_unit() -> int:
    """Identical sets: the paired difference is exactly 0 and the agreement is the complement of the changes; a set
    worse than A by a constant c on every token: mean c, half-width 0, not better; better by c: better."""
    rng = np.random.default_rng(0)
    n, names = 400, ["t0", "t1", "t2", "t3", "t4"]
    base = {"dnll": rng.normal(0, 1, n).astype(np.float32), "kl": rng.random(n).astype(np.float32),
            "cat": np.where(np.arange(n) % 4 == 0, 1, 2).astype(np.int8), "task": (np.arange(n) * 5 // n).astype(np.int8),
            "top1_changed": np.arange(n) % 10 == 0}
    same = paired({"A": base, "B": dict(base)}, names)
    assert same["B"]["minus_A"]["mean_of_tasks"] == 0.0 and same["B"]["minus_A"]["half_width"] == 0.0
    assert not same["B"]["minus_A"]["better_than_A"]
    m = base["cat"] == 2
    assert abs(same["A"]["top1_agreement"] - (1 - base["top1_changed"][m].mean())) < 1e-12
    for c, better in ((0.25, False), (-0.25, True)):
        p = paired({"A": base, "B": {**base, "dnll": base["dnll"] + np.float32(c)}}, names)["B"]["minus_A"]
        assert abs(p["mean_of_tasks"] - c) < 1e-6 and p["half_width"] < 1e-6 and p["better_than_A"] is better
    bp = by_position({"A": base}, names, "t2", 1000)
    assert sum(b["output_tokens"] for b in bp) == int((m & (base["task"] == 2)).sum()) and bp[0]["positions"][0] == 512
    s = sets({"v": (4, 128), "experts": (4, 128), "dn_qkv": (4, 128), "q_gate": (4, 128), "k": (4, 128)})
    assert s["A"]["w"]["v"] == W4 and s["B"]["w"]["v"] == W8 and s["B"]["w"]["experts"] == W4
    assert s["C"]["w"]["experts"] == W4G64 and s["C"]["w"]["dn_qkv"] == W4 and s["D"]["w"]["q_gate"] == W8 and s["D"]["w"]["k"] == W4
    print(json.dumps({"unit": "pass"}))
    return 0


def cmd_predict(model_dir: str) -> int:
    seqs = json.loads((HERE.parent / "route" / "seqs10.json").read_text())["sequences"]
    P = seqs[S2.FIT[0]]["prefix_tokens"]
    held = P + sum(len(seqs[n]["ids"]) - P for n in S2.HELD_OUT)
    per_tok = PER_ROW_S / S2_TOKENS
    h = {"streams": 5, "tokens_per_stream": held, "layers_and_scoring": round(5 * held * per_tok),
         "expert_quantisation_two_widths": round(2 * QUANT_PASS_S), "cold_layer_0": round(COLD_LAYER0_S)}
    h["seconds"] = sum(v for k, v in h.items() if k not in ("streams", "tokens_per_stream"))
    f = {"rows": 2, "layers_and_scoring": round(2 * PER_ROW_S), "rescoring_A_and_D": 110,
         "expert_quantisation_two_widths": round(2 * QUANT_PASS_S), "cold_layer_0": round(COLD_LAYER0_S)}
    f["seconds"] = sum(v for k, v in f.items() if k != "rows")
    _, _, C = S.setup()
    default = {c: (d["bits"], d["group"]) for c, d in C.DEFAULT_WIDTHS.items()}
    pred = {"label": "calc from S2's measured per-row cost (415 s for 8,906 tokens, layers and scoring; 435 s per expert "
                     "width per pass; layer 0 cold +140 s); written before the run",
            "per_row_seconds_held_out": round(held * per_tok), "held_out": h, "fit": f,
            "seconds_total": h["seconds"] + f["seconds"], "hours_total": round((h["seconds"] + f["seconds"]) / 3600, 2),
            "not_modelled": "attention grows with the context (undo reaches 5,601 tokens against 3,224 in S2): 10 of 40 "
                            "layers, an estimate of at most +10% on the held-out pass",
            "peak_rss_gib_predicted": "at most 14 (S2's 9.98 with one dequantised expert set per layer, plus a second set "
                                      "of 3.2: g128 for A and B, g64 for C and D)",
            "numerics": "no engine change: an offline study on the fp32 oracle",
            "memory_calc": memory(model_dir, default), "budget_mib_at_24576": BUDGET_MIB}
    (HERE / "q35_s3_prediction.json").write_text(json.dumps(pred, indent=1) + "\n")
    print(json.dumps(pred, indent=1))
    return 0


def held_sample(seqs: dict, cut: int = 0) -> dict:
    P = seqs[S2.HELD_OUT[0]]["prefix_tokens"]
    first = seqs[S2.HELD_OUT[0]]["ids"][:P]
    assert all(seqs[n]["prefix_tokens"] == P and seqs[n]["ids"][:P] == first for n in S2.HELD_OUT + S2.FIT)
    end = P + cut if cut else None
    return {"prefix": first[P - cut if cut else 0:], "tasks": {n: {"ids": seqs[n]["ids"][P:end], "part": seqs[n]["part"][P:end]}
                                                                for n in S2.HELD_OUT}}


def load_tok(scratch: Path, rows: Dict[str, dict]) -> Dict[str, dict]:
    return {n: dict(np.load(scratch / f"tok_{n}.npz")) for n in rows}


def split_entry(st: S2.Study, tag: str, layer_rows: Dict[str, dict], rows: Dict[str, dict], ref_final: bool) -> dict:
    """One layer pass (the rows without a final hidden state yet) and the scoring of `rows`."""
    t0 = time.time()
    if any(not st.final_path(r.get("hidden", n)).exists() for n, r in layer_rows.items()) or not st.final_path("__ref__").exists():
        st.run_pass(tag, layer_rows, ref_final)
    log = [json.loads(line) for line in open(st.scratch / f"pass_{tag}.jsonl")]
    scored, timing = st.score(rows, st.load_final)
    tok = load_tok(st.scratch, rows)
    pair = paired(tok, st.names)
    out = {"tokens": {"prefix": st.P, "tasks": {n: len(st.rest[n]) for n in st.names}},
           "sets": {n: {"output": scored[n]["output"], "prompt": scored[n]["prompt"], "prefix": scored[n]["prefix"],
                        "ref_nll": scored[n]["ref_nll"], "top1_changed_all_positions": scored[n]["top1_changed"],
                        "scored": scored[n]["scored"], **pair[n]} for n in rows},
           "pass": {"rows": list(layer_rows), "pass_seconds": round(sum(r["seconds"] for r in log), 1), "scoring": timing,
                    "wall_seconds_this_invocation": round(time.time() - t0, 1), "cost_per_layer_type": S2.pass_cost(log),
                    "quant_seconds": round(sum(sum(r["quant"].values()) for r in log), 1),
                    "load1_max": max(r["load1"] for r in log), "peak_rss_gib": S2.own_peak(log)}}
    if S2.S3_BY_POSITION in st.names:
        out["undo_by_position"] = by_position(tok, st.names, S2.S3_BY_POSITION, st.P)
    return out


def cmd_dry(seqs_path: str, model_dir: str, scratch: Path) -> int:
    """The whole path on the real inputs, small: a 96-token prefix tail and 48 tokens of each held-out task, layers
    0-3 (both mixer types), then the head. Checks the path, not the model."""
    seqs = json.loads(Path(seqs_path).read_text())["sequences"]
    d = scratch / "dry"
    shutil.rmtree(d, ignore_errors=True)
    st = S2.Study(seqs_path, model_dir, d, sample=held_sample(seqs, cut=96))
    rows = sets(st.default)
    xs = st.run_pass("dry", rows, True, last=3)
    scored, timing = st.score(rows, lambda n: xs[n])
    pair = paired(load_tok(d, rows), st.names)
    log = [json.loads(line) for line in open(d / "pass_dry.jsonl")]
    assert all(r["pid"] == os.getpid() for r in log) and S2.own_peak(log) == max(r["peak_rss_gib"] for r in log)
    assert S2.own_peak([{**r, "pid": -1, "peak_rss_gib": 99.0} for r in log]) < 99.0, "another process's peak was reported"
    assert all(scored[n]["output"]["kl_pooled"] > 0 for n in rows) and pair["B"]["minus_A"]["mean_of_tasks"] != 0.0
    print(json.dumps({"dry": "pass", "seconds": round(time.time() - st_t0, 1), "peak_rss_gib": round(S.peak_gib(), 3),
                      "kl_output": {n: scored[n]["output"]["kl_pooled"] for n in rows},
                      "top1_agreement": {n: pair[n]["top1_agreement"] for n in rows},
                      "B_minus_A": pair["B"]["minus_A"]["mean_of_tasks"], "scoring": timing}), flush=True)
    shutil.rmtree(d, ignore_errors=True)
    return 0


def cmd_run(seqs_path: str, model_dir: str, scratch: Path, s2_scratch: Path) -> int:
    path = HERE / "q35_s3_results.json"
    res = json.loads(path.read_text()) if path.exists() else {
        "what": "S3: four nested width sets against the fp32 oracle and against set A, held-out and fit tasks",
        "label": "measured", "model": Path(model_dir).name, "splits": {}}
    seqs = json.loads(Path(seqs_path).read_text())["sequences"]

    def save() -> None:
        res["peak_rss_gib"] = max(res.get("peak_rss_gib", 0.0), round(S.peak_gib(), 3))
        res["seconds_total"] = round(sum(s["pass"]["pass_seconds"] + s["pass"]["scoring"]["seconds"] for s in res["splits"].values()), 1)
        path.with_suffix(".tmp").write_text(json.dumps(res, indent=1) + "\n")
        os.replace(path.with_suffix(".tmp"), path)

    if "held_out" not in res["splits"]:
        st = S2.Study(seqs_path, model_dir, scratch / "held", sample=held_sample(seqs))
        rows = sets(st.default)
        res["specs"] = rows
        res["splits"]["held_out"] = split_entry(st, "H", rows, rows, True)
        save()
        del st
        S.trim()
    if "fit" not in res["splits"]:
        fit = scratch / "fit"
        fit.mkdir(parents=True, exist_ok=True)
        for n in ("__ref__", "all_default", "chosen"):       # S2's rows on the same tokens: the reference, A and D
            if not (fit / f"final_{n}.pt").exists():
                shutil.copy(s2_scratch / f"final_{n}.pt", fit / f"final_{n}.pt")
        st = S2.Study(seqs_path, model_dir, fit)
        rows = sets(st.default)
        s2 = json.loads((HERE / "q35_s2_results.json").read_text())["specs"]
        assert s2["all_default"]["w"] == rows["A"]["w"] and s2["chosen"]["w"] == rows["D"]["w"], "S2's rows are not sets A and D"
        scored = {"A": {**rows["A"], "hidden": "all_default"}, "B": rows["B"], "C": rows["C"], "D": {**rows["D"], "hidden": "chosen"}}
        res["splits"]["fit"] = split_entry(st, "F", {"B": rows["B"], "C": rows["C"]}, scored, False)
        save()
    res["memory_calc"] = memory(model_dir, {c: (d["bits"], d["group"]) for c, d in S.setup()[2].DEFAULT_WIDTHS.items()})
    save()
    for sp, e in res["splits"].items():
        for n, v in e["sets"].items():
            o = v["output"]
            print(sp, n, f"{o['mean_of_tasks']:.5f} [{o['ci95_t'][0]:.5f}, {o['ci95_t'][1]:.5f}] kl {o['kl_pooled']:.5f} "
                         f"top1 {v['top1_agreement']:.5f}", v.get("minus_A", {}).get("ci95_t"), flush=True)
    return 0


st_t0 = time.time()


def main() -> int:
    cmd = sys.argv[1]
    if cmd == "unit":
        return cmd_unit()
    if cmd == "predict":
        return cmd_predict(os.path.abspath(sys.argv[2]))
    seqs_path, model_dir, scratch = sys.argv[2], os.path.abspath(sys.argv[3]), Path(sys.argv[4])
    if cmd == "dry":
        return cmd_dry(seqs_path, model_dir, scratch)
    if cmd == "run":
        return cmd_run(seqs_path, model_dir, scratch, Path(sys.argv[5]))
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    sys.exit(main())
