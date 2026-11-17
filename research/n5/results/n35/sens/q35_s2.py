#!/usr/bin/env python3
"""N35 KAT stage 2, sensitivity stage S2 (research/n5/plans/2026-11-17_kat_stage2_format_converter.md, section 3;
run order and stop rule: FIXES G512): the paired per-token delta-NLL and KL of the model with one tensor class (or a
set of classes) quantised, against the fp32 FloatOracle on identical inputs, teacher-forced on the stored sequences.
CPU only. Helpers shared with S0-S1 are imported from q35_sens.py, not copied.

    python3 -B -P q35_s2.py unit                                    synthetic checks of the scoring code (no model)
    CUDA_VISIBLE_DEVICES="" nice -n 19 python3 -B -P q35_s2.py preflight SEQS.json MODEL_DIR SCRATCH_DIR
    CUDA_VISIBLE_DEVICES="" nice -n 19 python3 -B -P q35_s2.py run SEQS.json MODEL_DIR SCRATCH_DIR
Threads: Q35_THREADS (default 8). Outputs next to this file: q35_s2_preflight.json, q35_s2_prediction.json (both
written by preflight, before the long run) and q35_s2_results.json (one entry per row, appended as rows finish; a
rerun skips finished rows and resumes an interrupted pass at its last finished layer from SCRATCH_DIR).

Sample, named before any run. The ten tasks of seqs10.json, sorted by name. `validate` and `median` are fit tasks
(S1 already read them), `undo` is held out (the plan's S3 scores it by position); the other seven, in sorted order,
alternate fit / held out starting with fit until five tasks are fit, the rest are held out:
    fit      grep, median, rename, slugify, validate      (S2, this file)
    held out movefn, roman, undo, unique, weekdays        (S3; never read here)

One row = one width set. A row's stream is the oracle's layer loop with the row's classes replaced by their
dequantised fp32 weights (the shared quantiser: runtime.qlinear.quantize_weight in row chunks then dequantize_weight,
through q35_sens.make_qdq, bit-equal to tools/convert_q35.quantize_rows: checked here on a real tensor). W4 has
offsets, W8 is symmetric; symmetric W4 does not exist (G508) and is not measured. q / q_gate are the per-head halves of
q_proj's rows (tools/convert_q35.split_q's rule; a group lies along a row, so quantising the whole matrix and taking
the rows is the same bytes).

Cost sharing (the measurement is unchanged by it):
  - the 1,238-token prefix is common to every task: each row runs it once per layer, then each task's remaining
    tokens from position 1,238 with the DeltaNet state restored to the prefix's (the KV rows below 1,238 are the
    prefix's). Reference and quantised rows use the same split, so the pairing is exact;
  - rows whose decision point is the same run in one layer-outer pass (a layer's weights are read once and a
    quantised tensor is computed once per layer for all rows that share it). The passes follow G512's order:
    A  reference, all-default, experts W4 g128 (+ head W4 alone, which needs no layer pass)   -> the stop rule
    B  experts g64, dn_out, shared, v, o, dn_qkv, dn_z, q, q_gate, k (W4 g128), embed (W8 g128)
    C  W8 for each class that trips the rule (embed: f16), and G515's single-outlier-layer rows
    D  the chosen set as one row, then the additivity check
  - a quantised weight is computed on first use inside a layer and dropped at the next layer; the fp32 cast of an
    unquantised weight is kept for the layer (FloatOracle._t recasts it on every call, G514). Nothing is cached on
    disk but the streams (one [tokens, hidden] fp32 tensor per row per pass) and each row's final hidden state.

Scoring: the head is applied to every scored position (the reference logits are recomputed from the stored reference
hidden state in each scoring pass, so nothing of vocabulary size is stored). NLL of the next stored token and the full
KL(reference || row) over the whole vocabulary, fp32 logits, float64 sums: exact, no top-k estimate. Positions:
the prefix once (1,237 targets), then each task's tokens past the prefix, split by seqs10.json's `part`
(1: prompt / tool-result tokens, 2: model-output tokens).

Statistics, fixed before the run. Cluster = task (5). The rule's CI is the two-sided 95% t-interval (4 degrees of
freedom, t = 2.7764) over the five task means of the paired delta-NLL on model-output tokens; its centre is the mean
of the task means. Reported next to it: the token-weighted pooled mean and its exact cluster-bootstrap percentile
interval (all 5^5 resamples of the tasks, no random numbers; known to be too narrow with five clusters).
Rules:
  - stop rule (G512): if the all-default row's upper CI is under STOP_NATS, only experts-alone and head-alone are
    kept as a cross-check and nothing else runs;
  - threshold T = max(0.01, R), R = the median CI half-width of pass B's and A's single-class rows: if five
    clusters do not resolve 0.01 nats, the threshold is the resolvable effect (the plan's sentence);
  - a class trips when its W4 row has upper CI > T and a positive mean; it takes W8 when its W8 row's mean is under
    half of its W4 mean. Experts: g64 by the same rule against g128 (W4 only). dn_out / shared tripping also run
    with only the outlier layer at W8 (layer 0 / layer 39, G515): information for a per-layer width, not chosen
    (the format has one width per class).
  - time: preflight predicts per row and in total; after pass A the rest is re-predicted (pass C at its worst
    case); if the total exceeds BUDGET_H, every task's tokens past the prefix are cut to the first FRAC of them
    (FRAC = the largest multiple of 0.05 that fits; a token's state depends only on earlier tokens, so pass A's rows
    stay valid on the kept tokens and are rescored on them).
"""
import itertools
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q35_sens as S  # noqa: E402  (setup, make_qdq, trim, peak_gib: the S0-S1 helpers)

FIT = ("grep", "median", "rename", "slugify", "validate")
HELD_OUT = ("movefn", "roman", "undo", "unique", "weekdays")
S1_TASKS, S3_BY_POSITION = ("validate", "median"), "undo"
STOP_NATS = 0.01
BUDGET_H = 6.0
RSS_CAP_GIB = 18.0      # the bound is 20 GB (18.6 GiB) peak by ru_maxrss: the run stops itself below it
MIN_FREE_GB = 31.0      # of the scratch filesystem (the bound is 30)
T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764}  # two-sided 95% t quantile by degrees of freedom
SCORE_CHUNK = 256       # positions per head product: working memory only
W4, W4G64, W8 = (4, 128), (4, 64), (8, 128)
MIX_DN, MIX_ATT = ("dn_qkv", "dn_z", "dn_out"), ("q", "q_gate", "k", "v", "o")
Q_PROJ = "self_attn.q_proj.weight"
SRC_CLASS = {"linear_attn.in_proj_qkv.weight": "dn_qkv", "linear_attn.in_proj_z.weight": "dn_z",
             "linear_attn.out_proj.weight": "dn_out", Q_PROJ: "q_proj", "self_attn.k_proj.weight": "k",
             "self_attn.v_proj.weight": "v", "self_attn.o_proj.weight": "o"}
# G512's order of the single-class W4 rows after the experts; the head needs no layer pass
ORDER_B = ("dn_out", "shared", "v", "o", "dn_qkv", "dn_z", "q", "q_gate", "k")
RESIDENT = ("dn_out", "shared", "v", "o", "dn_qkv", "head", "dn_z", "q", "q_gate", "k")
OUTLIER = {"dn_out": 0, "shared": 39}  # G515


def fit_split(names: List[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """The docstring's rule, from the task names alone."""
    fit, held = list(S1_TASKS), [S3_BY_POSITION]
    for i, n in enumerate(sorted(set(names) - set(fit) - set(held))):
        (fit if i % 2 == 0 and len(fit) < 5 else held).append(n)
    return tuple(sorted(fit)), tuple(sorted(held))


def classify(name: str) -> Optional[str]:
    c = SRC_CLASS.get(name)
    if c is None and name.endswith("_proj.weight"):
        if name.startswith("mlp.experts."):
            return "experts"
        if name.startswith("mlp.shared_expert."):
            return "shared"
    return c


def as_spec(v):  # noqa: ANN001, ANN201 - a width from JSON: [bits, group] -> a tuple; "id" / "f16" / None as they are
    return tuple(v) if isinstance(v, list) else v


def row_spec(row: dict, li: int, cls: str):  # noqa: ANN201
    over = row.get("layer_w", {}).get(cls, {}).get(str(li))
    return as_spec(over if over is not None else row.get("w", {}).get(cls))


# ---------------------------------------------------------------------------------------------- scoring (pure)
def score_logits(ref: torch.Tensor, q: torch.Tensor, gold: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    """ref, q [n, vocab] fp32 logits, gold [n]. Returns float64 (nll_ref, nll_q, kl(ref || q)) and top-1 changed."""
    lp_r, lp_q = torch.log_softmax(ref, -1), torch.log_softmax(q, -1)
    g = gold[:, None]
    nll_r, nll_q = -lp_r.gather(1, g)[:, 0].double(), -lp_q.gather(1, g)[:, 0].double()
    kl = (lp_r.exp() * (lp_r - lp_q)).sum(-1, dtype=torch.float64)
    return nll_r, nll_q, kl, ref.argmax(-1) != q.argmax(-1)


def cluster_stats(d: np.ndarray, kl: np.ndarray, task: np.ndarray, names: List[str]) -> dict:
    """d: paired delta-NLL per token, task: its cluster index. The t-interval over the task means and the exact
    cluster bootstrap of the pooled mean."""
    k = len(names)
    sums = np.array([d[task == t].sum() for t in range(k)])
    cnt = np.array([(task == t).sum() for t in range(k)], dtype=np.float64)
    means = sums / cnt
    m, sd = float(means.mean()), float(means.std(ddof=1))
    hw = T975[k - 1] * sd / math.sqrt(k)
    pick = np.array(list(itertools.product(range(k), repeat=k)))
    boot = sums[pick].sum(1) / cnt[pick].sum(1)
    return {"n": int(cnt.sum()), "pooled": float(d.mean()), "mean_of_tasks": m, "sd_tasks": sd, "half_width": hw,
            "ci95_t": [m - hw, m + hw], "ci95_boot_pooled": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "task_means": {n: float(v) for n, v in zip(names, means, strict=True)},
            "task_n": {n: int(v) for n, v in zip(names, cnt, strict=True)},
            "kl_pooled": float(kl.mean()),
            "kl_task_means": {n: float(kl[task == t].mean()) for t, n in enumerate(names)}}


def cmd_unit() -> int:
    """The scoring code on synthetic logits: identity gives exactly 0; lowering the gold logit by c gives the closed
    forms delta-NLL = c + log(1 - p + p e^-c) > 0 and KL = p c + log(1 - p + p e^-c) > 0 (p: the reference
    probability of the gold token; log Z' - log Z = log(1 - p + p e^-c)). Also the interval and the named split."""
    g = torch.Generator().manual_seed(35)
    ref = torch.randn(64, 1000, generator=g) * 3
    gold = torch.randint(0, 1000, (64,), generator=g)
    nr, nq, kl, ch = score_logits(ref, ref.clone(), gold)
    assert torch.equal(nr, nq) and float(kl.abs().max()) == 0.0 and not bool(ch.any()), "identity is not exactly 0"
    c = 1.0
    q = ref.clone()
    q[torch.arange(64), gold] -= c
    nr, nq, kl, _ = score_logits(ref, q, gold)
    p = (-nr).exp()
    lz = torch.log1p(-p + p * math.exp(-c))          # log Z' - log Z
    assert bool((nq - nr > 0).all()), "a lowered gold logit must raise the NLL"
    assert float((nq - nr - (c + lz)).abs().max()) < 1e-5, "delta-NLL is not c + log(1 - p + p e^-c)"
    assert float((kl - (p * c + lz)).abs().max()) < 1e-5 and float(kl.mean()) > 0, "KL is not p c + log(1 - p + p e^-c)"
    # the interval: five task means 1..5 (two tokens each) -> mean 3, sd sqrt(2.5), half-width t sd / sqrt 5
    d = np.repeat(np.arange(1.0, 6.0), 2)
    st = cluster_stats(d, np.zeros(10), np.repeat(np.arange(5), 2), list("abcde"))
    assert abs(st["mean_of_tasks"] - 3) < 1e-12 and abs(st["half_width"] - 2.7764 * math.sqrt(2.5 / 5)) < 1e-9
    assert st["ci95_boot_pooled"][0] < 3 < st["ci95_boot_pooled"][1] and abs(st["pooled"] - 3) < 1e-12
    assert fit_split(list(FIT + HELD_OUT)) == (FIT, HELD_OUT), "the named split is not the rule's"
    assert classify("mlp.shared_expert_gate.weight") is None and classify("mlp.experts.3.up_proj.weight") == "experts"
    assert classify("mlp.shared_expert.down_proj.weight") == "shared" and classify("mlp.gate.weight") is None
    print(json.dumps({"unit": "pass", "identity_delta_nll": 0.0, "perturbed_delta_nll_mean": float((nq - nr).mean()),
                      "perturbed_kl_mean": float(kl.mean())}))
    return 0


# ---------------------------------------------------------------------------------------------- the study
class Study:
    def __init__(self, seqs_path: str, model_dir: str, scratch: Path, sample: Optional[dict] = None) -> None:
        self.E, self.Q, self.C = S.setup()
        self.qdq = S.make_qdq(self.Q)
        self.model_dir, self.scratch = model_dir, scratch
        scratch.mkdir(parents=True, exist_ok=True)
        seqs = json.loads(Path(seqs_path).read_text())["sequences"]
        assert fit_split(list(seqs)) == (FIT, HELD_OUT), "the named split is not the rule's on this file"
        if sample is None:
            P = seqs[FIT[0]]["prefix_tokens"]
            assert all(seqs[n]["prefix_tokens"] == P and seqs[n]["ids"][:P] == seqs[FIT[0]]["ids"][:P] for n in FIT)
            sample = {"prefix": seqs[FIT[0]]["ids"][:P], "tasks": {n: {"ids": seqs[n]["ids"][P:], "part": seqs[n]["part"][P:]} for n in FIT}}
        self.prefix: List[int] = list(sample["prefix"])
        self.names: List[str] = list(sample["tasks"])
        self.rest = {n: list(sample["tasks"][n]["ids"]) for n in self.names}
        self.part = {n: list(sample["tasks"][n]["part"]) for n in self.names}
        assert all(set(p) <= {1, 2} for p in self.part.values()), "a prefix token past the prefix"
        self.keep = {n: len(self.rest[n]) for n in self.names}   # tokens past the prefix kept (the time cut lowers it)
        self.P = len(self.prefix)
        self.eng = eng = self.E.FloatOracle(model_dir, dtype=torch.float32, device="cpu", ram_budget_mb=1,
                                            max_len=self.P + max(len(v) for v in self.rest.values()))
        self.cfg = cfg = eng.cfg
        self.dn = cfg.deltanet_layers or (False,) * cfg.layers
        self.default = {c: (d["bits"], d["group"]) for c, d in self.C.DEFAULT_WIDTHS.items()}
        self.row: Optional[dict] = None
        self.f32: Dict[tuple, torch.Tensor] = {}
        self.qc: Dict[tuple, torch.Tensor] = {}
        self.quant_s = 0.0
        self.t_orig = eng._t
        eng._t = self._t  # type: ignore[method-assign]

    # ---- weights
    def _raw(self, li: int, name: str) -> torch.Tensor:
        if name not in self.eng._kept.setdefault(li, {}):
            self.t_orig(li, name)
        return self.eng._kept[li][name]

    def _one(self, li: int, name: str, sp) -> torch.Tensor:  # noqa: ANN001
        """The whole matrix at one width (kept for the layer: rows that share it compute it once)."""
        key = (name, "full", sp)
        if key not in self.qc:
            t0 = time.time()
            W = self._raw(li, name)
            self.qc[key] = W.float().clone() if sp == "id" else self.qdq(W, *sp)
            self.quant_s += time.time() - t0
        return self.qc[key]

    def _t(self, li: int, name: str, gain: bool = False) -> torch.Tensor:
        row = self.row
        if row is not None and li >= 0:
            cls = classify(name)
            if cls == "q_proj":
                sp = (row_spec(row, li, "q"), row_spec(row, li, "q_gate"))
                if sp != (None, None):
                    if (name, sp) not in self.qc:
                        H, D = self.cfg.heads, self.cfg.head_dim
                        out = self._raw(li, name).float().clone()
                        for j in (0, 1):  # per head: rows [0, D) the query, [D, 2 D) the gate (convert_q35.split_q)
                            if sp[j] is not None:
                                out.view(H, 2, D, -1)[:, j] = self._one(li, name, sp[j]).view(H, 2, D, -1)[:, j]
                        self.qc[(name, sp)] = out
                    return self.qc[(name, sp)]
            elif cls is not None:
                sp = row_spec(row, li, cls)
                if sp is not None:
                    return self._one(li, name, sp)
        v = self.f32.get((name, gain))
        if v is None:
            v = self.f32[(name, gain)] = self.t_orig(li, name, gain)
        return v

    def touches(self, row: dict, li: int) -> bool:
        return any(row_spec(row, li, c) is not None for c in (MIX_DN if self.dn[li] else MIX_ATT) + ("shared", "experts"))

    def embed(self, ids: List[int], sp) -> torch.Tensor:  # noqa: ANN001
        rows = self.eng.ckpt.get("model.embed_tokens.weight", rows=list(ids))
        if sp is None:
            return rows.to(torch.float32)
        if sp == "id":
            return rows.float().clone()
        return rows.half().float() if sp == "f16" else self.qdq(rows, *sp)

    # ---- one layer on one row's stream: the prefix from position 0, then every task from the prefix's state
    def run_layer(self, li: int, xs: List[torch.Tensor]) -> List[torch.Tensor]:
        eng = self.eng
        out = [eng.layer(li, xs[0], 0)]
        snap = (eng.dn_S[li].clone(), eng.dn_conv[li].clone()) if self.dn[li] else None
        for x in xs[1:]:
            if snap is not None:
                eng.dn_S[li].copy_(snap[0])
                eng.dn_conv[li].copy_(snap[1])
            out.append(eng.layer(li, x, self.P))
        assert all(bool(torch.isfinite(o).all()) for o in out), f"layer {li}: a non-finite hidden state"
        return out

    def segments(self) -> List[List[int]]:
        return [self.prefix] + [self.rest[n][:self.keep[n]] for n in self.names]

    def guard(self) -> None:
        free = shutil.disk_usage(self.scratch).free / 1e9
        if free < MIN_FREE_GB:
            raise SystemExit(f"{free:.1f} GB free under the scratch directory, below {MIN_FREE_GB}")
        if S.peak_gib() > RSS_CAP_GIB:
            raise SystemExit(f"peak RSS {S.peak_gib():.2f} GiB is over the cap {RSS_CAP_GIB}")

    def final_path(self, name: str) -> Path:
        return self.scratch / f"final_{name}.pt"

    def load_final(self, name: str) -> List[torch.Tensor]:
        xs = torch.load(self.final_path(name), weights_only=True)
        return [xs[0]] + [x[:self.keep[n]] for x, n in zip(xs[1:], self.names, strict=True)]

    def run_pass(self, tag: str, rows: Dict[str, dict], ref_final: bool, last: Optional[int] = None) -> Dict[str, List[torch.Tensor]]:
        """The layer-outer pass of `rows` (name -> width set). Returns the streams after layer `last`; after the last
        layer of the model the final hidden states are written (final_<row>.pt) and the pass's state removed."""
        L = self.cfg.layers
        last = L - 1 if last is None else last
        state, log = self.scratch / f"pass_{tag}.pt", self.scratch / f"pass_{tag}.jsonl"
        sig = {"rows": rows, "keep": self.keep, "ref_final": ref_final}
        segs = self.segments()
        with torch.no_grad():
            if state.exists():
                st = torch.load(state, weights_only=True)
                assert json.loads(st["sig"]) == json.loads(json.dumps(sig)), f"pass {tag}: the scratch state is another run's"
                xs, ref, start = st["x"], st["ref"], st["layer"] + 1
            else:
                if log.exists():
                    log.unlink()
                ref = [self.embed(s, None) for s in segs]
                xs = {n: (None if as_spec(r.get("w", {}).get("embed")) is None
                          else [self.embed(s, as_spec(r["w"]["embed"])) for s in segs]) for n, r in rows.items()}
                start = 0
            for li in range(start, last + 1):
                self.guard()
                t0 = time.time()
                self.f32.clear()
                self.qc.clear()
                S.trim()
                rec: dict = {"layer": li, "type": "deltanet" if self.dn[li] else "attention", "rows": {}, "quant": {}}
                if ref is not None and not (ref_final or any(x is None for x in xs.values())):
                    ref = None                                  # every row has left the reference stream
                ref_out = None
                if ref is not None:
                    self.row = None
                    ref_out = self.run_layer(li, ref)
                    rec["ref"] = round(time.time() - t0, 2)
                for n, r in rows.items():
                    if xs[n] is None and not self.touches(r, li):
                        continue                                # still equal to the reference stream
                    t1, q0 = time.time(), self.quant_s
                    self.row = r
                    xs[n] = self.run_layer(li, xs[n] if xs[n] is not None else ref)
                    self.row = None
                    rec["quant"][n] = round(self.quant_s - q0, 2)
                    rec["rows"][n] = round(time.time() - t1 - (self.quant_s - q0), 2)
                ref = ref_out
                torch.save({"layer": li, "sig": json.dumps(sig), "x": xs, "ref": ref}, str(state) + ".tmp")
                os.replace(str(state) + ".tmp", state)
                rec.update(seconds=round(time.time() - t0, 2), peak_rss_gib=round(S.peak_gib(), 3), load1=os.getloadavg()[0],
                           pid=os.getpid())
                with open(log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"pass {tag} layer {li} {rec['type']}: {rec['seconds']} s (ref {rec.get('ref')}, rows {rec['rows']}, "
                      f"quant {rec['quant']}) peak {rec['peak_rss_gib']} GiB", flush=True)
        self.f32.clear()
        self.qc.clear()
        out = {n: (x if x is not None else ref) for n, x in xs.items()}
        if ref is not None:
            out["__ref__"] = ref
        if last == L - 1:
            for n, x in out.items():
                if n != "__ref__" or ref_final:
                    torch.save(x, self.final_path(n))
            state.unlink()
        S.trim()
        return out

    # ---- scoring
    def selection(self) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
        """(row of the concatenated hidden state, gold token, category 0 prefix / 1 prompt / 2 output, task) per target."""
        P = self.P
        idx, gold = list(range(P - 1)), self.prefix[1:]
        cat, task, off = [0] * (P - 1), [-1] * (P - 1), P
        for t, n in enumerate(self.names):
            k = self.keep[n]
            idx += [P - 1] + list(range(off, off + k - 1))
            gold += self.rest[n][:k]
            cat += self.part[n][:k]
            task += [t] * k
            off += k
        return torch.tensor(idx), torch.tensor(gold), np.array(cat), np.array(task)

    def score(self, rows: Dict[str, dict], hidden: Callable[[str], List[torch.Tensor]], limit: Optional[int] = None,
              vocab: Optional[int] = None) -> Tuple[Dict[str, dict], dict]:
        """rows: name -> width set (its `hidden`: the row whose final hidden state it uses, default its own).
        Returns the per-row statistics and the timing."""
        eng, cfg = self.eng, self.cfg
        t0 = time.time()
        eng._kept.clear()
        eng.kept_bytes = 0
        self.f32.clear()
        self.qc.clear()
        S.trim()
        idx, gold, cat, task = self.selection()
        if limit:
            idx, gold, cat, task = idx[:limit], gold[:limit], cat[:limit], task[:limit]
        with torch.no_grad():
            gain = self.t_orig(-1, "model.norm.weight", True)

            def normed(name: str) -> torch.Tensor:
                return self.E.rms_norm_ref(torch.cat(hidden(name))[idx], gain, cfg.eps)
            W = eng.ckpt.get("lm_head.weight")[:vocab]
            specs = {as_spec(r.get("w", {}).get("head")) for r in rows.values()}
            heads: Dict[object, torch.Tensor] = {None: W.float()}
            for sp in sorted((s for s in specs if s is not None), key=str):
                heads[sp] = W.float().clone() if sp == "id" else self.qdq(W, *sp)
            del W
            S.trim()
            if vocab:
                gold = gold % vocab
            h_ref = normed("__ref__")
            h_row = {n: normed(r.get("hidden", n)) for n, r in rows.items()}
            t_head = time.time() - t0
            n_tok = len(idx)
            nll_ref = np.zeros(n_tok)
            acc = {n: {"nll": np.zeros(n_tok), "kl": np.zeros(n_tok), "top1": 0, "chg": np.zeros(n_tok, dtype=bool)} for n in rows}
            for c0 in range(0, n_tok, SCORE_CHUNK):
                sl = slice(c0, min(c0 + SCORE_CHUNK, n_tok))
                ref_l = h_ref[sl] @ heads[None].T
                for n, r in rows.items():
                    q_l = h_row[n][sl] @ heads[as_spec(r.get("w", {}).get("head"))].T
                    nr, nq, kl, ch = score_logits(ref_l, q_l, gold[sl])
                    nll_ref[sl] = nr.numpy()
                    acc[n]["nll"][sl], acc[n]["kl"][sl] = nq.numpy(), kl.numpy()
                    acc[n]["top1"] += int(ch.sum())
                    acc[n]["chg"][sl] = ch.numpy()
                    del q_l
                del ref_l
                self.guard()
        del heads
        S.trim()
        out: Dict[str, dict] = {}
        for n, a in acc.items():
            d = a["nll"] - nll_ref
            np.savez_compressed(self.scratch / f"tok_{n}.npz", dnll=d.astype(np.float32), kl=a["kl"].astype(np.float32),
                                nll_ref=nll_ref.astype(np.float32), cat=cat.astype(np.int8), task=task.astype(np.int8),
                                top1_changed=a["chg"])
            pre = cat == 0
            st = {"scored": int(n_tok), "top1_changed": a["top1"], "max_abs_delta_nll": float(np.abs(d).max()),
                  "prefix": {"n": int(pre.sum()), "delta_nll": float(d[pre].mean()) if pre.any() else None,
                             "kl": float(a["kl"][pre].mean()) if pre.any() else None},
                  "ref_nll": {"prefix": float(nll_ref[pre].mean()) if pre.any() else None,
                              "prompt": float(nll_ref[cat == 1].mean()) if (cat == 1).any() else None,
                              "output": float(nll_ref[cat == 2].mean()) if (cat == 2).any() else None}}
            for key, c in (("output", 2), ("prompt", 1)):
                m = cat == c
                st[key] = cluster_stats(d[m], a["kl"][m], task[m], self.names) if m.any() else None
            out[n] = st
        timing = {"seconds": round(time.time() - t0, 1), "head_setup_seconds": round(t_head, 1), "rows": len(rows),
                  "positions": int(n_tok), "peak_rss_gib": round(S.peak_gib(), 3)}
        return out, timing

    def resident_bytes(self, widths: Dict[str, tuple]) -> int:
        """The plan's resident set for a width set [calc]: every stored tensor but the experts' slots and the embedding
        (host), from the writer's own plan (tools/convert_q35.Model.table, max_len 32,768)."""
        spec = {c: {"bits": w[0], "group": w[1]} for c, w in widths.items()}
        table = self.C.Model(self.model_dir, spec, 32768, None).table()[0]
        return sum(v["nbytes"] for k, v in table.items() if not k.endswith(".experts") and not k.startswith("embed."))


# ---------------------------------------------------------------------------------------------- preflight
def own_peak(log: List[dict]) -> float:
    """A pass's peak RSS [GiB]: ru_maxrss is per process, so only the records this process wrote count (G517: a
    resumed pass reported the peak of the process that ran its first layers). No record of its own (every layer was
    finished by another process): this process's peak now."""
    own = [r["peak_rss_gib"] for r in log if r.get("pid") == os.getpid()]
    return max(own) if own else round(S.peak_gib(), 3)


def pass_cost(log: List[dict]) -> dict:
    """Per layer type, from a pass's log: the mean seconds of the reference, of a row's pass and of the quantisation."""
    out = {}
    for ty in ("deltanet", "attention"):
        recs = [r for r in log if r["type"] == ty]
        if not recs:
            continue
        rows = [v for r in recs for v in r["rows"].values()]
        out[ty] = {"layers": len(recs), "ref": float(np.mean([r["ref"] for r in recs if "ref" in r] or [0.0])),
                   "row": float(np.mean(rows)), "quant_all_default": float(np.mean([sum(r["quant"].values()) for r in recs])),
                   "overhead": float(np.mean([r["seconds"] - r.get("ref", 0.0) - sum(r["rows"].values()) - sum(r["quant"].values()) for r in recs]))}
    return out


def predict(cost: dict, score_row_s: float, score_setup_s: float, n_dn: int, n_att: int, done_s: float = 0.0,
            passes: Optional[List[str]] = None) -> dict:
    """Wall time per row and per pass [calc from the measured slice]. quant: the all-default set's quantisation per
    layer stands for any pass that quantises the experts once (B: g64, D: the chosen set) [estimate]; pass C is costed
    at its worst case (10 W8 rows + embed f16 + 2 outlier rows, no expert quantisation: 5% of it for the mixers)."""
    def layers(key: str, k: float = 1.0) -> float:
        return k * (n_dn * cost["deltanet"][key] + n_att * cost["attention"][key])
    row, quant, over = layers("row"), layers("quant_all_default"), layers("overhead")
    ref = layers("ref")
    per = {"A": {"streams": 2, "s": ref + 2 * row + quant + over + score_setup_s + 4 * score_row_s},
           "B": {"streams": 11, "s": 11 * row + quant + 3 * over + score_setup_s + 12 * score_row_s},
           "C_worst": {"streams": 12, "s": 12 * row + 0.05 * quant + 3 * over + 1.5 * score_setup_s + 14 * score_row_s},
           "D": {"streams": 1, "s": row + quant + over + score_setup_s + 2 * score_row_s}}
    todo = passes or list(per)
    total = done_s + sum(per[p]["s"] for p in todo)
    return {"label": "calc from the measured slice; quantisation of later passes and pass C's row count are estimates",
            "seconds_per_row": {"layer_pass": round(row), "scoring": round(score_row_s), "row_total": round(row + score_row_s),
                                "expert_quantisation_once_per_pass": round(quant), "reference_pass": round(ref)},
            "seconds_per_pass": {p: round(per[p]["s"]) for p in per}, "passes_counted": todo,
            "seconds_done": round(done_s), "seconds_total": round(total), "hours_total": round(total / 3600, 2),
            "budget_hours": BUDGET_H, "within_budget": total <= BUDGET_H * 3600}


def rows_A(st: Study) -> Dict[str, dict]:
    d = st.default
    return {"all_default": {"w": {c: list(w) for c, w in d.items()}},
            "experts_W4g128": {"w": {"experts": list(W4)}}}


def cmd_preflight(seqs_path: str, model_dir: str, scratch: Path) -> int:
    out: dict = {"what": "S2 preflight: the scoring path on a 200-token slice of the real model (4 layers), then a timed "
                         "slice of pass A (layers 0-3, the full fit sample)", "label": "measured"}
    seqs = json.loads(Path(seqs_path).read_text())["sequences"]
    # ---- (1) 200 tokens: a 120-token prefix and two 40-token tasks, 4 layers (both mixer types), the truncated
    # model's head: not a model NLL, a check that the path is exact (identity) and sensitive (the default widths)
    P = seqs[FIT[0]]["prefix_tokens"]
    small = {"prefix": seqs[FIT[0]]["ids"][:120],
             "tasks": {n: {"ids": seqs[n]["ids"][P:P + 40], "part": seqs[n]["part"][P:P + 40]} for n in FIT[:2]}}
    st = Study(seqs_path, model_dir, scratch / "slice", small)
    for f in (scratch / "slice").glob("pass_*"):
        f.unlink()
    ident = {"w": {c: "id" for c in st.default}}
    rows = {"identity": ident, "all_default": rows_A(st)["all_default"]}
    t0 = time.time()
    xs = st.run_pass("slice", rows, ref_final=True, last=3)
    res, timing = st.score(rows, lambda n: xs[n])
    with torch.no_grad():  # the split stream against the whole sequence in one piece (task 0), fp32 reference
        whole = st.embed(st.prefix + st.rest[st.names[0]], None)
        for li in range(4):
            st.f32.clear()
            whole = st.eng.layer(li, whole, 0)
        split = torch.cat([xs["__ref__"][0], xs["__ref__"][1]])
        W0 = st._raw(0, "linear_attn.in_proj_z.weight")
        writer_equal = all(torch.equal(st.qdq(W0, *c), st.Q.dequantize_weight(*st.C.quantize_rows(W0, *c, rows=1024), *c).t())
                           for c in (W4, W4G64, W8))
    idn, dfl = res["identity"], res["all_default"]
    out["slice"] = {
        "tokens": 200, "layers": 4, "scored": idn["scored"], "seconds": round(time.time() - t0, 1),
        "identity": {"max_abs_delta_nll": idn["max_abs_delta_nll"], "kl_output": idn["output"]["kl_pooled"],
                     "kl_prompt": idn["prompt"]["kl_pooled"], "kl_prefix": idn["prefix"]["kl"], "top1_changed": idn["top1_changed"]},
        "all_default": {"delta_nll_output_pooled": dfl["output"]["pooled"], "delta_nll_prefix": dfl["prefix"]["delta_nll"],
                        "kl_output": dfl["output"]["kl_pooled"], "kl_prefix": dfl["prefix"]["kl"], "top1_changed": dfl["top1_changed"]},
        "split_stream_vs_whole_max_abs_diff": float((split - whole).abs().max()), "hidden_max_abs": float(whole.abs().max()),
        "quantiser_equals_writer": writer_equal}
    ok = (idn["max_abs_delta_nll"] == 0.0 and idn["output"]["kl_pooled"] == 0.0 and idn["prefix"]["kl"] == 0.0
          and dfl["output"]["kl_pooled"] > 0 and dfl["prefix"]["kl"] > 0 and writer_equal
          and out["slice"]["split_stream_vs_whole_max_abs_diff"] <= 1e-4 * out["slice"]["hidden_max_abs"])
    out["slice"]["pass"] = bool(ok)
    print(json.dumps(out["slice"], indent=1), flush=True)
    (HERE / "q35_s2_preflight.json").write_text(json.dumps(out, indent=1) + "\n")
    if not ok:
        return 1
    st.eng._t = st.t_orig  # type: ignore[method-assign]
    del st, xs
    S.trim()
    # ---- (2) the timed slice: pass A's first four layers on the full fit sample (kept: the run resumes from them),
    # and the head on 512 positions for two rows
    st = Study(seqs_path, model_dir, scratch)
    rows = rows_A(st)
    xs = st.run_pass("A", rows, ref_final=True, last=3)
    log = [json.loads(line) for line in open(scratch / "pass_A.jsonl")][:4]
    _, timing = st.score(rows, lambda n: xs[n], limit=512)
    cost = pass_cost(log)
    scored = len(st.selection()[0])
    per_pos = (timing["seconds"] - timing["head_setup_seconds"]) / (512 * (len(rows) + 0.5))  # the reference product: half a row
    n_dn = sum(st.dn)
    pred = predict(cost, per_pos * scored, timing["head_setup_seconds"], n_dn, st.cfg.layers - n_dn)
    out["timed_slice"] = {"tokens_run_per_row": st.P + sum(st.keep.values()), "scored_per_row": scored,
                          "layers": log, "cost_per_layer_type": cost, "scoring_512": timing,
                          "seconds_per_scored_position_per_row": per_pos, "peak_rss_gib": round(S.peak_gib(), 3)}
    pred["written"] = "before the long run, from q35_s2_preflight.json's timed slice"
    pred["peak_rss_gib_predicted"] = "at most 12 (a layer: bf16 experts 1.6 + their fp32 cast 3.2 + one dequantised set 3.2 + streams; " \
                                     "scoring: head fp32 2.0 + one or two quantised heads 2.0 each + chunk temporaries 1.5) [calc]"
    (HERE / "q35_s2_preflight.json").write_text(json.dumps(out, indent=1) + "\n")
    (HERE / "q35_s2_prediction.json").write_text(json.dumps(pred, indent=1) + "\n")
    print(json.dumps(pred, indent=1), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------- the run
def cmd_run(seqs_path: str, model_dir: str, scratch: Path) -> int:
    path = HERE / "q35_s2_results.json"
    st = Study(seqs_path, model_dir, scratch)
    res = json.loads(path.read_text()) if path.exists() else {
        "what": "S2: paired delta-NLL (nats per token) and KL of each width set against the fp32 oracle, fit tasks",
        "label": "measured", "model": Path(model_dir).name, "fit": list(FIT), "held_out": list(HELD_OUT),
        "tokens": {"prefix": st.P, "tasks": {n: len(st.rest[n]) for n in st.names}}, "frac": 1.0,
        "rows": {}, "specs": {}, "passes": {}, "decisions": {}}
    L, n_dn = st.cfg.layers, sum(st.dn)

    def save() -> None:
        res["peak_rss_gib"] = max(res.get("peak_rss_gib", 0.0), round(S.peak_gib(), 3))
        path.with_suffix(".tmp").write_text(json.dumps(res, indent=1) + "\n")
        os.replace(path.with_suffix(".tmp"), path)

    def apply_frac() -> None:
        for n in st.names:
            st.keep[n] = math.ceil(res["frac"] * len(st.rest[n]))
    apply_frac()

    def do(tag: str, layer_rows: Dict[str, dict], head_rows: Dict[str, dict], ref_final: bool = False) -> None:
        """One pass and its scoring; rows already in the results are skipped."""
        rows = {**layer_rows, **head_rows}
        todo = [n for n in rows if n not in res["rows"]]
        if not todo:
            return
        t0 = time.time()
        need = {n: r for n, r in layer_rows.items() if not st.final_path(n).exists()}
        if need or (ref_final and not st.final_path("__ref__").exists()):
            assert len(need) == len(layer_rows), f"pass {tag}: some of its rows are finished and some are not"
            st.run_pass(tag, layer_rows, ref_final)
        log = [json.loads(line) for line in open(scratch / f"pass_{tag}.jsonl")]
        scored, timing = st.score({n: rows[n] for n in todo}, st.load_final)
        for n in todo:
            res["rows"][n], res["specs"][n] = scored[n], rows[n]
        res["passes"][tag] = {
            "rows": list(rows), "pass_seconds": round(sum(r["seconds"] for r in log), 1), "scoring": timing,
            "wall_seconds_this_invocation": round(time.time() - t0, 1), "cost_per_layer_type": pass_cost(log),
            "quant_seconds": round(sum(sum(r["quant"].values()) for r in log), 1),
            "load1_max": max(r["load1"] for r in log), "peak_rss_gib": own_peak(log),
            "peak_rss_gib_any_process": max(r["peak_rss_gib"] for r in log)}
        save()

    def out(n: str) -> dict:
        return res["rows"][n]["output"]

    def spent() -> float:
        return sum(p["pass_seconds"] + p["scoring"]["seconds"] for p in res["passes"].values())

    # ---- A: the reference, the all-default set, the experts alone; the head alone on the reference stream
    A = rows_A(st)
    head_w4 = {"head_W4g128": {"w": {"head": list(W4)}, "hidden": "__ref__"}}
    do("A", A, head_w4, ref_final=True)
    dec = res["decisions"]
    dec["stop_rule"] = {"all_default_upper_ci": out("all_default")["ci95_t"][1], "threshold": STOP_NATS,
                        "stop": out("all_default")["ci95_t"][1] < STOP_NATS}
    # the re-prediction from pass A's measured cost, pass C at its worst case
    if "reprediction" not in dec:
        pa = res["passes"]["A"]
        per_row_score = (pa["scoring"]["seconds"] - pa["scoring"]["head_setup_seconds"]) / 3.5
        pre = json.loads((HERE / "q35_s2_preflight.json").read_text())["timed_slice"] if (HERE / "q35_s2_preflight.json").exists() else None
        pre_s = sum(r["seconds"] for r in pre["layers"]) + pre["scoring_512"]["seconds"] if pre else 0.0
        rp = predict(pa["cost_per_layer_type"], per_row_score, pa["scoring"]["head_setup_seconds"], n_dn, L - n_dn,
                     done_s=spent(), passes=[] if dec["stop_rule"]["stop"] else ["B", "C_worst", "D"])
        rp["note"] = "seconds_done counts pass A whole (its first four layers ran in the preflight)"
        rp["preflight_other_seconds"] = round(pre_s - sum(r["seconds"] for r in pre["layers"]), 1) if pre else None
        if not rp["within_budget"]:
            left = BUDGET_H * 3600 - rp["seconds_done"]
            frac = math.floor(max(left, 0.0) / (rp["seconds_total"] - rp["seconds_done"]) * 20) / 20
            rp["token_cut_frac"] = frac
            if frac < 0.25:
                dec["reprediction"] = rp
                save()
                raise SystemExit(f"the rest does not fit {BUDGET_H} h even at a quarter of the tokens: {rp}")
            res["frac"] = frac
            apply_frac()
            res["rows_before_cut"] = res.pop("rows")
            res["rows"] = {}
            dec["reprediction"] = rp
            do("A", A, head_w4, ref_final=True)  # rescored on the kept tokens from the stored final states
            dec["stop_rule"] = {"all_default_upper_ci": out("all_default")["ci95_t"][1], "threshold": STOP_NATS,
                                "stop": out("all_default")["ci95_t"][1] < STOP_NATS, "after_cut": True}
        dec["reprediction"] = rp
        save()
        print("re-prediction:", json.dumps(dec["reprediction"]), flush=True)
    default = {c: list(w) for c, w in st.default.items()}
    singles = {c: f"{c}_W4g128" for c in ("experts", "head") + ORDER_B}
    singles["embed"] = "embed_W8g128"
    if dec["stop_rule"]["stop"]:
        dec["chosen"] = {"widths": default, "row": "all_default", "note": "the stop rule: nothing else runs"}
        dec["additivity"] = {"note": "only the experts and the head were run alone",
                             "sum_of_run_classes": out("experts_W4g128")["mean_of_tasks"] + out("head_W4g128")["mean_of_tasks"],
                             "chosen": out("all_default")["mean_of_tasks"]}
        dec["chosen"]["resident_bytes"] = st.resident_bytes(st.default)
        save()
        return 0

    # ---- B: experts g64 and every other class alone at its default width
    B = {"experts_W4g64": {"w": {"experts": list(W4G64)}}}
    B.update({f"{c}_W4g128": {"w": {c: list(W4)}} for c in ORDER_B})
    B["embed_W8g128"] = {"w": {"embed": default["embed"]}}
    do("B", B, {})
    R = float(np.median([out(n)["half_width"] for n in singles.values()]))
    T = max(STOP_NATS, R)
    dec["threshold"] = {"resolvable_effect_R": R, "T": T, "five_clusters_resolve_0.01": R <= STOP_NATS,
                        "half_widths": {n: out(n)["half_width"] for n in singles.values()}}

    def trips(n: str) -> bool:
        return out(n)["ci95_t"][1] > T and out(n)["mean_of_tasks"] > 0
    tripped = [c for c in RESIDENT if trips(singles[c])]
    dec["tripped"] = {"resident": tripped, "experts": trips(singles["experts"]), "embed": trips(singles["embed"]),
                      "upper_over_T_with_mean_not_positive": [c for c, n in singles.items()
                                                              if out(n)["ci95_t"][1] > T and out(n)["mean_of_tasks"] <= 0]}
    save()

    # ---- C: W8 where W4 tripped; the single-outlier-layer rows
    C_layer = {f"{c}_W8g128": {"w": {c: list(W8)}} for c in tripped if c != "head"}
    for c, li in OUTLIER.items():
        if c in tripped:
            C_layer[f"{c}_W4g128_L{li}W8"] = {"w": {c: list(W4)}, "layer_w": {c: {str(li): list(W8)}}}
    if dec["tripped"]["embed"]:
        C_layer["embed_f16"] = {"w": {"embed": "f16"}}
    C_head = {"head_W8g128": {"w": {"head": list(W8)}, "hidden": "__ref__"}} if "head" in tripped else {}
    if C_layer or C_head:
        do("C", C_layer, C_head)

    def removes_half(n4: str, n8: str) -> bool:
        return out(n8)["mean_of_tasks"] < 0.5 * out(n4)["mean_of_tasks"]
    chosen = dict(default)
    for c in tripped:
        if removes_half(singles[c], f"{c}_W8g128"):
            chosen[c] = list(W8)
    if dec["tripped"]["experts"] and removes_half(singles["experts"], "experts_W4g64"):
        chosen["experts"] = list(W4G64)
    chosen_embed_f16 = dec["tripped"]["embed"] and removes_half(singles["embed"], "embed_f16")
    dec["outlier_rows"] = {c: {"row": f"{c}_W4g128_L{li}W8", "upper_ci": out(f"{c}_W4g128_L{li}W8")["ci95_t"][1],
                               "passes_where_W4_fails": out(f"{c}_W4g128_L{li}W8")["ci95_t"][1] <= T}
                           for c, li in OUTLIER.items() if c in tripped}
    # ---- D: the chosen set as one row; the additivity check against the sum of its classes alone
    spec = {"w": {**chosen, **({"embed": "f16"} if chosen_embed_f16 else {})}}
    if chosen == default and not chosen_embed_f16:
        row = "all_default"
    else:
        row = "chosen"
        do("D", {"chosen": spec}, {})
    parts = {c: (singles[c] if chosen[c] == default[c] else "experts_W4g64" if c == "experts" else f"{c}_W8g128") for c in singles}
    if chosen_embed_f16:
        parts["embed"] = "embed_f16"
    total = sum(out(n)["mean_of_tasks"] for n in parts.values())
    dec["chosen"] = {"widths": spec["w"], "row": row, "delta_nll_output": out(row)["mean_of_tasks"], "ci95_t": out(row)["ci95_t"],
                     "kl_output": out(row)["kl_pooled"],
                     "resident_bytes": st.resident_bytes({c: tuple(w) for c, w in chosen.items()}),
                     "resident_bytes_default": st.resident_bytes(st.default)}
    dec["additivity"] = {"rows": parts, "sum_of_classes": total, "chosen": out(row)["mean_of_tasks"],
                         "ratio": out(row)["mean_of_tasks"] / total if total else None,
                         "per_task": {t: {"sum": sum(out(n)["task_means"][t] for n in parts.values()),
                                          "chosen": out(row)["task_means"][t]} for t in st.names},
                         "kl_sum_of_classes": sum(out(n)["kl_pooled"] for n in parts.values())}
    if row != "all_default":  # the same check for the all-default set
        s0 = sum(out(n)["mean_of_tasks"] for n in singles.values())
        dec["additivity_all_default"] = {"sum_of_classes": s0, "set": out("all_default")["mean_of_tasks"],
                                         "ratio": out("all_default")["mean_of_tasks"] / s0 if s0 else None}
    res["seconds_total"] = round(spent(), 1)
    save()
    print(json.dumps(dec, indent=1), flush=True)
    return 0


def main() -> int:
    cmd = sys.argv[1]
    if cmd == "unit":
        return cmd_unit()
    seqs_path, model_dir, scratch = sys.argv[2], os.path.abspath(sys.argv[3]), Path(sys.argv[4])
    if cmd == "preflight":
        return cmd_preflight(seqs_path, model_dir, scratch)
    if cmd == "run":
        return cmd_run(seqs_path, model_dir, scratch)
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    sys.exit(main())
