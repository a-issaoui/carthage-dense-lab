#!/usr/bin/env python3
"""N35 KAT stage 2, sensitivity stages S0 and S1 (research/n5/plans/2026-11-17_kat_stage2_format_converter.md,
section 3): weight error and branch-output error per tensor class, CPU only, no model output scored against a gate.

    CUDA_VISIBLE_DEVICES="" python3 -P q35_sens.py run SEQS.json MODEL_DIR SCRATCH_DIR [LAST_LAYER]
    python3 -P q35_sens.py table SCRATCH_DIR OUT_DIR

run: one pass over the layers, resumable (SCRATCH_DIR/layers.jsonl + stream.pt hold what is done); LAST_LAYER stops
after that layer (the timing preflight). After the last layer: the head and the embedding (SCRATCH_DIR/ends.json).
table: SCRATCH_DIR's records -> OUT_DIR/sens_layers.json (every record) and OUT_DIR/sens_summary.json (per class).
Threads: Q35_THREADS (default 8).

S0, relative Frobenius error |Wq - W|_F / |W|_F with the shared quantiser (runtime.qlinear.quantize_weight then
dequantize_weight, in row chunks: a group lies along one row, tools/convert_q35.quantize_rows), at W4 g128 (the
default), W4 g64, W8 g128, W8 g64. W4 has offsets, W8 is symmetric: the quantiser has no other form (G508), so the
plan's symmetric W4 column is not measured. Scope: every resident quantised tensor; the experts at W4 g128 on
every expert the sample routes to (the S1 pass needs them anyway; g64 on the detail layers, layer % 5 == 0, where
the per-part S1 passes also run), at W8 on 16 experts per layer
(expert (16 j + layer) mod 256, j = 0 .. 15: 640 of 10,240). CLIP_SEARCH (the plan's section 7) on layer 0 only, W4 g128.

S1, branch-output error on real inputs. The fp32 FloatOracle runs the sample layer by layer (the reference stream);
at each layer the same layer is run again on the same reference input with ONE class replaced by its dequantised
weights. Error = |branch_q - branch_ref|_F / |branch_ref|_F over the scored tokens, the branch being the mixer's
contribution (x_mid - x_in) for mixer classes and the MLP's (x_out - x_mid) for the shared expert and the experts.
Also given relative to the residual stream |x_out|_F. Errors do not propagate to later layers: that is S2.
The oracle's own code computes every branch (no second copy of the math): its `_t` is wrapped to substitute weights,
runtime.engine.rms_norm_ref is wrapped to read x_mid (and to stop a pass after the mixer), deltanet_mix is wrapped to
replay the reference mixer output in the MLP passes of a DeltaNet layer. The engine file is not edited.
Sample: seqs10.json `validate` whole (3,224 tokens) + `median` up to 872 tokens past the shared 1,238-token prefix:
5,334 tokens run, 4,096 scored, the prefix scored once.
Head: logits of the final hidden state at every 8th scored position (512), head-only quantised: relative logit error,
KL(ref || q), top-1 changes and the next-token NLL difference. Embedding: the rows of the scored tokens.
"""
import gc
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

REPO = Path(__file__).resolve().parents[5]
RSS_CAP_GIB = 11.5      # the study's bound is 12 GB peak: the run stops itself below it
MIN_FREE_GB = 40.0      # of the scratch filesystem
CFGS = ((4, 128), (4, 64), (8, 128), (8, 64))  # S0; S1 runs the first three
S1_CFGS = CFGS[:3]
EXPERT_W4 = ((4, 128), (4, 64))
SAMPLE = (("validate", None), ("median", 872))  # (task, scored tokens past the shared prefix; None: the whole)
HEAD_EVERY = 8
CHUNK = 1 << 23         # weights quantised at a time: working memory only, the bytes are equal
PARTS = ("gate", "up", "down")
# the per-part passes (dn_qkv's q / k / v rows, the shared expert's and the experts' gate / up / down alone) and the
# experts at g64 run on every DETAIL_EVERY-th layer only (0, 5, .. 35: six DeltaNet and two attention layers): the
# time budget; the classes themselves are measured on every layer
DETAIL_EVERY = 5


def tag(c: Tuple[int, int]) -> str:
    return f"W{c[0]}g{c[1]}"


def peak_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def trim() -> None:
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


class Stop(Exception):
    """Raised inside a layer pass once the mixer's output is read."""


class Hooks:
    """runtime.engine's module attributes wrapped at run time: what the oracle's layer computes is what is read."""

    def __init__(self, E, hidden: int) -> None:  # noqa: ANN001 - the engine module
        self.E, self.hidden = E, hidden
        self.rms0, self.mix0, self.route0 = E.rms_norm_ref, E.deltanet_mix, E.moe_route_ref
        E.rms_norm_ref, E.deltanet_mix, E.moe_route_ref = self.rms, self.mix, self.route
        self.calls, self.stop, self.replay = 0, False, None
        self.x_mid: Optional[torch.Tensor] = None
        self.mix_out: Optional[torch.Tensor] = None
        self.idx: Optional[torch.Tensor] = None

    def arm(self, stop: bool = False, replay: Optional[torch.Tensor] = None) -> None:
        self.calls, self.stop, self.replay, self.x_mid = 0, stop, replay, None

    def rms(self, x, w, eps):  # noqa: ANN001, ANN201
        if x.dim() == 2 and x.shape[1] == self.hidden:  # the layer's two norms: input, then post-mixer
            self.calls += 1
            if self.calls == 2:
                self.x_mid = x
                if self.stop:
                    raise Stop
        return self.rms0(x, w, eps)

    def mix(self, P, h, S, conv, cfg):  # noqa: ANN001, ANN201
        if self.replay is not None:
            return self.replay
        self.mix_out = self.mix0(P, h, S, conv, cfg)
        return self.mix_out

    def route(self, h, router, k, norm, scale=1.0):  # noqa: ANN001, ANN201
        idx, w = self.route0(h, router, k, norm, scale)
        self.idx = idx
        return idx, w


def setup():  # noqa: ANN201
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only: run with CUDA_VISIBLE_DEVICES=''"
    torch.set_num_threads(int(os.environ.get("Q35_THREADS", "8")))
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "tools"))
    import convert_q35 as C
    import runtime.engine as E
    import runtime.qlinear as Q
    assert not torch.cuda.is_available()
    return E, Q, C


def make_qdq(Q):  # noqa: ANN001, ANN201
    def qdq(W: torch.Tensor, bits: int, group: int) -> torch.Tensor:
        """The fp32 weight [N, K] the kernel would compute with."""
        N, K = W.shape
        rows = max(1, CHUNK // K)
        out = torch.empty(N, K, dtype=torch.float32)
        for n0 in range(0, N, rows):
            qw, sc, off = Q.quantize_weight(W[n0:n0 + rows], bits, group)
            out[n0:n0 + rows] = Q.dequantize_weight(qw, sc, off, bits, group).t()
        return out
    return qdq


def sq(t: torch.Tensor) -> float:
    return float(t.double().pow(2).sum())


def rel(Wq: torch.Tensor, W: torch.Tensor) -> float:
    """Relative Frobenius error, in row chunks (no full-size temporaries)."""
    e = n = 0.0
    rows = max(1, CHUNK // W.shape[1])
    for n0 in range(0, W.shape[0], rows):
        w = W[n0:n0 + rows].float()
        e += sq(Wq[n0:n0 + rows] - w)
        n += sq(w)
    return (e / n) ** 0.5 if n else 0.0


def load_sample(seqs_path: str) -> List[dict]:
    seqs = json.load(open(seqs_path))["sequences"]
    limit = int(os.environ.get("Q35_SENS_LIMIT", "0"))  # the dry run: a few tokens through the whole procedure
    if limit:
        ids = seqs[SAMPLE[0][0]]["ids"]
        return [{"task": "dry-a", "ids": list(ids[:limit]), "score_from": 0},
                {"task": "dry-b", "ids": list(ids[:2 * limit]), "score_from": limit}]
    out, prefix_done = [], False
    for name, extra in SAMPLE:
        s = seqs[name]
        p = s["prefix_tokens"]
        ids = s["ids"] if extra is None else s["ids"][:p + extra]
        out.append({"task": name, "ids": list(ids), "score_from": p if prefix_done else 0})
        prefix_done = True
    return out


def cmd_run(seqs_path: str, model_dir: str, scratch: Path, last: Optional[int]) -> int:
    E, Q, C = setup()
    qdq = make_qdq(Q)
    scratch.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(scratch).free / 1e9
    if free < MIN_FREE_GB:
        raise SystemExit(f"{free:.1f} GB free under the scratch directory, below {MIN_FREE_GB}")
    sample = load_sample(seqs_path)
    n_max = max(len(s["ids"]) for s in sample)
    eng = E.FloatOracle(model_dir, dtype=torch.float32, max_len=n_max, device="cpu", ram_budget_mb=1)
    cfg = eng.cfg
    H, D, heads = cfg.hidden, cfg.head_dim, cfg.heads
    kd = cfg.dn_key_heads * cfg.dn_key_dim
    dn = cfg.deltanet_layers or (False,) * cfg.layers
    last = cfg.layers - 1 if last is None else last
    hooks = Hooks(E, H)
    override: Dict[str, torch.Tensor] = {}
    t_orig = eng._t

    def t_sub(li: int, name: str, gain: bool = False) -> torch.Tensor:
        o = override.get(name)
        return o if o is not None else t_orig(li, name, gain)
    eng._t = t_sub  # type: ignore[method-assign]

    log, state = scratch / "layers.jsonl", scratch / "stream.pt"
    done = [json.loads(line) for line in open(log)] if log.exists() else []
    with torch.no_grad():
        if done:
            st = torch.load(state, weights_only=True)
            assert st["layer"] == done[-1]["layer"] and st["ids"] == [s["ids"] for s in sample], "scratch of another run"
            xs = st["x"]
        else:
            xs = [eng.ckpt.get("model.embed_tokens.weight", rows=s["ids"]).to(torch.float32) for s in sample]
        masks = [slice(s["score_from"], len(s["ids"])) for s in sample]
        scored = sum(len(s["ids"]) - s["score_from"] for s in sample)

        def passes(li: int, ref: List[dict], branch: str) -> Dict[str, float]:
            """Layer li on every sequence with the current override; the branch's error sums over scored tokens."""
            e = 0.0
            for x, m, r in zip(xs, masks, ref, strict=True):
                if branch == "mixer":
                    hooks.arm(stop=True)
                    try:
                        eng.layer(li, x, 0)
                        raise AssertionError("the pass did not stop after the mixer")
                    except Stop:
                        pass
                    e += sq(hooks.x_mid[m] - r["mid"][m])
                else:
                    hooks.arm(replay=r["mix"] if dn[li] else None)
                    e += sq(eng.layer(li, x, 0)[m] - r["out"][m])
            hooks.arm()
            b = sum(r[branch + "2"] for r in ref)
            return {"err2": e, "rel_branch": (e / b) ** 0.5, "rel_stream": (e / sum(r["out2"] for r in ref)) ** 0.5}

        for li in range(len(done), last + 1):
            t0 = time.time()
            detail = li % DETAIL_EVERY == 0
            rec: dict = {"layer": li, "type": "deltanet" if dn[li] else "attention", "detail": detail, "s0": {}, "s1": {}}
            # ---- the reference pass: x_mid, the mixer's output (DeltaNet), the routing, the output
            ref, routed = [], set()
            for x, m in zip(xs, masks, strict=True):
                hooks.arm()
                out = eng.layer(li, x, 0)
                mid = hooks.x_mid
                assert mid is not None and hooks.idx is not None
                routed |= set(hooks.idx.unique().tolist())
                ref.append({"mid": mid, "out": out, "mix": hooks.mix_out if dn[li] else None,
                            "mixer2": sq((mid - x)[m]), "mlp2": sq((out - mid)[m]), "out2": sq(out[m])})
            rec["norms"] = {k: sum(r[k] for r in ref) for k in ("mixer2", "mlp2", "out2")}
            rec["routed_experts"] = len(routed)
            t_ref = time.time() - t0
            kept = eng._kept[li]  # the layer's weights in their stored dtype

            def one(name: str, src: str, parts: Optional[Dict[str, slice]] = None, branch: str = "mixer",
                    view=None, li=li, rec=rec, ref=ref, kept=kept, detail=detail) -> None:  # noqa: ANN001
                """A resident matrix: S0 at every width; S1 with it (and each of its row parts) quantised alone.
                view: reshapes [N, K] so that `parts` slices select rows (the per-head q / gate split)."""
                W = kept[src]
                Wf = W.float()
                for c in CFGS:
                    Wq = qdq(W, *c)
                    rec["s0"].setdefault(name, {})[tag(c)] = rel(Wq, W)
                    vq, vf = (Wq, Wf) if view is None else (view(Wq), view(Wf))
                    for pn, sl in (parts or {}).items():
                        rec["s0"].setdefault(pn, {})[tag(c)] = (sq(vq[sl] - vf[sl]) / sq(vf[sl])) ** 0.5
                    if c not in S1_CFGS:
                        continue
                    todo = {name: None} if parts is None else dict(parts)
                    if parts is not None and view is None:
                        todo[name] = None
                    for pn, sl in todo.items():
                        if sl is not None and view is None and (c != CFGS[0] or not detail):
                            continue  # the row parts of dn_qkv: at the default width, on the detail layers
                        if sl is None:
                            override[src] = Wq
                        else:
                            mixed = Wf.clone()
                            (mixed if view is None else view(mixed))[sl] = vq[sl]
                            override[src] = mixed
                        rec["s1"].setdefault(pn, {})[tag(c)] = passes(li, ref, branch)
                        override.clear()

            if li == 0:  # the chunked quantise-dequantise here against the writer's quantize_rows, on a real tensor
                W0 = kept["linear_attn.in_proj_z.weight"]
                rec["qdq_equals_writer"] = all(torch.equal(
                    qdq(W0, *c), Q.dequantize_weight(*C.quantize_rows(W0, *c, rows=1024), *c).t()) for c in CFGS)
                assert rec["qdq_equals_writer"]
            if dn[li]:
                one("dn_qkv", "linear_attn.in_proj_qkv.weight",
                    {"dn_qkv.q": slice(0, kd), "dn_qkv.k": slice(kd, 2 * kd), "dn_qkv.v": slice(2 * kd, None)})
                one("dn_z", "linear_attn.in_proj_z.weight")
                one("dn_out", "linear_attn.out_proj.weight")
            else:
                def per_head(t: torch.Tensor) -> torch.Tensor:  # [heads, query | gate, D, K] -> rows by kind
                    return t.view(heads, 2, D, t.shape[1]).transpose(0, 1)
                one("q_proj", "self_attn.q_proj.weight", {"q": slice(0, 1), "q_gate": slice(1, 2)}, view=per_head)
                for nm in ("k", "v", "o"):
                    one(nm, f"self_attn.{nm}_proj.weight")
            t_mix = time.time() - t0 - t_ref

            # ---- the shared expert: per part S0; S1 as a class, and per part at the default width
            for c in CFGS:
                q3 = {m: qdq(kept[f"mlp.shared_expert.{m}_proj.weight"], *c) for m in PARTS}
                for m in PARTS:
                    rec["s0"].setdefault(f"sh_{m}", {})[tag(c)] = rel(q3[m], kept[f"mlp.shared_expert.{m}_proj.weight"])
                if c in S1_CFGS:
                    override.update({f"mlp.shared_expert.{m}_proj.weight": q3[m] for m in PARTS})
                    rec["s1"].setdefault("shared", {})[tag(c)] = passes(li, ref, "mlp")
                    override.clear()
                if c == CFGS[0] and detail:
                    for m in PARTS:
                        override[f"mlp.shared_expert.{m}_proj.weight"] = q3[m]
                        rec["s1"].setdefault(f"sh_{m}", {})[tag(c)] = passes(li, ref, "mlp")
                        override.clear()
            t_sh = time.time() - t0 - t_ref - t_mix

            # ---- the experts: every routed one at W4 (S0 per part, S1 as a class and per part at the default width)
            order = sorted(routed)
            rec["s0_experts"] = {}
            for c in (EXPERT_W4 if detail else EXPERT_W4[:1]):
                st0: Dict[str, dict] = {}
                held: Dict[str, torch.Tensor] = {}
                for m in PARTS:
                    names = [f"mlp.experts.{e}.{m}_proj.weight" for e in order]
                    W = torch.cat([kept[n] for n in names])       # rows stacked: the quantiser is row-exact
                    Wq = qdq(W, *c)
                    n = kept[names[0]].shape[0]
                    r = [(sq(Wq[i * n:(i + 1) * n] - W[i * n:(i + 1) * n].float()),
                          sq(W[i * n:(i + 1) * n].float())) for i in range(len(order))]
                    each = sorted((a / b) ** 0.5 for a, b in r)
                    worst = max(range(len(order)), key=lambda i: r[i][0] / r[i][1])
                    st0[m] = {"n": len(order), "pooled": (sum(a for a, _ in r) / sum(b for _, b in r)) ** 0.5,
                              "median": each[len(each) // 2], "max": each[-1], "min": each[0], "worst_expert": order[worst]}
                    for i, nm in enumerate(names):
                        held[nm] = Wq[i * n:(i + 1) * n]
                    del W
                rec["s0_experts"][tag(c)] = st0
                override.update(held)
                rec["s1"].setdefault("experts", {})[tag(c)] = passes(li, ref, "mlp")
                override.clear()
                if c == CFGS[0] and detail:
                    for m in PARTS:
                        override.update({k: v for k, v in held.items() if f".{m}_proj." in k})
                        rec["s1"].setdefault(f"experts.{m}", {})[tag(c)] = passes(li, ref, "mlp")
                        override.clear()
                del held
                trim()
            # W8 (S0 only) and, on layer 0, CLIP_SEARCH: the fixed 16-expert sample
            pick = [(16 * j + li) % cfg.num_experts for j in range(16)]
            rec["expert_sample"] = pick

            def sample_s0(cs, li=li, pick=pick) -> Dict[str, dict]:  # noqa: ANN001
                out: Dict[str, dict] = {}
                for c in cs:
                    for m in PARTS:
                        a = b = 0.0
                        for e in pick:
                            W = eng.ckpt.get(f"model.layers.{li}.mlp.experts.{e}.{m}_proj.weight")
                            a, b = a + sq(qdq(W, *c) - W.float()), b + sq(W.float())
                        out.setdefault(tag(c), {})[m] = (a / b) ** 0.5
                return out
            rec["s0_expert_sample"] = sample_s0(CFGS[2:])
            if li == 0:
                base = {k: v[tag(CFGS[0])] for k, v in rec["s0"].items()}
                clip_off = sample_s0(CFGS[:1])[tag(CFGS[0])]
                Q.CLIP_SEARCH = True
                try:
                    t1 = time.time()
                    clip = {k: rel(qdq(kept[s], *CFGS[0]), kept[s]) for k, s in (
                        ("dn_qkv", "linear_attn.in_proj_qkv.weight"), ("dn_z", "linear_attn.in_proj_z.weight"),
                        ("dn_out", "linear_attn.out_proj.weight"))}
                    t_clip = time.time() - t1
                    clip_e = sample_s0(CFGS[:1])[tag(CFGS[0])]
                finally:
                    Q.CLIP_SEARCH = False
                t1 = time.time()
                for s in ("in_proj_qkv", "in_proj_z", "out_proj"):
                    qdq(kept[f"linear_attn.{s}.weight"], *CFGS[0])
                rec["clip_search"] = {"what": "layer 0, W4 g128, relative Frobenius error with CLIP_SEARCH on / off",
                                      "on": {**clip, **{f"experts.{m}": v for m, v in clip_e.items()}},
                                      "off": {**{k: base[k] for k in clip},
                                              **{f"experts.{m}": v for m, v in clip_off.items()}},
                                      "seconds_on": t_clip, "seconds_off": time.time() - t1}
            xs = [r["out"] for r in ref]
            del ref, kept
            trim()
            rec["seconds"] = {"total": round(time.time() - t0, 2), "reference": round(t_ref, 2), "mixer": round(t_mix, 2),
                              "shared": round(t_sh, 2)}
            rec["peak_rss_gib"] = round(peak_gib(), 3)
            rec["load1"] = os.getloadavg()[0]
            torch.save({"layer": li, "ids": [s["ids"] for s in sample], "x": xs}, str(state) + ".tmp")
            os.replace(str(state) + ".tmp", state)
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"layer {li} {rec['type']}: {rec['seconds']} peak {rec['peak_rss_gib']} GiB "
                  f"routed {len(routed)}", flush=True)
            if rec["peak_rss_gib"] > RSS_CAP_GIB:
                raise SystemExit(f"peak RSS {rec['peak_rss_gib']} GiB is over the cap {RSS_CAP_GIB}")
        dry = bool(os.environ.get("Q35_SENS_LIMIT"))
        if last < cfg.layers - 1 and not dry:
            return 0
        VCAP = 20000 if dry else cfg.vocab  # the dry run: the ends' code on the first rows of the two tables

        # ---- the ends: embedding rows of the scored tokens, the head on every HEAD_EVERY-th scored position
        t0 = time.time()
        ends: dict = {"scored_tokens": scored, "run_tokens": sum(len(s["ids"]) for s in sample),
                      "sample": [{"task": s["task"], "tokens": len(s["ids"]), "score_from": s["score_from"]} for s in sample]}
        ids = [i for s in sample for i in s["ids"][s["score_from"]:]]
        rows = eng.ckpt.get("model.embed_tokens.weight", rows=ids)
        ends["embed_s1"] = {tag(c): rel(qdq(rows, *c), rows) for c in CFGS}
        ends["embed_s1"]["f16"] = rel(rows.half().float(), rows)
        hooks.arm()
        eng._enter(-1)
        g = t_orig(-1, "model.norm.weight", True)
        hs, tgt = [], []
        for x, s in zip(xs, sample, strict=True):
            pos = list(range(s["score_from"], len(s["ids"]), HEAD_EVERY))
            hs.append(hooks.rms0(x[pos], g, cfg.eps))
            tgt += [s["ids"][p + 1] if p + 1 < len(s["ids"]) else -1 for p in pos]
        h, target = torch.cat(hs), torch.tensor(tgt)
        if dry:
            target = torch.where(target >= 0, target % VCAP, target)
        has = target >= 0
        ends["head_positions"] = int(h.shape[0])
        ends["head_targets"] = int(has.sum())
        s0: Dict[str, Dict[str, float]] = {"lm_head": {}, "embed": {}}
        s0["embed"]["f16"] = 0.0
        vrows = max(1, CHUNK // H)
        for name, src in (("embed", "model.embed_tokens.weight"), ("lm_head", "lm_head.weight")):
            W = eng.ckpt.get(src)[:VCAP]
            is_head = name == "lm_head"
            ref_l = (h @ W.float().T) if is_head else None
            trim()
            if is_head:
                assert ref_l is not None
                lp_ref = torch.log_softmax(ref_l, -1)
                nll_ref = -lp_ref[has, target[has]]
                ends["head_s1"] = {"ref_nll": float(nll_ref.mean())}
            else:
                e = n = 0.0
                for n0 in range(0, W.shape[0], vrows):
                    w = W[n0:n0 + vrows]
                    e, n = e + sq(w.half().float() - w.float()), n + sq(w.float())
                s0["embed"]["f16"] = (e / n) ** 0.5
            for c in CFGS:
                e = n = 0.0
                lq = torch.empty_like(ref_l) if is_head and c in S1_CFGS else None
                for n0 in range(0, W.shape[0], vrows):
                    w = W[n0:n0 + vrows]
                    wq = qdq(w, *c)
                    e, n = e + sq(wq - w.float()), n + sq(w.float())
                    if lq is not None:
                        lq[:, n0:n0 + vrows] = h @ wq.T
                s0[name][tag(c)] = (e / n) ** 0.5
                if lq is not None:
                    lp = torch.log_softmax(lq, -1)
                    nll = -lp[has, target[has]]
                    d = (nll - nll_ref).double()
                    ends["head_s1"][tag(c)] = {
                        "rel_logit": (sq(lq - ref_l) / sq(ref_l)) ** 0.5,
                        "rel_logit_centred": (sq((lq - ref_l) - (lq - ref_l).mean(-1, keepdim=True))
                                              / sq(ref_l - ref_l.mean(-1, keepdim=True))) ** 0.5,
                        "kl_mean": float((lp_ref.exp() * (lp_ref - lp)).sum(-1).double().mean()),
                        "top1_changed": int((lq.argmax(-1) != ref_l.argmax(-1)).sum()),
                        "delta_nll_mean": float(d.mean()),
                        "delta_nll_sem_iid": float(d.std() / len(d) ** 0.5)}
                    del lp
                del lq
                trim()
                print(f"{name} {tag(c)}: {s0[name][tag(c)]:.5f} peak {peak_gib():.2f} GiB", flush=True)
            del W
            trim()
        ends["s0"] = s0
        ends["seconds"] = round(time.time() - t0, 1)
        ends["peak_rss_gib"] = round(peak_gib(), 3)
        ends["threads"], ends["torch"] = torch.get_num_threads(), torch.__version__
        json.dump(ends, open(scratch / "ends.json", "w"), indent=1)
        print(f"ends: {ends['seconds']} s, peak {ends['peak_rss_gib']} GiB", flush=True)
    return 0


# ---- the table ---------------------------------------------------------------------------------------------------
# S1 class -> (the S0 tensors it covers, resident bytes moved by W4 g128 -> W8 g128 over the model [calc below])
CLASSES = ("dn_qkv", "dn_qkv.q", "dn_qkv.k", "dn_qkv.v", "dn_z", "dn_out", "q", "q_gate", "k", "v", "o",
           "shared", "sh_gate", "sh_up", "sh_down", "experts", "experts.gate", "experts.up", "experts.down")


def stored_bytes(n: int, k: int, bits: int, group: int) -> int:
    """Blob bytes of one quantised [n, k] matrix as tools/convert_q35.Model._linear plans it (unpadded)."""
    return n * k * bits // 8 + (2 if bits == 4 else 1) * 2 * n * (k // group)


def cmd_table(scratch: Path, out_dir: Path) -> int:
    layers = [json.loads(line) for line in open(scratch / "layers.jsonl")]
    ends = json.load(open(scratch / "ends.json"))
    out_dir.mkdir(parents=True, exist_ok=True)
    n_dn = sum(r["type"] == "deltanet" for r in layers)
    n_at = len(layers) - n_dn
    H, V = 2048, 248320
    shapes = {"dn_qkv": (8192, H, n_dn), "dn_z": (4096, H, n_dn), "dn_out": (H, 4096, n_dn), "q": (4096, H, n_at),
              "q_gate": (4096, H, n_at), "k": (512, H, n_at), "v": (512, H, n_at), "o": (H, 4096, n_at),
              "sh_gate": (512, H, len(layers)), "sh_up": (512, H, len(layers)), "sh_down": (H, 512, len(layers)),
              "lm_head": (V, H, 1)}
    w8_cost = {k: c * (stored_bytes(n, kk, 8, 128) - stored_bytes(n, kk, 4, 128)) for k, (n, kk, c) in shapes.items()}
    w8_cost["shared"] = w8_cost["sh_gate"] + w8_cost["sh_up"] + w8_cost["sh_down"]
    g64_cost = {k: c * (stored_bytes(n, kk, 4, 64) - stored_bytes(n, kk, 4, 128)) for k, (n, kk, c) in shapes.items()}
    g64_cost["shared"] = g64_cost["sh_gate"] + g64_cost["sh_up"] + g64_cost["sh_down"]
    summary: dict = {"label": "measured, except w8_extra_bytes / g64_extra_bytes [calc]", "layers": len(layers),
                     "scored_tokens": ends["scored_tokens"], "run_tokens": ends["run_tokens"], "sample": ends["sample"],
                     "s1": {}, "s0": {}, "s0_experts": {}, "s0_expert_sample": {}}
    for cls in CLASSES:
        row: dict = {}
        for c in S1_CFGS:
            got = [(r["layer"], r["s1"][cls][tag(c)], r["norms"]) for r in layers if tag(c) in r["s1"].get(cls, {})]
            if not got:
                continue
            rb = sorted(g["rel_branch"] for _, g, _ in got)
            worst = max(got, key=lambda t: t[1]["rel_branch"])
            row[tag(c)] = {"layers": len(got), "rel_branch_median": rb[len(rb) // 2], "rel_branch_max": rb[-1],
                           "rel_branch_min": rb[0], "worst_layer": worst[0],
                           # root of the summed squared stream errors: what the layers add if their errors were
                           # independent and passed through unchanged (a ranking proxy, not a prediction)
                           "rel_stream_rss": sum(g["rel_stream"] ** 2 for _, g, _ in got) ** 0.5,
                           "rel_stream_max": max(g["rel_stream"] for _, g, _ in got)}
        base = cls.split(".")[0] if cls.startswith("dn_qkv.") else cls
        if base in w8_cost and "." not in cls:
            row["w8_extra_bytes"], row["g64_extra_bytes"] = w8_cost[base], g64_cost[base]
        summary["s1"][cls] = row
    names = sorted({k for r in layers for k in r["s0"]})
    for nm in names:
        summary["s0"][nm] = {}
        for c in CFGS:
            v = sorted((r["s0"][nm][tag(c)], r["layer"]) for r in layers if nm in r["s0"])
            summary["s0"][nm][tag(c)] = {"n": len(v), "median": v[len(v) // 2][0], "max": v[-1][0], "min": v[0][0],
                                         "worst_layer": v[-1][1]}
    for c in EXPERT_W4:
        for m in PARTS:
            v = [(r["s0_experts"][tag(c)][m], r["layer"]) for r in layers if tag(c) in r["s0_experts"]]
            med = sorted(x["median"] for x, _ in v)
            worst = max(v, key=lambda t: t[0]["max"])
            summary["s0_experts"].setdefault(tag(c), {})[m] = {
                "layers": len(v), "experts": sum(x["n"] for x, _ in v), "median_of_layer_medians": med[len(med) // 2],
                "max": worst[0]["max"], "worst_layer": worst[1], "worst_expert": worst[0]["worst_expert"],
                "pooled_max_layer": max(x["pooled"] for x, _ in v), "pooled_min_layer": min(x["pooled"] for x, _ in v)}
    for c in CFGS[2:]:
        for m in PARTS:
            v = sorted(r["s0_expert_sample"][tag(c)][m] for r in layers)
            summary["s0_expert_sample"].setdefault(tag(c), {})[m] = {"median": v[len(v) // 2], "max": v[-1], "min": v[0]}
    summary["s0"]["lm_head"], summary["s0"]["embed"] = ends["s0"]["lm_head"], ends["s0"]["embed"]
    summary["head_s1"], summary["embed_s1"] = ends["head_s1"], ends["embed_s1"]
    summary["head_positions"], summary["head_targets"] = ends["head_positions"], ends["head_targets"]
    summary["w8_extra_bytes"] = {**w8_cost, "embed_g64_over_g128": V * (H // 64 - H // 128) * 2}
    summary["clip_search"] = layers[0].get("clip_search")
    summary["routed_experts_per_layer"] = [r["routed_experts"] for r in layers]
    sec = [r["seconds"]["total"] for r in layers]
    summary["run"] = {"seconds_layers": round(sum(sec), 1), "seconds_ends": ends["seconds"],
                      "seconds_deltanet_layer_mean": round(sum(r["seconds"]["total"] for r in layers if r["type"] == "deltanet") / max(n_dn, 1), 1),
                      "seconds_attention_layer_mean": round(sum(r["seconds"]["total"] for r in layers if r["type"] == "attention") / max(n_at, 1), 1),
                      "peak_rss_gib": max([r["peak_rss_gib"] for r in layers] + [ends["peak_rss_gib"]]),
                      "load1_max": max(r["load1"] for r in layers), "threads": ends["threads"], "torch": ends["torch"]}
    full = {n_dn, n_at, len(layers)}  # a class measured on every layer of its kind (the others: detail layers only)
    ranked = sorted(((cls, row["W4g128"]["rel_stream_rss"], row["W4g128"]["rel_branch_median"],
                      row.get("W8g128", {}).get("rel_stream_rss"), row.get("W4g64", {}).get("rel_stream_rss"),
                      row["W4g128"]["layers"]) for cls, row in summary["s1"].items()
                     if "W4g128" in row and row["W4g128"]["layers"] in full), key=lambda t: -t[1])
    summary["ranked_w4g128_by_rel_stream_rss"] = [
        {"class": a, "layers": n, "rel_stream_rss": b, "rel_branch_median": c, "w8_rel_stream_rss": d,
         "g64_rel_stream_rss": e} for a, b, c, d, e, n in ranked]
    json.dump(summary, open(out_dir / "sens_summary.json", "w"), indent=1)
    json.dump({"label": "measured", "layers": layers, "ends": ends}, open(out_dir / "sens_layers.json", "w"), indent=1)
    for r in summary["ranked_w4g128_by_rel_stream_rss"]:
        print(f"{r['class']:14s} n {r['layers']:2d} stream-rss {r['rel_stream_rss']:.4f} branch-median {r['rel_branch_median']:.4f} "
              f"W8 {r['w8_rel_stream_rss'] if r['w8_rel_stream_rss'] is None else round(r['w8_rel_stream_rss'], 5)}")
    return 0


def main() -> int:
    a = sys.argv[1:]
    if len(a) in (4, 5) and a[0] == "run":
        return cmd_run(a[1], a[2], Path(a[3]), int(a[4]) if len(a) == 5 else None)
    if len(a) == 3 and a[0] == "table":
        return cmd_table(Path(a[1]), Path(a[2]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
