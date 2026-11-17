#!/usr/bin/env python3
"""Tiny-model fixtures of the qwen3_5_moe family for the native engine's stage 4 packages (P2 of
research/n5/plans/2026-11-17_kat_stage4_native_decode.md): a seeded tiny checkpoint, its `.cbin` through the real
converter (tools/convert_q35.py, the default widths), and per-layer dumps of FloatOracle (runtime/engine.py) run over
the file's own tensors.

    python3 tools/make_q35_fixtures.py OUT_DIR [--study] [--seeds 3504,3505,...]

OUT_DIR gets tiny.cbin, p0.npz .. p3.npz (one per prompt) and manifest.json (sizes and hashes). --study also runs the
oracle in fp64 on the same file and token rows, for 16 weight seeds, and writes tolerance.json: the fp32 - fp64
differences per dump and per layer, and the tolerance each dump takes from them.

CPU only, one torch thread while the oracle runs (a BLAS result may depend on the thread count). The dumps are the
precision-tier reference (level B of the plan's section 0): torch float arithmetic on the dequantised weights. No CUDA
kernel equals them bit for bit; tests/fixtures/q35_model/README.md states the tier of each dump."""
import argparse
import dataclasses
import hashlib
import importlib
import json
import os
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, cast

if __name__ == "__main__":  # CPU only: set before torch is imported, so no CUDA device is ever visible to this run
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "tests"), str(ROOT / "tools"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import convert_q35 as cq  # noqa: E402
import runtime.engine as E  # noqa: E402

# tests/q35_tiny.py (the checkpoint builder and the .cbin reader, shared with tests/test_q35_convert.py) and
# tests/q35_blocks_ref.py (the fp32 rule). By name: a `tests` package in site-packages shadows this directory, and the
# type checker's tools environment does not list it.
qt: Any = importlib.import_module("q35_tiny")
qb: Any = importlib.import_module("q35_blocks_ref")

# Every code path of the real model (KAT: 40 layers, attention at every 4th, 16 heads over 2 KV heads, head dim 256
# with 64 rotated, 256 experts top 8): 8 layers with attention at 3 and 7; head dim 256 and rotated width 64 as in the
# real config; 4 heads over 2 KV heads (grouped queries, more than one KV head); q_proj [2 x heads x 256, hidden]
# split into query and gate rows; 16 experts top 4 and a gated shared expert; hidden 256 = two groups of 128 per row,
# so a scale read at the wrong group cannot pass; key and value head dims differ (32 / 64) and each key head serves
# two value heads, so a transposed state or a missing repeat cannot pass.
FIXTURE = qt.Tiny(hidden=256, heads=4, kv_heads=2, head_dim=256, vocab=128,
                  types=tuple("full_attention" if i % 4 == 3 else "linear_attention" for i in range(8)),
                  experts=16, topk=4, inter=128, key_heads=2, value_heads=4, key_dim=32, value_dim=64, conv=4, seed=3504)
MAX_LEN = 64                  # RoPE rows and KV rows: the longest prompt plus its generated tokens fits
PROMPT_LENS = (4, 7, 12, 40)  # three short prompts; the last crosses the 16-row prefill cap twice (16 + 16 + 8)
PREFILL_ROWS = 16             # kernels/carthage_qlinear.cu: rows per prefill launch (G522)
NEW_TOKENS = 8                # greedy ids per prompt: the prompt's last logits and 7 decode steps
PROMPT_SEED = 17
STATE_KEYS = ("dn_S", "dn_conv")
STREAM_KEYS = ("mix", "moe")


def prompts(g: Any = FIXTURE) -> List[List[int]]:
    gen = torch.Generator().manual_seed(PROMPT_SEED)
    return [torch.randint(0, g.vocab, (n,), generator=gen).tolist() for n in PROMPT_LENS]


def start(eng: E.FloatOracle) -> None:
    """A fresh sequence with both analysis hooks collecting."""
    eng.reset()
    eng._capture_hidden, eng._capture_layer = [], []


def states(eng: E.FloatOracle) -> Dict[str, torch.Tensor]:
    """S [DeltaNet layers, value heads, key dim, value dim] and the conv window [DeltaNet layers, channels, kernel - 1]
    (the last pre-activation q | k | v rows, oldest first) as they stand, layers ascending."""
    snap = E.snapshot_state(eng)
    return {"dn_S": torch.stack([s for s in snap["S"] if s is not None]),
            "dn_conv": torch.stack([c for c in snap["conv"] if c is not None])}


def collect(eng: E.FloatOracle) -> Dict[str, torch.Tensor]:
    """What the hooks hold since start(), rows in the order fed: mix / moe [layers, rows, hidden] (the stream after
    each layer's mixer, and after its MoE block), route_ids / route_w [layers, rows, top-k] (descending weight,
    renormalised over the routed experts), route_margin [layers, rows] (the probability of the last routed expert
    minus that of the first unrouted one, before renormalisation: below a comparison's tolerance the ids may differ)."""
    L = eng.n_layers
    hid, lay = cast(List[torch.Tensor], eng._capture_hidden), cast(List[tuple], eng._capture_layer)
    passes = len(lay) // L
    if len(lay) != passes * L or len(hid) != passes * (L + 1) or any(lay[i][0] != i % L for i in range(len(lay))):
        raise RuntimeError("the capture hooks do not hold whole passes")

    def rows(per_pass: List[List[torch.Tensor]]) -> torch.Tensor:
        return torch.stack([torch.cat([p[li] for p in per_pass]) for li in range(L)])
    by_pass = [lay[p * L:(p + 1) * L] for p in range(passes)]
    mix, k = rows([[e[1] for e in p] for p in by_pass]), eng.cfg.experts_per_tok
    margin = []
    for li in range(L):  # the router's probabilities again (moe_route_ref returns only the routed ones)
        h = E.rms_norm_ref(mix[li], eng._t(li, "post_attention_layernorm.weight", gain=True), eng.cfg.eps)
        p = torch.softmax(h @ eng._t(li, "mlp.gate.weight").T, -1).topk(k + 1, -1).values
        margin.append(p[:, k - 1] - p[:, k])
    return {"mix": mix, "moe": rows([hid[p * (L + 1) + 1:(p + 1) * (L + 1)] for p in range(passes)]),
            "route_ids": rows([[e[2] for e in p] for p in by_pass]),
            "route_w": rows([[e[3] for e in p] for p in by_pass]), "route_margin": torch.stack(margin)}


def feed(eng: E.FloatOracle, passes: Sequence[Sequence[int]]) -> Dict[str, torch.Tensor]:
    """A fresh sequence fed in the given passes (each one _forward call); collect() plus the last row's logits of
    every pass (`logits` [passes, vocab]) and the final state."""
    start(eng)
    logits = [eng._forward(list(p), last_only=True)[0] for p in passes]
    return {**collect(eng), **states(eng), "logits": torch.stack(logits)}


def trace(eng: E.FloatOracle, prompt: List[int], forced: Optional[List[int]] = None) -> Dict[str, torch.Tensor]:
    """One prompt's dump: the prompt in one pass, then NEW_TOKENS - 1 single-token passes, each feeding the argmax of
    the logits before it (or `forced`, the ids another run generated: the fp64 pass sees the fp32 pass's rows)."""
    start(eng)
    logits = [eng._forward(prompt, last_only=True)[0]]
    after_prompt = states(eng)
    greedy = [int(logits[0].argmax())]
    for i in range(NEW_TOKENS - 1):
        logits.append(eng._forward([forced[i] if forced else greedy[-1]], last_only=True)[0])
        greedy.append(int(logits[-1].argmax()))
    out = {"ids": torch.tensor(prompt, dtype=torch.int32), "greedy": torch.tensor(greedy, dtype=torch.int32),
           "fed": torch.tensor(prompt + (forced or greedy)[:NEW_TOKENS - 1], dtype=torch.int32),
           **collect(eng), "logits": torch.stack(logits), **states(eng)}
    out.update({k + "_prompt": v for k, v in after_prompt.items()})
    out["route_ids"] = out["route_ids"].to(torch.int32)
    return out


def content_sha256(arrays: Dict[str, np.ndarray]) -> str:
    """Hash of a dump's arrays (name, dtype, shape, bytes; names ascending). The .npz container is not hashed: its
    zip entries carry timestamps."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def environment() -> Dict[str, str]:
    """What the float dumps' bytes depend on besides this script: the hashes in a manifest hold on an equal host."""
    return {"torch": torch.__version__, "numpy": np.__version__, "machine": platform.machine(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability()}


class Fixtures:
    """The tiny checkpoint in a temporary directory and its .cbin: the source of every oracle below."""

    def __init__(self, out: Path, g: Any = FIXTURE):
        self.g, self.out = g, out
        self._tmp = tempfile.TemporaryDirectory(prefix="q35fix")
        self.src = Path(self._tmp.name) / "ckpt"
        g.write_checkpoint(self.src)
        out.mkdir(parents=True, exist_ok=True)
        self.stats = cq.convert(str(self.src), str(out / "tiny.cbin"), max_len=MAX_LEN, threads=1)
        self.cbin = qt.Cbin(out / "tiny.cbin")

    def oracle(self, dtype: torch.dtype = torch.float32) -> E.FloatOracle:
        eng = qt.file_oracle(str(self.src), self.cbin, dtype=dtype, max_len=MAX_LEN)
        if eng.device != "cpu" or eng.rope_cos.device.type != "cpu":
            raise RuntimeError("the fixture oracle must run on the CPU")
        return eng

    def close(self) -> None:
        self._tmp.cleanup()


FLOAT_KEYS = ("dn_S", "dn_conv", "dn_S_prompt", "dn_conv_prompt", "logits")
MARGIN = 2.0  # tolerance = MARGIN x the largest difference over the study's runs [estimate, checked against the spread]


def _diff(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    err, ref = float((a.double() - b).abs().max()), float(b.abs().max())
    return {"max_abs": err, "max_abs_ref": ref, "rel": err / ref}


def study_prompt(fx: Fixtures, e32: E.FloatOracle, e64: E.FloatOracle, prompt: List[int]) -> Dict[str, Any]:
    """fp32 against fp64 on one prompt's rows (the fp64 pass is fed the fp32 pass's greedy ids)."""
    a = trace(e32, prompt)
    b = trace(e64, prompt, forced=a["greedy"].tolist()[:NEW_TOKENS - 1])
    C = qb.fp32_rule_c(fx.g.text_config())
    row: Dict[str, Any] = {"rows": int(a["fed"].numel()), "layers": []}
    # S of the existing fp32 rule (G488): the largest |element| at any layer boundary so far (fp64 pass)
    scale = float(e64.ckpt.get("model.embed_tokens.weight", rows=a["fed"].tolist()).abs().max())
    for li in range(e64.n_layers):
        scale = max(scale, float(b["mix"][li].abs().max()), float(b["moe"][li].abs().max()))
        ent: Dict[str, Any] = {"layer": li, **{key: _diff(a[key][li], b[key][li]) for key in STREAM_KEYS},
                               "route_ids_equal": bool(torch.equal(a["route_ids"][li], b["route_ids"][li])),
                               "route_w": _diff(a["route_w"][li], b["route_w"][li]),
                               "route_min_margin": float(b["route_margin"][li].min())}
        ent["g488_rule_abs"] = (li + 1) * C * qb.U32 * scale
        ent["over_g488_rule"] = max(ent[key]["max_abs"] for key in STREAM_KEYS) / ent["g488_rule_abs"]
        row["layers"].append(ent)
    row.update({key: _diff(a[key], b[key]) for key in FLOAT_KEYS})
    top2 = b["logits"].topk(2, -1).values
    row["greedy_equal"] = bool(torch.equal(a["greedy"], b["greedy"]))
    row["greedy_min_margin"] = float((top2[:, 0] - top2[:, 1]).min())
    return row


def _spread(values: List[float]) -> Dict[str, float]:
    """Largest and median of one figure over the study's runs, and the tolerance taken from them."""
    v = sorted(values)
    return {"max": v[-1], "median": v[len(v) // 2], "max_over_median": v[-1] / v[len(v) // 2], "tolerance": MARGIN * v[-1]}


def study(seeds: Sequence[int]) -> Dict[str, Any]:
    """The fp32 oracle against the fp64 oracle on the same file and rows, for the fixture's model and for the same
    geometry at other weight seeds (one model is one draw of a maximum: G484). [measured] on this host."""
    res: Dict[str, Any] = {
        "what": "fp32 FloatOracle against fp64 FloatOracle over the same .cbin and the same token rows [measured]; "
                "runs = weight seeds x the four prompts",
        "tolerance": f"per dump (and per layer for the streams and the routing weights): {MARGIN} x the largest "
                     "difference over the runs. Streams, states, conv windows and logits: relative to the largest "
                     "|element| of the reference dump (of that layer); routing weights: absolute.",
        "C_g488": qb.fp32_rule_c(FIXTURE.text_config()), "environment": environment(), "seeds": {}}
    for seed in seeds:
        with tempfile.TemporaryDirectory(prefix="q35study") as d:
            fx = Fixtures(Path(d), dataclasses.replace(FIXTURE, seed=seed))
            try:
                torch.set_num_threads(1)
                e32, e64 = fx.oracle(torch.float32), fx.oracle(torch.float64)
                res["seeds"][str(seed)] = [study_prompt(fx, e32, e64, p) for p in prompts()]
            finally:
                fx.close()
    runs = [r for rs in res["seeds"].values() for r in rs]

    def at(li: int) -> List[Dict[str, Any]]:
        return [r["layers"][li] for r in runs]
    L = len(FIXTURE.types)
    res["summary"] = {
        "runs": len(runs),
        "per_layer": [{"layer": li, **{key + "_rel": _spread([e[key]["rel"] for e in at(li)]) for key in STREAM_KEYS},
                       "route_w_abs": _spread([e["route_w"]["max_abs"] for e in at(li)]),
                       "route_min_margin": min(e["route_min_margin"] for e in at(li)),
                       "over_g488_rule": max(e["over_g488_rule"] for e in at(li))} for li in range(L)],
        **{key + "_rel": _spread([r[key]["rel"] for r in runs]) for key in FLOAT_KEYS},
        "route_ids_equal": all(e["route_ids_equal"] for li in range(L) for e in at(li)),
        "greedy_equal": all(r["greedy_equal"] for r in runs),
        "greedy_min_margin": min(r["greedy_min_margin"] for r in runs)}
    res["seeds"] = {str(FIXTURE.seed): res["seeds"][str(FIXTURE.seed)]} if str(FIXTURE.seed) in res["seeds"] else {}
    res["seeds_run"] = list(seeds)  # the per-run rows are kept for the fixture's own model only
    return res


def generate(out: Path) -> Dict[str, Any]:
    """Writes the fixture set into `out` and returns its manifest (also written as out/manifest.json)."""
    threads = torch.get_num_threads()
    fx = Fixtures(out)
    try:
        torch.set_num_threads(1)
        with torch.no_grad():
            eng = fx.oracle()
            files: Dict[str, Any] = {"tiny.cbin": {"bytes": len(fx.cbin.data),
                                                   "sha256": hashlib.sha256(fx.cbin.data).hexdigest()}}
            for i, prompt in enumerate(prompts()):
                arrays = {k: v.numpy() for k, v in trace(eng, prompt).items()}
                bad = [k for k, a in arrays.items() if a.dtype not in (np.float32, np.int32)]
                if bad:
                    raise RuntimeError(f"dumps are fp32 / i32, not {bad}")
                np.savez(out / f"p{i}.npz", **cast(Dict[str, Any], arrays))
                files[f"p{i}.npz"] = {"bytes": (out / f"p{i}.npz").stat().st_size, "content_sha256": content_sha256(arrays),
                                      "arrays": {k: [a.dtype.name, list(a.shape)] for k, a in sorted(arrays.items())}}
    finally:
        fx.close()
        torch.set_num_threads(threads)
    manifest = {"generator": "tools/make_q35_fixtures.py", "geometry": dataclasses.asdict(FIXTURE), "max_len": MAX_LEN,
                "prompt_lens": list(PROMPT_LENS), "new_tokens": NEW_TOKENS, "prefill_rows": PREFILL_ROWS,
                "environment": environment(), "files": files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return json.loads(json.dumps(manifest))  # as the file reads back (tuples are lists)


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("out", help="the directory to write tiny.cbin, p*.npz and manifest.json into")
    ap.add_argument("--study", action="store_true", help="also write tolerance.json (fp32 against fp64)")
    ap.add_argument("--seeds", default=",".join(str(FIXTURE.seed + i) for i in range(16)), help="weight seeds of the study (the first is the fixture's)")
    a = ap.parse_args()
    t0 = time.perf_counter()
    manifest = generate(Path(a.out))
    t1 = time.perf_counter()
    if a.study:
        with torch.no_grad():
            res = study([int(s) for s in a.seeds.split(",")])
        (Path(a.out) / "tolerance.json").write_text(json.dumps(res, indent=1) + "\n")
    total = sum(f["bytes"] for f in manifest["files"].values())
    print(f"wrote {a.out}: {len(manifest['files'])} files, {total / 2**20:.2f} MiB, generate {t1 - t0:.1f} s"
          f"{f', study {time.perf_counter() - t1:.1f} s' if a.study else ''}, "
          f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB")


if __name__ == "__main__":
    main()
