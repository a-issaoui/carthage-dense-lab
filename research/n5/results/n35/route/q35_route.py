#!/usr/bin/env python3
"""N35 KAT routing study, step 2: the routing of every token at every layer, from runtime.engine.FloatOracle (fp32,
CPU), teacher-forced on the sequences of q35_route_build.py.

    CUDA_VISIBLE_DEVICES="" python3 -P q35_route.py check SEQS.json MODEL_DIR OUT_DIR        the 64-token check
    CUDA_VISIBLE_DEVICES="" python3 -P q35_route.py run   SEQS.json MODEL_DIR OUT_DIR [LIMIT]  routes.npz (+ run.json)
Threads: Q35_THREADS (default 8). LIMIT: only the first LIMIT tokens of the first sequence (the timing preflight,
written as preflight.json, no npz).

Layer streaming: every sequence goes through layer 0 (FloatOracle.layer on all its tokens at once, position 0), then
through layer 1, ... The oracle is built with ram_budget_mb=1, so entering a layer drops every other layer's weights:
one layer's weights are held at a time, and a layer's experts are read once for all sequences. The head is never
computed (logits of every position would be tokens x 248,320 floats). A layer's state (the Gated DeltaNet's S and
conv window, the attention's K / V rows) is that layer's alone and is rebuilt from position 0 for each sequence, so the
order layer-outer / sequence-inner is the same computation as one whole pass per sequence.

The routing is recorded by wrapping runtime.engine.moe_route_ref (the module attribute, at run time; the engine file
is not edited): what the wrapper stores is what the oracle's layer used. Next to it the wrapper recomputes the
router's probabilities for the 9 largest, for the 8th-against-9th gap.

check: on 64 tokens, (a) FloatOracle.forward (its normal pass, hidden states through its _capture_hidden hook, as
tests/test_q35_oracle.py) against (b) the streamed loop of this file, and (c) the streamed loop fed in two chunks
(40 + 24 tokens per layer): final hidden state within 1e-5 x its largest magnitude and within 1e-5 absolute is
reported, routing indices must be identical.
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[5]
RSS_CAP_GIB = 15.0  # the study's bound is 16 GiB peak: the run stops itself below it


def rss_gib(field: str = "VmRSS") -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 2**20
    return float("nan")


class Recorder:
    """Wraps E.moe_route_ref; one record per call (a call = one layer on one chunk of tokens)."""

    def __init__(self, E) -> None:  # noqa: ANN001 - the engine module
        self.E, self.orig, self.calls = E, E.moe_route_ref, []
        E.moe_route_ref = self

    def __call__(self, h, router, k, norm, scale=1.0):  # noqa: ANN001, ANN204
        idx, w = self.orig(h, router, k, norm, scale)
        logits = h @ router.T
        p9, i9 = torch.topk(torch.softmax(logits, -1), k + 1, -1)
        l9 = torch.topk(logits, k + 1, -1)[0]
        self.calls.append({
            "idx": idx.to(torch.int16).numpy().copy(), "w": w.float().numpy().copy(),
            "gap_p": (p9[:, k - 1] - p9[:, k]).float().numpy().copy(),
            "gap_logit": (l9[:, k - 1] - l9[:, k]).float().numpy().copy(),
            "p8": p9[:, k - 1].float().numpy().copy(), "raw_mass": p9[:, :k].sum(-1).float().numpy().copy(),
            "top9_first_k_differs": int((i9[:, :k] != idx).any(-1).sum())})
        return idx, w

    def take(self) -> list:
        out, self.calls = self.calls, []
        return out

    def close(self) -> None:
        self.E.moe_route_ref = self.orig


def setup(model_dir: str):  # noqa: ANN201
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only: run with CUDA_VISIBLE_DEVICES=''"
    torch.set_num_threads(int(os.environ.get("Q35_THREADS", "8")))
    sys.path.insert(0, str(REPO))
    import runtime.engine as E
    assert not torch.cuda.is_available()
    return E


def embed(eng, ids: list[int]) -> torch.Tensor:  # noqa: ANN001
    return eng.ckpt.get("model.embed_tokens.weight", rows=list(ids)).to(torch.float32)


def trim() -> None:
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def cmd_check(seqs: dict, model_dir: str, out: Path) -> int:
    E = setup(model_dir)
    first = next(iter(seqs["sequences"].values()))
    a = first["prefix_tokens"] - 16
    ids = first["ids"][a:a + 64]                                   # the end of the system prompt + the first turn
    rec, t0 = Recorder(E), time.time()
    with torch.no_grad():
        eng = E.FloatOracle(model_dir, dtype=torch.float32, max_len=64, device="cpu", ram_budget_mb=4000)
        eng._capture_hidden = cap = []
        eng.forward(ids)
        ref_hidden, ref_calls = cap[-1].clone(), rec.take()
        assert len(cap) == eng.cfg.layers + 1 and len(ref_calls) == eng.cfg.layers
        del eng, cap
        trim()
        t1 = time.time()
        eng = E.FloatOracle(model_dir, dtype=torch.float32, max_len=64, device="cpu", ram_budget_mb=1)
        x = embed(eng, ids)
        xc, per_layer = x.clone(), []
        for li in range(eng.cfg.layers):
            x = eng.layer(li, x, 0)
            (s,) = rec.take()
            xc = torch.cat([eng.layer(li, xc[:40], 0), eng.layer(li, xc[40:], 40)])
            c1, c2 = rec.take()
            r = ref_calls[li]
            per_layer.append({
                "layer": li, "streamed_idx_equal": bool(np.array_equal(s["idx"], r["idx"])),
                "streamed_w_max_abs_diff": float(np.abs(s["w"] - r["w"]).max()),
                "chunked_idx_equal": bool(np.array_equal(np.concatenate([c1["idx"], c2["idx"]]), r["idx"])),
                "chunked_hidden_max_abs_diff": float((xc - x).abs().max())})
    rec.close()
    scale = float(ref_hidden.abs().max())
    d, dc = float((x - ref_hidden).abs().max()), float((xc - ref_hidden).abs().max())
    res = {"what": "64 tokens: FloatOracle.forward (normal pass) against the layer-streamed loop and the streamed loop "
                   "in two chunks (40 + 24)", "label": "measured", "tokens": len(ids), "ids": ids,
           "hidden_max_abs": scale, "hidden_rms": float(ref_hidden.pow(2).mean().sqrt()),
           "streamed": {"final_hidden_max_abs_diff": d, "over_max_abs": d / scale, "bit_equal": bool(torch.equal(x, ref_hidden)),
                        "routing_identical": all(p["streamed_idx_equal"] for p in per_layer),
                        "weights_max_abs_diff": max(p["streamed_w_max_abs_diff"] for p in per_layer)},
           "chunked": {"final_hidden_max_abs_diff": dc, "over_max_abs": dc / scale,
                       "routing_identical": all(p["chunked_idx_equal"] for p in per_layer),
                       "layers_routing_differs": [p["layer"] for p in per_layer if not p["chunked_idx_equal"]]},
           "seconds_normal_pass": round(t1 - t0, 1), "seconds_streamed_and_chunked": round(time.time() - t1, 1),
           "threads": torch.get_num_threads(), "peak_rss_gib": round(rss_gib("VmHWM"), 2), "per_layer": per_layer}
    res["pass"] = bool(res["streamed"]["routing_identical"] and d <= 1e-5 * scale)
    res["pass_absolute_1e-5"] = bool(d <= 1e-5)
    (out / "check.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_layer", "ids")}, indent=1))
    return 0 if res["pass"] else 1


def cmd_run(seqs: dict, model_dir: str, out: Path, limit: int) -> int:
    E = setup(model_dir)
    names = list(seqs["sequences"])
    if limit:
        names = names[-1:]                                         # the longest is listed last
    ids = {n: seqs["sequences"][n]["ids"][:limit or None] for n in names}
    part = {n: seqs["sequences"][n]["part"][:limit or None] for n in names}
    rec, t0 = Recorder(E), time.time()
    eng = E.FloatOracle(model_dir, dtype=torch.float32, max_len=max(len(v) for v in ids.values()), device="cpu", ram_budget_mb=1)
    L, K = eng.cfg.layers, eng.cfg.experts_per_tok
    assert eng.cfg.num_experts == 256 and eng.cfg.norm_topk_prob and eng.cfg.routed_scale == 1.0
    total = sum(len(v) for v in ids.values())
    keys = ("w", "gap_p", "gap_logit", "p8", "raw_mass")
    store = {"idx": np.zeros((L, total, K), np.uint8), **{k: np.zeros((L, total) + ((K,) if k == "w" else ()), np.float32) for k in keys}}
    layer_log, differs = [], 0
    with torch.no_grad():
        xs = {n: embed(eng, v) for n, v in ids.items()}
        for li in range(L):
            tl, at = time.time(), 0
            for n in names:
                xs[n] = eng.layer(li, xs[n], 0)
                (c,) = rec.take()
                m = len(ids[n])
                assert c["idx"].shape == (m, K) and c["idx"].min() >= 0 and c["idx"].max() < 256
                assert bool(torch.isfinite(xs[n]).all()), f"layer {li}: a non-finite hidden state"
                store["idx"][li, at:at + m] = c["idx"]
                for k in keys:
                    store[k][li, at:at + m] = c[k]
                differs += c["top9_first_k_differs"]
                at += m
            trim()
            layer_log.append({"layer": li, "seconds": round(time.time() - tl, 2), "rss_gib": round(rss_gib(), 2),
                              "kept_mib": round(eng.kept_bytes / 2**20), "load1": os.getloadavg()[0]})
            print(layer_log[-1], flush=True)
            if rss_gib() > RSS_CAP_GIB:
                raise MemoryError(f"layer {li}: RSS {rss_gib():.1f} GiB over the {RSS_CAP_GIB} GiB stop")
    rec.close()
    meta = {"what": "per layer per token: the 8 routed experts (descending weight), their renormalised weights, the "
                    "8th-9th gap in probability and in router logit, the 8th probability, the top-8's raw probability mass",
            "label": "measured", "model": Path(model_dir).name, "oracle": "runtime.engine.FloatOracle fp32 CPU, layer-streamed",
            "sequences": {n: {"tokens": len(ids[n]), "prefix": part[n].count(0), "input": part[n].count(1), "output": part[n].count(2)} for n in names},
            "tokens": total, "layers": L, "k": K, "experts": 256, "topk9_first8_differs_rows": differs,
            "seconds": round(time.time() - t0, 1), "peak_rss_gib": round(rss_gib("VmHWM"), 2), "threads": torch.get_num_threads(),
            "torch": torch.__version__, "layer_log": layer_log}
    if limit:
        (out / "preflight.json").write_text(json.dumps(meta, indent=1) + "\n")
    else:
        np.savez_compressed(out / "routes.npz", **store,
                            seq=np.concatenate([np.full(len(ids[n]), i, np.uint8) for i, n in enumerate(names)]),
                            part=np.concatenate([np.array(part[n], np.uint8) for n in names]),
                            token=np.concatenate([np.array(ids[n], np.int32) for n in names]), names=np.array(names))
        (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    print({k: v for k, v in meta.items() if k != "layer_log"})
    return 0


def main() -> int:
    cmd, seqs_path, model_dir, out = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3]), Path(sys.argv[4])
    seqs = json.loads(Path(seqs_path).read_text())
    out.mkdir(parents=True, exist_ok=True)
    if cmd == "check":
        return cmd_check(seqs, model_dir, out)
    if cmd == "run":
        return cmd_run(seqs, model_dir, out, int(sys.argv[5]) if len(sys.argv) > 5 else 0)
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    sys.exit(main())
