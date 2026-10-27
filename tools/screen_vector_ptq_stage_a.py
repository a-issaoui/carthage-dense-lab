#!/usr/bin/env python3
"""Run the preregistered 12-cell vector-PTQ anchor screen, then held-out once.

Held-out activations are not loaded until the calibration-selected artifact has
been written, reloaded, and recorded.  Failure on layer-14 down_proj invokes the
locked stop rule and does not authorize a CUDA decoder.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import sys
import time

# Required by torch.use_deterministic_algorithms for deterministic CUDA GEMMs.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/w3/w3c"))

from research.vector_ptq.vector_format import read, write  # noqa: E402
from research.vector_ptq.vector_quant import (  # noqa: E402
    ASSIGN_BATCH, FIT_VECTORS, LLOYD_ITERS, REFIT_ITERS, SEED, fit_artifact,
)
import quant as Q  # noqa: E402


DOMAINS = ("prose", "code", "math", "multi", "wt2test")
CONFIGS = tuple(itertools.product((4, 8), (64, 256), ("sym_g64", "sym_g128", "affine_g128")))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def emit(record: dict) -> None:
    print("@json " + json.dumps(record, sort_keys=True), flush=True)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def config_name(d: int, entries: int, scheme: str) -> str:
    return f"d{d}_e{entries}_{scheme}"


def select_calibration(rows: list[dict]) -> dict:
    passing = [r for r in rows if r["bpw"] <= 3.50]
    if not passing:
        raise RuntimeError("all preregistered configurations failed the rate gate")
    return min(passing, key=lambda r: (r["calibration_weighted_sse"], r["vector_dim"],
                                       r["entries"], r["scheme"]))


def evaluate_domain(X: torch.Tensor, W: torch.Tensor, candidate: torch.Tensor,
                    shipped: torch.Tensor) -> dict:
    yref = X @ W.t()
    xq = Q.act_int8_engine(X, rotate=True)
    yc = xq @ candidate.t()
    yw4 = xq @ shipped.t()
    dc = (yc - yref).double()
    dw = (yw4 - yref).double()
    c2 = dc.square().sum().item()
    w2 = dw.square().sum().item()
    relc = dc.norm(dim=1) / yref.double().norm(dim=1).clamp(min=1e-6)
    relw = dw.norm(dim=1) / yref.double().norm(dim=1).clamp(min=1e-6)
    cosc = torch.nn.functional.cosine_similarity(yc.double(), yref.double(), dim=1)
    cosw = torch.nn.functional.cosine_similarity(yw4.double(), yref.double(), dim=1)
    return {
        "rows": int(X.shape[0]),
        "candidate": {
            "max_absolute_error": dc.abs().max().item(),
            "relative_l2_p50": torch.quantile(relc.float(), 0.5).item(),
            "relative_l2_p99": torch.quantile(relc.float(), 0.99).item(),
            "cosine_mean": cosc.mean().item(),
            "squared_error": c2,
        },
        "shipped_w4": {
            "max_absolute_error": dw.abs().max().item(),
            "relative_l2_p50": torch.quantile(relw.float(), 0.5).item(),
            "relative_l2_p99": torch.quantile(relw.float(), 0.99).item(),
            "cosine_mean": cosw.mean().item(),
            "squared_error": w2,
        },
        "candidate_vs_w4_squared_error": c2 / w2,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="research/w3/artifacts/acts/L14_down")
    ap.add_argument("--shipped", default="models/cbin/qwen3-0.6b-gptq-had-v8.cbin")
    ap.add_argument("--out-dir", default="research/vector_ptq/artifacts/l14_down")
    ap.add_argument("--result", default="reports/quality/vector_ptq_stage_a_l14_down.json")
    args = ap.parse_args()
    if len(CONFIGS) != 12:
        raise RuntimeError("preregistered grid must contain exactly 12 cells")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required to reproduce production activation semantics")

    source = (ROOT / args.source).resolve()
    shipped_path = (ROOT / args.shipped).resolve()
    out_dir = (ROOT / args.out_dir).resolve()
    result_path = (ROOT / args.result).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    weight_path = source / "W_bf16.pt"
    stats_path = source / "calib_stats.pt"
    W = torch.load(weight_path, map_location="cpu", weights_only=False).float().to(device)
    stats = torch.load(stats_path, map_location="cpu", weights_only=False)
    H = stats["H"].float().to(device)
    Wr = Q.rotate(W)
    Hr = Q.rotate(Q.rotate(H).t()).t()
    hdiag = torch.diagonal(Hr).float().clamp(min=1e-20).contiguous()
    del H, Hr
    torch.cuda.empty_cache()

    result = {
        "schema": "carthage.vector_ptq_stage_a.v1",
        "status": "calibration_running",
        "preregistered_configs": len(CONFIGS),
        "gate": {"max_serialized_bpw": 3.50, "max_error_ratio_each_domain": 1.30},
        "fit_contract": {
            "seed": SEED, "lloyd_iterations": LLOYD_ITERS, "refit_iterations": REFIT_ITERS,
            "fit_vectors": FIT_VECTORS, "assignment_batch": ASSIGN_BATCH,
            "selection": "minimum calibration activation-diagonal weighted SSE among rate-passing cells",
        },
        "inputs": {
            "weights": str(weight_path), "weights_sha256": sha256(weight_path),
            "calibration": str(stats_path), "calibration_sha256": sha256(stats_path),
            "shipped": str(shipped_path), "shipped_sha256": sha256(shipped_path),
        },
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "gpu": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "sm_count": props.multi_processor_count, "total_memory": props.total_memory,
        },
        "calibration_grid": [],
    }
    atomic_json(result_path, result)

    for index, (d, entries, scheme) in enumerate(CONFIGS):
        name = config_name(d, entries, scheme)
        started = time.time()
        emit({"stage": "fit_start", "index": index, "name": name})
        artifact, metrics = fit_artifact(Wr, hdiag, d, entries, scheme)
        path = out_dir / f"{name}.vptq"
        storage = write(str(path), artifact)
        loaded = read(str(path))
        if not (np.array_equal(artifact.indices, loaded.indices)
                and np.array_equal(artifact.codebook, loaded.codebook)
                and np.array_equal(artifact.scales, loaded.scales)
                and ((artifact.offsets is None and loaded.offsets is None)
                     or (artifact.offsets is not None and loaded.offsets is not None
                         and np.array_equal(artifact.offsets, loaded.offsets)))):
            raise RuntimeError(f"serialized round trip differs for {name}")
        cpu_numpy = torch.from_numpy(loaded.dequantize_numpy())
        cpu_torch = loaded.dequantize("cpu")
        if not torch.equal(cpu_numpy, cpu_torch):
            raise RuntimeError(f"independent CPU simulations differ for {name}")
        row = {
            "name": name, "vector_dim": d, "entries": entries, "scheme": scheme,
            "artifact": str(path), "artifact_sha256": sha256(path), **storage, **metrics,
            "roundtrip_exact": True, "cpu_simulation_exact": True,
            "elapsed_seconds": time.time() - started,
        }
        result["calibration_grid"].append(row)
        atomic_json(result_path, result)
        emit({"stage": "fit_complete", **row})

    selected = select_calibration(result["calibration_grid"])
    result["selected"] = selected["name"]
    result["selection_locked_before_heldout"] = True
    result["status"] = "heldout_running"
    atomic_json(result_path, result)
    emit({"stage": "selected", "name": selected["name"],
          "calibration_weighted_sse": selected["calibration_weighted_sse"], "bpw": selected["bpw"]})

    candidate_art = read(selected["artifact"])
    candidate = candidate_art.dequantize(device)
    shipped, shipped_bpw, hadamard = Q.load_cbin_linear(str(shipped_path), "layers.14.down")
    if not hadamard:
        raise RuntimeError("shipped reference does not use the expected Hadamard basis")
    shipped = shipped.to(device)
    result["shipped_w4_bpw"] = shipped_bpw
    result["heldout"] = {}
    for domain in DOMAINS:
        eval_path = source / f"eval_{domain}.pt"
        X = torch.load(eval_path, map_location="cpu", weights_only=False).float().to(device)
        metrics = evaluate_domain(X, W, candidate, shipped)
        metrics["input"] = str(eval_path)
        metrics["input_sha256"] = sha256(eval_path)
        result["heldout"][domain] = metrics
        atomic_json(result_path, result)
        emit({"stage": "heldout", "domain": domain, **metrics})
        del X
        torch.cuda.empty_cache()

    ratios = {d: result["heldout"][d]["candidate_vs_w4_squared_error"] for d in DOMAINS}
    anchor_pass = selected["bpw"] <= 3.50 and all(v <= 1.30 for v in ratios.values())
    result["anchor_pass"] = anchor_pass
    result["status"] = "anchor_pass_requires_multitensor_screen" if anchor_pass else "rejected_at_anchor"
    result["cuda_decoder_authorized"] = False
    result["stop_reason"] = None if anchor_pass else "locked layer-14 down_proj held-out error gate failed"
    atomic_json(result_path, result)
    emit({"stage": "decision", "status": result["status"], "ratios": ratios,
          "cuda_decoder_authorized": False})


if __name__ == "__main__":
    main()
