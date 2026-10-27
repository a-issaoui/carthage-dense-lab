#!/usr/bin/env python3
"""Deep Phase-B audit with real weights and independently stated invariants.

This is deliberately a diagnostic, not another quantization experiment.  It
checks the inputs, split provenance, covariance, transforms, physical files,
packing, calibration choices, GPTQ feedback, mixed-block accounting, and a
sampled re-evaluation of output metrics.  The CUDA benchmark supplies the
separate activation-quantizer and per-group kernel traces.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asym_format as A  # noqa: E402
import data  # noqa: E402
import paths  # noqa: E402
import quant as Q  # noqa: E402
from phaseb_prepare import RAW_HEADER, quantize_acts  # noqa: E402
from phaseb_quality import calibrated_diag, local_gptq, mixed_blocks  # noqa: E402


def digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scalar_code(words: np.ndarray, n: int, c: int, kk: int, col: int) -> int:
    j, b = divmod(kk, 4)
    lo = (int(words[c * 6 + j // 4, col]) >> (8 * b + 2 * (j % 4))) & 3
    hi = (int(words[c * 6 + 4 + j // 8, col]) >> (8 * b + j % 8)) & 1
    return lo | (hi << 2)


def butterfly64(x: torch.Tensor) -> torch.Tensor:
    z = x.reshape(*x.shape[:-1], x.shape[-1] // 64, 64).clone()
    for h in (1, 2, 4, 8, 16, 32):
        old = z.clone()
        for i in range(64):
            if not i & h:
                z[..., i] = old[..., i] + old[..., i + h]
                z[..., i + h] = old[..., i] - old[..., i + h]
    return (z * 0.125).reshape_as(x)


def read_raw(path: str, magic: bytes, dtype: np.dtype):
    with open(path, "rb") as f:
        head = f.read(RAW_HEADER.size)
        fields = RAW_HEADER.unpack(head)
        assert fields[0] == magic and fields[1] == 1
        b0, b1, b2 = fields[-3:]
        raw = f.read(b0)
        if len(raw) != b0 or b1 or b2 or f.read(1):  # truncated, extra sections or trailing bytes
            raise ValueError(f"{path}: unexpected dump layout")
    return fields, np.frombuffer(raw, dtype=dtype).copy()


def block_cov_loss(W: torch.Tensor, Wq: torch.Tensor, H: torch.Tensor) -> float:
    """Objective used by local GPTQ, deliberately excluding cross-group terms."""
    total = torch.zeros((), dtype=torch.float64, device=W.device)
    for c in range(W.shape[1] // 64):
        sl = slice(c * 64, (c + 1) * 64)
        e = (W[:, sl] - Wq[:, sl]).double()
        hg = H[sl, sl].to(W.device).double()
        total += ((e @ hg) * e).sum()
    return total.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-per-domain", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "phaseB", "debug", "phaseb_debug.json"))
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    records = []

    def check(stage, condition, **details):
        row = {"stage": stage, "pass": bool(condition), **details}
        records.append(row)
        print(("PASS" if condition else "FAIL"), stage, json.dumps(details, sort_keys=True))
        return bool(condition)

    src = os.path.join(paths.ACTS, "L14_down")
    manifest = json.load(open(os.path.join(src, "manifest.json")))
    W = torch.load(os.path.join(src, "W_bf16.pt")).float()
    stats = torch.load(os.path.join(src, "calib_stats.pt"))
    H, ex2 = stats["H"], stats["ex2"]

    # Input provenance: saved weight must be the exact BF16 checkpoint tensor.
    sf = os.path.join(paths.BF16_MODEL, "model.safetensors")
    with safe_open(sf, framework="pt", device="cpu") as f:
        checkpoint_w = f.get_tensor("model.layers.14.mlp.down_proj.weight").bfloat16()
    check("input.weight_matches_checkpoint_bf16", torch.equal(W.bfloat16(), checkpoint_w),
          shape=list(W.shape), checkpoint_sha256=digest(sf), saved_sha256=digest(os.path.join(src, "W_bf16.pt")))
    check("input.manifest_shape_and_count",
          manifest["K"] == W.shape[1] and manifest["N"] == W.shape[0] and
          stats["n_tokens"] == manifest["calib_tokens"], manifest=manifest)

    # Document split audit: stable-id rule, no overlap, and nonempty partitions.
    split_detail = {}
    split_ok = True
    for domain in ("prose", "code", "math", "multi"):
        ids = {"calib": set(), "eval": set()}
        bad_rule = 0
        with open(os.path.join(paths.CORPUS, domain + ".jsonl"), encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                ids[row["split"]].add(row["id"])
                bad_rule += data.split_of(domain, row["id"]) != row["split"]
        overlap = ids["calib"] & ids["eval"]
        good = not overlap and not bad_rule and all(ids.values())
        split_ok &= good
        split_detail[domain] = {"calib_docs": len(ids["calib"]), "eval_docs": len(ids["eval"]),
                                "overlap": len(overlap), "rule_mismatches": bad_rule}
    check("input.document_disjoint_splits", split_ok, domains=split_detail)

    # H was accumulated in FP64 storage from per-sequence FP32 GEMMs.  The exact
    # diagonal cross-check quantifies the consequence instead of trusting a label.
    diag_delta = (H.diagonal() - ex2).abs()
    symmetry = (H - H.t()).abs().max()
    check("calibration.covariance_internal_consistency",
          diag_delta.max() < 5e-7 and symmetry < 5e-7,
          dtype=str(H.dtype), construction="FP32 x.T@x, then FP64 accumulation",
          diag_max_abs=diag_delta.max().item(),
          diag_max_rel=(diag_delta / ex2.abs().clamp_min(1e-30)).max().item(),
          symmetry_max_abs=symmetry.item(), tokens=int(stats["n_tokens"]))

    # Dense matrix Hadamard versus an independently written CUDA-order butterfly.
    sample = W
    dense_h = Q.rotate(sample)
    butterfly_h = butterfly64(sample)
    rt = Q.rotate(dense_h)
    check("transform.hadamard_dense_vs_butterfly",
          torch.allclose(dense_h, butterfly_h, atol=2e-6, rtol=2e-6),
          max_abs=(dense_h - butterfly_h).abs().max().item(),
          relative_l2=((dense_h - butterfly_h).norm() / dense_h.norm()).item(),
          roundtrip_max_abs=(rt - sample).abs().max().item(), values=W.numel())

    # The corrected quality path invokes this production kernel directly.  An
    # independently expressed FP32 butterfly/quantizer is also compared here;
    # exact half-way cases may differ by one code because nvcc and Torch choose
    # slightly different reciprocal instructions, so both mismatch count and
    # numerical scale delta are reported rather than mislabeled bit identity.
    Xrot = torch.load(os.path.join(src, "eval_prose.pt"))[:256].cuda()
    qrot, xsrot, sumrot = Q.act_int8_components_engine(Xrot, rotate=True)
    zr = butterfly64(Xrot.half().float()).reshape(256, -1, 64)
    ar = zr.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    qref = torch.round(zr * (127.0 / ar)).clamp(-127, 127).to(torch.int8).reshape_as(Xrot)
    xsref = (ar.squeeze(-1) / 127.0).float()
    sumref = qref.int().reshape(256, -1, 64).sum(-1)
    qdiff = int((qrot != qref).sum()); sdiff = int((sumrot != sumref).sum())
    check("transform.production_rotated_quantizer_vs_independent_math",
          qdiff <= 4 and sdiff <= 4 and (xsrot - xsref).abs().max() < 1e-7,
          activation_values=qrot.numel(), q_mismatches=qdiff, sum_mismatches=sdiff,
          scale_bit_mismatches=int((xsrot.view(torch.int32) != xsref.view(torch.int32)).sum()),
          scale_max_abs=(xsrot - xsref).abs().max().item())

    qdir = os.path.join(paths.ARTIFACTS, "phaseB", "quality_L14_down")
    names = ("asym_rtn", "asym_had_rtn", "asym_cal_diag", "asym_cal_had", "asym_local_gptq")
    artifacts = {}
    artifact_ok = True
    artifact_details = {}
    for name in names:
        path = os.path.join(qdir, name + ".w3a")
        art = A.read(path)
        artifacts[name] = art
        with tempfile.TemporaryDirectory() as td:
            mirror = os.path.join(td, "mirror.w3a")
            A.write(mirror, art)
            deterministic = open(path, "rb").read() == open(mirror, "rb").read()
        expected = A.HEADER.size + art.payload_bytes()
        good = deterministic and os.path.getsize(path) == expected and art.payload_bpw() == 3.5
        artifact_ok &= good
        artifact_details[name] = {"sha256": digest(path), "physical_bytes": os.path.getsize(path),
                                  "expected_bytes": expected, "serialized_bpw": art.serialized_bpw(),
                                  "codes_min": int(art.codes.min()), "codes_max": int(art.codes.max()),
                                  "deterministic_rewrite": deterministic}
    check("format.all_artifacts_physical_and_deterministic", artifact_ok, artifacts=artifact_details)

    fresh = A.quantize_rtn(W)
    saved = artifacts["asym_rtn"]
    check("quantizer.real_rtn_exact_reproduction",
          torch.equal(fresh.codes, saved.codes) and torch.equal(fresh.scales, saved.scales) and
          torch.equal(fresh.offsets, saved.offsets),
          code_mismatches=int((fresh.codes != saved.codes).sum()),
          scale_bit_mismatches=int((fresh.scales.view(torch.uint16) != saved.scales.view(torch.uint16)).sum()),
          offset_bit_mismatches=int((fresh.offsets.view(torch.uint16) != saved.offsets.view(torch.uint16)).sum()))

    words = saved.packed()
    flat_positions = rng.integers(0, W.numel(), size=100_000, endpoint=False)
    mismatches = 0
    for pos in flat_positions:
        col, k = divmod(int(pos), W.shape[1])
        mismatches += scalar_code(words, W.shape[0], k // 64, k % 64, col) != int(saved.codes[col, k])
    check("format.real_packing_scalar_decode_100k", mismatches == 0,
          sampled_codes=len(flat_positions), mismatches=mismatches)

    # Calibrated grid must not make its own diagonal calibration objective worse.
    cal = artifacts["asym_cal_diag"]
    rtn_diag = (((saved.dequantize() - W).square()) * ex2).sum().item()
    cal_diag = (((cal.dequantize() - W).square()) * ex2).sum().item()
    fresh_cal = calibrated_diag(W, ex2)
    check("optimizer.calibrated_grid_exact_reproduction_and_improvement",
          torch.equal(fresh_cal.codes, cal.codes) and torch.equal(fresh_cal.scales, cal.scales) and
          torch.equal(fresh_cal.offsets, cal.offsets) and cal_diag <= rtn_diag,
          rtn_diagonal_objective=rtn_diag, calibrated_diagonal_objective=cal_diag,
          ratio=cal_diag / rtn_diag, code_mismatches=int((fresh_cal.codes != cal.codes).sum()))

    # Re-run GPTQ independently on nine real [output, group] slices.  Because
    # compensation is explicitly local to 64, each slice is a complete replay.
    gptq = artifacts["asym_local_gptq"]
    replay_bad = 0
    replay_codes = 0
    for n in (0, 17, W.shape[0] - 1):
        for c in (0, W.shape[1] // 128, W.shape[1] // 64 - 1):
            sl = slice(c * 64, (c + 1) * 64)
            base = A.AsymW3(cal.codes[n:n + 1, sl].clone(), cal.scales[c:c + 1, n:n + 1].clone(),
                            cal.offsets[c:c + 1, n:n + 1].clone())
            replay = local_gptq(W[n:n + 1, sl], H[sl, sl], base)
            expected = gptq.codes[n:n + 1, sl]
            replay_bad += int((replay.codes != expected).sum())
            replay_codes += 64
    cal_block = block_cov_loss(W.cuda(), cal.dequantize("cuda"), H)
    gptq_block = block_cov_loss(W.cuda(), gptq.dequantize("cuda"), H)
    check("optimizer.local_gptq_real_slice_replay_and_objective",
          replay_bad == 0 and gptq_block <= cal_block,
          replayed_codes=replay_codes, code_mismatches=replay_bad,
          calibrated_local_cov_objective=cal_block, gptq_local_cov_objective=gptq_block,
          ratio=gptq_block / cal_block,
          scope="within each serialized group only; cross-group covariance is not compensated")

    # Exact mixed-format calculation and selection replay.
    W4, _ = Q.w4_asym(W.cuda())
    mix, mixmeta = mixed_blocks(W.cuda(), gptq.dequantize("cuda"), W4, ex2.cuda())
    budget = int(3.75 * W.numel() // 8)
    check("mixed.block_selection_and_byte_budget",
          mixmeta["serialized_bytes_calculated"] <= budget and mixmeta["bpw"] <= 3.75,
          budget_bytes=budget, **mixmeta,
          mixed_finite=bool(torch.isfinite(mix).all()))

    # Real serialized activation artifacts: reconstruct from saved fp16 inputs.
    real_dir = os.path.join(paths.ARTIFACTS, "phaseB", "real_l14")
    act_ok = True
    act_details = {}
    for tag in ("down", "gate", "up", "q", "k", "o"):
        xp, ap = os.path.join(real_dir, tag + ".xf16"), os.path.join(real_dir, tag + ".act")
        if not os.path.exists(xp):
            act_ok = False
            act_details[tag] = {"error": "missing .xf16; rerun phaseb_prepare.py"}
            continue
        fields, rawx = read_raw(xp, b"XFP16V1\0", np.dtype("<f2"))
        m, k = fields[5], fields[3]
        X = torch.from_numpy(rawx.reshape(m, k)).float()
        q, xs, sums = quantize_acts(X)
        with open(ap, "rb") as f:
            af = RAW_HEADER.unpack(f.read(RAW_HEADER.size)); blobs = [f.read(z) for z in af[-3:]]
        qa = np.frombuffer(blobs[0], np.int8).reshape(m, k)
        xa = np.frombuffer(blobs[1], "<f4").reshape(m, k // 64)
        sa = np.frombuffer(blobs[2], "<i4").reshape(m, k // 64)
        qbad = int(np.count_nonzero(q.numpy() != qa)); sbad = int(np.count_nonzero(sums.numpy() != sa))
        xbad = int(np.count_nonzero(xs.numpy().view(np.uint32) != xa.view(np.uint32)))
        good = qbad == 0 and sbad == 0 and xbad == 0
        act_ok &= good
        act_details[tag] = {"q_mismatches": qbad, "sum_mismatches": sbad,
                            "scale_bit_mismatches": xbad, "values": int(m * k)}
    check("activation.saved_fp16_to_python_artifact_exact", act_ok, shapes=act_details)

    # Sampled output evaluation is deliberately recomputed from source tensors,
    # not copied from the prior JSON.  Full 40,960-row metrics are rerun by
    # phaseb_quality.py after this diagnostic passes.
    eval_rows = 0
    sample_d2 = {"rtn": 0.0, "cal": 0.0, "gptq": 0.0, "ref": 0.0}
    device = "cuda"
    Wd = W.to(device)
    qweights = {"rtn": saved.dequantize(device), "cal": cal.dequantize(device),
                "gptq": gptq.dequantize(device)}
    for domain in ("prose", "code", "math", "multi", "wt2test"):
        X = torch.load(os.path.join(src, "eval_" + domain + ".pt"))[:args.rows_per_domain].to(device)
        yref = X @ Wd.t()
        xq = Q.act_int8_engine(X, rotate=False)
        sample_d2["ref"] += yref.double().square().sum().item()
        for name, wq in qweights.items():
            sample_d2[name] += (xq @ wq.t() - yref).double().square().sum().item()
        eval_rows += X.shape[0]
    sampled = {k: sample_d2[k] / sample_d2["ref"] for k in ("rtn", "cal", "gptq")}
    check("metrics.sampled_real_heldout_ordering", sampled["cal"] < sampled["rtn"] and
          sampled["gptq"] <= sampled["cal"], rows=eval_rows, aggregate_energy=sampled)

    failures = [r["stage"] for r in records if not r["pass"]]
    out = {"meta": {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": args.seed,
                    "rows_per_domain": args.rows_per_domain,
                    "torch": torch.__version__, "cuda": torch.version.cuda,
                    "device": torch.cuda.get_device_name(0)},
           "summary": {"checks": len(records), "passed": len(records) - len(failures),
                       "failed": len(failures), "failures": failures},
           "checks": records}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["summary"], indent=2))
    print(os.path.abspath(args.out))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
