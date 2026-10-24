#!/usr/bin/env python3
"""QTIP 3-bit distortion screen using the pinned upstream quantizer.

The GPL-3.0 upstream checkout is kept as a separate, unmodified research
dependency under ``research/vendor/qtip_upstream``.  This file supplies only
Carthage data loading, transform/reconstruction checks, and result reporting.
It intentionally does not import or claim compatibility with QTIP's Ampere/
Lovelace MMA inference kernels.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.cluster.vq
import torch


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "research/vendor/qtip_upstream"
ACTS = ROOT / "research/w3/artifacts/acts/L14_down"
sys.path.insert(0, str(ROOT / "research/w3/w3c"))
import paths  # noqa: E402
import quant as carthage_quant  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_upstream():
    """Load only the upstream CPU/GPU quantizer without compiling MMA kernels."""
    lib = types.ModuleType("lib"); lib.__path__ = []
    utils = types.ModuleType("lib.utils"); utils.__path__ = []
    utils.clean = lambda: (torch.cuda.empty_cache() if torch.cuda.is_available() else None)
    lib.utils = utils
    codebook = types.ModuleType("lib.codebook"); codebook.__path__ = []; codebook.kdict = {}
    sys.modules.update({"lib": lib, "lib.utils": utils, "lib.codebook": codebook})
    stubs = {
        "lib.utils.kernel_check": {"has_kernel": lambda *unused: False},
        "lib.utils.kernel_decompress": {"decode_compressed": lambda *unused: None},
        "lib.utils.matmul_had": {"matmul_hadU_cuda": lambda value, *unused: value,
                                 "matmul_hadUt_cuda": lambda value, *unused: value},
    }
    for name, attributes in stubs.items():
        module = types.ModuleType(name); module.__dict__.update(attributes); sys.modules[name] = module
    glog = types.ModuleType("glog"); glog.info = print; sys.modules["glog"] = glog
    fast_hadamard = types.ModuleType("fast_hadamard_transform")
    fast_hadamard.hadamard_transform = lambda value, scale: value * scale
    sys.modules["fast_hadamard_transform"] = fast_hadamard
    hadamard = load_module("qtip_upstream_hadamard", UPSTREAM / "lib/utils/matmul_had.py")
    bitshift = load_module("qtip_upstream_bitshift", UPSTREAM / "lib/codebook/bitshift.py")
    ldlq = load_module("qtip_upstream_ldlq", UPSTREAM / "lib/algo/ldlq.py")
    math_utils = load_module("qtip_upstream_math", UPSTREAM / "lib/utils/math_utils.py")
    return bitshift, ldlq, math_utils, hadamard


def make_tlut(path: Path, seed: int, samples: int = 1 << 20) -> torch.Tensor:
    if path.is_file():
        record = torch.load(path, map_location="cpu", weights_only=True)
        if record.get("seed") != seed or record.get("samples") != samples:
            raise RuntimeError(f"{path}: cached LUT provenance mismatch")
        return record["tlut"]
    torch.manual_seed(seed)
    initial = torch.randn(1 << 9, 2).numpy()
    data = torch.randn(samples, 2).numpy()
    centers, _ = scipy.cluster.vq.kmeans(data, initial, iter=20, check_finite=True, seed=seed)
    tlut = torch.from_numpy(centers).float()
    tlut = tlut / tlut.std(unbiased=False) * 0.9682458365518543
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tlut": tlut, "seed": seed, "samples": samples}, path)
    return tlut


def inverse_weight(rotated: torch.Tensor, su: torch.Tensor, sv: torch.Tensor, hadamard) -> torch.Tensor:
    right = hadamard.matmul_hadU(rotated) * su
    output = hadamard.matmul_hadU(right.t()).t()
    return output * sv[:, None]


def transform_weight_checked(weight: torch.Tensor, su: torch.Tensor, sv: torch.Tensor, hadamard) -> torch.Tensor:
    # Exact upstream incoherence transform from quantize_finetune_decoder_layer.
    rotated = hadamard.matmul_hadUt(hadamard.matmul_hadUt(weight.t() * sv).t() * su)
    reconstructed = inverse_weight(rotated, su, sv, hadamard)
    relative = float(torch.linalg.vector_norm(reconstructed - weight) /
                     torch.linalg.vector_norm(weight).clamp_min(1e-30))
    if relative > 2e-5:
        raise RuntimeError(f"incoherence transform inverse failed: relative L2 {relative}")
    return rotated


def transform_hessian(hessian: torch.Tensor, su: torch.Tensor, hadamard) -> torch.Tensor:
    transformed = hadamard.matmul_hadUt(hadamard.matmul_hadUt(hessian * su).t() * su)
    return (transformed + transformed.t()) * 0.5


def metrics(reference: torch.Tensor, prediction: torch.Tensor) -> dict:
    difference = (prediction - reference).double()
    rel = torch.linalg.vector_norm(difference, dim=1) / torch.linalg.vector_norm(reference.double(), dim=1).clamp_min(1e-12)
    return {"squared_error": float(difference.square().sum()),
            "reference_energy": float(reference.double().square().sum()),
            "relative_l2_p50": float(torch.quantile(rel.float(), 0.5)),
            "relative_l2_p99": float(torch.quantile(rel.float(), 0.99)),
            "cosine_mean": float(torch.nn.functional.cosine_similarity(prediction.double(), reference.double()).mean())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--scale-override", type=float, default=0.9,
                        help="upstream Wscale divisor; official example uses 0.9")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    out = (ROOT / args.out).resolve() if not args.out.is_absolute() else args.out.resolve()
    artifact = (ROOT / args.artifact).resolve() if not args.artifact.is_absolute() else args.artifact.resolve()
    for path in (out, artifact):
        try: path.relative_to(ROOT)
        except ValueError as exc: parser.error(f"output must stay inside repository: {exc}")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    bitshift, ldlq, math_utils, hadamard = load_upstream()
    upstream_commit = __import__("subprocess").check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if args.scale_override <= 0:
        parser.error("--scale-override must be positive")
    tlut_path = ROOT / "research/qtip/kmeans_9_2_seed20261021_n1048576.pt"
    tlut = make_tlut(tlut_path, args.seed).cuda()
    codebook = bitshift.bitshift_codebook(16, 3, 2, 9, "quantlut_sym", tlut=tlut).cuda()
    if hasattr(codebook.update, "_torchdynamo_orig_callable"):
        codebook.update = codebook.update._torchdynamo_orig_callable.__get__(codebook, type(codebook))
    codebook.fakeinf = torch.tensor(torch.inf, device="cuda")

    weight = torch.load(ACTS / "W_bf16.pt", map_location="cpu", weights_only=True).float().cuda()
    stats = torch.load(ACTS / "calib_stats.pt", map_location="cpu", weights_only=True)
    hessian = stats["H"].float().cuda()
    m, n = weight.shape
    if (m, n) != (1024, 3072):
        raise RuntimeError(f"unexpected projection shape {(m, n)}")
    su = (torch.randn(n, device="cuda").sign() + 1e-5).sign()
    sv = (torch.randn(m, device="cuda").sign() + 1e-5).sign()
    rotated = transform_weight_checked(weight, su, sv, hadamard)
    rotated_hessian = transform_hessian(hessian, su, hadamard)
    diag_mean = rotated_hessian.diagonal().mean()
    rotated_hessian.diagonal().add_(args.damp * diag_mean.clamp_min(1e-8))
    decomposition = math_utils.block_LDL(rotated_hessian, 16)
    if decomposition is None:
        raise RuntimeError("QTIP block LDL decomposition failed")
    feedback, _ = decomposition
    diagonal = torch.arange(n, device="cuda"); feedback[diagonal, diagonal] = 0
    scale = (rotated.square().mean().sqrt() /
             (codebook.lut.double().square().mean().sqrt().float() * args.scale_override))
    normalized = rotated / scale
    qargs = SimpleNamespace(td_x=16, td_y=16, V=2)
    torch.cuda.synchronize(); start = time.time()
    quantized_rotated, indices = ldlq.LDLQ(normalized, feedback, codebook, qargs, for_kernel=False)
    torch.cuda.synchronize(); quantize_seconds = time.time() - start
    quantized_rotated *= scale
    quantized = inverse_weight(quantized_rotated, su, sv, hadamard)

    blocks = indices.reshape(m // 16, 16, n // 16, 8).transpose(1, 2).reshape(-1, 128)
    packed = codebook.pack_trellis(blocks)
    unpacked_blocks = codebook.unpack_trellis(packed, 256)
    if not torch.equal(blocks, unpacked_blocks):
        raise RuntimeError("QTIP packed trellis round trip failed")
    loaded_rotated = codebook.recons(unpacked_blocks).transpose(0, 1).transpose(1, 2).reshape(
        m // 16, n // 16, 16, 16).transpose(1, 2).reshape(m, n) * scale
    serialization_max_abs = float((loaded_rotated - quantized_rotated).abs().max())
    if serialization_max_abs != 0:
        raise RuntimeError(f"QTIP serialized reconstruction mismatch {serialization_max_abs}")
    artifact.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": "carthage.qtip3_screen.v1", "packed": packed.cpu(), "su": su.half().cpu(),
                "sv": sv.half().cpu(), "scale": scale.cpu(), "tlut": tlut.half().cpu(),
                "upstream_commit": upstream_commit}, artifact)

    shipped, shipped_bpw, hadamard = carthage_quant.load_cbin_linear(paths.SHIPPED_CBIN, "layers.14.down")
    if not hadamard:
        raise RuntimeError("shipped W4 reference is not in Hadamard basis")
    domains = {}
    for name in ("code", "wt2test"):
        activation = torch.load(ACTS / f"eval_{name}.pt", map_location="cpu", weights_only=True).cuda()
        reference = activation @ weight.t()
        qtip_input = carthage_quant.act_int8_engine(activation, rotate=False)
        shipped_input = carthage_quant.act_int8_engine(activation, rotate=True)
        qtip_metrics = metrics(reference, qtip_input @ quantized.t())
        shipped_metrics = metrics(reference, shipped_input @ shipped.cuda().t())
        qtip_metrics["squared_error_vs_shipped_w4"] = (qtip_metrics["squared_error"] /
                                                        shipped_metrics["squared_error"])
        domains[name] = {"qtip3": qtip_metrics, "shipped_w4": shipped_metrics}
        del activation, reference, qtip_input, shipped_input
    serialized_bytes = artifact.stat().st_size
    report = {
        "schema": "carthage.qtip3_distortion_screen.v1",
        "classification": "measured projection distortion; no SM75 kernel or complete-model quality claim",
        "upstream": {"url": "https://github.com/Cornell-RelaxML/qtip", "commit": upstream_commit,
                     "license": "GPL-3.0", "checkout": str(UPSTREAM.relative_to(ROOT))},
        "tensor": "model.layers.14.mlp.down_proj", "shape": [m, n], "seed": args.seed,
        "quantizer": {"L": 16, "K": 3, "V": 2, "tlut_bits": 9, "decode_mode": "quantlut_sym",
                      "td_x": 16, "td_y": 16, "damp": args.damp,
                      "scale_override": args.scale_override},
        "calibration_tokens": int(stats["n_tokens"]), "quantize_seconds": quantize_seconds,
        "artifact": str(artifact.relative_to(ROOT)), "artifact_sha256": sha256(artifact),
        "serialized_bytes": serialized_bytes, "serialized_bpw_file": 8 * serialized_bytes / (m * n),
        "logical_trellis_bpw": 3.0, "serialization_max_abs": serialization_max_abs,
        "domains": domains,
        "runtime_gate": {"sm75_kernel_available": False,
                         "reason": "upstream kernels target FP16 MMA tile decoding; no TU117 DP4A kernel is provided"},
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("@json " + json.dumps({"stage": "complete", "out": str(out), "domains": domains,
                                  "quantize_seconds": quantize_seconds}, sort_keys=True))


if __name__ == "__main__":
    main()
