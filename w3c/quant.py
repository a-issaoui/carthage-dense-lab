"""Quantizers, engine-matching INT8 activations, selective-correction formats and exact bit accounting.

Matrix layout everywhere: W [N, K] (nn.Linear: N outputs, K inputs); groups of 64 run along K.
All "dequantized" weights are the fp32 values a kernel would compute with (fp16 scales/offsets round-tripped).

Engine formats reproduced by the vendored runtime/qlinear.py quantizer and
kernels/carthage_qlinear.cu activation kernel in this standalone repository.
"""
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

G = 64


# ---------------------------------------------------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------------------------------------------------
def hadamard64(device) -> torch.Tensor:
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < 64:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / 8.0  # orthonormal and symmetric: R = R^T = R^-1


def rotate(t: torch.Tensor) -> torch.Tensor:
    """Every 64-wide block of the last dim times R (applies to activations x -> xR and to weights W -> WR)."""
    shp = t.shape
    return (t.reshape(*shp[:-1], shp[-1] // 64, 64) @ hadamard64(t.device)).reshape(shp)


def act_int8(x: torch.Tensor) -> torch.Tensor:
    """Torch simulation of activation quantization, returned dequantized.

    This is mathematically equivalent to the engine, but not guaranteed bit
    identical at exact rounding boundaries because nvcc's generated reciprocal
    can differ from a Torch elementwise division.  Use act_int8_engine for
    measured quality claims on CUDA hardware.
    """
    v = x.half().float().reshape(*x.shape[:-1], x.shape[-1] // 64, 64)
    amax = v.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    q = torch.round(v * (127.0 / amax)).clamp(-127, 127)
    return (q * (amax / 127.0)).reshape(x.shape)


_CARTHAGE_QLINEAR = None


def _production_qlinear():
    """Load the CUDA extension built from this repository, never a sibling checkout."""
    global _CARTHAGE_QLINEAR
    if _CARTHAGE_QLINEAR is None:
        root = next((p for p in Path(__file__).resolve().parents if (p / "setup.py").is_file()), None)
        if root is None:
            raise RuntimeError("cannot locate standalone repository root from w3c/quant.py")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            import carthage_qlinear  # type: ignore
        except ImportError as exc:
            raise RuntimeError(f"standalone CUDA extension is unavailable; run `make python-ext` in {root}") from exc
        _CARTHAGE_QLINEAR = carthage_qlinear
    return _CARTHAGE_QLINEAR


def act_int8_components_engine(x: torch.Tensor, rotate: bool = False):
    """Run Carthage's actual CUDA activation quantizer and expose q/xs/asum.

    Input rounding and optional Hadamard ordering now exactly match production:
    the original activation is first converted to fp16; ROT then performs its
    butterfly in fp32 registers without an extra fp16 rounding afterward.
    """
    assert x.is_cuda and x.ndim == 2 and x.shape[1] % G == 0
    a, xs, asum = _production_qlinear().quantize_per_token(x.half().contiguous(), rotate)
    q = a.contiguous().view(torch.int8).reshape_as(x)
    return q, xs, asum


def act_int8_engine(x: torch.Tensor, rotate: bool = False) -> torch.Tensor:
    q, xs, _ = act_int8_components_engine(x, rotate)
    return (q.float().reshape(x.shape[0], -1, G) * xs.float().unsqueeze(-1)).reshape_as(x)


# ---------------------------------------------------------------------------------------------------------------------
# Weight quantizers (round-to-nearest, group 64). Each returns (dequantized W [N, K] fp32, bits per weight).
# ---------------------------------------------------------------------------------------------------------------------
def _groups(W: torch.Tensor) -> torch.Tensor:
    N, K = W.shape
    return W.float().reshape(N, K // G, G)


def _f16(t: torch.Tensor) -> torch.Tensor:
    return t.half().float()


def w4_asym(W):
    """Shipped engine W4 (RTN): q in 0..15, w = s*q + min, fp16 scale and offset. 32 B codes + 4 B meta per 64."""
    g = _groups(W)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    s = _f16(((hi - lo) / 15.0).clamp(min=1e-8)).clamp(min=6e-8)
    o = _f16(lo)
    q = torch.clamp(torch.round((g - o) / s), 0, 15)
    return (q * s + o).reshape(W.shape), 4 + 32 / G


def w8_sym(W):
    g = _groups(W)
    s = _f16((g.abs().amax(-1, keepdim=True) / 127.0).clamp(min=1e-8)).clamp(min=6e-8)
    return (torch.clamp(torch.round(g / s), -127, 127) * s).reshape(W.shape), 8 + 16 / G


def w3_sym(W):
    """Milestone-1 base: symmetric levels -3..+3 (code 8 unused), s = absmax/3, fp16 scale only. 26 B per 64."""
    g = _groups(W)
    s = _f16((g.abs().amax(-1, keepdim=True) / 3.0).clamp(min=1e-8)).clamp(min=6e-8)
    return (torch.clamp(torch.round(g / s), -3, 3) * s).reshape(W.shape), 3 + 16 / G


def w3_asym(W):
    """Ablation: 8 levels 0..7, w = s*q + min, fp16 scale and offset. 28 B per 64."""
    g = _groups(W)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    s = _f16(((hi - lo) / 7.0).clamp(min=1e-8)).clamp(min=6e-8)
    o = _f16(lo)
    q = torch.clamp(torch.round((g - o) / s), 0, 7)
    return (q * s + o).reshape(W.shape), 3 + 32 / G


QUANTIZERS = {"w4_asym": w4_asym, "w8_sym": w8_sym, "w3_sym": w3_sym, "w3_asym": w3_asym}


# ---------------------------------------------------------------------------------------------------------------------
# Shipped artifact reader (GPTQ + Hadamard W4): returns the effective [N, K] weight in the ROTATED basis (W R)
# ---------------------------------------------------------------------------------------------------------------------
_W4_SLOT = [0, 2, 4, 6, 1, 3, 5, 7]  # nibble slot of k-offset 0..7 (runtime/qlinear.py)


def load_cbin_linear(path: str, name: str):
    with open(path, "rb") as f:
        if f.read(8) != b"CBIN0001":  # not an assert: python -O would skip the read
            raise SystemExit("not a CBIN0001 file")
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        meta, ten = h["linears"][name], h["tensors"]
        base = (16 + n + 255) // 256 * 256  # blobs start after the header, padded to 256

        def get(t, dtype):
            f.seek(base + ten[t]["offset"])
            raw = f.read(ten[t]["nbytes"])
            return torch.frombuffer(bytearray(raw), dtype=dtype).reshape(ten[t]["shape"])

        assert meta["bits"] == 4 and meta["group"] == G, meta
        qw = get(f"{name}.qweight", torch.int32).to(torch.int64) & 0xFFFFFFFF
        sc = get(f"{name}.scales", torch.float16).float()
        of = get(f"{name}.offsets", torch.float16).float()
    Kp, N = qw.shape
    q = torch.empty(Kp, 8, N, dtype=torch.int64)
    for k in range(8):
        q[:, k, :] = (qw >> (4 * _W4_SLOT[k])) & 0xF
    q = q.reshape(Kp * 8, N).float()
    w = q * sc.repeat_interleave(G, 0) + of.repeat_interleave(G, 0)  # [K, N]
    nbytes = sum(ten[t]["nbytes"] for t in ten if t.startswith(name + "."))
    return w.t().contiguous(), 8 * nbytes / (N * Kp * 8), bool(h["config"].get("hadamard", False))


# ---------------------------------------------------------------------------------------------------------------------
# Selective input-channel correction
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Correction:
    idx: torch.Tensor  # sorted selected input channels
    R: torch.Tensor  # [N, n] dequantized residual columns
    bits_total: int  # serialized bits of residuals + per-column scales + indices


RESIDUAL_FORMATS = {"bf16": (16, 0), "int8": (8, 16), "int4": (4, 16)}  # value bits, per-column scale bits
INDEX_BITS = 16


def quantize_residual(E: torch.Tensor, fmt: str) -> torch.Tensor:
    if fmt == "bf16":
        return E.bfloat16().float()
    qmax = {"int8": 127, "int4": 7}[fmt]
    s = _f16((E.abs().amax(0, keepdim=True) / qmax).clamp(min=1e-10)).clamp(min=6e-8)
    return torch.clamp(torch.round(E / s), -qmax, qmax) * s


def channel_scores(err: torch.Tensor, ex2: torch.Tensor, kind: str = "act") -> torch.Tensor:
    """S_j = E[x_j^2] * sum_i err_ij^2 (spec heuristic). Controls: 'weight' drops E[x^2]; 'random' is random."""
    if kind == "act":
        return ex2 * err.square().sum(0)
    if kind == "weight":
        return err.square().sum(0)
    if kind == "random":
        g = torch.Generator(device="cpu").manual_seed(0)
        return torch.rand(err.shape[1], generator=g).to(err.device)
    raise ValueError(kind)


def build_correction(W: torch.Tensor, Wq: torch.Tensor, ex2: torch.Tensor, fraction: float, fmt: str,
                     score: str = "act") -> Optional[Correction]:
    N, K = W.shape
    n = int(round(fraction * K))
    if n == 0:
        return None
    err = W.float() - Wq
    idx = torch.topk(channel_scores(err, ex2, score), n).indices.sort().values
    R = quantize_residual(err[:, idx], fmt)
    vb, sb = RESIDUAL_FORMATS[fmt]
    return Correction(idx, R, n * (N * vb + sb + INDEX_BITS))


def effective_bpw(base_bpw: float, corr: Optional[Correction], N: int, K: int) -> float:
    return base_bpw + (corr.bits_total / (N * K) if corr is not None else 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# Metrics (BF16-weight, fp32-activation reference)
# ---------------------------------------------------------------------------------------------------------------------
def output_metrics(y_ref: torch.Tensor, y_hat: torch.Tensor, eps: float = 1e-6) -> dict:
    d = (y_hat - y_ref).double()
    yr = y_ref.double()
    rel = d.norm(dim=1) / yr.norm(dim=1).clamp(min=eps)
    cos = torch.nn.functional.cosine_similarity(y_hat.double(), yr, dim=1)
    return {
        "cos_mean": cos.mean().item(),
        "cos_p01": torch.quantile(cos.float(), 0.01).item(),
        "rel_p50": torch.quantile(rel.float(), 0.50).item(),
        "rel_p99": torch.quantile(rel.float(), 0.99).item(),
        "energy": (d.square().sum() / yr.square().sum()).item(),  # aggregate relative squared error
    }
