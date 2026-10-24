"""Deterministic fixed-codebook W3 format and activation-diagonal affine fitter.

The packed code layout is exactly the coalesced six-word layout used by the
existing SM75 W3 kernels.  Unlike uniform asymmetric W3, code ``q`` maps to
``scale * codebook[q] + offset``.  The eight signed int8 codebook entries are
stored in the artifact header; scales and offsets are FP16 in CUDA order
``[K/group, N]``.
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
from dataclasses import dataclass

import numpy as np
import torch

from asym_format import GROUP, WORDS_PER_GROUP, pack_codes, unpack_codes


MAGIC = b"W3LUT1\0\0"
VERSION = 1
# 80 bytes: fixed-size and naturally aligned.  Header cost is included in all
# serialized-bpw reports instead of disappearing into a theoretical formula.
HEADER = struct.Struct("<8s7I8b3Q12x")


def _canonical_int8(points: np.ndarray) -> np.ndarray:
    """Remove affine degrees of freedom and round a sorted codebook to int8."""
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (8,) or not np.isfinite(p).all() or not np.all(p[1:] > p[:-1]):
        raise ValueError("codebook must contain eight finite, strictly increasing entries")
    p = (p - p[0]) * (254.0 / (p[-1] - p[0])) - 127.0
    q = np.rint(p).astype(np.int16)
    q[0], q[-1] = -127, 127
    # Rounding cannot normally collide at eight levels, but make the contract
    # explicit rather than serializing an ambiguous LUT.
    for i in range(1, 8):
        q[i] = max(q[i], q[i - 1] + 1)
    if q[-1] > 127:
        raise ValueError("int8 canonicalization produced duplicate levels")
    return q.astype(np.int8)


def gaussian_codebook(iterations: int = 100) -> np.ndarray:
    """Eight Lloyd-Max centroids for a unit normal, canonicalized to int8."""
    # Quantile initialization via torch avoids a scipy dependency.  Updating
    # with the analytic truncated-normal mean is deterministic.
    probs = torch.arange(8, dtype=torch.float64).add_(0.5).div_(8)
    centroids = (math.sqrt(2.0) * torch.erfinv(2 * probs - 1)).numpy()

    def phi(x: float) -> float:
        return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

    def cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    for _ in range(iterations):
        edges = np.concatenate(([-np.inf], (centroids[:-1] + centroids[1:]) * 0.5, [np.inf]))
        updated = np.empty(8, dtype=np.float64)
        for i in range(8):
            a, b = float(edges[i]), float(edges[i + 1])
            pa = 0.0 if math.isinf(a) and a < 0 else cdf(a)
            pb = 1.0 if math.isinf(b) and b > 0 else cdf(b)
            fa = 0.0 if math.isinf(a) else phi(a)
            fb = 0.0 if math.isinf(b) else phi(b)
            updated[i] = (fa - fb) / max(pb - pa, 1e-30)
        if np.max(np.abs(updated - centroids)) < 1e-13:
            centroids = updated
            break
        centroids = updated
    return _canonical_int8(centroids)


def fit_empirical_codebook(samples: np.ndarray, iterations: int = 80) -> np.ndarray:
    """Fit a global scalar eight-centroid LUT to normalized training weights."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size < 1024 or not np.isfinite(x).all():
        raise ValueError("empirical LUT requires at least 1024 finite samples")
    c = gaussian_codebook().astype(np.float32)
    c = c / np.sqrt(np.mean(c * c))
    for _ in range(iterations):
        labels = np.abs(x[:, None] - c[None, :]).argmin(1)
        updated = c.copy()
        for i in range(8):
            values = x[labels == i]
            if values.size:
                updated[i] = values.mean(dtype=np.float64)
        updated.sort()
        if float(np.max(np.abs(updated - c))) < 1e-7:
            c = updated
            break
        c = updated
    return _canonical_int8(c)


@dataclass
class LutW3:
    codes: torch.Tensor  # uint8 [N,K]
    scales: torch.Tensor  # fp16 [K/64,N]
    offsets: torch.Tensor  # fp16 [K/64,N]
    codebook: np.ndarray  # int8 [8]
    flags: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.codes.shape[0]), int(self.codes.shape[1])

    def validate(self) -> None:
        n, k = self.shape
        if self.codes.dtype != torch.uint8 or self.codes.shape != (n, k) or k % GROUP:
            raise ValueError("invalid W3-LUT code tensor")
        if int(self.codes.min()) < 0 or int(self.codes.max()) > 7:
            raise ValueError("W3-LUT code outside 0..7")
        if self.scales.shape != (k // GROUP, n) or self.offsets.shape != self.scales.shape:
            raise ValueError("invalid W3-LUT metadata shape")
        if self.scales.dtype != torch.float16 or self.offsets.dtype != torch.float16:
            raise ValueError("W3-LUT metadata must be FP16")
        if not bool(torch.isfinite(self.scales).all() and torch.isfinite(self.offsets).all()):
            raise ValueError("non-finite W3-LUT metadata")
        if not bool((self.scales > 0).all()):
            raise ValueError("W3-LUT scales must be positive")
        cb = np.asarray(self.codebook)
        if cb.dtype != np.int8 or cb.shape != (8,) or not np.all(cb[1:] > cb[:-1]):
            raise ValueError("invalid W3-LUT codebook")

    def dequantize(self, device: str | torch.device | None = None) -> torch.Tensor:
        self.validate()
        n, k = self.shape
        dev = device if device is not None else self.codes.device
        lut = torch.from_numpy(self.codebook.copy()).to(dev).float()
        q = self.codes.to(dev).long().reshape(n, k // GROUP, GROUP)
        levels = lut[q]
        s = self.scales.to(dev).t().float().unsqueeze(-1)
        o = self.offsets.to(dev).t().float().unsqueeze(-1)
        return (levels * s + o).reshape(n, k)

    def payload_bytes(self) -> int:
        n, k = self.shape
        return k // GROUP * WORDS_PER_GROUP * n * 4 + 2 * (k // GROUP * n * 2)

    def serialized_bytes(self) -> int:
        return HEADER.size + self.payload_bytes()

    def serialized_bpw(self) -> float:
        n, k = self.shape
        return 8.0 * self.serialized_bytes() / (n * k)


def quantize_affine_lut(W: torch.Tensor, codebook: np.ndarray, hdiag: torch.Tensor | None = None,
                        iterations: int = 6, row_block: int = 256) -> LutW3:
    """Fit per-group affine metadata with activation-diagonal weighted LS.

    Code assignment and metadata fitting alternate.  The final assignment uses
    FP16-round-tripped scale/offset, exactly matching serialized execution.
    """
    if W.ndim != 2 or W.shape[1] % GROUP:
        raise ValueError("W must be [N,K] with K divisible by 64")
    dev = W.device
    n, k = map(int, W.shape)
    ng = k // GROUP
    lut_np = np.asarray(codebook, dtype=np.int8)
    if lut_np.shape != (8,) or not np.all(lut_np[1:] > lut_np[:-1]):
        raise ValueError("codebook must be eight strictly increasing int8 values")
    lut = torch.from_numpy(lut_np.copy()).to(dev).float()
    if hdiag is None:
        hw = torch.ones((1, ng, GROUP), dtype=torch.float32, device=dev)
    else:
        if hdiag.shape != (k,) or not bool(torch.isfinite(hdiag).all()):
            raise ValueError("hdiag must be a finite [K] tensor")
        floor = hdiag.float().mean().clamp(min=1e-20) * 1e-8
        hw = hdiag.float().clamp(min=floor).reshape(1, ng, GROUP).to(dev)
    sw = hw.sum(-1)  # [1,ng]
    all_codes = torch.empty((n, k), dtype=torch.uint8, device="cpu")
    all_scales = torch.empty((ng, n), dtype=torch.float16, device="cpu")
    all_offsets = torch.empty_like(all_scales)
    lmin, lmax = float(lut[0]), float(lut[-1])

    for r0 in range(0, n, row_block):
        r1 = min(n, r0 + row_block)
        g = W[r0:r1].detach().float().reshape(r1 - r0, ng, GROUP)
        lo, hi = g.amin(-1), g.amax(-1)
        scale = ((hi - lo) / (lmax - lmin)).clamp(min=6e-8)
        offset = lo - scale * lmin
        codes = torch.zeros_like(g, dtype=torch.long)
        for _ in range(iterations):
            normalized = (g - offset.unsqueeze(-1)) / scale.unsqueeze(-1)
            codes = (normalized.unsqueeze(-1) - lut.reshape(1, 1, 1, 8)).abs().argmin(-1)
            c = lut[codes]
            a = (hw * c * c).sum(-1)
            b = (hw * c).sum(-1)
            d = (hw * c * g).sum(-1)
            e = (hw * g).sum(-1)
            den = a * sw - b * b
            new_scale = (d * sw - e * b) / den.clamp(min=1e-20)
            new_offset = (a * e - b * d) / den.clamp(min=1e-20)
            valid = torch.isfinite(new_scale) & torch.isfinite(new_offset) & (new_scale > 5.96e-8) & (den > 1e-20)
            scale = torch.where(valid, new_scale, scale)
            offset = torch.where(valid, new_offset, offset)

        # Serialize metadata first, then select the codes consumed with those
        # exact values.  This avoids optimistic FP32-fit quality.
        scale = scale.clamp(min=6e-8).half().float()
        offset = offset.half().float()
        normalized = (g - offset.unsqueeze(-1)) / scale.unsqueeze(-1)
        codes = (normalized.unsqueeze(-1) - lut.reshape(1, 1, 1, 8)).abs().argmin(-1)
        all_codes[r0:r1] = codes.reshape(r1 - r0, k).to(torch.uint8).cpu()
        all_scales[:, r0:r1] = scale.t().half().cpu()
        all_offsets[:, r0:r1] = offset.t().half().cpu()

    result = LutW3(all_codes.contiguous(), all_scales.contiguous(), all_offsets.contiguous(), lut_np.copy())
    result.validate()
    return result


def _fit_group_params_gpu(W: torch.Tensor, lut: torch.Tensor, iterations: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Unweighted affine fit for one error-updated GPTQ group, kept on device."""
    lo, hi = W.amin(-1), W.amax(-1)
    scale = ((hi - lo) / float(lut[-1] - lut[0])).clamp(min=6e-8)
    offset = lo - scale * lut[0]
    count = float(W.shape[1])
    for _ in range(iterations):
        codes = ((W - offset[:, None]) / scale[:, None]).unsqueeze(-1)
        codes = (codes - lut.reshape(1, 1, 8)).abs().argmin(-1)
        c = lut[codes]
        a = (c * c).sum(-1)
        b = c.sum(-1)
        d = (c * W).sum(-1)
        e = W.sum(-1)
        den = a * count - b * b
        new_scale = (d * count - e * b) / den.clamp(min=1e-20)
        new_offset = (a * e - b * d) / den.clamp(min=1e-20)
        valid = torch.isfinite(new_scale) & torch.isfinite(new_offset) & (new_scale > 5.96e-8) & (den > 1e-20)
        scale = torch.where(valid, new_scale, scale)
        offset = torch.where(valid, new_offset, offset)
    return scale.clamp(min=6e-8).half().float(), offset.half().float()


@torch.no_grad()
def gptq_affine_lut(W: torch.Tensor, H: torch.Tensor, codebook: np.ndarray, *, act_order: bool = True,
                    block: int = 128, damp: float = 0.01, iterations: int = 6,
                    name: str = "W3-LUT") -> LutW3:
    """Full-Hessian GPTQ error feedback with a fixed int8 scalar codebook.

    Groups remain static under activation order, so the serialized format has
    no permutation metadata.  This is the strongest fair scalar-LUT screen;
    it changes the quantizer, not the eventual CUDA representation.
    """
    from gptq_olmoe import _inv_chol_upper  # imported lazily; scripts/ is supplied by the caller

    if W.ndim != 2 or H.shape != (W.shape[1], W.shape[1]) or W.shape[1] % GROUP or block % GROUP:
        raise ValueError("invalid W/H/group/block dimensions for W3-LUT GPTQ")
    dev = W.device
    n, k = map(int, W.shape)
    lut_np = np.asarray(codebook, dtype=np.int8)
    lut = torch.from_numpy(lut_np.copy()).to(dev).float()
    work = W.detach().float().clone()
    hessian = H.detach().float().clone()
    diag = torch.diagonal(hessian)
    dead = diag == 0
    hessian[dead, dead] = 1
    work[:, dead] = 0
    scales = torch.zeros((k // GROUP, n), dtype=torch.float32, device=dev)
    offsets = torch.zeros_like(scales)
    if act_order:
        for g0 in range(0, k, GROUP):
            scales[g0 // GROUP], offsets[g0 // GROUP] = _fit_group_params_gpu(
                work[:, g0:g0 + GROUP], lut, iterations)
        perm = torch.argsort(torch.diagonal(hessian), descending=True)
        work, hessian = work[:, perm], hessian[perm][:, perm]
    else:
        perm = torch.arange(k, device=dev)
    dmean = torch.diagonal(hessian).mean()
    hessian.diagonal().add_(damp * dmean)
    hinv = _inv_chol_upper(hessian, damp * dmean.item(), name)
    codes = torch.zeros((n, k), dtype=torch.uint8, device=dev)
    for i1 in range(0, k, block):
        i2 = min(k, i1 + block)
        width = i2 - i1
        w1 = work[:, i1:i2].clone()
        errors = torch.zeros_like(w1)
        hi = hinv[i1:i2, i1:i2]
        for i in range(width):
            col = i1 + i
            original_col = int(perm[col])
            gi = original_col // GROUP
            if not act_order and col % GROUP == 0:
                scales[gi], offsets[gi] = _fit_group_params_gpu(w1[:, i:i + GROUP], lut, iterations)
            s, o = scales[gi], offsets[gi]
            w = w1[:, i]
            q = ((w - o) / s).unsqueeze(-1)
            q = (q - lut.reshape(1, 8)).abs().argmin(-1)
            codes[:, col] = q.to(torch.uint8)
            dequant = lut[q] * s + o
            err = (w - dequant) / hi[i, i]
            w1[:, i:] -= err[:, None] * hi[i, i:][None, :]
            errors[:, i] = err
        work[:, i2:] -= errors @ hinv[i1:i2, i2:]
    if act_order:
        ordered = torch.empty_like(codes)
        ordered[:, perm] = codes
        codes = ordered
    result = LutW3(codes.cpu().contiguous(), scales.half().cpu().contiguous(),
                   offsets.half().cpu().contiguous(), lut_np.copy(), flags=int(act_order))
    result.validate()
    return result


def write(path: str | os.PathLike[str], artifact: LutW3) -> dict:
    artifact.validate()
    n, k = artifact.shape
    packed = pack_codes(artifact.codes)
    qb = packed.astype("<u4", copy=False).tobytes(order="C")
    sb = artifact.scales.numpy().astype("<f2", copy=False).tobytes(order="C")
    ob = artifact.offsets.numpy().astype("<f2", copy=False).tobytes(order="C")
    header = HEADER.pack(MAGIC, VERSION, n, k, GROUP, WORDS_PER_GROUP, artifact.flags, 0,
                         *map(int, artifact.codebook), len(qb), len(sb), len(ob))
    path = os.fspath(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "wb") as f:
        f.write(header)
        f.write(qb)
        f.write(sb)
        f.write(ob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return {"path": os.path.abspath(path), "n": n, "k": k, "serialized_bytes": os.path.getsize(path),
            "serialized_bpw": artifact.serialized_bpw(), "sha256": digest,
            "codebook": artifact.codebook.astype(int).tolist()}


def read(path: str | os.PathLike[str]) -> LutW3:
    with open(path, "rb") as f:
        raw = f.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError("truncated W3-LUT header")
        fields = HEADER.unpack(raw)
        magic, version, n, k, group, wpc, flags, reserved = fields[:8]
        codebook = np.asarray(fields[8:16], dtype=np.int8)
        qbytes, sbytes, obytes = fields[16:19]
        if magic != MAGIC or version != VERSION or reserved or group != GROUP or wpc != WORDS_PER_GROUP or k % GROUP:
            raise ValueError("invalid W3-LUT header")
        expect_q = k // GROUP * WORDS_PER_GROUP * n * 4
        expect_m = k // GROUP * n * 2
        if (qbytes, sbytes, obytes) != (expect_q, expect_m, expect_m):
            raise ValueError("invalid W3-LUT blob sizes")
        qraw, sraw, oraw = f.read(qbytes), f.read(sbytes), f.read(obytes)
        if len(qraw) != qbytes or len(sraw) != sbytes or len(oraw) != obytes or f.read(1):
            raise ValueError("truncated or trailing W3-LUT data")
    packed = np.frombuffer(qraw, dtype="<u4").reshape(k // GROUP * WORDS_PER_GROUP, n)
    codes = unpack_codes(packed, n, k)
    scales = torch.from_numpy(np.frombuffer(sraw, dtype="<f2").copy().reshape(k // GROUP, n))
    offsets = torch.from_numpy(np.frombuffer(oraw, dtype="<f2").copy().reshape(k // GROUP, n))
    artifact = LutW3(codes, scales, offsets, codebook, flags)
    artifact.validate()
    return artifact
