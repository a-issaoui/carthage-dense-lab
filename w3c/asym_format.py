"""Deterministic serialized group-64 asymmetric W3 format used by Phase B.

The on-disk layout is deliberately the CUDA layout; deserialization never expands the
matrix to fp16:

  64-byte little-endian header
  qweight [K/64 * 6, N] uint32   (24 bytes per 64 weights)
  scales  [K/64, N] fp16
  offsets [K/64, N] fp16

Codes are 0..7 and the effective weight is ``scale * code + offset``.  The six-word
packing is identical to the Phase-A W3 kernel, so every load is coalesced along N.
"""
from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass

import numpy as np
import torch

MAGIC = b"W3ASYM1\0"
VERSION = 1
GROUP = 64
WORDS_PER_GROUP = 6
HEADER = struct.Struct("<8s7I3Q4x")  # exactly 64 bytes


@dataclass
class AsymW3:
    """Host representation. Codes are [N,K], metadata is CUDA order [K/64,N]."""

    codes: torch.Tensor
    scales: torch.Tensor
    offsets: torch.Tensor
    flags: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.codes.shape[0]), int(self.codes.shape[1])

    def validate(self) -> None:
        n, k = self.shape
        assert k % GROUP == 0 and self.codes.shape == (n, k)
        assert self.codes.dtype == torch.uint8
        assert int(self.codes.min()) >= 0 and int(self.codes.max()) <= 7
        assert self.scales.shape == self.offsets.shape == (k // GROUP, n)
        assert self.scales.dtype == self.offsets.dtype == torch.float16
        assert bool(torch.isfinite(self.scales).all()) and bool(torch.isfinite(self.offsets).all())
        assert bool((self.scales > 0).all())

    def dequantize(self, device: str | torch.device | None = None) -> torch.Tensor:
        """Exact fp32 matrix represented by the serialized fp16 metadata and codes."""
        self.validate()
        n, k = self.shape
        dev = device if device is not None else self.codes.device
        q = self.codes.to(dev).float().reshape(n, k // GROUP, GROUP)
        s = self.scales.to(dev).t().float().unsqueeze(-1)
        o = self.offsets.to(dev).t().float().unsqueeze(-1)
        return (q * s + o).reshape(n, k)

    def packed(self) -> np.ndarray:
        return pack_codes(self.codes)

    def payload_bytes(self) -> int:
        n, k = self.shape
        return (k // GROUP * WORDS_PER_GROUP * n * 4) + 2 * (k // GROUP * n * 2)

    def payload_bpw(self) -> float:
        n, k = self.shape
        return 8.0 * self.payload_bytes() / (n * k)

    def serialized_bytes(self) -> int:
        return HEADER.size + self.payload_bytes()

    def serialized_bpw(self) -> float:
        n, k = self.shape
        return 8.0 * self.serialized_bytes() / (n * k)


def quantize_rtn(W: torch.Tensor, flags: int = 0) -> AsymW3:
    """Min/max asymmetric RTN with fp16 metadata round-tripped before code selection."""
    W = W.detach().float()
    n, k = W.shape
    assert k % GROUP == 0
    g = W.reshape(n, k // GROUP, GROUP)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    scale = ((hi - lo) / 7.0).clamp(min=1e-8).half().float().clamp(min=6e-8)
    offset = lo.half().float()
    codes = torch.round((g - offset) / scale).clamp(0, 7).to(torch.uint8).reshape(n, k).cpu()
    return AsymW3(codes, scale.squeeze(-1).t().half().cpu().contiguous(),
                  offset.squeeze(-1).t().half().cpu().contiguous(), flags)


def pack_codes(codes: torch.Tensor) -> np.ndarray:
    """Pack [N,K] codes into the six-word CUDA layout [K/64*6,N]."""
    q = codes.detach().cpu().contiguous().numpy().astype(np.uint8, copy=False)
    n, k = q.shape
    assert k % GROUP == 0 and q.max(initial=0) <= 7
    u = q.reshape(n, k // GROUP, GROUP).transpose(1, 2, 0)  # [chunk,k,N]
    out = np.zeros((k // GROUP, WORDS_PER_GROUP, n), dtype="<u4")
    for kk in range(GROUP):
        j, b = divmod(kk, 4)
        v = u[:, kk, :].astype(np.uint32)
        out[:, j // 4, :] |= (v & 3) << (8 * b + 2 * (j % 4))
        out[:, 4 + j // 8, :] |= ((v >> 2) & 1) << (8 * b + j % 8)
    return out.reshape(k // GROUP * WORDS_PER_GROUP, n)


def unpack_codes(packed: np.ndarray, n: int, k: int) -> torch.Tensor:
    """Inverse of pack_codes; returns uint8 [N,K]."""
    w = np.asarray(packed, dtype="<u4").reshape(k // GROUP, WORDS_PER_GROUP, n)
    u = np.empty((k // GROUP, GROUP, n), dtype=np.uint8)
    for kk in range(GROUP):
        j, b = divmod(kk, 4)
        lo = (w[:, j // 4, :] >> (8 * b + 2 * (j % 4))) & 3
        hi = (w[:, 4 + j // 8, :] >> (8 * b + j % 8)) & 1
        u[:, kk, :] = (lo | (hi << 2)).astype(np.uint8)
    return torch.from_numpy(u.transpose(2, 0, 1).reshape(n, k).copy())


def write(path: str, a: AsymW3) -> dict:
    """Write deterministic bytes and return accounting/hash metadata."""
    a.validate()
    n, k = a.shape
    packed = a.packed()
    qb = packed.astype("<u4", copy=False).tobytes(order="C")
    sb = a.scales.numpy().astype("<f2", copy=False).tobytes(order="C")
    ob = a.offsets.numpy().astype("<f2", copy=False).tobytes(order="C")
    header = HEADER.pack(MAGIC, VERSION, n, k, GROUP, WORDS_PER_GROUP, a.flags, 0,
                         len(qb), len(sb), len(ob))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(qb)
        f.write(sb)
        f.write(ob)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return {"path": os.path.abspath(path), "n": n, "k": k, "payload_bytes": a.payload_bytes(),
            "serialized_bytes": os.path.getsize(path), "payload_bpw": a.payload_bpw(),
            "serialized_bpw": a.serialized_bpw(), "sha256": digest}


def read(path: str) -> AsymW3:
    with open(path, "rb") as f:
        raw = f.read(HEADER.size)
        assert len(raw) == HEADER.size
        magic, version, n, k, group, wpc, flags, _reserved, qbytes, sbytes, obytes = HEADER.unpack(raw)
        assert magic == MAGIC and version == VERSION
        assert group == GROUP and wpc == WORDS_PER_GROUP and k % GROUP == 0
        expect_q = k // GROUP * WORDS_PER_GROUP * n * 4
        expect_m = k // GROUP * n * 2
        assert (qbytes, sbytes, obytes) == (expect_q, expect_m, expect_m)
        qraw, sraw, oraw = f.read(qbytes), f.read(sbytes), f.read(obytes)
        if not (len(qraw) == qbytes and len(sraw) == sbytes and len(oraw) == obytes) or f.read(1):  # truncated / trailing
            raise ValueError(f"{path}: payload sizes do not match the header")
    packed = np.frombuffer(qraw, dtype="<u4").reshape(k // GROUP * WORDS_PER_GROUP, n)
    codes = unpack_codes(packed, n, k)
    scales = torch.from_numpy(np.frombuffer(sraw, dtype="<f2").copy().reshape(k // GROUP, n))
    offsets = torch.from_numpy(np.frombuffer(oraw, dtype="<f2").copy().reshape(k // GROUP, n))
    a = AsymW3(codes, scales, offsets, flags)
    a.validate()
    return a
