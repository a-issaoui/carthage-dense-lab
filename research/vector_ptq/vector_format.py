"""Deterministic fixed-rate block/vector PTQ artifact used by the Stage-A screen.

The format is deliberately CUDA-independent.  It stores one codebook index per
contiguous input vector, a tensor-local FP16 vector codebook, and FP16 metadata
per output-row/input-group.  Every section starts at a 64-byte boundary and all
padding contributes to serialized bpw.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import struct

import numpy as np
import torch


MAGIC = b"CVPTQ1\0\0"
VERSION = 1
ALIGN = 64
HEADER = struct.Struct("<8s10I9Q8x")  # exactly 128 bytes
SCHEME_IDS = {"sym_g64": 1, "sym_g128": 2, "affine_g128": 3}
SCHEME_NAMES = {v: k for k, v in SCHEME_IDS.items()}


def _align(value: int) -> int:
    return (value + ALIGN - 1) // ALIGN * ALIGN


def pack_indices(indices: np.ndarray, bits: int) -> bytes:
    q = np.asarray(indices, dtype=np.uint8).reshape(-1)
    limit = (1 << bits) - 1
    if bits not in (6, 8) or (q.size and int(q.max()) > limit):
        raise ValueError("invalid vector indices")
    if bits == 8:
        return q.tobytes(order="C")
    out = bytearray((q.size * bits + 7) // 8)
    acc = 0
    used = 0
    pos = 0
    for value in q.tolist():
        acc |= int(value) << used
        used += bits
        while used >= 8:
            out[pos] = acc & 0xFF
            pos += 1
            acc >>= 8
            used -= 8
    if used:
        out[pos] = acc & 0xFF
    return bytes(out)


def unpack_indices(payload: bytes, count: int, bits: int) -> np.ndarray:
    if bits not in (6, 8):
        raise ValueError("indices must be six or eight bits")
    need = (count * bits + 7) // 8
    if len(payload) != need:
        raise ValueError("wrong packed-index byte count")
    if bits == 8:
        return np.frombuffer(payload, dtype=np.uint8, count=count).copy()
    out = np.empty(count, dtype=np.uint8)
    acc = 0
    used = 0
    pos = 0
    for i in range(count):
        while used < bits:
            acc |= payload[pos] << used
            pos += 1
            used += 8
        out[i] = acc & 0x3F
        acc >>= bits
        used -= bits
    return out


@dataclass
class VectorArtifact:
    indices: np.ndarray  # uint8 [N,K/vector_dim]
    codebook: np.ndarray  # float16 [entries,vector_dim]
    scales: np.ndarray  # float16 [N,K/group]
    offsets: np.ndarray | None
    group: int
    scheme: str

    @property
    def n(self) -> int:
        return int(self.indices.shape[0])

    @property
    def vector_dim(self) -> int:
        return int(self.codebook.shape[1])

    @property
    def entries(self) -> int:
        return int(self.codebook.shape[0])

    @property
    def k(self) -> int:
        return int(self.indices.shape[1] * self.vector_dim)

    @property
    def bits(self) -> int:
        return 6 if self.entries == 64 else 8

    def validate(self) -> None:
        if self.scheme not in SCHEME_IDS:
            raise ValueError("unknown metadata scheme")
        if self.indices.dtype != np.uint8 or self.indices.ndim != 2:
            raise ValueError("indices must be a uint8 matrix")
        if self.codebook.dtype != np.float16 or self.codebook.ndim != 2:
            raise ValueError("codebook must be an FP16 matrix")
        if self.vector_dim not in (4, 8) or self.entries not in (64, 256):
            raise ValueError("unsupported vector geometry")
        if self.k % self.group or self.group % self.vector_dim:
            raise ValueError("group/vector geometry is not divisible")
        if self.group not in (64, 128):
            raise ValueError("unsupported group")
        if self.scales.dtype != np.float16 or self.scales.shape != (self.n, self.k // self.group):
            raise ValueError("invalid scale tensor")
        affine = self.scheme == "affine_g128"
        if affine != (self.offsets is not None):
            raise ValueError("offset presence disagrees with scheme")
        if self.offsets is not None and (self.offsets.dtype != np.float16 or self.offsets.shape != self.scales.shape):
            raise ValueError("invalid offset tensor")
        if self.indices.size and int(self.indices.max()) >= self.entries:
            raise ValueError("index outside codebook")
        if not np.isfinite(self.codebook).all() or not np.isfinite(self.scales).all():
            raise ValueError("non-finite artifact")
        if self.offsets is not None and not np.isfinite(self.offsets).all():
            raise ValueError("non-finite offsets")
        if not np.all(self.scales > 0):
            raise ValueError("scales must be positive")

    def dequantize(self, device: str | torch.device = "cpu") -> torch.Tensor:
        self.validate()
        idx = torch.from_numpy(self.indices.astype(np.int64, copy=False)).to(device)
        cb = torch.from_numpy(self.codebook.copy()).to(device).float()
        vectors = cb[idx].reshape(self.n, self.k // self.group, self.group)
        scale = torch.from_numpy(self.scales.copy()).to(device).float().unsqueeze(-1)
        out = vectors * scale
        if self.offsets is not None:
            out = out + torch.from_numpy(self.offsets.copy()).to(device).float().unsqueeze(-1)
        return out.reshape(self.n, self.k)

    def dequantize_numpy(self) -> np.ndarray:
        """Independent NumPy reconstruction used by the round-trip audit."""
        self.validate()
        v = self.codebook[self.indices.astype(np.int64)].astype(np.float32)
        v = v.reshape(self.n, self.k // self.group, self.group)
        out = v * self.scales.astype(np.float32)[..., None]
        if self.offsets is not None:
            out += self.offsets.astype(np.float32)[..., None]
        return out.reshape(self.n, self.k)


def write(path: str, artifact: VectorArtifact) -> dict:
    artifact.validate()
    index_data = pack_indices(artifact.indices, artifact.bits)
    codebook_data = artifact.codebook.astype("<f2", copy=False).tobytes(order="C")
    scale_data = artifact.scales.astype("<f2", copy=False).tobytes(order="C")
    offset_data = b"" if artifact.offsets is None else artifact.offsets.astype("<f2", copy=False).tobytes(order="C")
    index_off = _align(HEADER.size)
    codebook_off = _align(index_off + len(index_data))
    scale_off = _align(codebook_off + len(codebook_data))
    offset_off = _align(scale_off + len(scale_data)) if offset_data else 0
    total = _align((offset_off + len(offset_data)) if offset_data else (scale_off + len(scale_data)))
    header = HEADER.pack(
        MAGIC, VERSION, artifact.n, artifact.k, artifact.vector_dim, artifact.entries,
        artifact.group, SCHEME_IDS[artifact.scheme], artifact.bits, artifact.indices.size, 0,
        total, index_off, len(index_data), codebook_off, len(codebook_data),
        scale_off, len(scale_data), offset_off, len(offset_data),
    )
    payload = bytearray(total)
    payload[:HEADER.size] = header
    payload[index_off:index_off + len(index_data)] = index_data
    payload[codebook_off:codebook_off + len(codebook_data)] = codebook_data
    payload[scale_off:scale_off + len(scale_data)] = scale_data
    if offset_data:
        payload[offset_off:offset_off + len(offset_data)] = offset_data
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(payload)
    return {"serialized_bytes": total, "bpw": 8.0 * total / (artifact.n * artifact.k)}


def read(path: str) -> VectorArtifact:
    data = open(path, "rb").read()
    if len(data) < HEADER.size:
        raise ValueError("truncated vector artifact")
    fields = HEADER.unpack_from(data)
    magic = fields[0]
    if magic != MAGIC or fields[1] != VERSION:
        raise ValueError("bad vector artifact magic/version")
    (n, k, d, entries, group, scheme_id, bits, count, _reserved) = fields[2:11]
    total, io, ib, co, cb, so, sb, oo, ob = fields[11:]
    if total != len(data) or scheme_id not in SCHEME_NAMES or count != n * (k // d):
        raise ValueError("invalid vector artifact header")
    for off, size in ((io, ib), (co, cb), (so, sb), (oo, ob)):
        if size and (off % ALIGN or off < HEADER.size or off + size > len(data)):
            raise ValueError("invalid vector artifact section")
    indices = unpack_indices(data[io:io + ib], count, bits).reshape(n, k // d)
    codebook = np.frombuffer(data, dtype="<f2", count=entries * d, offset=co).copy().reshape(entries, d)
    scales = np.frombuffer(data, dtype="<f2", count=n * (k // group), offset=so).copy().reshape(n, k // group)
    offsets = None
    if ob:
        offsets = np.frombuffer(data, dtype="<f2", count=n * (k // group), offset=oo).copy().reshape(n, k // group)
    artifact = VectorArtifact(indices, codebook, scales, offsets, group, SCHEME_NAMES[scheme_id])
    artifact.validate()
    if artifact.bits != bits or cb != entries * d * 2 or sb != scales.size * 2 or ob != (0 if offsets is None else offsets.size * 2):
        raise ValueError("artifact payload sizes disagree with geometry")
    return artifact
