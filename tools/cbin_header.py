"""The .cbin header prefix (docs/FORMAT.md): magic, uint64 length, JSON, zero padding to the blob region.

One reader and one writer for the tools (N5 G502). tools/convert_q35.py uses it; the other tools still open-code the
same lines and move here as they are touched."""
import json
import struct
from typing import BinaryIO, Tuple

MAGIC = b"CBIN0001"
ALIGN = 256


def align(n: int) -> int:
    """n rounded up to the blob alignment."""
    return -(-n // ALIGN) * ALIGN


def encode_header(header: dict) -> bytes:
    """The file's first bytes: magic, length, JSON header, zero padding. The blob region starts at len(result)."""
    raw = json.dumps(header).encode()
    out = MAGIC + struct.pack("<Q", len(raw)) + raw
    return out + b"\0" * (-len(out) % ALIGN)


def read_header(f: BinaryIO, size: int) -> Tuple[dict, int, int]:
    """(header, JSON length, blob region start) of a file of `size` bytes open at 0."""
    if f.read(8) != MAGIC:
        raise ValueError("not a .cbin v1 file")
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError("truncated .cbin header")
    (n,) = struct.unpack("<Q", raw)
    if n > size - 16:
        raise ValueError("truncated .cbin header")
    header = json.loads(f.read(n))
    start = align(16 + n)
    if start > size:
        raise ValueError("truncated .cbin file")
    return header, n, start


def rewrite_header_in_place(f: BinaryIO, header: dict, length: int) -> None:
    """Overwrites the header prefix of a file whose blob region starts at `length`. The new header must encode to
    exactly that many bytes (fixed-width placeholders filled in), so no blob byte moves."""
    raw = encode_header(header)
    if len(raw) != length:
        raise ValueError(f"header is {len(raw)} bytes, the file reserves {length}")
    f.seek(0)
    f.write(raw)
