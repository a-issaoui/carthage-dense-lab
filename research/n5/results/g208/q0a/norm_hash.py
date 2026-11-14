"""sha256 of a binary with nvcc's per-build temporary-file tags (tmpxft_<8 hex>, from the compiler's PID) masked.

N5 G208 Q0a: two builds of the same sources differ only in these strings (48 bytes on carthage-bpts), so the raw
sha256 is not reproducible; this normalised hash is. Usage: norm_hash.py FILE...
"""
import hashlib
import re
import sys

for f in sys.argv[1:]:
    data = open(f, "rb").read()
    tags = re.findall(rb"tmpxft_[0-9a-f]{8}", data)
    print(hashlib.sha256(re.sub(rb"tmpxft_[0-9a-f]{8}", b"tmpxft_XXXXXXXX", data)).hexdigest(), f, len(tags))
