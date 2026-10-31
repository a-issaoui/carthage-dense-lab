"""(2) weight-tile dictionary dedup, CPU screen on the W4 linears of an artifact:
  - exact duplicate 64-weight group tiles (8 x int32 code words for one output, one group): codes only, and codes +
    fp16 scale + offset (value-identical tiles);
  - entropy of 4-weight (16-bit) code symbols vs 4 x the per-nibble entropy: a dictionary/tile scheme can only beat
    per-weight entropy coding if neighbouring codes are dependent."""
import json, struct, sys
import numpy as np

p = sys.argv[1]
f = open(p, "rb"); hd = f.read(16); n = struct.unpack("<Q", hd[8:16])[0]; h = json.loads(f.read(n))
off = 16 + n; off += (256 - off % 256) % 256
mm = np.memmap(p, dtype=np.uint8, mode="r")
t, li = h["tensors"], h["linears"]

def arr(name, dt):
    e = t[name]
    return np.frombuffer(mm[off + e["offset"]: off + e["offset"] + e["nbytes"]], dtype=dt).reshape(e["shape"])

C = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93], dtype=np.uint64)
fps_codes, fps_full = [], []
nib = np.zeros(16, np.int64); sym16 = np.zeros(65536, np.int64)
ntiles = 0
for name, l in li.items():
    if l["bits"] != 4 or l["group"] != 64:
        continue
    N, K = l["n"], l["k"]
    qw = arr(name + ".qweight", np.uint32).reshape(K // 64, 8, N)
    tiles = np.ascontiguousarray(qw.transpose(0, 2, 1)).reshape(-1, 8).view(np.uint64).reshape(-1, 4)  # [(K/64)*N, 4]
    with np.errstate(over="ignore"):
        fp = (tiles[:, 0] * C[0]) ^ (tiles[:, 1] * C[1]) ^ (tiles[:, 2] * C[2]) ^ (tiles[:, 3] * C[3])
        sc = arr(name + ".scales", np.uint16).reshape(-1).astype(np.uint64)
        of = arr(name + ".offsets", np.uint16).reshape(-1).astype(np.uint64) if l["has_offsets"] else np.zeros_like(sc)
        full = fp ^ ((sc << np.uint64(16) | of) * np.uint64(0xFF51AFD7ED558CCD))
    fps_codes.append(fp); fps_full.append(full); ntiles += fp.size
    w = qw.reshape(-1)
    for s in range(0, 32, 16):
        sym16 += np.bincount(((w >> np.uint32(s)) & np.uint32(0xFFFF)).astype(np.int64), minlength=65536)
    for s in range(0, 32, 4):
        nib += np.bincount(((w >> np.uint32(s)) & np.uint32(0xF)).astype(np.int64), minlength=16)

def dups(fps):
    a = np.concatenate(fps)
    u, c = np.unique(a, return_counts=True)
    return int(a.size - u.size), int((c > 1).sum()), int(c.max())

def H(cnt):
    p = cnt[cnt > 0] / cnt.sum()
    return float(-(p * np.log2(p)).sum())

dc, df = dups(fps_codes), dups(fps_full)
h4, h16 = H(nib), H(sym16)
print(json.dumps({"artifact": p, "w4g64_tiles": ntiles,
                  "dup_tiles_codes_only": {"redundant_tiles": dc[0], "distinct_dup_values": dc[1], "max_mult": dc[2],
                                           "share": dc[0] / ntiles},
                  "dup_tiles_codes_scale_offset": {"redundant_tiles": df[0], "distinct_dup_values": df[1], "max_mult": df[2],
                                                   "share": df[0] / ntiles},
                  "H_nibble_bits": h4, "H_16bit_symbol_bits": h16, "4xH_nibble": 4 * h4,
                  "joint_gain_bits_per_weight": (4 * h4 - h16) / 4}, indent=1))
