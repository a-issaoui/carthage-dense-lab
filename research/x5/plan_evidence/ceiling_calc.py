import json
CASES = [  # file, measured tok/s (ROOFLINE w1 r1), weights MB, KV MB, SM clock GHz (MACHINE_CONFIG.md)
    ("q15.json", "qwen2.5-1.5b-m0", 166.9, 874.0, 17.0, 1.73),
    ("q06.json", "qwen3-0.6b-c4a5", 271.6, 383.0, 66.0, 1.785),
]
BW = 188.1e9
for fn, name, tps, wmb, kvmb, clk in CASES:
    r = json.load(open(fn))["categories"]
    ex = {c: d for c, d in r.items() if not c.startswith("embed")}
    W = sum(d["weights"] for d in ex.values())
    def bytes_(code_key=None, meta="raw", add=0.0):
        b = 0.0
        for c, d in ex.items():
            code = d["stored_code_bpw"] if code_key is None else d[code_key] + add
            m = d["stored_meta_bpw"] if meta == "raw" else d["meta_H0_bpw"]
            b += d["weights"] * (code + m) / 8
        return b
    stored = bytes_()
    flush = (32 * 32 + 32) / 16384  # 32 lane substreams x 32-bit final rANS state + 4-byte tile offset, 64x256 tile
    sc = {
        "stored (today)": stored,
        "A: H0 per tensor, meta raw (repo's prior bound)": bytes_("H0_per_tensor_bpw"),
        "B: H0 per tensor + meta order-0": bytes_("H0_per_tensor_bpw", "H0"),
        "C: per-group plug-in oracle (unattainable) + meta order-0": bytes_("group_plugin_bpw (oracle, table free)", "H0"),
        "D: realistic static-table ANS (H0+0.01 norm + %.4f flush/offset), meta raw" % flush: bytes_("H0_per_tensor_bpw", "raw", 0.01 + flush),
        "E: per-4096-tile own table (two-part, exact) + 32b offset, meta order-0": bytes_("t4096_laplace_two_part_bpw", "H0", 32 / 4096),
        "F: per-256-tile own table (two-part, exact) + 16b offset, meta order-0": bytes_("t256_laplace_two_part_bpw", "H0", 16 / 256),
        "G: static Huffman per category, meta raw": bytes_("huffman_static_category_bpw"),
    }
    print(f"== {name}: executed weights {W/1e9:.4f} G, stored executed bytes {stored/1e6:.1f} MB (header 873.5/383.0), "
          f"measured {tps} tok/s = {1e3/tps:.3f} ms/token")
    for k, b in sc.items():
        bpw = b * 8 / W
        prop = tps * (wmb + kvmb) / (b / 1e6 + kvmb)
        roof = BW / (b + kvmb * 1e6)
        print(f"  {k:78s} {b/1e6:7.1f} MB  {bpw:.3f} bpw  proportional {prop:6.1f} tok/s (+{(prop/tps-1)*100:4.1f}%)  100%-BW roofline {roof:6.1f}")
    # decoder budget
    t = 1 / tps
    int_pipe = 14 * 64 * clk * 1e9          # lane-ops/s on one 64-lane pipe class
    issue = 14 * 128 * clk * 1e9            # 4 schedulers x 32 lanes per SM per clock
    print(f"  budget at today's {t*1e3:.2f} ms: INT-pipe {int_pipe*t/W:.2f} lane-ops/weight, total issue {issue*t/W:.2f} lane-instr/weight")
    bD = sc[[k for k in sc if k.startswith("D:")][0]]
    tD = t * (bD / 1e6 + kvmb) / (wmb + kvmb)
    print(f"  budget at scenario-D target {tD*1e3:.2f} ms: INT-pipe {int_pipe*tD/W:.2f}, total issue {issue*tD/W:.2f}")
    for nm, ops in (("multi-symbol LUT Huffman", 4.0), ("single-symbol LUT Huffman", 7.0), ("rANS (DietGPU-style)", 10.0)):
        print(f"  decode {nm:28s} {ops:4.1f} ops/w: {ops*W/int_pipe*1e3:6.2f} ms on 64-lane pipe, {ops*W/issue*1e3:6.2f} ms at perfect 128-lane issue")
