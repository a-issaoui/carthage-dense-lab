import json, struct, sys
from collections import defaultdict
for p in sys.argv[1:]:
    with open(p, "rb") as f:
        hd = f.read(16); h = json.loads(f.read(struct.unpack("<Q", hd[8:16])[0]))
    t, c, li = h["tensors"], h["config"], h["linears"]
    has_head = any(k.startswith("lm_head.") for k in t)
    once = {k: v["nbytes"] for k, v in t.items() if k.startswith("rope_") or (has_head and k.startswith("embed."))}
    total = sum(v["nbytes"] for v in t.values()) - sum(once.values())
    head = sum(v["nbytes"] for k, v in t.items() if k.startswith("lm_head."))
    cat = defaultdict(int)
    for k, v in t.items():
        if k in once: continue
        parts = k.split(".")
        base = parts[0] if not parts[0].startswith("layers") else parts[2] if len(parts) > 2 else parts[0]
        cat[base] += v["nbytes"]
    kvpos = c["layers"] * c["kv_heads"] * c["head_dim"] * 2 * 2  # K+V fp16 bytes/position
    print(p)
    print(" config:", {k: c.get(k) for k in ("hidden","intermediate","layers","heads","kv_heads","head_dim","vocab","tie_word_embeddings","model_type")})
    print(" lm_head linear:", li.get("lm_head"))
    print(" once-per-token excluded:", {k: v for k, v in once.items()})
    print(f" weights read/token {total} B = {total/1e6:.3f} MB; head {head} B = {head/1e6:.3f} MB; head share {head/total:.4%}")
    for ctx in (512, 2048, 4096):
        kv = kvpos * ctx
        print(f"  ctx {ctx}: KV {kv/1e6:.1f} MB; head share of (weights+KV) {head/(total+kv):.4%}")
    print(" top categories:", sorted(((k, round(v/1e6,2)) for k, v in cat.items()), key=lambda x: -x[1])[:14])
    bits = defaultdict(int)
    for n, l in li.items(): bits[(l["bits"], l["group"])] += l["n"]*l["k"]
    print(" bits/group -> params:", dict(bits))
