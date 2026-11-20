import sys, importlib.util, collections, re
spec = importlib.util.spec_from_file_location("g", "<repo-root>/research/n5/results/n35/gguf_levelb/q35_gguf_levelb.py")
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
with open(g.GGUF, "rb") as f:
    h = g.read_gguf_header(f, keep_array=())
for k, v in h["kv"].items():
    if "quantize" in k or "imatrix" in k: print(k, v)
by = collections.defaultdict(list)
for t in h["tensors"]:
    m = re.match(r"blk\.(\d+)\.(.*)", t["name"])
    key = m.group(2) if m else t["name"]
    by[key].append((int(m.group(1)) if m else -1, t["type"], t["dims"]))
for k, v in sorted(by.items()):
    types = collections.Counter(x[1] for x in v)
    detail = "" if len(types) == 1 else " layers:" + ",".join(f"{l}:{ty}" for l, ty, _ in sorted(v))
    print(k, v[0][2], dict(types), detail)
