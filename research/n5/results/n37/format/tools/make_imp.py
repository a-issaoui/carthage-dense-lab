"""calib.py's output -> the converter's importance file (carthage-input-moments/1). half: full | a | b."""
import sys
import torch
src, out, half = sys.argv[1], sys.argv[2], sys.argv[3]
d = torch.load(src, weights_only=False)
sums, ns = {}, {}
for k, v in d["stats"].items():
    if half == "full":
        sums[k], ns[k] = v["sum_a"] + v["sum_b"], v["n_a"] + v["n_b"]
    else:
        sums[k], ns[k] = v["sum_" + half], v["n_" + half]
m = d["meta"]
tokens = m["len"] * len(m["seqs"]) // (1 if half == "full" else 2)
torch.save({"format": "carthage-input-moments/1", "sum": sums, "n": ns,
            "meta": {"texts": m["texts"], "tokens": tokens, "half": half}}, out)
print(len(sums), tokens)
