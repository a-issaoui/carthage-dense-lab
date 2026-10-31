import sys, json
sys.path.insert(0, "/tmp/claude-1000/-home-anarchy-Dev-nvidia/b16e477c-5e81-44f5-96e1-c3ad28fc3a1b/scratchpad/x5plan")
import grammar_forced as gf
br = gf.br
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(gf.R + "models/hf/Qwen2.5-1.5B-Instruct")
d = json.load(open(gf.R + "research/x5/results/b1_traces_q15.json"))
rows = [r for r in d["rows"] if r["cls"] == "json"]
tb = gf.token_bytes(tok)
res = json.load(open(sys.argv[1]))
for ctxspec in ("qwen2.5-1.5b-m0:512", "qwen2.5-1.5b-m0:2048"):
    br.COST.clear(); br.COST.update(br.load_cost(ctxspec))
    for name, fixed in (("FLEX", False), ("FIXED", True)):
        per = res[name]["per"]
        for r, p in zip(rows, per):
            line = [ctxspec[-4:], name, r.get("name", p["name"]), p["conforming"]]
            for mode in ("suffix", "hybrid"):
                n, tc, ps = gf.replay(r, tok, tb, p["conforming"], mode, fixed)
                line.append(f"{mode} {n/max(ps,1):.2f}tpp x{n/max(tc,1e-9):.3f}")
            print(*line)
        # decoded snippet
for r in rows:
    print(r.get("name"), repr(tok.decode(r["out"][:400])[-250:]))
