import json,collections,re
R="<repo-root>/research/n5/results/n32/"
runs={"plain":R+"qj/e2e2_30b.json","run":R+"qk/e2e2_30b_run.json","terse":R+"qk/e2e2_30b_run_terse.json","llama":R+"qj/e2e2_llama30b.json"}
for k,p in runs.items():
    d=json.load(open(p)); c=collections.Counter(); sec=collections.Counter(); rej=collections.Counter()
    for t in d["tasks"]:
        tu=t["turns"]
        for i,x in enumerate(tu):
            for kk,v in x["rejected"].items(): rej[kk]+=v
            for r in (tu[i+1]["request"]["tool_results"] if i+1<len(tu) else []):
                if r["is_error"]:
                    m=r["content"]; m=re.sub(r"<work>\S*","<p>",m)[:70]
                    if m.startswith("Exit code"): m="Exit code (command ran, nonzero): "+("pytest missing" if "No module named pytest" in r["content"] else "other")
                    c[m]+=1; sec[m]+=x["wall_s"] or 0
    print("==",k,"rejected",dict(rej),"http",collections.Counter(x["http_status"] for t in d["tasks"] for x in t["turns"]))
    for m,n in c.most_common(): print(f"   {n:3} {sec[m]:6.1f}s {m}")
    print("  tools per task:",{t["name"]:"".join(u["name"][0] for x in t["turns"] for u in x["tool_uses"]) for t in d["tasks"]})
    print("  dec tok/s median", sorted(x["decode_tok_s"] for t in d["tasks"] for x in t["turns"] if x["decode_tok_s"])[len([1 for t in d["tasks"] for x in t["turns"] if x["decode_tok_s"]])//2])
