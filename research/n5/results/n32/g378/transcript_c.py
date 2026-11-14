import json,sys
R="<repo-root>/research/n5/results/n32/"
runs={"plain":R+"qj/e2e2_30b.json","run":R+"qk/e2e2_30b_run.json","terse":R+"qk/e2e2_30b_run_terse.json","llama":R+"qj/e2e2_llama30b.json"}
for k in sys.argv[2:]:
    d=json.load(open(runs[k]))
    for t in d["tasks"]:
        if t["name"]!=sys.argv[1]: continue
        print("=========",k,t["why"])
        tu=t["turns"]
        for i,x in enumerate(tu):
            res=tu[i+1]["request"]["tool_results"] if i+1<len(tu) else []
            for u in x["tool_uses"]:
                if u["name"]=="Edit":
                    print(f"--- [{i}] Edit new_string (old {len(u['input'].get('old_string',''))}ch) res={[r['content'][:80] for r in res]}"); print(u["input"].get("new_string"))
                else: print(f"--- [{i}]",u["name"],json.dumps(u["input"])[:700], "=>",[r['content'][:300] for r in res])
            if not x["tool_uses"]: print(f"--- [{i}] TEXT",x["text"])
