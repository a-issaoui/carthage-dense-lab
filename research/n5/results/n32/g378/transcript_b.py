import json,sys
R="<repo-root>/research/n5/results/n32/"
runs={"plain":R+"qj/e2e2_30b.json","run":R+"qk/e2e2_30b_run.json","terse":R+"qk/e2e2_30b_run_terse.json","llama":R+"qj/e2e2_llama30b.json"}
d=json.load(open(runs[sys.argv[1]])); only=sys.argv[2:] 
for t in d["tasks"]:
    if only and t["name"] not in only: continue
    print("#####",t["name"],t["success"],t["why"],t["wall_s"]); print("  RESULT:",repr(t["claude"].get("result"))[:400]); print("  DEN:",json.dumps(t["claude"].get("permission_denials"))[:600])
    tu=t["turns"]
    for i,x in enumerate(tu):
        res=tu[i+1]["request"]["tool_results"] if i+1<len(tu) else []
        print(f' [{i}] in={x["prompt_tokens"]} new={(x["usage_start"] or {}).get("input_tokens")} ttft={x["ttft_client_s"]} out={x["output_tokens"]} wall={x["wall_s"]} stop={x["stop_reason"]} rej={x["rejected"]} txt={x["text"][:160]!r}')
        for u in x["tool_uses"]:
            inp=u["input"]; s={k:(v if len(str(v))<200 else str(v)[:200]+f"...({len(str(v))}ch)") for k,v in inp.items()}
            print("     USE",u["name"],json.dumps(s)[:520])
        for r in res: print("     RES",r["is_error"],repr(r["content"][:230]))
