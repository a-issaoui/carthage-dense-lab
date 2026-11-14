import json,collections
W={"plain":"qj_run.e2e2c","run":"qk_run.run","terse":"qk_run.run_terse"}
for name,w in W.items():
    L=[json.loads(l) for l in open(w+"/raw_turns.jsonl")]
    pts=[];prevtask=None
    for x in L:
        fr=x["frames"]
        if x["status"]!=200 or not fr: continue
        t=next(t for t,e,d in fr if e=="message_start"); u=next(d for t,e,d in fr if e=="message_start")["message"]["usage"]
        msgs=x["request"]["messages"]; last=msgs[-1]["content"] if msgs[-1]["role"]=="user" else msgs[-2]["content"]
        kind="first" if x["task"]!=prevtask else "cont"; prevtask=x["task"]
        pts.append((u["input_tokens"],t,kind,u["input_tokens"]+u["cache_read_input_tokens"]))
    # binned
    b=collections.defaultdict(list)
    for n,t,k,p in pts: b[min(n//200*200,1400)].append(t)
    print(name,"bins new->(n,min,median,max)",{k:(len(v),round(min(v),2),round(sorted(v)[len(v)//2],2),round(max(v),2)) for k,v in sorted(b.items())})
    # floor model: lower envelope fit a+b*n using per-bin minimum
    import statistics
    xs=[n for n,t,k,p in pts]; 
    env=lambda n: max(2.15, 2.15+ (n-450)*0.0022)
    exc=[(t-env(n)) for n,t,k,p in pts]
    print("  sum ttft",round(sum(t for _,t,_,_ in pts),1),"envelope sum",round(sum(env(n) for n,*_ in pts),1),"excess>1s: n",sum(e>1 for e in exc),"sec",round(sum(e for e in exc if e>1),1), "floor-only (2.15*turns)",round(2.15*len(pts),1))
