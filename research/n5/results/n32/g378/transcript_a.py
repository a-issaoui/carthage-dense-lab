import json,sys
R="<repo-root>/research/n5/results/n32/"
runs={"plain":R+"qj/e2e2_30b.json","run":R+"qk/e2e2_30b_run.json","terse":R+"qk/e2e2_30b_run_terse.json","llama":R+"qj/e2e2_llama30b.json"}
for k,p in runs.items():
    d=json.load(open(p))
    print("=====",k,d["score"],d["claude_version"],d["model_file"],d.get("server_startup") and list(d["server_startup"])[:30])
    print(" flags",d["claude_flags"]); print(" cmd",d["server_cmd"])
    T=dict(w=0,ttft=0,dec=0,req=0,out=0,api=0)
    for t in d["tasks"]:
        tu=t["turns"]; c=t.get("claude",{})
        ttft=sum(x["ttft_client_s"] or 0 for x in tu); req=sum(x["wall_s"] or 0 for x in tu); out=sum(x["output_tokens"] or 0 for x in tu)
        print(f' {t["name"]:10} ok={t["success"]!s:5} turns={len(tu):2} nt={c.get("num_turns")} out={out:5} wall={t["wall_s"]:6} req={req:6.1f} ttft={ttft:5.1f} dec={req-ttft:6.1f} gap={t["wall_s"]-req:5.1f} dur={c.get("duration_ms")} api={c.get("duration_api_ms")} den={len(c.get("permission_denials") or [])} stop={[x["stop_reason"] for x in tu].count("max_tokens")}')
        T["w"]+=t["wall_s"];T["ttft"]+=ttft;T["req"]+=req;T["out"]+=out
    print(" TOTAL",{k:round(v,1) for k,v in T.items()}, "gap",round(T["w"]-T["req"],1))
    t0=d["tasks"][0]["turns"]
    print(" keys",list(t0[0].keys())); 
    for x in t0[:3]: print("  ",{k:x[k] for k in ("prompt_tokens","reused_metric_delta","ttft_server_s","ttft_client_s","output_tokens","decode_tok_s","wall_s","usage_start","rejected")}, x["request"]["tools"], x["request"]["messages"])
