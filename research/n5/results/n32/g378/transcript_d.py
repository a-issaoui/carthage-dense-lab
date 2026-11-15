import json,sys,collections,re
from tokenizers import Tokenizer
tk=Tokenizer.from_file("/models/carthage-archive/models/Qwen3-Coder-30B-A3B-Instruct/tokenizer.json")
def nt(s): return len(tk.encode(s,add_special_tokens=False).ids) if s else 0
W={"plain":"qj_run.e2e2c","run":"qk_run.run","terse":"qk_run.run_terse"}
name=sys.argv[1]; verbose=len(sys.argv)>2
L=[json.loads(l) for l in open(W[name]+"/raw_turns.jsonl")]
r0=L[0]["request"]
if verbose:
    print("system tok",[nt(b.get("text","")) for b in r0["system"]],"tools tok",{t["name"]:nt(json.dumps(t)) for t in r0["tools"]},"user",nt(json.dumps(r0["messages"])))
tot=collections.Counter(); cat=collections.Counter(); catt=collections.Counter()
bytask=collections.defaultdict(list)
for x in L: bytask[x["task"]].append(x)
for task,turns in bytask.items():
    seen_lines=set(); read_files=set(); prev=None
    for i,x in enumerate(turns):
        fr=x["frames"]
        if x["status"]!=200 or not fr: tot["bad_http"]+=1; continue
        t_start=next(t for t,e,d in fr if e=="message_start"); t_end=next((t for t,e,d in fr if e=="message_delta"),fr[-1][0])
        ms=next(d for t,e,d in fr if e=="message_start")["message"]["usage"]; out=next((d for t,e,d in fr if e=="message_delta"),{}).get("usage",{}).get("output_tokens",0)
        text="".join(d["delta"]["text"] for t,e,d in fr if e=="content_block_delta" and d["delta"].get("type")=="text_delta")
        tl=[t for t,e,d in fr if e=="content_block_delta" and d["delta"].get("type")=="text_delta"]
        t_text_end=tl[-1] if tl else t_start
        blocks={}
        for t,e,d in fr:
            if e=="content_block_start" and d["content_block"]["type"]=="tool_use": blocks[d["index"]]=[d["content_block"]["name"],""]
            if e=="content_block_delta" and d["delta"].get("type")=="input_json_delta": blocks[d["index"]][1]+=d["delta"]["partial_json"]
        uses=[(n,json.loads(j) if j else {}) for n,j in blocks.values()]
        tot["turns"]+=1; tot["ttft"]+=t_start; tot["out"]+=out; tot["wall"]+=t_end
        tot["t_text"]+=t_text_end-t_start; tot["t_tool"]+=(t_end-t_text_end) if uses else 0; tot["t_tail"]+=0 if uses else (t_end-t_text_end)
        ttok=nt(text); tot["text_tok"]+=ttok; tot["n_tooluse"]+=len(uses); tot["multi_tool_turns"]+=len(uses)>1
        new=ms["input_tokens"]; prompt=new+(ms.get("cache_read_input_tokens") or 0)
        tot["prefill_new"]+=new; tot["prompt"]+=prompt
        if prev: ideal=max(0,prompt-prev[0]-prev[1]); tot["ideal_new"]+=ideal; tot["new_nonfirst"]+=new; tot["prev_out_re"]+=prev[1]
        else: tot["first_prompt"]+=prompt
        prev=(prompt,out)
        # next request's tool results
        res=[]
        if i+1<len(turns):
            last=turns[i+1]["request"]["messages"][-1]["content"]
            res=[b for b in last if isinstance(b,dict) and b.get("type")=="tool_result"] if isinstance(last,list) else []
        def rtxt(b):
            c=b.get("content"); return c if isinstance(c,str) else "".join(z.get("text","") for z in c if isinstance(z,dict))
        err=any(b.get("is_error") for b in res); rt=" ".join(rtxt(b) for b in res)
        c="talk"
        for n,inp in uses:
            for k,v in inp.items():
                tot[f"arg_{n}.{k}"]+=nt(str(v))
            if n=="Edit":
                o,nw=inp.get("old_string",""),inp.get("new_string","")
                ol=set(o.split("\n")); echo="\n".join(l for l in nw.split("\n") if l.strip() and (l in ol or l in seen_lines))
                fresh="\n".join(l for l in nw.split("\n") if l.strip() and not (l in ol or l in seen_lines))
                tot["edit_old_tok"]+=nt(o); tot["edit_new_tok"]+=nt(nw); tot["edit_new_echo_tok"]+=nt(echo); tot["edit_new_fresh_tok"]+=nt(fresh)
                seen_lines|=set(nw.split("\n"))|ol
                c="write_newfile" if o=="" else "edit"
                if "No changes to make" in rt: c="FAIL_noop_edit"
                elif err: c="FAIL_edit_other"
            elif n=="Read":
                fp=inp.get("file_path"); c="REDUNDANT_reread" if fp in read_files else "read"; read_files.add(fp)
                if err: c="FAIL_read"
            elif n=="Bash":
                cmd=inp.get("command","")
                if re.search(r"unittest|pytest|python3? test_\w+\.py",cmd): c="run_tests"
                elif re.search(r"python3? ",cmd): c="run_python"
                else: c="list_search"
                if "cannot be auto-allowed" in rt or "requires approval" in rt or "path validation" in rt or "was blocked" in rt: c="FAIL_permission"
                elif "No module named pytest" in rt or "can't open file" in rt or "SyntaxError" in rt or "ModuleNotFoundError" in rt: c="FAIL_badcmd"
            if n=="Edit": read_files.add(inp.get("file_path"))
        if x["frames"] and not uses and next((d for t,e,d in fr if e=="message_delta"),{}).get("delta",{}).get("stop_reason")!="end_turn": c="FAIL_truncated"
        cat[c]+=1; catt[c]+=t_end
        if verbose: print(f"{task:9} {i:2} {c:18} ttft={t_start:5.2f} wall={t_end:6.2f} out={out:4} text={ttok:4} new={new:4} uses={[n for n,_ in uses]}")
print("=====",name); 
for k,v in sorted(tot.items()): print(f"  {k:28} {v:10.1f}")
print("  categories (turns, seconds):"); 
for k,v in cat.most_common(): print(f"    {k:18} {v:3} {catt[k]:7.1f}")
