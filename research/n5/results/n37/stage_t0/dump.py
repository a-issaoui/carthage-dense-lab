"""Compact per-turn trace of each failing (task,row). Read-only."""
import json,sys
ROWS={"g64s":"research/n5/results/n37/gptq/g64s_w32.json","rec":"research/n5/results/n37/t2_recovery/t2_rec.json","rec2":"research/n5/results/n37/t2_recovery/t2_rec2.json"}
OUT="/var/tmp/carthage-think/stage_t0/traces/"
def c(s,n): 
    s=str(s); return s if len(s)<=n else s[:n]+f"...[+{len(s)-n}]"
summ=[]
for row,p in ROWS.items():
    d=json.load(open(p))
    for t in d['tasks']:
        if t['success'] is not False: continue
        L=[f"# {t['name']} / {row}  why={t['why']} timeout={t['timeout']} wall={t['wall_s']}", "PROMPT: "+t['prompt'], "FINAL: "+c(t['claude'].get('result',''),700)]
        opened=[];first_edit=None;last_edit=None;last_run=None;k=0
        for i,tu in enumerate(t['turns']):
            for r in tu['request']['tool_results']:
                L.append(f"   <= result err={r['is_error']}: "+c(r['content'],int(sys.argv[1]) if len(sys.argv)>1 else 260).replace("\n","\\n"))
            L.append(f"-- turn {i} stop={tu['stop_reason']} out_tok={tu.get('output_tokens')}")
            if tu['text']: L.append("   TEXT: "+c(tu['text'],400).replace("\n","\\n"))
            for u in tu['tool_uses']:
                k+=1; n=u['name']; a=u['input']
                if n=='Bash':
                    L.append(f"   [{k}] Bash: "+c(a.get('command'),500).replace("\n","\\n")); last_run=k
                    if first_edit is None: opened.append("sh:"+c(a.get('command'),60))
                elif n=='Read':
                    L.append(f"   [{k}] Read: {a.get('file_path')} {a.get('offset','')} {a.get('limit','')}")
                    if first_edit is None: opened.append(str(a.get('file_path')).replace('/tmp/w/',''))
                elif n in('Edit','MultiEdit'):
                    L.append(f"   [{k}] Edit {a.get('file_path')}\\n       OLD: "+c(a.get('old_string'),500).replace("\n","\\n")+"\n       NEW: "+c(a.get('new_string'),900).replace("\n","\\n"))
                    first_edit=first_edit or k; last_edit=k
                elif n=='Write':
                    L.append(f"   [{k}] Write {a.get('file_path')}: "+c(a.get('content'),900).replace("\n","\\n"))
                    first_edit=first_edit or k; last_edit=k
                else:
                    L.append(f"   [{k}] {n}: "+c(json.dumps(a),200))
        open(OUT+f"{t['name']}.{row}.txt","w").write("\n".join(L)+"\n")
        summ.append(f"{t['name']:10s} {row:5s} turns={len(t['turns']):2d} calls={k:2d} first_edit={first_edit} last_edit={last_edit} last_bash={last_run} opened_before_edit={opened}")
print("\n".join(sorted(summ)))
