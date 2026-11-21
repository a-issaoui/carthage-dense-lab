import pickle,json,collections,re
R=pickle.load(open('../t0_ledger/runs.pkl','rb'))
c=collections.Counter(); sysc=collections.Counter(); noraw=0
for r in R:
    if not any(t['name']=='grep' for t in r['tasks']): continue
    if not r['raw'] or 'heldout' in r['raw'].lower(): noraw+=1; continue
    for l in open(r['raw']):
        if '"grep"' not in l[:20000] and '"task": "grep"' not in l: continue
        j=json.loads(l)
        if j.get('task')!='grep': continue
        rq=j['request']
        if len(rq['messages'])!=1: continue
        m=rq['messages'][0]['content']
        txt=m if isinstance(m,str) else '\n'.join(b.get('text','') for b in m if b.get('type')=='text')
        # strip system-reminder blocks for display
        core=re.sub(r'<system-reminder>.*?</system-reminder>','<SR>',txt,flags=re.S).strip()
        c[core[:300]]+=1
        s=rq.get('system'); s=s if isinstance(s,str) else json.dumps(s)
        sysc[(len(s),bool(re.search(r'newline',s,re.I)),bool(re.search(r'newline',txt,re.I)))]+=1
        for mm in re.finditer(r'[^.\n]*newline[^.\n]*',s+txt,re.I): sysc['SENT: '+mm.group(0)[:200]]+=1
        break
print('noraw',noraw); print(c); 
for k,v in sysc.items(): print(v,k)
