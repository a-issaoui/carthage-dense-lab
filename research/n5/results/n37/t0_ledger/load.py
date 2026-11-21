import json,os,hashlib,pickle
OUT=os.path.dirname(os.path.abspath(__file__))
def ok(p): return 'heldout' not in p.lower()
def walk(root,pred):
    for d,ds,fs in os.walk(root):
        ds[:]=[x for x in ds if ok(x)]
        if not ok(d): continue
        for f in fs:
            p=os.path.join(d,f)
            if ok(p) and pred(f): yield p
runs=[]
for root in ['research/n5/results/n37','research/n5/results/n36','research/n5/results/n35']:
    for p in sorted(walk(root,lambda f:f.endswith('.json') and not f.endswith('.provenance.json'))):
        try: j=json.load(open(p))
        except Exception: continue
        if isinstance(j,dict) and isinstance(j.get('tasks'),list) and j['tasks'] and isinstance(j['tasks'][0],dict) and 'turns' in j['tasks'][0]:
            runs.append((p,j))
raws={}
for p in sorted(walk('/var/tmp/carthage-e2e',lambda f:f=='raw_turns.jsonl')):
    recs=[]
    for l in open(p):
        r=json.loads(l); r.pop('frames',None); rq=r['request']; rq.pop('system',None); rq.pop('tools',None); recs.append(r)
    ids=[]
    for r in recs:
        for m in r['request']['messages'][-1:]:
            if isinstance(m['content'],list):
                ids+= [b['tool_use_id'] for b in m['content'] if isinstance(b,dict) and b.get('type')=='tool_result']
    raws[p]=(recs,tuple(ids),[(r['task'],len(r['request']['messages'])) for r in recs])
def txt(c):
    if isinstance(c,str): return c
    if isinstance(c,list): return ''.join(x.get('text','') if isinstance(x,dict) and x.get('type')=='text' else '[%s]'%x.get('type') for x in c)
    return str(c)
out=[];log=[]
seen={}
for p,j in runs:
    eng,suite=j.get('engine'),j.get('suite')
    if eng!='kat' or suite!='e2e2':
        log.append(('excluded',p,'engine=%s suite=%s'%(eng,suite))); continue
    turns=[(t['name'],tu) for t in j['tasks'] for tu in t['turns']]
    ids=tuple(x.get('id') for n,tu in turns for x in tu['request']['tool_results'])
    sig=[(n,tu['request']['messages']) for n,tu in turns]
    h=hashlib.sha256(json.dumps([[t['name'],t['success'],[[tu['text'],tu['tool_uses']] for tu in t['turns']]] for t in j['tasks']],sort_keys=True).encode()).hexdigest()
    if h in seen: log.append(('duplicate',p,seen[h])); continue
    seen[h]=p
    def nm(recs,j=j):
        gi=0;m=0
        for t in j['tasks']:
            for i,tu in enumerate(t['turns'][:-1]):
                a=recs[gi+i+1]['request']['messages'][-2]
                tus=[(b['name'],b['input']) for b in a['content'] if isinstance(b,dict) and b.get('type')=='tool_use'] if isinstance(a['content'],list) else []
                cs=[(c['name'],c['input']) for c in tu['tool_uses']]
                m+= not(len(tus)==len(cs) and all(x[0]==y[0] and isinstance(x[1],dict) and isinstance(y[1],dict) and all(x[1].get(k)==v for k,v in y[1].items()) for x,y in zip(tus,cs,strict=False)))
            gi+=len(t['turns'])
        return m
    rawp=[rp for rp,(recs,rids,rsig) in raws.items() if rsig==sig and ((len(ids)>0 and None not in ids and rids==ids) or nm(recs)==0)]
    if len(rawp)>1: log.append(('multi-raw',p,rawp))
    rawp=rawp[0] if rawp else None
    recs=raws[rawp][0] if rawp else None
    run={'path':p,'raw':rawp,'server_args':None,'tasks':[],'mismatch':0}
    pp=p.replace('.json','.provenance.json')
    if os.path.exists(pp):
        try: run['server_args']=json.load(open(pp)).get('server_args')
        except Exception: pass
    if run['server_args'] is None: run['server_args']=' '.join(map(str,j.get('server_cmd') or []))[-300:]
    gi=0
    for t in j['tasks']:
        T={'name':t['name'],'success':bool(t['success']),'timeout':bool(t['timeout']),'wall_s':t['wall_s'],'why':str(t['why'])[:100],'turns':[]}
        n=len(t['turns'])
        for i,tu in enumerate(t['turns']):
            calls=[{'name':c['name'],'input':c['input'],'result':None,'is_error':None} for c in tu['tool_uses']]
            if i+1<n:
                if recs:
                    msgs=recs[gi+i+1]['request']['messages']
                    a=msgs[-2]; u=msgs[-1]
                    tus=[b for b in a['content'] if isinstance(b,dict) and b.get('type')=='tool_use'] if isinstance(a['content'],list) else []
                    res={b['tool_use_id']:b for b in u['content'] if isinstance(b,dict) and b.get('type')=='tool_result'} if isinstance(u['content'],list) else {}
                    if [b['name'] for b in tus]!=[c['name'] for c in calls]: run['mismatch']+=1
                    else:
                        for c,b in zip(calls,tus,strict=False):
                            r=res.get(b['id'])
                            if r is not None: c['result']=txt(r.get('content'));c['is_error']=bool(r.get('is_error'))
                else:
                    trs=t['turns'][i+1]['request']['tool_results']
                    if len(trs)==len(calls):
                        for c,r in zip(calls,trs,strict=False): c['result']=r.get('content');c['is_error']=bool(r.get('is_error'))
                    else: run['mismatch']+=1
            T['turns'].append({'text':tu.get('text') or '','calls':calls,'stop':tu.get('stop_reason'),'wall_s':tu.get('wall_s') or 0,'out_tok':tu.get('output_tokens'),'status':tu.get('http_status'),'errors':tu.get('errors')})
        gi+=n
        run['tasks'].append(T)
    out.append(run)
pickle.dump(out,open(OUT+'/runs.pkl','wb'))
for l in log: print(l)
print('unmatched raw:',[rp for rp in raws if rp not in [r['raw'] for r in out]])
for r in out:
    nt=len(r['tasks']); print(r['path'][20:],'|',(r['raw'] or 'NO RAW')[21:-16],'|',nt,sum(t['success'] for t in r['tasks']),'mism',r['mismatch'],'|',(r['server_args'] or '')[:40])
