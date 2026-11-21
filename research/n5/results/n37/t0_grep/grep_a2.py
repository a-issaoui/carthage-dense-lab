import json,os,pickle,collections
def ok(p): return 'heldout' not in p.lower()
found=[];excl=collections.Counter()
for root in ['research/n5/results/n37','research/n5/results/n36','research/n5/results/n35']:
    for d,ds,fs in os.walk(root):
        ds[:]=[x for x in ds if ok(x)]
        if not ok(d): continue
        for f in sorted(fs):
            p=os.path.join(d,f)
            if not ok(p) or not f.endswith('.json') or f.endswith('.provenance.json'): continue
            try: j=json.load(open(p))
            except Exception: continue
            if not(isinstance(j,dict) and isinstance(j.get('tasks'),list) and j['tasks'] and isinstance(j['tasks'][0],dict) and 'turns' in j['tasks'][0]): continue
            for t in j['tasks']:
                if t['name']=='grep':
                    if j.get('engine')!='kat' or j.get('suite')!='e2e2': excl[(root[-3:],j.get('engine'),j.get('suite'))]+=1; continue
                    found.append((p,j.get('engine'),j.get('suite'),t))
print(len(found),excl)
p,e,s,t=found[0]
print({k:(type(v).__name__, (str(v)[:80])) for k,v in t.items() if k!='turns'})
tu=t['turns'][0]
print({k:(type(v).__name__, (str(v)[:80])) for k,v in tu.items()})
print({k:(type(v).__name__, (str(v)[:300])) for k,v in tu['request'].items()})
pickle.dump([(p,t) for p,e,s,t in found],open('<scratch>/t0_grep/grep.pkl','wb'))
