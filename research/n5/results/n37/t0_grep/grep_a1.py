import pickle,hashlib,json,collections
R=pickle.load(open('../t0_ledger/runs.pkl','rb'))
print(len(R))
G=[]
for r in R:
    for t in r['tasks']:
        if t['name']=='grep': G.append((r,t))
print('grep task-runs',len(G))
names=collections.Counter(t['name'] for r in R for t in r['tasks'] if 'grep' in t['name'].lower()); print(names)
hs=collections.defaultdict(list)
for r,t in G:
    h=hashlib.sha256(json.dumps([[tu['text'],[(c['name'],c['input']) for c in tu['calls']]] for tu in t['turns']],sort_keys=True,default=str).encode()).hexdigest()[:8]
    hs[h].append((r,t))
    lt=t['turns'][-1]
    print(h,r['path'][20:].replace('.json',''),'|',int(t['success']),'to',int(t['timeout']),'n',len(t['turns']),'w',int(t['wall_s']),'|',t['why'][:60].replace('\n',' '),'|',lt['stop'],lt['status'],str(lt['errors'])[:40],'raw' if r['raw'] else 'noraw', 'mm',r['mismatch'])
print('unique',len(hs))
