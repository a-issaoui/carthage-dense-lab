import pickle,hashlib,json,collections,sys
R=pickle.load(open('../t0_ledger/runs.pkl','rb'))
G=pickle.load(open('grep.pkl','rb'))
print('prompts:',collections.Counter(t['prompt'] for p,t in G))
print('claude keys',list(G[0][1]['claude'].keys()))
print(collections.Counter((t['claude'].get('subtype'),t['claude'].get('stop_reason'),t['claude'].get('is_error'),t['rc']) for p,t in G))
print(collections.Counter(t['why'] for p,t in G))
hs=collections.OrderedDict()
for r in R:
    for t in r['tasks']:
        if t['name']!='grep': continue
        h=hashlib.sha256(json.dumps([[tu['text'],[(c['name'],c['input']) for c in tu['calls']]] for tu in t['turns']],sort_keys=True,default=str).encode()).hexdigest()[:8]
        hs.setdefault(h,[]).append((r,t))
want=sys.argv[1:] 
for h,l in hs.items():
    if want and h not in want: continue
    r,t=l[0]
    print('\n=====',h,'x%d'%len(l),'success',t['success'],r['path'][20:])
    for i,tu in enumerate(t['turns']):
        print('-- turn',i,'stop',tu['stop'],'| text:',repr(tu['text'][:300]))
        for c in tu['calls']:
            print('   CALL',c['name'],repr(json.dumps(c['input'])[:1500]))
            print('   RES err=%s'%c['is_error'],repr((c['result'] or '')[:900]))
