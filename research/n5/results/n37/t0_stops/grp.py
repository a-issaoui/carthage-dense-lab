import json,collections
recs=json.load(open('recs.json'))
T8=['version','paginate','wordfreq','logstats','inventory','winner','table','intervals']
for t in T8:
    R=[r for r in recs if r['task']==t]
    v=[r for r in R if r['vol']]; p=[r for r in R if r['success']]; o=[r for r in R if not r['success'] and not r['vol']]
    print('#####',t,'vol',len(v),'uniq',len({r['key'] for r in v}),'| pass',len(p),'uniq',len({r['key'] for r in p}),'| other fail',len(o),collections.Counter(r['ending'] for r in o))
    g=collections.defaultdict(list)
    for r in v: g[r['key']].append(r)
    prod=collections.defaultdict(set)
    for k,L in g.items(): prod[json.dumps(L[0]['files'],sort_keys=True)].add(k)
    print('  unique products among vol:',len(prod))
    for k,L in sorted(g.items(),key=lambda kv:-len(kv[1])):
        r=L[0]
        print('  KEY',k,'n=%d'%len(L),'turns',r['turns'],'ed_prot',r['edited_protected'],'why',r['why'][:60],'e.g.',[x['run'][-22:] for x in L[:2]])
        for v2 in r['res'].values():
            for f in v2['fails']: print('      ',f[0],f[1],'|',f[2],'|',f[3])
