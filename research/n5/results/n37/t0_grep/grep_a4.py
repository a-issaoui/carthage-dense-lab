import pickle,hashlib,json,collections,re
R=pickle.load(open('../t0_ledger/runs.pkl','rb'))
G=pickle.load(open('grep.pkl','rb'))
print('tools sets',collections.Counter(tuple(tu['request']['tools']) for p,t in G for tu in t['turns']))
print('first-turn messages count',collections.Counter(t['turns'][0]['request']['messages'] for p,t in G))
hs=collections.OrderedDict()
for r in R:
    for t in r['tasks']:
        if t['name']!='grep': continue
        h=hashlib.sha256(json.dumps([[tu['text'],[(c['name'],c['input']) for c in tu['calls']]] for tu in t['turns']],sort_keys=True,default=str).encode()).hexdigest()[:8]
        hs.setdefault(h,[]).append((r,t))
pickle.dump(hs,open('uniq.pkl','wb'))
for h,l in hs.items():
    r,t=l[0]
    print('\n=====',h,'x%d'%len(l),'PASS' if t['success'] else 'FAIL',len(t['turns']),'turns |',', '.join(x[0]['path'][20:-5] for x in l))
    for i,tu in enumerate(t['turns']):
        for c in tu['calls']:
            inp=c['input']
            if c['name']=='Bash':
                cmd=inp.get('command','')
                print('  t%d Bash %r -> err=%s %r'%(i,cmd[:400],c['is_error'],(c['result'] or '')[:160]))
            elif c['name']=='Read': print('  t%d Read %s'%(i,inp.get('file_path')))
            else:
                ns=inp.get('new_string') or inp.get('content') or ''
                pl=[x.strip() for x in ns.split('\n') if re.search(r'print\(|write\(|readlines|splitlines|for .* in',x) and 'stderr' not in x]
                print('  t%d %s %s err=%s | %s'%(i,c['name'],inp.get('file_path'),c['is_error'],' || '.join(pl)[:400]))
    print('  final stop:',t['turns'][-1]['stop'],'| last text:',repr(t['turns'][-1]['text'][-200:]))
