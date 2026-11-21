import json,os,sys,hashlib,collections
sys.argv=['x'];OUT=os.path.dirname(os.path.abspath(__file__))
import importlib.util,io,contextlib
spec=importlib.util.spec_from_file_location('a',OUT+'/analyse.py');a=importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(a)
runs=a.runs
# 1 undo cycles with edits allowed
print('undo cycles, edits allowed inside window (min k, first turn):')
for r in runs:
    for T in r['tasks']:
        if T['name']!='undo': continue
        cf=[tuple(a.fp(c) for c in t['calls']) for t in T['turns']];n=len(cf);hit={}
        for k in range(1,9):
            for i in range(2*k-1,n):
                if all(cf[x] for x in range(i-2*k+1,i+1)) and cf[i-k+1:i+1]==cf[i-2*k+1:i-k+1]: hit[k]=i+1;break
        ed=[i+1 for i,t in enumerate(T['turns']) if any(a.is_edit(c,True) for c in t['calls'])]
        print(' ',r['path'][20:-5],a.ending(T),n,'cycles',hit,'edit turns',ed)
# 2 raw vs norm triples
d=0;tot=0
for r in runs:
    for T in r['tasks']:
        for t in T['turns']:
            for c in t['calls']:
                if c['result'] is not None:
                    tot+=1; d+= a.norm(c['result'])!=a.strip_ids(c['result'])
print('results',tot,'changed by normalisation',d)
# 3 unique transcripts
L=json.load(open(OUT+'/t0_ledger.json'))['task_runs']
i=0;hs=[]
for r in runs:
    for T in r['tasks']:
        hs.append(hashlib.sha256(json.dumps([T['name'],[[t['text'],[a.fp(c) for c in t['calls']]] for t in T['turns']]]).encode()).hexdigest())
seen=set();U=[]
for h,x in zip(hs,L,strict=True):
    if h not in seen: seen.add(h);U.append(x)
print('unique transcripts',len(U),'failing',sum(1 for x in U if not x['success']))
NF=sum(1 for x in U if not x['success'])
for d_ in ['D1','D2','D3','D3b','D4','U_D2|D3b|D4']:
    f=[x for x in U if d_ in x['det']];ff=[x for x in f if not x['success']]
    print(' ',d_,'fired',len(f),'fail',len(ff),'pass',len(f)-len(ff),'prec',round(len(ff)/len(f),3),'recall',round(len(ff)/NF,3))
# 4 D4 lines in passing: client-refusal lines
cl=collections.Counter()
for x in L:
    if 'D4' in x['det']:
        w=x['det']['D4']['what'];k='client_refusal' if ('approval' in w or 'path validation' in w) else 'program_error'
        cl[(k,'pass' if x['success'] else 'fail')]+=1
print('D4 by line kind',dict(cl))
# 5 extract MNF excerpt
for r in runs:
    if r['path'].endswith('ro_a.json'):
        for T in r['tasks']:
            if T['name']=='extract':
                for i,t in enumerate(T['turns']): print('  t%d'%(i+1),[a.short(c['input'].get('command',c['input'].get('file_path','')),60) for c in t['calls']],'|',a.short(t['text'],50))
