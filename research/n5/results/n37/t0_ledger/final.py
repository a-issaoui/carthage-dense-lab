import json,os,sys,hashlib,collections,statistics,io,contextlib,importlib.util
OUT=os.path.dirname(os.path.abspath(__file__))
def load(n):
    sp=importlib.util.spec_from_file_location(n,OUT+'/'+n+'.py');m=importlib.util.module_from_spec(sp)
    old=sys.argv;sys.argv=['x']
    with contextlib.redirect_stdout(io.StringIO()): sp.loader.exec_module(m)
    sys.argv=old;return m
L0=json.load(open(OUT+'/t0_ledger.json'))
a=load('analyse')
json.dump(L0,open(OUT+'/t0_ledger.json','w'),indent=1)  # analyse.py rewrites the ledger on import: restore
src=open(OUT+'/stag.py').read().split('L=json.load')[0]; ns={'__file__':OUT+'/stag.py'}; exec(src,ns); stag=ns['stag']
runs=a.runs;L=json.load(open(OUT+'/t0_ledger.json'));led=L['task_runs']
ET=a.EDIT_TOOLS
def d2p(T,ks,knowable=False):
    tu=T['turns'];n=len(tu);cf=[tuple(a.fp(c) for c in t['calls']) for t in tu]
    def sed(x,i): return any(c['name'] in ET and c['result'] is not None and not c['is_error'] for c in tu[x]['calls']) and not(knowable and x==i)
    best=None
    for k in ks:
        for i in range(2*k-1,n):
            if all(cf[x] for x in range(i-2*k+1,i+1)) and cf[i-k+1:i+1]==cf[i-2*k+1:i-k+1] and not any(sed(x,i) for x in range(i-k+1,i+1)):
                if best is None or i<best[0]: best=(i,k,' || '.join(a.short(c[0],50) for c in cf[i-k+1:i+1]))
                break
    return best
def info(T,i,what,extra=None):
    tu=T['turns'];n=len(tu);cw=[];s=0
    for t in tu: s+=t['wall_s'];cw.append(s)
    nxt=[x+1 for x in range(i+1,n) if any(a.is_edit(c,True) for c in tu[x]['calls'])]
    d={'fire_turn':i+1,'total_turns':n,'turns_after':n-1-i,'model_wall_after_s':round(cw[-1]-cw[i],1),'edit_or_write_after_turn':nxt[0] if nxt else None,'what':a.short(what,115)}
    if extra: d.update(extra)
    return d
recs=[];idx=0
for r in runs:
    for T in r['tasks']:
        x=led[idx];idx+=1
        h=hashlib.sha256(json.dumps([T['name'],[[t['text'],[a.fp(c) for c in t['calls']]] for t in T['turns']]]).encode()).hexdigest()
        e={'run':x['run'],'task':x['task'],'success':x['success'],'ending':x['ending'],'hash':h[:12],'det':{},'D3b':'D3b' in x['det']}
        for name,ks in(("D2'",range(2,9)),("D2'_k2",[2])):
            b=d2p(T,ks)
            if b: e['det'][name]=info(T,b[0],'k=%d: %s'%(b[1],b[2]))
            bk=d2p(T,ks,True)
            e[name+'_knowable_same']=(b and b[0])==(bk and bk[0])
        nsn=ns_=stag(T);j=next((i for i,v in enumerate(nsn) if v and max(v)>=3),None)
        if j is not None:
            c=[c for c in T['turns'][j]['calls']][0]
            e['det']['B_note_n>=3']=info(T,j,'note n>=3 on results of this turn')
        recs.append(e)
NF=sum(not e['success'] for e in recs)
def med(v): return '-' if not v else '%g [%g..%g]'%(round(statistics.median(v),1),min(v),max(v))
P=['\n\n==== ADDENDUM 2 [measured]: D2\' (no shell write heuristic; reset only by a successful edit-tool call inside the second block) and B = existing stagnation.h rule at its first n>=3 note; 622 task-runs, 207 failing',
   'det | fired fail pass | prec recall | FAIL median [range]: fire turn; total turns; turns after; model wall after s | fail sum model wall after s | unique transcripts fired/fail/pass']
summ={}
for d in("D2'","D2'_k2",'B_note_n>=3'):
    f=[e for e in recs if d in e['det']];ff=[e for e in f if not e['success']];u={e['hash']:e for e in f}.values();uf=sum(not e['success'] for e in u)
    g=lambda k,d=d,ff=ff:[e['det'][d][k] for e in ff]
    row={'fired':len(f),'fail':len(ff),'pass':len(f)-len(ff),'precision':round(len(ff)/len(f),3),'recall':round(len(ff)/NF,3),'fail_fire_turn':med(g('fire_turn')),'fail_total_turns':med(g('total_turns')),'fail_turns_after':med(g('turns_after')),'fail_model_wall_after_s':med(g('model_wall_after_s')),'fail_sum_model_wall_after_s':round(sum(g('model_wall_after_s'))),'unique':[len(u),uf,len(u)-uf],
         'fail_tasks':dict(collections.Counter(e['task'] for e in ff).most_common()),'pass_tasks':dict(collections.Counter(e['task'] for e in f if e['success']).most_common())}
    summ[d]=row
    P.append('%s | %d %d %d | %s %s | %s ; %s ; %s ; %s | %d | %d/%d/%d'%(d,row['fired'],row['fail'],row['pass'],row['precision'],row['recall'],row['fail_fire_turn'],row['fail_total_turns'],row['fail_turns_after'],row['fail_model_wall_after_s'],row['fail_sum_model_wall_after_s'],*row['unique']))
    P.append('   FAIL %s PASS %s'%(row['fail_tasks'],row['pass_tasks']))
P.append("D2' firing turn unchanged when the firing answer's own (not yet known) edit result is ignored: any k %d/%d task-runs, k2 %d/%d"%(sum(e["D2'_knowable_same"] for e in recs),len(recs),sum(e["D2'_k2_knowable_same"] for e in recs),len(recs)))
old={(x['run'],x['task']) for x in led if 'D2' in x['det']}
new={(e['run'],e['task']) for e in recs if "D2'" in e['det']}
P.append("D2' vs earlier D2: both %d, D2' only %d (fail %d), D2 only %d"%(len(old&new),len(new-old),sum(1 for e in recs if (e['run'],e['task']) in new-old and not e['success']),len(old-new)))
P.append("passing task-runs where D2' fires:")
for e in recs:
    if e['success'] and "D2'" in e['det']:
        v=e['det']["D2'"];P.append('  %s %s t%d/%d | %s | edit/write after: %s | k2 also: %s'%(e['run'],e['task'],v['fire_turn'],v['total_turns'],v['what'],('t%d'%v['edit_or_write_after_turn']) if v['edit_or_write_after_turn'] else 'no',"D2'_k2" in e['det']))
P.append('B vs D3b (set difference):');diff={}
for lab,pred in(('D3b only',lambda e:e['D3b'] and 'B_note_n>=3' not in e['det']),('B only',lambda e:(not e['D3b']) and 'B_note_n>=3' in e['det']),('both',lambda e:e['D3b'] and 'B_note_n>=3' in e['det'])):
    s=[e for e in recs if pred(e)];fa=[e for e in s if not e['success']];pa=[e for e in s if e['success']]
    diff[lab]={'fail':dict(collections.Counter(e['task'] for e in fa)),'pass':dict(collections.Counter(e['task'] for e in pa))}
    P.append('  %s: fail %d %s | pass %d %s'%(lab,len(fa),diff[lab]['fail'],len(pa),diff[lab]['pass']))
t='\n'.join(P);print(t)
if '--write' in sys.argv:
    open(OUT+'/report.txt','a').write(t+'\n')
    L['d2prime_and_existing_rule']={'summary':summ,'B_vs_D3b':diff,'task_runs':recs};json.dump(L,open(OUT+'/t0_ledger.json','w'),indent=1)
