import pickle,json,os,re,hashlib,collections,sys
OUT=os.path.dirname(os.path.abspath(__file__))
runs=pickle.load(open(OUT+'/runs.pkl','rb'))
EDIT={'Edit','MultiEdit','NotebookEdit','Write'};RO={'Read','Glob','Grep'}
def fp(c): return c['name']+' '+json.dumps(c['input'],sort_keys=True,ensure_ascii=False)
def stag(T):
    """stagnation.h rule D2 as written; returns per turn the list of n (>=2) of its noted results"""
    counts={};keys=set();out=[]
    for t in T['turns']:
        ns=[]
        for c in t['calls']:
            k=fp(c);first=k not in keys;keys.add(k);res=c['result'] is not None;err=bool(c['is_error'])
            if res:
                pk=(k,('E' if err else 'R')+c['result']);counts[pk]=counts.get(pk,0)+1
                if counts[pk]>1: ns.append(counts[pk])
            barrier=(not(res and err)) if c['name'] in EDIT else (c['name'] not in RO and first)
            if barrier: counts={pk:1} if res else {}
        out.append(ns)
    return out
L=json.load(open(OUT+'/t0_ledger.json'));led=L['task_runs']
rows=[];idx=0;check=[]
for r in runs:
    j=json.load(open(r['path']))
    su=j.get('server_startup') or {}
    cmd=' '.join(map(str,j.get('server_cmd') or []))
    m=re.search(r'--stagnation-note (\w+)',cmd)
    flag=su.get('stagnation_note') or ('absent from startup line (binary predates the flag)' )
    on=(su.get('stagnation_note')=='on')
    tail=[l for l in (j.get('server_stderr_tail') or []) if 'stagnation note:' in l]
    real=[tuple(map(int,re.search(r'note: (\d+) tool.*occurrence (\d+) at most; (\d+) note',l).groups())) for l in tail]
    rep=[]
    for T in r['tasks']:
        x=led[idx];idx+=1;assert x['task']==T['name']
        ns=stag(T);tot=0
        for i,n in enumerate(ns):
            if n and i+1<len(T['turns']): tot+=len(n);rep.append((len(n),max(n),tot))
        if x['success'] or 'D2' not in x['det']: continue
        d2=x['det']['D2']['fire_turn'];k=min(int(d[4:]) for d in x['det'] if d.startswith('D2_k'))
        cf=[tuple(fp(c) for c in t['calls']) for t in T['turns']]
        block=set(cf[d2-k:d2])
        n2=next((i+1 for i,n in enumerate(ns) if n),None);n3=next((i+1 for i,n in enumerate(ns) if n and max(n)>=3),None)
        before=sum(len(n) for i,n in enumerate(ns) if i+2<=d2)   # notes visible in the prompt of the D2 firing answer
        row={'run':x['run'],'task':x['task'],'ending':x['ending'],'turns':len(cf),'flag':flag,'flag_in_cmd':m.group(1) if m else None,'flag_on':on,'D2_fire':d2,'k_min':k,
             'note_n2_turn':n2,'note_n3_turn':n3,'notes_in_prompt_at_D2':before,'note_seen_by_D2_answer':bool(n2 and n2+1<=d2),'level2_seen_by_D2_answer':bool(n3 and n3+1<=d2)}
        if n3 and n3<len(cf):
            nxt=cf[n3]; row['after_level2_next_answer_outside_block']=nxt not in block
            row['after_level2_later_block_answers']=sum(1 for a in cf[n3+1:] if a in block)
            row['after_level2_D2_condition_holds_later']=any(all(cf[y] for y in range(i-2*k+1,i+1)) and cf[i-k+1:i+1]==cf[i-2*k+1:i-k+1] for i in range(max(n3+2*k-1,2*k-1),len(cf)))
        row['hash']=hashlib.sha256(json.dumps([T['name'],[[t['text'],list(a)] for t,a in zip(T['turns'],cf,strict=False)]]).encode()).hexdigest()[:12]
        rows.append(row)
    if on: check.append({'run':r['path'][20:-5],'real_lines_in_tail':len(real),'replay_lines':len(rep),'equal':real==rep,'suffix_equal':bool(real) and real==rep[-len(real):],'fresh_top_equal':[a[:2] for a in real]==[a[:2] for a in rep]})
P=[]
P.append('\n\n==== ADDENDUM: existing stagnation note (native/stagnation.h, rule D2 of G707) vs this ledger\'s D2, on the 23 failing task-runs where D2 fires [measured]')
P.append('run task | end turns | flag | D2 fire (min k) | note n=2 turn, n=3 turn (turn whose results carry it; the model sees it one answer later) | notes in prompt at the D2 answer | after level 2 (flag on): next answer outside block, later block answers, D2 condition later')
g=collections.OrderedDict()
for w in rows:
    key=(w['task'],w['ending'],w['turns'],w['flag_on'],w['D2_fire'],w['k_min'],w['note_n2_turn'],w['note_n3_turn'],w['notes_in_prompt_at_D2'],w.get('after_level2_next_answer_outside_block'),w.get('after_level2_later_block_answers'),w.get('after_level2_D2_condition_holds_later'),w['hash'])
    g.setdefault(key,[]).append(w['run'])
for key,rs in g.items():
    P.append('%s | %s | %s %d | %s | t%d (k%d) | n2 t%s, n3 t%s | %d | %s, %s, %s'%(', '.join(x.split('/',1)[1] for x in rs),key[0],key[1],key[2],'on' if key[3] else 'off',key[4],key[5],key[6],key[7],key[8],key[9],key[10],key[11]))
def counts(R,label):
    a=sum(1 for w in R if not w['note_seen_by_D2_answer']);b=len(R)-a
    c=sum(1 for w in R if w['note_n2_turn'] is None)
    e=sum(1 for w in R if w['level2_seen_by_D2_answer'])
    P.append('%s: n=%d | flag on %d, off %d | no note visible before the D2 answer %d (of them: rule never notes at all %d) | note (n=2) visible at or before the D2 answer %d | level-2 note visible at or before the D2 answer %d'%(label,len(R),sum(w['flag_on'] for w in R),sum(not w['flag_on'] for w in R),a,c,b,e))
    return {'n':len(R),'flag_on':sum(w['flag_on'] for w in R),'note_not_before_D2':a,'never_notes':c,'note_at_or_before_D2':b,'level2_at_or_before_D2':e}
uniq=list({w['hash']:w for w in rows}.values())
cs={'all_23':counts(rows,'all D2-caught failing task-runs'),'unique_transcripts':counts(uniq,'unique transcripts')}
P.append('replay vs real stderr lines (flag-on runs, whole run, (fresh, top n, notes in prompt) per request):')
for c in check: P.append('  %s real %d replay %d equal %s suffix_equal %s fresh/top equal %s'%(c['run'],c['real_lines_in_tail'],c['replay_lines'],c['equal'],c['suffix_equal'],c['fresh_top_equal']))
txt='\n'.join(P);print(txt)
if '--write' in sys.argv:
    open(OUT+'/report.txt','a').write(txt+'\n')
    L['stagnation_note_vs_D2']={'convention':'turns 1-based; a note on the results of turn j is in the prompt of answer j+1; D2 fires on answer i; visible = j+1<=i','rows':rows,'counts':cs,'replay_vs_stderr':check}
    json.dump(L,open(OUT+'/t0_ledger.json','w'),indent=1)
