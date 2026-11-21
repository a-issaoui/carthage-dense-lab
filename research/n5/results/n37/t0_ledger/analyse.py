import json,os,re,hashlib,pickle,collections,statistics
OUT=os.path.dirname(os.path.abspath(__file__))
runs=pickle.load(open(OUT+'/runs.pkl','rb'))
EDIT_TOOLS={'Edit','Write','MultiEdit','NotebookEdit'}
NOTICE='The server ended this turn'
def unquote(s):
    o=[];q=None;i=0
    while i<len(s):
        c=s[i]
        if q is None:
            if c=='\\': i+=2; continue
            if c in '\'"': q=c
            else: o.append(c)
        else:
            if c=='\\' and q=='"': i+=2; continue
            if c==q: q=None; o.append(' Q ')
        i+=1
    return ''.join(o)
CMDW=r'(?:^|[;&|(\n]\s*|\bxargs\s+(?:-\S+\s+)*|\bsudo\s+|\bthen\s+|\bdo\s+)(tee|mv|cp|rm|touch|mkdir|rmdir|patch|ln|chmod|truncate|dd|install)\b'
PYW=re.compile(r"open\([^)]*['\"][wax][bt]?\+?['\"]|mode\s*=\s*['\"][wax]|\.write_text\(|\.write_bytes\(|\.write\(|\.writelines\(|os\.(remove|rename|replace|unlink|makedirs|mkdir|rmdir)|shutil\.|\.unlink\(|\.mkdir\(|\.touch\(|writeFile|appendFile|fs\.write|json\.dump\(|pickle\.dump\(")
def bash_write(cmd):
    u=unquote(cmd)
    u=re.sub(r'&>>?\s*/dev/null','',u); u=re.sub(r'\d*>>?\s*/dev/null','',u); u=re.sub(r'\d*>&\d','',u)
    if re.search(r'(?<![-=])>(?!=)',u): return 'R1_redirect'
    if re.search(CMDW,u): return 'R2_cmdword'
    if re.search(r'\bsed\b[^|;&\n]*\s-[a-zA-Z]*i|\bsed\b[^|;&\n]*--in-place|\bperl\b[^|;&\n]*\s-[a-zA-Z]*i',u): return 'R3_inplace'
    if re.search(r'\bgit\s+(apply|checkout|restore|reset|stash|revert|clean|am|cherry-pick|merge|rebase|pull|mv|rm|switch)\b',u): return 'R4_git'
    if PYW.search(cmd): return 'R5_script_write'
    if re.search(r'\b(pip3?|npm|yarn|pnpm|cargo|go|apt|dnf)\s+(install|i|ci|add|get)\b|\bfind\b[^|;&\n]*\s-(delete|exec)\b',u): return 'R6_install_or_find_exec'
    return None
RO={'ls','cat','find','head','tail','grep','rg','egrep','fgrep','wc','echo','pwd','tree','file','stat','diff','cd','sort','uniq','cut','nl','less','more','which','type','xxd','od','hexdump','printf','test','true','[','sed','awk','tr','basename','dirname','realpath','readlink','du','df','env','date','whoami','column','cmp','strings'}
def bash_ro(cmd):
    u=unquote(cmd)
    for seg in re.split(r'&&|\|\||[;|\n]',u):
        seg=re.sub(r'^\s*(\w+=\S*\s+)*','',seg).strip()
        if not seg: continue
        w=seg.split()
        if w[0]=='git' and len(w)>1 and w[1] in('status','diff','log','show','branch','ls-files'): continue
        if w[0] not in RO: return False
    return True
MON='(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)'
def strip_ids(s): return re.sub(r'toolu_[0-9A-Za-z]+','ID',s)
def norm(s):
    s=strip_ids(s)
    s=re.sub(r'\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?','<DATE>',s)
    s=re.sub(r'\b\d{1,2}:\d{2}:\d{2}(?:\.\d+)?\b','<TIME>',s)
    s=re.sub(MON+r'\s+\d{1,2}\s+(?:\d{2}:\d{2}|\d{4})','<DATE>',s)
    s=re.sub(r'\bin \d+(?:\.\d+)?\s?(?:ms|s|sec|secs|seconds?|m)\b','in <DUR>',s)
    s=re.sub(r'\b\d+(?:\.\d+)?\s?(?:ms|µs|us|ns)\b','<DUR>',s)
    s=re.sub(r'\b\d+\.\d+s\b','<DUR>',s)
    s=re.sub(r'0x[0-9a-fA-F]{6,}','<ADDR>',s)
    return s
def sha(s): return hashlib.sha256(s.encode()).hexdigest()[:16]
def fp(c): return c['name']+' '+json.dumps(c['input'],sort_keys=True,ensure_ascii=False)
def is_edit(c,bash_edits):
    if c['name'] in EDIT_TOOLS: return c['is_error'] is not True   # unknown result (last turn) counted as an edit
    if c['name']=='Bash' and bash_edits: return bash_write(str(c['input'].get('command','')))is not None
    return False
def cat(c):
    if c['name'] in('Read','Grep','Glob','LS'): return 'ro'
    if c['name']=='Bash':
        cmd=str(c['input'].get('command',''))
        if bash_write(cmd): return 'other'
        return 'ro' if bash_ro(cmd) else 'run'
    return 'other'
def is_err(c):
    r=c['result']
    if r is None: return False
    if c['is_error']: return True
    if c['name']=='Bash' and (re.search(r'Error|Traceback|FAILED',r) or re.search(r'[Ee]xit (?:code|status) [1-9]|non-zero exit',r)): return True
    return False
def lastline(r):
    ls=[l.strip() for l in norm(r).splitlines() if l.strip()]
    return ls[-1] if ls else ''
def short(s,n=110): return re.sub(r'\s+',' ',s)[:n]
def analyse(T,bash_edits=True,usenorm=True):
    tu=T['turns'];n=len(tu);F={};W={}
    def fire(d,i,what):
        if d not in F: F[d]=i;W[d]=short(what)
    ans=[(t['text'],tuple(fp(c) for c in t['calls'])) for t in tu]
    cf=[a[1] for a in ans]
    ed=[any(is_edit(c,bash_edits) for c in t['calls']) for t in tu]
    for i in range(n):
        if i>0 and ans[i]==ans[i-1] and (ans[i][0] or ans[i][1]): fire('D1a_identical',i,cf[i][0] if cf[i] else ans[i][0])
        if NOTICE in tu[i]['text']: fire('D1b_server_notice',i,tu[i]['text'][-110:])
    for d in('D1a_identical','D1b_server_notice'):
        if d in F and ('D1' not in F or F[d]<F['D1']): F['D1']=F[d];W['D1']=W[d]
    for k in range(2,9):
        for i in range(2*k-1,n):
            w=range(i-2*k+1,i+1)
            if all(cf[x] for x in w) and cf[i-k+1:i+1]==cf[i-2*k+1:i-k+1] and not any(ed[x] for x in w):
                fire('D2_k%d'%k,i,'k=%d: '%k+' || '.join(short(c[0],40) for c in cf[i-k+1:i+1])); break
    ks=[(F[d],d) for d in F if d.startswith('D2_k')]
    if ks: i,d=min(ks); F['D2']=i;W['D2']=W[d]
    epoch=0;cnt=collections.Counter();ecnt=collections.Counter()
    for i,t in enumerate(tu):
        for c in t['calls']:
            if c['result'] is not None:
                r=c['result']; rf=sha(norm(r) if usenorm else strip_ids(r)); key=(fp(c),rf,epoch); cnt[key]+=1; ct=cat(c)
                what=fp(c)+' => '+short(r,40)
                if cnt[key]==2: fire('D3',i,what); fire('D3_'+ct,i,what)
                if cnt[key]==3: fire('D3b',i,what); fire('D3b_'+ct,i,what)
                if is_err(c):
                    l=lastline(r); ecnt[(epoch,l)]+=1
                    if ecnt[(epoch,l)]==3: fire('D4',i,l)
            if is_edit(c,bash_edits): epoch+=1
    us=[(F[d],d) for d in('D2','D3b','D4') if d in F]
    if us: i,d=min(us); F['U_D2|D3b|D4']=i;W['U_D2|D3b|D4']=d+': '+W[d]
    res={}
    cum=0;cw=[]
    for t in tu: cum+=t['wall_s'];cw.append(cum)
    for d,i in F.items():
        nxt=[x for x in range(i+1,n) if ed[x]]
        res[d]={'fire_turn':i+1,'total_turns':n,'turns_after':n-1-i,'model_wall_after_s':round(cw[-1]-cw[i],1),'task_wall_after_upper_s':round(T['wall_s']-cw[i],1),
                'edit_after':bool(nxt),'edit_after_turn':nxt[0]+1 if nxt else None,'what':W[d]}
    return res
def ending(T):
    if T['success']: return 'pass'
    if T['timeout']: return 'timeout'
    last=T['turns'][-1] if T['turns'] else None
    if last is None: return 'other'
    if NOTICE in last['text']: return 'server_ended'
    if last['stop']=='end_turn': return 'voluntary_stop_text' if last['text'].strip() else 'voluntary_stop_empty'
    return 'other(stop=%s)'%last['stop']
ledger=[];rule=collections.Counter()
for r in runs:
    rn=r['path'].replace('research/n5/results/','').replace('.json','')
    for T in r['tasks']:
        for t in T['turns']:
            for c in t['calls']:
                if c['name']=='Bash': rule[bash_write(str(c['input'].get('command','')))or 'none']+=1; rule['cat_'+cat(c)]+=1
                else: rule['tool_'+c['name']]+=1
        ledger.append({'run':rn,'raw':bool(r['raw']),'task':T['name'],'success':T['success'],'timeout':T['timeout'],'ending':ending(T),'turns':len(T['turns']),'wall_s':T['wall_s'],
            'model_wall_s':round(sum(t['wall_s'] for t in T['turns']),1),'det':analyse(T),'det_toolEditsOnly':analyse(T,bash_edits=False),'det_rawResultFp':analyse(T,usenorm=False),'_T':T})
def med(v): return '-' if not v else '%g [%g..%g]'%(round(statistics.median(v),1),round(min(v),1),round(max(v),1))
fails=[x for x in ledger if not x['success']];NF=len(fails)
P=print
P('runs',len(runs),'with raw',sum(1 for r in runs if r['raw']),'task-runs',len(ledger),'failing',NF,'(timeouts',sum(x['timeout'] for x in ledger),') passing',len(ledger)-NF, 'unlinked result turns',sum(r['mismatch'] for r in runs))
P('bash/tool call classes',dict(rule))
DETS=['D1','D1a_identical','D1b_server_notice','D2']+['D2_k%d'%k for k in range(2,9)]+['D3','D3_run','D3_ro','D3_other','D3b','D3b_run','D3b_ro','D3b_other','D4','U_D2|D3b|D4']
summary={}
def table(key,title):
    P('\n==',title)
    P('det | fired fail pass | prec recall | FAIL: fire_turn; total; turns_after; model_wall_after | sum model_wall_after (upper task wall) | PASS: fire_turn; total; turns_after; model_wall_after; recovered(edit after)')
    for d in DETS:
        f=[x for x in ledger if d in x[key]]
        ff=[x for x in f if not x['success']];pp=[x for x in f if x['success']]
        g=lambda L,k,d=d:[x[key][d][k] for x in L]
        row={'fired':len(f),'fail':len(ff),'pass':len(pp),'precision':round(len(ff)/len(f),3) if f else None,'recall':round(len(ff)/NF,3),
             'fail_sum_model_wall_after_s':round(sum(g(ff,'model_wall_after_s'))),'fail_sum_task_wall_after_upper_s':round(sum(g(ff,'task_wall_after_upper_s'))),
             'pass_sum_model_wall_after_s':round(sum(g(pp,'model_wall_after_s'))),'pass_edit_after':sum(g(pp,'edit_after')),
             'fail_tasks':dict(collections.Counter(x['task'] for x in ff).most_common()),'pass_tasks':dict(collections.Counter(x['task'] for x in pp).most_common())}
        for nm,L in(('fail',ff),('pass',pp)):
            for k in('fire_turn','total_turns','turns_after','model_wall_after_s','task_wall_after_upper_s'): row[nm+'_'+k+'_median_range']=med(g(L,k))
        summary.setdefault(key,{})[d]=row
        P(d,'|',len(f),len(ff),len(pp),'|',row['precision'],row['recall'],'|',med(g(ff,'fire_turn')),';',med(g(ff,'total_turns')),';',med(g(ff,'turns_after')),';',med(g(ff,'model_wall_after_s')),'|',row['fail_sum_model_wall_after_s'],'(%d)'%row['fail_sum_task_wall_after_upper_s'],'|',med(g(pp,'fire_turn')),';',med(g(pp,'total_turns')),';',med(g(pp,'turns_after')),';',med(g(pp,'model_wall_after_s')),';',row['pass_edit_after'],'/',len(pp))
table('det','MAIN (edits = tools + Bash heuristic; normalised result fp)')
for d in DETS:
    s=summary['det'][d]; P(d,'FAIL',s['fail_tasks'],'PASS',s['pass_tasks'])
table('det_toolEditsOnly','SENSITIVITY A: edits = Edit/Write tools only')
table('det_rawResultFp','SENSITIVITY B: raw result fingerprint (ids removed only)')
P('\n== failing task-runs caught by no detector')
for label,ds in(('none of D1,D2,D3,D3b,D4',['D1','D2','D3','D4']),('none of D2,D3b,D4',['U_D2|D3b|D4']),('none of D1,D2,D3b,D4',['D1','U_D2|D3b|D4'])):
    un=[x for x in fails if not any(d in x['det'] for d in ds)]
    by=collections.defaultdict(collections.Counter)
    for x in un: by[x['ending']][x['task']]+=1
    P(label,':',len(un),'of',NF)
    for e,c in by.items(): P('   ',e,sum(c.values()),dict(c.most_common()))
    summary.setdefault('uncaught',{})[label]={e:dict(c) for e,c in by.items()}
P('all failing by ending',dict(collections.Counter(x['ending'] for x in fails)))
P('\n== passing task-runs where D2, D3b or D4 fires')
for x in ledger:
    if x['success']:
        for d in('D2','D3b','D4'):
            if d in x['det']:
                v=x['det'][d]; P(x['run'],x['task'],d,'t%d/%d'%(v['fire_turn'],v['total_turns']),'| '+v['what'],'| edit_after:',('t%d'%v['edit_after_turn']) if v['edit_after'] else 'no','| pass; after: %d turns, %gs'%(v['turns_after'],v['model_wall_after_s']))
P('\n== undo: D2 cycles');
for x in ledger:
    if x['task']=='undo':
        d=x['det']; ks={k:d[k]['fire_turn'] for k in d if k.startswith('D2_k')}
        P(x['run'],x['ending'],'turns',x['turns'],'D2k',ks,{k:d[k]['fire_turn'] for k in('D1','D3','D3b','D4') if k in d}, (d['D2']['what'] if 'D2_k6' in d else ''))
P('\n== extract: ModuleNotFoundError')
for x in ledger:
    if x['task']=='extract':
        T=x['_T'];hits=[i+1 for i,t in enumerate(T['turns']) for c in t['calls'] if c['result'] and 'ModuleNotFoundError' in c['result']]
        d=x['det']
        if hits: P(x['run'],x['ending'],'turns',x['turns'],'MNF result turns',hits,{k:d[k]['fire_turn'] for k in('D1','D2','D3','D3b','D4') if k in d},'|',d.get('D4',d.get('D3',{})).get('what',''))
        x['extract_mnf_turns']=hits
P('extract task-runs total',sum(1 for x in ledger if x['task']=='extract'),'failing',sum(1 for x in ledger if x['task']=='extract' and not x['success']))
for x in ledger: x.pop('_T')
json.dump({'definitions':'see report; fire_turn is 1-based; turns_after = total_turns - fire_turn; model_wall_after_s = sum of turn wall_s after the firing turn; task_wall_after_upper_s = task wall_s - cumulative turn wall_s through the firing turn (includes tool time before the firing: upper bound)',
  'runs':[{'path':r['path'],'raw':r['raw'],'server_args':r['server_args'],'tasks':len(r['tasks'])} for r in runs],'summary':summary,'task_runs':ledger},open(OUT+'/t0_ledger.json','w'),indent=1)
