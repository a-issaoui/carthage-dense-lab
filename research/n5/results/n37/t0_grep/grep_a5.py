import pickle,importlib.util,subprocess,sys,tempfile,re,collections
spec=importlib.util.spec_from_file_location('t','<repo-root>/research/n5/results/claude_backend/e2e1/e2e2_tasks.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
task=[t for t in m.TASKS if t['name']=='grep'][0]
hs=pickle.load(open('uniq.pkl','rb'))
G=pickle.load(open('grep.pkl','rb'))
tot=collections.Counter()
for h,l in hs.items():
    r,t=l[0]
    src=task['files']['find.py']; n=0
    for tu in t['turns']:
        for c in tu['calls']:
            if c['name']=='Edit' and not c['is_error']:
                i=c['input']; assert i['old_string'] in src; src=src.replace(i['old_string'],i['new_string'],1); n+=1
    d=tempfile.mkdtemp(dir='.',prefix='rep_')
    open(d+'/find.py','w').write(src); open(d+'/test_hidden_find.py','w').write(task['hidden']['test_hidden_find.py'])
    p=subprocess.run([sys.executable,'-m','unittest','-v','test_hidden_find'],cwd=d,capture_output=True,text=True)
    res=re.findall(r'^(test_\w+) .*\.\.\. (\w+)',p.stderr,re.M)
    msg=[x for x in p.stderr.split('\n') if x.startswith('AssertionError')]
    pl=[x.strip() for x in src.split('\n') if 'print(f"{i}' in x]
    # raw output bytes on hidden-style input
    open(d+'/in.txt','w').write("a milk\nsoy-milk")
    o=subprocess.run([sys.executable,'find.py','milk','in.txt'],cwd=d,capture_output=True,text=True).stdout
    cls='PASS' if t['success'] else 'FAIL'
    tot[(cls,'uniq')]+=1; tot[(cls,'runs')]+=len(l)
    print(h,'x%d'%len(l),cls,'edits',n,'| replay:',res,'|',[x[:110] for x in msg],'| code:',pl,'| out on no-final-NL:',repr(o))
print(tot, 'total runs',len(G))
print(collections.Counter((p.split('/')[3], t['success']) for p,t in G))
