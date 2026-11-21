import collections, hashlib, json, os, re
from common import OUT, TASK, TASKS8, items, volstop
import subprocess,shutil
def key(T): return hashlib.sha256(json.dumps([[t['text'],[[c['name'],c['input']] for c in t['calls']]] for t in T['turns']],sort_keys=True).encode()).hexdigest()[:12]
def rebuild(x,d):
    """returns (files dict, notes)"""
    task=TASK[x['task']]; files=dict(task['files']); notes=[]
    for ti,t in enumerate(x['T']['turns']):
        for c in t['calls']:
            if c['name']=='Edit':
                if c['is_error'] is not False:
                    notes.append('edit_err_or_unknown@%d'%(ti+1)); continue
                fn=os.path.relpath(c['input']['file_path'],'/tmp/w') if c['input']['file_path'].startswith('/') else c['input']['file_path']
                old,new=c['input']['old_string'],c['input']['new_string']
                cur=files.get(fn)
                if cur is None: notes.append('edit_missing_file:%s@%d'%(fn,ti+1)); continue
                n=cur.count(old)
                if n==0: notes.append('OLD_NOT_FOUND@%d'%(ti+1)); continue
                if n>1 and not c['input'].get('replace_all'): notes.append('OLD_AMBIG@%d'%(ti+1))
                files[fn]=cur.replace(old,new) if c['input'].get('replace_all') else cur.replace(old,new,1)
            elif c['name']=='Bash':
                cmd=str(c['input'].get('command',''))
                if 'new_content' in cmd and "open('/tmp/w/version.py', 'w')" in cmd and c['is_error'] is False:
                    os.makedirs(d,exist_ok=True)
                    for f,v in files.items(): open(os.path.join(d,f),'w').write(v)
                    subprocess.run(['bash','-c',cmd.replace('/tmp/w',d)],cwd=d,check=True,timeout=20)
                    files['version.py']=open(os.path.join(d,'version.py')).read(); notes.append('bash_edit@%d'%(ti+1))
            elif c['name'] in('Write','MultiEdit','NotebookEdit'): notes.append('UNHANDLED '+c['name'])
        # consistency: Read results of product file vs reconstructed
        for c in t['calls']:
            if c['name']=='Read' and c['result'] and c['is_error'] is False and 'offset' not in c['input'] and 'limit' not in c['input']:
                fn=os.path.relpath(c['input']['file_path'],'/tmp/w')
                if fn in files:
                    got='\n'.join(re.sub(r'^\s*\d+\t','',l) for l in c['result'].split('\n') if re.match(r'^\s*\d+\t',l))
                    # compare against state BEFORE this turn's edits is right only if read precedes edits; flag only
                    if got.rstrip('\n')!=files[fn].rstrip('\n'): notes.append('read_mismatch:%s@%d'%(fn,ti+1))
    return files,notes
def run_hidden(x,files,d):
    task=TASK[x['task']]
    if os.path.exists(d): shutil.rmtree(d)
    os.makedirs(d)
    for f,v in files.items(): open(os.path.join(d,f),'w').write(v)
    ed=[f for f in task['files'] if f not in task['editable'] and files[f]!=task['files'][f]]
    for f in task['files']:
        if f not in task['editable']: open(os.path.join(d,f),'w').write(task['files'][f])
    res={}
    for hf,txt in task['hidden'].items():
        if txt is None: continue
        open(os.path.join(d,hf),'w').write(txt)
        mod=hf[:-3]
        r=subprocess.run(['python3','-I','-c','import sys;sys.path.insert(0,%r);import unittest;unittest.main(module=%r,argv=["x","-v"])'%(d,mod)],cwd=d,capture_output=True,text=True,timeout=60)
        out=r.stderr
        # first assertion message per failing test
        blocks=re.split(r'^={20,}\n',out,flags=re.M)[1:]
        det=[]
        for b in blocks:
            m=re.match(r'(FAIL|ERROR): (\S+)',b)
            ls=[l for l in b.split('\n') if l.strip()]
            line=[l.strip() for l in ls if l.startswith('    ') and not l.strip().startswith('~') and not l.strip().startswith('^')]
            tail=[l for l in ls if re.match(r'^[A-Za-z_.]*(Error|Exception)',l)]
            det.append((m.group(1),m.group(2),(line[-1] if line else '')[:150],(tail[-1] if tail else ls[-1])[:230]))
        res[hf]={'rc':r.returncode,'fails':det,'tail':out.strip().split('\n')[-1]}
    return res,ed
if __name__=='__main__':
    recs=[]
    for n,x in enumerate(items):
        if x['task'] not in TASKS8: continue
        d=OUT+'/work/%s_%d'%(x['task'],n)
        files,notes=rebuild(x,d)
        res,ed=run_hidden(x,files,d)
        ok=all(v['rc']==0 for v in res.values()) and not ed
        recs.append({'n':n,'run':x['run'],'task':x['task'],'success':x['L']['success'],'ending':x['L']['ending'],'vol':volstop(x),'key':key(x['T']),'notes':notes,'res':res,'edited_protected':ed,'rebuilt_ok':ok,'why':x['T']['why'],'files':{f:files[f] for f in TASK[x['task']]['editable']},'dir':d,'turns':len(x['T']['turns'])})
    json.dump(recs,open(OUT+'/recs.json','w'),indent=1)
    print('n',len(recs),'agree',sum(r['rebuilt_ok']==r['success'] for r in recs))
    for r in recs:
        if r['rebuilt_ok']!=r['success'] or any(not nn.startswith(('read_mismatch','bash_edit','edit_err')) for nn in r['notes']): print('DISAGREE/NOTE',r['run'],r['task'],r['success'],r['rebuilt_ok'],r['ending'],r['notes'],r['why'])
    print(collections.Counter(nn.split('@')[0] for r in recs for nn in r['notes']))
