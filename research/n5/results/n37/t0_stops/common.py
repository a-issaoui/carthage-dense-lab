import json,pickle
S='<scratch>'
OUT=S+'/t0_stops'
TASKS8=['version','paginate','wordfreq','logstats','inventory','winner','table','intervals']
runs=pickle.load(open(S+'/t0_ledger/runs.pkl','rb'))
led=json.load(open(S+'/t0_ledger/t0_ledger.json'))['task_runs']
items=[]
i=0
for r in runs:
    rn=r['path'].replace('research/n5/results/','').replace('.json','')
    for k,T in enumerate(r['tasks']):
        L=led[i]; i+=1
        assert L['run']==rn and L['task']==T['name'],(L['run'],rn)
        items.append({'run':rn,'task':T['name'],'T':T,'L':L,'raw':bool(r['raw']),'k':k})
assert i==len(led)
def volstop(x):
    return (not x['L']['success']) and x['L']['ending']=='voluntary_stop_text' and not any(d in x['L']['det'] for d in ('D1','D2','D3','D4'))
import importlib.util
spec=importlib.util.spec_from_file_location('e2','<repo-root>/research/n5/results/claude_backend/e2e1/e2e2_tasks.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
TASK={t['name']:t for t in m.TASKS}
