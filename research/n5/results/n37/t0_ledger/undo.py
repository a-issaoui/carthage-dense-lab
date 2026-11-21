import pickle,os,hashlib,json
OUT=os.path.dirname(os.path.abspath(__file__))
runs=pickle.load(open(OUT+'/runs.pkl','rb'))
for r in runs:
    if any(s in r['path'] for s in('ro_a','combined_r2','t1_free.json','e2e2_armB')):
        for T in r['tasks']:
            if T['name']=='undo':
                print(r['path'][20:])
                ids={}
                row=[]
                for t in T['turns']:
                    k=json.dumps([[c['name'],{a:b for a,b in c['input'].items() if a!='description'}] for c in t['calls']],sort_keys=True)
                    row.append(ids.setdefault(k,len(ids)))
                print('  turn-answer ids (description ignored):',row)
                ids2={};row2=[]
                for t in T['turns']:
                    k=json.dumps([[c['name'],c['input'],hashlib.sha256((c['result'] or '').encode()).hexdigest()] for c in t['calls']],sort_keys=True)
                    row2.append(ids2.setdefault(k,len(ids2)))
                print('  with result:',row2)
                for i in range(max(0,len(T['turns'])-8),len(T['turns'])):
                    t=T['turns'][i]; print('   t%d'%(i+1),[ (c['name'],str(c['input'].get('command',c['input'].get('file_path','')))[:50].replace('\n',' ')) for c in t['calls']][:3])
