import sys,json,re,collections
sys.path.insert(0,'.')
from common import items
recs=json.load(open('recs2.json'))
byn={r['n']:r for r in recs}
def sq(s,n): 
    s=re.sub(r'\s+',' ',s or '')
    return s if len(s)<=n else s[:n]+'…[%d]'%len(s)
def view(task,which,CM=420,RS=260,full=False,keys=None,brief=True):
    g=collections.OrderedDict()
    for r in recs:
        if r['task']==task and ((which=='vol' and r['vol']) or (which=='pass' and r['success']) or (which=='other' and not r['success'] and not r['vol'])): g.setdefault(r['key'],[]).append(r)
    for k,L in g.items():
        if keys and k[:6] not in keys: continue
        r=L[0]; T=items[r['n']]['T']
        print('=== %s %s KEY %s n=%d prod %s turns %d run %s'%(task,which,k[:6],len(L),r['prod'],len(T['turns']),r['run']))
        le=-1
        for ti,t in enumerate(T['turns']):
            for c in t['calls']:
                if (c['name']=='Edit' and c['is_error'] is False) or (c['name']=='Bash' and 'new_content' in str(c['input'].get('command')) ): le=ti
        for ti,t in enumerate(T['turns']):
            det=full or ti>le
            if brief and not det and ti<le:
                print(' T%d pre: %s'%(ti+1,' ; '.join((sq(c['input'].get('command',''),70) if c['name']=='Bash' else c['name']+(' err' if c['is_error'] else '')) for c in t['calls']))); continue
            tx=sq(t['text'],160 if det or ti==len(T['turns'])-1 else 60)
            print(' T%d%s %s'%(ti+1,'*' if ti==le else '',tx))
            for c in t['calls']:
                if c['name']=='Bash':
                    print('    $ %s\n      => %s%s'%(sq(c['input'].get('command',''),CM if det else 150),'[ERR] ' if c['is_error'] else '',sq(c['result'],RS if det else 110)))
                elif c['name']=='Edit': print('    EDIT %s err=%s'%(c['input']['file_path'],c['is_error']))
                else: print('    %s %s'%(c['name'],sq(json.dumps(c['input']),80)))
if __name__=='__main__':
    a=sys.argv[1:]
    import os
    view(a[0],a[1],keys=a[2].split(',') if len(a)>2 and a[2]!='-' else None,full=len(a)>3,CM=int(os.environ.get('CM','420')),RS=int(os.environ.get('RS','260')))
