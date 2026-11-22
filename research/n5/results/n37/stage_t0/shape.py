import json,sys
d=json.load(open(sys.argv[1]))
print(type(d), list(d.keys())[:30] if isinstance(d,dict) else len(d))
ts=d['tasks']
t=ts[0]
print({k:(type(v).__name__, (v if not isinstance(v,(list,dict,str)) else len(v))) for k,v in t.items()})
tu=t['turns'][0]
def sh(o,dep=0,pre=''):
    if isinstance(o,dict):
        for k,v in o.items():
            print(pre+str(k), type(v).__name__, (len(v) if hasattr(v,'__len__') else v))
            if dep<3: sh(v,dep+1,pre+'  ')
    elif isinstance(o,list) and o:
        sh(o[-1],dep+1,pre+'  [-1]')
sh(tu)
print([ (x['name'],x['success']) for x in ts if not x['success']])
