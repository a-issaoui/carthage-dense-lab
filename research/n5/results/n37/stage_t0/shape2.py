import json,sys
d=json.load(open(sys.argv[1]))
t=[x for x in d['tasks'] if x['name']=='version'][0]
print(t['prompt']); print(t['why']); print({k:(str(v)[:150]) for k,v in t['claude'].items()})
for i,tu in enumerate(t['turns']):
    r=tu['request']
    print(i, r['messages'], [ (type(x).__name__, (list(x.keys()) if isinstance(x,dict) else str(x)[:80])) for x in r['tool_results']][:3], tu['stop_reason'])
    for x in r['tool_results'][:2]: print('   ', str(x)[:300])
