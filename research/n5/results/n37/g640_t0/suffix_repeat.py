import json,sys,re,collections
def reply(fr):
    out=''.join((f[2].get('delta') or {}).get('text','') or (f[2].get('delta') or {}).get('partial_json','') or '' for f in fr if f[1]=='content_block_delta')
    stop=next(((f[2].get('delta') or {}).get('stop_reason') for f in fr if f[1]=='message_delta'),None)
    return out,stop
def tail_repeat(s,maxp=2000):
    """largest covered length r*p such that s ends with r>=2 copies of its last p chars (suffix periodicity)"""
    n=len(s); best=(0,0,0)
    for p in range(1,min(maxp,n//2)+1):
        k=0
        while k+p<n and s[n-1-k]==s[n-1-k-p]: k+=1
        cov=k+p; r=cov//p
        if r>=2 and cov>best[0]: best=(cov,p,r)
    return best
# online view: at every prefix end would the rule fire? approximate by scanning prefixes at line ends and every 200 chars
cap=[];ok=[]
for path in sys.argv[1:]:
    for l in open(path):
        r=json.loads(l); fr=r.get('frames') or []
        try: out,stop=reply(fr)
        except Exception: continue
        m=(0,0,0)
        for e in range(200,len(out)+200,200):
            b=tail_repeat(out[:e]);
            if b[0]>m[0]: m=b
        (cap if stop=='max_tokens' else ok).append((m,r['task'],path.split('/')[-2],len(out)))
ok.sort(reverse=True); print('non-capped replies',len(ok),'top covered (chars, period, repeats):'); [print('  ',x) for x in ok[:8]]
print('capped:'); [print('  ',x) for x in cap]
