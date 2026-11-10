import sqlite3
c=sqlite3.connect('k3.sqlite')
rows=c.execute("select n.start,n.end,coalesce(n.text,s.value),n.globalTid from NVTX_EVENTS n left join StringIds s on n.textId=s.id where coalesce(n.text,s.value) in ('bpts.pass','bpts.verify','bpts.draft','bpts.verify_copy') order by n.start").fetchall()
passes=[r for r in rows if r[2]=='bpts.pass']
# group by gaps > 200ms
groups=[[passes[0]]]
for p in passes[1:]:
    if p[0]-groups[-1][-1][1]>2e8: groups.append([p])
    else: groups[-1].append(p)
for i,g in enumerate(groups):
    print(i,len(g),round((g[0][0])/1e9,3),round(g[-1][1]/1e9,3), round(sum(p[1]-p[0] for p in g)/1e6/len(g),1))
import bisect
sub=[r for r in rows if r[2]!='bpts.pass']
starts=[r[0] for r in sub]
def stats(gs,label):
    tot={'pass':0,'bpts.draft':0,'bpts.verify':0,'bpts.verify_copy':0}; n=0; ncopy=0; nplain=0
    for g in gs:
        for p in g:
            n+=1; tot['pass']+=p[1]-p[0]
            i=bisect.bisect_left(starts,p[0])
            while i<len(sub) and sub[i][0]<p[1]:
                tot[sub[i][2]]+=sub[i][1]-sub[i][0]
                if sub[i][2]=='bpts.verify_copy': ncopy+=1
                if sub[i][2]=='bpts.verify': nplain+=1
                i+=1
    print(label,'passes',n,'copy',ncopy,'plane',nplain,{k:round(v/1e6,1) for k,v in tot.items()}, 'per pass ms',{k:round(v/1e6/n,1) for k,v in tot.items()})
stats(groups[1:12],'K1'); stats(groups[12:23],'K2'); stats(groups[23:34],'K3')
