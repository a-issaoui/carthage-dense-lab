import json,math,sys,numpy as np
from scipy.optimize import least_squares
from collections import defaultdict
D=json.load(open(sys.argv[1]))
BPSG={1:2}  # fp16 DT1 blocks per SM by GB (occupancy API, GTX 1650)
BPS={"32/32":2}; SM=14; BW=188.1e3; BT=64*128*2*2
rows=[]
for k,c in D.items():
    H,K,T=map(int,k.split("/")); G=H//K
    for n,t in c.items():
        if n[0]=="g":
            gb,P=map(int,n[1:].split("/P")); rows.append((H,K,G,T,gb,P,t))
def pred(c,H,K,G,T,gb,P):
    a,b,s,eff,m0,m1,c0,dup,bb,m2,L,w2,mp=c
    bps=BPSG.get(gb,1); W=bps*SM
    nt=math.ceil(T/64); P=min(P,nt); tpp=math.ceil(nt/P); B=K*(G//gb)*P
    tl=max(L,a+b*gb)*(1+bb*(bps-1))
    tot=0; left=B; wv=0
    while left>0:
        n=min(left,W); left-=n; tot+=w2 if wv else 0; wv+=1
        dram=n*BT/(BW*eff)*(1 if gb==G else dup)
        tot+=s+tpp*max(tl,dram)
    return c0+tot+((m0+mp*P+(m1 if gb>=4 else m2)*P*gb) if P>1 else 0)
bestt=defaultdict(lambda:1e9)
for r in rows: bestt[r[:4]]=min(bestt[r[:4]],r[-1])
allrows=rows; rows=[r for r in rows if r[-1]<=1.3*bestt[r[:4]]]
y=np.array([r[-1] for r in rows])
f=lambda c:np.array([pred(c,*r[:-1]) for r in rows])
lo=[0,0,0,.3,0,0,0,.05,0,0,0,0,0]; hi=[10,5,20,1.,20,5,20,1.,2,5,10,40,5]
best=None
for x0 in ([.3,.45,1,.9,3,.3,3,.5,.5,.3,2,5,.5],[1,.3,3,.8,1,.1,5,.3,1,.1,1.5,10,.2],[.5,.4,.5,.95,.5,.05,4,.6,1.5,.05,2.5,15,1]):
    r=least_squares(lambda c:np.log(f(c)/y),x0,bounds=(lo,hi))
    if best is None or r.cost<best.cost: best=r
c=best.x;p=f(c);e=np.abs(p/y-1)
rows=allrows; y=np.array([r[-1] for r in rows]); p=f(c)
print("a b s eff m0 m1 c0 dup bb m2 L w2 mp",np.round(c,3),"err median %.3f p90 %.3f max %.3f"%(np.median(e),np.quantile(e,.9),e.max()))
g=defaultdict(list)
for r,pp in zip(rows,p): g[r[:4]].append((r[4],r[5],r[6],pp))
reg=[]
for k,v in sorted(g.items()):
    bst=min(v,key=lambda x:x[2]); ch=min(v,key=lambda x:x[3]); rg=ch[2]/bst[2]-1; reg.append(rg)
    if rg>0.02: print(f"{k[0]}/{k[1]} T{k[3]:6d} best g{bst[0]}/P{bst[1]} {bst[2]:7.1f} model g{ch[0]}/P{ch[1]} {ch[2]:7.1f} regret {100*rg:5.1f}%")
print("regret mean %.2f%% max %.2f%% cells>2%%: %d/%d"%(100*np.mean(reg),100*max(reg),sum(r>0.02 for r in reg),len(reg)))
json.dump(list(c),open(sys.argv[1].replace(".json","_coef2.json"),"w"))
