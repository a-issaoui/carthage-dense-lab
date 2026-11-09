import json,sys,numpy as np
from collections import defaultdict
from scipy.optimize import differential_evolution
from concurrent.futures import ProcessPoolExecutor
src=open(sys.argv[2]).read().split("y=np.array")[0]
exec(src)
rows=allrows if "allrows" in dir() else rows
cells=defaultdict(list)
for r in rows: cells[r[:4]].append(r)
shapes=sorted({k[:2] for k in cells})
lo=[0,0,0,.8,0,0,0,.05,0,0,0,0,0]; hi=[3,1,20,1.,20,1,20,1.,2,1,4,40,5]
def reg(c,keys):
    out=[]
    for k in keys:
        v=cells[k]; bt=min(r[-1] for r in v); ch=min(v,key=lambda r:pred(c,*r[:-1])); out.append(ch[-1]/bt-1)
    return np.array(out)
def one(sh):
    tr=[k for k in cells if k[:2]!=sh]; te=[k for k in cells if k[:2]==sh]
    o=lambda c:(lambda g:g.mean()+0.3*g.max())(reg(c,tr))
    r=differential_evolution(o,list(zip(lo,hi)),x0=np.clip(json.load(open(sys.argv[3])),lo,hi),seed=1,maxiter=100,popsize=15,tol=1e-6,polish=False)
    g=reg(r.x,te); return sh,g.mean(),g.max(),[(k[3],round(100*x,1)) for k,x in zip(te,g) if x>0.02]
with ProcessPoolExecutor(4) as ex:
    for sh,m,mx,bad in ex.map(one,shapes): print(f"held out {sh[0]}/{sh[1]}: regret mean {100*m:.2f}% max {100*mx:.2f}%  >2%: {bad}",flush=True)
