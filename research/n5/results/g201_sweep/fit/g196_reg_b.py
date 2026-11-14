import json,math,sys,numpy as np
from collections import defaultdict
from scipy.optimize import differential_evolution
exec(open(sys.argv[2]).read().split("y=np.array")[0].replace("D=json.load(open(sys.argv[1]))","D=json.load(open(sys.argv[1]))"))
rows=[r for r in rows] if "allrows" not in dir() else allrows
cells=defaultdict(list)
for r in rows: cells[r[:4]].append(r)
keys=sorted(cells)
def regrets(c):
    out=[]
    for k in keys:
        v=cells[k]; bt=min(r[-1] for r in v)
        ch=min(v,key=lambda r:pred(c,*r[:-1])); out.append(ch[-1]/bt-1)
    return np.array(out)
def obj(c):
    g=regrets(c); return g.mean()+0.3*g.max()
c0=json.load(open(sys.argv[3]))
lo=[0,0,0,.8,0,0,0,.05,0,0,0,0,0]; hi=[3,1,20,1.,20,1,20,1.,2,1,4,40,5]
x0=np.clip(c0,lo,hi)
r=differential_evolution(obj,list(zip(lo,hi)),x0=x0,seed=1,maxiter=150,popsize=20,tol=1e-6,polish=False,workers=1)
c=r.x; g=regrets(c)
print("coef",np.round(c,3)); print("regret mean %.2f%% max %.2f%% cells>2%%: %d/%d"%(100*g.mean(),100*g.max(),(g>0.02).sum(),len(g)))
for k,x in zip(keys,g):
    if x>0.02: print(k,"%.1f%%"%(100*x))
json.dump(list(c),open(sys.argv[3].replace(".json","_reg.json"),"w"))
