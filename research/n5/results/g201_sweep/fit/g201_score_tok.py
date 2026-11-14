import json,math,itertools
D=json.load(open("/tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/g201.json"))
TS=[128,256,512,1024,2048,4096,8192,16384,32768]; W=[TS[0]]+[TS[i]-TS[i-1] for i in range(1,9)]
def P(sc,T): gb,pm,tpp=sc; return min(pm,max(1,math.ceil(math.ceil(T/64)/tpp)))
def vals(H,K,s):
    sc,lc,sw=s; G=H//K; out=[]
    for T in TS:
        gb,p=(sc[0],P(sc,T)) if (sw==0 or T<sw) else (G,lc)
        out.append(D[f"{H}/{K}/{T}"].get(f"g{gb}/P{p}"))
    return out
REST={(12,2):197,(14,2):150,(16,2):295,(16,4):250,(16,8):140,(28,4):820,(32,8):750,(32,4):600,(64,8):1500}
def m_tok(v,b,r):
    a=list(itertools.accumulate(w*(x+r) for w,x in zip(W,v))); c=list(itertools.accumulate(w*(x+r) for w,x in zip(W,b))); return sum(x/y for x,y in zip(a,c))/len(a)
def m_abs(v,b):
    a=list(itertools.accumulate(w*x for w,x in zip(W,v))); c=list(itertools.accumulate(w*x for w,x in zip(W,b))); return sum(a)/sum(c)
def m_rel(v,b):
    a=list(itertools.accumulate(w*x for w,x in zip(W,v))); c=list(itertools.accumulate(w*x for w,x in zip(W,b))); return sum(x/y for x,y in zip(a,c))/len(a)
G196={(12,2):((2,2,5),7,1722),(14,2):((1,1,1),7,304),(16,2):((2,1,1),7,861),(16,4):((2,1,1),3,512),(16,8):((2,1,1),3,2048),(28,4):((7,3,1),7,4871),(32,8):((4,1,1),3,1218)}
R2={(12,2):((2,2,7),7,1515),(16,2):((4,3,2),7,2940)}
NEW={}
for l in open("/tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/g201_sched_tok.txt"):
    t=eval(l.replace("np.float64","").replace(") (","), (",1)); NEW[t[0]]=(t[1][1],t[1][2],t[1][3] if t[1][3]<10**9 else 0)
for sh in NEW:
    H,K=sh; b=[min(x for n,x in D[f"{H}/{K}/{T}"].items() if n[0]=="g") for T in TS]  # best DT1 per cell
    row=f"{H}/{K}: "
    for name,tab in (("new",NEW),("g196",G196),("r2",R2)):
        if sh in tab:
            v=vals(H,K,tab[sh])
            if None in v: row+=f"{name} n/a  "; continue
            cell=max(x/y-1 for x,y in zip(v,b))
            tc=max((x+REST[sh])/(y+REST[sh])-1 for x,y in zip(v,b)); row+=f"{name} tok {m_tok(v,b,REST[sh]):.5f} maxtokcell {100*tc:.2f}% attncell {100*cell:.0f}%  "
    print(row)
