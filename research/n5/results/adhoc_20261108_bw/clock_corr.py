import json,sys,statistics as st,os,math
S=sys.argv[1]
rep=json.load(open(f"{S}/val_shape.json"))["captures"]
xs=[]
for k,r in rep.items():
    md=f"profiles/{k}.metadata.json"
    if not os.path.exists(md): print("no md",k); continue
    tl=json.load(open(md)).get("telemetry_during",{}).get("timeline") or []
    busy=[s for s in tl if (s.get("power_w") or 0)>25]
    if not busy: print("no busy",k); continue
    f=st.mean(s["clock_sm_mhz"] for s in busy)
    xs.append((f,r["token_error"],k,len(busy)))
xs.sort()
for f,e,k,n in xs: print("%7.1f %+6.2f%% %3d %s"%(f,100*e,n,k))
mf=st.mean(x[0] for x in xs); me=st.mean(x[1] for x in xs)
cov=sum((x[0]-mf)*(x[1]-me) for x in xs); r=cov/math.sqrt(sum((x[0]-mf)**2 for x in xs)*sum((x[1]-me)**2 for x in xs))
print("n",len(xs),"pearson r(clock, token error) %.3f"%r)
