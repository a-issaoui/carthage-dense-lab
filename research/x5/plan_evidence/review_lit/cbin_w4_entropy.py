import json,struct,sys,os
import numpy as np
p=sys.argv[1]
sz=os.path.getsize(p)
f=open(p,'rb'); f.read(8); L=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(L))
T=h['tensors']; end=max(t['offset']+t['nbytes'] for t in T.values())
base=sz-end
print('file',sz,'hdr_end',16+L,'blob_base',base)
mm=np.memmap(p,dtype=np.uint8,mode='r')
glob=np.zeros(16,np.int64); per={}
tot_w4=0; tot_bytes={}
for name,li in h['linears'].items():
    t=T[name+'.qweight']; nb=t['nbytes']
    tot_bytes[li['bits']]=tot_bytes.get(li['bits'],0)+nb
    if li['bits']!=4: continue
    b=np.asarray(mm[base+t['offset']:base+t['offset']+nb])
    hist=np.bincount(b&15,minlength=16)+np.bincount(b>>4,minlength=16)
    glob+=hist; tot_w4+=hist.sum()
    q=hist/hist.sum(); e=-(q[q>0]*np.log2(q[q>0])).sum()
    per[name]=(e,int(hist.sum()),li['has_offsets'])
q=glob/glob.sum(); E=-(q[q>0]*np.log2(q[q>0])).sum()
pt=sum(e*n for e,n,_ in per.values())/tot_w4
print('W4 linears',len(per),'weights',tot_w4)
print('global W4 entropy %.4f bits/weight; per-tensor-codebook weighted %.4f'%(E,pt))
print('hist',glob.tolist())
print('qweight bytes by bits',tot_bytes,'total tensor bytes',sum(t['nbytes'] for t in T.values()))
w4b=tot_w4/2
print('W4 payload share of blob %.3f'%(w4b/sum(t['nbytes'] for t in T.values())))
for n,(e,c,o) in list(per.items())[:6]: print(n,'%.3f'%e,c,o)
