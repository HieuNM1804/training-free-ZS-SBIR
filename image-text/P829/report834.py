from pathlib import Path
import numpy as np,csv,hashlib
r=[['split','measure','mean','lo','hi','positive_classes']]
for k in range(2):
 z=np.load(f'p834{k}.npz');b=np.load(f'../P808/p825{k}.npz');assert z['code']==hashlib.sha256(Path('p834.py').read_bytes()).hexdigest();assert all(np.array_equal(z[t],b[t])for t in ('src','ids','y','proof'));a=z['detail'];assert np.array_equal(a[:,:2],b['detail'][:,:2]) and z['checks'].max()<1e-5
 y=z['y'].repeat(2);n=int(y.max()+1);assert np.array_equal(y,np.arange(n).repeat(40));ix=np.random.default_rng(42).integers(n,size=(10000,n));v,allw,c,rc,no,rn,pos,rp=a[:,:8].T*100;cnt,h,j,l=a[:,8:].T
 def report(tag,x):
  m=x.reshape(n,40).mean(1);q=[k+1,tag,x.mean(),*np.percentile(m[ix].mean(1),[2.5,97.5]),int((m>0).sum())];r.append(q);print(*q[:2],np.round(q[2:],4))
 for name,x in dict(ceiling=allw-v,context=c-v,other=rc-v,no_context=no-v,rank=pos-v,C_minus_no=c-no,C_minus_rank=c-pos,complement_gain=allw-c,C_Shapley=(c-v+allw-rc)/2,n=cnt,hit_context=h,hit_no=j,hit_rank=l,more_hits=h-j).items():report(name,x)
with open('utility834.csv','w',newline='')as f:csv.writer(f).writerows(r)
