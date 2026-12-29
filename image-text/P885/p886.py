from pathlib import Path
import hashlib,sys,numpy as np
k=int(sys.argv[1]);f=Path('p885.npz');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert sha(f)==['3a10679c376312369d2e1e4c2ea72d3e4a1c0dde35209ea601dd37872d412f25','413f3f3e05782411cc72732b3aa18033bcec8388d1f3792441351b77d2763da8'][k]
a=np.load(f);ids=a['ids'];Y=ids//16;ap=a['ap'];r=a['rank'];assert np.array_equal(Y,np.sort(Y)) and np.all(np.sort(r)==np.arange(1328));results=[];trans=[]
for c in np.unique(Y):
 sel=Y==c;n=sum(sel);ok=np.arange(1328)//16==c;R=r[sel].astype('i4');p=R[...,ok]+1;b=R[...,~ok]+1
 def common(v):return (v.sum(1)*(v.sum(1)-1)).sum(-1)/6
 count=(b<=200).sum(-1);null=(count.sum(1)**2-(count**2).sum(1))/(6*1312)
 err=b[...,None,:]<p[...,None];m=err.sum(1);l=(err/p[...,None]).sum(1)/48;w=(m-1)/2;other=(m.sum(0)-m)/(3*(n-1));total=lambda x:x.sum((-2,-1));loss=total(l)
 assert abs(1-loss-ap[sel].mean(1)).max()<2e-6
 results.append(np.stack([common(p<=200),common(b<=200),null,loss,total(l*w),total(l*other),total(m)/48,total(m*w)/48,total(l*(m==3)),total(l*(m==1))],2))
 tr=[]
 for j in [0,1]:
  g=m[:,j]*4+m[:,j+1];d=l[:,j]-l[:,j+1];tr.append(np.stack([np.bincount(q.ravel(),weights=x.ravel(),minlength=16)for q,x in zip(g,d)]))
 trans.append(np.stack(tr,1))
np.savez_compressed('p886.npz',ids=ids,ap=ap,vals=np.concatenate(results),trans=np.concatenate(trans),code=sha(__file__),source=sha(f),kd=a['checks']);print('done')
