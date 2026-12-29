from pathlib import Path
import csv,hashlib,numpy as np
out=[['split','group','weight','meanDelta','lo','hi','contribution','clo','chi','oracleMAP']]
for k in range(2):
 f=np.load(f'p789{k}.npz');z=np.load(f'../P767/p767{k}.npz');assert f['code']==hashlib.sha256(Path('p789.py').read_bytes()).hexdigest();assert all(np.array_equal(f[s],z[s]) for s in ['ids','src','y','proof']);assert np.array_equal(f['ap'][:,:2],z['ap'][:,:2]);assert len(np.unique(f['src']))==len(f['src']) and len(np.unique(f['ids']))==2*len(f['src'])
 a,b=f['ap'][:,1:3].astype(float).T*100;d=b-a;i,j=((f['p'][:,1:3]>0)&(f['ap'][:,1:3]<.5)).T.astype(float);y=f['y'].repeat(2);n=len(np.unique(y));assert np.array_equal(y,np.arange(n).repeat(40));idx=np.random.default_rng(42).integers(n,size=(10000,n));both=(i+j)*.5;side=(i-j)*.5;assert np.allclose(d*i,d*both+d*side)
 for name,w in [('P376',i),('max',j),('symmetric',both),('side',side),('sibling',i.reshape(-1,2)[:,::-1].ravel()),('oracle',(d>0).astype(float)),('all',np.ones_like(d))]:
  num=(w*d).reshape(n,40).sum(1);den=w.reshape(n,40).sum(1);v=num[idx].sum(1);u=den[idx].sum(1);ci=lambda x:np.percentile(x,[2.5,97.5]);r=[k+1,name,w.sum()];r+=([num.sum()/den.sum(),*ci(v[u>0]/u[u>0])]if name!='side' else [None]*3);r+=[num.sum()/len(d),*ci(v/len(d)),np.maximum(a,b).mean() if name=='oracle' else None];out.append(r);print(k+1,name,[round(float(x),4) if x is not None else '-' for x in r[2:]])
with open('results790.csv','w',newline='')as fp:csv.writer(fp).writerows(out)
