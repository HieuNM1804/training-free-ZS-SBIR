from pathlib import Path as P
import csv,numpy as np,hashlib
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[];lines=[]
for k,C in enumerate((25,21)):
 a=np.load(f'p1018b{k}.npz');f=f'../P930/p931b{k}.npz';b=np.load(f);y=a['y'];n=np.bincount(y);o=a['out'].astype(float);R=a['records']
 assert len(n)==C and all(n==40) and sha('p1018b.py')==str(a['code']) and sha(f)==str(a['ref']) and all(np.array_equal(a[i],b[i])for i in ('y','idx')) and np.max(abs(o[:,k,:2,0]-b['ap'][:,[3,5]]))<1e-5
 assert (R>=0).all() and (R[...,1:]<=R[...,:1]+1e-8).all() and np.isfinite(R).all()
 sel=np.random.default_rng(42).integers(C,size=(10000,C));print(k,'sec',a['elapsed'],'max error',max(a['err']),'APs',o[:,k,:,0].mean(0)*100)
 for band,I in [('all',[0,1]),('1.05-2',[0]),('>2',[1])]:
  x=R[:,I];D=x[...,0];d=x/D[...,None].clip(min=1e-16);w=2*D.prod(2)/D.sum(2).clip(min=1e-16)
  def emit(name,v,W=w):
   z=np.bincount(y,100*(v*W).sum(1));u=np.bincount(y,W.sum(1));boot=z[sel].sum(1)/u[sel].sum(1);lo,hi=np.percentile(boot,[2.5,97.5]);rows.append([k+1,band,name,z.sum()/u.sum(),lo,hi,int((W.sum(1)>0).sum()),int((z>0).sum())]);return rows[-1][3:6]
  diff=lambda z:z[:,:,1]-z[:,:,0]
  A=d[...,3];B=d[...,6];null=d[...,1]*d[...,2];ones=np.ones((len(y),1))
  for name,v in [('wrong',A[:,:,1]),('correct',A[:,:,0]),('d',diff(A)),('random',diff(B)),('vs_random',diff(A-B)),('independent',diff(null)),('vs_null',diff(A-null))]:emit(name,v)
  for name,v in [('coverage',x[:,:,1,3]),('loss',x[:,:,1,0]),('random_coverage',x[:,:,1,6])]:emit(name,v,ones)
  if band=='all':print(*[(r[2],*np.round(r[3:6],3)) for r in rows[-10:]],sep='\n')
with P('effects1018.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow('split band metric value lower upper queries classes_positive'.split());w.writerows(rows)
