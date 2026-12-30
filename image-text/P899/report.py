import hashlib,csv,numpy as np
from pathlib import Path
sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
rows=[['ext','list','group','measure','mean','lo','hi','n_positive']]
for k in range(2):
 a=np.load(f'p899{k}.npz');b=np.load(f'p900{k}.npz');r=np.load(f'../P896/p897{k}.npz');lab=a['lab'];n=len(np.unique(lab));classes=np.arange(n);mask=classes[:,None]==lab;assert (np.bincount(a['y'])==40).all() and n==25-4*k
 assert str(a['code'])==sha('p899.py') and str(b['code'])==sha('p900.py') and str(b['source'])==sha(f'p899{k}.npz') and str(a['src'])==sha(f'../P896/p897{k}.npz');assert np.array_equal(a['ap'],r['ap'][8]);assert np.isfinite(a['h']).all()
 idx=np.random.default_rng(42).integers(n,size=(10000,n))
 def add(group,kind,x):
  assert np.isfinite(x).all() and len(x)==n
  row=[k+1,m,group,kind,x.mean(),*np.percentile(x[idx].mean(1),[2.5,97.5]),sum(x>0)];rows.append(row)
  if not m:print(*row[::1][:4],*np.round(row[4:7],5))
 for m,F in enumerate(b['counts']/40.):
  A=F*(~mask);assert np.allclose(A@A.transpose(0,2,1),r['cross'][8,1-m,[0,3,5]])
  for name,h in zip(['selfdot','selfcos','lognorm'],a['h'].T):
   def groupdiff(z):
    return np.array([x[v>np.median(v)].mean()-x[v<=np.median(v)].mean() for x,v in [(z[g],h[g])for g in mask]])
   for name2,X in [('DD',A[2].sum(0)/(n-1)),('reduction',(A[0]-A[1]).sum(0)/(n-1)),('correct',(F[1]*mask).sum(0))]:
    if m and name2=='correct':continue
    add(name,name2,100*groupdiff(X))
  for h,name in [(2,'DD_other'),(0,'N50_other')]:
   V=[]
   for c in classes:
    test=classes%2!=c%2;z=A[h,test].sum(0)/(~mask[test]).sum(0);z-=np.array([z[g].mean() for g in mask])[lab];V.append(z)
   for key,x in [('DD',A[2]),('reduction',A[0]-A[1]),('correct',F[1]*mask)]:
    if m and key=='correct':continue
    add(name,key,(x*np.stack(V)).sum(1))
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
