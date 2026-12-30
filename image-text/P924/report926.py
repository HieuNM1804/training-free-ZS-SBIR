import numpy as np,csv,hashlib,json
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['split','list','measure','avg','L95','H95','LOO_min','LOO_max']]
for i in (0,1):
 f=f'../P899/p899{i}.npz';z=np.load(f);u=np.load(f'../P899/p900{i}.npz');assert str(u['source'])==sha(f) and sha('../P899/p900.py')==str(u['code']);lab=z['lab'];C=len(set(lab));rng=np.random.default_rng(42);ix=np.random.default_rng(42).integers(C,size=(10000,C))
 for mode,data in enumerate(u['counts']):
  if mode:continue
  A,B=data[:2].astype(float)/40;assert np.allclose(A.sum(1),200);wrong=np.arange(C)[:,None]!=lab;D=A-B;R=np.zeros_like(D);perm=np.arange(len(lab))
  for c in range(C):
   j=np.where(lab==c)[0];perm[j]=rng.permutation(j);x=(A+B)[:,j];R[:,j]=D[:,j]-x*D[:,j].sum(1,keepdims=True)/np.maximum(1.e-20,x.sum(1,keepdims=True));assert abs(R[:,j].sum(1)).max()<1e-8
  R*=wrong;w=np.zeros_like(R)
  labels=[];V=[];rng=np.random.default_rng(42)
  for _ in range(100):
   par=rng.permutation(C)%2
   for b in [0,1]:
    opp=par!=b;x=R[opp].sum(0);g=np.zeros_like(x)
    for c in range(C):
     j=lab==c;y=x[j];m=np.median(y);h=np.sign(y-m)
     if (y==m).any():h[y==m]=-h.sum()/(y==m).sum()
     assert abs(h.sum())<1e-8;g[j]=h
    w[~opp]=g
   T=D*(~wrong);pos=(1+w)/2;qh=((A+B)*(~wrong)*pos).sum(1)/((A+B)*(~wrong)).sum(1)
   v={'resid':R*w,'true':T*w,'high_hit_loss':T*pos,'low_hit_loss':T*(1-pos),'true_adjusted':T*2*(pos-qh[:,None]),'high_wrong_loss':D*wrong*pos,'low_wrong_loss':D*wrong*(1-pos)}
   labels=list(v);V.append([a.sum(1)for a in v.values()])
  for name,q in zip(labels,np.stack(V).transpose(1,0,2)):
   x=q.mean(0);j=q.mean(1);r=[i+1,int((j>0).sum()),name,x.mean(),*np.percentile(x[ix].mean(1),[2.5,97.5]),j.min(),j.max()];rows.append(r);print(*r[:3],np.round(r[3:],3))
rows[0][1]='positive_splits';rows[0][-2:]=['split_min','split_max']
with open('sensitivity926.csv','w',newline='')as f:csv.writer(f).writerows(rows)
