import numpy as np,csv,hashlib
from pathlib import Path
R=[['split','mode','n_changes','entered','exited','same_net','lo','hi','diff_net','lo','hi','residual','lo','hi']]
for k in (0,1):
 z=np.load(f'p813{k}.npz');y=z['y'];n=int(y.max())+1;assert np.array_equal(y,np.arange(n).repeat(20));idx=np.random.default_rng(42).integers(n,size=(10000,n));A=z['checks'][:,:-2].astype(int).reshape(n,40,7,32);b=A[:,:,1];ref=b[:,np.arange(40)^1];m=np.array([np.bincount(a.ravel(),minlength=32875)for a in b]);
 for j,name in [(2,'robust'),(3,'shuffle'),(5,'reverse')]:
  v=A[:,:,j];sub=lambda x,g:(x[:,:,:,None]==g[:,:,None,:]).any(-1);new=~sub(v,b);out=~sub(b,v);assert np.array_equal(new.sum(-1),out.sum(-1));cnt=new.sum((1,2))
  def hits(x,sel):
   own=sub(x,ref);e=(m[np.arange(n)[:,None,None],x]-own.astype(int)-sub(x,b).astype(int))/38;assert e.min()>=0 and e.max()<=1;return np.stack([(sel*own).sum((1,2)),(sel*e).sum((1,2))])
  hi=hits(v,new);lo=hits(b,out);o,p=hi-lo
  def est(a):return [a.sum()*100/cnt.sum(),*np.percentile(100*a[idx].sum(1)/cnt[idx].sum(1),[2.5,97.5])]
  r=[k+1,name,cnt.sum(),100*hi[0].sum()/cnt.sum(),100*lo[0].sum()/cnt.sum(),*est(o),*est(p),*est(o-p)];R.append(r);print(k+1,name,np.round(r[2:],3))
with open('transfer814.csv','w',newline='')as f:csv.writer(f).writerows(R)
