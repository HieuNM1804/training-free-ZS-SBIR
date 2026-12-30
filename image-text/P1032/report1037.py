from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate((25,21)):
 b=np.load(f'p1037{k}.npz');assert str(b['code'])==sha('p1037.py') and str(b['ref'])==sha(f'p1034{k}.npz');y=b['y'];W=b['W'];q=b['counts'];n=np.bincount(y,q[:,2]);rng=np.random.default_rng(42);I=rng.integers(C,size=(10000,C));B=np.array([np.bincount(i,minlength=C) for i in I]);B=np.vstack([np.ones(C),B]);den=B@n
 h,j,w=np.array([((B@mat)*B).sum(1)for mat in W]);ok=(den>0)&(w>0);assert ok[0];print(k+1,'queries',sum(q[:,2]>0),'matched vs possible',q.sum(0),'valid',ok.sum()-1,'time',b['elapsed']);assert np.allclose(W,W.transpose(0,2,1))
 for tag,z,d in [('entry',h,den),('exit',j,den),('null',w,den),('difference',h-j,den),('entry_ratio',h,w),('exit_ratio',j,w)]:
  v=z[ok]/d[ok];r=[k+1,tag,v[0],*np.percentile(v[1:],[2.5,97.5]),sum(q[:,2]>0),n.sum()];print(tag,np.round(r[2:5],5));rows.append(r)
with open('effects1037.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split tag mean lo hi nq nmatched'.split());w.writerows(rows)
