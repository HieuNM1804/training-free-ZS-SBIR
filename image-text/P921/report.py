from pathlib import Path
import numpy as np,hashlib
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for i in (0,1):
 a=np.load(f'p921{i}.npz');y=a['y'];C=len(set(y));assert (np.bincount(y)==40).all() and sha('p921.py')==str(a['code']) and sha(f'../P913/p915{i}.npz')==str(a['src']);sel=np.random.default_rng(42).integers(C,size=(10000,C))
 print('split',i+1,' j N AP strict ties empty conflict CI implicated pairs')
 def ci(v):return np.r_[v.mean(),np.percentile(v[sel].mean(1),[2.5,97.5])].round(5)
 v={}
 for (j,n),d,m in zip(a['config'],a['D'],a['M']):
  assert np.allclose(d.sum(1),1) and np.allclose(m[1],m[1].T) and np.allclose(m[0].sum(1),np.bincount(y,d[:,1]))
  v[j,n]=m[1].sum(1)*50/40
  print(j,n,(d.mean(0)*100).round(6),ci(v[j,n]),round(100*m[2].sum()/len(y),4),int(m[3].sum()/2))
 for n in np.unique(a['config'][:,1]):
  for j in (0,2):print(n,'P376 minus',j,ci(v[3,n]-v[j,n]))
