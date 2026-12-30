import csv, hashlib
from pathlib import Path
import numpy as np
out=[]
for k in (0,1):
 def load(j):
  f=Path(f'../P{j}/terms{k}.npz');print(f,hashlib.sha256(f.read_bytes()).hexdigest());return np.load(f)
 a,b=load(539),load(540)
 for name in ('idx','y','psha','qsha','choice'): np.testing.assert_array_equal(a[name],b[name])
 y=b['y'];C=y.max()+1;n=len(y);s=-a['ratios'][:,0].astype(float)
 np.testing.assert_allclose(a['scores'][:,k],b['v'][:,2,0],atol=.0001,rtol=0)
 v=b['v'][:,:2,0].astype(float)*100;g=(v[:,:,1:]-v[:,:,:1]).min(1)
 W=np.random.default_rng(42).multinomial(C,np.ones(C)/C,10000)
 assert np.isfinite(g).all() and (np.bincount(y)==40).all()
 sign=(1+np.sign(s[:,None]-s[None,:]))/2
 base=v[:,:,0];delta=abs(base[:,None,:]-base[None,:,:]).max(2)
 for threshold in [5,0]:
  for tag,score in [('any',g.max(1)),('P538',g[np.arange(n),a['choice'][:,0]]),('identity',np.where(b['proposals']==b['w'][:,None],-np.inf,g).max(1))]:
   good=score>threshold
   for cal in (100,5,1):
    ok=good[:,None]&~good[None,:]&(y[:,None]==y[None,:])&(delta<=cal)
    hit=np.bincount(y,weights=(ok*sign).sum(1));tot=np.bincount(y,weights=ok.sum(1));H=W@hit;N=W@tot
    lo,hi=np.quantile(100*H[N>0]/N[N>0],[.025,.975])
    r=[k+1,threshold,tag,cal,good.sum(),ok.sum(),(tot>0).sum(),100*hit.sum()/tot.sum(),lo,hi];out.append(r);print(*r[:7],np.round(r[7:],2))
with open('summary.csv','w',newline='') as h:
 w=csv.writer(h);w.writerow('split threshold event caliper cases pairs classes AUC low high'.split());w.writerows(out)
