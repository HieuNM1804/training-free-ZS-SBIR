from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'radial_recurrence-plan.md')=='9fb60c97614079e3cf1d580748ee3b9379108079dd8a9a5c9f2fd21451f97b42'
assert sha(d/'radial_crossing.npz')=='0619c36345f43dd73cd7fbc6a710ff58d413278191c4d03df5fdcfe44c8c0bf9'
r=np.load(d/'radial_crossing.npz');x=r['x'];g=r['g'];n=np.bincount(r['y']);c=np.arange(25)
f=x[:,:,2:]/n[:,None,None];cost=x[:,:,0]-x[:,:,1];err=x[:,:,2]-x[:,:,3]
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);den=boot@n
for name in ['both','F']:
    w=np.zeros_like(cost);dist=np.zeros(3)
    for a in c:
        for b in c[c!=a]:
            ids=np.where(g==b)[0];ref=c[(c!=a)&(c!=b)];out=f[ref][:,ids].mean(0)
            freq=out.mean(1) if name=='both' else out[:,0];change=out[:,0]-out[:,1]
            ix=np.argsort(freq,kind='stable');m=len(ix);modes=2 if m%2 else 1
            # Expected absolute difference for a uniform random distinct partner.
            pre=2*np.dot(2*np.arange(m)+1-m,freq[ix])/(m*(m-1))
            for k in range(modes):
                i,j=ix[k:k+2*(m//2)].reshape(-1,2).T
                s=np.sign(change[i]-change[j])/modes;w[a,ids[i]]+=s;w[a,ids[j]]-=s
                dist+=np.array([len(i),pre*len(i),abs(freq[i]-freq[j]).sum()])/modes
    assert abs(w.sum(1)).max()<1e-7 and abs(w).max()<=1
    print(name,'before after',dist[1:]/dist[0]);neg=len(g)-np.bincount(g)
    for key,z in [('ap high',cost*(1+w)/2),('ap low',cost*(1-w)/2),('ap diff',w*cost),('rate diff',2*w*err/neg[:,None])]:
        t=z.sum(1);lo,hi=np.quantile(100*(boot@t)/den,[.025,.975]);print(key,'%.6f [%.6f,%.6f] %d/25'%(100*t.sum()/n.sum(),lo,hi,sum(t>0)))
