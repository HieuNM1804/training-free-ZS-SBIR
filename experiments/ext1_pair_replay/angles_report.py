"""Class bootstraps of angular dispersion, no reference to AP."""
from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
assert hashlib.sha256((d/'angles.npz').read_bytes()).hexdigest()=='bd680c9a3f54a2ca1a090852f74163cc6d65138d6b6272137f535226e18f8af7'
v=np.load(d/'angles.npz');base=np.load(d/'axis.npz');data=v['x']
assert v['code']==hashlib.sha256(here.with_name('angles.py').read_bytes()).hexdigest() and all(v[k]==base[k] for k in ['sketch','photo'])
assert np.isfinite(data).all() and data.shape==(5,25,9) and abs(data[:,:,-1]).max()<1e-6
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');n=np.bincount(z['class_id'][z['peer_count']>0]);assert n.sum()==14178
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);W=np.vstack([np.ones(25),B])*n
u=np.einsum('bc,lck->lbk',W,data)/W.sum(1)[None,:,None]
print('18..22 | same source, same class, different class, photo source, positive, negative, total, class')
print(np.round(u[:,0,:8],6))
def ci(name,x):
    for k,change in enumerate(np.diff(x,axis=0),19):
        print(k,name,*(f'{v:.7f}' for v in [change[0],*np.quantile(change[1:],[.025,.975])]))
ci('same source',u[:,:,0]);ci('source distance / interclass',u[:,:,0]/u[:,:,2]);ci('class fraction',u[:,:,7]/u[:,:,6]);ci('class margin',(u[:,:,5]-u[:,:,4])/2);ci('source margin',(u[:,:,4]-u[:,:,3])/2)
