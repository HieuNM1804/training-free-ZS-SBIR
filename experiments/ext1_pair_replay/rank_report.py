"""Recompute the rank-concentration diagnostic using only saved class totals."""
import hashlib, json
from pathlib import Path
import numpy as np

src=Path(__file__).resolve()
d=src.parents[2]/'docs/results/ext1-pair-replay'
p=np.load(d/'rank-diagnostic.npz')
assert str(p['code'])==hashlib.sha256(src.with_name('rank_diagnostic.py').read_bytes()).hexdigest()
meta=json.loads((d.parent/'ext1-visual-error-audit/results/zero.json').read_bytes())
assert meta['seen']==0 and meta['split']=='sketchy_1'
assert all(str(p[k])==meta['tensors'][name] for k,name in [('q','sketch'),('g','photo')])
assert max(p['err'])<1e-5
x=p['table']
assert x.shape==(25,5,7) and np.isfinite(x).all()
with np.load(d.parent/'ext1-visual-error-audit/results/zero.npz') as a:
    loss=np.bincount(a['class_id'],weights=1-a['ap_p'][:,0].astype(float))
np.testing.assert_allclose(x[:,:,0].sum(1),loss,rtol=1e-6,atol=1e-5)
rng=np.random.default_rng(42)
b=rng.multinomial(25,np.ones(25)/25,5000)
def out(key,n,z):
    lo,hi=np.quantile((b@n)/(b@z),[.025,.975]);v=n.sum()/z.sum()
    print(f'{key:18s} {v:.6f} [{lo:.6f}, {hi:.6f}] {int((n>0).sum())}/25')
print('Reconstruction',p['err'],'mAP',100*(1-x[:,:,0].sum()/14179))
for i,name in enumerate('ABCD'):
    w,cp,cn,wm,nv,mv,gt=x[:,i].T
    assert min(w)>0 and min(wm)>0 and np.all(wm<=w+1e-10)
    print(name,'loss',100*w.sum()/14179)
    out('n minus p',cn-cp,w)
    out('n greater p',gt,w)
    out('m coverage',wm,w)
    out('n minus m',nv-mv,wm)
