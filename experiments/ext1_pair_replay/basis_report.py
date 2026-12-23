"""Paired, class-clustered contrasts under common changes of coordinates."""
from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'basis-plan.md')=='7185f14c57940fba7b23e90fed55e111d29b89735a0a7f7c61c66a48206782ab'
assert sha(d/'basis.npz')=='ff73d8d089149f93ae7ab4ef600a75f1e82d3bd8aa1b706f608d9117255b4400'
r=np.load(d/'basis.npz');x=r['x'].astype(float)
assert r['code']==sha(here.with_name('basis.py')) and r['bl']==sha(here.with_name('ref_bilinear.py'))
assert r['ref']==sha(d/'source_excess.npz') and r['cache']==np.load(d/'source_excess.npz')['cache']
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id']
assert x.shape==(3,14179,3,2) and (x[:, :,0]==x[0,:,0]).all() and r['err'].max()<1e-5
err=abs(x[0,:,1:]-np.load(d/'root_rank.npz')['x'][:,[2,0],:]).max()
print('max error',err,'pre-root',r['err']);assert err<1e-6
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(key,v):
    t=100*(W@np.bincount(y,weights=v))/(W@np.bincount(y));print(key,'%.5f [%.5f, %.5f]'%(t[0],*np.quantile(t[1:],[.025,.975])))
show('squared minus cosine',x[0,:,0,0]-z['ap_p'][:,0]);print('AP and P100',np.round(x.mean(1)*100,6))
for j,name in enumerate(['native','H','QR']):
    print(name)
    for i,k,label in [(0,1,'g-b'),(1,2,'A-g'),(0,2,'A-b')]:
        v=x[:,:,k,0]-x[:,:,i,0];show(label,v[j])
        if j:
            show('native minus rotated',v[0]-v[j]);show('sign flips %',v[0]*v[j]<0)
            show('native minus rotated endpoint',x[0,:,k,0]-x[j,:,k,0])
