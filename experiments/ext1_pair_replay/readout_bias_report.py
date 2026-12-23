from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'readout_bias-plan.md')=='7b573d5b303e3559e5d62160f8ac2ee221928ef96876e3eb61ec2ad82dc34b04'
r=np.load(d/'readout_bias.npz');x=r['x'];u=np.load(d/'blank_path.npz')['x'][1]
assert r['code']==sha(here.with_name('readout_bias.py')) and r['err']<1e-7
assert r['cache']==np.load(d/'refshift.npz')['cache']
assert x.shape==(2,5,2,14179) and np.isfinite(x).all() and (x>=0).all()
assert np.all(np.diff(x[:,[0,2,3,4]],axis=1)<=1e-10) and np.max(abs(x[0,0,1]-u[:,0]))<1e-7
print(sha(d/'readout_bias.npz'),r['gpu'],r['err'])
y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id']
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,a,b):
    z=(w@np.bincount(y,weights=a))/(w@np.bincount(y,weights=b))
    print(k,'%.6f [%.6f, %.6f]'%(a.sum()/b.sum(),*np.quantile(z,[.025,.975])))
for name,v in zip(('H','I'),x):
    for i,t in enumerate(('S','U')):
        print(name,t)
        for j,k in enumerate(['restore','sum','dropped','full'],1):show(k,v[j,i],v[0,i])
show('full-flat',x[0,4,1]-u[:,1],x[0,0,1])
