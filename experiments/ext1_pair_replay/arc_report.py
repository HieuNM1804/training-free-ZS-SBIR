from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'arc.npz';r=np.load(f);assert sha(f)=='ee3afe01eb4fa8cca371adf46fdf309a9ed144b7766a267057fd935bcf18e0f3'
assert r['code']==sha(here.with_name('arc.py')) and r['ref']==sha(d/'assignment.npz')
assert np.array_equal(r['cache'],np.load(d/'assignment.npz')['cache']) and r['err']<1e-5
x=r['x'];ref=np.load(d/'assignment.npz')['x']
check=np.stack([x[:i,:j].sum((0,1)) for i,j in [(1,1),(1,3),(3,1),(3,3)]])
err=np.max(abs(check-ref[:,:,1]));print('max error <1e-8',bool(err<1e-8));assert err<1e-8
assert np.allclose(x[2,2],x[3,3])
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for same in (True,False):
    print('within' if same else 'across')
    if same:v=x.diagonal(axis1=2,axis2=3)@W.T/(25*9900)
    else:
        g=W[:,:,None]*W[:,None,:]*(1-np.eye(25));v=np.einsum('abij,kij->abk',x,g,optimize=True)/(10000*g.sum((1,2)))
    r=v[0,1]+v[1,0];t=v[0,2]+v[2,0];tt=v[2,2];h=v[1:3,1:3].sum((0,1))
    for name,a in [('base',v[0,0]),('mr+rm',r),('mt+tm',t),('t-r',t-r),('tt',tt),('interaction',h),('2tt-h',2*tt-h),('rotate t',v[3,0]+v[0,3]),('net',r+t+h)]:
        print(name,np.round([a[0],*np.quantile(a[1:],[.025,.975])],7))
