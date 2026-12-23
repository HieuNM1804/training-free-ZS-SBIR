"""Average over replacement order within D and then over inclusion of M."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'refine_side-plan.md')=='d9e40cfecad1125aa7657f317b2653c1798d02b356a3a0278401518b1d354bf5'
f=np.load(d/'refine_side.npz');r=np.load(d/'native_support.npz');a=np.load(d/'refine_scale.npz')
assert f['rm']==sha(p.with_name('refine_measure.py')) and f['nt']==sha(p.with_name('native_ties.py'))
assert f['code']==sha(p.with_name('refine_side.py')) and f['ref']==sha(d/'native_support.npz')
g=r['g'];s=r['s'];y=g[s]
x=f['x'];h=f['d'];before=a['x']
assert x.shape==(14179,2,4) and h.shape==(14179,2)
assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1.0000001
assert np.isfinite(h).all()
err=abs(x[:,:,[0,3]].transpose(0,2,1).reshape(len(y),4)-before)
assert err.max()<1e-9
np.testing.assert_allclose(h.sum(1),0,atol=1e-10)
print(f['gpu'],f['code'],sha(d/'refine_side.npz'),'max endpoint error',err.max())
print('mAP without and with M by neither/P/N/both',np.round(100*x.mean(0),6))
P=(x[:,:,1]-x[:,:,0]+x[:,:,3]-x[:,:,2]).mean(1)/2
N=(x[:,:,2]-x[:,:,0]+x[:,:,3]-x[:,:,1]).mean(1)/2
D=(before[:,2]-before[:,0]+before[:,3]-before[:,1])/2
np.testing.assert_allclose(P+N,D,atol=1.e-10,rtol=0)
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(n,z,keep):
    t=np.bincount(y[keep],z[keep],minlength=25);w=np.bincount(y[keep],minlength=25)
    den=boot@w;sel=den>0
    lo,hi=np.quantile((boot[sel]@t)/den[sel],[.025,.975])
    print('%s %+.6f [%.6f, %.6f] %d/%d'%(n,t.sum()/w.sum(),lo,hi,sum(t>0),sum(w>0)))
mq=np.bincount(601*y+r['Wqt'],minlength=25*601).reshape(25,601)
mg=np.bincount(601*g+r['Wgt'],minlength=25*601).reshape(25,601)
ok=(mq.argmax(1)==mg.argmax(1))[y]
for keep in (y>=0,ok,~ok):
    print('queries',keep.sum())
    for n,v in [('D',D),('P',P),('N',N),('P-N',P-N)]:
        stat(n,100*v,keep)
    stat('hard - easy log factor',h[:,1]-h[:,0],keep)
print('class D P N and log factor gap for positives')
for j,name in enumerate(np.load(d/'radial_loss.npz')['names']):
    sub=y==j
    print(name,*np.round([100*D[sub].mean(),100*P[sub].mean(),100*N[sub].mean(),(h[sub,1]-h[sub,0]).mean()],4))
