"""Replay paired MLP margin statistics from the frozen axis array."""
from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
assert hashlib.sha256((p/'axis.npz').read_bytes()).hexdigest()=='cffb1802a998be12795916280ce1d6ac286605a4c5b701d13787eb3b974b3024'
x=np.load(p/'axis.npz')['values'][...,0];i,j,s,y=np.load(p/'reciprocal.npz')['pairs'].T
z=np.load(p.parent/'ext1-visual-error-audit/results/zero.npz');w=1/z['peer_count'][i];u=x[i];v=x[j]
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def avg(a):return (W@np.bincount(y,weights=w*a.mean((1,2))))/(W@np.bincount(y,weights=w))
def show(t):return np.r_[t[0],np.quantile(t[1:],[.025,.975])].round(5)
for k,check in [(20,[.09652,.04251,.02290,-.00614,.04962]),(22,[.07659,.03140,-.00381,-.02941,.02076])]:
    l=u[...,k-1]-v[...,k-1];h=u[...,k]-v[...,k];delta=(u[...,k]+v[...,k]-u[...,k-1]-v[...,k-1])/2
    weak=avg(delta-.5*(h-l)*np.sign(l[:,::-1,::-1]));change=avg(abs(h)-abs(l))
    ratio=avg(abs(h))/avg(.5*(abs(u[...,k])+abs(v[...,k])))-avg(abs(l))/avg(.5*(abs(u[...,k-1])+abs(v[...,k-1])))
    print(k,'weak',show(weak),'absolute',show(change),'relative',show(ratio))
    assert np.allclose(np.r_[weak[0],change[0],show(ratio)],check,atol=5e-6)
