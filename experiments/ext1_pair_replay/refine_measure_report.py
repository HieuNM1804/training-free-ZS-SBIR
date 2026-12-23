"""Reference measure experiment. Evaluator scores, not idealized tie limits, decide."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p=Path(__file__).resolve()
d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'refine_measure-plan.md')=='f12fc0301405431df955a1aa260f043f80787c49f69aa858b68d7ee71d9feefe'
r=np.load(d/'native_support.npz')
b=np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz')
g=r['g'];s=r['s'];y=g[s]
np.testing.assert_array_equal(y,b['class_id'])
assert len(y)==14179 and len(g)==17100 and np.unique(y).size==25
def check(name,ctrl):
    f=d/(name+'.npz');u=np.load(f)
    assert u['code']==sha(p.with_name('refine_measure.py')) and bool(u['control'])==ctrl
    assert u['nt']==sha(p.with_name('native_ties.py')) and u['ref']==sha(d/'native_support.npz')
    assert u['ev']==r['ev']
    x=u['x']
    assert x.shape==(14179,4) and np.isfinite(x).all() and x.min()>=0 and x.max()<=1.0000004
    assert (x[:,0]+4e-7>=x[:,2]).all() and (x[:,0]-4e-7<=x[:,3]).all()
    print(name,u['gpu'],sha(f),'source',u['code'])
    print('AP P@100 tie_low tie_high',np.round(100*x.mean(0),6))
    return x
x=check('refine_measure',False);ctrl=check('refine_control',True)
q=x[:,0];base=b['product'][:,0];w=r['W'][:,0];union=np.load(d/'support_split.npz')['union'][:,0]
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(key,z,m=y>=0):
    t=np.bincount(y[m],z[m],minlength=25);n=np.bincount(y[m],minlength=25)
    num=boot@t;den=boot@n;sel=den>0
    a=100*t.sum()/n.sum();lo,hi=np.quantile(100*num[sel]/den[sel],[.025,.975])
    print(key,'%.5f [%.5f, %.5f] %d/%d'%(a,lo,hi,sum(t>0),sum(n>0)))
    return a,lo
stat('vs B1',q-r['B'][:,0]);stat('vs W0',q-w)
a,l=stat('vs product',q-base)
_,c=stat('vs posterior',q-ctrl[:,0])
_,u=stat('vs union',q-union)
stat('vs N',q-r['N'][:,0])
stat('vs D',q-np.load(d/'role_prior.npz')['D'][:,0])
stat('vs article',q-np.load(d/'slot_support.npz')['x'][:,0])
stat('vs product low ties',x[:,2]-base)
stat('vs product high ties',x[:,3]-base)
stat('worst difference vs posterior',x[:,2]-ctrl[:,3])
print('passed initial screen',bool(a>=1.5 and min(l,c,u)>0 and 100*q.mean()>=75))
sk=np.bincount(601*y+r['Wqt'],minlength=601*25).reshape(25,601)
ph=np.bincount(601*g+r['Wgt'],minlength=601*25).reshape(25,601)
m=(sk.argmax(1)==ph.argmax(1))[y];assert m.sum()==9681
for mask in (m,~m):
    print('matched',bool(m[mask][0]),mask.sum(),round(100*q[mask].mean(),5))
    for k,v in [('W0',w),('product',base),('posterior',ctrl[:,0]),('union',union)]:
        stat('vs '+k,q-v,mask)
# A probability mass is split only in this mathematical example. No benchmark images involved.
def kernel(mu,L):
    a=L*mu
    post=a/a.sum(1,keepdims=True)
    return (post/mu)@post.T,post@post.T
mu=np.array([.25,.25,.5]);L=np.exp(np.random.default_rng(42).normal(size=(8,3)))
K,P=kernel(mu,L)
L2=L[:,[0,1,1,1,2]]
K2,P2=kernel(np.r_[mu[0],mu[1]*np.array([.2,.3,.5]),mu[2]],L2)
K3,_=kernel(np.r_[np.full(4,.125),.5],L2)
np.testing.assert_allclose(K,K2,atol=1e-13,rtol=0)
assert abs(P-P2).max()>.01 and abs(K-K3).max()>.01
print('toy max delta invariant / posterior / recounted prior',np.round([abs(K-K2).max(),abs(P-P2).max(),abs(K-K3).max()],9))
