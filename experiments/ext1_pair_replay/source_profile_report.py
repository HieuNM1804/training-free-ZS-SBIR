from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'source_profile-plan.md')=='f9b001447d4a782141d8faa4e6624722bb056630b9567e938e6ca7dc7e25bbcb'
r=np.load(d/'source_order.npz');f=np.load(d/'source_profile.npz');s=r['s'];g=r['g'];y=g[s];x=r['x']
assert r['base']==f['base'] and f['code']==sha(p.with_name('source_profile.py'))
for k in ('sketch','photo','g','s'):np.testing.assert_array_equal(f[k],r[k])
q=f['x'];k=np.rint(99*(1-x[:,1])).astype(int)
assert np.all(np.diff(q,axis=1)<1.e-10)
np.testing.assert_allclose(q.mean(1),x[:,11],atol=1e-11)
np.testing.assert_allclose(q[np.arange(len(q)),k],x[:,8],atol=1e-11)
pred=np.load(d/'redraw_peak.npz')['x'].argmax(2)==y[:,None];bad=~pred.any(1);good=pred[:,-1]
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
i,j=np.load(d/'paired_depth.npz')['pairs'].T
s1=np.r_[i,j];s2=np.r_[j,i];ok=good[s1]&bad[s2];u=s1[ok];v=s2[ok];assert len(u)==5903
b=np.load(d/'paired_rivals.npz')['ap'][:,0];print(f['code'],f['gpu'])
for a,h,sg in [(u,v,np.ones(len(u))),(i,j,np.sign(b[i]-b[j]))]:
    w=1/np.bincount(s[a])[s[a]];c=y[a];den=boot@np.bincount(c,w,minlength=25)
    for F in [q-x[:,11,None],(q-x[:,11,None])/(1-x[:,5,None])]:
        total=F[h,k[h]]-F[a,k[a]];dif=F[h,k[a]]-F[a,k[h]]
        print('N',len(a))
        for nm,z in zip(['total','profile','position','difference'],[total,.5*(total+dif),.5*(total-dif),dif]):
            t=np.bincount(c,w*z*sg,minlength=25);lo,hi=np.quantile(100*(boot@t)/den,[.025,.975]);print(nm,'%.5f [%.5f, %.5f] %d'%(100*t.sum()/w.sum(),lo,hi,(t>0).sum()))
