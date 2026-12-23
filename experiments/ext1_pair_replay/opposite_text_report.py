from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'opposite_text-plan.md')=='b35f3da69d9182f78a29085e001b4ed8ce2b990c5531e9b8843db95b0e32242e'
f=np.load(d/'opposite_text.npz');r=np.load(d/'native_support.npz')
assert f['rm']==sha(p.with_name('refine_measure.py')) and f['nt']==sha(p.with_name('native_ties.py'))
assert f['code']==sha(p.with_name('opposite_text.py')) and f['ref']==sha(d/'native_support.npz')
assert f['err'].max()<1e-8
g=r['g'];y=g[r['s']];B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print(f['gpu'],f['code'],sha(d/'opposite_text.npz'),f['err'])
support=[];gains=[];points=[]
for k,c in [('q',y),('g',g[np.unique(r['s'])])]:
    x=f[k];n=np.bincount(c)
    assert x.shape==(len(c),2,6) and np.isfinite(x).all()
    assert (x[:,:,4]>0).all() and (x[:,:,5]<=x[:,:,4]+1.e-10).all()
    def stat(name,v):
        t=np.bincount(c,v)
        lo,hi=np.quantile((B@t)/(B@n),[.025,.975])
        print(name,'%+.6f [%.6f, %.6f] %d/25'%(v.mean(),lo,hi,sum(t>0)))
        return lo>0
    for tag,z in [('all',x.sum(1)),('O',x[:,0]),('E',x[:,1])]:
        print(k,tag,'mass, disagreements',round(z[:,4].mean(),6),round((z[:,5]/z[:,4]).mean(),6))
        a,b,u,v=(z[:,:4]/z[:,4:5]).T
        stat('same prompt',a)
        a1=stat('opposite',b);g1=stat('opposite - same',b-a)
        stat('instance opposite',v);stat('instance opp - same',v-u)
        if tag=='all':
            support.append(a1);gains.append(g1);points.append((b-a).mean())
print('screen',bool(all(support) and any(gains) and min(points)>=0))
