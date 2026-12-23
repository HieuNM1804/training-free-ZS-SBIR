from pathlib import Path
import hashlib, numpy as np
from fractions import Fraction as F
from itertools import combinations
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'word_exact-plan.md')=='ab187c20b6790b2787a1699756c809d832d3e4b64c3210e7f49dc1d3ab8be9c9'

def check():
    lines=[(1,5),(5,0),(4,1),(4,1),(2,2),(0,3)]
    def scores(t):return [t*a+(1-t)*b for a,b in lines]
    for lo,hi in [(F(0),F(1)),(F(0),F(1,2)),(F(1,2),F(1))]:
        crossings={lo,hi}
        for (a,b),(c,e) in combinations(lines,2):
            if a-b!=c-e:
                t=F(e-b,a-b-c+e)
                if lo<t<hi:crossings.add(t)
        cuts=sorted(crossings);crossings.update((a+b)/2 for a,b in zip(cuts,cuts[1:]))
        u,v=scores(lo),scores(hi)
        for k in range(1,len(lines)):
            for pos in combinations(range(len(lines)),k):
                b=sorted(sum(u[j]>u[i] and v[j]>v[i] for j in range(len(lines)) if j not in pos) for i in pos)
                bound=sum(F(j,j+h) for j,h in enumerate(b,1))/k
                for t in crossings:
                    s=scores(t);order=sorted(range(len(lines)),key=lambda i:(-s[i],i not in pos))
                    ranks=[j for j,i in enumerate(order,1) if i in pos]
                    assert sum(F(j,h) for j,h in enumerate(ranks,1))/k<=bound
check()
r=np.load(d/'word_exact.npz');z=np.load(d/'word_collision.npz');y=z['y'];q=np.load(d/'word_vote.npz')
assert r['code']==sha(p.with_name('word_exact.py')) and r['ref']==sha(d/'word_vote.npz') and r['err']<1e-7
x=r['x'];c=r['caps'];cnt=r['counts'];L=x.sum(1)
assert x.shape==cnt.shape==(14179,5) and c.shape==(14179,3)
assert (cnt>=0).all() and (x>=0).all() and (c<=1).all() and (c>0).all()
np.testing.assert_allclose(L,z['cost'].sum(1),rtol=0,atol=1e-7)
print(sha(d/'word_exact.npz'),r['gpu'],r['err'])
print('inversion counts',cnt.sum(0),'total',cnt.sum())
h=q['hist'].sum(2)*L[:,None,None,None]/2048
sample=np.stack([h[:,:,2,2],h[:,:,2,0],h[:,:,0,2],h[:,:,0,0],h.sum((2,3))-h[:,:,::2,::2].sum((2,3))],2)
print('sample minus exact by seed',100*(sample-x[:,None,:]).mean(0))
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(label,val):
    a=np.bincount(y,weights=100*val);ci=np.quantile((w@a)/(w@n),[.025,.975]);print(label,'%.6f [%.6f, %.6f]'%(a.sum()/n.sum(),*ci))
for label,val in zip(('both','head only','rest only','neither','ties'),x.T):show(label,val)
show('conflict',((cnt[:,1]>0)&(cnt[:,2]>0)).astype(float))
show('weaker',np.minimum(x[:,1],x[:,2]));show('AP',1-L)
assert (c[:,0]+1e-12>=c[:,1:].max(1)).all()
cap=c[:,1:].max(1)
print('minimum gap',min(cap-1+L));assert min(cap-1+L)>-1e-3
for k,a in [('whole',c[:,0]),('R to mid',c[:,1]),('mid to H',c[:,2]),('split bound',cap),('unavoidable',1-cap),('room',cap-1+L)]:show(k,a)
