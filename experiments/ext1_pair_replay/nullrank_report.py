from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'nullrank.npz';r=np.load(f);assert sha(f)=='22e4996e77c780ea44c719f11a68afaf3a9ac38552dab38ec186cf672a407697'
assert r['code']==sha(here.with_name('nullrank.py')) and r['ref']==sha(d/'condition.npz')
z=np.load(d/'span.npz');x=r['tot'];i=z['indices'][:,0];y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id'][i];n=np.bincount(y);assert x.shape==(11,25,4,2) and (abs(x)<=n[None,:,None,None]+1e-9).all()
assert r['half'].shape==(17100,) and set(r['half'])=={0,1}
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v):
    t=W@v/(W@n);print(name,*[round(float(u),6) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((v>0).sum()))
h=np.load(d/'condition.npz');assert np.array_equal(h['half'],r['half'])
np.testing.assert_allclose(h['tot'][:,:,2:],x[0],rtol=0,atol=1e-7)
from itertools import combinations
for N in range(2,11):
    w=1/np.arange(1,N+1);base=1-np.cumsum(w[::-1])[::-1]
    for m in range(1,N):
        acc=[]
        for positives in combinations(range(N),m):
            mask=np.zeros(N);mask[list(positives)]=1
            acc.append(w*mask*np.cumsum(1-mask)-(1-mask)*np.cumsum((w*mask)[::-1])[::-1])
        np.testing.assert_allclose(np.mean(acc,0),base*m*(N-m)/(N*(N-1)),rtol=0,atol=2e-14)
print('exact expectations checked N=2..10')
for j,k in enumerate(['query removed','query and class contrast removed']):
    print(k);a=x[0];p=x[1:9].mean(0);e=x[9]
    for tag,row in [('real',a),('permuted',p),('expected vector',e),('real-permuted',a-p),('real-expected',a-e),('orthogonal to expectation',x[10])]:
        print(tag);u,w,c,t=row[:,:,j].T
        for name,v in [('own',u),('wrong',w),('class',c),('peer',t),('own-peer',u-t),('peer-class',t-c),('class-wrong',c-w)]:show(name,v)
