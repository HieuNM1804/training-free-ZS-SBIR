"""Separate the vocabulary control from evidence of domain-dependent lexical skew."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'native_support-plan.md')=='634ee61c382d894b915eda2cc708c86a73b5f484a3bb617481375ec35a951f80'
r=np.load(d/'native_support.npz');pair=np.load(d/'paired_rivals.npz');a=np.load(d/'word_collision.npz')
assert r['code']==sha(p.with_name('native_support.py')) and r['b1']==sha(p.with_name('paired_rivals.py'))
assert r['tok']==a['tokens'] and r['ev']==a['evaluator'] and r['ck']==a['weights']
assert r['ids']==sha(p.with_name('native_ids.npy')) and r['images']<1.e-5
s=r['s'];g=r['g'];y=g[s];z=np.load(d/'radial.npz');rr=z['a'][3,:,0].astype(float)
for k in ('s','g'):np.testing.assert_array_equal(r[k],pair[k])
for k in ('qt','gt'):np.testing.assert_array_equal(r['W'+k],a[k])
np.testing.assert_allclose(r['W'][:,:2],a['ap'],rtol=0,atol=2e-6)
np.testing.assert_allclose(r['B'][:,0],pair['ap'][:,0],rtol=0,atol=2e-6)
print('GPU',r['gpu'],'hashes',r['code'],sha(d/'native_support.npz'),'visual err',r['images'])
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(nm,v,mask=None):
    if mask is None:mask=np.ones(len(y),bool)
    t=np.bincount(y[mask],v[mask],minlength=25);n=np.bincount(y[mask],minlength=25)
    den=boot@n;sel=den>0;V=(boot[sel]@t)/den[sel];lo,hi=np.quantile(100*V,[.025,.975])
    avg=t.sum()/n.sum()
    print(nm,'%.5f [%.5f, %.5f] %d/%d N=%d B=%d'%(100*avg,lo,hi,(t>0).sum(),sum(n>0),n.sum(),len(V)))
    return avg,lo/100
for k in ('B','W','N'):print(k,'AP/P100/ties',np.round(100*r[k].mean(0,dtype=float),6))
def collisions(k):
    q=r[k+'qt'];p=r[k+'gt'];size=max(p.max(),q.max())+1
    C=np.bincount(p+g*size,minlength=25*size).reshape(25,size)
    D=np.bincount(q+y*size,minlength=25*size).reshape(25,size)
    same=C[y,q];n=C.sum(1)[y]
    print(k,'mean entropy',round(float(r[k+'qe'].mean()),5),round(float(r[k+'ge'].mean()),5),'same/cross',round(100*(same/n).mean(),5),round(100*((C.sum(0)[q]-same)/(len(g)-n)).mean(),5))
    return (C.argmax(1)!=D.argmax(1))[y]
m=collisions('W');other=collisions('N');print('mode mismatch',m.sum(),other.sum())
assert m.sum()==4498
W,B,N=[r[k][:,0].astype(float) for k in ('W','B','N')]
avg,lo=stat('N-W',N-W);stat('N-R',N-rr);stat('N-B',N-B);stat('W-B',W-B)
def sub(mask):
    print('W, R, N, B',np.round(100*np.array([z[mask].mean() for z in (W,rr,N,B)]),5))
    t=np.bincount(y[mask],(N-W)[mask],minlength=25);n=np.bincount(y[mask],minlength=25)
    num=boot@t;den=boot@n
    return np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
c,u=sub(m),sub(~m)
_,v=stat('N-W mismatched',N-W,m);stat('N-W matched',N-W,~m)
ci=np.nanquantile(100*(c-u),[.025,.975])
print('interaction',100*((N-W)[m].mean()-(N-W)[~m].mean()),ci)
print('coverage test',ci[0]>0 and v>0,'performance screen',avg>=.015 and lo>0)
