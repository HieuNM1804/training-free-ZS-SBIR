"""Do not equate change of evaluation geometry with lost dimensions."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'code_inverse-plan.md')=='27ac699fe1e0108b18e44b7cfec249347ec2065b9b5aedce859285d979cb76b9'
u=np.load(d/'code_inverse.npz');f=np.load(d/'code_pair.npz')
r=np.load(d/'native_support.npz');rad=np.load(d/'radial.npz')
for t,k in [(u,'code_inverse'),(f,'code_pair')]:
    assert t['code']==sha(p.with_name(k+'.py')) and t['ref']==sha(d/'native_support.npz')
    assert t['nt']==sha(p.with_name('native_ties.py')) and t['rm']==sha(p.with_name('refine_measure.py'))
    print(k,t['gpu'],t['code'],sha(d/(k+'.npz')))
assert f['radial']==rad['code'] and f['photo']==rad['photo'] and f['sketch']==rad['sketch']
assert u['pair']==f['code'] and u['ev']==r['ev']
s=r['s'];g=r['g'];y=g[s];weights=1/np.bincount(s)[s]
np.testing.assert_array_equal(y,rad['y']);np.testing.assert_array_equal(s,rad['src'])
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
z=np.load(d/'refine_audit.npz')['candidate']
def stat(tag,v,w=None):
    if len(v)==25:t=v;n=np.ones(25)
    else:
        if w is None:w=np.ones(len(y))
        t=np.bincount(y,w*v);n=np.bincount(y,w)
    val=t.sum()/n.sum();lo,hi=np.quantile((B@t)/(B@n),[.025,.975])
    print('%s %+.6f [%.6f, %.6f] %d/25'%(tag,100*val,100*lo,100*hi,sum(t>0)))
    return 100*val,100*lo,100*hi
def win(t):return (t[:,-2]+.5*t[:,-1])/99
ok=True
for k,n in [('q',len(y)),('g',len(g))]:
    errors=u[k+'e'];sv=u[k+'s']
    assert np.isfinite(errors).all() and errors.shape==(2,n) and sv.shape==(2,512)
    for tag,a,t in zip([601,33121],errors,sv):
        rank=int(sum(t>t.max()*max(tag,512)*np.finfo(float).eps))
        print(k,tag,'rank cond',rank,round(t.max()/t.min(),3),'smallest',np.round(t[:4],8),'L2 error median p99 max',np.round(np.quantile(a,[.5,.99,1]),9),'over .001',sum(a>=.001))
        if tag==33121:ok=ok and rank==512 and a.max()<.001
for k in ['raw','decoded','log','z']:
    t=z if k=='z' else u[k]
    print(k,'AP/P100/source',np.round(100*np.r_[t[:,:2].mean(0),np.average(win(t),weights=weights)],6))
for a,b in [('decoded','raw'),('z','decoded'),('log','decoded'),('z','log')]:
    A=z if a=='z' else u[a];C=u[b]
    ap=stat(a+' - '+b+' AP',A[:,0]-C[:,0])
    source=stat(a+' - '+b+' source',win(A)-win(C),weights)
    if a=='decoded':ok=ok and max(abs(ap[0]),abs(source[0]))<.01
print('strict recovery gate',bool(ok))
print('max log identity error',f['width'],f['change'])
assert f['width']<1e-9
arr={k:u[k+'pair'] for k in ['raw','decoded','log']}
arr.update({k:f[k] for k in ['R','z','h','u','logz','logh','logu']})
for k,V in arr.items():
    assert V.shape==(25,4) and np.isfinite(V).all() and V[:,:3].min()>=0 and V[:,:3].max()<=1.000001
    print(k,'one pair top1 margin',np.round(100*V.mean(0),6))
for a,b in [('R','raw'),('z','raw'),('log','raw'),('z','log'),('decoded','raw'),('logz','raw'),('logz','logh'),('logz','logu')]:
    for col,n in enumerate(('one','pair','top1')):
        stat(a+' - '+b+' '+n,arr[a][:,col]-arr[b][:,col])
