from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'cross_reader-plan.md')=='08fda0654a49930d70d1e83b76a7f1b67a37fad95987b5617fd344229ab61c7c'
r=np.load(d/'cross_reader.npz');old=np.load(d/'native_shift.npz');p=d.parent/'ext1-visual-error-audit/results'
assert r['code']==sha(here.with_name('cross_reader.py')) and r['err']<1e-5
for k in ('weights','evaluator'):assert r[k]==old[k]
print(sha(d/'cross_reader.npz'),r['gpu'],r['err'])
z=np.load(p/'zero.npz');y=z['class_id'];n=np.bincount(y);w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,x):
    h=np.bincount(y,weights=x);ci=np.quantile((w@h)/(w@n),[.025,.975]);print(k,'%.6f [%.6f, %.6f] positive %d/25'%(x.mean(),*ci,(h>0).sum()));return ci[0]
A=[];C=[];R=[]
for nm in ('NN','NF','FN','FF'):
    b,u=[r[nm+'_'+k].astype(float) for k in ('base','S')]
    assert b.shape==u.shape==(14179,4) and np.isfinite(b+u).all() and (u[:,3]>=u[:,2]).all() and (b[:,3]>=b[:,2]).all()
    if nm in ('NN','FF'):
        ref={'NN':'native','FF':'fixed'}[nm];e=max(abs(t[:,:2]-old[ref+'_'+k]).max() for k,t in [('base',b),('S',u)]);print('replication',e);assert e<1e-5
    a,s,t=r[nm+'_spread'];assert (s>0).all() and (t<=a+s+1e-12).all()
    A.append(100*b[:,0]);C.append(100*u[:,0]);R.append(a/s)
    print(nm,'raw and S',np.round(100*np.array([b,u]).mean(1).ravel(),6),'spread',np.round([a.mean(),s.mean(),t.mean()],7))
    show('ratio',a/s);show('L',C[-1]-A[-1]);show('top10',100*(u[:,2]-b[:,2]));show('in-class top10',100*(u[:,3]-b[:,3]))
    if nm in ('NF','FN'):
        lo=[show('vs '+k,A[-1]-100*np.load(p/(k+'.npz'))['ap_p'][:,0].astype(float)) for k in ('zero','recorded')]
        print('gate',bool(A[-1].mean()>=71.39 and min(lo)>0))
A,C,R=map(np.stack,(A,C,R))
for label,x in [('raw improvement',A),('centered improvement',C),('L reduction',A-C),('ratio reduction',-R)]:
    print(label);n0,n1,f0,f1=x
    sketch=(f0-n0+f1-n1)/2;photo=(n1-n0+f1-f0)/2
    np.testing.assert_allclose(sketch+photo,f1-n0,atol=1e-12)
    for name,diff in zip(('sketch @N','sketch @F','photo @N','photo @F','interaction','sketch share','photo share','sketch - photo'),(f0-n0,f1-n1,n1-n0,f1-f0,f1-f0-n1+n0,sketch,photo,f0-n1)):show(name,diff)
