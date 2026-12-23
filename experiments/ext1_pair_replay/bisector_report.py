"""Ext-1. Test the single projection against predeclared retrieval and vote gates."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
f=np.load(d/'bisector.npz');a=np.load(d/'mass.npz');g=np.load(d/'mass_vote.npz');photo=np.load(d/'mass_self.npz');t=np.load(d/'word_collision.npz')
sha=lambda path:sha256(path.read_bytes()).hexdigest()
assert f['code']==sha(p.with_name('bisector.py')) and f['source']==a['code'] and f['evaluator']==a['evaluator']==g['evaluator']
assert f['photo']==photo['cache'] and f['sketch']==a['cache'] and f['err']<1e-10
h=np.diff(photo['x'].astype(float),axis=1).ravel();np.testing.assert_allclose(f['stats'][:,0],h,atol=1e-6,rtol=0)
y=a['y'];ap=f['ap'].astype(float);assert ap.shape==(14179,2) and np.isfinite(ap).all()
print(f['gpu'],f['code'],sha(d/'bisector.npz'),f['err']);print('mAP P100',ap.mean(0)*100)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,z,query=False):
    v=np.bincount(y,z) if query else z;n=np.bincount(y) if query else np.ones(25)
    lo,hi=np.quantile(100*(w@v)/(w@n),[.025,.975]);print('%s %+.6f [%+.6f, %+.6f] positive %d/25'%(k,z.mean()*100,lo,hi,sum(v>0)));return lo>0
x=ap[:,0];checks=[x.mean()>=.7139]
for tag in ['zero','recorded']:
    R=np.load(d.parent/'ext1-visual-error-audit/results'/(tag+'.npz'));np.testing.assert_array_equal(R['class_id'],y)
    checks.append(show(tag,x-R['ap_p'][:,0],True))
checks.append(show('moment',x-a['ap'][:,0,0],True));show('P100 vs moment',ap[:,1]-a['ap'][:,0,1],True)
B=np.load(d.parent/'fixed-prefix-routing/results/explicit-sketchy_1.npz');np.testing.assert_array_equal(B['class_id'],y)
show('B1',x-B['explicit_b1'][:,0],True);show('Gram',x-1+np.load(d/'gram_common.npz')['x'][2].sum(1),True)
assert sha(d/'bisector-plan.md')=='c4645323ac71c6718abb486ca672e24e5b368d0fb4b1f2f752b6b9bf87c4fa33'
A=f['votes'];assert A.shape==(25,4950,3) and np.max(abs(A))<=1+1e-12
src=t['src'];labels=t['gl'][src];np.testing.assert_array_equal(labels,y)
i,n,j,m,r,_=g['x'][:,1].transpose(2,0,1);a0=2*i/n-1;b0=2*j/m-1
l,q=np.triu_indices(100,1);dirs=[]
for k in range(25):
    ids,num=np.unique(src[labels==k],return_counts=True)
    np.testing.assert_array_equal(n[k],num[l]);np.testing.assert_array_equal(m[k],num[q]);dirs.append(np.sign(h[ids[l]]-h[ids[q]]))
u=np.stack(dirs);outcomes=[]
for label,(aa,bb,rr) in [('moment',(a0,b0,r)),('projection',A.transpose(2,0,1))]:
    z=(aa+bb)/2;dd=(aa-bb)/2
    parts=np.stack([.5+dd/2,(1+aa*bb)/2,(1+aa)*(1-bb)/4,(1-aa)*(1+bb)/4,z*z/2,-dd*dd/2,(1+z*u)/2,(1+rr*u)/2])
    np.testing.assert_allclose(parts[1]+parts[2]+parts[3],1,atol=1e-12)
    np.testing.assert_allclose(parts[1],.5+parts[4]+parts[5],atol=1e-12)
    outcomes.append(parts.mean(2));print(label,parts.mean((1,2))*100)
change=outcomes[1]-outcomes[0]
for kk,zz in zip(['correct','choose same','both right','swap','common','contrast','h target','h other'],change):show(kk,zz)
checks.extend([change[0].mean()>0,change[1].mean()<0]);print('gate',list(map(bool,checks)),all(checks))
