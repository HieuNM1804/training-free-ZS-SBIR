"""Independent angle controls, fixed gallery and paired class resampling."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:sha256(f.read_bytes()).hexdigest()
f=np.load(d/'bisector.npz');y=np.load(d/'mass.npz')['y']
assert sha(d/'bisector_endpoint-plan.md')=='ae4f5dfc4baaf4bada26e2d6645cea1c03149fa0bf944e81baffd4b89409a087'
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def parts(v):
    a,b,r=v['votes'].transpose(2,0,1)
    return v['ap'][:,0].astype(float),v['ap'][:,1].astype(float),(.5+(a-b)/4).mean(1),((1+a*b)/2).mean(1),((1+a)*(1-b)/4).mean(1)
def show(k,z):
    t,n=(np.bincount(y,z),np.bincount(y)) if len(z)>25 else (z,np.ones(25))
    lo,hi=np.quantile(100*(w@t)/(w@n),[.025,.975]);print('%s %+.6f [%+.6f,%+.6f] %d/25'%(k,z.mean()*100,lo,hi,sum(t>0)));return lo>0
assert f['code']==sha(p.with_name('bisector.py'))
base=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');hist=np.load(d.parent/'ext1-visual-error-audit/results/recorded.npz')
for r in [base,hist]:np.testing.assert_array_equal(y,r['class_id'])
m=np.load(d/'mass.npz')['ap'][:,0,0];checks=[]
print('projected',*[round(v.mean()*100,6) for v in parts(f)])
for name in ['bisector_mid','bisector_full']:
    g=np.load(d/(name+'.npz'));assert g['code']==sha(p.with_name(name+'.py')) and g['err']<1e-10
    for k in ['source','evaluator','photo','sketch']:assert f[k]==g[k]
    np.testing.assert_allclose(f['stats'],g['stats'][:,:2],rtol=0,atol=1e-12)
    print(name,g['gpu'],g['err'],sha(d/(name+'.npz')))
    print('control',*[round(v.mean()*100,6) for v in parts(g)])
    if name=='bisector_mid':
        print('angles Z-mid, mid-P, W-P deg p10 median p90',np.quantile(np.degrees(np.arccos(g['stats'][:,2:].clip(-1,1))),[.1,.5,.9],axis=0))
        mid=parts(g)[0]
    for key,z,other in zip(['AP','P100','correct','same','both'],parts(f),parts(g)):
        test=show('projection minus '+key,z-other)
        if key in ('AP','correct'):checks.append(test)
    for tag,r in [('F',base['ap_p'][:,0]),('historical',hist['ap_p'][:,0]),('moment',m)]:show('control minus '+tag,parts(g)[0]-r)
show('mid minus full',mid-parts(g)[0]);print('checks',list(map(bool,checks)),all(checks[:2]))
