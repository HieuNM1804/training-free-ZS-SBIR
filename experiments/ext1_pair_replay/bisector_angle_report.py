"""Independent angle controls, fixed gallery and paired class resampling."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:sha256(f.read_bytes()).hexdigest()
f=np.load(d/'bisector.npz');y=np.load(d/'mass.npz')['y']
assert sha(d/'bisector_angle-plan.md')=='cb1adc2489f83107339dd16a4183b6306e916f620daf83491c9816fcdc98a03d'
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def parts(v):
    a,b,r=v['votes'].transpose(2,0,1)
    return v['ap'][:,0].astype(float),v['ap'][:,1].astype(float),(.5+(a-b)/4).mean(1),((1+a*b)/2).mean(1),((1+a)*(1-b)/4).mean(1)
def show(k,z):
    t,n=(np.bincount(y,z),np.bincount(y)) if len(z)>25 else (z,np.ones(25))
    lo,hi=np.quantile(100*(w@t)/(w@n),[.025,.975]);print('%s %+.6f [%+.6f,%+.6f] %d/25'%(k,z.mean()*100,lo,hi,sum(t>0)));return lo>0
print('degrees median and range',np.quantile(np.degrees(np.arcsin(abs(f['stats'][:,1]))),[.5,0,1]));print('h negative',sum(f['stats'][:,0]<0))
print('projected',*[round(v.mean()*100,6) for v in parts(f)])
checks=[]
for name in ['bisector_mirror','bisector_toward']:
    g=np.load(d/(name+'.npz'));assert g['code']==sha(p.with_name(name+'.py')) and g['err']<1e-10
    for k in ['source','evaluator','photo','sketch']:assert f[k]==g[k]
    np.testing.assert_allclose(f['stats'],g['stats'],rtol=0,atol=1e-12)
    print(name,g['gpu'],g['err'],sha(d/(name+'.npz')))
    print('control',*[round(v.mean()*100,6) for v in parts(g)])
    for key,z,other in zip(['AP','P100','correct','same','both'],parts(f),parts(g)):
        test=show(key,z-other)
        if key in ('AP','correct'):checks.append(test)
print('direction checks',list(map(bool,checks)),all(checks))
