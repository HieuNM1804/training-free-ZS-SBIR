"""Two by two domain intervention with fixed Ext-1 query and gallery order."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda path:sha256(path.read_bytes()).hexdigest()
assert sha(d/'bisector_factor-plan.md')=='19c64ab8509c276d9506a3dd7764896cc3cc199190954ab30c0d720a01e60240'
F=np.load(d/'bisector_factor.npz');C=np.load(d/'bisector_full.npz');M=np.load(d/'mass.npz');H=np.load(d/'mass_path.npz');G=np.load(d/'role.npz');y=M['y']
for obj,code in [(F,'bisector_factor'),(C,'bisector_full'),(M,'mass'),(H,'mass_path'),(G,'role')]:
    assert obj['code']==sha(p.with_name(code+'.py')),code
for key in ['sketch','photo','source','evaluator']:assert F[key]==C[key]
assert F['sketch']==M['cache']==H['cache'] and F['evaluator']==H['evaluator']==M['evaluator']
np.testing.assert_array_equal(G['y'],y);np.testing.assert_allclose(M['ap'][:,0],H['ap'][:,5],rtol=0,atol=3e-7)
np.testing.assert_allclose(F['stats'],C['stats'],rtol=0,atol=1e-10)
print(F['gpu'],F['code'],sha(d/'bisector_factor.npz'))
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,z):
    t,n=(np.bincount(y,z),np.bincount(y)) if len(z)>25 else (z,np.ones(25))
    lo,hi=np.quantile(100*(w@t)/(w@n),[.025,.975]);print('%s %+.6f [%+.6f,%+.6f] %d/25'%(k,z.mean()*100,lo,hi,sum(t>0)));return lo>0
def own(r):
    a,b,_=r['votes'].transpose(2,0,1);return (.5+(a-b)/4).mean(1)
checks=[]
for name,vals in [('AP',[H['ap'][:,2,0],M['ap'][:,0,0],F['ap'][:,0],C['ap'][:,0]]),('source',[H['x'][:,1,2,1],H['x'][:,1,5,1],own(F),own(C)])]:
    pp,cp,pc,cc=np.array(vals,dtype=float);print(name,'PP CP PC CC',np.mean([pp,cp,pc,cc],1)*100)
    for k,v in [('sketch given P',cp-pp),('sketch given C',cc-pc),('photo given P',pc-pp),('photo given C',cc-cp)]:show(k,v)
    checks.append(show('interaction',cc-cp-pc+pp))
show('CC minus Gram symmetric',C['ap'][:,0].astype(float)-G['row'][:,0,0]);print('interaction gate',all(checks))
