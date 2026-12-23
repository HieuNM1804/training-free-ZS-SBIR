"""Source-pair fixed effects, clustered by 25 categories. No fitted models."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'direction_layers-plan.md')=='b0ff0cbc17cc9c52fe678e6f670839ad75fdf6ed2c2a2b4131373b4cc4c09e03'
f=np.load(d/'direction_layers.npz')
for k,name in [('nt','native_ties'),('rm','refine_measure'),('cp','code_dominance'),('code','direction_layers')]:
    assert f[k]==sha(p.with_name(name+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['shape']==sha(d/'shape_trace.npz') and f['err']<1e-5
print(f['gpu'],f['code'],sha(d/'direction_layers.npz'),'CLS error',f['err'])
x=f['x'];assert x.shape==(25,16,13) and np.isfinite(x).all()
np.testing.assert_allclose(x[:,13,0],np.load(d/'code_inverse.npz')['rawpair'][:,1],atol=1.e-8,rtol=0)
np.testing.assert_allclose(x[:,14,0],np.load(d/'code_pair.npz')['logz'][:,1],atol=1.e-8,rtol=0)
np.testing.assert_allclose(x[:,15,0],np.load(d/'code_dominance.npz')['x'][:,:,3].sum(1),atol=1.e-8,rtol=0)
v=x[:,:,1:].reshape(25,16,3,4)
for k in (0,1,3):np.testing.assert_allclose(np.ptp(v[:,:,:,k],axis=1),0,atol=1e-12)
assert v[:,:,:,1].min()>0
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def pooled(t):return (B@t.reshape(25,-1)).reshape(len(B),16,3)
rates=100*pooled(v[:,:,:,2])/pooled(v[:,:,:,1])
pair=100*(B@x[:,:,0])/25
print('L O J correct, disagreement weight, fraction of variable pairs',np.round(v[:,0,:][:,:,[0,1,3]].mean(0),6))
tags=['B'+str(i) for i in range(1,13)]+['LN','CLS','logZ','cov']
print('layer, assignment, within-source pair rate gap in L, O, J')
for t,acc,row in zip(tags,pair[0],rates[0]):print(t,round(acc,5),*np.round(row,5))
def stat(tag,val):
    lo,hi=np.quantile(val[1:],[.025,.975])
    print(tag,'%+.5f [%.5f, %.5f]'%(val[0],lo,hi))
    return lo>0
passed=[]
for a,b in [(13,14),(15,14),(11,10),(12,11),(13,12)]:
    key=tags[a]+' - '+tags[b]
    diff=rates[:,a]-rates[:,b]
    stat(key+' assignment',pair[:,a]-pair[:,b])
    for j,s in enumerate('LOJ'):
        good=stat(key+' '+s,diff[:,j])
        if j==2 and b==14:passed.append(good)
    if a==13 and b==14:
        for j,s in enumerate('LO'):
            passed.append(stat('J - '+s,diff[:,2]-diff[:,j]))
print('local direction specificity',all(passed))
