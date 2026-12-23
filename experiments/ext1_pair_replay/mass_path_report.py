"""Replay and bound descriptive attribution using the saved endpoints."""
from pathlib import Path
from itertools import permutations
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:sha256(f.read_bytes()).hexdigest()
m=np.load(d/'mass.npz');y=m['y'];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
F=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['ap_p'][:,0]
G=1-np.load(d/'gram_common.npz')['x'][2].sum(1);M=m['ap'][:,0,0]
def read(stem):
    f=np.load(d/(stem+'.npz'))
    for key,name in [('code',stem),('bl','ref_bilinear'),('source','mass'),('score','avnull')]:
        assert f[key]==sha(p.with_name(name+'.py')),key
    assert f['cache']==m['cache'] and f['evaluator']==m['evaluator']
    print(stem,f['gpu'],f['code'],sha(d/(stem+'.npz')))
    return f['x']
x=read('mass_path');v=np.load(d/'mass_path.npz');ap=v['ap'].astype(float);pairs=np.load(d/'mass_pairs.npz')
assert x.shape==(25,2,6,4) and ap.shape==(14179,6,2)
assert np.isfinite(x).all() and np.isfinite(ap).all()
np.testing.assert_array_equal(v['sizes'],pairs['sizes'])
np.testing.assert_allclose(x[:,:,[0,5]],pairs['x'][:,:,[0,2]],atol=1e-10,rtol=0)
np.testing.assert_allclose(ap[:,0],np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['ap_p'],atol=3e-7,rtol=0)
np.testing.assert_allclose(ap[:,5],m['ap'][:,0],atol=3e-7,rtol=0)
n=np.bincount(y);labels=['F','root','root square','F square','raw moment','conditional']
print('mAP P100 native rank')
for j,k in enumerate(labels):print(k,*[round(float(i)*100,6) for i in (*ap[:,j].mean(0),*x[:,:,j,0].mean(0))])
def show(key,z,query):
    t=np.bincount(y,z) if query else z;den=n if query else np.ones(25)
    lo,hi=np.quantile(100*(w@t)/(w@den),[.025,.975]);print('%s %+.6f [%+.6f,%+.6f] %d/25'%(key,100*z.mean(),lo,hi,sum(t>0)));return hi
passed=True
for a,b in [(0,1),(1,2),(2,5),(0,3),(3,4),(4,5),(0,5)]:
    print(labels[a],'to',labels[b]);show('AP',ap[:,b,0]-ap[:,a,0],True)
    hi=show('paired',x[:,0,b,0]-x[:,0,a,0],False);show('rank',x[:,1,b,0]-x[:,1,a,0],False)
    if (a,b) in [(2,5),(3,4)]:passed=passed and hi<0
print('variance test',bool(passed))

def one_way_audit():
    # Post hoc. A vote uses only the sign of an individual source margin.
    print('Post hoc: single comparisons, both correct and consistency by class')
    for a,b in [(0,1),(1,2),(2,5),(0,3),(3,4),(4,5),(0,5)]:
        print(labels[a],'to',labels[b]);delta=x[:,:,b]-x[:,:,a]
        for i,k in enumerate(['score','rank']):
            show(k+' one way',delta[:,i,1],False);show(k+' both',delta[:,i,2],False)
        gain=np.bincount(y,ap[:,b,0]-ap[:,a,0])>0
        print('AP up and paired down on both scales',sum(gain&(delta[:,0,0]<0)&(delta[:,1,0]<0)))
    # Recount paired-path comparisons on the same class resamples.
    for j,metric in [(0,'paired'),(1,'one way'),(2,'both')]:
        u=x[:,0,5,j]-x[:,0,2,j];v=x[:,0,4,j]-x[:,0,3,j]
        print(metric,'lower in both paths',sum((u<0)&(v<0)))
        show(metric+' difference in effects',u-v,False)

one_way_audit()
