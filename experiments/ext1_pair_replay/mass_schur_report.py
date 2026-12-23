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
x=read('mass_schur');f=np.load(d/'mass_schur.npz');v=np.load(d/'mass_path.npz');a=f['ap'].astype(float);b=v['ap'].astype(float);z=v['x']
assert x.shape==(25,2,2,4) and a.shape==(14179,2,2) and f['err']<1e-10
assert np.isfinite(a).all() and np.isfinite(x).all()
np.testing.assert_array_equal(f['sizes'],v['sizes']);print('error',f['err']);print('mAP P@100',a.mean(0)*100)
def show(label,t,query=False):
    T=np.bincount(y,t) if query else t;N=np.bincount(y) if query else np.ones(25)
    lo,hi=np.quantile(100*(w@T)/(w@N),[.025,.975]);print('%s %+.6f [%+.6f,%+.6f] %d/25'%(label,100*t.mean(),lo,hi,sum(T>0)));return lo,hi
passed=[True,True]
for h,(k,l) in enumerate([(3,4),(2,5)]):
    print(['raw','signed root'][h]);ap0,ap1,ap2=b[:,k,0],a[:,h,0],b[:,l,0];x0,x1,x2=z[:,:,k],x[:,:,h],z[:,:,l]
    for j,(ap,change) in enumerate([(ap1-ap0,x1-x0),(ap2-ap1,x2-x1)]):
        print(['rotate','residual'][j]);lo,_=show('AP',ap,True);_,hi=show('one way',change[:,1,1]);show('both',change[:,1,2]);show('paired score',change[:,0,0]);show('paired rank',change[:,1,0]);passed[j]=bool(passed[j] and lo>0 and hi<0)
        print('class gain and source loss',sum((np.bincount(y,ap)>0)&(change[:,1,1]<0)))
print('rotation residual',passed)

def joint_choice(t):
    # Total order from the official evaluator. Endpoints use symmetric weights.
    w,r=t[:,1,1],t[:,1,2]
    outcomes=np.stack([r,2*(w-r),1-2*w+r],axis=1)
    assert outcomes.min()>-1e-10
    np.testing.assert_allclose(outcomes.sum(axis=1),1,atol=1e-12)
    np.testing.assert_allclose(outcomes[:,0]+outcomes[:,1]/2,w,atol=1e-12)
    return outcomes
print('Post hoc. Both correct / choose one photo / swapped, rank only')
for h,(k,l) in enumerate([(3,4),(2,5)]):
    aa,bb,cc=map(joint_choice,[z[:,:,k],x[:,:,h],z[:,:,l]])
    print(['raw','signed root'][h]);print(np.stack((aa,bb,cc)).mean(1)*100)
    for lab,v in [('rotate',bb-aa),('residual',cc-bb)]:
        for j,term in enumerate(['both right','one image','swap']):show(lab+' '+term,v[:,j])
        print('one image up and both right down',sum((v[:,1]>0)&(v[:,0]<0)))
