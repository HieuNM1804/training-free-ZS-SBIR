from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ref=d/'blockprobe.npz';old=np.load(ref);src=d/'hub.npz';r=np.load(src)
assert sha(src)=='462df9d65107a68c7a020f0ac216d3a465eaecf4f828967a15020567e1f32baa' and sha(ref)==r['ref']
assert sha(d/'hub-plan.md')=='337681b6814588517e0db8a6cffdf7ee7f6bcbc7a62655a199388fb73a8f61c3'
assert r['code']==sha(here.with_name('hub.py')) and r['bl']==old['bl'] and np.array_equal(r['cache'],old['cache'])
assert sha(d/'role.npz')=='1398b8a7440cffab172ef103ba527376a38ee61b78e399d1fea179178157f33a'
gl=np.load(d/'role.npz')['gl'];y=np.load(d/'role.npz')['y'];c=r['cost'];ap=r['ap'];N=np.bincount(y)
err=abs(ap-old['x'][:,[0,2,4],0]).max();print('AP error',err);assert err<1e-6
assert c.shape==(3,25,17100) and c.min()>=0
for l in range(25):
    assert c[:,l,gl==l].max()==0
    np.testing.assert_allclose(c[:,l].sum(1),1-ap[y==l].mean(0),atol=1e-9)
W=np.vstack([N,np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)*N]);W=W/W.sum(1,keepdims=True)
def show(name,v):
    t=W@v
    print(name,*np.round([t[0],*np.quantile(t[1:],[.025,.975])],6),int((v>0).sum()))
assert sha(d/'counterfactual-plan.md')=='c7a9ac7d57e8a53865d2514498f09a053c9f68857288ef55671723eba4589d31'
assert sha(d/'counterfactual.npz')=='f2bf791ddf2d1755890c70e94944750cb39cf0438fd94c2ea6cddfcbdfa760c8'
U=np.load(d/'counterfactual.npz');assert U['ref']==sha(src) and U['code']==sha(here.with_name('counterfactual.py')) and U['bl']==old['bl'] and np.array_equal(U['cache'],old['cache'])
q=U['ap'];G=U['groups'];assert q.shape==(14179,2,8) and ((q>=0)&(q<=1)).all()
assert np.isin(G,[1,2,4]).all() and (G==4).shape==(2,25,17100) and ((G==4)==(np.arange(25)[:,None]==gl)).all()
err=abs(q[:,:,[0,7]]-ap[:,None,:2]).max();print('endpoint error',err);assert err<1e-11
from itertools import permutations
for j in (0,1):
    print('stratified',j,'fraction H',np.mean(G[j]==1)/np.mean(G[j]!=4))
    R=np.stack([q[y==l,j].mean(0) for l in range(25)]).T*100
    t=R[7]-R[0];acc=np.zeros((3,25))
    for perm in permutations(range(3)):
        m=0
        for k in perm:
            z=m|(1<<k);acc[k]+=(R[z]-R[m])/6;m=z
    np.testing.assert_allclose(acc.sum(0),t,atol=1e-12)
    show('total',t);show('HR',R[3]-R[0]);show('HR after C',R[7]-R[4])
    for k,name in enumerate('HRC'):
        show(name+' alone',R[1<<k]-R[0]);show(name+' last',R[7]-R[7^(1<<k)])
        show(name+' shapley',acc[k]);show(name+' minus half',acc[k]-.5*t)
