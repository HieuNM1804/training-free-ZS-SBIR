"""Independent CPU controls on synthetic score tables and repeated source IDs only."""
import numpy as np
import torch
from itertools import permutations
from . import route_factor as rf,route_offset as ro,route_mediated_ap as am

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    rng=np.random.default_rng(42)
    # With a single true and a single false photo, only NF ranks the false one first.
    v=torch.tensor([1.,4.,-1.,2.],dtype=torch.double)
    A=torch.stack((v,torch.zeros_like(v)),1)[:,None,:]
    t=torch.tensor([[True,False]])
    assert not rf.contrast(A).any()
    assert rf.contrast(rf.ap(A,t)).item()==.5
    # Additive projection vs independent ordinary least squares for all scores.
    X=rng.normal(size=(4,101,67))
    X[:,:,:5]=np.round(X[:,:,:5],0)
    J=np.array([[1,i,j] for j in (0,1) for i in (0,1)])
    U=(J@np.linalg.lstsq(J,X.reshape(4,-1),rcond=None)[0]).reshape(X.shape)
    x=torch.from_numpy(X)
    torch.testing.assert_close(rf.remove(x),torch.from_numpy(U),atol=1.e-12,rtol=0)
    labels=rng.random(size=X.shape[1:])<.2
    assert labels.any(1).all()
    def simple(row,positive):
        good=positive[np.argsort(-row,kind='stable')]
        return (np.arange(1,good.sum()+1)/(np.where(good)[0]+1)).mean()
    expect=np.array([[simple(row,p) for row,p in zip(a,labels)] for a in X])
    t=torch.from_numpy(labels)
    np.testing.assert_allclose(rf.ap(x,t).numpy(),expect,rtol=0,atol=1.e-13)
    for j in range(4):np.testing.assert_allclose(ro.ap(x[j],t).numpy(),expect[j],rtol=0,atol=1.e-13)
    print('Additive margins can give AP interaction 0.5. Projection matches 6767 least squares fits and both AP routines match 404 rankings.')
    # Negative interaction of the marginal normalizer has to be removed with its sign.
    mu=torch.rand(103,dtype=torch.double,generator=torch.Generator().manual_seed(42));mu/=mu.sum()
    L=torch.from_numpy(rng.normal(size=(4,19,103)))
    M=torch.from_numpy(rng.normal(size=(4,32,103)))
    def z(v):return (v+mu.log()).softmax(2)*(mu.min()/mu).sqrt()
    def norm(v):return (v+mu.log()).logsumexp(-1)
    s=(z(L)@z(M).mT).log()
    q=-norm(L)[:,:,None];g=-norm(M)[:,None,:];joint=norm(L[:,:,None,:]+M[:,None,:,:])
    for a,b in [(s,joint+g+q),(s-rf.interaction(g),joint+rf.remove(g)+q),
                (rf.remove(s)+rf.interaction(g),rf.remove(joint)+g+rf.remove(q))]:
        torch.testing.assert_close(a,b+mu.min().log(),rtol=0,atol=1.e-12)
    print('608 joint partition and signed marginal identities OK.')
    # Source means are equal weighted within each synthetic class, not across all redraws.
    y=torch.arange(25).repeat_interleave(100)
    s=np.repeat(np.arange(len(y)),rng.integers(1,7,len(y)));rng.shuffle(s)
    f=torch.from_numpy(np.exp(rng.normal(size=(len(s),7))))
    for log in (False,True):
        b,j=ro.reference(f,torch.from_numpy(s),y,log)
        z0=f.log() if log else f
        m=np.stack([z0.numpy()[s==ix].mean(0) for ix in range(len(y))])
        for idx in rng.integers(len(s),size=32):
            test=np.stack([m[(y.numpy()==a)&(np.arange(len(y))!=s[idx])].mean(0) for a in range(25)]).mean(0)
            np.testing.assert_allclose(b[j[idx]].numpy(),test,atol=1.e-12,rtol=0)
    print('64 independent source exclusions with unequal redraw counts OK.')
    # Exact within-source and within-class permutation expectations on toy rows.
    g=np.arange(25).repeat(2);s=np.array([0,1,0,1,1,2,2,3,4])
    a=rng.random((4,len(s),4));e=am.effects(a,g,s)
    n,h,b,y=a[:,:,0];D=(h-n+y-b)/2;M=(b-n+y-h)/2
    for col,k in enumerate([g[s],s],6):
        expected=np.zeros(25)
        for u in np.unique(k):
            j=np.where(k==u)[0]
            expected[g[s[j[0]]]]+=np.mean([D[j]@M[list(p)] for p in permutations(j)])
        np.testing.assert_allclose(e[:,col],expected,atol=1.e-12,rtol=0)
    print('Within-class and within-source exact permutation controls OK.')

if __name__=='__main__':check()
