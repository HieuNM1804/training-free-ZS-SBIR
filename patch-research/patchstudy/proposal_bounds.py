"""One-term score intervals from two independent 32-word lists. Bounds after scoring only."""
import itertools
from direct_core import t,np

K=32
CASES=('cap','open','many')


def nominate(p):
    val,ix=p.topk(K+1,dim=1)
    assert not (val[:,K]==val[:,K-1]).any()
    return val[:,:K].contiguous(),ix[:,:K].contiguous()


def envelope(q,P,pack=None):
    # All controls are defined before reading any labels.
    a,idx=nominate(q)
    b,idp=nominate(P) if pack is None else pack
    s=q@P.T
    vals=q[:,idp]
    inc=(a[:,None,-1:]-vals).clamp_min_(0)
    high=(a[:,None,:1]-vals).masked_fill_(inc==0,0.)
    cap=inc.mul_(b)
    d=dict(cap=s+cap.amax(-1),open=s+high.mul_(b).amax(-1),many=s+cap.sum(-1))
    assert all((v>=s).all() for v in d.values())
    return dict(base=s,**d)


def literal(q,P):
    a,ix=nominate(q)
    b,ip=nominate(P)
    expected=t.zeros(len(q),len(P),4,device=q.device,dtype=t.double)
    for i,x in enumerate(q):
        for j,y in enumerate(P):
            keep=ip[j][~t.isin(ip[j],ix[i])]
            base=x@y
            gains=(a[i,-1]-x[keep])*y[keep]
            free=(a[i,0]-x[keep])*y[keep]
            expected[i,j]=base
            if len(keep):
                expected[i,j,1]+=gains.max()
                expected[i,j,2]+=free.max()
                expected[i,j,3]+=gains.sum()
    err=float((expected-t.stack(list(envelope(q,P).values()),-1)).abs().max())
    assert err<1e-11
    return err


def prefix(d,low,cut):
    # d is the optimistic binary ranking. low is the pessimistic hit count.
    n=len(d)
    hit=d[:,:cut].double()
    cs=hit.cumsum(1)
    p=(hit*cs/t.arange(1,cut+1,device=d.device)).cumsum(1)/cs.clamp_min(1)
    val=p.masked_fill((cs<low[:,None])|(hit==0),0).amax(1)
    return val*100


def small():
    # All binary label patterns with at least one relevant and one irrelevant item.
    # Enumerate all 3^4 assignments from lower, midpoint or upper per item.
    y=np.array(list(itertools.product([False,True],repeat=4))[1:-1])
    choices=np.array(list(itertools.product([0,.5,1],repeat=4)))
    rng=np.random.default_rng(42)
    count=0
    slack=0.
    for _ in range(32):
        lo=rng.integers(0,5,4)
        hi=lo+rng.integers(0,5,4)
        s=lo+choices*(hi-lo)
        test=np.take_along_axis(np.broadcast_to(y[:,None],(len(y),len(s),4)),
            np.broadcast_to((-s).argsort(1,kind='stable'),(len(y),len(s),4)),2)
        best=np.take_along_axis(y,(-np.where(y,hi,lo)).argsort(1,kind='stable'),1)
        worst=np.take_along_axis(y,(-np.where(y,lo,hi)).argsort(1,kind='stable'),1)
        assert np.all(test.cumsum(2)<=best[:,None].cumsum(2))
        assert np.all(test.cumsum(2)>=worst[:,None].cumsum(2))
        for k in range(1,5):
            a=test[:,:,:k]
            cs=a.cumsum(2)
            ap=(a*cs/np.arange(1,k+1)).sum(2)/cs[:,:,-1].clip(min=1)
            u=prefix(t.tensor(best),t.tensor(worst[:,:k].sum(1)),k).numpy()/100
            assert np.all(ap<=u[:,None]+1.e-10)
            if k==4:assert np.allclose(ap.max(1),u)
            count+=ap.size
            slack=max(slack,float((u-ap.max(1)).max()))
    return dict(tests=count,largest_slack=slack)
