"""Joint class support over ranking depths. No fitting and no alternate data splits."""
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'


def audit(delta,n):
    """Paired AP differences summed within class, one column per cutoff, in points."""
    assert delta.shape==(len(n),2) and np.all(n>0) and np.isfinite(delta).all()
    x=delta/n[:,None]
    wins=(x>0).sum(axis=1)
    breadth=[int((wins==i).sum()) for i in (2,1,0)]
    worst=np.sort(x,axis=0).cumsum(0)/np.arange(1,len(n)+1)[:,None]
    # For a statement required at both depths, the worst subset can be found for each depth separately.
    positive=np.flatnonzero(worst.min(1)>0)
    k=int(positive[0]+1) if positive.size else None
    assert np.all(np.diff(worst,axis=0)>-1e-10)
    assert np.allclose(worst[-1],x.mean(0))
    return breadth,k,worst


def report():
    print('pair | both, one, neither | min k guaranteeing both positive | worst over any 20 classes all and @200')
    for key,names,pairs in [('metricshift',['B1','W0','product','U','h','z'],[(5,i) for i in range(5)]),
                            ('visualdepth',['G','C','R'],[(1,0),(2,0),(2,1)])]:
        f=np.load(D/('role_'+key+'.npz'));n=f['n'];s=f['sums'][:,:,[0,2]]
        assert len(n)==25 and n.sum()==14179 and np.max(f['err'])<1e-6
        if key=='metricshift':assert list(f['tags'])==names
        for u,b in pairs:
            counts,k,w=audit(100*(s[u]-s[b]),n)
            print(names[u]+'-'+names[b],*counts,k,'%.6f %.6f'%tuple(w[19]))


if __name__=='__main__':
    from itertools import combinations
    rng=np.random.default_rng(42)
    for _ in range(30):
        n=rng.integers(1,10,7);a=rng.normal(size=(7,2));_,_,w=audit(a,n)
        for k in range(1,len(n)+1):
            z=(a/n[:,None])[np.array(list(combinations(range(len(n)),k)))]
            np.testing.assert_allclose(z.mean(1).min(0),w[k-1],atol=1e-12)
    report()
