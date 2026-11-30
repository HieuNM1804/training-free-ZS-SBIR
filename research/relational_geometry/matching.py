import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)

def graph(x):
    a=normalize(x)@normalize(x).T;np.fill_diagonal(a,0.)
    assert np.allclose(a,a.T) and np.isfinite(a).all()
    return a

def spectral(a,b):
    ea,ua=np.linalg.eigh(a);eb,ub=np.linalg.eigh(b)
    affinity=np.abs(ua[:,::-1])@np.abs(ub[:,::-1]).T
    r,c=linear_sum_assignment(affinity,maximize=True);assert np.array_equal(r,np.arange(len(a)))
    return c,dict(min_gap_query=float(np.diff(ea).min()),min_gap_gallery=float(np.diff(eb).min())),affinity

def assess(x,y):
    a,b=graph(x),graph(y);n=len(a);c,gaps,affinity=spectral(a,b)
    _,direct=linear_sum_assignment(normalize(x)@normalize(y).T,maximize=True)
    ix=np.triu_indices(n,1);av=a[ix];bv=b[ix]
    pearson=float(np.corrcoef(av,bv)[0,1]);rng=np.random.default_rng(137)
    null=np.array([np.corrcoef(av,b[np.ix_(p,p)][ix])[0,1] for p in [rng.permutation(n) for _ in range(1000)]])
    report=dict(spectral_accuracy=float((c==np.arange(n)).mean()),direct_accuracy=float((direct==np.arange(n)).mean()),edge_pearson=pearson,edge_spearman=float(spearmanr(av,bv).statistic),permutation_p=(1+int((null>=pearson).sum()))/1001,identity_residual=float(np.linalg.norm(a-b)),spectral_residual=float(np.linalg.norm(a-b[np.ix_(c,c)])),**gaps)
    return report,dict(query=x,gallery=y,query_graph=a,gallery_graph=b,spectral_assignment=c,direct_assignment=direct,affinity=affinity,permutation_null=null)

def fixture():
    rng=np.random.default_rng(42);a=rng.normal(size=(6,6));a=(a+a.T)/2;np.fill_diagonal(a,0)
    p=rng.permutation(6);b=a[np.ix_(p,p)];c,gaps,affinity=spectral(a,b)
    assert np.array_equal(c,np.argsort(p)),(p,c)
    optimum=max(sum(affinity[i,v] for i,v in enumerate(perm)) for perm in itertools.permutations(range(6)))
    error=abs(affinity[np.arange(6),c].sum()-optimum);assert error<1e-12
    residual=float(np.linalg.norm(a-b[np.ix_(c,c)]));assert residual==0
    return dict(permutation_recovered=True,exhaustive_assignment_error=error,graph_residual=residual,gaps=gaps)
