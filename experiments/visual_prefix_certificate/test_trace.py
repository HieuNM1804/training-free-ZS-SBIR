"""Synthetic checks on the instrumented evaluator, separate from benchmark tests."""
import numpy as np
from certificate import diagnose,sample_pairs
from prefix_certificate import certificate
rng=np.random.default_rng(42)
for n in (5,73,123,400):
    for _ in range(20):
        p=rng.random((n,52),dtype=np.float32);q=rng.random(52,dtype=np.float32)
        p/=np.linalg.norm(p,axis=1,keepdims=True);q/=np.linalg.norm(q)
        rel=(np.arange(n)%4==0);s=p@q;o=np.argsort(-s)
        stats=diagnose(q,p,o,rel,42,s);z=sample_pairs(o,rel,42)
        if z is None:assert not stats.any();continue
        a,b,w,L=z;stuck=np.array([certificate(q,p[i],p[j])[0]<0 for i,j in zip(a,b)])
        ranks=np.flatnonzero(rel[o])+1
        np.testing.assert_allclose(1-(np.arange(1,len(ranks)+1)/ranks).mean(),L)
        np.testing.assert_allclose(stats[1:3],[L*stuck.mean(),L*(stuck*w).mean()])
        assert stats[4]<=L+1e-9
print('80 vector sets, pair weights and sampled ceilings passed')
