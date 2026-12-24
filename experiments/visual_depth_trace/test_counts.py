"""Toy observation vectors, no benchmark input."""
import numpy as np
from path_pairs import trace
rng=np.random.default_rng(42)
for n in (5,32,123):
 for ties in (False,True):
    rel=np.arange(n)%3==1
    score=rng.normal(size=(16,n)).astype(np.float32)
    if ties:score=score.round(0)
    order=(-score).argsort(1); r=order.argsort(1)+1
    t=trace(score,rel,score,r,order[1]).sum(0)
    a,b=np.meshgrid(np.where(rel)[0],np.where(~rel)[0],indexing='ij')
    a=a.flatten();b=b.flatten()
    err=r[:,a]>r[:,b];common=err[[1,2,6]].all(0);strict=score[:,a]<score[:,b];bad=strict[[1,2,6]].all(0);persist=bad&strict[[3,4,5]].all(0)
    w=1/(r[1,a]*rel.sum())
    for j,m in enumerate((err[1],common,bad,persist)):
        np.testing.assert_allclose(t[0,2*j:2*j+2],[m.sum(),w[m].sum()])
    for j,m in enumerate((bad,persist)):
        np.testing.assert_allclose(t[1+j*16:17+j*16,1],((score[:,a]>score[:,b])*w*m).sum(1))
        np.testing.assert_allclose(t[1+j*16:17+j*16,7],((~err)*w*m).sum(1))
print('toy checks passed')
