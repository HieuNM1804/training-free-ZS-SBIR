"""Paired decomposition of panel sensitivity, native post-MLP z, Ext-1."""
import contextlib, io
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    from experiments.ext1_pair_replay.role_conditioned_report import X,z0,panel,n,idx,w

def effects(z):
    a=z[1,1+panel,idx]
    others=(z[1,1:,idx].sum(1)-a)/7
    return others-a

def stats(tag,Y,v,W):
    lo,hi=np.quantile((W@Y)/(W@v)[:,None],[.025,.975],axis=0)
    print(tag,' '.join('%.5f [%.5f, %.5f] %d'%j for j in zip(Y.sum(0)/v.sum(),lo,hi,(Y>0).sum(0))))

B=effects(z0);R=effects(X);D=B-R;v=n[idx]
assert (w@B>0).all()
print('24 classes: fixed, normalization contraction, remaining, contraction minus remaining')
for k,t in [('fixed',B),('restored',D),('residual',R),('dominance',D-R)]:stats(k,t,v,w)
print('ratio of sums and paired quantile interval',np.round(D.sum(0)/B.sum(0),6),np.round(np.quantile((w@D)/(w@B),[.025,.975],axis=0),6))
print('unconditional, equal weight over all eight masks for each query')
w25=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
full=X[1,0];base=z0[1,1:].mean(0);renorm=X[1,1:].mean(0)
for k,t in [('fixed',full-base),('restored',renorm-base),('residual',full-renorm),('dominance',2*renorm-base-full)]:stats(k,t,n,w25)
print('distribution over masks omitted, both depths')
for k,t in [('fixed',full-z0[1,1:]),('restored',X[1,1:]-z0[1,1:]),('residual',full-X[1,1:])]:
    vals=t.sum(1)/n.sum();print(k,np.round(vals,4))
