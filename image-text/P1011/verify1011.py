from pathlib import Path as P
import ast,itertools,math,numpy as np
s=P('p1011.py').read_text();fn=next(f for f in ast.parse(s).body if isinstance(f,ast.FunctionDef) and f.name=='bound');exec(ast.get_source_segment(s,fn))
rng=np.random.default_rng(42);cases=0
for N in range(2,9):
 for rep in range(16):
  s=rng.choice(np.array([1e-12,1e-8,.01,.0102,.0106,.021,.0331,.5,.7],dtype='f4'),N);z=(s+1)*.5;mask=np.arange(N)<rng.integers(1,N);n=mask.sum();u,v=(np.sort(s[m].astype(float))[::-1]for m in (mask,~mask));U,V=(np.sort(z[m])[::-1]for m in (mask,~mask));i=np.arange(1,n+1)
  for e in [0,.05,np.log(2),np.log(10)]:
   force=(v[:,None]>u[None]*np.exp(e))&(V[:,None]>U[None]);ban=(v[:,None]<u[None]*np.exp(-e))&(V[:,None]<U[None]);ranks=[]
   for p in itertools.combinations(range(1,N+1),n):
    order=np.arange(N-n)[:,None]<(np.array(p)-i)[None,:]
    if not ((force&~order)|(ban&order)).any():ranks.append(p)
   R=np.array(ranks)
   for cut in range(1,N+1):
    h=mask[np.argsort(-z)[:cut]].sum();a=bound(s,z,mask,h,e);H=(R<=cut).sum(1);A=((R<=cut)*(i/R)).sum(1)/H.clip(min=1);assert np.allclose(a[:5],[A.max(),A[H>=h].max(),A[H==H.max()].max(),H.min(),H.max()],rtol=0,atol=1e-12);cases+=1
print('verified',cases)
