"""Post-hoc source-photo vs redraw contrasts. Must preserve the original error weights."""
from pathlib import Path
import numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
x=np.load(d/'matched.npz')['table'][:,:4]
y=np.load(d/'rank-diagnostic.npz')['table'][:,:4]
np.testing.assert_allclose(x[:,:,0,0],y[:,:,0],atol=1e-8)
np.testing.assert_allclose(x[:,:,1,0],y[:,:,3],atol=1e-8)
boot=np.random.default_rng(42).multinomial(25,np.full(25,1/25),5000)
weights=np.vstack([np.ones((1,25)),boot,1-np.eye(25)])
def fmt(v):
    lo,hi=np.quantile(v[1:5001],[.025,.975]);loo=v[-25:]
    return f'{v[0]:+.5f} [{lo:+.5f}, {hi:+.5f}] omit one [{loo.min():+.5f}, {loo.max():+.5f}]'
for k,sub in enumerate(['all','near'],1):
    print(sub)
    def est(ids,col=2):
        a=x[:,ids,k].sum(axis=1)
        return weights@a[:,col]/(weights@a[:,0])
    for ids in [(0,1),(2,3)]:
        print('ABCD'[ids[0]]+'ABCD'[ids[1]],'coverage',x[:,ids,k,0].sum()/x[:,ids,0,0].sum(),fmt(est(ids)))
    for col in [1,2,3,4,5]:
        a,b,c,e=[est([i],col) for i in range(4)]
        print(['','raw','matched','above','below','any'][col], 'photo',fmt((c-b+e-a)/2),'redraw',fmt((b-a+c-e)/2))
    for i,j in [(3,0),(2,1),(1,0),(2,3)]:
        print('ABCD'[i]+'-'+'ABCD'[j],fmt(est([i])-est([j])))
