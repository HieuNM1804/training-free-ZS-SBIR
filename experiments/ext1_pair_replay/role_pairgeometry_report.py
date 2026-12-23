"""Class-pair contrast and shared-domain contribution, post hoc only."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
f=np.load(d/'role_geometry.npz');G=f['gram'].reshape(3,3,50,50)
assert f['code']==sha256(p.with_name('role_geometry.py').read_bytes()).hexdigest()
assert G.shape==(3,3,50,50) and np.linalg.eigvalsh(G).min()>-1e-8
I,J=np.triu_indices(25,1);assert len(I)==300
w=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
W=w[:,I]*w[:,J];W=np.vstack([np.ones(300),W]);W/=W.sum(1,keepdims=True)
def summarize(g):
    a,b=g[:25,:25],g[25:,25:];x=g[:25,25:]
    A,B,C,D=x[I,I],x[J,J],x[I,J],x[J,I]
    m=.5*(A+B-C-D);v=.5*(A-B-C+D)
    np.testing.assert_allclose(m+v,A-C,atol=1e-12)
    np.testing.assert_allclose(m-v,B-D,atol=1e-12)
    norm=.5*(b[I,I]-b[J,J]);pair=x-b
    shared=((pair[:,I]-pair[:,J]).sum(0)-2*(v-norm))/23
    other=np.arange(25)[:,None];keep=(other!=I)&(other!=J)
    np.testing.assert_allclose(shared,((pair[:,I]-pair[:,J])*keep).sum(0)/23,atol=1e-12)
    res=v-norm-shared;power=W@(v*v);total=W@m
    def win(t):return 50*((m+t>0).astype(float)+(m-t>0).astype(float))
    def risk(t):return (W@(t*t))/power
    parts=[W@win(t) for t in [v,v-shared,v-norm,res]]
    return np.column_stack([total,(W@(m>0))*100,power**.5/total,*parts,
        1-risk(v-shared),1-risk(v-norm),1-risk(res),*[W@(u*v)/power for u in (norm,shared,res)]])
def fmt(t):return '%.5f [%.5f,%.5f]'%(t[0],*np.quantile(t[1:],[.025,.975]))
print('contrast | positive contrast | rms asym / contrast | win original, remove shared, remove norm, remove both | fraction energy removed shared, norm, both | cov shares norm, shared, residual')
idx=np.r_[25:50,0:25]
for k,name in enumerate(['CLS','logit','z']):
    for order in [np.arange(50),idx]:
        print(name,'photo candidates' if order[0]==0 else 'sketch candidates')
        t=[]
        for stage in [1,2]:
            x=summarize(G[stage,k][np.ix_(order,order)])
            np.testing.assert_allclose(x[:,10:].sum(1),1,atol=1e-10)
            print(stage,np.round(x[0],6));t.append(x)
        print('final shared, norm, combined removals',' '.join(fmt(x[:,i]) for i in [7,8,9]))
        print('MLP delta ratio,win,shared share',' '.join(fmt((t[1]-t[0])[:,i]) for i in [2,3,11]))
