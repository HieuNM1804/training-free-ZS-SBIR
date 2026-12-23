"""Interactions at fixed final K and leave-source-out specificity controls."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'corners.npz'
assert sha(f)=='03cc3ce1539f0e6566f646ad98900bb08963157a688f5db4d124276e077e5820'
r=np.load(f);assert r['code']==sha(here.with_name('corners.py')) and r['ref']==sha(d/'readgate.npz')
x=r['x'];assert np.isfinite(x).all() and x.shape==(4,14179,25,2)
np.testing.assert_allclose(x[:3,:,:,0],np.load(d/'rivals.npz')['x'],rtol=0,atol=1e-12)
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];s=z['source_id'];I=np.arange(len(y));assert np.all(x[:,I,y]==0) and x.min()>=0
print('sha',sha(f));B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);W=np.vstack([np.ones(25),B]);M=W@np.bincount(y)
def show(tag,v):
    u=W@np.bincount(y,v)/M
    print(tag,*[round(float(w),5) for w in (u[0],*np.quantile(u[1:],[.025,.975]))])

def select(t):
    src=np.zeros((s.max()+1,25));cls=np.zeros((25,25));np.add.at(src,s,t);np.add.at(cls,y,t)
    h=cls[y]-src[s];h[I,y]=-np.inf;return h.argmax(1)
for k,name in enumerate(['AP','pair accuracy']):
    print(name);rows=x[:,:,:,k]*100;A,B1,C,D=rows
    for i,label in enumerate(['01','10','11','00']):show(label,100-rows[i].sum(1))
    show('interaction',(-C+A+B1-D).sum(1))
    for side,old,oth in [('sketch',A,B1),('photo',B1,A)]:
        print(side,'loss vs old');diff=C-old
        v=diff[I,select(diff)];w=diff[I,select(old)];t=diff[I,select(C-oth)]
        for tag,vec in [('delta',v),('initial',w),('other side',t),('delta-initial',v-w),('other-initial',t-w),('other-chance',t-diff.sum(1)/24)]:show(tag,vec)
