from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay';sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=d/'spatial.npz';r=np.load(f);ref=d/'assignment.npz'
assert sha(f)=='606408b84ecb1510f74db9f0514f73d724d9d2284e2133a84e9146b19588b575' and sha(d/'spatial-plan.md')=='4d4cf0cd8382120a1fe338d3fa34d705ddca7373b7e7186fc97269395a39c6f7'
assert r['code']==sha(here.with_name('spatial.py')) and r['ref']==sha(ref) and np.array_equal(r['cache'],np.load(ref)['cache'])
y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id'];W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(k,v):print(k,*np.round([v[0],*np.nanquantile(v[1:],[.025,.975])],5))
def report(z):
    m,mo,b,bo,t,to=z
    for k,v in zip(['M','Mfree','B','Bfree','R','Rfree','R-B','R-Rfree','R-M'],[*z,t-b,t-to,t-m]):show(k,v)
a=r['pair'];np.testing.assert_allclose(a[:,0],np.load(ref)['x'][3,:,4,:].diagonal()/9900,atol=1e-9)
v=a.T@W.T/W.sum(1)*100;print('assignment');show('base',v[0]);report(v[1:]);show('R-base',v[5]-v[0])
for j in range(2):
    x=r['x'][:,j];ok=x[:,0]>0;print('class',j,ok.sum(),int(x[:,0].sum()))
    z=x[ok,7:]/x[ok,:1];u=y[ok];report(np.stack([(W@np.bincount(u,weights=t))/(W@np.bincount(u))*100 for t in z.T]))
    s=r['src'][:,j];print('source',j,int(s[:,0].sum()));w=W@s[:,0];report(np.divide(s[:,7:].T@W.T*100,w,out=np.full((6,len(w)),np.nan),where=w>0))
