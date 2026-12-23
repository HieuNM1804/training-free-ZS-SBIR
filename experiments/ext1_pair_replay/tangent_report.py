from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'tangent.npz';r=np.load(f);assert sha(f)=='6b12b3271f87c51645f18e25961a1729c2725e8785549c91913536e06990005d'
assert r['code']==sha(here.with_name('tangent.py')) and r['ref']==sha(d/'nullrank.npz')
z=np.load(d/'span.npz');x=r['tot'];i=z['indices'][:,0];y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id'][i];n=np.bincount(y);assert x.shape==(25,4,2,9) and (abs(x)<=n[:,None,None,None]+1e-9).all()
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v):
    t=W@v/(W@n);print(name,*[round(float(u),6) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((v>0).sum()))
assert r['cache']==z['cache'] and r['minimum']>0
for j,obs in enumerate([x[:,:,0],x[:,:,1],x.mean(2)]):
    print(j,'half or combined')
    for tag,u in [('real',obs[:,:,0]),('null',obs[:,:,1:].mean(2)),('contrast',obs[:,:,0]-obs[:,:,1:].mean(2))]:
        print(tag);a,b,c,e=u.T
        for key,v in [('own',a),('wrong',b),('class',c),('peer',e),('own-class',a-c),('own-peer',a-e)]:show(key,v)
