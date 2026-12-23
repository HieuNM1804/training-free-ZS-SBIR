from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'route_rank.npz';r=np.load(f);assert sha(f)=='d888676dee67da1d2608707a1bdcdcefa7b874005ed47417d938d6e47a5aac61'
assert r['code']==sha(here.with_name('route_rank.py')) and r['ref']==sha(d/'route_site.npz')
assert np.array_equal(r['cache'],np.load(d/'route_site.npz')['cache']) and r['err']<1e-5
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];n=len(y)
x=r['x'].astype(float);I=np.arange(n);assert x.shape==(5,14179,4)
e=abs(x[-1,:,:2]-z['ap_p']);print('max reference error',e.max(0));assert e.max()<1e-6
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v,ids=I):
    l=y[ids];s=np.bincount(l,weights=v);t=100*(W@s)/(W@np.bincount(l));print(name,*[round(float(u),5) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((s>0).sum()))
uu,mm,ma,am,aa=x
for label,u in zip(['uu','mm','ma','am','aa','aa-ma','aa-am','aa-mm','interaction'],[*x,aa-ma,aa-am,aa-mm,aa-am-ma+mm]):
    print(label)
    for tag,m in zip(['AP','P@100','source@10','100*margin'],u.T):show(tag,m)
