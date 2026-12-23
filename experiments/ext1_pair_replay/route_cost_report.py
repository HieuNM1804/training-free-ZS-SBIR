from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'route_cost.npz';r=np.load(f);assert sha(f)=='b7e05fc79d4fc11086a1d96bb7bf34cdecae430e8db914a16cff1e12cedbfa3a'
assert r['code']==sha(here.with_name('route_cost.py')) and r['ref']==sha(d/'route_pop.npz')
assert np.array_equal(r['cache'],np.load(d/'route_pop.npz')['cache']) and r['err']<1e-5
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];n=len(y)
x=r['x'].astype(float);I=np.arange(n);assert x.shape==(2,14179,2,2,4)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v,ids=I):
    l=y[ids];s=np.bincount(l,weights=v);t=100*(W@s)/(W@np.bincount(l));print(name,*[round(float(u),5) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((s>0).sum()))
ref=np.load(d/'route_rank.npz')['x'][[1,4],:,0]
err=abs(x[:,:,:,0,0]+ref[:,:,None]-1)
print('AP error',err.max(),err.mean());assert err.max()<1e-6
assert np.allclose(x[:,:,0,0,0],x[:,:,1,0,0])
for j in range(2):
    print('all' if j==0 else 'non-source');pos,neg=(x[1,:,:,j]-x[0,:,:,j]).transpose(1,2,0)
    for k,t in enumerate(['overall','increase','decrease','old']):
        show(t+' positive',pos[k]);show(t+' negative',neg[k]);show(t+' both',(pos[k]+neg[k])/2)
        if k:show(t+' excess negative',neg[k]-.1*neg[0])
