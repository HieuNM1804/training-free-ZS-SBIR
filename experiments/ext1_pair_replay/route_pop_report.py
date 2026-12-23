from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'route_pop.npz';r=np.load(f);assert sha(f)=='f5206267e5cb824dfca4165ee763444b233941e803bfbc33441f43ec10389d56'
assert r['code']==sha(here.with_name('route_pop.py')) and r['ref']==sha(d/'route_race.npz')
assert np.array_equal(r['cache'],np.load(d/'route_race.npz')['cache']) and r['err']<1e-5
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];n=len(y)
x=r['x'].astype(float);I=np.arange(n);assert x.shape==(14179,2,2,4)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v,ids=I):
    l=y[ids];s=np.bincount(l,weights=v);t=(W@s)/(W@np.bincount(l));print(name,*[round(float(u),5) for u in (t[0],*np.quantile(t[1:],[.025,.975]))],int((s>0).sum()))
ref=np.load(d/'route_race.npz')['x']
assert np.array_equal(x[:,0,0,0]-x[:,0,1,0],ref[3,:,0]-ref[0,:,0])
for j in range(2):
    print('all' if j==0 else 'non-source');a,b=x[:,j].transpose(1,2,0);v=a-b
    for k,t in enumerate(['overall','old','increase','new']):
        show(t+' loss',a[k]);show(t+' recovered',b[k]);show(t+' net',v[k])
        if k:show(t+' excess',v[k]-.1*v[0])
