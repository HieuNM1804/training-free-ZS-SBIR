from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'assignment.npz';r=np.load(f);assert sha(f)=='8c1fcee160af21569f89d8d5dc668dc07202c9ee63f231071a14daddc832e5ce'
assert r['code']==sha(here.with_name('assignment.py')) and r['ref']==sha(d/'route_race.npz')
assert np.array_equal(r['cache'],np.load(d/'route_race.npz')['cache']) and r['err']<1e-5
x=r['x'].transpose(0,2,1,3);assert x.shape==(4,7,25,25)
assert np.allclose(x[:,0],10000-100*np.eye(25)) and np.allclose(x[:,2],(x[:,1]+x[:,1].transpose(0,2,1))/2)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for same in (True,False):
    print('within' if same else 'across')
    if same:vals=x.diagonal(axis1=2,axis2=3)@W.T
    else:vals=np.einsum('bcij,ki,kj->bck',x*(1-np.eye(25)),W,W,optimize=True)
    stats=100*vals[:,1:]/vals[:,:1]
    assert np.allclose(stats[:,0],stats[:,1]);assert np.allclose(x[:,4],x[:,4].transpose(0,2,1))
    for k,name in enumerate(['margin','margin2','single','pair','asym2','sym2']):
        if k==1:continue
        mm,ma,am,aa=stats[:,k];print(name,'mm ma am aa',stats[:,k,0].round(6))
        for tag,t in [('aa-mm',aa-mm),('interaction',aa+mm-ma-am)]:
            print(tag,np.round([t[0],*np.quantile(t[1:],[.025,.975])],6))
