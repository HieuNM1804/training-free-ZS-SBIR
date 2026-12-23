from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'occupancy.npz';R=np.load(f)
assert sha(f)=='747613c5b106f572404e9e7b5fe3c3c49829f5088372e3820e52a5afc3b49219'
assert R['code']==sha(here.with_name('occupancy.py')) and R['ref']==sha(d/'head_pairs.npz')
assert R['err']<1e-5 and R['cache'][0]==np.load(d/'paired_choice.npz')['cache']
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(k,v):print(k,*[round(float(x),8) for x in [v[0],*np.quantile(v[1:],[.025,.975])]])
for j in range(2):
    vals=[]
    for role,l in [('sketch',z['class_id']),('photo',z['photo_class'])]:
        a=R[role][:,j];ok=a[:,0]>0;print(role,j,ok.sum(),int(a[:,0].sum()))
        ctrl=np.load(d/'head_pairs.npz')[role][:,j]
        assert np.allclose(a[:,[0,1,7]],ctrl[:,[0,1,7]])
        t=a[ok,1:]/a[ok,:1];assert np.max(abs(t[:,0]-t[:,1]-t[:,2]-t[:,3]))<1e-9
        y=l[ok];u=np.stack([(W@np.bincount(y,weights=x))/(W@np.bincount(y)) for x in t.T]);vals.append(u)
        for tag,v in zip(['T','head','res','cross','V','B','win T','win head','win res','win cross','win V','win B'],u):show(tag,v)
        show('V minus T win',u[10]-u[6]);show('V minus B win',u[10]-u[11]);show('head minus T win',u[7]-u[6])
    show('directional contrast',vals[0][10]-vals[1][10])
