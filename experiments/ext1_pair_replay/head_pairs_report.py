from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'head_pairs.npz';R=np.load(f)
assert sha(f)=='94165f22a5736dd1b825227bfb2e0d313390f081a64a3a5a9705f10301f3fdab'
assert R['code']==sha(here.with_name('head_pairs.py')) and R['ref']==sha(d/'domain_swap.npz')
assert R['err']<1e-5 and R['cache'][0]==np.load(d/'paired_choice.npz')['cache']
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(k,v):print(k,*[round(float(x),8) for x in [v[0],*np.quantile(v[1:],[.025,.975])]])
for j in range(2):
    vals=[]
    for role,l in [('sketch',z['class_id']),('photo',z['photo_class'])]:
        a=R[role][:,j];ok=a[:,0]>0;print(role,j,ok.sum(),int(a[:,0].sum()))
        t=a[ok,1:]/a[ok,:1];assert np.max(abs(t[:,0]-t[:,1]-t[:,2]))<1e-9
        assert np.max(abs(t[:,2]-t[:,3]-t[:,4]))<1e-9
        y=l[ok];u=np.stack([(W@np.bincount(y,weights=x))/(W@np.bincount(y)) for x in t.T]);vals.append(u)
        for tag,v in zip(['T','D','X','O','residual','negative','win T','win D','win X','win O','win residual','win negative'],u):show(tag,v)
        show('X minus T win',u[8]-u[6])
    show('directional contrast',vals[0][4]-vals[1][4])
