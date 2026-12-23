from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'signnull.npz';R=np.load(f)
assert sha(f)=='f06951b7c7a7afea857c39794df981ce92564741eadea0964ae4172bd2b2a72b'
assert R['code']==sha(here.with_name('signnull.py')) and R['ref']==sha(d/'head_pairs.npz')
assert np.array_equal(R['cache'],np.load(d/'head_pairs.npz')['cache']) and R['cache'][0]==np.load(d/'paired_choice.npz')['cache']
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(k,v):print(k,*[round(float(x),8) for x in [v[0],*np.quantile(v[1:],[.025,.975])]])
for j in range(2):
    vals=[]
    for role,l in [('sketch',z['class_id']),('photo',z['photo_class'])]:
        a=R[role][:,j];ok=a[:,0]>0;print(role,j,ok.sum(),int(a[:,0].sum()))
        y=l[ok];t=a[ok,1:]/a[ok,:1];assert np.isfinite(t).all() and (t[:,3:]<=1).all() and (t[:,3:]>=0).all()
        u=np.stack([(W@np.bincount(y,weights=x))/(W@np.bincount(y)) for x in t.T]);vals.append(u)
        show('log D',u[0]);show('win',u[3]);show('win minus half',u[3]-.5)
        show('vs H',u[0]-u[1]);show('vs QR',u[0]-u[2])
    show('directional contrast',vals[0][3]-vals[1][3])
