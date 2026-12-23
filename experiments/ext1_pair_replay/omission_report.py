from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'omission-plan.md')=='ef6feb4058d6219ed85d85bc61fec6143817220d1a80ed41383559b00baed5ac'
a=np.load(d/'omission.npz');b=np.load(d/'single_ray.npz');x=a['x'].astype(float);z=b['x']*100;y=np.load(d/'word_collision.npz')['y'];I=np.arange(len(y))
assert a['cache']==b['cache'] and a['code']==sha(p.with_name('omission.py')) and x.shape==(14179,4,49) and np.isfinite(x).all() and a['err']<1e-8
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(key,v,h=y>=0):
 n=np.bincount(y[h],minlength=25);t=np.bincount(y[h],v[h],minlength=25);ci=np.quantile((w@t)/(w@n),[.025,.975]);print(key,n.sum(),'%.6f [%.6f %.6f] %d/%d'%(v[h].mean(),*ci,(t>0).sum(),(n>0).sum()))
R,A,E,L=x.transpose(1,0,2);L=L*100;C=np.load(d/'ray_angle.npz')['x'][:,49:];fix=z[:,49:98];ap=z[:,147:196];print(a['gpu'],a['err']);show('minRiskAP',ap[I,R.argmin(1)]);show('minRisk-F',ap[I,R.argmin(1)]-z[:,197])
i,j=np.triu_indices(49,k=1);r,u=np.where((abs(fix[:,i]-fix[:,j])<=.1)&(abs(C[:,i]-C[:,j])<=.01));l,g=i[u],j[u]
for good in [r>=0,(E[r,l]>0)&(E[r,g]>0)]:
 print('pairs',good.sum())
 for lab,v in [('risk',-R),('near',C),('attention',A)]:
    signs=np.sign(v[r,l]-v[r,g])*good;n=np.bincount(r,abs(signs),minlength=len(y));h=n>0
    for name,t in [('new reduction',-L),('AP',ap),('fix',fix)]:
        vv=np.bincount(r,signs*(t[r,l]-t[r,g]),minlength=len(y))/np.maximum(n,1);show(lab+' '+name,vv,h)
