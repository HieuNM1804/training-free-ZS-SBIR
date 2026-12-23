"""Wrong-class AP cost on two frozen systems. No tuning or score correction."""
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay';z=np.load(D.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];g=z['photo_class'];m=np.load(D/'jrank.npz');names=m['names'];h=np.load(D/'hub.npz');f=np.load(D/'rivals.npz')['x'][2];a=m['groups'].sum(1,dtype=float)
def agg(v):return np.stack([v[y==i].mean(0) for i in range(25)])
F=agg(f);G=np.stack([h['cost'][2,:,g==i].sum(0) for i in range(25)],1);Dlt=agg(a)
assert (F.diagonal()==0).all() and (G.diagonal()==0).all()
for raw,v in ((F,z['ap_p'][:,0]),(G,h['ap'][:,2])):
    err=abs(raw.sum(1)+agg(v.astype(float))-1);print('class reconstruction',err.max());assert err.max()<1e-5
print('tie delta',abs(f.sum(1)+m['aps'][:,0]-1).max())
def elsewhere(v):return (v.sum(0)-v)/23
def rows(v):return v[~np.eye(25,dtype=bool)].reshape(25,24)
def corr(u,v):
    def scale(z):
        x=rows(z);x=x-x.mean(1,keepdims=True);return x/np.linalg.norm(x,axis=1,keepdims=True)
    return (scale(u)*scale(v)).sum(1)
def desc(n,x):print(n,'%.6f %d/25 median %.6f omit-one-mean [%.6f, %.6f]'%(x.mean(),(x>0).sum(),np.median(x),(x.sum()-x.max())/24,(x.sum()-x.min())/24))
for scale in [1,np.bincount(g)]:
    print('class' if isinstance(scale,int) else 'per-photo')
    for n,L in [('Fixed',F),('Gram',G)]:
        x=L/scale;desc(n+' repeat',corr(x,elsewhere(x)));desc(n+' versus extra cost',corr(-Dlt/scale,elsewhere(x)))
    desc('fixed predicts gram',corr(G/scale,elsewhere(F/scale)))
    desc('gram improvement vs fixed',corr((F-G)/scale,elsewhere(F/scale)))
for k in np.argsort(-F.sum(0)):print(names[k],*(round(float(t[:,k].mean()*100),5) for t in (F,G,-Dlt)))
