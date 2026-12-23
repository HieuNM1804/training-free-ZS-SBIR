"""Ext-1. Can other query classes predict which negative classes gain?"""
from pathlib import Path
import hashlib,numpy as np
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay';f=d/'jrank.npz'
assert hashlib.sha256(f.read_bytes()).hexdigest()=='4ef9e162644678235cc64fbeb9f181246d8049c746ee69fabe2218f431d76f00'
r=np.load(f);y=r['y'];a=r['groups'].sum(1,dtype=float)*100
v=np.stack([a[y==k].mean(0) for k in range(25)]);assert not v.diagonal().any()
assert abs(v.sum(1)@np.bincount(y)/len(y)+1.624645)<1e-5
n=np.bincount(np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['photo_class'])
def statistic(m):
    ok=~np.eye(25,dtype=bool);held=m[ok].reshape(25,24);other=((m.sum(0)-m)/23)[ok].reshape(25,24)
    def center(t):return t-t.mean(1,keepdims=True)
    def unit(t):return t/np.linalg.norm(t,axis=1,keepdims=True)
    corr=(unit(center(held))*unit(center(other))).sum(1);hit=(held*other>0).mean(1)
    return corr,hit
rng=np.random.default_rng(42);valid=~np.eye(25,dtype=bool)
for name,m in [('class',v),('per photo',v/n)]:
    cor,agree=statistic(m);print(name,'r, positive rows, sign',round(cor.mean(),6),int(sum(cor>0)),round(agree.mean(),6))
    null=[];b=m.copy()
    for _ in range(5000):
        b[valid]=rng.permuted(m[valid].reshape(25,24),axis=1).ravel();null.append(statistic(b)[0].mean())
    print('row permutation',np.round(np.percentile(null,[2.5,97.5]),6),round((1+np.sum(null>=cor.mean()))/5001,6))
for j in np.argsort(v.mean(0)):
    loss=np.maximum(-v[:,j],0);print(r['names'][j],(loss>0).sum(),'worst',r['names'][loss.argmax()],'fraction',round(float(loss.max()/loss.sum()),4))
