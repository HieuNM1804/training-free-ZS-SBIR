"""Class-cluster paired decomposition within a single source and flat count."""
from pathlib import Path
import numpy as np,json,hashlib
root=Path(__file__).resolve().parents[2]/'docs/results'
d=root/'ext1-visual-error-audit/results'
def load(k):
    p=d/(k+'.npz');m=json.loads(p.with_suffix('.json').read_bytes())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256'] and m['split']=='sketchy_1'
    return np.load(p),m
z,zm=load('zero'); s,sm=load('support'); assert sm['inputs']==zm['tensors'] and zm['seen']==0
x=s['sketch'];loss=z['loss'].sum(1)[:,[2,1,0,3,4]]
v=np.column_stack([loss.sum(1),loss]);y=z['class_id'];src=z['source_id']
np.testing.assert_allclose(v[:,0],1-z['ap_p'][:,0],atol=1e-6,rtol=0)
boot=np.random.default_rng(42).multinomial(25,np.ones(25)/25,5000)
by=[np.flatnonzero(src==k) for k in np.unique(src)]
for mode in ('flat_count','ink_matched','discordant_support'):
    n=np.zeros(25);total=np.zeros((25,6));count=0
    for ids in by:
        u,w=ids[np.array(np.triu_indices(len(ids),1))]
        l,r=np.where(x[u,1]>x[w,1],u,w),np.where(x[u,1]>x[w,1],w,u)
        keep=(x[l,0]==x[r,0])&(x[l,1]>x[r,1])
        if mode=='ink_matched':keep &= abs(x[l,3]-x[r,3])<=1
        if mode=='discordant_support':keep &= x[l,5]<x[r,5]
        if not keep.any():continue
        c=y[ids[0]];n[c]+=1;count+=keep.sum()
        total[c]+=100*(v[l[keep]]-v[r[keep]]).mean(0)
    print(mode,count,int(n.sum()),np.count_nonzero(n),'sources and classes')
    assert n.min()>0
    ci=np.quantile((boot@total)/(boot@n)[:,None],[.025,.975],axis=0)
    for k,t,lo,hi in zip(('all','A','B','C','D','missing'),total.sum(0)/n.sum(),*ci):print(f'{k:8s} {t:8.4f} [{lo:8.4f},{hi:8.4f}]')
