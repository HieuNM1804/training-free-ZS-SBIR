"""Within-class differences for matched gallery rows. Positive means higher cost for larger change."""
from pathlib import Path
import numpy as np, hashlib, json
here=Path(__file__)
d=here.resolve().parents[2]/'docs/results/ext1-pair-replay'
m=json.loads((d/'replay-ext1.json').read_bytes())
def load(name):
    a=np.load(d/(name+'.npz'))
    assert str(a['code'])==hashlib.sha256(here.with_name(name+'.py').read_bytes()).hexdigest()
    assert str(a['photo'])==m['photo']
    return a
v=load('distortion')
c=load('costs')
assert str(c['sketch'])==m['sketch'] and float(v['error'])<1e-5
with np.load(d.parent/'ext1-visual-error-audit/results/zero.npz') as base:
    np.testing.assert_array_equal(c['label'],base['photo_class'])
    assert not set(base['source_id'][c['fold']==0])&set(base['source_id'][c['fold']==1])
x=v['values'].astype(float);x[:,1]=abs(x[:,1]-1)
a=c['cost'];labels=c['label']
assert x.shape==(17100,3) and np.isfinite(x).all()
ap=100*(1-a.sum((1,3))/14179)
print('AP per side',ap,'max replay error',float(v['error']))
np.testing.assert_allclose(ap,[[68.20509588]*2,[69.1589828]*2],atol=1e-6,rtol=0)
boot=np.random.default_rng(42).multinomial(25,np.ones(25)/25,5000)/25
rows=[]
for j,name in enumerate(['shape','scale','shift']):
    print(name,np.quantile(x[:,j],[.1,.5,.9]))
    for side in range(2):
        data=[]
        for cls in range(25):
            ids=np.where(labels==cls)[0]; row=[]
            for b in range(2):
                ordered=ids[np.argsort(a[0,1-b,side,ids],kind='stable')]
                u,w=ordered[:len(ids)//2*2].reshape(-1,2).T
                diff=a[1,b,side]-a[0,b,side]
                row.append(np.mean(np.sign(x[u,j]-x[w,j])*(diff[u]-diff[w]))/a[0,b,side,ids].mean())
            data.append(row)
        dlt=100*np.array(data);mean=dlt.mean(1)
        rows.append(dlt)
        print(['positive','negative'][side],dlt.mean(0),mean.mean(),np.quantile(boot@mean,[.025,.975]),sum(mean>0))
cols=['class_id']+[f'{n}_{s}_{b}' for n in ['shape','scale','shift'] for s in ['pos','neg'] for b in range(2)]
np.savetxt(d/'geometry-classes.csv',np.column_stack([np.arange(25)]+rows),delimiter=',',header=','.join(cols),comments='',fmt=['%d']+['%.8f']*12)

# Post-hoc specificity check. Pair adjacent prior costs only within the same
# within-class quartiles of the two other measured changes. No retrieval edits.
print('conditional contrasts, quartiles of remaining two covariates')
rows=[]
for j,name in enumerate(['shape','scale','shift']):
    for side in range(2):
        data=[];total=0
        for cls in range(25):
            ids=np.where(labels==cls)[0];row=[]
            cov=[i for i in range(3) if i!=j]
            group=np.zeros(len(ids),dtype=int)
            for k in cov:
                group=4*group+np.searchsorted(np.quantile(x[ids,k],[.25,.5,.75]),x[ids,k])
            for b in range(2):
                diffs=[]
                for key in np.unique(group):
                    ii=ids[group==key]; ii=ii[np.argsort(a[0,1-b,side,ii],kind='stable')]
                    u,w=ii[:len(ii)//2*2].reshape(-1,2).T
                    delta=a[1,b,side]-a[0,b,side]
                    diffs.extend(np.sign(x[u,j]-x[w,j])*(delta[u]-delta[w]))
                total+=len(diffs)*2
                row.append(np.mean(diffs)/a[0,b,side,ids].mean())
            data.append(row)
        val=100*np.asarray(data);mean=val.mean(1);rows.append(val)
        print(name,['positive','negative'][side],total//2,val.mean(0),mean.mean(),np.quantile(boot@mean,[.025,.975]),sum(mean>0))
np.savetxt(d/'geometry-conditional.csv',np.column_stack([np.arange(25)]+rows),delimiter=',',header=','.join(cols),comments='',fmt=['%d']+['%.8f']*12)
