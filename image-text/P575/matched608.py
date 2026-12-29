from audit import *
parts=[];ids=[]
for i in range(2):
 z=np.load(A/f'd608v{i}.npz');prior=np.load(A/f'd607{i}.npz');a=z['v'];p=prior['v'];assert np.array_equal(z['ids'],prior['ids'])
 assert np.isfinite(a).all() and a.shape==(*p.shape[:-1],7)
 assert np.allclose(a[...,0],p[...,:9].sum(-1),rtol=0,atol=1e-10)
 assert np.allclose(a[...,1],p[...,3:6].sum(-1),rtol=0,atol=1e-10)
 assert np.allclose(a[...,2],p[...,[1,4,7]].sum(-1),rtol=0,atol=1e-10)
 assert np.allclose(a[...,3],p[...,4],rtol=0,atol=1e-10)
 parts.append(a);ids.extend(z['ids'])
assert sorted(ids)==list(range(83))
x=np.concatenate(parts)[np.argsort(ids)].sum((1,2));B=np.random.default_rng(42).integers(83,size=(10000,83))
rows=[['arm','corrected_by','same_pct','other_pct','delta','lo','hi','classes_positive']]
for k,n in enumerate(['FP','DD']):
 v=x[:,k];den=v[:,0];assert np.all(den>0)
 for j,what in enumerate(['sketch','photo','both'],1):
  a,b=v[:,j],v[:,j+3];d=a-b;z=100*d[B].sum(1)/den[B].sum(1)
  row=[n,what,100*a.sum()/den.sum(),100*b.sum()/den.sum(),100*d.sum()/den.sum(),*np.percentile(z,[2.5,97.5]),int((d>0).sum())];rows.append(row);print(n,what,np.round(row[2:],3))
table(A/'d608.csv',rows)
