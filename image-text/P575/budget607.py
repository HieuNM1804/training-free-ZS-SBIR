from audit import *
B=np.random.default_rng(42).integers(83,size=(10000,83))
parts=[];ids=[]
for k in (0,1):
 z=np.load(A/f'd607{k}.npz');ref=np.load(A/f'd599{k}.npz');assert np.array_equal(z['ids'],ref['ids'])
 v=z['v'];assert v.shape==(len(z['ids']),16,2,2,11) and np.isfinite(v).all() and v.min()>=0
 err=np.abs(v.sum(-1)+ref['ap'].astype(float)-1).max();print(k,'max identity error',err);assert err<2.e-6
 parts.append(v);ids.extend(z['ids'])
assert sorted(ids)==list(range(83))
x=np.concatenate(parts)[np.argsort(ids)].mean((1,2))*100
rows=[['method','term','AP_points','share_percent','lo','hi']];by=[['method','class','term','AP_points']]
for k,n in enumerate(['FP','DD']):
 a=x[:,k];total=a.sum(1);den=total[B].sum(1)
 for term,h in [('both_still_wrong',[0]),('only_photo_fixes',[1]),('only_partner_fixes',[3]),('both_fix',[4]),('ties',[2,5,6,7,8,9]),('exact_source',[10])]:
  val=a[:,h].sum(1);r=[n,term,val.mean(),100*val.sum()/total.sum(),*np.percentile(100*val[B].sum(1)/den,[2.5,97.5])];rows.append(r);print(n,term,np.round(r[2:],3))
  for j,u in enumerate(val):by.append([n,j,term,u])
 assert np.isclose(sum(z[3] for z in rows[1:] if z[0]==n),100)
table(A/'d607.csv',rows);table(A/'d607-classes.csv',by)
