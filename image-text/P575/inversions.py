from audit import *
s=[np.load(A/f'd606{i}.npz') for i in (0,1)];ids=np.concatenate([m['ids']for m in s]);assert np.array_equal(np.sort(ids),np.arange(83))
v,c=[np.concatenate([m[h]for m in s])[ids.argsort()].sum(1)for h in ['v','c']]
assert v.shape==(83,2,10) and c.shape==(83,2,5) and (v.sum(-1)<=32*15*1312).all()
B=np.random.default_rng(42).integers(83,size=(10000,83));rows=[['arm','term','numerator','denominator','percent','low','high']]
for k,n in enumerate(['FP','DD']):
 a=v[:,k];w=c[:,k];N=a[:,:9].sum(1);assert (N>=w[:,0]).all()
 def show(term,num,den):
  z=100*num[B].sum(1)/den[B].sum(1);r=[n,term,num.sum(),den.sum(),100*num.sum()/den.sum(),*np.percentile(z,[2.5,97.5])];rows.append(r);print(n,term,np.round(r[-3:],3))
 show('error',N,np.full(83,32*15*1312));show('both_still_wrong',a[:,0],N);show('only_photo_fixes',a[:,1],N);show('only_partner_fixes',a[:,3],N);show('both_fix',a[:,4],N);show('tie',a[:,[2,5,6,7,8]].sum(1),N)
 show('excess_partner_wrong',w[:,1]-w[:,2],w[:,0]);show('excess_photo_wrong',w[:,3]-w[:,4],w[:,0]);show('asymmetry',a[:,4]-a[:,1],N)
table(A/'d606.csv',rows)
