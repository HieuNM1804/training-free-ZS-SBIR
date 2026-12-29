from audit import *
import hashlib
rows=[['ext','scope','term','mean','lo','hi','wins','classes','eligible_folds','fwd_coverage','rev_coverage']]
for k,h in enumerate(['d0afd119a5db506dddbbd080b98330e795e6bd20adff79ca7c4f1f8e215e9ee4','8fa977f95d0792314b201a0ee81aa2b677d31331bddfc56e30839b9d90778627']):
 p=A/f'p671{k}.npz';assert sha(p)==h;z=np.load(p);o=np.load(A.parent/'P664'/f'p668{k}.npz');r=np.load(A.parent/'P643'/f'd652{k}.npz');s=np.load(A.parent/'P643'/f'd657{k}.npz');assert all(np.array_equal(o[a],z[a]) for a in ['names','idx','y','folds']);err=abs(z['ap'][:,:2]-r['v'][:,[0,5],3]).max();rem=abs(z['ap'][:,2]-s['v'][:,1,5:].sum(1)).max();print('replay',err,rem);assert err<2e-5 and rem<1e-9
 n=len(z['names']);x=z['v'].reshape(2,2,n,n,10);h=x[...,0];w=h.min(0);assert np.all(h>=0);den=w.sum(2);keep=den>0;both=keep.all(0)
 for j,l in enumerate(['specificity','replicated_AP_contribution']):
  m=x[...,2]-x[...,4]-x[...,5]+x[...,7] if j==0 else x[...,8]-x[...,9]
  c=np.divide(m,h,out=np.zeros_like(h),where=h>0);a=(w*c).sum(3);v=np.divide(a,den,out=np.zeros_like(a),where=keep)
  for tag,mask in [('both_halves',both),('any',keep.any(0))]:
   f,b=v[:,:,mask].sum(1)/keep[:,mask].sum(0)
   for name,y in [('forward',f),('reverse',b),('gap',f-b)]:
    if len(y)==0:print('no eligible',k,tag);continue
    row=[k+1,tag,l+'_'+name,*ci(y,np.arange(len(y)))[:5],keep[:,mask].sum(),*(w.sum()/h.sum((1,2,3)))];rows.append(row);print(*row[:3],np.round(row[3:],6))
table(A/'results671.csv',rows)
