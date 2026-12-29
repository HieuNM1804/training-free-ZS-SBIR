from audit import *
rows=[['ext','scope','contrast','mean','lo','hi','wins','classes','coverage_fwd','coverage_rev']]
for k in range(2):
 z=np.load(A.parent/'P664'/f'p668{k}.npz');names=z['names'].tolist();nc=len(names)
 for tag in (['all','without_pair'] if k else ['all']):
  v=z['v'].copy().reshape(2,2,nc,nc,10)
  if tag!='all': v[:,:,names.index('tree'),names.index('saw')]=0
  h=v[...,0];w=h.min(0);assert w.sum(2).min()>0 and (h>=0).all();n=v[...,2]-v[...,4]-v[...,5]+v[...,7]
  c=np.divide(n,h,out=np.zeros_like(h),where=h>0);f,r=((c*w).sum(3)/w.sum(2)).mean(1);cov=w.sum()/h.sum((1,2,3))
  for t,d in [('forward',f),('reverse',r),('difference',f-r)]:
   row=[k+1,tag,t,*ci(d,np.arange(nc))[:5],*cov];rows.append(row);print(*row[:3],np.round(row[3:],5))
table(A/'results670.csv',rows)
