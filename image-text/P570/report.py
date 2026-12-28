from audit import *
rows=[['ext','case','effect','mean','low','high','wins','classes','plus','minus']]
for k in range(2):
 a,b,z=[np.load(A.parent/f'P{n}/terms{k}.npz') for n in (568,569,570)]
 all_,cut=(a,b) if k==0 else (b,a)
 for t in ['q','p']:assert np.array_equal(a[t],z[t]) and np.array_equal(b[t],z[t])
 c=np.unique(z['q']);assert np.array_equal(c,np.unique(z['p']))
 def measures(mode):
  def agg(key,q,p):
   h=z[key].astype(float);r=np.bincount(z[p])[z[q]]
   assert (h<=np.minimum(200,r)).all() and (h>=0).all()
   u=cut[key].astype(float)*h
   x={'all':all_[key],'head_R':u/r,'head_fixed':u/np.minimum(200,r),'head_H':cut[key]}[mode]
   assert np.isfinite(x).all() and (x>=0).all() and (x<=1.00001).all()
   return np.stack([100*x[:,z[q]==i].mean(1,dtype=float)for i in c],axis=1)
  _,q,p=agg('row','q','p');_,s,t=agg('col','p','q');f=q-p;r=t-s
  return np.stack([f,r,(f+r)/2,(f-r)/2])
 a0,h,f,u=[measures(m)for m in ('all','head_R','head_fixed','head_H')]
 for tag,mat in [('all',a0),('fixedR',h),('fixed200',f),('original200',u),('omit_tail',h-a0),('denominator',u-h),('H_vs_fixed200',u-f),('total',u-a0)]:
  for name,x in zip(['forward','reverse','role','domain'],mat):
   st=ci(x,c);rows.append([k+1,tag,name,*st]);
   if name=='role':print(k+1,tag,np.round(st[:3],4))
 assert np.allclose((h-a0)+(u-h),u-a0)
table(A/'effects.csv',rows)
