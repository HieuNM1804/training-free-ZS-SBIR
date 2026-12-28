from audit import *
rows=[['ext','group','control','n','true_percent','control_percent','effect','lo','hi','vs_shuffle','vs_shuffle_lo','vs_shuffle_hi']]
for k in [0,1]:
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');q=np.load(A.parent/f'P376/{k}.npz');r=q['ranks'][m['indices']];a=z['values'];assert np.isfinite(a).all() and np.array_equal(y,z['y']) and np.array_equal(y,q['y'][m['indices']]);assert np.array_equal(a[:,0]>0,r[:,0]>0)
 print('rank difference',np.max(abs(a[:,0].clip(min=0)-r[:,0])),sum((a[:,0]>512)!=(r[:,0]>512)))
 for group,mask in [('covered',r[:,0]>0),('DDdeep',r[:,0]>512),('deep4',(r>512).all(1))]:
  for c,nm in [(2,'neighbors'),(3,'bin8')]:
   diff=100*(a[:,1]-a[:,c]);shuf=100*(a[:,4]-a[:,c+3]);d=ci(diff[mask],y[mask]);u=ci((diff-shuf)[mask],y[mask]);v=[k+1,group,nm,int(mask.sum()),100*a[mask,1].mean(),100*a[mask,c].mean(),*d[:3],*u[:3]];rows.append(v);print(k+1,group,nm,np.round(v[3:],3))
table(A/'adjacency.csv',rows)
