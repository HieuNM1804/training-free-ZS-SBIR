from audit import *
rows=[['split','role','set','n','DD','AP','diff','L','H','vs_rand','lo','hi']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P330/{k}.npz');pairs=z['pairs'];i=pairs[:,0];y=b['y'];assert np.array_equal(pairs,np.load(A.parent/f'P343/{k}.npz')['pairs']) and np.array_equal(y[i],z['y']);x=z['ap'].astype('f8')*100;assert np.array_equal(z['ap'][0],b['ap'][0,i]) and np.isfinite(x).all()
 n=np.bincount(i,minlength=len(y));dd=b['ap'][0].astype(float)*100;dx=np.stack([np.bincount(i,v-x[0],minlength=len(y))/np.maximum(n,1) for v in x]);
 for j,tag in enumerate(['DD','same','reverse','random']):
  for group,g in [('matched',n>0),('all',y>=0)]:
   row=[k+1,tag,group,g.sum(),dd[g].mean(),(dd+dx[j])[g].mean(),*ci(dx[j,g],y[g])[:3],*ci((dx[j]-dx[3])[g],y[g])[:3]];rows.append(row);print(*[round(t,4) if isinstance(t,float) else t for t in row])
table(A/'transfer.csv',rows)
