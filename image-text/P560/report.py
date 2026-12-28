from audit import *
rows=[['ext','comparison','n_queries','n_positives','effect','estimate','lo','hi','positive_classes','n_classes','plus','minus']]
for k in [0,1]:
 a=np.load(A/f'terms{k}.npz');ref=np.load(A.parent/f'P558/terms{k}.npz')
 assert all(np.array_equal(a[u],ref[u]) for u in ['idx','y'])
 u=a['v'];assert np.all(u[:,1,0]<=u[:,0,0]) and np.all(u[:,0,0]<=u[:,2,0]) and np.all(u[:,0,0]<=u[:,3,0])
 for j,tag in enumerate(['top200_1pct','top200_0.1pct','top200_5pct','all_1pct']):
  mask=u[:,j,0]>0;x=u[mask,j];y=a['y'][mask];assert np.isfinite(x).all()
  for name,z in [('delta_R_pp',x[:,1]*100),('log_repetition',x[:,2]),('log_photo',x[:,3]),('log_total',x[:,2]+x[:,3])]:
   row=[k+1,tag,len(y),int(x[:,0].sum()),name,*ci(z,y)];rows.append(row)
   if name=='delta_R_pp':print(row[:5],np.round(row[5:8],3),'C',row[9])
table(A/'sensitivity.csv',rows)
