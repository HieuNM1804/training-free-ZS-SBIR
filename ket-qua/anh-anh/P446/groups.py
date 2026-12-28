from audit import *
for f,h in json.loads((A/'metric_lock.json').read_text()).items():assert sha(A/f)==h
rows=[['split','role','group','n','affected_delta','share','lo','hi','wins','C','up','down']]
for k in (0,1):
 p=A.parent;z=np.load(A/f'{k}.npz');m,y,x=read(p/f'P350/residual350a/{k}');i=m['indices'];b=np.load(p/f'P442/{k}.npz');a=np.load(p/f'P445/{k}.npz');hard=np.diff(b['ptr'])[i]>0;multi=np.isin(i,a['sel'][a['delta'][:,1,0]>1e-12]);s=z['scores'][:,k].astype(float)*100
 assert np.array_equal(z['y'],y) and np.array_equal(y,b['y'][i]) and np.array_equal(a['y'],b['y']) and not (multi&~hard).any();assert np.isfinite(s).all() and z['err']<1.e-8 and np.array_equal(x[:,1,0],s[:,0]);print(k+1,z['err'])
 for j,name in enumerate(['DD','metric','tangent','radial','perm','reflection','isotropic']):
  if not j:continue
  d=s[:,j]-s[:,0]
  for label,v in [('P442',hard),('P445',multi),('P442-only',hard&~multi),('other',~hard)]:
   row=[k+1,name,label,int(v.sum()),d[v].mean(),*ci(d*v,y)];rows.append(row)
   if j==1:print(label,v.sum(),np.round(row[4:8],5))
  assert abs(sum(r[5] for r in rows[-3:])-d.mean())<1e-7
table(A/'groups.csv',rows)
