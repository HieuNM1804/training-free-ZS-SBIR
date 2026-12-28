from audit import *
rows=[['split','set','method','n','recall','tail32','gain','lo','hi','deltaSingle','clo','chi','deltaInverse','nlo','nhi']]
for k in [0,1]:
 a=np.load(A.parent/f'P294/{k}.npz');b=np.load(A.parent/f'P316/{k}mass316.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];q=np.load(A.parent/f'P301/{k}.npz');y=a['y'];assert np.array_equal(y,b['y']) and np.array_equal(y,q['y']);w=q['w'][y];x=np.load(A/f'{k}.npz')['x'];h=q['h'];assert x.shape==(len(r),2,32) and not (x[...,None]==h[:,None,None,:]).any();found=(x==w[:,None,None]).any(-1);ok=np.column_stack([found,(np.load(A.parent/f'P321/{k}.npz')['x'][:,0]==w[:,None]).any(-1)]);base=b['x'][0,:,5].astype(float)*100;diff=a['x'][:,list(a['r']).index(32)].astype(float)*100-base;gain=diff.clip(0)[:,None]*ok
 for tag,g in [('all',r!=0),('out',r>32),('tail',r>512),('deep',r>8192)]:
  for j,m in enumerate(['mHG','single','inverse']):
   st=lambda d:ci(d[g],y[g])[:3];row=[k+1,tag,m,g.sum(),ok[g,j].sum(),ok[g&(r>512),j].sum(),*st(gain[:,j]),*st(gain[:,j]-gain[:,1]),*st(gain[:,j]-gain[:,2])];rows.append(row);print(k+1,tag,m,np.round(row[3:9],4))
table(A/'ceiling.csv',rows)
