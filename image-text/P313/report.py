from audit import *
rows=[['split','group','ref','n','mass','DD','remove','ctrl','gain','lo','hi','won','C']]
for k in (0,1):
 z=np.load(A/f'{k}mass313.npz');a=np.load(A.parent/f'P308/{k}effect512.npz');b=np.load(A.parent/f'P302/{k}.npz');y=a['y'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];x=z['x'];old=a['x'][:,0];assert np.array_equal(z['y'],y) and np.array_equal(a['group'],z['group']);assert np.array_equal(old[:,:,0],b['x'][:,:,0]);assert np.array_equal(x[:,:,5],old[:,:,2]) and np.array_equal(x[:,:,6],old[:,:,1]);print('removal max diff',abs(old[:,:,4]-x[:,:,0]).max());assert np.max(abs(old[:,:,4]-x[:,:,0]))<1.e-4
 dd=100*old[:,:,0].astype(float).mean(0);v=x.astype(float).mean(0);m=v[:,0]*100
 for tag,g in [('all',r!=0),('covered',r>0),('in',(r>0)&(r<=32)),('out',r>32),('tail',r>512),('missing',r<0)]:
  for j,key in enumerate(['random','forced','proportional'],1):
   c=v[:,j]*100;row=[k+1,tag,key,g.sum(),100*v[g,4].mean(),dd[g].mean(),m[g].mean(),c[g].mean(),*ci((m-c)[g],y[g])[:5]];rows.append(row)
   if tag in ('all','covered','tail'):print(k+1,tag,key,np.round(row[3:],3))
table(A/'protected.csv',rows)
