from audit import *
rows=[['split','DD_rank','n','metric','mean_within','impact','lo','hi']]
for k in range(2):
 a=np.load(A/f'axes{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']];s=a['scores'][:,k].astype(float)*100;assert np.array_equal(a['y'],y) and np.array_equal(x[:,1,0],s[:,0]);d=s[:,4]-s[:,0];g=s[:,13]-s[:,4];o=(s[:,3]-s[:,0]+s[:,4]-s[:,1])*.5
 groups=[('missing',r<=0),('1',r==1),('2-32',(r>1)&(r<=32)),('33-512',(r>32)&(r<=512)),('513+',r>512)];assert np.all(np.sum([b for _,b in groups],0)==1)
 for name,z in [('total',d),('order',o),('profile',d-o),('restore_name',g),('residual',d+g)]:
  total=0
  for label,b in groups:
   est=ci(b*z,y)[:3];total+=est[0];rows.append([k+1,label,int(b.sum()),name,float(z[b].mean()),*est])
  assert abs(total-z.mean())<1e-10;print(k+1,name,np.round(ci(z,y)[:3],5),round(total,6))
table(A/'strata.csv',rows)
