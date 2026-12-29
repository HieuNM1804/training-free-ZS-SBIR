from audit import *
rows=[['split','caliper','weight','coverage','nq','metric','pos','neg','delta','lo','hi','n_positive_classes']]
gates=[]
for k in range(2):
 z=np.load(A/f'p673{k}.npz'); o=np.load(A.parent/'P643'/f'd647v{k}.npz'); a=np.load(A.parent/'P662'/f'b662{k}.npz');y=z['y'];v=z['v']
 for data in [a,o]:
  assert np.array_equal(z['idx'],data['idx']) and np.array_equal(y,data['y'])
 err=abs(z['ap']-a['v'][:,0,0]).max(); we=abs(v[:,:,:2]-o['v'][:,[0,1,4,5],:2]).max()
 print(k+1,'n',len(y),'AP error',err,'weight error',we,'interp',max(z['err']),'zero hit',sum(z['ap']==0));assert err<2e-5 and we<1.e-6 and max(z['err'])<1e-9 and np.isfinite(v).all()
 _,j=np.unique(y,return_inverse=True);nc=j.max()+1;b=np.random.default_rng(42).integers(nc,size=(10000,nc))
 for h,s in enumerate(v.transpose(1,0,2)):
  n=s[:,1];mass=np.bincount(j,n);den=mass[b].sum(1);assert den.min()>0
  for i,name in enumerate(['logDD','JP','H','cos','JP/H']):
   p,q=s[:,i+2],s[:,i+7];d=np.bincount(j,p-q);u=d[b].sum(1)/den
   row=[k+1,[1.01,1.05][h//2],['flat','loss'][h%2],n.sum()/s[:,0].sum(),int((n>0).sum()),name,p.sum()/n.sum(),q.sum()/n.sum(),d.sum()/n.sum(),*np.percentile(u,[2.5,97.5]),int((d>0).sum())];rows.append(row)
   if h%2 and i:
    print(h,name,np.round([row[3],*row[6:11]],6))
    if i in (1,4):gates.append(row[9]>0)
assert len(gates)==8;print('passed',sum(gates),'/ 8');table(A/'results673.csv',rows)
