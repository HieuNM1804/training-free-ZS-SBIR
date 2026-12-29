from audit import *
rows=[['ext','gallery','contrast','mean','lo','hi','wins','classes','up','down']];g=[]
for k in (0,1):
 z=np.load(A/f'p705{k}.npz');p=np.load(A/'p700{}.npz'.format(k));w=z['w'].astype(int);y=z['y'];v=p['v'][:,:2,:,0].astype(float)*100;full=p['full'].astype(float)*100;i=np.arange(len(y));err=abs(z['v']-p['full'][:,1:]).max();print('replay',err,max(z['checks']));assert err<2e-5 and max(z['checks'])<2e-5 and np.array_equal(y,p['y']) and np.array_equal(z['idx'],p['idx']) and (np.diff(np.sort(w,1),axis=1)>0).all()
 counts=np.bincount(w.flatten(),minlength=32875);own=np.zeros_like(w);out=own.copy()
 for t in np.unique(y):
  m=y==t;f=np.bincount(w[m].flatten(),minlength=32875);own[m]=f[w[m]]-1;out[m]=(counts-f)[w[m]]
 r=own.argmax(1)+1;s=out.argmax(1)+1;print(k+1,'n nominated below rank 1',sum(r>1),'median count',np.median(own.max(1)))
 for name,pairs in [('full',[(full,full)]),('half',[(v[:,0],v[:,1]),(v[:,1],v[:,0])])]:
  obs=[]
  for a,b in pairs:
   rank=np.zeros(len(y),int)
   for t in np.unique(y):
    m=y==t;rank[m]=(a[m,1:].sum(0)-a[m,1:]).argmax(1)+1
   obs.append(np.c_[b[:,0],b[:,1],b[i,r],b[i,s],b[i,rank],np.where(a[i,r]>a[:,0],b[i,r],b[:,0])])
  d,f,u,h,j,o=np.mean(obs,axis=0).T
  for label,x in [('own-first',u-f),('own-out',u-h),('own-rank',u-j),('own-DD',u-d),('optional-DD',o-d)]:
   a=[k+1,name,label,*ci(x,y)];rows.append(a);print(*a[:3],np.round(a[3:6],3))
   if name=='half' and label in ['own-first','own-out','optional-DD']:g.append(a[4]>0 and (label!='optional-DD' or a[3]>=4))
print('gate',g);table(A/'results705.csv',rows)
