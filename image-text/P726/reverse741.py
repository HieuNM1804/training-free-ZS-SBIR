from audit import *
R=[['split','subset','pick','measure','n','same','other','effect','lo','hi','wins','classes']]
for k in range(2):
 z=np.load(f'p740{k}.npz');o=np.load(f'../P376/{k}.npz');ids=np.r_[z['idx'],z['extra']];y=z['y'];v=z['v'][:,0,:,2:].astype(float)*100;assert np.array_equal(y,o['y'][ids]);assert np.all(v[np.arange(len(y)),:,y]==0)
 m=o['scores'][ids,:2][:,:,[0,1,3]].max((1,2))<.5;pilot=np.arange(len(y))<len(z['idx']);
 for name,g in [('all',y>=0),('other3',m),('pilot',m&pilot),('repeat',m&~pilot),('rest',~m)]:
  M=g&(np.bincount(y[g],minlength=y.max()+1)[y]>=2)&(v.sum(2).min(1)>0);c=y[M];L=v[M];meth=['text','direct','CLS','message']
  for j,key in enumerate(meth):
   x=L[:,j];a=(x==x.max(1,keepdims=True)).astype(float);a/=a.sum(1,keepdims=True);s=np.zeros((y.max()+1,a.shape[1]));np.add.at(s,c,a);b=(s[c]-a)/(np.bincount(c)[c,None]-1);assert np.allclose(b.sum(1),1)
   for i,target in enumerate(meth+['text-direct']):
    if i==j:continue
    h=L[:,i]if i<4 else L[:,0]-L[:,1];u=(a*h).sum(1);r=(b*h).sum(1);row=[k+1,name,key,target,len(c),u.mean(),r.mean(),*ci(u-r,c)[:5]];R.append(row)
    if name in ['other3','all'] and (j==1 and i==0 or j==0 and i==1 or i==4 and j>1):print(*row[:5],np.round(row[5:10],3))
table(A/'reverse741.csv',R)
