from audit import *
rows=[['split','n','eligible','metric','target','other','difference','lo','hi','positive','classes','gain','loss']]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][a['idx']];ref=np.load(A.parent/f'P540/terms{k}.npz');y=a['y'];T=a['tokens'];w=a['w'];v=a['v'].astype(float);assert all(np.array_equal(a[f],ref[f])for f in ('idx','y','qsha','w'));assert np.isfinite(v).all();j,l=np.where(T==w[:,None]);assert np.array_equal(j,np.flatnonzero((r>32)&(r<=512)));print('rank',k,abs(r[j]-l-33).max());assert abs(r[j]-l-33).max()<=2
 def stat(i,t):
  z=v[i,:,t,None]-v[i][:,max(0,t-16):t+17];return 100*((z>0)+.5*(z==0)).sum(1)/max(1,z.shape[1]-1)-50/(z.shape[1]-1)
 B=[];C=[];Y=[]
 for i,t in zip(j,l):
  b,c=np.where(T==w[i]);g=(y[b]!=y[i])&(np.maximum(c+33,t+33)<=1.05*np.minimum(c+33,t+33));b,c=b[g],c[g]
  if not len(b):continue
  B.append(stat(i,t));C.append(np.mean([stat(h,f)for h,f in zip(b,c)],0));Y.append(y[i])
 for tag,u,x in zip(['count','mean','sd','max','DD'],np.array(B).T,np.array(C).T):
  row=[k+1,len(Y),len(j),tag,u.mean(),x.mean(),*ci(u-x,np.array(Y))];print(row[:4],np.round(row[4:9],3));rows.append(row)
table(A/'matched.csv',rows)
