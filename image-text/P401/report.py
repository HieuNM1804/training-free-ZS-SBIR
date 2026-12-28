from audit import *
rows=[['split','set','both','n','match','delta_pp','lo','hi','wins','C','up','down']]
for k in (0,1):
 z=np.load(A.parent/f'P400/{k}.npz');r=z['r'][:,[0,2]].astype(float);y=z['y'];i=np.arange(len(y));m,_,_=read(A.parent/f'P350/residual350a/{k}')
 for name,use in [('nonpilot',~np.isin(i,m['indices'])),('all',i>=0)]:
  ix=i[use&(r[i,:,y]>512).all(1)];vals=[];lab=[]
  for j in ix:
   c=y[j];v=r[use&(y!=c)&(r[:,:,c]>512).all(1),:,c];t=r[j,:,c];u=np.log(v/t);win=(v>t)+.5*(v==t);a=[]
   for dist in np.abs(np.c_[u,u.mean(1)]).T:
    keep=dist<=min(np.log(1.05),np.partition(dist,9)[9]);
    if not keep.any():break
    a.append(np.diff(win[keep].mean(0)).item())
   if len(a)==3:vals.append(a+[sum(a[:2])/2]);lab.append(c)
  print(k+1,name,len(ix),len(lab))
  for tag,x in zip(['DD','natural49','mid','sym'],np.array(vals).T*100):
   b=ci(x,np.array(lab));print(tag,np.round(b[:3],3));rows.append([k+1,name,len(ix),len(lab),tag,*b])
table(A/'reverse.csv',rows)
