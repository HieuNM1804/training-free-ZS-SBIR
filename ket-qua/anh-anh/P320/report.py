from audit import *
rows=[['split','low','high','n','classes','singleton','own','all_shuffled','other','same','delta','lo','hi','jacklo','jackhi','leave_min','leave_max']]
for k in (0,1):
 a=np.load(A.parent/f'P301/{k}.npz');z=np.load(A.parent/f'P302/{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];assert np.array_equal(z['y'],a['y'])
 for low,high in [(32,128),(128,512),(512,2048),(2048,8192),(8192,32875),(512,32875),(32,32875)]:
  use=(r>low)&(r<=high);y=z['y'][use];h=a['h'][use];lab,iy,n=np.unique(y,return_inverse=True,return_counts=True);N=len(y);c=len(lab);s=[]
  for target in lab:
   u=z['ap'][:,h,target];s.append(np.take_along_axis(u[::-1],u.argmax(-1)[...,None],axis=-1).mean(0,dtype=float).ravel()*100)
  s=np.array(s);own=s[iy,np.arange(N)];assert np.allclose(own,z['x'][:,use,3].mean(0)*100,atol=.00002)
  M=np.stack([np.bincount(iy,row,minlength=c) for row in s]);direct=M.diagonal();rest=M.sum(1)-direct;diff=own-(rest/(N-n))[iy];valid=n[iy]>1;same=(direct[iy[valid]]-own[valid])/(n[iy[valid]]-1);assert abs(same.mean()-own[valid].mean())<1e-7
  leave=[]
  for j in range(c):
   mask=np.arange(c)!=j;w=n[mask];leave.append((direct[mask].sum()-((rest[mask]-M[mask,j])*w/(w.sum()-w)).sum())/w.sum())
  se=np.std(leave)*np.sqrt(c-1);row=[k+1,low,high,N,c,(~valid).sum(),own.mean(),np.average(s.mean(1),weights=n),own.mean()-diff.mean(),same.mean(),*ci(diff,y)[:3],diff.mean()-1.96*se,diff.mean()+1.96*se,min(leave),max(leave)];rows.append(row);print(row[:6],np.round(row[6:],3))
table(A/'conditional.csv',rows)
