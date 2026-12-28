from audit import A,read,ci,table,np
names='DD project mean distance shuffle'.split(); roles=['pair_'+t for t in names]+[a+'_'+b for a in ['locked','free'] for b in ['project','reflect','residual','mean','shuffle']]
rows=[['split','range','metric','role','n','delta','lo','hi','won','C','up','down']];scores=[['split','role','mAP','delta','lo','hi','won','C','up','down','in','out','deep']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');assert np.array_equal(y,z['y']);h=z['hit'];s=z['ap'].astype(float)*100;st=z['st'].astype(float)*100
 rank=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']];assert np.array_equal(h[:,0],(rank>0)&(rank<=32))
 print('gap',k,np.abs(s[:,0]-x[:,1,0]).max());assert np.max(abs(s[:,0]-x[:,1,0]))<.002 and np.isfinite(st).all()
 for j,r in enumerate(roles):
  stat=ci(s[:,j]-s[:,0],y);r0=[k+1,r,s[:,j].mean(),*stat,sum(h[:,j]&~h[:,0]),sum(h[:,0]&~h[:,j]),sum(h[:,j]&(rank>512))];scores.append(r0);print(k+1,r,np.round(r0[2:6],4),r0[-3:])
 for j,group in enumerate(['after32','within1pct','after512']):
  for u,label in enumerate(['win','margin']):
   a=st[:,j,u];base=50. if u==0 else 0.
   for r,res in list(zip(names,(a-base).T))+[('project-mean',a[:,1]-a[:,2]),('project-DD',a[:,1]-a[:,0])]:
    v=ci(res,y);rows.append([k+1,group,label,r,len(y),*v]);
    if r in ('project','project-mean'):print(k+1,group,label,r,np.round(v[:3],3))
table(A/'pairs.csv',rows);table(A/'scores.csv',scores)
