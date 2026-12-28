from audit import *
rows=[['split','group','n','n_groups','metric','mean','lo','hi']]
for k in range(2):
 a=np.load(A.parent/f'P301/{k}.npz');f=np.load(A.parent/f'P302/{k}.npz');y=a['y'];h=a['h'];assert np.array_equal(y,f['y']);g,ix=np.unique(h[:,0],return_inverse=True);n=len(y);C=f['ap'].shape[-1];hist=np.zeros((len(g),C));np.add.at(hist,(ix,y),1);mixed=(hist>0).sum(1)[ix]>1
 vals=[];upper=[];tops=[]
 for t in (0,1):
  S=f['ap'][t].astype(float);z=np.zeros(len(g),int)
  for off in range(0,len(g),96):z[off:off+96]=(hist[off:off+96]@S.T).argmax(1)
  upper.append(S[z[ix],y]);vals.append(f['ap'][1-t,z[ix],y]);tops.append(z)
 x=f['x'].astype(float).mean(0)*100;U=np.mean(upper,0)*100;V=np.mean(vals,0)*100
 for tag,i in [('all',y>=0),('mixed',mixed),('pure',~mixed),('deep',np.load(A.parent/f'P289/{k}/rank289.npz')['q']>512)]:
  for metric,v in [('DD',x[:,0]),('first',x[:,1]),('best32',x[:,3]),('map',V),('samehalf',U),('map-DD',V-x[:,0]),('agree',(tops[0][ix]==tops[1][ix])*100.)]:
   r=[k+1,tag,int(i.sum()),len(np.unique(ix[i])),metric,*ci(v[i],y[i])[:3]];rows.append(r)
   if tag in ('all','mixed'):print(*r[:5],np.round(r[5:],3))
  if tag in ('all','mixed','pure'):assert U[i].mean()+1e-5>=max(V[i].mean(),x[i,1].mean())
table(A/'group.csv',rows)
