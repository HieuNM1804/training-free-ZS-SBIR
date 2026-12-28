from audit import A,read,ci,table,np
rows=[['split','scope','term','points','lo','hi','share_pct','C']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');ref=np.load(A.parent/f'P360/{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');n=len(y);ii=np.arange(n)
 assert np.array_equal(y,z['y']) and np.array_equal(ref['side'],z['side'])
 L=z['loss']*100;M=z['margin'];assert np.max(abs(L[:,0].sum(1)+x[:,1,0]-100))<.0001
 assert np.array_equal((M>0).all(2),ref['counts'].reshape(2,2,3,n,3)[1,:,0,:,1].T)
 for scope in ['full','cross']:
  scores=[]
  for j in (0,1):
   loss=L[:,0 if scope=='full' else 2-j]; a=loss[:,:-1];w=M[:,j]>0;prev=L[:,j+1,:-1];peak=prev.argmax(1);wins=w.all(1)
   hard=M[:,j].argmin(1);exp=a.sum(1)/(a.shape[1]-1)
   s=np.stack([loss.sum(1),loss[:,-1],(a*w).sum(1),(a*~w).sum(1),a.sum(1)*wins,a.max(1),np.where(prev.sum(1)>0,a[ii,peak],exp),a[ii,hard],exp,(a*(2*w.astype(int)-1)).sum(1)],1)
   assert np.allclose(s[:,0],s[:,1:4].sum(1));scores.append(s)
  mat=np.mean(scores,0);den=mat[:,0].mean()
  for term,v in zip(['total','empty','losing_rivals','winning_rivals','sweep_assigned','in_sample_peak','other_half_peak','word_peak','random','losing_minus_winning'],mat.T):
   r=ci(v,y);out=[k+1,scope,term,*r[:3],v.mean()/den*100,len(set(y))];rows.append(out);print(*out[:3],np.round(out[3:7],3))
table(A/'loss.csv',rows)
