from audit import *
rows=[['ext','subset','arm','effect','n','dAP','lo','hi','positive','classes','wins','losses']];chosen=[['ext','arm','block','count','delta','contrib']]
for k in range(2):
 z=np.load(A/f'{k}.npz');v=z['values'].astype(float)*100;y=z['y'];w=z['w'];prev=np.load(A.parent/f'P369/{k}.npz');old=np.load(A.parent/f'P353/{k}.npz');assert np.array_equal(y,prev['y']) and np.array_equal(z['side'],old['side'])
 def pick(idx):return np.take_along_axis(v[:,:,::-1],idx[:,:,:,None],axis=-1).squeeze(-1)
 C=v.argmax(-1);test=pick(C);dd=v[:,:,::-1,0];d=test-dd;delta=d.mean(2);real=pick(np.broadcast_to(C[:,:1],C.shape))-dd
 err=abs(pick(prev['choices'])-prev['values'][:,:,:,1]*100).max();print(k+1,'check',err);assert err<.001
 for j,arm in enumerate(['real','reflect','rotate','preserve32']):
  for nm,mask in [('covered',w>=0),('all',y>=0),('missing',w<0)]:
   for term,xx in [('oracle',delta[:,j]),('vs',delta[:,0]-delta[:,j]),('same_index',real[:,j].mean(1)),('uniform',(v[:,j,:,1:]-v[:,j,:,:1]).mean((1,2)))]:
    val=ci(xx[mask],y[mask]);rows.append([k+1,nm,arm,term,mask.sum(),*val]);
    if nm=='covered':print(k+1,arm,term,np.round(val[:3],3))
  m=(w>=0);cnt=m.sum()*2
  for b in range(23):
   mask=C[m,j]==b;val=d[m,j][mask];chosen.append([k+1,arm,b,mask.sum(),val.mean() if len(val) else 0,val.sum()/cnt])
 print('top blocks',sorted([r for r in chosen[1:]if r[1]=='real' and r[0]==k+1],key=lambda r:-r[-1])[:5]);
table(A/'effects.csv',rows);table(A/'block.csv',chosen)
