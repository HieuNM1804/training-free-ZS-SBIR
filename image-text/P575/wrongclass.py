from audit import *
parts=[np.load(A/f'd600{k}.npz') for k in (0,1)]
for k,z in enumerate(parts):
 b=np.load(A/f'd599{k}.npz');assert np.array_equal(z['ids'],b['ids']) and np.array_equal(z['ap'],b['ap'])
ids=np.concatenate([z['ids']for z in parts]);assert np.array_equal(np.sort(ids),np.arange(83))
x=np.concatenate([z['ap'] for z in parts])[ids.argsort()]*100
h=np.concatenate([z['h'] for z in parts])[ids.argsort()];assert (h.sum(-1)==50).all()
assert all(h[j,...,j].max()==0 for j in range(83))
r=h==h.max(-1,keepdims=True);p=r/r.sum(-1,keepdims=True)
rows=[['arm','subset','n','same','other','delta','lo','hi','wins','classes','gain','loss']]
for j,name in enumerate(['FP','DD']):
 a=x[:,:,:,j];z=p[:,:,:,j,:];c=np.einsum('citd,cjtd->citj',z,z[:,:,::-1])*100
 ispair=np.eye(16,dtype=bool)[None,:,None,:];match=(ispair*c).sum(-1)
 for group in ['all','low','both_low']:
  ok=np.ones_like(a,dtype=bool) if group=='all' else a<20
  mask=np.broadcast_to(~ispair,c.shape).copy()
  if group=='both_low':
   ok &= a[:,:,::-1]<20;mask &= (a[:,:,::-1]<20).transpose(0,2,1)[:,None,:,:]
  num=mask.sum(-1);ok &= num>0;other=(mask*c).sum(-1)/num.clip(1)
  y=np.nonzero(ok)[0];row=[name,group,len(y),match[ok].mean(),other[ok].mean(),*ci((match-other)[ok],y)];rows.append(row);print(*row[:3],np.round(row[3:10],3))
table(A/'d600.csv',rows)
