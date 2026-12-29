from audit import *
parts=[np.load(A/f'd600{k}.npz') for k in (0,1)]
for k,z in enumerate(parts):
 b=np.load(A/f'd599{k}.npz');assert np.array_equal(z['ids'],b['ids']) and np.array_equal(z['ap'],b['ap'])
ids=np.concatenate([z['ids']for z in parts]);assert np.array_equal(np.sort(ids),np.arange(83))
x=np.concatenate([z['ap'] for z in parts])[ids.argsort()]*100
h=np.concatenate([z['h'] for z in parts])[ids.argsort()];assert (h.sum(-1)==50).all()
assert all(h[j,...,j].max()==0 for j in range(83))
r=h==h.max(-1,keepdims=True);p=r/r.sum(-1,keepdims=True)
rows=[['subset','n','fp','dd','delta','lo','hi','positive','classes','up','down']]
low=(x<20).all(-1);either=(x<20).any(-1)
paired=np.eye(16,dtype=bool)[None,:,None,:]
c=np.einsum('citmd,cjtmd->citjm',p,p[:,:,::-1])*100
pos=(paired[...,None]*c).sum(3)
for group,mask in [('all',np.ones_like(low)),('both',low),('either',either),('both_drawings',low&low[:,:,::-1])]:
 eligible=np.broadcast_to(~paired,c.shape[:-1]).copy()
 if group=='both_drawings':eligible &= low[:,:,::-1].transpose(0,2,1)[:,None,:,:]
 n=eligible.sum(3);mask=mask&(n>0);y=np.nonzero(mask)[0]
 result=(pos-(c*eligible[...,None]).sum(3)/np.maximum(n[...,None],1))[mask]
 assert len(y)>0 and np.isfinite(result).all()
 u,w=result.T;row=[group,len(y),u.mean(),w.mean(),*ci(u-w,y)];rows.append(row);print(group,len(y),np.round(row[2:9],3))
table(A/'d601.csv',rows)
