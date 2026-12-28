"""Post-hoc analysis of all 16 coalitions, in percentage points."""
from audit import A, ci, read, table, np
from itertools import permutations
rows=[['split','metric','group','n','term','delta','lo','hi','positive','classes','gain','loss']]
for k in range(2):
 z=np.load(A/f'{k}.npz'); prior=np.load(A.parent/f'P354/{k}.npz')
 m,y,_=read(A.parent/f'P350/residual350a/{k}')
 assert np.array_equal(y,z['y']) and np.array_equal(z['side'],prior['side'])
 assert np.array_equal(z['values'][:,:,:,[0,15]],prior['values'][:,:,:,:2]) and not z['gap'].any()
 rank=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']]
 for col,metric in enumerate(['AP','P100']):
  V=z['values'][:,:,col].astype(float).mean(1)*100
  effects=np.zeros((4,len(y)))
  for perm in permutations(range(4)):
   prev=0
   for j in perm:
    curr=prev|(1<<j);effects[j]+=(V[:,curr]-V[:,prev])/24;prev=curr
  assert np.allclose(effects.sum(0),V[:,15]-V[:,0])
  a,b,c,d=effects
  for group,mask in [('all',rank==rank),('covered',rank>0),('hit',(rank>0)&(rank<=32)),('miss',rank>32),('deep',rank>512),('missing',rank<=0)]:
   for term,effect in [('total',V[:,15]-V[:,0]),('new',a),('lost',b),('common',c),('outside',d),('difference',a-b),('new_alone',V[:,1]-V[:,0]),('lost_alone',V[:,2]-V[:,0]),('new_last',V[:,15]-V[:,14]),('lost_last',V[:,15]-V[:,13])]:
    result=ci(effect[mask],y[mask]);rows.append([k+1,metric,group,mask.sum(),term,*result])
    if group in ['covered','deep'] and term in ['total','new','lost','common','outside','difference']:print(k+1,metric,group,term,np.round(result[:3],3))
table(A/'contrast.csv',rows)
