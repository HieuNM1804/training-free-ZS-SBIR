from audit import *
rows=[['split','token','term','mean','lo','hi','up','C','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P407/{k}.npz');y=b['y'];r=b['gain'].astype(float);hi=z['bounds'][:,:,1];lo=z['bounds'][:,:,0]
 meta=lambda n:json.loads((A.parent/f'P{n}/encoded{k}.json').read_text('utf-8-sig'))
 assert all(meta(407)[j]==meta(408)[j] for j in ['model','indices','qsha','nq'])
 err=abs(z['cls'][:,:,6]-r[:,:,1]);print(k+1,'drift',err.mean(),err.max(),'bound violations',int(((r[:,:,2]+.001<lo)|(r[:,:,2]-.001>hi)).sum()))
 assert err.mean()<.0001 and np.all(r[:,:,2]+.001>=lo) and np.all(r[:,:,2]-.001<=hi)
 for tag,q in [('cls',z['cls']),('patch',z['patch']),('patch-cls',z['patch']-z['cls'])]:
  for name,v in zip(['pct_neg_t','pct_pos_R','orthogonal','parallel','orth-par','t','R','pct_orth_gt_par'],q.mean(1).T):
   c=ci(v,y);rows.append([k+1,tag,name,*c]);
   if tag!='patch-cls':print(tag,name,np.round(c[:3],5))
table(A/'components.csv',rows)
