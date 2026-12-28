from audit import *
rows=[['split','method','distinct','top10_pct','hit','tail','deep','gain','lo','hi','pct_gap','over80','lb','ub']]
for k in (0,1):
 a=np.load(A.parent/f'P294/{k}.npz');b=np.load(A.parent/f'P316/{k}mass316.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];q=np.load(A.parent/f'P301/{k}.npz');y=a['y'];assert np.array_equal(y,b['y']) and np.array_equal(y,q['y']);w=q['w'][y];x=np.concatenate([np.load(A.parent/f'P321/{k}.npz')['x'],np.load(A/f'{k}.npz')['x']],1);h=q['h'];assert x.shape==(len(r),4,32) and not (x[...,None]==h[:,None,None,:]).any();ok=(x==w[:,None,None]).any(-1);base=b['x'][0,:,5].astype(float)*100;diff=a['x'][:,list(a['r']).index(32)].astype(float)*100-base;gain=diff.clip(0)[:,None]*ok
 for j,role in enumerate(['inverse','cos','center','standardized']):
  f=np.bincount(x[:,j].ravel());v=gain[:,j]-gain[:,1];ref=gain[:,0]-gain[:,1];row=[k+1,role,(f>0).sum(),np.sort(f)[-10:].sum()*100/f.sum(),ok[:,j].sum(),ok[r>512,j].sum(),ok[r>8192,j].sum(),*ci(gain[:,j],y)[:3],v.mean()/ref.mean()*100,*ci(v-.8*ref,y)[:3]];rows.append(row);print(k+1,role,np.round(row[2:],4))
table(A/'prior.csv',rows)
