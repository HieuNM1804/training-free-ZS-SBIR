from audit import *
chunks=[];labels=[];sums={}
for k in (0,1):
 p=A/f'ab622{k}.npz'; z=np.load(p);ids=z['ids'];assert np.array_equal(ids,np.arange(83)[k::2]);sums[p.name]=sha(p)
 v=z['v'].astype('f8')*100
 base=np.load(A/f'ab617{k}.npz')['v'][...,0].astype('f8')*100
 drift=abs(v[...,0]-base);print('replication',k,drift.mean(),drift.max());assert drift.mean()<0.01 and np.isfinite(v).all()
 chunks.append(v.reshape(-1,2,5));labels.append(np.repeat(ids,32))
x=np.concatenate(chunks);y=np.concatenate(labels);assert x.shape==(2656,2,5)
rows=[['set','arm','control','arm_AP','control_AP','delta','lower','upper','winning_classes','classes','gross_up','gross_down']];names=['FP','ray','photo','random','sketch']
for j,m in enumerate(('all','other')):
 for a,b in [(1,0),(2,0),(2,1),(2,3),(2,4),(3,0),(4,0)]:
  u=x[:,j,a];q=x[:,j,b];rows.append([m,names[a],names[b],u.mean(),q.mean(),*ci(u-q,y)])
  print(*rows[-1][:3],np.round(rows[-1][3:],5))
table(A/'results622.csv',rows)
