from audit import *
rows=[['ext','group','n','diff','lo','hi','prev','new']]
for k in range(2):
 b,a=[np.load(A.parent/f'P{n}/terms{k}.npz')for n in ('515b','516')];ix,i,j=np.intersect1d(b['idx'],a['idx'],return_indices=True);y=a['y'][j];same=y==a['y'][j^1];assert np.array_equal(y,b['y'][i])and np.array_equal(a['h'][j],b['h'][i]);assert (b['y'][i^1]!=y).all();x=b['scores'][i,k];z=a['scores'][j,:,k];err=abs(x[:,0]-z[:,0]);print('dd',err.mean(),err.max());assert err.max()<.0001
 def shared(f,t):return (f['h'][t,:,None]==f['h'][t^1,None,:]).any(2).sum(1)
 ct=shared(a,j)==shared(b,i);r=b['mass'][i,3]/(1-a['mass'][j,1]);matched=ct&(abs(np.log(r))<=np.log(1.1));miss=~(a['h'][j]==a['w'][j,None]).any(1)
 for tag,m in [('same',same),('diff',~same),('same-count',same&ct),('same-match',same&matched),('same-noname',same&miss),('same-match-noname',same&miss&matched),('diff-match',~same&matched)]:
  if not m.any():continue
  old=100*(z[m,1]-z[m,0]).astype(float);new=100*(x[m,4]-x[m,0]).astype(float);row=[k+1,tag,m.sum(),*ci(new-old,y[m])[:3],old.mean(),new.mean()];rows.append(row);print(*row[:3],np.round(row[3:],3))
table(A/'paired.csv',rows)
