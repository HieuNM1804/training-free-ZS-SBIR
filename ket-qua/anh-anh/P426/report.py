from audit import *
rows=[['split','group','term','n','pair_ap','vs','delta','lo','hi','wins','classes','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');q,l,b=[np.load(A.parent/f'P{p}/{k}.npz')for p in (301,302,376)];ix=z['ix'];y=z['y'];h=q['h'][ix];s=z['ap'].astype(float)*100;r=b['ranks']
 assert np.array_equal(ix,np.flatnonzero((r>32).all(1))) and np.array_equal(y,l['y'][ix]) and np.array_equal(z['g'],l['group'])
 v=l['ap'][:,h,y[:,None]].astype(float)*100;rank=np.argsort(-v,axis=2,kind='stable')[:,:,:2];assert np.array_equal(np.take_along_axis(h[None],rank,2),z['w'][:,:,:2]);err=abs(np.take_along_axis(v[::-1],rank,2)-s[:,:,:2]);print('replay',k+1,err.max());assert err.max()<.0001
 a,c,p,sh=s.mean(0).T
 for tag,m in [('low',y>=0),('deep',(r[ix]>512).all(1))]:
  for name,t in [('first',a),('second',c),('either',(a+c)/2),('sham',sh)]:
   row=[k+1,tag,name,m.sum(),p[m].mean(),t[m].mean(),*ci((p-t)[m],y[m])];rows.append(row);print(*row[:4],np.round(row[4:9],4))
table(A/'pairs.csv',rows)
