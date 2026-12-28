from audit import *
rows=[['ext','group','n','dd','oracle32','picked','accept','gain','lo','hi','cost','opportunity','neededFraction']]
for k in (0,1):
 a=np.load(A.parent/f'P539/terms{k}.npz');b=np.load(A.parent/f'P538/terms{k}.npz');assert all(np.array_equal(a[f],b[f])for f in ['psha','qsha','idx','y','choice']);y=a['y'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][a['idx']];v=a['scores'][:,k].astype(float)*100;dd=v[:,0];s=v[np.arange(len(y)),1+a['choice'][:,0]];assert abs(s-100*b['scores'][:,k,1].astype(float)).max()<.01;best=v[:,1:].max(1);a0=np.maximum(dd,s);assert (best>=s).all();need=(80-dd.mean())/(best.mean()-dd.mean())
 for name,g in [('all',y>=0),('hit',(r>0)&(r<=32)),('near',(r>32)&(r<=512)),('deep',r>512),('absent',r<1)]:
  row=[k+1,name,g.sum(),*[q[g].mean()for q in (dd,best,s,a0)],*ci(g*(a0-dd),y)[:3],(g*(a0-s)).mean(),(g*(best-dd)).mean(),need];rows.append(row);print(*row[:3],np.round(row[3:],4))
table(A/'ceiling.csv',rows)
