from audit import *
parts=[]
for k in (0,1):
 z=np.load(A/f'p713{k}.npz');p=np.load(A.parent/'P690'/f'p690{k}.npz');ids=z['ids'];assert np.array_equal(ids,p['ids']) and np.array_equal(z['ap'],p['v'][0,:,0,0]) and max(z['rep'])<2e-5
 q=z['q'].astype(int);q=ids[q//32]*32+q%32;parts.append([q,*[z[n] for n in ('r','l','order','gap','win')]])
q,r,l,ok,gap,w=[np.concatenate(x) for x in zip(*parts)];assert np.isfinite(gap).all() and r.max()<50 and l.max()<=16
mask=np.zeros(len(q),bool)
for i in np.unique(q):
 a=np.where((q==i)&ok)[0];b=np.where((q==i)&~ok)[0];d=abs(gap[a,None]-gap[b]);u,v=np.where(d<=.01)
 for t in np.argsort(d[u,v],kind='stable'):
  x,y=a[u[t]],b[v[t]]
  if not(mask[x] or mask[y]):mask[x]=mask[y]=True
assert sum(ok&mask)*2==mask.sum()
rows=[['subset','depth','test','pairs','queries','nc','delta_pp','lo','hi','positive_classes','rescued','broken']]
for tag,m in [('all',mask==mask),('matched',mask)]:
 n=np.bincount(q[m],minlength=2656).reshape(83,32).sum(1);b=np.random.default_rng(42).integers(83,size=(10000,83));den=n[b].sum(1);assert den.min()>0
 for h in (0,1):
  x=w[:,h,0];res=int(((x>0)&~ok&m).sum());br=int(((x<0)&ok&m).sum());print(tag,h+10,m.sum(),len(np.unique(q[m])),res,br)
  for j,name in enumerate(['chance','shuffle','pool','reverse','DD']):
   d=50.*(x.astype(float)-([np.zeros(len(q)),w[:,h,1],w[:,h,2],w[:,h,3],2.*ok-1][j]));u=np.bincount(q[m],d[m],minlength=2656).reshape(83,32).sum(1)
   row=[tag,h+10,name,int(m.sum()),len(np.unique(q[m])),sum(n>0),u.sum()/n.sum(),*np.percentile(u[b].sum(1)/den,[2.5,97.5]),sum(u>0),res,br];rows.append(row);print(name,np.round(row[6:9],4))
table(A/'results713.csv',rows)
