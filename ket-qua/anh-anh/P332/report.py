from audit import *
rows=[['split','version','control','n','hits','gain','effect','inside','outside','L','H','difference','lo','hi','max_inside','direct_outside']]
for k in range(2):
 z=np.load(A.parent/f'P331/{k}.npz');v=np.load(A.parent/f'P330/{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];assert np.array_equal(z['y'],v['y'])
 g=r>512;w=z['label'][g];y=z['y'][g];x=z['ap'][:,g].astype('f8')*100
 assert np.all(w>=0)
 for j in [1,2]:
  hit=(v['h'][j,g].astype('i4')==w[:,None]).any(-1);d=x[j::3]-x[::3];n=len(y)
  for ctrl in [0,2]:
   u=d[ctrl]-d[1];a=u*hit;b=u*(~hit);assert np.allclose(a+b,u);row=[k+1,['','axis','P330'][j],['none','','matched'][ctrl],n,hit.sum(),d[0].mean(),u.mean(),a.mean(),*ci(b,y)[:3],*ci(b-a,y)[:3],200*hit.mean(),(d[0]*(~hit)).mean()];rows.append(row);print(*[round(t,3) if isinstance(t,float) else t for t in row])
table(A/'effects.csv',rows)
