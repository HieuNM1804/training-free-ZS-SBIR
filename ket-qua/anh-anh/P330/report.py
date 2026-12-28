from audit import *
rows=[['split','method','n','mAP','delta','L','H','wins','classes','vs_axis','axis_L','axis_H','hit','new','lost','deep','missing_AP','missing_delta','bottom']]
for k,n in enumerate((14179,12694)):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P325/{k}.npz');y=z['y'];w=np.load(A.parent/f'P301/{k}.npz')['w'][y];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];h=(z['h'].astype('i4')==w[None,:,None]).any(-1)
 assert len(y)==n and np.array_equal(y,b['y']) and np.array_equal(z['ap'][:2],b['ap']) and np.array_equal(h[0],(r>0)&(r<=32))
 x=z['ap'].astype('f8')*100;assert np.isfinite(x).all()
 for j,v in enumerate(('DD','axis','preserve_weak','preserve_strong','mass_only')):
  d=x[j]-x[0];g=w<0;row=[k+1,v,n,x[j].mean(),*ci(d,y)[:5],*ci(x[j]-x[1],y)[:3],h[j].sum(),(h[j]&~h[0]).sum(),(~h[j]&h[0]).sum(),(h[j]&(r>512)).sum(),x[j,g].mean() if g.any() else '',d[g].mean() if g.any() else '',d[r>512].mean()];rows.append(row)
  print(*[round(t,3) if isinstance(t,float) else t for t in row])
table(A/'gate.csv',rows)
