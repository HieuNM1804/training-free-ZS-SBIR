from audit import *
rows=[['split','choices','mAP','delta','L','H','deep','missing','switch']]
for k in range(2):
 z=np.load(A.parent/f'P333/{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];x=z['ap'].astype('f8')*100;y=z['y'];assert np.array_equal(y,np.load(A.parent/f'P330/{k}.npz')['y'])
 for tag,s in [('DD',[0]),('name',[2]),('name_or_dd',[0,2]),('rest_or_dd',[0,3]),('axis_or_dd',[0,1]),('any',[0,1,2,3])]:
  v=x[s].max(0);row=[k+1,tag,v.mean(),*ci(v-x[0],y)[:3],v[r>512].mean(),v[z['label']<0].mean(),(v>x[0]).sum()];rows.append(row);print(*[round(t,3) if isinstance(t,float) else t for t in row])
table(A/'ceiling.csv',rows)
