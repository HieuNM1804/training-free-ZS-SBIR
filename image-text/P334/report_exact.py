from audit import *
rows=[['split','method','n','AP','gain','lo','hi','wins','classes','hit32','enter','leave','deep','cost','vs_uniform','lo','hi','vs_shuffle','lo','hi']]
for k in (0,1):
 z=np.load(A/f'exact{k}.npz');ref=np.load(A.parent/f'P330/{k}.npz');y=z['y'];i=z['idx'];w=np.load(A.parent/f'P301/{k}.npz')['w'][y];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][i];x=z['ap'].astype('f8')*100;h=(z['h'].astype('i4')==w[None,:,None]).any(-1)
 assert np.array_equal(y,ref['y'][i]) and np.all(np.bincount(y)==40) and np.isfinite(x).all()
 print('max DD P325 drift',np.max(abs(x[:2]-ref['ap'][:2,i].astype('f8')*100),axis=1));assert np.array_equal(z['ap'][0],ref['ap'][0,i]) and np.array_equal(h[0],(r>0)&(r<=32))
 for j,v in enumerate(('DD','axis','local','uniform','shuffle','raw')):
  row=[k+1,v,len(y),x[j].mean(),*ci(x[j]-x[0],y)[:5],h[j].sum(),(h[j]&~h[0]).sum(),(~h[j]&h[0]).sum(),(h[j]&(r>512)).sum(),z['cost'][j].mean(),*ci(x[j]-x[3],y)[:3],*ci(x[j]-x[4],y)[:3]];rows.append(row);print(*[round(t,3) if isinstance(t,float) else t for t in row][:14])
table(A/'scores.csv',rows)
