from audit import *
rows=[['split','set','n','order','DD','alternative','delta','lo','hi','win_both','win_lo','win_hi']]
for k in range(2):
 q,l,s=[np.load(A.parent/f'P{p}/{k}.npz') for p in (301,302,376)];r=s['ranks'];h=q['h'];y=s['y'];n=len(y)
 assert all(np.array_equal(y,z['y']) for z in [q,l]) and h.shape==(n,32)
 v=l['ap'][:,h,y[:,None]].astype(float)*100;dd=l['x'][:,:,0].astype(float)*100
 idx=np.argsort(-v,axis=2,kind='stable')[:,:,:3];a=np.take_along_axis(v[::-1],idx,axis=2)
 assert np.allclose(a[:,:,0],l['x'][:,:,3].astype(float)*100,atol=1e-5)
 for tag,b in [('low',32),('deep',512)]:
  J=(r>b).all(1);assert not (h[J]==s['w'][J,None]).any()
  for j in range(3):
   t=a[:,J,j]-dd[:,J];row=[k+1,tag,int(J.sum()),j+1,dd[:,J].mean(),a[:,J,j].mean(),*ci(t.mean(0),y[J])[:3],*ci(100.*(t>0).all(0),y[J])[:3]];rows.append(row);print(*row[:4],np.round(row[4:],3))
table(A/'depth.csv',rows)
