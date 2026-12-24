"""P124, re-express chord and tangent with endpoint-symmetric diagnostic weights."""
from pathlib import Path
import numpy as np, json,zipfile
D=Path('ket-qua/anh-anh/P124');S=np.vstack((np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)))
X=json.loads((D/'cross_posthoc.json').read_bytes());R={};H=np.load(D/'class_head.npy').sum(3)
for i,k in enumerate(['D','S','C','I']):
 z=np.array(X['average'][k]['by_class']); assert z.shape==(25,2,6)
 np.testing.assert_allclose(z[:,:,0],z[:,:,2]+z[:,:,4],atol=1e-10);np.testing.assert_allclose(z[:,:,1],z[:,:,3]+z[:,:,5],atol=1e-10)
 for h,kind in enumerate(['tangent','chord']):
  for f,name in enumerate(['both','crossed','persistent']):
   v=z[:,h,[f*2,f*2+1]].mean(1);a=S@v/25;ci=np.percentile(a[1:],[2.5,97.5]);key=k+'_'+kind+'_'+name;R[key]=dict(mean=a[0],ci=ci.tolist(),negative=int((v<0).sum()),values=v.tolist());
   if k in ['C','I','S']:print(key,np.round([a[0],*ci],6),(v<0).sum())
for a in ('D','C','I','S'):
 for h in ('tangent','chord'):
  b,c,e=[np.array(R[a+'_'+h+'_'+k]['values']) for k in ('both','crossed','persistent')]
  np.testing.assert_allclose(b,c+e,atol=1e-12)
f=D/'symmetric_checked.json';b=json.dumps(R,indent=1).encode();assert not f.exists() or f.read_bytes()==b;f.write_bytes(b)
