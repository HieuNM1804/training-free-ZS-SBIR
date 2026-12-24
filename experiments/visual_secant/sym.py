"""P124, re-express chord and tangent with endpoint-symmetric diagnostic weights."""
from pathlib import Path
import numpy as np, json,zipfile
D=Path('ket-qua/anh-anh/P124');S=np.vstack((np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)))
X=json.loads((D/'cross_posthoc.json').read_bytes());R={};H=np.load(D/'class_head.npy').sum(3)
for i,k in enumerate(['D','S','C','I']):
 z=np.array(X['average'][k]['by_class']); assert z.shape==(25,2,6)
 np.testing.assert_allclose(z[:,:,0],z[:,:,2]+z[:,:,4],atol=1e-10);np.testing.assert_allclose(z[:,:,1],z[:,:,3]+z[:,:,5],atol=1e-10)
 for h,kind in enumerate(['tangent','chord']):
  for f,name in enumerate(['both','persistent','crossed']):
   v=z[:,h,[f*2,f*2+1]].mean(1);a=S@v/25;ci=np.percentile(a[1:],[2.5,97.5]);key=k+'_'+kind+'_'+name;R[key]=dict(mean=a[0],ci=ci.tolist(),negative=int((v<0).sum()),values=v.tolist());
   if k in ['C','I','S']:print(key,np.round([a[0],*ci],6),(v<0).sum())
f=D/'symmetric_posthoc.json';b=json.dumps(R,indent=1).encode();assert not f.exists() or f.read_bytes()==b;f.write_bytes(b)
with zipfile.ZipFile(D.parent/'P117/P117-transfer-research.zip') as z:
 print('archive',z.testzip(),len(z.namelist()),z.namelist()[:5]);a=[i for i in z.namelist() if i.endswith('P117/README.md')];print(a)
print('grant',list(Path('.method-worktrees/visual-secant/experiments/visual_secant').glob('*.py')))
