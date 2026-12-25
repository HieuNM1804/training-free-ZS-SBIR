"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,PAIRED,compare,move
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P151/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 r=encode(net,rgb,p);close=lambda x,y:t.testing.assert_close(x,y,atol=4e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));assert r.shape==(2,18,512) and len(PAIRED)==len(MODES)==22
 close(r[:1],encode(net,rgb[:1],p));close(r.norm(dim=-1),t.ones_like(r[:,:,0]))
 assert compare(r,r[0]).shape==(22,2)
 for ties in (False,True):
  x,y,z=t.randn(3,2,12,49)
  if ties:x[...,2:6]=0;y[...,4:8]=0
  a=move(x,y,z);inv=move(y,x,z)
  close(move(y,x,a),z);close(a.sort().values,z.sort().values)
  close((a.softmax(-1)-z.softmax(-1)).norm(dim=-1),(inv.softmax(-1)-z.softmax(-1)).norm(dim=-1))
  close(move(x,x,z),z);close(move(x,z,z),z.sort().values.gather(-1,x.argsort(dim=-1,stable=True).argsort(dim=-1)))
  if not ties:assert (a-move(x,z,z)).abs().mean()>.01
 a=t.randn(22,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,22,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, permutations, ties, inverse, histograms, matched L2, triplets')
if __name__=='__main__':test()
