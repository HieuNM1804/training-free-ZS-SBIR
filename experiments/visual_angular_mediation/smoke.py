"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,PAIRED,compare,transfer
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P194/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 r=encode(net,rgb,p);close=lambda x,y:t.testing.assert_close(x,y,atol=4e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));assert r.shape==(2,10,512) and len(PAIRED)==len(MODES)==14
 close(r[:1],encode(net,rgb[:1],p));close(r.norm(dim=-1),t.ones_like(r[:,:,0]))
 assert compare(r,r[0]).shape==(14,2)
 for i,j,h in [(6,7,8),(9,8,7)]:
  m=r[:,5];a=r[:,i];x=r[:,j];y=r[:,h];dot=lambda v:(m*v).sum(-1,keepdim=True)
  tangent=lambda v:F.normalize(v-dot(v)*m,dim=-1)
  close(dot(a),dot(y));close(tangent(a),tangent(x));close(transfer(m,x,x),x)
  close(transfer(m,a,x),x)
 a=t.randn(14,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,14,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, angle, tangent, identity, roundtrip, triplets')
if __name__=='__main__':test()
