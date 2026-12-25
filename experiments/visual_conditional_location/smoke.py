"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,compare,permutations,semantic,disintegrate
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P200/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 net.permutations=permutations()
 a=t.randn(2,12,49).double().softmax(-1);x=t.randn(2,12,49,64).double()
 for origin in [False,True]:
  q,y=disintegrate(a,x,origin)
  t.testing.assert_close((q[:,None]@y).squeeze(1),(a.unsqueeze(-2)@x).reshape(2,768),rtol=1e-11,atol=1e-11)
  if not origin:
   d=t.randn(2,12,1,64).double()
   t.testing.assert_close(disintegrate(a,x+d)[1]-y,d.reshape(2,1,768).expand_as(y))
 b=F.normalize(t.randn(76,512),dim=-1)
 r,u=encode(net,rgb,p);q,h=encode(net,rgb[:1],p);z=semantic(u,b);w=semantic(h,b)
 close=lambda x,y:t.testing.assert_close(x,y,atol=5e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));close(r[:1],q);close(z[:1],w)
 assert z.size(-1)==128 and (z[:,:,76:]==0).all()
 close(z[:,0,:76].square(),(100*(u[0]@b.T)).softmax(-1))
 close(z.norm(dim=-1),t.ones((2,5)))
 score=compare((r,z.transpose(0,1)),(q[0],w[0]));assert score.shape==(14,2)
 close(score[6],(z[:,1]*w[0,1]).sum(-1));close(score[11],(z[:,0]*w[0,1]).sum(-1))
 close(score[12],(z[:,1]*w[0,0]).sum(-1))
 a=t.randn(14,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,14,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, barycenter, translation, semantic sides, triplets')
if __name__=='__main__':test()
