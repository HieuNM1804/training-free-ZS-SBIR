"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,PAIRED,compare,gap
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P191/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 r=encode(net,rgb,p);close=lambda x,y:t.testing.assert_close(x,y,atol=4e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));assert r.shape==(2,11,512) and len(PAIRED)==len(MODES)==13
 close(r[:1],encode(net,rgb[:1],p));close(r.norm(dim=-1),t.ones_like(r[:,:,0]))
 assert compare(r,r[0]).shape==(13,2)
 x=t.randn(49,2,32);w=t.randn(16,32);bias=t.randn(16);g=net.transformer.resblocks[10].mlp.gelu
 j=gap(x,g,w);a=F.linear(g(x),w,bias);r=a-j
 close(r.mean(0),F.linear(g(x.mean(0)),w,bias));close(r[p]-r,a[p]-a)
 close(gap(x[p],g,w),j);close(gap(x,lambda u:u,w),0*j)
 close(gap(x[:1].expand_as(x),g,w),0*j)
 a=t.randn(13,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,13,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, mean, contrast, affine, permutation, constant, triplets')
if __name__=='__main__':test()
