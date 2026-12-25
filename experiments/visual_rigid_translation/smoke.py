"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,PAIRED,compare,translations,center
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P147/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 r=encode(net,rgb,p);close=lambda x,y:t.testing.assert_close(x,y,atol=4e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));assert r.shape==(2,18,512) and len(PAIRED)==len(MODES)==22
 close(r[:1],encode(net,rgb[:1],p));close(r.norm(dim=-1),t.ones_like(r[:,:,0]))
 assert compare(r,r[0]).shape==(22,2)
 for repeat in (False,True):
  x=t.randn(50,3,768);y=x+t.randn_like(x)*.25+t.randn(1,3,768)
  if repeat:y[2:]=y[1].clone()
  h,g,_=translations(x,y,1e-5);coord=lambda X:F.layer_norm(X[1:],(768,)).transpose(0,1)/768**.5
  for u in (h,g):
   close(coord(u)@coord(u).mT,coord(y)@coord(y).mT);close(u[0],y[0]);a=coord(u)-coord(y);close(a,a.mean(1,True).expand_as(a))
  close((coord(h)-coord(y)).norm(dim=-1),(coord(g)-coord(y)).norm(dim=-1));close(translations(y,y,1e-5)[0],y)
 a=t.randn(22,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,22,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS synthetic Gram, mean shift, sham, repeats, reference, batch, sampling')
if __name__=='__main__':test()
