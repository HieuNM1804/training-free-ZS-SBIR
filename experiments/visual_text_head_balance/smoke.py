"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,PAIRED,compare,operators,solve,gram
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P199/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 txt=v['ResidualAttentionBlock'](512,8).eval()
 w={'visual.'+k:x for k,x in net.state_dict().items()}
 w.update({'transformer.resblocks.11.'+k:x for k,x in txt.state_dict().items()})
 w.update(text_projection=t.randn(512,512)*.04,**{'ln_final.weight':t.ones(512)})
 net.constant_maps=operators(w)
 a,b=[gram(t.randn(72,36,dtype=t.float64)) for _ in range(2)]
 z=solve(a,b);z=z@z
 t.testing.assert_close(z@a@z,b,atol=1e-10,rtol=0)
 t.testing.assert_close(z@solve(b,a).matrix_power(2),t.eye(36,dtype=z.dtype),atol=1e-9,rtol=0)
 iso=net.constant_maps[0];assert t.linalg.matrix_rank(iso)==312
 r=encode(net,rgb,p);close=lambda x,y:t.testing.assert_close(x,y,atol=4e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));assert r.shape==(2,12,512) and len(PAIRED)==len(MODES)==14
 close(r[:1],encode(net,rgb[:1],p));close(r.norm(dim=-1),t.ones_like(r[:,:,0]))
 assert compare(r,r[0]).shape==(14,2)
 close(r[:,6],F.normalize(r[:,1]@net.constant_maps[1],dim=-1))
 close(compare(r,r[0])[11],(r[:,1]*r[0,6]).sum(-1))
 close(compare(r,r[0])[12],(r[:,6]*r[0,1]).sum(-1))
 a=t.randn(14,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,14,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, operator equation, sides, Iso rank, triplets')
if __name__=='__main__':test()
