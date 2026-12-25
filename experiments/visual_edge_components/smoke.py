"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,PAIRED,compare,parts,decompose
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P195/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 r=encode(net,rgb,p);close=lambda x,y:t.testing.assert_close(x,y,atol=4e-6,rtol=2e-5)
 assert not r[:,:5,512:].count_nonzero()
 close(r[:,0,:512],F.normalize(net(rgb),dim=-1));assert r.shape==(2,14,1176) and len(PAIRED)==len(MODES)==14
 close(r[:1],encode(net,rgb[:1],p));close(r.norm(dim=-1),t.ones_like(r[:,:,0]))
 assert compare(r,r[0]).shape==(14,2)
 x=t.randn(2,49,768,dtype=t.float64);A,U,G=decompose(x)
 close(A+U,G);close(U.sum(-1),t.zeros_like(U[:,:,0]));close((A*U).sum((1,2)),t.zeros(2,dtype=x.dtype))
 close(G.sum((-1,-2)),t.zeros(2,dtype=x.dtype));close(decompose(x[:,p])[1],U[:,p][:,:,p])
 for col,per in [(5,12),(6,13)]:close(r[:,col].norm(dim=-1),r[:,per].norm(dim=-1))
 a=t.randn(14,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,14,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 assert (z[0,:,0]<=z[0,0,0]+1e-10).all();assert (z[0,[0,1,4],1]==0).all()
 print('PASS single image, native, norm, decomposition, orthogonality, permutation and shared errors')
if __name__=='__main__':test()
