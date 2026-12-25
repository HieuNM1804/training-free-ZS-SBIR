"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,PAIRED,compare,joint_term
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P192/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 r=encode(net,rgb,p);close=lambda x,y:t.testing.assert_close(x,y,atol=4e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));assert r.shape==(2,11,512) and len(PAIRED)==len(MODES)==13
 close(r[:1],encode(net,rgb[:1],p));close(r.norm(dim=-1),t.ones_like(r[:,:,0]))
 assert compare(r,r[0]).shape==(13,2)
 l0,l1=t.randn(2,2,12,49);v0,v1=t.randn(2,2,12,49,64)
 pool=lambda l,w:(l.softmax(-1).unsqueeze(-2)@w).squeeze(-2).flatten(-2)
 j=joint_term(l0,v0,l1,v1)
 close(pool(l1,v1)-j,pool(l1,v0)+pool(l0,v1)-pool(l0,v0))
 close(joint_term(l0,v0,l0,v1),j*0);close(joint_term(l0,v0,l1,v0),j*0)
 close(joint_term(l0,v0,l1,v1,p),joint_term(l0[:,:,p],v0,l1[:,:,p],v1))
 close(joint_term(l0,v0,l1,v0+1),0*j)
 close(joint_term(l0[:,:,p],v0[:,:,p],l1[:,:,p],v1[:,:,p]),j)
 a=t.randn(13,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,13,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, factorization, interaction, zero effects, permutation, constant, triplets')
if __name__=='__main__':test()
