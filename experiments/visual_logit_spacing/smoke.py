"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,compare,permutations,semantic
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P205/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 net.permutations=permutations();net.ln_post.bias.normal_(0,.4)
 b=F.normalize(t.randn(76,512),dim=-1)
 r,u=encode(net,rgb,p);q,h=encode(net,rgb[:1],p);z=semantic(u,b,True);w=semantic(h,b)
 close=lambda x,y:t.testing.assert_close(x,y,atol=5e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));close(r[:1],q);close(z[:1],w[:,::2])
 assert z.size(-1)==128 and (z[:,:,76:]==0).all()
 close(z[:,0,:76].square(),(100*(u[0]@b.T)).softmax(-1))
 close(z.norm(dim=-1),t.ones((2,5)))
 score=compare((r,z.transpose(0,1)),(q[0],w[0]));assert score.shape==(20,2)
 for i,j in enumerate([*[(i,0) for i in range(10)],(0,1),(0,2),(0,3),(0,4),(2,1)]):
  close(score[i+5],(z[:,j[1]]*w[0,j[0]]).sum(-1))
 close(r[:,1],u[0]);close(r[:,5],u[4]);close(w.norm(dim=-1),t.ones((1,10)))
 close(w[:,1],F.normalize(w[:,0].square(),dim=-1))
 close(z[:,0,:76],F.normalize((50*(u[0]@b.T)).softmax(-1),dim=-1))

 close(u[0],F.normalize(u[2],dim=-1));close(u[1],F.normalize(u[3],dim=-1))
 close(u[0]@b.T,(u[2]@b.T)*u[3].norm(dim=-1,keepdim=True))
 close(u[2].norm(dim=-1)*u[3].norm(dim=-1),t.ones(2))
 assert not t.allclose(u[0],u[1])
 from paths import spacing,center
 x,y=t.randn(2,76),t.randn(2,76)
 a,b,m=spacing(x,y)
 assert t.equal(m.sort(-1).values,y.sort(-1).values)
 for v in (a,b,m):assert t.equal(x.argsort(-1),v.argsort(-1))
 close(F.normalize(a),F.normalize(center(x)));close(F.normalize(b),F.normalize(center(m)))
 close(a.norm(dim=-1),center(m).norm(dim=-1));close(b.norm(dim=-1),center(x).norm(dim=-1))
 for v in spacing(x,3*x-1):assert t.isfinite(v).all()
 close(spacing(x,3*x-1)[1],center(x))
 a=t.randn(20,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,20,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, posterior, root, semantic sides, triplets')
if __name__=='__main__':test()
